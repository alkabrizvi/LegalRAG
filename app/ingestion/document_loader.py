"""Layout-aware legal document loader integrating LangChain loaders, PyMuPDF, and pypdf."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pymupdf
import pypdf
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from app.ingestion.cleaner import clean_legal_text
from app.ingestion.file_detector import DetectedFile, detect_files, detect_single_file
from app.ingestion.metadata_extractor import (
    HierarchyTracker,
    extract_document_profile,
    sanitize_chroma_metadata,
)

logger = logging.getLogger(__name__)


def _extract_constitution_page(page: pymupdf.Page, page_num: int) -> tuple[str, str, str, bool]:
    """Extract Constitution page separating header, body, footnotes, and detecting TOC."""
    raw_text = page.get_text("text") or ""
    # Front matter: pages 1-3 (Cover, Preface, Abbreviations), pages 4-31 (TOC)
    is_toc = 4 <= page_num <= 31

    blocks = [b for b in page.get_text("blocks") if b[6] == 0]
    blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

    header_lines: list[str] = []
    body_lines: list[str] = []
    footnote_lines: list[str] = []
    in_footnotes = False

    for x0, y0, x1, y1, txt, *_ in blocks:
        s = txt.strip()
        if not s:
            continue
        # Running header on body pages sits consistently above y0=210
        if page_num >= 33 and y0 < 210.0:
            header_lines.append(s)
            continue
        if "_________" in s:
            in_footnotes = True
            continue
        if in_footnotes:
            footnote_lines.append(s)
        else:
            body_lines.append(s)

    header_hint = " | ".join(header_lines)
    body_clean = clean_legal_text("\n".join(body_lines))
    if footnote_lines:
        fn_clean = clean_legal_text("\n".join(footnote_lines))
        if fn_clean:
            body_clean = f"{body_clean}\n[Amendments/Footnotes: {fn_clean}]"

    return body_clean, header_hint, "", is_toc


def _extract_tables_as_text(page: pymupdf.Page) -> str:
    """Extract multi-column legal schedule tables (e.g. BNSS First Schedule) cleanly."""
    try:
        finder = page.find_tables()
    except Exception:
        return ""
    if not finder or not finder.tables:
        return ""

    entries: list[str] = []
    for table in finder.tables:
        rows = table.extract()
        if not rows or len(rows[0]) < 4:
            continue

        # Merge continuation lines where column 0 (Section) is empty
        merged_rows: list[list[str]] = []
        for row in rows:
            cells = [clean_legal_text(c or "", preserve_lines=False).replace("\n", " ") for c in row]
            # Skip numeric column-header row ['1','2','3','4','5','6']
            if all(c.isdigit() or not c for c in cells) and "".join(cells) in {"123456", "12345"}:
                continue
            if len(cells) >= 2 and cells[0] == "" and merged_rows:
                for idx in range(len(cells)):
                    if cells[idx]:
                        merged_rows[-1][idx] = f"{merged_rows[-1][idx]} {cells[idx]}".strip()
            else:
                merged_rows.append(cells)

        for cells in merged_rows:
            if len(cells) >= 6:
                sec, off, pun, cog, bail, court = cells[:6]
                if not any([sec, off, pun]):
                    continue
                entries.append(
                    f"Section: {sec} | Offence: {off} | Punishment: {pun} | "
                    f"Cognizable: {cog} | Bailable: {bail} | Triable by: {court}"
                )
            else:
                line = " | ".join(c for c in cells if c)
                if line:
                    entries.append(line)

    return "\n".join(entries)


def _pair_marginal_notes(body_blocks: list[tuple], margin_blocks: list[tuple]) -> list[str]:
    """Attach marginal side-notes to nearby section starts by vertical coordinate y0."""
    # Sort both vertically
    body_sorted = sorted(body_blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))
    margin_sorted = sorted(margin_blocks, key=lambda b: round(b[1], 1))

    # Build map from body block index to paired marginal note
    attached: dict[int, list[str]] = {}
    for mx0, my0, mx1, my1, mtxt, *_ in margin_sorted:
        note = " ".join(mtxt.split()).strip()
        if not note or note.lower().startswith("sec.") or note.lower().startswith("[part"):
            continue
        # Find closest body block at or slightly above/below my0
        best_idx = None
        best_dist = 9999.0
        for idx, (bx0, by0, bx1, by1, btxt, *_) in enumerate(body_sorted):
            dist = abs(by0 - my0)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx is not None and best_dist <= 45.0:
            attached.setdefault(best_idx, []).append(note)

    lines: list[str] = []
    for idx, (_, _, _, _, btxt, *_) in enumerate(body_sorted):
        if idx in attached:
            lines.append(f"[Marginal Note: {' ; '.join(attached[idx])}]")
        lines.append(btxt.strip())
    return lines


def _extract_bnss_page(page: pymupdf.Page, page_num: int) -> tuple[str, str, str]:
    """Extract BNSS page handling Gazette headers, marginal notes, and First Schedule tables."""
    # Check if page contains a First Schedule offence table
    table_text = _extract_tables_as_text(page)
    if table_text and page_num >= 158:
        # Also include any non-table heading like "THE FIRST SCHEDULE" or "CLASSIFICATION OF OFFENCES"
        blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[1] >= 65.0]
        headings = []
        for b in sorted(blocks, key=lambda x: x[1]):
            t = b[4].strip()
            if any(k in t.upper() for k in ("FIRST SCHEDULE", "CLASSIFICATION", "EXPLANATORY")):
                headings.append(clean_legal_text(t))
        prefix = "\n".join(headings) + "\n" if headings else ""
        return (prefix + table_text).strip(), "BNSS First Schedule Table", "First Schedule"

    blocks = [b for b in page.get_text("blocks") if b[6] == 0]
    header_lines: list[str] = []
    body_blocks: list[tuple] = []
    margin_blocks: list[tuple] = []

    for b in blocks:
        x0, y0, x1, y1, txt, *_ = b
        if y0 < 66.0:
            header_lines.append(txt.strip())
        elif x0 < 112.0 or x0 > 482.0:
            margin_blocks.append(b)
        else:
            body_blocks.append(b)

    paired_lines = _pair_marginal_notes(body_blocks, margin_blocks)
    cleaned = clean_legal_text("\n".join(paired_lines))
    return cleaned, " | ".join(header_lines), ""


def _extract_bsa_page(
    pymupdf_page: pymupdf.Page,
    pypdf_page: pypdf.PageObject,
    page_num: int,
) -> tuple[str, str]:
    """Extract BSA page using pypdf for clean spacing and PyMuPDF coords to strip side-notes."""
    pypdf_text = pypdf_page.extract_text() or ""

    # Identify exact marginal side-note lines and Gazette header lines via PyMuPDF coordinates
    margin_phrases: list[str] = []
    for x0, y0, x1, y1, txt, *_ in pymupdf_page.get_text("blocks"):
        if y0 < 80.0:
            continue
        if x0 < 112.0 or x0 > 480.0:
            phrase = " ".join(txt.split()).strip()
            if phrase:
                margin_phrases.append(phrase)

    # Remove standalone marginal note blocks appended out-of-order by pypdf
    normalized_text = pypdf_text
    for phrase in margin_phrases:
        # Remove exact multi-line or single-line occurrences of marginal notes
        words = [re.escape(w) for w in phrase.split()]
        if words:
            pat = re.compile(r"(?:^|\n)\s*" + r"\s+".join(words) + r"\s*(?=\n|$)")
            normalized_text = pat.sub("\n", normalized_text)

    preserve_lines = page_num >= 46  # Schedule certificate form
    cleaned = clean_legal_text(normalized_text, preserve_lines=preserve_lines)
    if margin_phrases:
        cleaned = f"{cleaned}\n[Section Marginal Topics: {' ; '.join(margin_phrases)}]"
    return cleaned, ""


def _apply_metadata_overrides(
    profile: dict[str, Any],
    metadata_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge user-supplied metadata overrides (document_name, document_type, year) safely."""
    merged = dict(profile)
    if not metadata_overrides:
        return merged

    if doc_name := str(metadata_overrides.get("document_name") or "").strip():
        merged["document_name"] = doc_name
        merged["legal_act"] = str(metadata_overrides.get("legal_act") or doc_name).strip()
        slug = re.sub(r"[^a-z0-9]+", "_", doc_name.lower()).strip("_")
        if slug:
            merged["document_id"] = slug

    if doc_id := str(metadata_overrides.get("document_id") or "").strip():
        merged["document_id"] = re.sub(r"[^a-z0-9_]+", "_", doc_id.lower()).strip("_") or merged["document_id"]

    if doc_type := str(metadata_overrides.get("document_type") or "").strip():
        merged["document_type"] = doc_type

    year_val = metadata_overrides.get("year")
    if year_val not in (None, "", 0):
        try:
            merged["year"] = int(year_val)
        except (TypeError, ValueError):
            pass

    return merged


class _HTMLTextExtractor(HTMLParser):
    """Lightweight HTML/XML text extractor skipping scripts, styles, and noscript blocks."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self.chunks)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)

    def get_title(self) -> str:
        return " ".join("".join(self.title_parts).split()).strip()


def _read_text_with_fallback(path: Path) -> str:
    """Read text file trying UTF-8 first, then Windows/Latin-1 encodings."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_docx_text(path: Path) -> str:
    """Extract paragraphs and table rows from a .docx archive without extra dependencies."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    parts: list[str] = []
    with zipfile.ZipFile(str(path), "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError(f"Invalid DOCX file (missing word/document.xml): {path.name}")
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    body = root.find("w:body", ns)
    if body is None:
        return ""

    for child in body:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            txt = "".join(t.text or "" for t in child.findall(".//w:t", ns)).strip()
            if txt:
                parts.append(txt)
        elif tag == "tbl":
            for row in child.findall(".//w:tr", ns):
                cells: list[str] = []
                for tc in row.findall(".//w:tc", ns):
                    cell_txt = " ".join(
                        "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                        for p in tc.findall(".//w:p", ns)
                    ).strip()
                    if cell_txt:
                        cells.append(cell_txt)
                if cells:
                    parts.append(" | ".join(cells))
    return "\n".join(parts)


def _extract_csv_pages(path: Path, rows_per_page: int = 30) -> list[str]:
    """Convert CSV rows into clean pipe-delimited record blocks grouped into pages."""
    raw = _read_text_with_fallback(path)
    reader = csv.reader(io.StringIO(raw))
    rows = [r for r in reader if any(c.strip() for c in r)]
    if not rows:
        return []

    headers = [c.strip() or f"col_{idx + 1}" for idx, c in enumerate(rows[0])]
    data_rows = rows[1:] if len(rows) > 1 else rows

    formatted: list[str] = []
    for r in data_rows:
        pairs = [
            f"{headers[i] if i < len(headers) else f'col_{i + 1}'}: {val.strip()}"
            for i, val in enumerate(r)
            if val.strip()
        ]
        if pairs:
            formatted.append(" | ".join(pairs))

    return [
        "\n".join(formatted[i : i + rows_per_page])
        for i in range(0, len(formatted), rows_per_page)
    ]


def _format_json_record(record: Any, index: int) -> str:
    """Format a JSON value into readable text lines."""
    if isinstance(record, dict):
        if "page_content" in record and isinstance(record["page_content"], str):
            meta = record.get("metadata") or {}
            prefix = f"[Source: {meta.get('document_name', '')} | Sec: {meta.get('section', '')}] " if meta else ""
            return f"{prefix}{record['page_content']}".strip()
        lines = [f"{k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}" for k, v in record.items()]
        return f"Record {index}:\n" + "\n".join(lines)
    return f"Record {index}: {json.dumps(record, ensure_ascii=False)}"


def _extract_json_pages(path: Path, is_jsonl: bool, records_per_page: int = 15) -> list[str]:
    """Extract readable text pages from .json or .jsonl files."""
    raw = _read_text_with_fallback(path).strip()
    if not raw:
        return []

    records: list[str] = []
    if is_jsonl:
        for idx, line in enumerate(raw.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                records.append(_format_json_record(obj, idx))
            except json.JSONDecodeError:
                records.append(s)
    else:
        obj = json.loads(raw)
        if isinstance(obj, list):
            records = [_format_json_record(item, idx) for idx, item in enumerate(obj, start=1)]
        else:
            records = [_format_json_record(obj, 1)]

    return [
        "\n\n".join(records[i : i + records_per_page])
        for i in range(0, len(records), records_per_page)
    ]


def _extract_html_text(raw: str) -> tuple[str, str]:
    """Return (extracted_text, html_title) from an HTML/XML string."""
    parser = _HTMLTextExtractor()
    parser.feed(raw)
    parser.close()
    return parser.get_text(), parser.get_title()


def _paginate_text(text: str, chars_per_page: int = 3200) -> list[str]:
    """Split long plain text into page-sized chunks along paragraph/line boundaries."""
    cleaned = clean_legal_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chars_per_page:
        return [cleaned]

    pages: list[str] = []
    current_lines: list[str] = []
    current_len = 0
    for line in cleaned.splitlines():
        line_len = len(line) + 1
        if current_lines and current_len + line_len > chars_per_page:
            pages.append("\n".join(current_lines).strip())
            current_lines = [line]
            current_len = line_len
        else:
            current_lines.append(line)
            current_len += line_len
    if current_lines:
        tail = "\n".join(current_lines).strip()
        if tail:
            pages.append(tail)
    return pages


def _build_text_page_documents(
    pages: list[str],
    filename: str,
    source: str,
    file_hash: str,
    metadata_overrides: dict[str, Any] | None = None,
) -> list[Document]:
    """Build sanitized, hierarchy-tracked page Documents from extracted text pages."""
    first_text = "\n".join(pages[:2])
    profile = _apply_metadata_overrides(extract_document_profile(filename, first_text), metadata_overrides)
    tracker = HierarchyTracker()
    docs: list[Document] = []
    total_pages = len(pages)

    for idx, page_text in enumerate(pages, start=1):
        cleaned = clean_legal_text(page_text)
        if not cleaned:
            continue
        tracker.update_from_text(cleaned)
        meta = sanitize_chroma_metadata(
            {
                "document_id": profile["document_id"],
                "document_name": profile["document_name"],
                "document_type": profile["document_type"],
                "legal_act": profile["legal_act"],
                "year": profile["year"],
                "source": source,
                "page_number": idx,
                "total_pages": total_pages,
                "part": tracker.part,
                "schedule": tracker.schedule,
                "chapter": tracker.chapter,
                "section": tracker.section,
                "subsection": "",
                "file_hash": file_hash,
            }
        )
        docs.append(Document(page_content=cleaned, metadata=meta))
    return docs


def load_pdf_document(
    detected: DetectedFile,
    metadata_overrides: dict[str, Any] | None = None,
) -> list[Document]:
    """Load and clean a legal PDF into page-level LangChain Document objects."""
    path = Path(detected.path)
    filename = path.name
    lower_name = filename.lower()

    # Use LangChain PyMuPDFLoader for baseline metadata inspection
    lc_loader = PyMuPDFLoader(str(path))
    baseline_docs = lc_loader.load()
    first_text = "\n".join(d.page_content for d in baseline_docs[:3])
    profile = _apply_metadata_overrides(extract_document_profile(filename, first_text), metadata_overrides)

    fitz_doc = pymupdf.open(str(path))
    pypdf_reader = pypdf.PdfReader(str(path)) if "bsa" in lower_name else None
    tracker = HierarchyTracker()

    page_documents: list[Document] = []
    try:
        for idx in range(len(fitz_doc)):
            page_num = idx + 1
            fitz_page = fitz_doc[idx]
            header_hint = ""
            schedule_hint = ""
            is_toc = False

            if "constitution" in lower_name:
                cleaned_text, header_hint, schedule_hint, is_toc = _extract_constitution_page(
                    fitz_page, page_num
                )
            elif "bnss" in lower_name:
                cleaned_text, header_hint, schedule_hint = _extract_bnss_page(
                    fitz_page, page_num
                )
            elif "bsa" in lower_name and pypdf_reader is not None:
                cleaned_text, header_hint = _extract_bsa_page(
                    fitz_page, pypdf_reader.pages[idx], page_num
                )
            else:
                base_text = baseline_docs[idx].page_content if idx < len(baseline_docs) else fitz_page.get_text("text")
                cleaned_text = clean_legal_text(base_text)

            if not cleaned_text or is_toc:
                if is_toc:
                    logger.debug("Skipping TOC page %d of %s from indexing", page_num, filename)
                continue

            if schedule_hint:
                tracker.schedule = schedule_hint
            tracker.update_from_text(cleaned_text, header_hint=header_hint)

            # Extract embedded PDF producer/date metadata safely
            raw_pdf_meta = baseline_docs[idx].metadata if idx < len(baseline_docs) else {}

            meta = sanitize_chroma_metadata(
                {
                    "document_id": profile["document_id"],
                    "document_name": profile["document_name"],
                    "document_type": profile["document_type"],
                    "legal_act": profile["legal_act"],
                    "year": profile["year"],
                    "source": f"data/raw/{filename}",
                    "page_number": page_num,
                    "total_pages": len(fitz_doc),
                    "part": tracker.part,
                    "schedule": tracker.schedule,
                    "chapter": tracker.chapter,
                    "section": tracker.section,
                    "subsection": "",
                    "file_hash": detected.sha256,
                    "pdf_producer": str(raw_pdf_meta.get("producer", "")),
                }
            )
            page_documents.append(Document(page_content=cleaned_text, metadata=meta))
    finally:
        fitz_doc.close()

    logger.info("Loaded %d cleaned pages from %s", len(page_documents), filename)
    return page_documents


def _save_cleaned_jsonl(docs: list[Document], processed_dir: Path, stem: str) -> Path:
    """Persist cleaned page Documents to processed_dir/<stem>_cleaned.jsonl."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / f"{stem}_cleaned.jsonl"
    with out_path.open("w", encoding="utf-8") as fp:
        for doc in docs:
            fp.write(
                json.dumps(
                    {"page_content": doc.page_content, "metadata": doc.metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )
    logger.info("Saved cleaned output to %s (%d pages)", out_path, len(docs))
    return out_path


def load_single_file(
    file_path: Path,
    processed_dir: Path | None = None,
    metadata_overrides: dict[str, Any] | None = None,
) -> tuple[list[Document], DetectedFile]:
    """Load, clean, and optionally persist any supported file (.pdf, .docx, .txt, .md, .csv, .json, .html, .xml)."""
    f = detect_single_file(file_path)
    if not f.is_supported:
        raise ValueError(f"Unsupported file type '{f.extension}' for {f.filename}")

    ext = f.extension
    source = f"data/raw/{f.filename}"

    if ext == ".pdf":
        docs = load_pdf_document(f, metadata_overrides=metadata_overrides)
    elif ext == ".docx":
        raw_text = _extract_docx_text(file_path)
        pages = _paginate_text(raw_text)
        docs = _build_text_page_documents(pages, f.filename, source, f.sha256, metadata_overrides)
    elif ext == ".csv":
        pages = _extract_csv_pages(file_path)
        docs = _build_text_page_documents(pages, f.filename, source, f.sha256, metadata_overrides)
    elif ext in {".json", ".jsonl"}:
        pages = _extract_json_pages(file_path, is_jsonl=(ext == ".jsonl"))
        docs = _build_text_page_documents(pages, f.filename, source, f.sha256, metadata_overrides)
    elif ext in {".html", ".htm", ".xml"}:
        extracted, html_title = _extract_html_text(_read_text_with_fallback(file_path))
        overrides = dict(metadata_overrides or {})
        if html_title and not overrides.get("document_name"):
            overrides["document_name"] = html_title
        pages = _paginate_text(extracted)
        docs = _build_text_page_documents(pages, f.filename, source, f.sha256, overrides)
    else:
        raw_text = _read_text_with_fallback(file_path)
        pages = _paginate_text(raw_text)
        docs = _build_text_page_documents(pages, f.filename, source, f.sha256, metadata_overrides)

    if not docs:
        raise ValueError(
            f"No extractable text found in '{f.filename}'. "
            + ("This PDF appears to be scanned/image-only." if ext == ".pdf" else "The file is empty.")
        )

    if processed_dir is not None:
        _save_cleaned_jsonl(docs, processed_dir, Path(f.filename).stem)

    return docs, f


def build_documents_from_raw_text(
    title: str,
    raw_text: str,
    source_label: str = "manual_input",
    processed_dir: Path | None = None,
    metadata_overrides: dict[str, Any] | None = None,
) -> list[Document]:
    """Create cleaned, hierarchy-tracked page Documents directly from pasted text or scraped URL text."""
    clean_title = title.strip() or "Custom Legal Document"
    pages = _paginate_text(raw_text)
    if not pages:
        raise ValueError("Provided text contains no indexable content.")

    text_hash = hashlib.sha256(raw_text.encode("utf-8", errors="ignore")).hexdigest()
    overrides = dict(metadata_overrides or {})
    overrides.setdefault("document_name", clean_title)

    safe_filename = re.sub(r"[^a-zA-Z0-9._-]+", "_", clean_title).strip("_") or "custom_document"
    docs = _build_text_page_documents(
        pages=pages,
        filename=f"{safe_filename}.txt",
        source=source_label,
        file_hash=text_hash,
        metadata_overrides=overrides,
    )
    if processed_dir is not None and docs:
        doc_id = str(docs[0].metadata.get("document_id", safe_filename))
        _save_cleaned_jsonl(docs, processed_dir, doc_id)
    return docs


def fetch_url_content(url: str, timeout: float = 20.0) -> dict[str, Any]:
    """Fetch a web page, text file, JSON, or PDF from an HTTP/HTTPS URL for ingestion."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL must start with http:// or https://")

    headers = {"User-Agent": "NyayaRAG-Legal-Ingestor/1.0"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        resp = client.get(url.strip())
        resp.raise_for_status()

    content_type = (resp.headers.get("content-type") or "").lower()
    url_path = parsed.path or ""
    filename = Path(url_path).name or f"{parsed.netloc}.html"

    if "application/pdf" in content_type or url_path.lower().endswith(".pdf"):
        if not filename.lower().endswith(".pdf"):
            filename = f"{Path(filename).stem}.pdf"
        return {"kind": "pdf_bytes", "filename": filename, "bytes": resp.content, "title": Path(filename).stem}

    raw_text = resp.text
    if "html" in content_type or "<html" in raw_text[:500].lower():
        extracted, html_title = _extract_html_text(raw_text)
        return {"kind": "text", "title": html_title or parsed.netloc, "text": extracted}

    if "json" in content_type or url_path.lower().endswith((".json", ".jsonl")):
        try:
            obj = resp.json()
            formatted = json.dumps(obj, indent=2, ensure_ascii=False)
            return {"kind": "text", "title": Path(filename).stem or parsed.netloc, "text": formatted}
        except Exception:
            pass

    return {"kind": "text", "title": Path(filename).stem or parsed.netloc, "text": raw_text}


def load_all_raw_documents(
    raw_dir: Path,
    processed_dir: Path | None = None,
) -> tuple[list[Document], list[DetectedFile]]:
    """Load, clean, and optionally persist cleaned documents from raw_dir into processed_dir."""
    detected_files = detect_files(raw_dir)
    all_docs: list[Document] = []

    for f in detected_files:
        if not f.is_supported:
            logger.warning("Skipping unsupported file: %s", f.filename)
            continue
        try:
            docs, _ = load_single_file(Path(f.path), processed_dir=processed_dir)
            all_docs.extend(docs)
        except Exception as exc:
            logger.exception("Failed loading %s: %s", f.filename, exc)

    return all_docs, detected_files
