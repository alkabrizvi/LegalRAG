"""Legal metadata extraction and hierarchy tracking across Indian statutes and Constitution."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Known document catalog grounded directly in the inspected PDFs (never fabricated)
KNOWN_DOCUMENT_PROFILES: dict[str, dict] = {
    "constitution.pdf": {
        "document_id": "constitution_of_india",
        "document_name": "The Constitution of India",
        "document_type": "constitution",
        "legal_act": "Constitution of India",
        "year": 2024,
        "edition": "As on 1st May, 2024",
    },
    "bnss2023.pdf": {
        "document_id": "bnss_2023",
        "document_name": "The Bharatiya Nagarik Suraksha Sanhita, 2023",
        "document_type": "statute",
        "legal_act": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "year": 2023,
        "act_number": "Act No. 46 of 2023",
    },
    "bsa2023.pdf": {
        "document_id": "bsa_2023",
        "document_name": "The Bharatiya Sakshya Adhiniyam, 2023",
        "document_type": "statute",
        "legal_act": "Bharatiya Sakshya Adhiniyam, 2023",
        "year": 2023,
        "act_number": "Act No. 47 of 2023",
    },
}

_PART_RE = re.compile(r"^(?:\d+\[)?PART\s+([IVXLC]+[A-Z]?)\b(.*)$", re.IGNORECASE)
_CHAPTER_RE = re.compile(r"^CHAPTER\s+([IVXLC]+)\b(.*)$", re.IGNORECASE)
_SCHEDULE_RE = re.compile(
    r"^(?:THE\s+)?(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)\s+SCHEDULE\b(.*)$",
    re.IGNORECASE,
)
_GENERIC_SCHEDULE_RE = re.compile(r"^THE\s+SCHEDULE\b(.*)$", re.IGNORECASE)
_APPENDIX_RE = re.compile(r"^APPENDIX\s+([IVXLC]+)\b(.*)$", re.IGNORECASE)
_FORM_RE = re.compile(r"^FORM\s+No\.\s*(\d+)\b(.*)$", re.IGNORECASE)
_SECTION_HEAD_RE = re.compile(r"^(?:\d+\[)?(\d+[A-Z]{0,2})\.\s+([^\n]{2,120})")
_CONST_HEADER_PART_RE = re.compile(r"\((Part\s+[IVXLC]+[A-Z]?\.\s*[—\-–][^)]+)\)", re.IGNORECASE)
_ACT_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


@dataclass
class HierarchyTracker:
    """Tracks active Part / Schedule / Chapter / Section across sequential pages."""

    part: str = ""
    chapter: str = ""
    schedule: str = ""
    section: str = ""

    def update_from_text(self, text: str, header_hint: str = "") -> None:
        """Update active structural context from page text and running header hint."""
        if header_hint:
            m = _CONST_HEADER_PART_RE.search(header_hint)
            if m:
                self.part = m.group(1).strip()

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            if m := _APPENDIX_RE.match(line):
                self.schedule = f"Appendix {m.group(1).upper()}"
                self.part = ""
                self.chapter = ""
                continue

            if m := _SCHEDULE_RE.match(line):
                self.schedule = f"{m.group(1).title()} Schedule"
                self.chapter = ""
                continue

            if _GENERIC_SCHEDULE_RE.match(line):
                self.schedule = "The Schedule"
                self.chapter = ""
                continue

            if m := _PART_RE.match(line):
                part_label = f"Part {m.group(1).upper()}"
                rest = m.group(2).strip(" .—-")
                if rest and len(rest) < 80 and rest.isupper():
                    part_label = f"{part_label} — {rest.title()}"
                self.part = part_label
                # In Constitution, a new Part resets Chapter unless Schedule is active
                if not self.schedule:
                    self.chapter = ""
                continue

            if m := _CHAPTER_RE.match(line):
                chap_label = f"Chapter {m.group(1).upper()}"
                rest = m.group(2).strip(" .—-")
                if rest and len(rest) < 80:
                    chap_label = f"{chap_label} — {rest.title()}"
                self.chapter = chap_label
                continue

            if m := _FORM_RE.match(line):
                self.section = f"Form No. {m.group(1)}"
                continue

            if m := _SECTION_HEAD_RE.match(line):
                self.section = m.group(1)


def extract_document_profile(filename: str, first_pages_text: str = "") -> dict:
    """Return verified document-level metadata from known profile or actual text."""
    key = filename.lower()
    if key in KNOWN_DOCUMENT_PROFILES:
        return dict(KNOWN_DOCUMENT_PROFILES[key])

    stem = re.sub(r"[^a-z0-9]+", "_", filename.rsplit(".", 1)[0].lower()).strip("_")
    year = 0
    if m := _ACT_YEAR_RE.search(filename):
        year = int(m.group(1))
    elif m := _ACT_YEAR_RE.search(first_pages_text[:1500]):
        year = int(m.group(1))

    doc_type = "constitution" if "constitution" in key else "statute"
    title = filename.rsplit(".", 1)[0].replace("_", " ").strip()
    for line in first_pages_text.splitlines():
        s = line.strip()
        if s.upper().startswith("THE ") and len(s) > 10:
            title = s.title()
            break

    return {
        "document_id": stem or "legal_doc",
        "document_name": title,
        "document_type": doc_type,
        "legal_act": title,
        "year": year,
    }


def sanitize_chroma_metadata(meta: dict) -> dict[str, str | int | float | bool]:
    """Ensure every metadata value is a Chroma-compatible primitive (never None/list/dict)."""
    clean: dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if v is None:
            clean[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean
