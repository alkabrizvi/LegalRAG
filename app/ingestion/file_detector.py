"""File detection and dataset inspection utilities for raw legal documents."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pymupdf

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".markdown",
    ".docx",
    ".csv",
    ".json",
    ".jsonl",
    ".html",
    ".htm",
    ".xml",
    ".log",
}


@dataclass(frozen=True)
class DetectedFile:
    """Metadata describing a discovered raw input file."""

    path: str
    filename: str
    extension: str
    size_bytes: int
    sha256: str
    page_count: int
    extractable_pages: int
    scanned_pages: int
    is_supported: bool

    def to_dict(self) -> dict:
        return asdict(self)


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest for a file without loading it all in memory."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_pdf_extractability(file_path: Path) -> tuple[int, int, int]:
    """Return (total_pages, extractable_pages, scanned_pages) for a PDF."""
    doc = pymupdf.open(str(file_path))
    try:
        total = len(doc)
        extractable = 0
        scanned = 0
        for page in doc:
            text = (page.get_text("text") or "").strip()
            if len(text) >= 20:
                extractable += 1
            else:
                scanned += 1
        return total, extractable, scanned
    finally:
        doc.close()


def detect_single_file(
    file_path: Path,
    extensions: Iterable[str] = SUPPORTED_EXTENSIONS,
) -> DetectedFile:
    """Inspect a single file and return its DetectedFile metadata."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    allowed = {ext.lower() for ext in extensions}
    ext = file_path.suffix.lower()
    is_supported = ext in allowed
    size_bytes = file_path.stat().st_size
    sha256 = compute_sha256(file_path)

    page_count = 1
    extractable_pages = 1
    scanned_pages = 0

    if ext == ".pdf":
        try:
            page_count, extractable_pages, scanned_pages = inspect_pdf_extractability(file_path)
        except Exception as exc:
            logger.exception("Failed inspecting PDF %s: %s", file_path, exc)
            page_count, extractable_pages, scanned_pages = 0, 0, 0

    return DetectedFile(
        path=str(file_path),
        filename=file_path.name,
        extension=ext,
        size_bytes=size_bytes,
        sha256=sha256,
        page_count=page_count,
        extractable_pages=extractable_pages,
        scanned_pages=scanned_pages,
        is_supported=is_supported,
    )


def detect_files(
    raw_dir: Path,
    extensions: Iterable[str] = SUPPORTED_EXTENSIONS,
) -> list[DetectedFile]:
    """Recursively scan raw_dir and return DetectedFile metadata for all files."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    detected: list[DetectedFile] = []
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        detected.append(detect_single_file(path, extensions=extensions))

    logger.info(
        "Detected %d files in %s (%d supported)",
        len(detected),
        raw_dir,
        sum(1 for f in detected if f.is_supported),
    )
    return detected
