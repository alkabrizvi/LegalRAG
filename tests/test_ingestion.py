"""Tests for Phase 2 & 3: file detection, document extraction, cleaning, and metadata."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import get_settings
from app.ingestion.cleaner import clean_legal_text
from app.ingestion.file_detector import detect_files
from app.ingestion.metadata_extractor import (
    HierarchyTracker,
    extract_document_profile,
    sanitize_chroma_metadata,
)


def test_detect_files_finds_three_pdfs() -> None:
    settings = get_settings()
    detected = detect_files(settings.raw_data_dir)
    names = {f.filename for f in detected}
    assert {"Constitution.pdf", "bnss2023.pdf", "bsa2023.pdf"}.issubset(names)
    for f in detected:
        assert f.is_supported
        assert f.page_count > 0
        assert f.extractable_pages == f.page_count
        assert f.scanned_pages == 0
        assert len(f.sha256) == 64


def test_cleaner_removes_gazette_noise_and_preserves_sections() -> None:
    sample = (
        "vlk/kkj.k\n"
        "Hkkx II — [k.M 1\n"
        "10 THE GAZETTE OF INDIA EXTRAORDINARY\n"
        "23. (1) The Court of a Chief Judicial Magistrate may pass any sentence\n"
        "authorised by law except a sentence of death.\n"
        "(2) The Court of a Magistrate of the first class may pass a sentence.\n"
    )
    cleaned = clean_legal_text(sample)
    assert "vlk/kkj.k" not in cleaned
    assert "GAZETTE OF INDIA" not in cleaned
    assert "23. (1) The Court of a Chief Judicial Magistrate may pass any sentence authorised by law except a sentence of death." in cleaned
    assert "(2) The Court of a Magistrate of the first class may pass a sentence." in cleaned


def test_hierarchy_tracker_and_metadata_sanitization() -> None:
    tracker = HierarchyTracker()
    tracker.update_from_text("PART III\nFUNDAMENTAL RIGHTS\n21. Protection of life and personal liberty.—No person...")
    assert "Part III" in tracker.part
    assert tracker.section == "21"

    meta = sanitize_chroma_metadata({"a": None, "b": 2023, "c": ["x"]})
    assert meta == {"a": "", "b": 2023, "c": "['x']"}

    prof = extract_document_profile("bnss2023.pdf")
    assert prof["year"] == 2023
    assert prof["document_id"] == "bnss_2023"


def test_processed_jsonl_outputs_exist_and_valid() -> None:
    settings = get_settings()
    for stem in ("Constitution", "bnss2023", "bsa2023"):
        path = Path(settings.processed_data_dir) / f"{stem}_cleaned.jsonl"
        assert path.exists(), f"Missing processed output: {path}"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) > 40
        required_keys = {
            "document_id",
            "document_name",
            "document_type",
            "legal_act",
            "year",
            "source",
            "page_number",
            "chapter",
            "section",
            "file_hash",
        }
        assert required_keys.issubset(rows[0]["metadata"].keys())
