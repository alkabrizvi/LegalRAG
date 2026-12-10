"""Tests for Phase 9: regex legal pattern recognition and metadata filtering."""

from __future__ import annotations

from langchain_core.documents import Document

from app.nlp.legal_patterns import extract_legal_patterns
from app.retrieval.metadata_filter import RetrievalFilter, build_effective_filter


def test_extract_sections_articles_acts_and_citations() -> None:
    query = (
        "Under Section 63(4)(c) of BSA 2023 and Article 21 of the Constitution of India, "
        "how does AIR 1978 SC 597 apply to Act No. 47 of 2023 on 25th December, 2023?"
    )
    res = extract_legal_patterns(query)
    assert "63" in res.sections
    assert "21" in res.articles
    assert "(4)" in res.subsections
    assert "(c)" in res.clauses
    assert "Bharatiya Sakshya Adhiniyam, 2023" in res.legal_acts
    assert "Constitution of India" in res.legal_acts
    assert "bsa_2023" in res.inferred_document_ids
    assert "constitution_of_india" in res.inferred_document_ids
    assert any("AIR 1978 SC 597" in c for c in res.case_citations)
    assert 2023 in res.years
    assert any("25th December, 2023" in d for d in res.dates)
    assert any("No. 47 of 2023" in d or "47 of 2023" in d for d in res.document_identifiers)


def test_retrieval_filter_chroma_and_python_matching() -> None:
    f = RetrievalFilter(document_id="bnss_2023", section="173", year=2023)
    where = f.to_chroma_where()
    assert where == {
        "$and": [
            {"document_id": {"$eq": "bnss_2023"}},
            {"section": {"$eq": "173"}},
            {"year": {"$eq": 2023}},
        ]
    }
    matching = Document(
        page_content="FIR",
        metadata={"document_id": "bnss_2023", "section": "173", "year": 2023},
    )
    non_matching = Document(
        page_content="Evidence",
        metadata={"document_id": "bsa_2023", "section": "63", "year": 2023},
    )
    assert f.matches_document(matching)
    assert not f.matches_document(non_matching)


def test_effective_filter_auto_scopes_unambiguous_act() -> None:
    patterns = extract_legal_patterns("What does Section 35 of BNSS say about arrest?")
    eff = build_effective_filter(None, patterns)
    assert eff.document_id == "bnss_2023"

    # Explicit user filter overrides inferred Act
    explicit = RetrievalFilter(document_id="bsa_2023")
    eff2 = build_effective_filter(explicit, patterns)
    assert eff2.document_id == "bsa_2023"
