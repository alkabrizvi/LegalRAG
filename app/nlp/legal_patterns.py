"""Regex-based legal pattern recognition for Indian constitutional and statutory queries."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# Section & Article patterns
_SECTION_RE = re.compile(
    r"\b(?:sections?|secs?\.?|u/s|s\.)\s*(\d+[A-Z]{0,2})(?:\s*\((\d+[A-Z]?)\))?(?:\s*\(([a-z]{1,2})\))?",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(
    r"\b(?:articles?|arts?\.?)\s*(\d+[A-Z]{0,2})(?:\s*\((\d+[A-Z]?)\))?(?:\s*\(([a-z]{1,2})\))?",
    re.IGNORECASE,
)
_SUBSECTION_RE = re.compile(r"(?:sub-?sections?\s*)?\((\d+[A-Z]?)\)", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"(?:(?:sub-?)?clauses?\s*)?\(([a-z]{1,2}|[ivxlc]{1,5})\)", re.IGNORECASE)

# Legal Act recognition & canonical mapping
_ACT_ALIASES: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(r"\b(?:constitution(?:\s+of\s+india)?|coi|constitutional)\b", re.IGNORECASE),
        "Constitution of India",
        "constitution_of_india",
    ),
    (
        re.compile(
            r"\b(?:bnss|bharatiya\s+nagarik\s+suraksha\s+sanhita|nagarik\s+suraksha\s+sanhita)\b",
            re.IGNORECASE,
        ),
        "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "bnss_2023",
    ),
    (
        re.compile(
            r"\b(?:bsa|bharatiya\s+sakshya\s+adhiniyam|sakshya\s+adhiniyam)\b",
            re.IGNORECASE,
        ),
        "Bharatiya Sakshya Adhiniyam, 2023",
        "bsa_2023",
    ),
    (
        re.compile(r"\b(?:indian\s+evidence\s+act(?:\s*,?\s*1872)?)\b", re.IGNORECASE),
        "Indian Evidence Act, 1872",
        "",
    ),
    (
        re.compile(r"\b(?:code\s+of\s+criminal\s+procedure|cr\.?p\.?c\.?)\b", re.IGNORECASE),
        "Code of Criminal Procedure",
        "",
    ),
    (
        re.compile(r"\b(?:bharatiya\s+nyaya\s+sanhita|bns)\b", re.IGNORECASE),
        "Bharatiya Nyaya Sanhita, 2023",
        "",
    ),
]

# Case citations (Indian reporters & neutral citations)
_CASE_CITATION_RE = re.compile(
    r"\b(?:"
    r"AIR\s+\d{4}\s+[A-Z]{2,5}\s+\d+|"
    r"\(\d{4}\)\s+\d+\s+SCC\s+\d+|"
    r"\d{4}\s+SCC\s+OnLine\s+[A-Z]{2,5}\s+\d+|"
    r"\d{4}\s+Cri\.?\s*L\.?J\.?\s+\d+|"
    r"[A-Z][A-Za-z.\s]{2,40}\s+v\.?\s+[A-Z][A-Za-z.\s]{2,40}"
    r")\b"
)

# Years, dates, and statutory identifiers
_YEAR_RE = re.compile(r"\b(18\d{2}|19\d{2}|20[0-2]\d)\b")
_DATE_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December),?\s+\d{4}|"
    r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
    r")\b",
    re.IGNORECASE,
)
_DOC_ID_RE = re.compile(
    r"\b(?:"
    r"(?:Act\s+)?No\.?\s*\d+\s+of\s+\d{4}|"
    r"C\.O\.\s*\d+|"
    r"G\.S\.R\.\s*\d+\([A-Z]\)|"
    r"Form\s+No\.?\s*\d+|"
    r"\d+\s+of\s+\d{4}"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class LegalPatternResult:
    """Structured legal entities extracted from a user query or legal passage."""

    sections: list[str] = field(default_factory=list)
    articles: list[str] = field(default_factory=list)
    subsections: list[str] = field(default_factory=list)
    clauses: list[str] = field(default_factory=list)
    legal_acts: list[str] = field(default_factory=list)
    inferred_document_ids: list[str] = field(default_factory=list)
    case_citations: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    document_identifiers: list[str] = field(default_factory=list)
    expanded_query: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _dedupe_keep_order(items: list) -> list:
    seen: set = set()
    out: list = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def extract_legal_patterns(text: str) -> LegalPatternResult:
    """Detect legal references, Act names, citations, years, dates, and identifiers."""
    if not text:
        return LegalPatternResult()

    sections: list[str] = []
    subsections: list[str] = []
    clauses: list[str] = []

    for m in _SECTION_RE.finditer(text):
        sections.append(m.group(1).upper())
        if m.group(2):
            subsections.append(f"({m.group(2)})")
        if m.group(3):
            clauses.append(f"({m.group(3).lower()})")

    articles: list[str] = []
    for m in _ARTICLE_RE.finditer(text):
        articles.append(m.group(1).upper())
        if m.group(2):
            subsections.append(f"({m.group(2)})")
        if m.group(3):
            clauses.append(f"({m.group(3).lower()})")

    for m in _SUBSECTION_RE.finditer(text):
        subsections.append(f"({m.group(1)})")

    for m in _CLAUSE_RE.finditer(text):
        val = m.group(1).lower()
        if not val.isdigit():
            clauses.append(f"({val})")

    legal_acts: list[str] = []
    inferred_doc_ids: list[str] = []
    for pat, act_name, doc_id in _ACT_ALIASES:
        if pat.search(text):
            legal_acts.append(act_name)
            if doc_id:
                inferred_doc_ids.append(doc_id)

    # Heuristic: if Article is explicitly mentioned without another Act, hint Constitution
    if articles and "constitution_of_india" not in inferred_doc_ids and not inferred_doc_ids:
        inferred_doc_ids.append("constitution_of_india")

    case_citations = [m.group(0).strip() for m in _CASE_CITATION_RE.finditer(text)]
    years = [int(m.group(1)) for m in _YEAR_RE.finditer(text)]
    dates = [m.group(0).strip() for m in _DATE_RE.finditer(text)]
    doc_ids = [m.group(0).strip() for m in _DOC_ID_RE.finditer(text)]

    # Build expanded query for BM25 / semantic search without altering user intent
    expansions: list[str] = [text.strip()]
    for act in _dedupe_keep_order(legal_acts):
        if act.lower() not in text.lower():
            expansions.append(act)
    for sec in _dedupe_keep_order(sections):
        expansions.append(f"Section {sec}")
    for art in _dedupe_keep_order(articles):
        expansions.append(f"Article {art}")

    return LegalPatternResult(
        sections=_dedupe_keep_order(sections),
        articles=_dedupe_keep_order(articles),
        subsections=_dedupe_keep_order(subsections),
        clauses=_dedupe_keep_order(clauses),
        legal_acts=_dedupe_keep_order(legal_acts),
        inferred_document_ids=_dedupe_keep_order(inferred_doc_ids),
        case_citations=_dedupe_keep_order(case_citations),
        years=_dedupe_keep_order(years),
        dates=_dedupe_keep_order(dates),
        document_identifiers=_dedupe_keep_order(doc_ids),
        expanded_query=" ".join(expansions),
    )
