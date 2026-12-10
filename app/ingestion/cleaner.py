"""Legal text cleaning utilities preserving citations, structure, and terminology."""

from __future__ import annotations

import re
import unicodedata

# Legacy KrutiDev / Gazette Hindi transliteration artifacts observed in dataset
_GAZETTE_NOISE_PATTERNS = [
    re.compile(r"^\s*vlk/kkj\.k\s*$", re.IGNORECASE),
    re.compile(r"^\s*Hkkx\s+II\s*[—\-–]?\s*\[k\.M\s+1\s*$", re.IGNORECASE),
    re.compile(r"^\s*izkf/kdkj\s+ls\s+izdkf['’]kr\s*$", re.IGNORECASE),
    re.compile(r"^\s*lañ\s+.*$", re.IGNORECASE),
    re.compile(r"^\s*bl\s+Hkkx\s+esa\s+fHkUu.*$", re.IGNORECASE),
    re.compile(r"^\s*jftLVªh\s+lañ.*$", re.IGNORECASE),
    re.compile(r"^\s*xxxGID[HE]xxx\s*$", re.IGNORECASE),
    re.compile(r"^\s*[£É®iBÉEºÆÊ´vÉxÉ\s,\[\]0-9]+$"),  # KrutiDev cover header
    re.compile(r"^[\u0900-\u097F\.\-\s0-9]+$"),  # Isolated Devanagari gazette code line (e.g. सी.जी.-डी.एल.)
]

_RUNNING_HEADER_PATTERNS = [
    re.compile(r"^\s*THE\s+CONSTITUTION\s+OF\s+INDIA\s*$", re.IGNORECASE),
    re.compile(r"^\s*\(Part\s+[IVXLC]+[A-Z]?\.\s*[—\-–].*\)\s*$", re.IGNORECASE),
    re.compile(r"^\s*\((?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh|Twelfth)\s+Schedule\)\s*$", re.IGNORECASE),
    re.compile(r"^\s*\(Appendix\s+[IVXLC]+\)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:\d+\s+)?THE\s+GAZETTE\s+OF\s+INDIA\s+EXTRAORDINARY(?:\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\[?Part\s+II\s*[—\-–]\s*Section\s+1\]?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\[?Sec\.\s*1\]?\s*$", re.IGNORECASE),
    re.compile(r"^\s*_{5,}\s*$"),
    re.compile(r"^\s*—{3,}\s*$"),
]

# Kerning splits observed in pypdf/pdf extraction of all-caps titles
_KERNING_FIXES = [
    (re.compile(r"\bBHARA\s+TIY\s+A\b"), "BHARATIYA"),
    (re.compile(r"\bSAKSHY\s+A\b"), "SAKSHYA"),
    (re.compile(r"\bADHINIY\s+AM\b"), "ADHINIYAM"),
    (re.compile(r"\bEXTRAORDINAR\s+Y\b"), "EXTRAORDINARY"),
    (re.compile(r"\bPUBLICA\s+TIONS\b"), "PUBLICATIONS"),
    (re.compile(r"\bBEHA\s+VIOUR\b"), "BEHAVIOUR"),
    (re.compile(r"\bSA\s+VINGS\b"), "SAVINGS"),
    (re.compile(r"\bP\s+AR\s+T\b"), "PART"),
    (re.compile(r"\bP\s+ART\b"), "PART"),
    (re.compile(r"\bLA\s+W\b"), "LAW"),
    (re.compile(r"\bA\s+TTACHMENT\b"), "ATTACHMENT"),
    (re.compile(r"\bTHESCHEDULE\b"), "THE SCHEDULE"),
    (re.compile(r"\bCHAPTER([IVXLC]+)\b"), r"CHAPTER \1"),
]

# Lines that intentionally start a new structural block and must NOT be joined to previous line
_STRUCTURAL_START_RE = re.compile(
    r"^(?:"
    r"PART\s+[IVXLC]+[A-Z]?\b|"
    r"CHAPTER\s+[IVXLC]+\b|"
    r"(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH|THE\s+FIRST|THE\s+SECOND|THE)\s+SCHEDULE\b|"
    r"APPENDIX\s+[IVXLC]+\b|"
    r"PREAMBLE\b|"
    r"FORM\s+No\.\s*\d+|"
    r"\d+[A-Z]{0,2}\.\s|"
    r"\d+\[\d+[A-Z]{0,2}\.\s|"
    r"\(\d+\)\s|"
    r"\([a-z]{1,2}\)\s|"
    r"\([ivxlc]+\)\s|"
    r"Provided\s+that\b|"
    r"Explanation(?:\s+\d+)?\.?[—\-–]|"
    r"Illustrations?\.?|"
    r"\[Marginal\s+Note:|"
    r"\[Footnotes?:\]|"
    r"Section:\s|"
    r"\|\s"
    r")"
)


def strip_noise_lines(text: str) -> str:
    """Remove Gazette KrutiDev noise, running headers, and bare page-number lines."""
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = unicodedata.normalize("NFKC", raw_line).rstrip()
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if any(pat.match(stripped) for pat in _GAZETTE_NOISE_PATTERNS):
            continue
        if any(pat.match(stripped) for pat in _RUNNING_HEADER_PATTERNS):
            continue
        # Remove isolated standalone numeric page-number lines (1..450)
        if re.fullmatch(r"\d{1,3}", stripped):
            continue
        # Remove gazette inline rule + header fragments
        if "THE GAZETTE OF INDIA EXTRAORDINARY" in stripped.upper():
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def fix_kerning_and_whitespace(text: str) -> str:
    """Repair PDF font kerning splits and normalize spaces without altering legal prose."""
    for pat, repl in _KERNING_FIXES:
        text = pat.sub(repl, text)
    # Collapse runs of spaces/tabs inside lines while keeping newlines
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines()]
    return "\n".join(lines)


def fix_broken_line_breaks(text: str) -> str:
    """Rejoin wrapped lines within legal paragraphs while keeping structural boundaries intact."""
    lines = text.splitlines()
    if not lines:
        return ""

    result: list[str] = []
    buffer = ""

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if buffer:
                result.append(buffer)
                buffer = ""
            continue

        if _STRUCTURAL_START_RE.match(stripped):
            if buffer:
                result.append(buffer)
                buffer = ""
            buffer = stripped
            continue

        if not buffer:
            buffer = stripped
            continue

        # Join hyphenated line-end words unless it is an em/en-dash or statutory compound hyphen
        if buffer.endswith("-") and not buffer.endswith("--"):
            # Keep hyphen for standard legal compounds like "sub-section", "co-operative", "Attorney-General"
            if re.search(r"(?:sub|co|ex|non|re|semi|quasi|pre|post|vice|anti|pro|self|inter|intra)-$", buffer, re.IGNORECASE):
                buffer = f"{buffer}{stripped}"
            else:
                buffer = f"{buffer[:-1]}{stripped}"
        elif buffer.endswith(("—", "–", ":", ";", ".")) and len(buffer) < 90 and buffer.isupper():
            # Heading followed by continuation/body
            result.append(buffer)
            buffer = stripped
        else:
            buffer = f"{buffer} {stripped}"

    if buffer:
        result.append(buffer)

    return "\n".join(result)


def clean_legal_text(text: str, preserve_lines: bool = False) -> str:
    """Full cleaning pipeline for extracted legal page text."""
    if not text:
        return ""
    text = strip_noise_lines(text)
    text = fix_kerning_and_whitespace(text)
    if not preserve_lines:
        text = fix_broken_line_breaks(text)
    # Collapse >2 consecutive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
