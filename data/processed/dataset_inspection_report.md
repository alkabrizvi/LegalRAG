# Dataset Inspection Report

**Workspace:** `d:\rag`  
**Raw Dataset Directory:** `data/raw/` (copied from original PDFs in `d:\rag\` while preserving all original files untouched)

---

## 1. Inventory & File Formats

| File | Format | Size (bytes) | Size (MB) | Pages | Extractable Text | Scanned Pages |
|---|---|---:|---:|---:|---|---|
| `Constitution.pdf` | PDF | 2,413,611 | 2.30 MB | 402 | Yes (100% — min 187, avg 2,161.6 chars/page) | 0 |
| `bnss2023.pdf` | PDF | 2,033,181 | 1.94 MB | 249 | Yes (100% — min 1,028, avg 3,442.2 chars/page) | 0 |
| `bsa2023.pdf` | PDF | 670,370 | 0.64 MB | 47 | Yes (100% — min 1,434, avg 3,616.6 chars/page) | 0 |
| **Total** | **3 PDFs** | **5,117,162** | **4.88 MB** | **698** | **698 / 698 pages extractable** | **0** |

*Note:* Upon initial inspection, `data/raw/` was empty and the three PDFs resided in `d:\rag\`. All three PDFs were copied into `data/raw/` without modifying or deleting the original files.

---

## 2. Embedded PDF Metadata

- **`Constitution.pdf`**: `{'/Producer': 'iLovePDF', '/ModDate': 'D:20240701112033Z'}`
- **`bnss2023.pdf`**: `{'/CreationDate': "D:20231225214627+05'30'", '/Producer': 'iTextSharp™ 5.5.13.1 ©2000-2019 iText Group NV (AGPL-version)', '/ModDate': "D:20231225214828+05'30'"}`
- **`bsa2023.pdf`**: `{'/Producer': 'cairo 1.17.4 (https://cairographics.org)', '/Creator': 'Mozilla Firefox 124.0.1', '/CreationDate': "D:20240401120731+05'30'"}`

Embedded PDF metadata lacks legal domain attributes (Act name, enactment year, document type, parts/chapters/sections), so structured legal metadata must be extracted from document content and filenames.

---

## 3. Document-by-Document Structural Analysis

### A. `Constitution.pdf` — *The Constitution of India [As on 1st May, 2024]*
- **Publisher / Source:** Ministry of Law and Justice, Legislative Department (Official Languages Wing), Sixth Pocket Size Edition (2024).
- **Front Matter (PDF pages 1–31):**
  - Page 1: Cover page containing legacy KrutiDev-encoded Hindi (`£ÉÉ®iÉ BÉEÉ ºÉÆÉÊ´ÉvÉÉxÉ`) alongside English title.
  - Page 2: Preface (mentions amendments up to the Constitution (One Hundred and Sixth Amendment) Act, 2023).
  - Page 3: List of Abbreviations (`Art.`, `Cl.`, `C.O.`, `Ins.`, `Subs.`, etc.).
  - Pages 4–31: Table of Contents (`CONTENTS`, Roman-numbered `(i)`–`(xxviii)`).
- **Body (PDF pages 32–402):**
  - Page 32: **PREAMBLE**.
  - Pages 33–288 (approx.): **Parts I–XXII** (with sub-parts such as `PART IVA`, `PART IXA`, `PART IXB`, `PART XIVA`), **Chapters** inside Parts, and **Articles 1–395** (including lettered articles like `21A`, `51A`, `243A`–`243ZT`, `300A`, `394A`), clauses `(1)`, `(2)`, sub-clauses `(a)`, `(b)`, `(i)`, `(ii)`, provisos, explanations.
  - Pages 289–387 (approx.): **First through Twelfth Schedules** (including Seventh Schedule Lists I, II, III).
  - Pages 388–402: **Appendices I–III** (100th Amendment Act, J&K Order 2019, Declaration under Art. 370(3)).
- **Layout & Artifacts:**
  - Running header on body pages (`y0 < 210`): `THE CONSTITUTION OF INDIA`, `(Part X.—...)` or `(Seventh Schedule)`, and logical page number (offset ~31 from PDF page).
  - Amendment footnotes at bottom of pages below `______________________________________________` (`1. Subs. by...`, `2. Ins. by...`) and inline superscript-like markers (`1[150. ...]`).

### B. `bnss2023.pdf` — *The Bharatiya Nagarik Suraksha Sanhita, 2023* (Act No. 46 of 2023)
- **Publisher / Source:** Gazette of India Extraordinary, Part II — Section 1, No. 54, dated 25th December, 2023.
- **Structure (249 PDF pages):**
  - Page 1: Gazette masthead (contains legacy KrutiDev transliterated Hindi lines such as `vlk/kkj.k`, `Hkkx II`, `izkf/kdkj ls izdkf'kr`, `xxxGIDHxxx`, `xxxGIDExxx`), enacting formula, and **CHAPTER I PRELIMINARY** (Section 1).
  - Body (Pages 1–157): **Chapters I–XXXIX**, **Sections 1–531**, with subsections `(1)`, `(2)`, clauses `(a)`, `(b)`, sub-clauses `(i)`, `(ii)`, provisos (`Provided that`), and `Explanation.—`.
  - **First Schedule (Pages 158–189):** Multi-page **6-column structured table** of offences (`1: Section | 2: Offence | 3: Punishment | 4: Cognizable or non-cognizable | 5: Bailable or non-bailable | 6: By what Court triable`).
  - **Second Schedule (Pages 190–249):** **Forms No. 1–58** (summons, warrants, bonds, proclamations) with section cross-references (`(See section ...)`).
- **Layout & Artifacts:**
  - Running header (`y0 < 65`): `<page_no> THE GAZETTE OF INDIA EXTRAORDINARY [Part II—...` or `SEC. 1] THE GAZETTE OF INDIA EXTRAORDINARY <page_no>`.
  - Marginal side-notes (`x0 < 112` or `x0 > 480`) containing section short titles (e.g., `Sentences which High Courts and Sessions Judges may pass.`).
  - Occasional kerning splits in `pypdf` (`BHARA TIY A`) that `pymupdf` extracts cleanly.

### C. `bsa2023.pdf` — *The Bharatiya Sakshya Adhiniyam, 2023* (Act No. 47 of 2023)
- **Publisher / Source:** Gazette of India Extraordinary, Part II — Section 1, No. 55, dated 25th December, 2023 (printed via Firefox/Cairo).
- **Structure (47 PDF pages):**
  - **Parts I–IV** (`PART I` to `PART IV`), **Chapters I–XII**, **Sections 1–170**, with subsections `(1)`, `(2)`, clauses `(a)`, `(b)`, `Illustrations.`, `Explanation`, and `Provided that`.
  - **The Schedule (Pages 46–47):** Certificate under `section 63(4)(c)` (Electronic/Digital Record Certificate — `PART A` Party, `PART B` Expert).
- **Layout & Artifacts:**
  - Because `bsa2023.pdf` was generated via Firefox/Cairo, `pymupdf` default `get_text("text")` omits spaces around some italicized words (`Aundertakes`, `B suesAfor`, `THESCHEDULE`), whereas `pypdf` preserves word spacing cleanly (with occasional kerning splits on all-caps headings like `P AR T I`, `BHARA TIY A`).
  - Running Gazette header (`y0 < 80`) and Page 1 Gazette masthead appearing in mid/late stream order.
  - Marginal side-notes (`x0 < 112` or `x0 > 480`, e.g., `No new trial for improper admission or rejection of evidence.`, `1 of 1872.`) extracted out of reading order unless spatially separated.

---

## 4. Pipeline Design Implications

1. **Dual-Engine Coordinate-Aware Extraction:**
   - Use **PyMuPDF (`pymupdf`)** for `Constitution.pdf` and `bnss2023.pdf` (clean text + bounding-box separation of headers, footnotes, marginal side-notes, and `find_tables()` for BNSS First Schedule tables).
   - Use **pypdf** with coordinate-aware `visitor_text` filtering (plus `PyPDFLoader` / `PyMuPDFLoader` LangChain integration) for `bsa2023.pdf` so word spacing around italicized illustrations is preserved while headers/marginal notes are cleanly separated and paired by vertical position (`y`).
2. **Noise & Artifact Cleaning:**
   - Strip legacy KrutiDev Hindi transliteration artifacts (`vlk/kkj.k`, `£ÉÉ®iÉ...`, `xxxGIDHxxx`, `xxxGIDExxx`), running headers (`THE GAZETTE OF INDIA EXTRAORDINARY`, `THE CONSTITUTION OF INDIA`), separator rules (`_____`), and fix broken line wraps while preserving section boundaries, numbered lists, provisos, illustrations, and footnotes.
   - Skip Table of Contents pages in `Constitution.pdf` (pages 4–31) from main chunk indexing so TOC lines do not pollute semantic/BM25 retrieval, while preserving front matter metadata.
3. **Hierarchy & Metadata:**
   - Model `Document → Part / Schedule → Chapter → Section / Article → Subsection / Clause` with deterministic chunk IDs and parent-child links (`parent_chunk_id`).
