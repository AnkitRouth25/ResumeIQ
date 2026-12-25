"""Page 7: About ResumeIQ — Architecture, NLP/ML Methodology & Tech Stack."""

from __future__ import annotations

import streamlit as st

from modules.ui_components import render_page_header, setup_page

setup_page(title="About Project", icon="ℹ️")

render_page_header(
    title="About ResumeIQ",
    subtitle=(
        "Portfolio-grade Python, NLP, Machine Learning, and Software Engineering project built for "
        "final-year Electronics & Computer Science campus placement readiness."
    ),
    badge="100% Local • Transparent Logic",
)

c1, c2 = st.columns([1.4, 1.0])

with c1:
    st.markdown(
        """
        ### Project Objective
        **ResumeIQ** is an end-to-end resume intelligence and job-matching platform designed to help
        engineering students and job seekers systematically evaluate their PDF resumes against real
        job descriptions. Every score, skill classification, and recommendation is generated locally
        with transparent, explainable Python algorithms — no black-box API calls and no fabricated insights.

        ### Core NLP & Machine Learning Pipeline
        1. **PDF Ingestion & Validation (`PyMuPDF`)**
           - Validates file extension (`.pdf`), upload size limit, non-emptiness, and PDF binary header (`%PDF-`).
           - Extracts text in natural reading order via `pymupdf` while safely rejecting corrupted, encrypted, or image-only PDFs.
        2. **Structured Information Extraction (`re` + NLP Heuristics)**
           - Identifies candidate name, email, phone, profile links, and standard sections (`Education`, `Experience`, `Projects`, `Skills`, `Certifications`, `Summary`).
           - Strictly preserves data integrity: fields that cannot be reliably extracted are surfaced as *Not detected* rather than guessed.
        3. **Boundary-Safe Technical Skill Extraction (`Regex Taxonomy`)**
           - Uses a curated 6-category JSON taxonomy (`Programming`, `Database`, `Cloud`, `Frontend`, `Backend`, `Tools`) with canonical alias normalization (e.g., `sklearn` → `Scikit-learn`, `postgres` → `PostgreSQL`).
           - Handles edge-case technical tokens (`C`, `C++`, `C#`, `R`, `Go`, `Node.js`, `CI/CD`) with lookaround regex boundaries and context verification to avoid substring false positives.
        4. **Job Description Similarity (`Scikit-learn TF-IDF + Cosine Similarity`)**
           - Preprocesses both resume and job description texts with domain-aware token preservation (`c++` → `cpp`, `ci/cd` → `cicd`, `tf-idf` → `tfidf`).
           - Vectorizes unigrams and bigrams with sublinear TF scaling (`TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)`) and computes cosine similarity.
           - Combines **60% exact skill overlap** + **40% TF-IDF cosine similarity** into a transparent composite compatibility score while displaying both components separately.
        5. **ATS Compatibility Heuristic (`5-Dimension Weighted Audit`)**
           - Evaluates Contact Info (15 pts), Essential & Recommended Sections (25 pts), Technical Keyword Depth (25 pts), Impact & Quantified Achievements (20 pts), and Formatting/Length (15 pts).
           - Explicitly labeled as an estimated heuristic score rather than a proprietary commercial ATS score.
        6. **Transparent Job Role Recommendations**
           - Scores all 7 engineering tracks using a deterministic formula:
             `Role Score = 0.65 × Core Skill Coverage + 0.35 × Supporting Skill Coverage`.
        """
    )

with c2:
    st.markdown(
        """
        ### Technology Stack
        | Layer | Technology |
        | :--- | :--- |
        | **Language** | Python 3.11+ |
        | **Frontend UI** | Streamlit + Custom CSS |
        | **PDF Parsing** | PyMuPDF (`pymupdf`) |
        | **NLP & ML** | Scikit-learn (TF-IDF, Cosine Similarity), `re` |
        | **Data Processing** | Pandas, NumPy |
        | **Visualizations** | Plotly (Gauges, Radar, Grouped/Stacked Bars) |
        | **Database** | SQLite3 with Foreign Keys & Indexes |
        | **Testing** | PyTest Unit Test Suite |

        ### SQLite Schema Overview
        - `resumes` — Parsed resume metadata, contact info, raw text, and structured JSON.
        - `resume_skills` — Normalized skill rows (`skill_name`, `category`, `mention_count`) linked by FK (`ON DELETE CASCADE`).
        - `ats_analyses` — Itemized 5-dimension ATS scores, missing sections, diagnostics, and improvement tips.
        - `job_descriptions` — Saved job descriptions and their extracted required skills.
        - `job_matches` — Composite score, TF-IDF cosine similarity, skill match %, and matching/missing/additional skill sets.

        ### Privacy & Local Execution
        - Runs 100% locally on your machine with zero external API keys required.
        - All bundled sample resumes and job descriptions use strictly fictional placeholder data.
        """
    )
