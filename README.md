# ResumeIQ — AI-Powered Resume Analyzer & Job Recommendation System

**ResumeIQ** is a modular, production-style Python web application built for engineering students and job seekers preparing for technical interviews and campus placements. It combines **PDF text extraction (PyMuPDF)**, **NLP text preprocessing**, **boundary-safe regex skill extraction**, **Scikit-learn TF-IDF + Cosine Similarity matching**, **transparent ATS heuristic auditing**, **interactive Plotly visualizations**, and **SQLite persistence** inside a clean SaaS-style Streamlit dashboard.

> **100% Local & Transparent:** ResumeIQ runs completely locally with zero paid external AI API dependencies. Every ATS score, skill gap, and role recommendation is computed deterministically using inspectable Python, NLP, and ML logic.

---

## Core Features

### 1. PDF Resume Upload & Information Extraction
- Accepts `.pdf` resumes with strict validation (extension check, size limit, empty/corrupted/encrypted PDF detection, and `%PDF-` header verification).
- Extracts text in natural reading order using **PyMuPDF (`pymupdf`)**.
- Extracts structured fields **only when present** (never invents missing values):
  - Candidate Name, Email, Phone Number, and GitHub/LinkedIn Links
  - Education, Work Experience / Internships, Projects, and Certifications
  - Technical Skills grouped across 6 engineering categories

### 2. Transparent ATS Compatibility Analyzer
- Evaluates resumes across **5 weighted dimensions** (total score out of 100):
  - Contact Information Completeness (15 pts)
  - Essential & Recommended Sections Coverage (25 pts)
  - Technical Keyword & Skill Depth (25 pts)
  - Content Quality & Quantified Impact (20 pts — measurable metrics, strong action verbs, passive phrase detection, bullet usage)
  - Formatting & Length Heuristics (15 pts — page count, word count range, extractability)
- Includes an explicit disclaimer noting that this is an **estimated local heuristic score**, not an official score from commercial ATS software (Workday, Greenhouse, Taleo, etc.).

### 3. Job Description Matcher (TF-IDF + Cosine Similarity)
- Paste any job description or load one of the 5 built-in sample job descriptions (*Python Developer, Data Analyst, Java Developer, Machine Learning Engineer, Cloud Engineer*).
- Computes both **Scikit-learn TF-IDF Cosine Similarity** and **Technical Skill Alignment %**, plus a transparent **Composite Match Score**.
- Classifies skills into **Matching Skills**, **Missing Skills**, and **Additional Skills**, highlights top TF-IDF weighted JD keywords, and generates role-tailored improvement suggestions.

### 4. Categorized Skill Gap Analyzer
- Benchmarks a candidate's resume against any of the **7 target engineering roles** or any **saved Job Description**.
- Groups present vs. missing skills across 6 categories:
  1. `Programming Languages`
  2. `Databases & Storage`
  3. `Cloud & DevOps`
  4. `Frontend & UI`
  5. `Backend & APIs`
  6. `Data, ML & Developer Tools`
- Renders an interactive **Plotly Radar Chart**, stacked category chart, and prioritized upskilling roadmap.

### 5. Transparent Job Role Recommendations
- Evaluates extracted skills against 7 software & data engineering tracks:
  - **Python Developer**
  - **Java Developer**
  - **Data Analyst**
  - **Machine Learning Engineer**
  - **Backend Developer**
  - **Full Stack Developer**
  - **Cloud Engineer**
- Explains every recommendation transparently by showing matched/missing core and supporting skills.

### 6. Actionable Local Improvement Engine
- Detects missing sections, weak project descriptions, missing measurable metrics, passive phrasing (`worked on`, `responsible for`), missing developer links, and JD-specific skill gaps — prioritized into **High**, **Medium**, and **Low** actions.

### 7. SQLite Analytics Dashboard & Full CRUD History
- Tracks total resumes analyzed, latest & average ATS score, average job match score, top frequently identified skills, and recent analysis/match history.
- Supports searching, inspecting, switching active resumes, exporting CSV/JSON reports, and cascade-deleting records.

---

## Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Modular application architecture |
| **Frontend** | Streamlit + Custom CSS | Multi-page SaaS dashboard & responsive UI |
| **PDF Extraction** | PyMuPDF (`pymupdf`) | Fast, reliable PDF text and page extraction |
| **NLP & ML** | Scikit-learn, Python `re` | TF-IDF vectorization, Cosine Similarity, regex skill taxonomy |
| **Data Processing** | Pandas, NumPy | Structured tabular aggregations & CSV exports |
| **Visualizations** | Plotly | Interactive gauges, radar charts, grouped & stacked bar charts |
| **Database** | SQLite3 | Relational persistence with foreign keys & indexes |
| **Testing** | PyTest | Automated unit tests across all core modules |

---

## Project Architecture

```text
ResumeIQ/
├── app.py                              # Main Streamlit entrypoint & workspace hub
├── requirements.txt                    # Pinned Python dependencies
├── README.md                           # Documentation & ML/NLP methodology
├── .gitignore                          # Git ignore rules
├── .streamlit/
│   └── config.toml                     # Streamlit theme & server configuration
│
├── pages/
│   ├── 1_Dashboard.py                  # Executive KPIs, top skills, ATS trend & recent logs
│   ├── 2_Resume_Analyzer.py            # PDF upload, extraction, ATS audit & improvement tips
│   ├── 3_Job_Matcher.py                # JD matching (TF-IDF + Cosine Similarity)
│   ├── 4_Skill_Gap.py                  # 6-category skill gap radar & learning roadmap
│   ├── 5_Job_Recommendations.py        # Weighted 7-role recommender & breakdown
│   ├── 6_Analysis_History.py           # SQLite CRUD browser, CSV export & deletion
│   └── 7_About.py                      # Architecture & ML/NLP documentation page
│
├── modules/
│   ├── config.py                       # Paths, env-var configuration & design tokens
│   ├── text_preprocessor.py            # Unicode cleanup, tech-aware tokenization, metric/verb regex
│   ├── resume_parser.py                # PDF validation, PyMuPDF extraction & section parsing
│   ├── skill_extractor.py              # Boundary-safe regex skill extraction & 6-domain categorization
│   ├── ats_analyzer.py                 # 5-dimension transparent ATS compatibility scoring
│   ├── job_matcher.py                  # Scikit-learn TF-IDF + Cosine Similarity & skill overlap
│   ├── recommendation_engine.py        # Weighted role scoring, skill gap & local suggestion engine
│   ├── database.py                     # SQLite schema, transactions, CRUD & dashboard queries
│   └── ui_components.py                # Reusable SaaS cards, gauges, chips & service caching
│
├── data/
│   ├── skills_taxonomy.json            # Curated 6-category skill dictionary with aliases & tips
│   ├── job_roles.json                  # Weighted core/supporting profiles for 7 engineering roles
│   ├── sample_jds.json                 # 5 realistic sample job descriptions
│   ├── generate_samples.py             # Generates synthetic sample PDF resumes via PyMuPDF
│   └── sample_resumes/                 # Synthetic fictional PDF resumes for testing/demo
│
├── assets/
│   └── style.css                       # Clean SaaS dashboard styling & typography
│
└── tests/
    ├── test_resume_parser.py           # PDF validation, extraction & non-hallucination tests
    ├── test_skill_extractor.py         # Alias normalization & false-positive boundary tests
    ├── test_ats_analyzer.py            # ATS scoring differentiation & disclaimer tests
    ├── test_job_matcher.py             # TF-IDF similarity & set-partitioning tests
    ├── test_recommendation_engine.py   # Role ranking, skill gap & suggestion engine tests
    └── test_database.py                # SQLite CRUD, aggregations & cascade delete tests
```

---

## ML & NLP Logic Explained

### 1. Domain-Aware NLP Preprocessing (`modules/text_preprocessor.py`)
Standard tokenizers strip punctuation, destroying critical engineering tokens such as `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, and `TF-IDF`. ResumeIQ normalizes these symbols into canonical tokens (`cpp`, `csharp`, `nodejs`, `cicd`, `tfidf`) before vectorization, removes URLs/emails to avoid noise, and applies a domain-tuned stopword list that preserves valid short language identifiers.

### 2. Boundary-Safe Regex Skill Extraction (`modules/skill_extractor.py`)
Each skill in `data/skills_taxonomy.json` includes a canonical name, category, and alias list (e.g., `sklearn` → `Scikit-learn`, `postgres` → `PostgreSQL`, `k8s` → `Kubernetes`). Lookaround regex patterns (`(?<![A-Za-z0-9_])...(?![A-Za-z0-9_])`) prevent substring false positives (such as matching `Java` inside `JavaScript`), while single-letter languages (`C`, `R`) require technical listing context verification so prose like `"Grade C"` is ignored.

### 3. TF-IDF + Cosine Similarity (`modules/job_matcher.py`)
Both the preprocessed resume and job description are converted into numerical vectors using Scikit-learn's `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)`. Cosine similarity measures the angular alignment between the two document vectors:

$$\text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$

To ensure both semantic wording and concrete required technologies are rewarded fairly, ResumeIQ computes a transparent composite compatibility score while displaying both sub-scores independently:

$$\text{Composite Match Score} = 0.60 \times \text{Skill Alignment \%} + 0.40 \times \text{TF-IDF Cosine Similarity \%}$$

### 4. Deterministic Role Recommendation Formula (`modules/recommendation_engine.py`)
Each of the 7 roles defines `core_skills` and `supporting_skills`:

$$\text{Role Fit Score} = 0.65 \times \left(\frac{|\text{Matched Core}|}{|\text{Total Core}|} \times 100\right) + 0.35 \times \left(\frac{|\text{Matched Supporting}|}{|\text{Total Supporting}|} \times 100\right)$$

---

## Installation & Setup

### Prerequisites
- Python **3.11+** installed
- `pip` package manager

### 1. Clone or Navigate to the Project Folder
```powershell
cd "c:\Users\ABHISHEK\OneDrive\Desktop\Resume Analyzer"
```

### 2. (Recommended) Create & Activate a Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. (Optional) Regenerate Synthetic Sample PDF Resumes
```powershell
python data/generate_samples.py
```

---

## How to Run the Application

Start the Streamlit server locally:

```powershell
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

### Optional Environment Variables
| Variable | Default | Description |
| :--- | :--- | :--- |
| `RESUMEIQ_DB_PATH` | `data/resumeiq.db` | Custom path for the SQLite database file |
| `RESUMEIQ_MAX_PDF_MB` | `5.0` | Maximum allowed PDF upload size in megabytes |

---

## Running Automated Unit Tests

Run the full PyTest suite across all core modules:

```powershell
python -m pytest -v
```

---

## Screenshots

> Add screenshots of your local running instance to `assets/screenshots/` when showcasing on GitHub or during campus placement interviews.

- **Dashboard**: KPI summary cards, Most Frequently Identified Skills chart, ATS Score History, and Recent Analyses.
- **Resume Analyzer**: Candidate profile extraction cards, ATS Compatibility Gauge + 5-dimension bar breakdown, Categorized Skills, and Prioritized Suggestions.
- **Job Matcher**: Composite Compatibility Gauge, TF-IDF vs Skill Alignment breakdown, Matching/Missing/Additional skill chips, and Top JD Keywords table.
- **Skill Gap Analysis**: 6-Domain Readiness Radar Chart, Present vs Missing stacked chart, and Prioritized Learning Roadmap.
- **Job Recommendations**: Top 3 Role Cards, 7-Role horizontal comparison chart, and transparent Core/Supporting skill breakdown.

---

## Future Improvements

- **OCR Fallback (Tesseract / EasyOCR):** Support scanned image-only PDF resumes in addition to selectable-text PDFs.
- **Sentence-Embedding Semantic Matching:** Optional local Sentence-Transformers integration to complement TF-IDF lexical matching with deeper semantic similarity.
- **DOCX Upload Support:** Extend parser to support `.docx` resumes alongside `.pdf`.
- **Resume Version Comparison:** Side-by-side diff view tracking ATS and JD score improvements between resume revisions.
- **PDF Report Export:** Generate formatted PDF feedback sheets for sharing with placement mentors.
