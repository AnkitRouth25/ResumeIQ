"""Utility to generate synthetic sample PDF resumes for testing and demo purposes.

All candidate details are strictly fictional placeholder data (example.com emails,
555-01xx reserved dummy phone numbers).
"""

from __future__ import annotations

from pathlib import Path
try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore[no-redef]


SAMPLE_RESUMES = {
    "sample_python_ml_resume.pdf": """AARAV DESHMUKH
aarav.deshmukh@example.com | +91 98000 00101 | github.com/aarav-demo | linkedin.com/in/aarav-demo

SUMMARY
Final-year Electronics and Computer Science engineering student with hands-on experience building Python backend services, NLP pipelines, and interactive data analytics dashboards. Passionate about clean software architecture and machine learning engineering.

EDUCATION
B.Tech in Electronics and Computer Science Engineering
National Institute of Demo Engineering (2022 - 2026)
CGPA: 8.7 / 10.0

TECHNICAL SKILLS
Programming: Python, SQL, C++, Bash
Libraries & ML: Pandas, NumPy, Scikit-learn, NLP, PyTorch, Plotly, Matplotlib, PyMuPDF, PyTest
Backend & Web: FastAPI, Flask, Streamlit, REST API, SQLAlchemy
Databases & Cloud: SQLite, PostgreSQL, Docker, Git, GitHub, Linux, AWS

EXPERIENCE
Machine Learning & Python Intern | DemoTech Solutions (May 2025 - Jul 2025)
- Built an automated document classification pipeline using Python, Scikit-learn, and TF-IDF, improving routing accuracy by 18% across 12,000 support tickets.
- Developed FastAPI REST endpoints integrated with PostgreSQL, reducing manual triage latency by 35%.
- Wrote 45+ unit tests in PyTest and containerized the inference service using Docker.

PROJECTS
Smart Campus Placement Analytics Platform
- Engineered an interactive Streamlit and Plotly dashboard analyzing 5 years of synthetic placement trends using Pandas and SQLite.
- Implemented ETL data cleaning scripts that reduced preprocessing time by 40%.

IoT Predictive Maintenance Classifier
- Trained Random Forest and Logistic Regression models in Scikit-learn on sensor time-series data, achieving 91% F1-score.
- Exposed real-time predictions via a Flask REST API and documented endpoints with Postman.

CERTIFICATIONS
- AWS Cloud Practitioner Essentials (2025)
- Machine Learning Specialization - Online Coursework (2024)
""",
    "sample_fullstack_resume.pdf": """MAYA KULKARNI
maya.kulkarni@example.com | +1 555-014-8820 | github.com/maya-demo

OBJECTIVE
Software Engineering graduate focused on full-stack web applications, responsive UI architecture, and scalable RESTful backend APIs.

EDUCATION
B.E. in Computer Engineering
Metro State Technical University (2022 - 2026) | GPA: 3.7 / 4.0

SKILLS
Languages: JavaScript, TypeScript, Python, SQL, HTML, CSS
Frontend: React, Next.js, Tailwind CSS, Redux, Figma
Backend: Node.js, Express.js, REST API, JWT, GraphQL
Databases & Tools: PostgreSQL, MongoDB, Git, GitHub, Docker, Postman

WORK EXPERIENCE
Full Stack Developer Intern | Orbit Web Labs (Jan 2025 - Jun 2025)
- Designed and shipped 14 reusable React and TypeScript UI components styled with Tailwind CSS, cutting page load time by 28%.
- Built Node.js and Express.js REST APIs with JWT authentication and PostgreSQL persistence serving 3,500 monthly active test users.
- Automated pull request linting and test checks using GitHub Actions.

PROJECTS
TaskFlow Collaborative Kanban App
- Created a full-stack project tracker using React, Redux, Node.js, and MongoDB with role-based access control.
- Reduced API response times by 22% by adding compound database indexes.

ExpensePulse Personal Finance Tracker
- Built responsive visualizations and CSV export features using Next.js and PostgreSQL.

CERTIFICATIONS
- Meta Front-End Developer Certificate (2024)
""",
    "sample_early_career_sparse.pdf": """ROHAN MEHTA
rohan.mehta@example.com

EDUCATION
B.Tech in Electronics Engineering (2022 - 2026)

SKILLS
Java, SQL, HTML, CSS, Git, Excel

PROJECTS
Student Attendance App
- Worked on a basic website for attendance tracking using HTML and CSS.
- Responsible for creating database tables in MySQL.

Library Management System
- Helped with Java console code for book records.
""",
}


def generate_pdf_from_text(text: str, output_path: Path) -> None:
    """Render clean, readable text onto a standard Letter PDF using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)  # US Letter
    margin_x = 50
    y = 50
    line_height = 14

    for raw_line in text.strip().splitlines():
        line = raw_line.rstrip()
        if y > 740:
            page = doc.new_page(width=612, height=792)
            y = 50

        if not line:
            y += 7
            continue

        is_heading = line.isupper() and len(line) <= 45 and "@" not in line
        fontsize = 11.5 if is_heading else 9.8
        fontname = "helv"

        # Wrap long lines cleanly so text never clips off the page
        max_chars = 86 if not is_heading else 60
        words = line.split(" ")
        wrapped_lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    wrapped_lines.append(current)
                current = word
        if current:
            wrapped_lines.append(current)

        for chunk in wrapped_lines:
            if y > 740:
                page = doc.new_page(width=612, height=792)
                y = 50
            page.insert_text(
                (margin_x, y),
                chunk,
                fontsize=fontsize,
                fontname=fontname,
                color=(0.08, 0.1, 0.14),
            )
            y += line_height

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    doc.close()


def generate_all_samples(target_dir: Path | None = None) -> list[Path]:
    """Generate all synthetic sample PDF resumes and return created paths."""
    base_dir = target_dir or (Path(__file__).resolve().parent / "sample_resumes")
    created: list[Path] = []
    for filename, content in SAMPLE_RESUMES.items():
        path = base_dir / filename
        generate_pdf_from_text(content, path)
        created.append(path)
    return created


if __name__ == "__main__":
    paths = generate_all_samples()
    for p in paths:
        print(f"Generated: {p}")
