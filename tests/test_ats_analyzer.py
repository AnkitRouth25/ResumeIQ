"""Unit tests for the transparent ATS compatibility analyzer."""

from __future__ import annotations

import pytest

from modules.ats_analyzer import ATS_DISCLAIMER, ATSAnalyzer
from modules.resume_parser import ResumeParser


@pytest.fixture
def parser() -> ResumeParser:
    return ResumeParser()


@pytest.fixture
def analyzer() -> ATSAnalyzer:
    return ATSAnalyzer()


def test_strong_resume_scores_significantly_higher_than_sparse(
    parser: ResumeParser, analyzer: ATSAnalyzer
) -> None:
    strong_text = """
    AARAV DESHMUKH
    aarav.demo@example.com | +91 98000 00101 | github.com/aarav-demo

    SUMMARY
    Final-year Electronics and Computer Science student building Python, FastAPI, and ML systems.

    EDUCATION
    B.Tech in Electronics & Computer Science (2022 - 2026) | CGPA: 8.8

    EXPERIENCE
    ML Intern | DemoCorp (May 2025 - Jul 2025)
    - Engineered a Scikit-learn NLP pipeline processing 15,000+ tickets, improving accuracy by 21%.
    - Deployed FastAPI REST APIs with PostgreSQL and Docker, reducing latency by 35%.
    - Automated CI/CD test suites with 50+ PyTest cases.

    PROJECTS
    Placement Analytics Platform
    - Built interactive Plotly and Streamlit dashboard using Pandas and SQLite across 5,000 records.
    - Optimized ETL workflows reducing runtime by 40%.

    SKILLS
    Python, SQL, C++, FastAPI, Flask, PostgreSQL, SQLite, Docker, AWS, Git, Pandas, NumPy, Scikit-learn, PyTest

    CERTIFICATIONS
    - AWS Cloud Practitioner (2025)
    """
    sparse_text = """
    ROHAN MEHTA
    PROJECTS
    - Worked on a small app.
    - Responsible for basic html page.
    """

    strong_ats = analyzer.analyze(parser.parse_text(strong_text, filename="strong.pdf"))
    sparse_ats = analyzer.analyze(parser.parse_text(sparse_text, filename="sparse.pdf"))

    assert 0 <= strong_ats.total_score <= 100
    assert 0 <= sparse_ats.total_score <= 100
    assert strong_ats.total_score >= 80
    assert sparse_ats.total_score < 45
    assert strong_ats.total_score > sparse_ats.total_score + 35
    assert "education" in sparse_ats.missing_sections
    assert "skills" in sparse_ats.missing_sections
    assert len(strong_ats.quantified_metrics) >= 4
    assert "worked on" in sparse_ats.weak_phrases
    assert strong_ats.disclaimer == ATS_DISCLAIMER
    assert "NOT an official score" in strong_ats.disclaimer
