"""Unit tests for SQLite database initialization, CRUD operations, and aggregations."""

from __future__ import annotations

from pathlib import Path
import pytest

from modules.ats_analyzer import ATSAnalyzer
from modules.database import DatabaseManager
from modules.job_matcher import JobMatcher
from modules.resume_parser import ResumeParser


@pytest.fixture
def temp_db(tmp_path: Path) -> DatabaseManager:
    return DatabaseManager(db_path=tmp_path / "test_resumeiq.db")


SAMPLE_TEXT = """
AARAV DESHMUKH
aarav@example.com | +91 98000 00101 | github.com/aarav-demo

EDUCATION
B.Tech in Electronics and Computer Science (2022 - 2026)

EXPERIENCE
Python Intern | DemoTech (2025)
- Built FastAPI services with PostgreSQL improving throughput by 30%.

PROJECTS
Resume Analyzer
- Built NLP pipeline using Python, Scikit-learn, SQLite, and Plotly.

SKILLS
Python, FastAPI, SQLite, PostgreSQL, Docker, Scikit-learn, Git, PyTest
"""


def test_full_crud_and_cascade_delete(temp_db: DatabaseManager) -> None:
    parser = ResumeParser()
    ats_analyzer = ATSAnalyzer()
    matcher = JobMatcher()

    parsed = parser.parse_text(SAMPLE_TEXT, filename="aarav_demo.pdf")
    ats_res = ats_analyzer.analyze(parsed)

    # Create resume + skills + ATS
    resume_id = temp_db.save_resume_analysis(parsed, ats_res, suggestions=[])
    assert resume_id > 0

    # Read resume list and single record
    all_resumes = temp_db.get_all_resumes()
    assert len(all_resumes) == 1
    assert all_resumes[0]["filename"] == "aarav_demo.pdf"
    assert all_resumes[0]["ats_score"] == ats_res.total_score

    detail = temp_db.get_resume_by_id(resume_id)
    assert detail is not None
    assert detail["candidate_name"] == "Aarav Deshmukh"
    assert len(detail["skill_records"]) == len(parsed.skills)
    assert detail["ats"]["ats_score"] == ats_res.total_score

    # Update candidate contact info
    updated = temp_db.update_resume_candidate_info(resume_id, candidate_name="Aarav D.")
    assert updated is True
    assert temp_db.get_resume_by_id(resume_id)["candidate_name"] == "Aarav D."

    # Create JD and Job Match
    jd_text = "Looking for Python Developer with FastAPI, PostgreSQL, Docker, AWS, and PyTest."
    match_res = matcher.match(parsed.raw_text, jd_text, resume_skills=parsed.skills)
    jd_id = temp_db.save_job_description(
        title="Python Developer",
        company="DemoCorp",
        description_text=jd_text,
        extracted_skills=match_res.jd_skills,
    )
    match_id = temp_db.save_job_match(resume_id, jd_id, match_res)
    assert match_id > 0

    matches = temp_db.get_matches_for_resume(resume_id)
    assert len(matches) == 1
    assert matches[0]["job_title"] == "Python Developer"
    assert "AWS" in matches[0]["missing_skills"]

    # Dashboard metrics aggregation
    metrics = temp_db.get_dashboard_metrics()
    assert metrics["total_resumes"] == 1
    assert metrics["total_matches"] == 1
    assert metrics["latest_ats_score"] == ats_res.total_score
    assert metrics["avg_match_score"] == round(match_res.composite_score, 1)
    assert len(metrics["top_skills"]) > 0

    # Delete resume -> must cascade delete skills, ATS, and job_matches
    assert temp_db.delete_resume(resume_id) is True
    assert temp_db.get_resume_by_id(resume_id) is None
    assert temp_db.get_all_job_matches() == []
    assert temp_db.get_dashboard_metrics()["total_resumes"] == 0
