"""Unit tests for transparent job role recommendations, skill gaps, and suggestions."""

from __future__ import annotations

import pytest

from modules.ats_analyzer import ATSAnalyzer
from modules.job_matcher import JobMatcher
from modules.recommendation_engine import RecommendationEngine
from modules.resume_parser import ResumeParser


@pytest.fixture
def engine() -> RecommendationEngine:
    return RecommendationEngine()


def test_recommends_expected_top_role_for_ml_profile(engine: RecommendationEngine) -> None:
    ml_skills = [
        "Python", "Scikit-learn", "Pandas", "NumPy", "NLP",
        "PyTorch", "TensorFlow", "Statistics", "SQL", "Docker", "Streamlit",
    ]
    recs = engine.recommend_roles(ml_skills)
    assert len(recs) == 7
    assert recs[0].role == "Machine Learning Engineer"
    assert recs[0].match_score > 75.0
    assert recs[0].core_match_pct == 100.0


def test_recommends_expected_top_role_for_cloud_profile(engine: RecommendationEngine) -> None:
    cloud_skills = [
        "AWS", "Linux", "Docker", "Kubernetes", "Terraform",
        "CI/CD", "Bash", "Git", "GitHub Actions", "Prometheus",
    ]
    recs = engine.recommend_roles(cloud_skills)
    assert recs[0].role == "Cloud Engineer"
    assert recs[0].core_match_pct == 100.0


def test_empty_skills_produces_zero_scores_without_error(engine: RecommendationEngine) -> None:
    recs = engine.recommend_roles([])
    assert len(recs) == 7
    assert all(r.match_score == 0.0 for r in recs)


def test_skill_gap_categorization_and_learning_plan(engine: RecommendationEngine) -> None:
    report = engine.analyze_skill_gap_for_role(
        extracted_skills=["Python", "SQL", "Git"],
        role_name="Data Analyst",
    )
    assert report.target_name == "Data Analyst"
    assert "Python" in report.present_skills
    assert "Pandas" in report.missing_skills
    assert "Power BI" in report.missing_skills
    assert set(report.category_summary.keys()) == {
        "programming", "database", "cloud", "frontend", "backend", "tools"
    }
    assert len(report.learning_recommendations) == len(report.missing_skills)
    # High priority (core) gaps must appear before Medium priority (supporting) gaps
    priorities = [item["priority"] for item in report.learning_recommendations]
    assert priorities[0] == "High"


def test_improvement_suggestions_cover_missing_sections_and_jd_gaps(
    engine: RecommendationEngine,
) -> None:
    parser = ResumeParser()
    ats = ATSAnalyzer()
    matcher = JobMatcher()

    sparse = parser.parse_text(
        """
        ROHAN MEHTA
        SKILLS
        Python, HTML
        PROJECTS
        - Worked on a small app.
        """,
        filename="sparse.pdf",
    )
    ats_res = ats.analyze(sparse)
    jd_match = matcher.match(
        sparse.raw_text,
        "Hiring Python Developer with FastAPI, PostgreSQL, Docker, PyTest, Git, and REST APIs.",
        resume_skills=sparse.skills,
    )
    tips = engine.generate_improvement_suggestions(sparse, ats_res, job_match=jd_match)
    categories = {t.category for t in tips}

    assert "Resume Structure" in categories
    assert "Measurable Impact" in categories
    assert "Writing Clarity" in categories
    assert "Job Description Alignment" in categories
