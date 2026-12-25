"""Unit tests for TF-IDF + Cosine Similarity job matching engine."""

from __future__ import annotations

import pytest

from modules.job_matcher import JobMatchError, JobMatcher


@pytest.fixture
def matcher() -> JobMatcher:
    return JobMatcher()


PYTHON_RESUME = """
Python Developer with experience building REST APIs in FastAPI and Django,
writing optimized SQL queries in PostgreSQL and SQLite, automated testing with PyTest,
and deploying containerized microservices using Docker, Linux, and Git.
Also familiar with Pandas, NumPy, and Streamlit.
"""

PYTHON_JD = """
Seeking a Junior Python Developer skilled in Python, FastAPI, Django, PostgreSQL,
SQL, REST API design, Docker, Git, PyTest, and AWS cloud deployments.
"""

JAVA_CLOUD_JD = """
Hiring a Senior Java Developer with Spring Boot, Hibernate, Maven, JUnit, Kafka,
Oracle DB, Kubernetes, Terraform, and Jenkins CI/CD expertise.
"""


def test_matching_jd_scores_higher_than_unrelated_jd(matcher: JobMatcher) -> None:
    good_match = matcher.match(PYTHON_RESUME, PYTHON_JD)
    poor_match = matcher.match(PYTHON_RESUME, JAVA_CLOUD_JD)

    assert 0.0 <= good_match.composite_score <= 100.0
    assert 0.0 <= good_match.tfidf_similarity <= 100.0
    assert 0.0 <= good_match.skill_match_score <= 100.0
    assert good_match.composite_score > poor_match.composite_score + 30
    assert good_match.tfidf_similarity > poor_match.tfidf_similarity


def test_skill_set_partitioning_is_exact(matcher: JobMatcher) -> None:
    res = matcher.match(PYTHON_RESUME, PYTHON_JD)

    assert "Python" in res.matching_skills
    assert "FastAPI" in res.matching_skills
    assert "PostgreSQL" in res.matching_skills
    assert "AWS" in res.missing_skills
    assert "Streamlit" in res.additional_skills

    # Matching + Missing must equal JD skills exactly
    assert set(res.matching_skills) | set(res.missing_skills) == set(res.jd_skills)
    assert set(res.matching_skills).isdisjoint(set(res.missing_skills))
    assert set(res.matching_skills).isdisjoint(set(res.additional_skills))
    assert len(res.top_jd_keywords) > 0


def test_rejects_empty_or_short_inputs(matcher: JobMatcher) -> None:
    with pytest.raises(JobMatchError):
        matcher.match("", PYTHON_JD)

    with pytest.raises(JobMatchError):
        matcher.match(PYTHON_RESUME, "Too short")
