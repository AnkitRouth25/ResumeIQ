"""Unit tests for regex-based technical skill extraction and categorization."""

from __future__ import annotations

import pytest

from modules.skill_extractor import CATEGORY_ORDER, SkillExtractor


@pytest.fixture
def extractor() -> SkillExtractor:
    return SkillExtractor()


def test_extracts_canonical_skills_and_aliases(extractor: SkillExtractor) -> None:
    text = (
        "Experienced with Python3, sklearn, Postgres, NodeJS, React.js, "
        "Amazon Web Services, k8s, CICD, and RESTful APIs."
    )
    res = extractor.extract(text)

    expected = {
        "Python",
        "Scikit-learn",
        "PostgreSQL",
        "Node.js",
        "React",
        "AWS",
        "Kubernetes",
        "CI/CD",
        "REST API",
    }
    assert expected.issubset(set(res.skills))


def test_java_does_not_falsely_match_javascript(extractor: SkillExtractor) -> None:
    res = extractor.extract("Frontend engineer working with JavaScript, HTML5, CSS3, and React.")
    assert "JavaScript" in res.skills
    assert "Java" not in res.skills


def test_special_symbol_languages_and_boundary_safety(extractor: SkillExtractor) -> None:
    text = "Languages: C, C++, C#, Go, Python, SQL, Bash. Built embedded systems in Embedded C."
    res = extractor.extract(text)
    assert {"C", "C++", "C#", "Go", "Python", "SQL", "Bash"}.issubset(set(res.skills))


def test_no_false_positives_from_plain_english(extractor: SkillExtractor) -> None:
    prose = (
        "I want to go to a great company where I can grow my career, express ideas clearly, "
        "and receive a Grade C or Section R note during spring semester."
    )
    res = extractor.extract(prose)
    assert "Go" not in res.skills
    assert "C" not in res.skills
    assert "R" not in res.skills
    assert "Express.js" not in res.skills
    assert "Spring Boot" not in res.skills


def test_categorizes_into_all_six_domains(extractor: SkillExtractor) -> None:
    text = "Python, PostgreSQL, Docker, React, FastAPI, Scikit-learn"
    res = extractor.extract(text)
    assert set(res.by_category.keys()) == set(CATEGORY_ORDER)
    assert "Python" in res.by_category["programming"]
    assert "PostgreSQL" in res.by_category["database"]
    assert "Docker" in res.by_category["cloud"]
    assert "React" in res.by_category["frontend"]
    assert "FastAPI" in res.by_category["backend"]
    assert "Scikit-learn" in res.by_category["tools"]


def test_handles_empty_and_none_inputs(extractor: SkillExtractor) -> None:
    for bad in ("", "   ", None):
        res = extractor.extract(bad)
        assert res.skills == []
        assert all(count == 0 for count in res.category_counts.values())
