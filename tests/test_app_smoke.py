"""End-to-end Streamlit AppTest smoke suite verifying all pages render cleanly."""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from modules.ats_analyzer import ATSAnalyzer
from modules.database import DatabaseManager
from modules.job_matcher import JobMatcher
from modules.recommendation_engine import RecommendationEngine
from modules.resume_parser import ResumeParser

ROOT = Path(__file__).resolve().parent.parent

ALL_PAGES = [
    "app.py",
    "pages/1_Dashboard.py",
    "pages/2_Resume_Analyzer.py",
    "pages/3_Job_Matcher.py",
    "pages/4_Skill_Gap.py",
    "pages/5_Job_Recommendations.py",
    "pages/6_Analysis_History.py",
    "pages/7_About.py",
]


@pytest.mark.parametrize("script_rel", ALL_PAGES)
def test_all_pages_render_empty_db(
    script_rel: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every Streamlit page must initialize and render cleanly on a fresh empty DB."""
    db_file = tmp_path / "empty_smoke.db"
    monkeypatch.setenv("RESUMEIQ_DB_PATH", str(db_file))
    st.cache_resource.clear()

    at = AppTest.from_file(str(ROOT / script_rel), default_timeout=25)
    at.run()
    assert not at.exception, f"Exception in {script_rel} (empty DB): {at.exception}"


@pytest.mark.parametrize("script_rel", ALL_PAGES)
def test_all_pages_render_populated_db(
    script_rel: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every Streamlit page must render charts, tables, and cards cleanly with real analyzed data."""
    db_file = tmp_path / "populated_smoke.db"
    monkeypatch.setenv("RESUMEIQ_DB_PATH", str(db_file))
    st.cache_resource.clear()

    # Seed isolated DB with real parsed PDF + real TF-IDF match
    db = DatabaseManager(db_path=db_file)
    parser = ResumeParser()
    ats = ATSAnalyzer()
    matcher = JobMatcher()
    recommender = RecommendationEngine()

    sample_pdf = ROOT / "data" / "sample_resumes" / "sample_python_ml_resume.pdf"
    parsed = parser.parse_pdf_file(sample_pdf)
    ats_res = ats.analyze(parsed)
    tips = [t.to_dict() for t in recommender.generate_improvement_suggestions(parsed, ats_res)]
    resume_id = db.save_resume_analysis(parsed, ats_res, suggestions=tips)

    jds = json.loads((ROOT / "data" / "sample_jds.json").read_text(encoding="utf-8"))
    jd = jds[0]
    match_res = matcher.match(parsed.raw_text, jd["description"], resume_skills=parsed.skills)
    jd_id = db.save_job_description(jd["title"], jd["description"], match_res.jd_skills, jd.get("company"))
    db.save_job_match(resume_id, jd_id, match_res)

    at = AppTest.from_file(str(ROOT / script_rel), default_timeout=25)
    at.session_state["active_resume_id"] = resume_id
    at.run()
    assert not at.exception, f"Exception in {script_rel} (populated DB): {at.exception}"


def test_interactive_button_workflows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise interactive button clicks across Resume Analyzer and Job Matcher."""
    db_file = tmp_path / "workflow_smoke.db"
    monkeypatch.setenv("RESUMEIQ_DB_PATH", str(db_file))
    st.cache_resource.clear()

    # 1. Click "Analyze Selected Sample" on Resume Analyzer
    at_analyzer = AppTest.from_file(str(ROOT / "pages/2_Resume_Analyzer.py"), default_timeout=25)
    at_analyzer.run()
    assert not at_analyzer.exception
    sample_btn = next(b for b in at_analyzer.button if "Analyze Selected Sample" in b.label)
    sample_btn.click().run()
    assert not at_analyzer.exception

    db = DatabaseManager(db_path=db_file)
    resumes = db.get_all_resumes()
    assert len(resumes) == 1
    resume_id = resumes[0]["id"]

    # 2. Load a sample JD and click "Calculate Compatibility Score" on Job Matcher
    at_matcher = AppTest.from_file(str(ROOT / "pages/3_Job_Matcher.py"), default_timeout=25)
    at_matcher.session_state["active_resume_id"] = resume_id
    at_matcher.run()
    assert not at_matcher.exception

    # Pick the first real sample JD and fill text area, then click Calculate
    jds = json.loads((ROOT / "data" / "sample_jds.json").read_text(encoding="utf-8"))
    at_matcher.text_input[0].input(jds[0]["title"])
    at_matcher.text_area[0].input(jds[0]["description"])
    calc_btn = next(b for b in at_matcher.button if "Calculate Compatibility Score" in b.label)
    calc_btn.click().run()
    assert not at_matcher.exception

    matches = db.get_all_job_matches()
    assert len(matches) == 1
    assert matches[0]["job_title"] == jds[0]["title"]

