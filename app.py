"""ResumeIQ — Main Entrypoint & Executive Workspace Overview."""

from __future__ import annotations

import streamlit as st

from modules.ui_components import (
    render_kpi_card,
    render_page_header,
    setup_page,
)

services = setup_page(title="Home", icon="🎯")
db = services["db"]
metrics = db.get_dashboard_metrics()

render_page_header(
    title="ResumeIQ — AI-Powered Resume Analyzer & Job Recommender",
    subtitle=(
        "Upload PDF resumes, audit ATS compatibility with transparent heuristics, match against "
        "job descriptions using TF-IDF & Cosine Similarity, diagnose skill gaps, and get data-backed "
        "role recommendations — 100% locally in Python."
    ),
    badge="Local NLP & ML Engine",
)

# Live KPI snapshot from SQLite
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Resumes Analyzed",
        str(metrics["total_resumes"]),
        "Stored locally in SQLite",
    )
with k2:
    latest_ats = f"{metrics['latest_ats_score']}/100" if metrics["latest_ats_score"] is not None else "—"
    render_kpi_card(
        "Latest ATS Score",
        latest_ats,
        metrics["latest_ats_grade"] or "Analyze a resume to start",
    )
with k3:
    avg_match = f"{metrics['avg_match_score']:.1f}%" if metrics["avg_match_score"] is not None else "—"
    render_kpi_card(
        "Avg Job Match",
        avg_match,
        f"Across {metrics['total_matches']} JD comparisons",
    )
with k4:
    render_kpi_card(
        "Skills Tracked",
        str(metrics["unique_skills_count"]),
        "Unique skills extracted",
    )

st.markdown("### Core Modules")

r1c1, r1c2, r1c3 = st.columns(3)
with r1c1:
    st.markdown(
        """
        <div class="saas-card">
            <div class="saas-card-title">1. Dashboard & Analytics</div>
            <p style="font-size:0.88rem;color:#64748B;margin-bottom:0;">
                Track analyzed resumes, ATS score progression, average job match scores, and top skills across your history.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Dashboard", key="nav_dash", use_container_width=True):
        st.switch_page("pages/1_Dashboard.py")

with r1c2:
    st.markdown(
        """
        <div class="saas-card">
            <div class="saas-card-title">2. Resume Analyzer</div>
            <p style="font-size:0.88rem;color:#64748B;margin-bottom:0;">
                Upload a PDF resume to extract contact info, sections, skills, estimated ATS score, and improvement tips.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Analyze a Resume", key="nav_analyzer", type="primary", use_container_width=True):
        st.switch_page("pages/2_Resume_Analyzer.py")

with r1c3:
    st.markdown(
        """
        <div class="saas-card">
            <div class="saas-card-title">3. Job Description Matcher</div>
            <p style="font-size:0.88rem;color:#64748B;margin-bottom:0;">
                Compare any resume against a job description with TF-IDF cosine similarity and exact skill overlap diagnostics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Match a Job Description", key="nav_matcher", use_container_width=True):
        st.switch_page("pages/3_Job_Matcher.py")

st.markdown("")
r2c1, r2c2, r2c3 = st.columns(3)
with r2c1:
    st.markdown(
        """
        <div class="saas-card">
            <div class="saas-card-title">4. Skill Gap Analysis</div>
            <p style="font-size:0.88rem;color:#64748B;margin-bottom:0;">
                Pinpoint missing skills across 6 technical categories with interactive radar charts and a prioritized roadmap.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Inspect Skill Gaps", key="nav_gap", use_container_width=True):
        st.switch_page("pages/4_Skill_Gap.py")

with r2c2:
    st.markdown(
        """
        <div class="saas-card">
            <div class="saas-card-title">5. Job Role Recommendations</div>
            <p style="font-size:0.88rem;color:#64748B;margin-bottom:0;">
                Discover top matching engineering roles out of 7 core tracks using transparent weighted core/supporting skill logic.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("View Role Recommendations", key="nav_roles", use_container_width=True):
        st.switch_page("pages/5_Job_Recommendations.py")

with r2c3:
    st.markdown(
        """
        <div class="saas-card">
            <div class="saas-card-title">6. Analysis History & About</div>
            <p style="font-size:0.88rem;color:#64748B;margin-bottom:0;">
                Browse, filter, export, or delete past SQLite records, or inspect the NLP/ML architecture behind ResumeIQ.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    hcol1, hcol2 = st.columns(2)
    with hcol1:
        if st.button("History", key="nav_hist", use_container_width=True):
            st.switch_page("pages/6_Analysis_History.py")
    with hcol2:
        if st.button("About Project", key="nav_about", use_container_width=True):
            st.switch_page("pages/7_About.py")
