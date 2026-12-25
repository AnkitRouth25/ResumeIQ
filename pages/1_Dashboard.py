"""Page 1: Analytics Dashboard for ResumeIQ."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.config import COLORS
from modules.ui_components import (
    analyze_and_store_pdf,
    list_sample_resume_files,
    load_sample_jds,
    render_kpi_card,
    render_page_header,
    setup_page,
)

services = setup_page(title="Dashboard", icon="📊")
db = services["db"]
job_matcher = services["job_matcher"]

render_page_header(
    title="Analytics Dashboard",
    subtitle="Real-time overview of analyzed resumes, ATS compatibility scores, job matches, and top technical skills.",
    badge="SQLite Live Metrics",
)

metrics = db.get_dashboard_metrics()

# Empty-state helper: lets user run real analysis on synthetic sample PDFs (never fabricates metrics)
if metrics["total_resumes"] == 0:
    st.info(
        "Your workspace database is currently empty. Upload a PDF in **Resume Analyzer**, "
        "or click below to run a real end-to-end analysis on our bundled synthetic sample PDF resumes."
    )
    c_act1, c_act2, _ = st.columns([1.4, 1.4, 2])
    with c_act1:
        if st.button("Go to Resume Analyzer", type="primary", use_container_width=True):
            st.switch_page("pages/2_Resume_Analyzer.py")
    with c_act2:
        sample_files = list_sample_resume_files()
        if sample_files and st.button("Run Real Analysis on Sample PDFs", use_container_width=True):
            with st.spinner("Parsing synthetic sample PDFs and computing TF-IDF job matches..."):
                sample_jds = load_sample_jds()
                first_jd = sample_jds[0]
                for idx, pdf_path in enumerate(sample_files):
                    rid, parsed, _, _ = analyze_and_store_pdf(
                        pdf_path.read_bytes(), pdf_path.name, services
                    )
                    # Run a real JD match for the first two samples so dashboard charts populate authentically
                    if idx < 2 and sample_jds:
                        jd_item = sample_jds[idx]
                        match_res = job_matcher.match(
                            resume_text=parsed.raw_text,
                            jd_text=jd_item["description"],
                            resume_skills=parsed.skills,
                        )
                        jd_id = db.save_job_description(
                            title=jd_item["title"],
                            company=jd_item.get("company"),
                            description_text=jd_item["description"],
                            extracted_skills=match_res.jd_skills,
                        )
                        db.save_job_match(rid, jd_id, match_res)
            st.success("Analyzed bundled sample PDF resumes and saved real results to SQLite.")
            st.rerun()

# KPI Row
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Total Resumes Analyzed",
        str(metrics["total_resumes"]),
        f"{metrics['unique_skills_count']} unique skills identified",
    )
with k2:
    latest_score = (
        f"{metrics['latest_ats_score']}/100"
        if metrics["latest_ats_score"] is not None
        else "—"
    )
    avg_hint = (
        f"Grade: {metrics['latest_ats_grade']} • Avg {metrics['avg_ats_score']}/100"
        if metrics["latest_ats_score"] is not None
        else "No ATS analysis yet"
    )
    render_kpi_card("Latest ATS Score", latest_score, avg_hint)
with k3:
    avg_match = (
        f"{metrics['avg_match_score']:.1f}%"
        if metrics["avg_match_score"] is not None
        else "—"
    )
    render_kpi_card(
        "Average Job Match Score",
        avg_match,
        f"Based on {metrics['total_matches']} recorded match(es)",
    )
with k4:
    top_skill_name = metrics["top_skills"][0]["skill_name"] if metrics["top_skills"] else "—"
    top_skill_sub = (
        f"Found in {metrics['top_skills'][0]['resume_freq']} resume(s)"
        if metrics["top_skills"]
        else "Upload a resume to track"
    )
    render_kpi_card("Top Identified Skill", top_skill_name, top_skill_sub)

st.markdown("")

# Charts Row
ch1, ch2 = st.columns(2)

with ch1:
    st.markdown("#### Most Frequently Identified Skills")
    if metrics["top_skills"]:
        df_skills = pd.DataFrame(metrics["top_skills"][:10])
        fig_skills = px.bar(
            df_skills.sort_values("resume_freq", ascending=True),
            x="resume_freq",
            y="skill_name",
            color="category",
            orientation="h",
            labels={"resume_freq": "Resumes Mentioning Skill", "skill_name": "Skill", "category": "Category"},
            color_discrete_sequence=[
                COLORS["primary"],
                COLORS["secondary"],
                COLORS["success"],
                COLORS["warning"],
                "#8B5CF6",
                "#EC4899",
            ],
        )
        fig_skills.update_layout(
            height=340,
            margin=dict(l=10, r=15, t=15, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(dtick=1, gridcolor="#E2E8F0"),
            yaxis=dict(title=""),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0),
            font=dict(family="Inter, sans-serif", size=12),
        )
        st.plotly_chart(fig_skills, use_container_width=True)
    else:
        st.caption("Skill frequency chart will appear once at least one resume is analyzed.")

with ch2:
    st.markdown("#### ATS Score History")
    if metrics["ats_trend"]:
        df_trend = pd.DataFrame(metrics["ats_trend"])
        df_trend["label"] = df_trend.apply(
            lambda r: f"#{r['id']} {(r['candidate_name'] or r['filename'])[:18]}", axis=1
        )
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=df_trend["label"],
                y=df_trend["ats_score"],
                mode="lines+markers+text",
                text=df_trend["ats_score"].astype(str),
                textposition="top center",
                line=dict(color=COLORS["primary"], width=2.5),
                marker=dict(size=9, color=COLORS["primary"], line=dict(width=2, color="#FFFFFF")),
            )
        )
        fig_trend.update_layout(
            height=340,
            margin=dict(l=10, r=15, t=25, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(range=[0, 108], title="Estimated ATS Score", gridcolor="#E2E8F0"),
            xaxis=dict(title="", tickangle=-20),
            font=dict(family="Inter, sans-serif", size=12),
        )
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.caption("ATS compatibility trend will populate as resumes are analyzed.")

st.markdown("---")

# Recent Analysis History Tables
t1, t2 = st.columns(2)
with t1:
    st.markdown("#### Recent Resume Analyses")
    if metrics["recent_resumes"]:
        df_recent = pd.DataFrame(metrics["recent_resumes"])[
            ["id", "candidate_name", "filename", "ats_score", "grade", "skill_count", "created_at"]
        ].rename(
            columns={
                "id": "ID",
                "candidate_name": "Candidate",
                "filename": "File",
                "ats_score": "ATS",
                "grade": "Rating",
                "skill_count": "Skills",
                "created_at": "Analyzed (UTC)",
            }
        )
        df_recent["Candidate"] = df_recent["Candidate"].fillna("Not detected")
        st.dataframe(df_recent, use_container_width=True, hide_index=True)
    else:
        st.caption("No resume analysis records yet.")

with t2:
    st.markdown("#### Recent Job Description Matches")
    if metrics["recent_matches"]:
        df_matches = pd.DataFrame(metrics["recent_matches"])[
            ["id", "candidate_name", "job_title", "composite_score", "tfidf_similarity", "skill_match_score", "matched_at"]
        ].rename(
            columns={
                "id": "ID",
                "candidate_name": "Candidate",
                "job_title": "Target Role",
                "composite_score": "Match %",
                "tfidf_similarity": "TF-IDF %",
                "skill_match_score": "Skill %",
                "matched_at": "Matched (UTC)",
            }
        )
        df_matches["Candidate"] = df_matches["Candidate"].fillna("Unnamed")
        st.dataframe(df_matches, use_container_width=True, hide_index=True)
    else:
        st.caption("No job matches recorded yet. Use the **Job Matcher** page to compare against a JD.")
