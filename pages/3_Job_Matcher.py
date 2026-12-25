"""Page 3: Job Description Matching with TF-IDF & Cosine Similarity."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.config import COLORS
from modules.job_matcher import JobMatchError
from modules.skill_extractor import CATEGORY_ORDER
from modules.ui_components import (
    hydrate_parsed_resume,
    load_sample_jds,
    render_kpi_card,
    render_page_header,
    render_resume_selector,
    render_score_gauge,
    render_skill_chips,
    render_suggestion_card,
    setup_page,
)

services = setup_page(title="Job Matcher", icon="🎯")
db = services["db"]
job_matcher = services["job_matcher"]
ats_analyzer = services["ats_analyzer"]
recommender = services["recommender"]

render_page_header(
    title="Job Description Matcher",
    subtitle=(
        "Compare your resume against any job description using Scikit-learn TF-IDF vectorization, "
        "Cosine Similarity, and exact technical skill overlap analysis."
    ),
    badge="TF-IDF + Cosine Similarity",
)

record = render_resume_selector(db, key="job_matcher_resume_selector")
if record is None:
    if st.button("Go to Resume Analyzer", type="primary"):
        st.switch_page("pages/2_Resume_Analyzer.py")
    st.stop()

parsed = hydrate_parsed_resume(record)
sample_jds = load_sample_jds()

# Sample JD quick-loader
st.markdown("#### Target Job Description")
s_col1, s_col2 = st.columns([2, 1])
with s_col1:
    sample_choice = st.selectbox(
        "Load a sample job description (optional)",
        options=["-- Custom Job Description --"] + [f"{jd['title']} ({jd['company']})" for jd in sample_jds],
        key="sample_jd_picker",
    )
with s_col2:
    st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    if st.button("Load Selected Sample JD", use_container_width=True):
        if sample_choice != "-- Custom Job Description --":
            idx = [f"{jd['title']} ({jd['company']})" for jd in sample_jds].index(sample_choice)
            chosen = sample_jds[idx]
            st.session_state["jd_title_input"] = chosen["title"]
            st.session_state["jd_company_input"] = chosen["company"]
            st.session_state["jd_text_input"] = chosen["description"]
            st.rerun()

meta_c1, meta_c2 = st.columns(2)
with meta_c1:
    jd_title = st.text_input(
        "Job Title",
        value=st.session_state.get("jd_title_input", ""),
        placeholder="e.g., Junior Python Developer",
        key="jd_title_field",
    )
with meta_c2:
    jd_company = st.text_input(
        "Company (Optional)",
        value=st.session_state.get("jd_company_input", ""),
        placeholder="e.g., Apex Systems Tech",
        key="jd_company_field",
    )

jd_text = st.text_area(
    "Paste Job Description Text",
    value=st.session_state.get("jd_text_input", ""),
    height=210,
    placeholder="Paste responsibilities, required technical skills, and qualifications from the job posting...",
    key="jd_text_area",
)

save_to_db = st.checkbox("Save match result to SQLite Analysis History", value=True)

if st.button("Calculate Compatibility Score", type="primary", use_container_width=True):
    with st.spinner("Computing TF-IDF vectors, cosine similarity, and technical skill alignment..."):
        try:
            result = job_matcher.match(
                resume_text=parsed.raw_text,
                jd_text=jd_text,
                resume_skills=parsed.skills,
            )
            st.session_state["latest_job_match"] = {
                "resume_id": record["id"],
                "title": jd_title.strip() or "Custom Job Description",
                "company": jd_company.strip() or None,
                "jd_text": jd_text,
                "result": result,
            }
            if save_to_db:
                jd_id = db.save_job_description(
                    title=jd_title.strip() or "Custom Job Description",
                    company=jd_company.strip() or None,
                    description_text=jd_text,
                    extracted_skills=result.jd_skills,
                )
                match_id = db.save_job_match(
                    resume_id=record["id"],
                    job_description_id=jd_id,
                    match_result=result,
                )
                st.success(f"Job match computed and saved to history (Match #{match_id}).")
            else:
                st.success("Job match computed successfully.")
        except JobMatchError as exc:
            st.error(str(exc))

# Render match results if available for this resume
cached_match = st.session_state.get("latest_job_match")
if cached_match and cached_match.get("resume_id") == record["id"]:
    res = cached_match["result"]
    st.markdown("---")
    st.markdown(f"### Match Report: `{cached_match['title']}`")
    st.caption(res.explanation)

    # Top Score Gauge + Metric Cards
    g_col, m_col = st.columns([1.2, 2.0])
    with g_col:
        st.plotly_chart(
            render_score_gauge(res.composite_score, title="Compatibility Score"),
            use_container_width=True,
        )
    with m_col:
        mc1, mc2 = st.columns(2)
        with mc1:
            render_kpi_card(
                "Skill Alignment",
                f"{res.skill_match_score:.1f}%",
                f"{len(res.matching_skills)} of {len(res.jd_skills)} JD skills matched",
            )
        with mc2:
            render_kpi_card(
                "TF-IDF Cosine Similarity",
                f"{res.tfidf_similarity:.1f}%",
                "Unigram + bigram textual overlap",
            )
        st.markdown("")
        mc3, mc4 = st.columns(2)
        with mc3:
            render_kpi_card(
                "Missing JD Skills",
                str(len(res.missing_skills)),
                "Priority gaps to address",
            )
        with mc4:
            render_kpi_card(
                "Additional Resume Skills",
                str(len(res.additional_skills)),
                "Extra skills beyond the JD",
            )

    # Matching / Missing / Additional Skill Chips
    st.markdown("#### Skill Comparison Breakdown")
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.markdown(f"**Matching Skills ({len(res.matching_skills)})**")
        render_skill_chips(res.matching_skills, variant="match", empty_text="No overlapping skills detected")
    with sc2:
        st.markdown(f"**Missing Skills ({len(res.missing_skills)})**")
        render_skill_chips(res.missing_skills, variant="missing", empty_text="Zero missing technical skills!")
    with sc3:
        st.markdown(f"**Additional Resume Skills ({len(res.additional_skills)})**")
        render_skill_chips(res.additional_skills, variant="extra", empty_text="No additional skills")

    st.markdown("")

    # Category Chart & Top TF-IDF Keywords Table
    vis_c1, vis_c2 = st.columns([1.35, 1.0])
    with vis_c1:
        st.markdown("#### Category-wise Skill Alignment")
        cats = [res.category_breakdown[c]["label"] for c in CATEGORY_ORDER]
        matched_counts = [res.category_breakdown[c]["matched_count"] for c in CATEGORY_ORDER]
        missing_counts = [res.category_breakdown[c]["missing_count"] for c in CATEGORY_ORDER]

        fig_cat = go.Figure(
            data=[
                go.Bar(name="Matched", x=cats, y=matched_counts, marker_color=COLORS["success"]),
                go.Bar(name="Missing", x=cats, y=missing_counts, marker_color=COLORS["danger"]),
            ]
        )
        fig_cat.update_layout(
            barmode="group",
            height=320,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(title="Skill Count", dtick=1, gridcolor="#E2E8F0"),
            xaxis=dict(tickangle=-18),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", size=12),
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with vis_c2:
        st.markdown("#### Top Weighted JD Keywords (TF-IDF)")
        if res.top_jd_keywords:
            df_kw = pd.DataFrame(res.top_jd_keywords)
            df_kw["Status"] = df_kw["in_resume"].map({True: "Present", False: "Missing"})
            df_kw = df_kw[["keyword", "weight", "Status"]].rename(
                columns={"keyword": "Keyword / Phrase", "weight": "TF-IDF Weight"}
            )
            st.dataframe(df_kw, use_container_width=True, hide_index=True, height=300)
        else:
            st.caption("No weighted keywords extracted.")

    # Tailored Improvement Suggestions for this JD
    st.markdown("#### Tailored Improvement Suggestions for This Role")
    ats_res = ats_analyzer.analyze(parsed)
    jd_suggestions = recommender.generate_improvement_suggestions(parsed, ats_res, job_match=res)
    for suggestion in jd_suggestions:
        render_suggestion_card(suggestion)
