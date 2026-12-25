"""Page 2: Resume Upload, Information Extraction, ATS Analysis & Improvement Suggestions."""

from __future__ import annotations

import json
import plotly.graph_objects as go
import streamlit as st

from modules.ats_analyzer import ATS_DISCLAIMER
from modules.config import COLORS, MAX_PDF_SIZE_MB
from modules.resume_parser import ResumeParseError
from modules.skill_extractor import CATEGORY_ORDER
from modules.ui_components import (
    analyze_and_store_pdf,
    hydrate_parsed_resume,
    list_sample_resume_files,
    render_page_header,
    render_profile_field,
    render_score_gauge,
    render_skill_chips,
    render_suggestion_card,
    setup_page,
)

services = setup_page(title="Resume Analyzer", icon="📄")
db = services["db"]
ats_analyzer = services["ats_analyzer"]
recommender = services["recommender"]
skill_extractor = services["skill_extractor"]

render_page_header(
    title="Resume Analyzer & ATS Audit",
    subtitle=(
        "Upload a PDF resume to extract contact details, structured sections, and technical skills, "
        "compute a transparent ATS compatibility estimate, and generate prioritized improvement advice."
    ),
    badge=f"PDF Only • Max {MAX_PDF_SIZE_MB:.0f} MB",
)

# Upload + Sample PDF Loader
up_col, sample_col = st.columns([2.2, 1.2])

with up_col:
    uploaded_file = st.file_uploader(
        "Upload Resume (PDF format)",
        type=["pdf"],
        help=f"Upload a selectable-text PDF resume up to {MAX_PDF_SIZE_MB:.0f} MB.",
    )
    if uploaded_file is not None:
        if st.button("Analyze Uploaded Resume", type="primary", use_container_width=True):
            with st.spinner("Extracting text with PyMuPDF, identifying skills, and running ATS audit..."):
                try:
                    file_bytes = uploaded_file.getvalue()
                    resume_id, _, _, _ = analyze_and_store_pdf(
                        file_bytes=file_bytes,
                        filename=uploaded_file.name,
                        services=services,
                    )
                    st.success(f"Resume analyzed and saved to history (Record #{resume_id}).")
                    st.rerun()
                except ResumeParseError as exc:
                    st.error(f"Could not process PDF: {exc}")
                except Exception as exc:
                    st.error(f"Unexpected error during resume analysis: {exc}")

with sample_col:
    st.markdown("**Quick Test with Sample PDFs**")
    sample_files = list_sample_resume_files()
    if sample_files:
        selected_sample = st.selectbox(
            "Choose a synthetic sample resume",
            options=sample_files,
            format_func=lambda p: p.name,
            label_visibility="collapsed",
        )
        if st.button("Analyze Selected Sample", use_container_width=True):
            with st.spinner(f"Analyzing {selected_sample.name}..."):
                try:
                    resume_id, _, _, _ = analyze_and_store_pdf(
                        file_bytes=selected_sample.read_bytes(),
                        filename=selected_sample.name,
                        services=services,
                    )
                    st.success(f"Sample resume analyzed and saved (Record #{resume_id}).")
                    st.rerun()
                except ResumeParseError as exc:
                    st.error(str(exc))
    else:
        st.caption("No sample PDFs found in data/sample_resumes/.")

st.markdown("---")

# Load active or latest analyzed resume from SQLite
active_id = st.session_state.get("active_resume_id")
record = db.get_resume_by_id(active_id) if active_id else None
if record is None:
    all_res = db.get_all_resumes()
    if all_res:
        record = db.get_resume_by_id(all_res[0]["id"])
        st.session_state["active_resume_id"] = all_res[0]["id"]

if record is None:
    st.info("Upload a PDF resume above or click **Analyze Selected Sample** to inspect full analysis results.")
    st.stop()

parsed = hydrate_parsed_resume(record)
ats_result = ats_analyzer.analyze(parsed)
suggestions = recommender.generate_improvement_suggestions(parsed, ats_result)

# Top Header Info Strip
st.markdown(f"### Extracted Candidate Profile — `{parsed.filename}`")
p1, p2, p3, p4 = st.columns(4)
with p1:
    render_profile_field("Candidate Name", parsed.candidate_name)
with p2:
    render_profile_field("Email Address", parsed.email)
with p3:
    render_profile_field("Phone Number", parsed.phone)
with p4:
    render_profile_field(
        "Document Stats",
        f"{parsed.page_count} page(s) • {parsed.word_count} words • {len(parsed.skills)} skills",
    )

if parsed.links:
    st.caption("Detected Links: " + "  |  ".join(parsed.links))

if parsed.extraction_warnings:
    with st.expander(f"Extraction Notes ({len(parsed.extraction_warnings)})", expanded=False):
        for w in parsed.extraction_warnings:
            st.warning(w)

st.markdown("")

# Main Structured Tabs
tab_ats, tab_sections, tab_skills, tab_tips, tab_raw = st.tabs(
    [
        "ATS Compatibility",
        "Extracted Sections",
        f"Technical Skills ({len(parsed.skills)})",
        f"Improvement Suggestions ({len(suggestions)})",
        "Extracted Text & Export",
    ]
)

with tab_ats:
    st.markdown(f'<div class="disclaimer-banner">{ATS_DISCLAIMER}</div>', unsafe_allow_html=True)

    g_col, b_col = st.columns([1.15, 1.85])
    with g_col:
        st.plotly_chart(
            render_score_gauge(ats_result.total_score, title=f"ATS Score ({ats_result.grade})"),
            use_container_width=True,
        )
        st.caption(
            f"Quantified metrics detected: **{len(ats_result.quantified_metrics)}** | "
            f"Strong action verbs: **{len(ats_result.action_verbs)}** | "
            f"Bullet lines: **{parsed.bullet_count}**"
        )

    with b_col:
        st.markdown("#### Score Breakdown by Dimension")
        dims = list(ats_result.category_scores.values())
        labels = [d["label"] for d in dims]
        pcts = [round((d["score"] / d["max"]) * 100, 1) for d in dims]
        text_labels = [f"{d['score']} / {d['max']} pts ({p:.0f}%)" for d, p in zip(dims, pcts)]

        fig_break = go.Figure(
            go.Bar(
                x=pcts,
                y=labels,
                orientation="h",
                text=text_labels,
                textposition="outside",
                marker_color=[
                    COLORS["success"] if p >= 75 else (COLORS["warning"] if p >= 50 else COLORS["danger"])
                    for p in pcts
                ],
            )
        )
        fig_break.update_layout(
            height=265,
            margin=dict(l=10, r=85, t=10, b=10),
            xaxis=dict(range=[0, 118], title="% of Category Max", gridcolor="#E2E8F0"),
            yaxis=dict(autorange="reversed"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", size=12),
        )
        st.plotly_chart(fig_break, use_container_width=True)

    sec_col, diag_col = st.columns(2)
    with sec_col:
        st.markdown("#### Section Audit")
        st.markdown("**Detected Sections**")
        render_skill_chips(
            [s.title() for s in ats_result.present_sections],
            variant="match",
            empty_text="No standard headings detected",
        )
        st.markdown("**Missing Recommended Sections**")
        render_skill_chips(
            [s.title() for s in ats_result.missing_sections],
            variant="missing",
            empty_text="All core & recommended sections are present!",
        )
        if ats_result.quantified_metrics:
            st.markdown("**Detected Measurable Metrics**")
            render_skill_chips(ats_result.quantified_metrics[:12], variant="primary")

    with diag_col:
        st.markdown("#### Key Strengths & Detected Issues")
        if ats_result.strengths:
            for item in ats_result.strengths:
                st.success(item)
        if ats_result.detected_issues:
            for issue in ats_result.detected_issues:
                st.warning(issue)
        elif not ats_result.strengths:
            st.caption("No issues detected.")

with tab_sections:
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("#### Education")
        if parsed.education:
            for line in parsed.education:
                st.markdown(f"- {line}")
        else:
            st.caption("Education section was not detected in this resume.")

        st.markdown("#### Projects")
        if parsed.projects:
            for line in parsed.projects:
                st.markdown(f"- {line}")
        else:
            st.caption("Projects section was not detected in this resume.")

    with s2:
        st.markdown("#### Work Experience / Internships")
        if parsed.experience:
            for line in parsed.experience:
                st.markdown(f"- {line}")
        else:
            st.caption("Work Experience section was not detected in this resume.")

        st.markdown("#### Certifications")
        if parsed.certifications:
            for line in parsed.certifications:
                st.markdown(f"- {line}")
        else:
            st.caption("Certifications section was not detected in this resume.")

with tab_skills:
    st.markdown("#### Categorized Technical Skills")
    cols_top = st.columns(3)
    cols_bot = st.columns(3)
    all_cols = list(cols_top) + list(cols_bot)

    for idx, cat_key in enumerate(CATEGORY_ORDER):
        with all_cols[idx]:
            cat_label = skill_extractor.get_category_label(cat_key)
            cat_skills = parsed.skills_by_category.get(cat_key, [])
            st.markdown(f"**{cat_label}** ({len(cat_skills)})")
            render_skill_chips(cat_skills, variant="primary", empty_text="None detected")

    st.markdown("")
    c_next1, c_next2, _ = st.columns([1.2, 1.2, 2])
    with c_next1:
        if st.button("Match Against a Job Description →", type="primary", use_container_width=True):
            st.switch_page("pages/3_Job_Matcher.py")
    with c_next2:
        if st.button("View Role Recommendations →", use_container_width=True):
            st.switch_page("pages/5_Job_Recommendations.py")

with tab_tips:
    st.markdown("#### Actionable Resume Improvements (Local NLP Engine)")
    st.caption(
        "Generated purely using local Python rule-based NLP diagnostics — no external AI API is used."
    )
    if suggestions:
        for tip in suggestions:
            render_suggestion_card(tip)
    else:
        st.success("Great job! No critical improvement issues were flagged for this resume.")

with tab_raw:
    st.markdown("#### Export Structured Analysis Report")
    export_payload = {
        "resume": parsed.to_dict(),
        "ats_analysis": ats_result.to_dict(),
        "suggestions": [s.to_dict() for s in suggestions],
    }
    st.download_button(
        label="Download JSON Report",
        data=json.dumps(export_payload, indent=2, ensure_ascii=False),
        file_name=f"resumeiq_report_{record['id']}.json",
        mime="application/json",
    )
    st.markdown("#### Raw Extracted PDF Text")
    st.text_area(
        "Extracted text",
        value=parsed.raw_text,
        height=340,
        label_visibility="collapsed",
    )
