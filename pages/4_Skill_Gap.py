"""Page 4: Categorized Skill Gap Analyzer & Personalized Learning Roadmap."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.config import COLORS
from modules.skill_extractor import CATEGORY_ORDER
from modules.ui_components import (
    hydrate_parsed_resume,
    render_kpi_card,
    render_page_header,
    render_resume_selector,
    render_skill_chips,
    setup_page,
)

services = setup_page(title="Skill Gap Analysis", icon="🧩")
db = services["db"]
recommender = services["recommender"]
skill_extractor = services["skill_extractor"]

render_page_header(
    title="Skill Gap Analyzer",
    subtitle=(
        "Identify missing technical skills across Programming, Databases, Cloud, Frontend, Backend, "
        "and Developer Tools, and receive a prioritized upskilling roadmap."
    ),
    badge="6-Domain Taxonomy",
)

record = render_resume_selector(db, key="skill_gap_resume_selector")
if record is None:
    if st.button("Go to Resume Analyzer", type="primary"):
        st.switch_page("pages/2_Resume_Analyzer.py")
    st.stop()

parsed = hydrate_parsed_resume(record)

# Target selection mode: Target Job Role OR Saved/Custom JD
mode = st.radio(
    "Benchmark Resume Against",
    options=["Target Job Role (7 Engineering Tracks)", "Saved Job Description from History"],
    horizontal=True,
)

gap_report = None

if mode.startswith("Target Job Role"):
    roles = recommender.get_available_roles()
    # Default to the candidate's top recommended role for convenience
    ranked = recommender.recommend_roles(parsed.skills)
    default_role = ranked[0].role if ranked else roles[0]
    default_idx = roles.index(default_role) if default_role in roles else 0

    selected_role = st.selectbox("Select Target Job Role", options=roles, index=default_idx)
    gap_report = recommender.analyze_skill_gap_for_role(parsed.skills, selected_role)
else:
    saved_jds = db.get_all_job_descriptions()
    if not saved_jds:
        st.warning(
            "No saved job descriptions found yet. Run a comparison on the **Job Matcher** page "
            "or switch to **Target Job Role** mode above."
        )
        st.stop()
    jd_map = {jd["id"]: f"#{jd['id']} — {jd['title']} ({jd.get('company') or 'Custom'})" for jd in saved_jds}
    selected_jd_id = st.selectbox(
        "Select Saved Job Description",
        options=list(jd_map.keys()),
        format_func=lambda jid: jd_map[jid],
    )
    chosen_jd = next(jd for jd in saved_jds if jd["id"] == selected_jd_id)
    gap_report = recommender.analyze_skill_gap_for_jd(
        extracted_skills=parsed.skills,
        jd_skills=chosen_jd["extracted_skills"],
        target_name=chosen_jd["title"],
    )

st.markdown("---")

# Summary KPIs
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Target Benchmark", gap_report.target_name, "Selected skill profile")
with k2:
    render_kpi_card(
        "Skill Readiness",
        f"{gap_report.readiness_score:.1f}%",
        f"{len(gap_report.present_skills)} / {len(gap_report.present_skills) + len(gap_report.missing_skills)} target skills",
    )
with k3:
    render_kpi_card("Skills Present", str(len(gap_report.present_skills)), "Verified in resume")
with k4:
    render_kpi_card("Skills to Learn", str(len(gap_report.missing_skills)), "Actionable gap items")

st.markdown("")

# Visual Charts: Radar Profile + Grouped Bar across 6 Categories
v1, v2 = st.columns(2)

labels = [gap_report.category_summary[c]["label"] for c in CATEGORY_ORDER]
present_counts = [gap_report.category_summary[c]["present_count"] for c in CATEGORY_ORDER]
missing_counts = [gap_report.category_summary[c]["missing_count"] for c in CATEGORY_ORDER]
completion_vals = [
    gap_report.category_summary[c]["completion_pct"]
    if gap_report.category_summary[c]["completion_pct"] is not None
    else 0.0
    for c in CATEGORY_ORDER
]

with v1:
    st.markdown("#### Category Readiness Radar")
    # Close the radar polygon cleanly
    radar_labels = labels + [labels[0]]
    radar_values = completion_vals + [completion_vals[0]]
    fig_radar = go.Figure(
        data=go.Scatterpolar(
            r=radar_values,
            theta=radar_labels,
            fill="toself",
            fillcolor="rgba(79, 70, 229, 0.18)",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(size=6, color=COLORS["primary"]),
        )
    )
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], ticksuffix="%", gridcolor="#E2E8F0"),
            angularaxis=dict(gridcolor="#E2E8F0"),
        ),
        showlegend=False,
        height=350,
        margin=dict(l=45, r=45, t=25, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=11),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with v2:
    st.markdown("#### Present vs Missing Skills by Category")
    fig_bar = go.Figure(
        data=[
            go.Bar(name="Present in Resume", x=labels, y=present_counts, marker_color=COLORS["success"]),
            go.Bar(name="Missing (Gap)", x=labels, y=missing_counts, marker_color=COLORS["danger"]),
        ]
    )
    fig_bar.update_layout(
        barmode="stack",
        height=350,
        margin=dict(l=10, r=10, t=25, b=10),
        yaxis=dict(title="Number of Skills", dtick=1, gridcolor="#E2E8F0"),
        xaxis=dict(tickangle=-18),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=11),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# 6-Category Detailed Cards
st.markdown("#### Detailed Breakdown Across All 6 Skill Categories")
row1 = st.columns(3)
row2 = st.columns(3)
grid_cols = list(row1) + list(row2)

for idx, cat_key in enumerate(CATEGORY_ORDER):
    info = gap_report.category_summary[cat_key]
    with grid_cols[idx]:
        pct_str = f"{info['completion_pct']:.0f}% covered" if info["completion_pct"] is not None else "Not required for target"
        st.markdown(f"**{info['label']}** — *{pct_str}*")
        st.caption("Matched:")
        render_skill_chips(info["present"], variant="match", empty_text="None")
        st.caption("Missing:")
        render_skill_chips(info["missing"], variant="missing", empty_text="No gap in this category")

st.markdown("---")

# Prioritized Learning Roadmap
st.markdown("#### Recommended Skills to Learn (Prioritized Roadmap)")
if gap_report.learning_recommendations:
    df_learn = pd.DataFrame(gap_report.learning_recommendations)[
        ["priority", "skill", "category", "recommendation"]
    ].rename(
        columns={
            "priority": "Priority",
            "skill": "Skill to Learn",
            "category": "Category",
            "recommendation": "Practical Next Step",
        }
    )
    st.dataframe(df_learn, use_container_width=True, hide_index=True)
else:
    st.success(f"Excellent! Your resume covers every tracked skill for **{gap_report.target_name}**.")
