"""Page 5: Transparent Skill-Based Job Role Recommendations."""

from __future__ import annotations

from html import escape
import plotly.graph_objects as go
import streamlit as st

from modules.config import COLORS
from modules.ui_components import (
    hydrate_parsed_resume,
    render_page_header,
    render_resume_selector,
    render_skill_chips,
    setup_page,
)

services = setup_page(title="Job Recommendations", icon="💼")
db = services["db"]
recommender = services["recommender"]

render_page_header(
    title="Job Role Recommendations",
    subtitle=(
        "Deterministic, transparent role matching across 7 core engineering tracks based strictly on "
        "your extracted technical skills (65% Core Skills Weight + 35% Supporting Skills Weight)."
    ),
    badge="Transparent Weighted Scoring",
)

record = render_resume_selector(db, key="role_rec_resume_selector")
if record is None:
    if st.button("Go to Resume Analyzer", type="primary"):
        st.switch_page("pages/2_Resume_Analyzer.py")
    st.stop()

parsed = hydrate_parsed_resume(record)
recommendations = recommender.recommend_roles(parsed.skills)

if not parsed.skills:
    st.warning(
        "No technical skills were extracted from this resume, so role match scores are 0%. "
        "Make sure your resume includes a clear Technical Skills section."
    )

# Top 3 Recommended Role Cards
st.markdown("### Top Recommended Engineering Roles")
top3 = recommendations[:3]
cols = st.columns(3)
for idx, rec in enumerate(top3, start=1):
    with cols[idx - 1]:
        st.markdown(
            f"""
            <div class="role-card">
                <span class="role-rank-badge">#{idx} Best Fit</span>
                <div class="role-title">{escape(rec.role)}</div>
                <div class="role-score">{rec.match_score:.1f}%</div>
                <div style="font-size:0.8rem;color:#64748B;margin:0.4rem 0 0.5rem 0;">
                    Core: <strong>{rec.core_match_pct:.0f}%</strong> &nbsp;•&nbsp; Supporting: <strong>{rec.supporting_match_pct:.0f}%</strong>
                </div>
                <div style="font-size:0.83rem;color:#334155;line-height:1.45;">
                    {escape(rec.summary)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("")

# Horizontal Comparison Chart across all 7 Roles
st.markdown("### Compatibility Across All 7 Engineering Roles")
sorted_for_chart = list(reversed(recommendations))
role_names = [r.role for r in sorted_for_chart]
scores = [r.match_score for r in sorted_for_chart]
bar_colors = [
    COLORS["success"] if s >= 65 else (COLORS["primary"] if s >= 40 else COLORS["slate_500"])
    for s in scores
]

fig_roles = go.Figure(
    go.Bar(
        x=scores,
        y=role_names,
        orientation="h",
        text=[f"{s:.1f}%" for s in scores],
        textposition="outside",
        marker_color=bar_colors,
    )
)
fig_roles.update_layout(
    height=340,
    margin=dict(l=10, r=55, t=15, b=10),
    xaxis=dict(range=[0, 112], title="Weighted Match Score (%)", gridcolor="#E2E8F0"),
    yaxis=dict(title=""),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", size=12),
)
st.plotly_chart(fig_roles, use_container_width=True)

# Transparent Breakdown per Role
st.markdown("### Transparent Role-by-Role Skill Breakdown")
st.caption(
    "Every score is computed deterministically from your extracted skills: "
    "`Score = 0.65 × (Matched Core / Total Core) + 0.35 × (Matched Supporting / Total Supporting)`."
)

for idx, rec in enumerate(recommendations, start=1):
    with st.expander(f"#{idx} {rec.role} — {rec.match_score:.1f}% Match", expanded=(idx == 1)):
        st.info(rec.explanation)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Matched Core Skills ({len(rec.matched_core_skills)})**")
            render_skill_chips(rec.matched_core_skills, variant="match", empty_text="None matched yet")
            st.markdown(f"**Matched Supporting Skills ({len(rec.matched_supporting_skills)})**")
            render_skill_chips(rec.matched_supporting_skills, variant="primary", empty_text="None matched yet")
        with c2:
            st.markdown(f"**Missing Core Skills ({len(rec.missing_core_skills)})**")
            render_skill_chips(rec.missing_core_skills, variant="missing", empty_text="All core skills covered!")
            st.markdown(f"**Missing Supporting Skills ({len(rec.missing_supporting_skills)})**")
            render_skill_chips(rec.missing_supporting_skills, variant="neutral", empty_text="All supporting skills covered!")
        st.markdown(f"**Interview & Placement Tip:** {rec.career_tips}")
