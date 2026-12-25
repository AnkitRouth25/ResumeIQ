"""Shared SaaS UI components, Plotly visualizations, and service wiring for ResumeIQ."""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from modules.ats_analyzer import ATSAnalysisResult, ATSAnalyzer
from modules.config import ASSETS_DIR, COLORS, SAMPLE_JDS_PATH, SAMPLE_RESUMES_DIR
from modules.database import DatabaseManager
from modules.job_matcher import JobMatcher
from modules.recommendation_engine import ImprovementSuggestion, RecommendationEngine
from modules.resume_parser import ParsedResume, ResumeParser
from modules.skill_extractor import SkillExtractor


@st.cache_resource
def get_services() -> dict[str, Any]:
    """Initialize and cache singleton core service instances."""
    skill_extractor = SkillExtractor()
    parser = ResumeParser(skill_extractor=skill_extractor)
    ats_analyzer = ATSAnalyzer()
    job_matcher = JobMatcher(skill_extractor=skill_extractor)
    recommender = RecommendationEngine(skill_extractor=skill_extractor)
    db = DatabaseManager()
    return {
        "skill_extractor": skill_extractor,
        "parser": parser,
        "ats_analyzer": ats_analyzer,
        "job_matcher": job_matcher,
        "recommender": recommender,
        "db": db,
    }


@st.cache_data
def load_sample_jds() -> list[dict[str, Any]]:
    """Load curated sample job descriptions from JSON."""
    with open(SAMPLE_JDS_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def list_sample_resume_files() -> list[Path]:
    """Return available synthetic sample PDF resume paths."""
    if not SAMPLE_RESUMES_DIR.exists():
        return []
    return sorted(SAMPLE_RESUMES_DIR.glob("*.pdf"))


def setup_page(title: str, icon: str = "📄") -> dict[str, Any]:
    """Configure Streamlit page, inject custom SaaS CSS, and render sidebar brand."""
    st.set_page_config(
        page_title=f"{title} | ResumeIQ",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    services = get_services()
    render_sidebar_brand(services["db"])
    return services


def inject_custom_css() -> None:
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar_brand(db: DatabaseManager) -> None:
    """Render brand header and active-resume status inside the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">
                    <span>ResumeIQ</span>
                    <span class="sidebar-brand-badge">AI/NLP</span>
                </div>
                <div class="sidebar-brand-sub">Resume Analyzer & Job Recommender</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active_id = st.session_state.get("active_resume_id")
        if active_id:
            rec = db.get_resume_by_id(active_id)
            if rec:
                display_name = rec.get("candidate_name") or rec["filename"]
                ats_score = rec["ats"]["ats_score"] if rec.get("ats") else "—"
                st.markdown(
                    f"""
                    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:0.7rem 0.85rem;margin-top:0.5rem;">
                        <div style="font-size:0.7rem;font-weight:600;text-transform:uppercase;color:#64748B;">Active Resume</div>
                        <div style="font-size:0.86rem;font-weight:600;color:#0F172A;margin-top:0.2rem;word-break:break-word;">{escape(str(display_name))}</div>
                        <div style="font-size:0.76rem;color:#4F46E5;margin-top:0.2rem;">ATS Score: <strong>{ats_score}/100</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    badge_html = f'<span class="header-pill">{escape(badge)}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-header-top">
                <h1>{escape(title)}</h1>
                {badge_html}
            </div>
            <p>{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{escape(label)}</div>
            <div class="kpi-value">{escape(value)}</div>
            <div class="kpi-sub">{escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_skill_chips(skills: list[str], variant: str = "neutral", empty_text: str = "None detected") -> None:
    """Render styled inline skill badges."""
    if not skills:
        st.markdown(
            f'<div style="font-size:0.85rem;color:#94A3B8;font-style:italic;padding:0.25rem 0;">{escape(empty_text)}</div>',
            unsafe_allow_html=True,
        )
        return
    cls = {
        "neutral": "chip-neutral",
        "primary": "chip-primary",
        "match": "chip-match",
        "missing": "chip-missing",
        "extra": "chip-extra",
    }.get(variant, "chip-neutral")
    chips_html = "".join(
        f'<span class="skill-chip {cls}">{escape(skill)}</span>' for skill in skills
    )
    st.markdown(f'<div class="chip-container">{chips_html}</div>', unsafe_allow_html=True)


def render_profile_field(label: str, value: str | None) -> None:
    if value:
        val_html = f'<div class="profile-field-value">{escape(value)}</div>'
    else:
        val_html = '<div class="profile-field-value profile-field-missing">Not detected</div>'
    st.markdown(
        f"""
        <div class="profile-field">
            <div class="profile-field-label">{escape(label)}</div>
            {val_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_suggestion_card(item: ImprovementSuggestion | dict[str, str]) -> None:
    data = item.to_dict() if isinstance(item, ImprovementSuggestion) else item
    priority = data.get("priority", "Medium")
    prio_lower = priority.lower()
    badge_cls = f"badge-{prio_lower}" if prio_lower in {"high", "medium", "low"} else "badge-medium"
    card_cls = f"prio-{prio_lower}" if prio_lower in {"high", "medium", "low"} else "prio-medium"

    st.markdown(
        f"""
        <div class="suggestion-card {card_cls}">
            <div class="suggestion-header">
                <div class="suggestion-title">{escape(data.get("title", ""))}</div>
                <div>
                    <span class="badge {badge_cls}">{escape(priority)} Priority</span>
                </div>
            </div>
            <div class="suggestion-detail"><strong>{escape(data.get("category", ""))}:</strong> {escape(data.get("detail", ""))}</div>
            <div class="suggestion-action"><strong>Action:</strong> {escape(data.get("action", ""))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_score_gauge(score: float, title: str = "Score") -> go.Figure:
    """Create a clean, modern SaaS Plotly gauge chart for 0–100 scores."""
    if score >= 75:
        bar_color = COLORS["success"]
    elif score >= 50:
        bar_color = COLORS["warning"]
    else:
        bar_color = COLORS["danger"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100" if title.startswith("ATS") else "%", "font": {"size": 34, "color": COLORS["slate_900"]}},
            title={"text": title, "font": {"size": 14, "color": COLORS["slate_500"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": COLORS["slate_200"]},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#FEF2F2"},
                    {"range": [50, 75], "color": "#FFFBEB"},
                    {"range": [75, 100], "color": "#ECFDF5"},
                ],
            },
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
    )
    return fig


def hydrate_parsed_resume(db_record: dict[str, Any]) -> ParsedResume:
    """Reconstruct a ParsedResume dataclass from a SQLite resume row."""
    ext = db_record.get("extracted", {})
    return ParsedResume(
        filename=db_record["filename"],
        file_size_bytes=db_record.get("file_size_bytes", 0),
        raw_text=db_record["raw_text"],
        page_count=db_record.get("page_count", 1),
        word_count=db_record.get("word_count", 0),
        char_count=ext.get("char_count", len(db_record["raw_text"])),
        bullet_count=ext.get("bullet_count", 0),
        candidate_name=db_record.get("candidate_name"),
        email=db_record.get("email"),
        phone=db_record.get("phone"),
        links=ext.get("links", []),
        skills=ext.get("skills", []),
        skills_by_category=ext.get("skills_by_category", {}),
        skill_counts=ext.get("skill_counts", {}),
        sections=ext.get("sections", {}),
        education=ext.get("education", []),
        experience=ext.get("experience", []),
        projects=ext.get("projects", []),
        certifications=ext.get("certifications", []),
        extraction_warnings=ext.get("extraction_warnings", []),
    )


def render_resume_selector(db: DatabaseManager, key: str = "resume_selector") -> dict[str, Any] | None:
    """Allow users to pick any saved resume from SQLite and synchronize active selection."""
    resumes = db.get_all_resumes()
    if not resumes:
        st.info(
            "No resumes have been analyzed yet. Visit **Resume Analyzer** to upload a PDF resume "
            "or try one of the built-in sample resumes."
        )
        return None

    options = {
        r["id"]: (
            f"#{r['id']} — {r['candidate_name'] or 'Unnamed Candidate'} "
            f"({r['filename']}) • ATS {r['ats_score'] if r['ats_score'] is not None else '—'}/100"
        )
        for r in resumes
    }
    ids = list(options.keys())

    default_id = st.session_state.get("active_resume_id")
    default_idx = ids.index(default_id) if default_id in ids else 0

    selected_id = st.selectbox(
        "Select Analyzed Resume",
        options=ids,
        index=default_idx,
        format_func=lambda rid: options[rid],
        key=key,
    )
    st.session_state["active_resume_id"] = selected_id
    return db.get_resume_by_id(selected_id)


def analyze_and_store_pdf(
    file_bytes: bytes,
    filename: str,
    services: dict[str, Any],
) -> tuple[int, ParsedResume, ATSAnalysisResult, list[ImprovementSuggestion]]:
    """Run full parse + ATS + suggestions pipeline and persist to SQLite."""
    parser: ResumeParser = services["parser"]
    ats_analyzer: ATSAnalyzer = services["ats_analyzer"]
    recommender: RecommendationEngine = services["recommender"]
    db: DatabaseManager = services["db"]

    parsed = parser.parse_pdf_bytes(file_bytes, filename=filename)
    ats_result = ats_analyzer.analyze(parsed)
    suggestions = recommender.generate_improvement_suggestions(parsed, ats_result)
    resume_id = db.save_resume_analysis(
        parsed=parsed,
        ats_result=ats_result,
        suggestions=[s.to_dict() for s in suggestions],
    )
    st.session_state["active_resume_id"] = resume_id
    return resume_id, parsed, ats_result, suggestions
