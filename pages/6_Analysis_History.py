"""Page 6: SQLite Analysis History & CRUD Record Management."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.ui_components import (
    render_page_header,
    render_skill_chips,
    setup_page,
)

services = setup_page(title="Analysis History", icon="🗂️")
db = services["db"]

render_page_header(
    title="Analysis History & Records",
    subtitle="Inspect, filter, export, activate, or remove saved resume analyses and job description matches stored in SQLite.",
    badge="SQLite CRUD Manager",
)

tab_resumes, tab_matches = st.tabs(["Saved Resume Analyses", "Job Match History"])

# ------------------------------------------------------------------
# Tab 1: Resume Analyses
# ------------------------------------------------------------------
with tab_resumes:
    resumes = db.get_all_resumes()
    if not resumes:
        st.info("No saved resume analyses yet. Upload a resume in **Resume Analyzer** to get started.")
    else:
        search_q = st.text_input(
            "Filter by candidate name or filename",
            placeholder="Type a name or filename...",
            key="hist_resume_search",
        ).strip().lower()

        filtered = [
            r for r in resumes
            if not search_q
            or search_q in (r.get("candidate_name") or "").lower()
            or search_q in (r.get("filename") or "").lower()
        ]

        df_res = pd.DataFrame(filtered)[
            ["id", "candidate_name", "filename", "email", "ats_score", "grade", "skill_count", "word_count", "created_at"]
        ].rename(
            columns={
                "id": "ID",
                "candidate_name": "Candidate",
                "filename": "Filename",
                "email": "Email",
                "ats_score": "ATS Score",
                "grade": "Grade",
                "skill_count": "Skills",
                "word_count": "Words",
                "created_at": "Timestamp (UTC)",
            }
        )
        df_res["Candidate"] = df_res["Candidate"].fillna("Not detected")
        df_res["Email"] = df_res["Email"].fillna("Not detected")
        st.dataframe(df_res, use_container_width=True, hide_index=True)

        csv_data = df_res.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export Resume History (CSV)",
            data=csv_data,
            file_name="resumeiq_resume_history.csv",
            mime="text/csv",
        )

        st.markdown("---")
        st.markdown("#### Inspect or Manage a Record")
        id_map = {
            r["id"]: f"#{r['id']} — {r.get('candidate_name') or 'Unnamed'} ({r['filename']})"
            for r in filtered
        } if filtered else {}

        if id_map:
            selected_id = st.selectbox(
                "Select Resume Record",
                options=list(id_map.keys()),
                format_func=lambda rid: id_map[rid],
                key="hist_selected_resume_id",
            )
            detail = db.get_resume_by_id(selected_id)

            act1, act2, act3 = st.columns([1.2, 1.2, 1.2])
            with act1:
                if st.button("Set as Active & Open Analyzer", type="primary", use_container_width=True):
                    st.session_state["active_resume_id"] = selected_id
                    st.switch_page("pages/2_Resume_Analyzer.py")
            with act2:
                if st.button("Use in Job Matcher", use_container_width=True):
                    st.session_state["active_resume_id"] = selected_id
                    st.switch_page("pages/3_Job_Matcher.py")
            with act3:
                if st.button("Delete Selected Resume", use_container_width=True):
                    deleted = db.delete_resume(selected_id)
                    if deleted:
                        if st.session_state.get("active_resume_id") == selected_id:
                            st.session_state.pop("active_resume_id", None)
                        st.success(f"Deleted resume record #{selected_id} and its linked records.")
                        st.rerun()

            if detail:
                with st.expander(f"Stored Details for Record #{selected_id}", expanded=True):
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Estimated ATS Score", f"{detail['ats']['ats_score']}/100" if detail.get("ats") else "—")
                    d2.metric("Extracted Skills", str(len(detail.get("skill_records", []))))
                    d3.metric("Pages / Words", f"{detail['page_count']}p / {detail['word_count']}w")

                    st.markdown("**Extracted Skills**")
                    render_skill_chips(
                        [s["skill_name"] for s in detail.get("skill_records", [])],
                        variant="primary",
                    )

                    if detail.get("ats") and detail["ats"].get("missing_sections"):
                        st.markdown("**Missing Sections**")
                        render_skill_chips(
                            [s.title() for s in detail["ats"]["missing_sections"]],
                            variant="missing",
                        )

# ------------------------------------------------------------------
# Tab 2: Job Matches
# ------------------------------------------------------------------
with tab_matches:
    matches = db.get_all_job_matches()
    if not matches:
        st.info("No job description matches recorded yet. Visit **Job Matcher** to run a comparison.")
    else:
        df_m = pd.DataFrame(matches)[
            [
                "id",
                "candidate_name",
                "resume_filename",
                "job_title",
                "company",
                "composite_score",
                "tfidf_similarity",
                "skill_match_score",
                "matched_at",
            ]
        ].rename(
            columns={
                "id": "Match ID",
                "candidate_name": "Candidate",
                "resume_filename": "Resume File",
                "job_title": "Job Title",
                "company": "Company",
                "composite_score": "Composite %",
                "tfidf_similarity": "TF-IDF %",
                "skill_match_score": "Skill %",
                "matched_at": "Matched (UTC)",
            }
        )
        df_m["Candidate"] = df_m["Candidate"].fillna("Unnamed")
        df_m["Company"] = df_m["Company"].fillna("—")
        st.dataframe(df_m, use_container_width=True, hide_index=True)

        st.download_button(
            "Export Job Match History (CSV)",
            data=df_m.to_csv(index=False).encode("utf-8"),
            file_name="resumeiq_job_matches.csv",
            mime="text/csv",
        )

        st.markdown("---")
        match_map = {
            m["id"]: f"Match #{m['id']} — {m.get('candidate_name') or m['resume_filename']} vs {m['job_title']} ({m['composite_score']:.1f}%)"
            for m in matches
        }
        sel_match_id = st.selectbox(
            "Select Job Match Record",
            options=list(match_map.keys()),
            format_func=lambda mid: match_map[mid],
            key="hist_selected_match_id",
        )
        chosen_m = next(m for m in matches if m["id"] == sel_match_id)

        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown(f"**Matching Skills ({len(chosen_m['matching_skills'])})**")
            render_skill_chips(chosen_m["matching_skills"], variant="match")
        with mc2:
            st.markdown(f"**Missing Skills ({len(chosen_m['missing_skills'])})**")
            render_skill_chips(chosen_m["missing_skills"], variant="missing")

        if st.button("Delete Selected Match Record"):
            if db.delete_job_match(sel_match_id):
                st.success(f"Deleted job match record #{sel_match_id}.")
                st.rerun()
