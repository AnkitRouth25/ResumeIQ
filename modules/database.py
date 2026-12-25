"""SQLite Database Layer for ResumeIQ.

Manages persistent storage and CRUD operations for:
- resumes (parsed candidate records and extracted structured JSON)
- resume_skills (normalized skill rows per resume for fast analytics)
- ats_analyses (itemized ATS scores, missing sections, issues, and suggestions)
- job_descriptions (saved JDs and extracted required skills)
- job_matches (resume-vs-JD TF-IDF & skill compatibility results)
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from modules.ats_analyzer import ATSAnalysisResult
from modules.config import DEFAULT_DB_PATH
from modules.job_matcher import JobMatchResult
from modules.resume_parser import ParsedResume


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS resumes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    candidate_name TEXT,
    email TEXT,
    phone TEXT,
    raw_text TEXT NOT NULL,
    extracted_json TEXT NOT NULL,
    word_count INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resume_skills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    resume_id INTEGER NOT NULL,
    skill_name TEXT NOT NULL,
    category TEXT NOT NULL,
    mention_count INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (resume_id) REFERENCES resumes(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ats_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    resume_id INTEGER NOT NULL,
    ats_score INTEGER NOT NULL,
    grade TEXT NOT NULL,
    contact_score INTEGER NOT NULL DEFAULT 0,
    section_score INTEGER NOT NULL DEFAULT 0,
    skill_score INTEGER NOT NULL DEFAULT 0,
    content_score INTEGER NOT NULL DEFAULT 0,
    format_score INTEGER NOT NULL DEFAULT 0,
    missing_sections_json TEXT NOT NULL DEFAULT '[]',
    issues_json TEXT NOT NULL DEFAULT '[]',
    suggestions_json TEXT NOT NULL DEFAULT '[]',
    analyzed_at TEXT NOT NULL,
    FOREIGN KEY (resume_id) REFERENCES resumes(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS job_descriptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    company TEXT,
    description_text TEXT NOT NULL,
    extracted_skills_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    resume_id INTEGER NOT NULL,
    job_description_id INTEGER NOT NULL,
    composite_score REAL NOT NULL,
    tfidf_similarity REAL NOT NULL,
    skill_match_score REAL NOT NULL,
    matching_skills_json TEXT NOT NULL DEFAULT '[]',
    missing_skills_json TEXT NOT NULL DEFAULT '[]',
    additional_skills_json TEXT NOT NULL DEFAULT '[]',
    matched_at TEXT NOT NULL,
    FOREIGN KEY (resume_id) REFERENCES resumes(id) ON DELETE CASCADE,
    FOREIGN KEY (job_description_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_resume_skills_resume_id ON resume_skills(resume_id);
CREATE INDEX IF NOT EXISTS idx_resume_skills_name ON resume_skills(skill_name);
CREATE INDEX IF NOT EXISTS idx_ats_resume_id ON ats_analyses(resume_id);
CREATE INDEX IF NOT EXISTS idx_job_matches_resume_id ON job_matches(resume_id);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class DatabaseManager:
    """SQLite persistence manager with atomic transactions and clean CRUD methods."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path is not None:
            self.db_path = Path(db_path)
        else:
            self.db_path = Path(os.getenv("RESUMEIQ_DB_PATH", str(DEFAULT_DB_PATH)))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create all tables and indexes if they do not already exist."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Resumes & ATS Analyses CRUD
    # ------------------------------------------------------------------
    def save_resume_analysis(
        self,
        parsed: ParsedResume,
        ats_result: ATSAnalysisResult,
        suggestions: list[dict[str, Any]] | None = None,
    ) -> int:
        """Persist a parsed resume, its extracted skills, and its ATS score atomically."""
        now = _utc_now_iso()
        extracted_payload = json.dumps(parsed.to_dict(), ensure_ascii=False)
        cats = ats_result.category_scores

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO resumes (
                    filename, file_size_bytes, candidate_name, email, phone,
                    raw_text, extracted_json, word_count, page_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parsed.filename,
                    parsed.file_size_bytes,
                    parsed.candidate_name,
                    parsed.email,
                    parsed.phone,
                    parsed.raw_text,
                    extracted_payload,
                    parsed.word_count,
                    parsed.page_count,
                    now,
                ),
            )
            resume_id = int(cursor.lastrowid)

            # Insert normalized skill rows
            skill_rows: list[tuple[int, str, str, int]] = []
            for category, skills in parsed.skills_by_category.items():
                for skill in skills:
                    count = int(parsed.skill_counts.get(skill, 1))
                    skill_rows.append((resume_id, skill, category, count))

            if skill_rows:
                conn.executemany(
                    """
                    INSERT INTO resume_skills (resume_id, skill_name, category, mention_count)
                    VALUES (?, ?, ?, ?)
                    """,
                    skill_rows,
                )

            # Insert ATS analysis record
            conn.execute(
                """
                INSERT INTO ats_analyses (
                    resume_id, ats_score, grade,
                    contact_score, section_score, skill_score, content_score, format_score,
                    missing_sections_json, issues_json, suggestions_json, analyzed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resume_id,
                    ats_result.total_score,
                    ats_result.grade,
                    cats["contact"]["score"],
                    cats["sections"]["score"],
                    cats["skills"]["score"],
                    cats["content"]["score"],
                    cats["formatting"]["score"],
                    json.dumps(ats_result.missing_sections),
                    json.dumps(ats_result.detected_issues),
                    json.dumps(suggestions or []),
                    now,
                ),
            )

        return resume_id

    def get_all_resumes(self) -> list[dict[str, Any]]:
        """Fetch all saved resumes joined with their latest ATS analysis and skill count."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    r.id,
                    r.filename,
                    r.file_size_bytes,
                    r.candidate_name,
                    r.email,
                    r.phone,
                    r.word_count,
                    r.page_count,
                    r.created_at,
                    a.ats_score,
                    a.grade,
                    (SELECT COUNT(*) FROM resume_skills rs WHERE rs.resume_id = r.id) AS skill_count
                FROM resumes r
                LEFT JOIN ats_analyses a
                    ON a.id = (
                        SELECT id FROM ats_analyses
                        WHERE resume_id = r.id
                        ORDER BY id DESC LIMIT 1
                    )
                ORDER BY r.id DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_resume_by_id(self, resume_id: int) -> dict[str, Any] | None:
        """Fetch full resume details including parsed JSON, skills, and latest ATS analysis."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM resumes WHERE id = ?", (resume_id,)).fetchone()
            if not row:
                return None

            record = dict(row)
            record["extracted"] = json.loads(record["extracted_json"])

            skill_rows = conn.execute(
                "SELECT skill_name, category, mention_count FROM resume_skills WHERE resume_id = ? ORDER BY skill_name",
                (resume_id,),
            ).fetchall()
            record["skill_records"] = [dict(s) for s in skill_rows]

            ats_row = conn.execute(
                "SELECT * FROM ats_analyses WHERE resume_id = ? ORDER BY id DESC LIMIT 1",
                (resume_id,),
            ).fetchone()
            if ats_row:
                ats_dict = dict(ats_row)
                ats_dict["missing_sections"] = json.loads(ats_dict["missing_sections_json"])
                ats_dict["issues"] = json.loads(ats_dict["issues_json"])
                ats_dict["suggestions"] = json.loads(ats_dict["suggestions_json"])
                record["ats"] = ats_dict
            else:
                record["ats"] = None

        return record

    def update_resume_candidate_info(
        self,
        resume_id: int,
        candidate_name: str | None = None,
        email: str | None = None,
        phone: str | None = None,
    ) -> bool:
        """Update contact fields on an existing resume record."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE resumes
                SET candidate_name = COALESCE(?, candidate_name),
                    email = COALESCE(?, email),
                    phone = COALESCE(?, phone)
                WHERE id = ?
                """,
                (candidate_name, email, phone, resume_id),
            )
            return cursor.rowcount > 0

    def delete_resume(self, resume_id: int) -> bool:
        """Delete a resume and cascade-delete its skills, ATS records, and job matches."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM resumes WHERE id = ?", (resume_id,))
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Job Descriptions & Job Matches CRUD
    # ------------------------------------------------------------------
    def save_job_description(
        self,
        title: str,
        description_text: str,
        extracted_skills: list[str],
        company: str | None = None,
    ) -> int:
        """Insert a job description record and return its ID."""
        now = _utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO job_descriptions (title, company, description_text, extracted_skills_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    title.strip() or "Untitled Job Description",
                    (company or "").strip() or None,
                    description_text.strip(),
                    json.dumps(sorted(set(extracted_skills))),
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def get_all_job_descriptions(self) -> list[dict[str, Any]]:
        """Return all stored job descriptions ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM job_descriptions ORDER BY id DESC"
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["extracted_skills"] = json.loads(item["extracted_skills_json"])
            results.append(item)
        return results

    def delete_job_description(self, jd_id: int) -> bool:
        """Delete a job description and cascade-delete associated matches."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM job_descriptions WHERE id = ?", (jd_id,))
            return cursor.rowcount > 0

    def save_job_match(
        self,
        resume_id: int,
        job_description_id: int,
        match_result: JobMatchResult,
    ) -> int:
        """Persist a resume-to-JD match result."""
        now = _utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO job_matches (
                    resume_id, job_description_id,
                    composite_score, tfidf_similarity, skill_match_score,
                    matching_skills_json, missing_skills_json, additional_skills_json,
                    matched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resume_id,
                    job_description_id,
                    match_result.composite_score,
                    match_result.tfidf_similarity,
                    match_result.skill_match_score,
                    json.dumps(match_result.matching_skills),
                    json.dumps(match_result.missing_skills),
                    json.dumps(match_result.additional_skills),
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def get_all_job_matches(self) -> list[dict[str, Any]]:
        """Fetch all job matching results joined with resume and JD metadata."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    jm.id,
                    jm.resume_id,
                    jm.job_description_id,
                    r.filename AS resume_filename,
                    r.candidate_name,
                    jd.title AS job_title,
                    jd.company AS company,
                    jm.composite_score,
                    jm.tfidf_similarity,
                    jm.skill_match_score,
                    jm.matching_skills_json,
                    jm.missing_skills_json,
                    jm.additional_skills_json,
                    jm.matched_at
                FROM job_matches jm
                JOIN resumes r ON r.id = jm.resume_id
                JOIN job_descriptions jd ON jd.id = jm.job_description_id
                ORDER BY jm.id DESC
                """
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["matching_skills"] = json.loads(item["matching_skills_json"])
            item["missing_skills"] = json.loads(item["missing_skills_json"])
            item["additional_skills"] = json.loads(item["additional_skills_json"])
            results.append(item)
        return results

    def get_matches_for_resume(self, resume_id: int) -> list[dict[str, Any]]:
        """Fetch all job matches associated with a single resume."""
        return [m for m in self.get_all_job_matches() if m["resume_id"] == resume_id]

    def delete_job_match(self, match_id: int) -> bool:
        """Delete a single job match record."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM job_matches WHERE id = ?", (match_id,))
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Dashboard Analytics Aggregations
    # ------------------------------------------------------------------
    def get_dashboard_metrics(self) -> dict[str, Any]:
        """Return aggregated KPIs, top skills, ATS history, and recent records."""
        with self._connect() as conn:
            total_resumes = conn.execute("SELECT COUNT(*) FROM resumes").fetchone()[0]
            total_matches = conn.execute("SELECT COUNT(*) FROM job_matches").fetchone()[0]

            latest_ats_row = conn.execute(
                "SELECT ats_score, grade, analyzed_at FROM ats_analyses ORDER BY id DESC LIMIT 1"
            ).fetchone()
            avg_ats_row = conn.execute(
                "SELECT AVG(ats_score) FROM ats_analyses"
            ).fetchone()
            avg_match_row = conn.execute(
                "SELECT AVG(composite_score) FROM job_matches"
            ).fetchone()

            skill_rows = conn.execute(
                """
                SELECT skill_name, category, COUNT(DISTINCT resume_id) AS resume_freq
                FROM resume_skills
                GROUP BY skill_name, category
                ORDER BY resume_freq DESC, skill_name ASC
                LIMIT 15
                """
            ).fetchall()

            unique_skills_count = conn.execute(
                "SELECT COUNT(DISTINCT skill_name) FROM resume_skills"
            ).fetchone()[0]

            ats_trend_rows = conn.execute(
                """
                SELECT r.id, r.filename, r.candidate_name, a.ats_score, a.analyzed_at
                FROM ats_analyses a
                JOIN resumes r ON r.id = a.resume_id
                ORDER BY a.id ASC
                LIMIT 20
                """
            ).fetchall()

        top_skills = [dict(r) for r in skill_rows]
        category_dist = Counter(r["category"] for r in top_skills)

        return {
            "total_resumes": int(total_resumes),
            "total_matches": int(total_matches),
            "unique_skills_count": int(unique_skills_count),
            "latest_ats_score": int(latest_ats_row["ats_score"]) if latest_ats_row else None,
            "latest_ats_grade": latest_ats_row["grade"] if latest_ats_row else None,
            "avg_ats_score": round(float(avg_ats_row[0]), 1) if avg_ats_row and avg_ats_row[0] is not None else None,
            "avg_match_score": round(float(avg_match_row[0]), 1) if avg_match_row and avg_match_row[0] is not None else None,
            "top_skills": top_skills,
            "top_skill_categories": dict(category_dist),
            "ats_trend": [dict(r) for r in ats_trend_rows],
            "recent_resumes": self.get_all_resumes()[:8],
            "recent_matches": self.get_all_job_matches()[:8],
        }

    def clear_all_data(self) -> None:
        """Remove all rows from every table (primarily for tests and explicit resets)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM job_matches")
            conn.execute("DELETE FROM job_descriptions")
            conn.execute("DELETE FROM ats_analyses")
            conn.execute("DELETE FROM resume_skills")
            conn.execute("DELETE FROM resumes")
