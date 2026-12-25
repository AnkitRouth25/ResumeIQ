"""Transparent ATS-style Compatibility Analyzer for ResumeIQ.

Evaluates resume structure, section completeness, technical skill density,
quantified achievements, and formatting heuristics to compute an estimated
compatibility score out of 100. Explicitly communicates that this is an
estimated heuristic score, not an official score from a commercial ATS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from modules.resume_parser import ParsedResume
from modules.text_preprocessor import (
    detect_action_verbs,
    detect_weak_phrases,
    extract_quantified_metrics,
)


ATS_DISCLAIMER = (
    "Disclaimer: This ATS Compatibility Score is an estimated, transparent local "
    "heuristic score (out of 100) based on resume structure, section completeness, "
    "keyword depth, quantified achievements, and formatting signals. It is NOT an "
    "official score from a commercial Applicant Tracking System (such as Workday, "
    "Greenhouse, Lever, or Taleo)."
)

ESSENTIAL_SECTIONS = ("education", "experience", "projects", "skills")
RECOMMENDED_SECTIONS = ("summary", "certifications")


@dataclass
class ATSAnalysisResult:
    """Detailed output from the ATS compatibility analysis."""

    total_score: int
    grade: str
    category_scores: dict[str, dict[str, Any]]
    present_sections: list[str]
    missing_sections: list[str]
    detected_issues: list[str]
    strengths: list[str]
    quantified_metrics: list[str] = field(default_factory=list)
    action_verbs: list[str] = field(default_factory=list)
    weak_phrases: list[str] = field(default_factory=list)
    disclaimer: str = ATS_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_score": self.total_score,
            "grade": self.grade,
            "category_scores": self.category_scores,
            "present_sections": self.present_sections,
            "missing_sections": self.missing_sections,
            "detected_issues": self.detected_issues,
            "strengths": self.strengths,
            "quantified_metrics": self.quantified_metrics,
            "action_verbs": self.action_verbs,
            "weak_phrases": self.weak_phrases,
            "disclaimer": self.disclaimer,
        }


class ATSAnalyzer:
    """Computes an itemized ATS compatibility score (0-100) with clear diagnostics."""

    def analyze(self, parsed: ParsedResume) -> ATSAnalysisResult:
        issues: list[str] = []
        strengths: list[str] = []

        # ------------------------------------------------------------------
        # 1. Contact Information Completeness (Max 15 pts)
        # ------------------------------------------------------------------
        contact_score = 0
        if parsed.candidate_name:
            contact_score += 4
        else:
            issues.append("Candidate name was not clearly detected in the top header.")

        if parsed.email:
            contact_score += 5
        else:
            issues.append("Missing email address — recruiters and ATS systems rely on a valid email.")

        if parsed.phone:
            contact_score += 4
        else:
            issues.append("Missing phone number in contact header.")

        if parsed.links:
            contact_score += 2
            strengths.append("Includes professional profile links (GitHub/LinkedIn/Portfolio).")
        else:
            issues.append("No GitHub or LinkedIn URL detected — adding portfolio links boosts technical credibility.")

        # ------------------------------------------------------------------
        # 2. Essential & Recommended Sections Coverage (Max 25 pts)
        # ------------------------------------------------------------------
        present_sections = sorted(
            [sec for sec, content in parsed.sections.items() if len(content) > 0]
        )
        all_checked = list(ESSENTIAL_SECTIONS) + list(RECOMMENDED_SECTIONS)
        missing_sections = [sec for sec in all_checked if sec not in present_sections]

        section_score = 0
        # Core sections: 5 pts each (20 pts max)
        for sec in ESSENTIAL_SECTIONS:
            if sec in present_sections:
                section_score += 5
            else:
                issues.append(f"Missing essential section: '{sec.title()}'.")

        # Recommended sections: 2.5 pts each (5 pts max, rounded cleanly)
        bonus_sections = sum(1 for sec in RECOMMENDED_SECTIONS if sec in present_sections)
        section_score += 5 if bonus_sections == 2 else (3 if bonus_sections == 1 else 0)
        if bonus_sections == 0:
            issues.append("Consider adding a concise Professional Summary or Certifications section.")

        if len(present_sections) >= 5:
            strengths.append(f"Well-structured resume with {len(present_sections)} clear standard sections.")

        # ------------------------------------------------------------------
        # 3. Technical Keyword & Skill Depth (Max 25 pts)
        # ------------------------------------------------------------------
        skill_count = len(parsed.skills)
        active_categories = sum(1 for skills in parsed.skills_by_category.values() if skills)

        if skill_count >= 12:
            skill_qty_pts = 18
            strengths.append(f"Strong technical keyword coverage ({skill_count} verified skills detected).")
        elif skill_count >= 8:
            skill_qty_pts = 14
        elif skill_count >= 5:
            skill_qty_pts = 10
            issues.append(f"Moderate skill density ({skill_count} skills). Expand relevant tools and frameworks.")
        elif skill_count >= 2:
            skill_qty_pts = 5
            issues.append(f"Low technical keyword count ({skill_count} skills). Add specific technologies used in projects.")
        else:
            skill_qty_pts = 0
            issues.append("Very few or zero recognized technical skills found.")

        # Breadth bonus across taxonomy categories (up to 7 pts)
        breadth_pts = min(7, active_categories * 2)
        skill_score = min(25, skill_qty_pts + breadth_pts)

        # ------------------------------------------------------------------
        # 4. Content Quality & Quantified Impact (Max 20 pts)
        # ------------------------------------------------------------------
        quantified_metrics = extract_quantified_metrics(parsed.raw_text)
        action_verbs = detect_action_verbs(parsed.raw_text)
        weak_phrases = detect_weak_phrases(parsed.raw_text)

        content_score = 0
        # Quantified achievements (max 8 pts)
        if len(quantified_metrics) >= 4:
            content_score += 8
            strengths.append(f"Demonstrates measurable impact with {len(quantified_metrics)} quantified metrics.")
        elif len(quantified_metrics) >= 2:
            content_score += 5
        elif len(quantified_metrics) == 1:
            content_score += 2
            issues.append("Only 1 measurable metric found — quantify outcomes with percentages, latency, or scale.")
        else:
            issues.append("No measurable achievements detected (e.g., %, latency reduction, user count, accuracy).")

        # Strong action verbs (max 6 pts)
        if len(action_verbs) >= 6:
            content_score += 6
            strengths.append("Uses strong engineering action verbs across descriptions.")
        elif len(action_verbs) >= 3:
            content_score += 4
        elif len(action_verbs) >= 1:
            content_score += 2
        else:
            issues.append("Lacks strong action verbs (e.g., engineered, automated, optimized, built).")

        # Bullet point usage (max 4 pts)
        if parsed.bullet_count >= 5:
            content_score += 4
        elif parsed.bullet_count >= 2:
            content_score += 2
        else:
            issues.append("Limited bullet point formatting — concise bullet points improve ATS and recruiter readability.")

        # Penalty/bonus for weak passive phrasing (max 2 pts)
        if not weak_phrases:
            content_score += 2
        else:
            issues.append(
                f"Detected passive phrasing ({', '.join(weak_phrases[:3])}) — replace with action-oriented impact statements."
            )

        content_score = min(20, content_score)

        # ------------------------------------------------------------------
        # 5. Formatting & Length Heuristics (Max 15 pts)
        # ------------------------------------------------------------------
        format_score = 0
        # Optimal page count for freshers / early-career engineers: 1-2 pages
        if 1 <= parsed.page_count <= 2:
            format_score += 6
            strengths.append(f"Concise {parsed.page_count}-page layout ideal for campus placements.")
        else:
            format_score += 2
            issues.append(
                f"Resume is {parsed.page_count} pages long. Campus placement resumes perform best at 1–2 pages."
            )

        # Word count balance (ideal range: 250–900 words)
        if 250 <= parsed.word_count <= 900:
            format_score += 6
        elif 150 <= parsed.word_count < 250 or 900 < parsed.word_count <= 1200:
            format_score += 3
            if parsed.word_count < 250:
                issues.append(
                    f"Resume appears brief ({parsed.word_count} words). Add richer project architecture and outcome details."
                )
            else:
                issues.append(
                    f"Resume is relatively dense ({parsed.word_count} words). Tighten bullets for quick scanning."
                )
        else:
            format_score += 1
            issues.append(
                f"Word count ({parsed.word_count} words) falls outside the typical 250–900 word sweet spot."
            )

        # Clean text extraction check (no excessive mojibake / pipe clutter)
        special_ratio = sum(1 for ch in parsed.raw_text if not ch.isalnum() and not ch.isspace()) / max(1, parsed.char_count)
        if special_ratio < 0.14:
            format_score += 3
        else:
            format_score += 1
            issues.append("High ratio of special characters/symbols detected; avoid heavy tables or decorative icons.")

        # ------------------------------------------------------------------
        # Aggregate Total Score
        # ------------------------------------------------------------------
        total_score = int(
            max(0, min(100, contact_score + section_score + skill_score + content_score + format_score))
        )

        if total_score >= 82:
            grade = "Excellent"
        elif total_score >= 68:
            grade = "Strong"
        elif total_score >= 50:
            grade = "Moderate"
        else:
            grade = "Needs Improvement"

        category_scores = {
            "contact": {"label": "Contact Info", "score": contact_score, "max": 15},
            "sections": {"label": "Section Structure", "score": section_score, "max": 25},
            "skills": {"label": "Technical Skills", "score": skill_score, "max": 25},
            "content": {"label": "Impact & Content", "score": content_score, "max": 20},
            "formatting": {"label": "Formatting & Length", "score": format_score, "max": 15},
        }

        return ATSAnalysisResult(
            total_score=total_score,
            grade=grade,
            category_scores=category_scores,
            present_sections=present_sections,
            missing_sections=missing_sections,
            detected_issues=issues,
            strengths=strengths,
            quantified_metrics=quantified_metrics,
            action_verbs=action_verbs,
            weak_phrases=weak_phrases,
            disclaimer=ATS_DISCLAIMER,
        )
