"""Job Description Matching Engine using Scikit-learn TF-IDF and Cosine Similarity.

Compares a candidate's resume against a target job description using:
1. Structured technical skill extraction & set overlap (matching / missing / additional)
2. TF-IDF vectorization (unigrams + bigrams) with cosine similarity
3. A transparent composite compatibility score combining both signals
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.skill_extractor import CATEGORY_ORDER, SkillExtractor
from modules.text_preprocessor import preprocess_for_tfidf


class JobMatchError(Exception):
    """Raised when job description matching inputs are invalid or empty."""


@dataclass
class JobMatchResult:
    """Comprehensive resume-vs-JD comparison metrics and skill classifications."""

    composite_score: float
    tfidf_similarity: float
    skill_match_score: float
    jd_skills: list[str]
    resume_skills: list[str]
    matching_skills: list[str]
    missing_skills: list[str]
    additional_skills: list[str]
    category_breakdown: dict[str, dict[str, Any]]
    top_jd_keywords: list[dict[str, Any]] = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "composite_score": self.composite_score,
            "tfidf_similarity": self.tfidf_similarity,
            "skill_match_score": self.skill_match_score,
            "jd_skills": self.jd_skills,
            "resume_skills": self.resume_skills,
            "matching_skills": self.matching_skills,
            "missing_skills": self.missing_skills,
            "additional_skills": self.additional_skills,
            "category_breakdown": self.category_breakdown,
            "top_jd_keywords": self.top_jd_keywords,
            "explanation": self.explanation,
        }


class JobMatcher:
    """Matches resumes against job descriptions with transparent ML/NLP scoring."""

    SKILL_WEIGHT = 0.60
    TFIDF_WEIGHT = 0.40

    def __init__(self, skill_extractor: SkillExtractor | None = None) -> None:
        self.skill_extractor = skill_extractor or SkillExtractor()

    def compute_tfidf_cosine(self, resume_text: str, jd_text: str) -> tuple[float, list[dict[str, Any]]]:
        """Compute TF-IDF cosine similarity (0-100%) and top weighted JD terms.

        Uses unigrams and bigrams over preprocessed domain-aware tokens so
        technical phrases (e.g., 'spring boot', 'restapi', 'machine_learning')
        contribute accurately to document similarity.
        """
        clean_resume = preprocess_for_tfidf(resume_text)
        clean_jd = preprocess_for_tfidf(jd_text)

        if not clean_resume or not clean_jd:
            return 0.0, []

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            token_pattern=r"(?u)\b[a-z0-9_]+\b",
        )
        try:
            tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])
        except ValueError:
            return 0.0, []

        sim_value = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        sim_pct = round(max(0.0, min(100.0, sim_value * 100.0)), 2)

        # Extract top-weighted JD keywords and whether they appear in the resume
        feature_names = vectorizer.get_feature_names_out()
        resume_vec = tfidf_matrix[0].toarray().flatten()
        jd_vec = tfidf_matrix[1].toarray().flatten()

        jd_terms = [
            (feature_names[idx], float(jd_vec[idx]), bool(resume_vec[idx] > 0))
            for idx in range(len(feature_names))
            if jd_vec[idx] > 0 and len(feature_names[idx]) >= 2
        ]
        jd_terms.sort(key=lambda item: item[1], reverse=True)

        top_keywords = [
            {
                "keyword": term.replace("_", " "),
                "weight": round(weight, 4),
                "in_resume": in_resume,
            }
            for term, weight, in_resume in jd_terms[:15]
        ]

        return sim_pct, top_keywords

    def match(
        self,
        resume_text: str,
        jd_text: str,
        resume_skills: list[str] | None = None,
    ) -> JobMatchResult:
        """Compare resume content and skills against a job description."""
        if not resume_text or not resume_text.strip():
            raise JobMatchError("Resume text is empty. Please upload or select a resume first.")
        if not jd_text or len(jd_text.strip()) < 20:
            raise JobMatchError(
                "Job description is too short. Please paste a complete job description (at least 20 characters)."
            )

        extracted_resume = (
            sorted(set(resume_skills))
            if resume_skills is not None
            else self.skill_extractor.extract(resume_text).skills
        )
        extracted_jd = self.skill_extractor.extract(jd_text).skills

        resume_set = set(extracted_resume)
        jd_set = set(extracted_jd)

        matching_skills = sorted(resume_set.intersection(jd_set))
        missing_skills = sorted(jd_set.difference(resume_set))
        additional_skills = sorted(resume_set.difference(jd_set))

        tfidf_similarity, top_jd_keywords = self.compute_tfidf_cosine(resume_text, jd_text)

        if jd_set:
            skill_match_score = round((len(matching_skills) / len(jd_set)) * 100.0, 2)
            composite_score = round(
                (self.SKILL_WEIGHT * skill_match_score) + (self.TFIDF_WEIGHT * tfidf_similarity),
                2,
            )
            explanation = (
                f"Composite Score = {int(self.SKILL_WEIGHT * 100)}% Skill Overlap ({skill_match_score:.1f}%) "
                f"+ {int(self.TFIDF_WEIGHT * 100)}% TF-IDF Cosine Similarity ({tfidf_similarity:.1f}%)."
            )
        else:
            # If the JD contains no recognized skills from our taxonomy, fall back cleanly to TF-IDF
            skill_match_score = 0.0
            composite_score = tfidf_similarity
            explanation = (
                "No recognized technical skills were found in the job description; "
                f"score is based purely on TF-IDF Cosine Similarity ({tfidf_similarity:.1f}%)."
            )

        # Build category-wise comparison for visual charts
        matching_by_cat = self.skill_extractor.categorize_skills(matching_skills)
        missing_by_cat = self.skill_extractor.categorize_skills(missing_skills)
        additional_by_cat = self.skill_extractor.categorize_skills(additional_skills)

        category_breakdown: dict[str, dict[str, Any]] = {}
        for cat in CATEGORY_ORDER:
            matched_list = matching_by_cat.get(cat, [])
            missing_list = missing_by_cat.get(cat, [])
            extra_list = additional_by_cat.get(cat, [])
            required_total = len(matched_list) + len(missing_list)
            coverage_pct = (
                round((len(matched_list) / required_total) * 100.0, 1)
                if required_total > 0
                else None
            )
            category_breakdown[cat] = {
                "label": self.skill_extractor.get_category_label(cat),
                "matched": matched_list,
                "missing": missing_list,
                "additional": extra_list,
                "matched_count": len(matched_list),
                "missing_count": len(missing_list),
                "required_count": required_total,
                "coverage_pct": coverage_pct,
            }

        return JobMatchResult(
            composite_score=composite_score,
            tfidf_similarity=tfidf_similarity,
            skill_match_score=skill_match_score,
            jd_skills=extracted_jd,
            resume_skills=extracted_resume,
            matching_skills=matching_skills,
            missing_skills=missing_skills,
            additional_skills=additional_skills,
            category_breakdown=category_breakdown,
            top_jd_keywords=top_jd_keywords,
            explanation=explanation,
        )
