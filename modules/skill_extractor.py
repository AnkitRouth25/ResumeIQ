"""Regex-powered technical skill extraction engine for ResumeIQ.

Loads a structured JSON taxonomy and builds boundary-safe regular expressions
so tricky technical tokens (C, C++, C#, R, Go, Node.js, CI/CD, SQL) are
extracted accurately without substring false positives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from modules.config import SKILLS_TAXONOMY_PATH
from modules.text_preprocessor import normalize_text


CATEGORY_ORDER: tuple[str, ...] = (
    "programming",
    "database",
    "cloud",
    "frontend",
    "backend",
    "tools",
)


@dataclass
class SkillExtractionResult:
    """Structured output of technical skill extraction."""

    skills: list[str] = field(default_factory=list)
    by_category: dict[str, list[str]] = field(default_factory=dict)
    skill_counts: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skills": self.skills,
            "by_category": self.by_category,
            "skill_counts": self.skill_counts,
            "category_counts": self.category_counts,
        }


class SkillExtractor:
    """Extracts and categorizes technical skills from resumes and job descriptions."""

    # Short ambiguous language names requiring stricter context or exact case/token rules
    STRICT_SINGLE_LETTER_SKILLS = {"C", "R"}
    CASE_SENSITIVE_SHORT_ALIASES = {"Go"}

    def __init__(self, taxonomy_path: Path | None = None) -> None:
        self.taxonomy_path = taxonomy_path or SKILLS_TAXONOMY_PATH
        self._load_taxonomy()
        self._compile_patterns()

    def _load_taxonomy(self) -> None:
        with open(self.taxonomy_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        self.categories: dict[str, dict[str, str]] = raw.get("categories", {})
        self.skills_meta: dict[str, dict[str, Any]] = {}
        for item in raw.get("skills", []):
            self.skills_meta[item["name"]] = item

    def _build_token_pattern(self, term: str) -> re.Pattern[str]:
        """Create a boundary-safe regex that works for symbols like C++, C#, .NET, CI/CD."""
        escaped = re.escape(term)
        # Special handling for single-letter programming languages ('C' and 'R')
        # so they don't match initials like "B.Tech" or "Section C" loosely:
        # require uppercase C/R bounded by non-word/punctuation and NOT followed by ++ or # or dot-initial.
        if term in self.STRICT_SINGLE_LETTER_SKILLS:
            if term == "C":
                pattern = r"(?<![A-Za-z0-9_./+-])C(?![+#A-Za-z0-9_])(?!\s*\.\s*[A-Z])"
            else:
                pattern = r"(?<![A-Za-z0-9_./+-])R(?![A-Za-z0-9_])(?!\s*\.\s*[A-Z])"
            return re.compile(pattern)

        # 'Go' as a standalone word matches common English verb "go" if case-insensitive;
        # require capitalized "Go" (e.g., "Go, Python") while alias "golang" is case-insensitive.
        if term in self.CASE_SENSITIVE_SHORT_ALIASES:
            return re.compile(r"(?<![A-Za-z0-9_])Go(?![A-Za-z0-9_])")

        # For multi-character symbols containing +, #, ., / use negative lookarounds
        # instead of \b because \b breaks around non-word chars like '+' in 'C++'.
        pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
        # Prevent 'Java' from matching 'JavaScript' and 'C' aliases from clashing
        if term.lower() == "java":
            pattern = r"(?<![A-Za-z0-9_])java(?![A-Za-z0-9_]|script)"
        elif term.lower() == "spring":
            pattern = r"(?<![A-Za-z0-9_])spring(?:\s+boot|\s+framework|\s+mvc|\s+security)(?![A-Za-z0-9_])"
        elif term.lower() == "express":
            # Avoid matching plain English verb "express ideas"; require Express.js/ExpressJS
            # or capitalized "Express" in technical delimiters (e.g., "Node.js, Express, MongoDB").
            return re.compile(
                r"(?:(?<![A-Za-z0-9_])express(?:\.js|js)(?![A-Za-z0-9_]))"
                r"|(?:(?<![A-Za-z0-9_])Express(?=\s*[,/|)]|\s+and\s+(?:Node|MongoDB|React|PostgreSQL)|$))"
            )
        elif term.lower() == "node":
            pattern = r"(?<![A-Za-z0-9_])node(?:\.js|js)(?![A-Za-z0-9_])"
        elif term.lower() == "py":
            pattern = r"(?<![A-Za-z0-9_.])\.py(?![A-Za-z0-9_])"
        elif term.lower() == "ts":
            pattern = r"(?<![A-Za-z0-9_])TS(?![A-Za-z0-9_])"
            return re.compile(pattern)
        elif term.lower() == "js":
            pattern = r"(?<![A-Za-z0-9_])JS(?![A-Za-z0-9_])"
            return re.compile(pattern)
        elif term.lower() == "sh":
            pattern = r"(?<![A-Za-z0-9_.])\.sh(?![A-Za-z0-9_])"

        return re.compile(pattern, re.IGNORECASE)

    def _compile_patterns(self) -> None:
        self._compiled: dict[str, list[re.Pattern[str]]] = {}
        for canonical, meta in self.skills_meta.items():
            terms = [canonical, *meta.get("aliases", [])]
            self._compiled[canonical] = [self._build_token_pattern(t) for t in terms]

    def extract(self, text: str | None) -> SkillExtractionResult:
        """Extract all known technical skills from input text with counts and categories."""
        normalized = normalize_text(text)
        by_category: dict[str, list[str]] = {cat: [] for cat in CATEGORY_ORDER}
        skill_counts: dict[str, int] = {}

        if not normalized:
            return SkillExtractionResult(
                skills=[],
                by_category=by_category,
                skill_counts={},
                category_counts={cat: 0 for cat in CATEGORY_ORDER},
            )

        for canonical, patterns in self._compiled.items():
            total_hits = 0
            # Collect unique character spans so overlapping alias patterns do not double-count
            matched_spans: set[tuple[int, int]] = set()
            for pat in patterns:
                for match in pat.finditer(normalized):
                    span = match.span()
                    if span not in matched_spans:
                        matched_spans.add(span)
                        total_hits += 1

            # Extra safety check for standalone 'C' or 'R': verify it appears in a
            # technical context (e.g., comma/pipe/slash separated or near 'language'/'programming')
            # to avoid false positives from grade letters like "Grade C" or "Section R".
            if total_hits > 0 and canonical in self.STRICT_SINGLE_LETTER_SKILLS:
                if not self._verify_single_letter_context(normalized, canonical):
                    total_hits = 0

            if total_hits > 0:
                skill_counts[canonical] = total_hits
                category = self.skills_meta[canonical]["category"]
                if category not in by_category:
                    by_category[category] = []
                by_category[category].append(canonical)

        for cat in by_category:
            by_category[cat].sort()

        all_skills = sorted(skill_counts.keys())
        category_counts = {cat: len(by_category.get(cat, [])) for cat in CATEGORY_ORDER}

        return SkillExtractionResult(
            skills=all_skills,
            by_category=by_category,
            skill_counts=skill_counts,
            category_counts=category_counts,
        )

    def _verify_single_letter_context(self, text: str, letter: str) -> bool:
        """Verify single-letter skills ('C', 'R') occur in technical listing context."""
        if letter == "C":
            # Look for explicit 'c language', 'embedded c', or 'C,' / 'C/' / 'C |' / ', C'
            if re.search(r"\b(?:embedded\s+c|c\s+language|c\s+programming)\b", text, re.IGNORECASE):
                return True
            return bool(
                re.search(
                    r"(?:(?:skills|languages|programming|proficient|experience)\s*[:\-]?[^\n]{0,80}(?<![A-Za-z])C(?![+#A-Za-z]))"
                    r"|(?:(?<![A-Za-z])C(?:\s*[,/|]\s*(?:C\+\+|Python|Java|SQL|Bash|Verilog|Linux)))"
                    r"|(?:(?:Python|Java|C\+\+|SQL|MATLAB)\s*[,/|]\s*C(?![+#A-Za-z]))",
                    text,
                    re.IGNORECASE,
                )
            )
        if letter == "R":
            if re.search(r"\b(?:r\s+programming|r\s+language|rstudio|tidyverse)\b", text, re.IGNORECASE):
                return True
            return bool(
                re.search(
                    r"(?:(?:Python|SQL|MATLAB|SPSS|SAS)\s*[,/|]\s*R(?![A-Za-z]))"
                    r"|(?:(?<![A-Za-z])R\s*[,/|]\s*(?:Python|SQL|Tableau|Power\s*BI|Statistics))",
                    text,
                    re.IGNORECASE,
                )
            )
        return True

    def get_category(self, skill_name: str) -> str:
        """Return category key for a canonical skill name."""
        meta = self.skills_meta.get(skill_name)
        return meta["category"] if meta else "tools"

    def get_category_label(self, category_key: str) -> str:
        """Return human-readable label for a skill category."""
        cat = self.categories.get(category_key)
        return cat["label"] if cat else category_key.title()

    def get_learning_tip(self, skill_name: str) -> str:
        """Return practical learning guidance for a skill."""
        meta = self.skills_meta.get(skill_name)
        if meta and meta.get("learning_tip"):
            return meta["learning_tip"]
        return f"Build a focused hands-on project demonstrating {skill_name} and document outcomes clearly."

    def categorize_skills(self, skills: list[str]) -> dict[str, list[str]]:
        """Group an arbitrary list of canonical skills into the 6 taxonomy categories."""
        grouped: dict[str, list[str]] = {cat: [] for cat in CATEGORY_ORDER}
        for skill in sorted(set(skills)):
            cat = self.get_category(skill)
            grouped.setdefault(cat, []).append(skill)
        return grouped
