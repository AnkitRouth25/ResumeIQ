"""PDF Resume parsing and structured information extraction using PyMuPDF (fitz).

Strictly avoids fabricating data: if a field (name, email, phone, experience,
certifications, etc.) cannot be extracted reliably from the document text, it
is returned as None or an empty list.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore[no-redef]

from modules.config import ALLOWED_EXTENSIONS, MAX_PDF_SIZE_BYTES, MAX_PDF_SIZE_MB
from modules.skill_extractor import SkillExtractor
from modules.text_preprocessor import count_words, normalize_text


class ResumeParseError(Exception):
    """Raised when an uploaded PDF fails validation or text extraction."""


# Canonical section headings mapped to regex patterns (case-insensitive, full-line headings)
SECTION_HEADER_PATTERNS: dict[str, re.Pattern[str]] = {
    "summary": re.compile(
        r"^(?:professional\s+summary|career\s+summary|summary|profile|about\s+me|career\s+objective|objective)\s*:?$",
        re.IGNORECASE,
    ),
    "education": re.compile(
        r"^(?:education|academic\s+background|academic\s+qualifications|qualifications|educational\s+qualifications)\s*:?$",
        re.IGNORECASE,
    ),
    "experience": re.compile(
        r"^(?:work\s+experience|professional\s+experience|experience|employment\s+history|internships|internship\s+experience|work\s+history)\s*:?$",
        re.IGNORECASE,
    ),
    "projects": re.compile(
        r"^(?:projects|academic\s+projects|personal\s+projects|key\s+projects|technical\s+projects|selected\s+projects)\s*:?$",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"^(?:skills|technical\s+skills|core\s+skills|key\s+skills|skills\s*&\s*technologies|technologies|tech\s+stack|competencies)\s*:?$",
        re.IGNORECASE,
    ),
    "certifications": re.compile(
        r"^(?:certifications|certificates|licenses\s*&\s*certifications|certifications\s*&\s*courses|courses|training\s*&\s*certifications)\s*:?$",
        re.IGNORECASE,
    ),
    "achievements": re.compile(
        r"^(?:achievements|awards|honors|honors\s*&\s*awards|extracurricular|accomplishments|publications)\s*:?$",
        re.IGNORECASE,
    ),
}

EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Supports Indian (+91 98111 22334, 9811122334), US (+1 555-123-4567), and international formats
PHONE_REGEX = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?\d{3,5}(?:[\s.-]?\d{3,5})?|\d{10})(?!\d)"
)

URL_REGEX = re.compile(
    r"(?:https?://)?(?:www\.)?(?:github\.com|linkedin\.com|gitlab\.com|portfolio|[a-zA-Z0-9-]+\.(?:dev|io|me|com|org))/[A-Za-z0-9_./-]*",
    re.IGNORECASE,
)

NON_NAME_KEYWORDS = {
    "resume", "curriculum", "vitae", "cv", "profile", "summary", "objective",
    "education", "experience", "skills", "projects", "certifications", "contact",
    "phone", "email", "address", "portfolio", "github", "linkedin", "page",
}


@dataclass
class ParsedResume:
    """Structured representation of an extracted resume."""

    filename: str
    file_size_bytes: int
    raw_text: str
    page_count: int
    word_count: int
    char_count: int
    bullet_count: int
    candidate_name: str | None = None
    email: str | None = None
    phone: str | None = None
    links: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    skills_by_category: dict[str, list[str]] = field(default_factory=dict)
    skill_counts: dict[str, int] = field(default_factory=dict)
    sections: dict[str, list[str]] = field(default_factory=dict)
    education: list[str] = field(default_factory=list)
    experience: list[str] = field(default_factory=list)
    projects: list[str] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    extraction_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "file_size_bytes": self.file_size_bytes,
            "page_count": self.page_count,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "bullet_count": self.bullet_count,
            "candidate_name": self.candidate_name,
            "email": self.email,
            "phone": self.phone,
            "links": self.links,
            "skills": self.skills,
            "skills_by_category": self.skills_by_category,
            "skill_counts": self.skill_counts,
            "sections": self.sections,
            "education": self.education,
            "experience": self.experience,
            "projects": self.projects,
            "certifications": self.certifications,
            "extraction_warnings": self.extraction_warnings,
        }


class ResumeParser:
    """Validates PDF uploads, extracts text via PyMuPDF, and structures key resume fields."""

    def __init__(self, skill_extractor: SkillExtractor | None = None) -> None:
        self.skill_extractor = skill_extractor or SkillExtractor()

    @staticmethod
    def validate_pdf_bytes(file_bytes: bytes | None, filename: str) -> None:
        """Validate uploaded file extension, size, non-emptiness, and PDF magic header."""
        if not filename:
            raise ResumeParseError("Missing filename. Please upload a valid PDF resume.")

        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ResumeParseError(
                f"Unsupported file type '{ext or 'unknown'}'. Only PDF (.pdf) files are accepted."
            )

        if not file_bytes or len(file_bytes) == 0:
            raise ResumeParseError("The uploaded PDF file is empty (0 bytes).")

        if len(file_bytes) > MAX_PDF_SIZE_BYTES:
            size_mb = len(file_bytes) / (1024 * 1024)
            raise ResumeParseError(
                f"File size ({size_mb:.2f} MB) exceeds the {MAX_PDF_SIZE_MB:.1f} MB upload limit."
            )

        # Verify PDF signature (%PDF-) near the beginning of the byte stream
        if b"%PDF-" not in file_bytes[:1024]:
            raise ResumeParseError(
                "Invalid PDF format: file header does not match a valid PDF document."
            )

    def extract_text_from_pdf_bytes(self, file_bytes: bytes, filename: str = "resume.pdf") -> tuple[str, int]:
        """Extract clean text and page count from validated PDF bytes using PyMuPDF."""
        self.validate_pdf_bytes(file_bytes, filename)

        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise ResumeParseError(
                f"Could not open PDF file (it may be corrupted or malformed): {exc}"
            ) from exc

        try:
            if doc.is_encrypted:
                raise ResumeParseError(
                    "This PDF is password-protected. Please upload an unlocked PDF resume."
                )

            page_count = len(doc)
            if page_count == 0:
                raise ResumeParseError("The PDF contains zero pages.")

            pages_text: list[str] = []
            for page in doc:
                # Extract text in natural reading order using sorted blocks
                text = page.get_text("text", sort=True)
                if text and text.strip():
                    pages_text.append(text)

            combined = normalize_text("\n\n".join(pages_text))
            if not combined or len(combined.strip()) < 20:
                raise ResumeParseError(
                    "No selectable text could be extracted from this PDF. "
                    "It may be an empty document or a scanned image-only PDF (OCR is not enabled)."
                )
            return combined, page_count
        finally:
            doc.close()

    def parse_pdf_bytes(self, file_bytes: bytes, filename: str = "resume.pdf") -> ParsedResume:
        """Full pipeline: validate PDF, extract text, parse sections, contacts, and skills."""
        raw_text, page_count = self.extract_text_from_pdf_bytes(file_bytes, filename)
        return self.parse_text(
            text=raw_text,
            filename=filename,
            file_size_bytes=len(file_bytes),
            page_count=page_count,
        )

    def parse_pdf_file(self, file_path: Path | str) -> ParsedResume:
        """Read a local PDF file from disk and parse it."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise ResumeParseError(f"PDF file not found: {path}")
        return self.parse_pdf_bytes(path.read_bytes(), filename=path.name)

    def parse_text(
        self,
        text: str,
        filename: str = "resume.pdf",
        file_size_bytes: int = 0,
        page_count: int = 1,
    ) -> ParsedResume:
        """Parse normalized resume text into structured sections and fields."""
        normalized = normalize_text(text)
        if not normalized:
            raise ResumeParseError("Resume text is empty after normalization.")

        lines = [line.strip() for line in normalized.split("\n") if line.strip()]
        warnings: list[str] = []

        email = self._extract_email(normalized)
        phone = self._extract_phone(normalized)
        links = self._extract_links(normalized)
        candidate_name = self._extract_candidate_name(lines, email)
        sections = self._extract_sections(lines)

        education = self._extract_section_entries(sections.get("education", []))
        experience = self._extract_section_entries(sections.get("experience", []))
        projects = self._extract_section_entries(sections.get("projects", []))
        certifications = self._extract_section_entries(sections.get("certifications", []))

        skill_result = self.skill_extractor.extract(normalized)

        bullet_count = sum(
            1 for line in lines if re.match(r"^(?:[-*]|\d+[.)])\s+", line)
        )
        word_count = count_words(normalized)

        if not candidate_name:
            warnings.append("Candidate name could not be reliably identified from the header.")
        if not email:
            warnings.append("No email address was detected.")
        if not phone:
            warnings.append("No phone number was detected.")
        if not sections:
            warnings.append("Standard section headings (Education, Experience, Skills, Projects) were not clearly detected.")

        return ParsedResume(
            filename=filename,
            file_size_bytes=file_size_bytes or len(normalized.encode("utf-8")),
            raw_text=normalized,
            page_count=page_count,
            word_count=word_count,
            char_count=len(normalized),
            bullet_count=bullet_count,
            candidate_name=candidate_name,
            email=email,
            phone=phone,
            links=links,
            skills=skill_result.skills,
            skills_by_category=skill_result.by_category,
            skill_counts=skill_result.skill_counts,
            sections=sections,
            education=education,
            experience=experience,
            projects=projects,
            certifications=certifications,
            extraction_warnings=warnings,
        )

    @staticmethod
    def _extract_email(text: str) -> str | None:
        match = EMAIL_REGEX.search(text)
        return match.group(0) if match else None

    @staticmethod
    def _extract_phone(text: str) -> str | None:
        # Remove date ranges like 2022 - 2026 so they are never mistaken for phone numbers
        scrubbed = re.sub(r"\b(?:19|20)\d{2}\s*[-–to]+\s*(?:(?:19|20)\d{2}|present|current)\b", " ", text, flags=re.IGNORECASE)
        for match in PHONE_REGEX.finditer(scrubbed):
            candidate = match.group(0).strip()
            digits_only = re.sub(r"\D", "", candidate)
            if 10 <= len(digits_only) <= 15:
                return candidate
        return None

    @staticmethod
    def _extract_links(text: str) -> list[str]:
        found = [m.group(0).rstrip(".,;)") for m in URL_REGEX.finditer(text)]
        # Exclude email domain false matches
        cleaned = [u for u in found if "@" not in u]
        return list(dict.fromkeys(cleaned))

    @staticmethod
    def _extract_candidate_name(lines: list[str], email: str | None) -> str | None:
        """Heuristically extract candidate name from top header lines without inventing data."""
        for line in lines[:6]:
            # Strip pipe-delimited contact info if name is on the same first line
            candidate = line.split("|")[0].strip()
            if not candidate or len(candidate) < 3 or len(candidate) > 50:
                continue
            if "@" in candidate or "http" in candidate.lower() or "www." in candidate.lower():
                continue
            if re.search(r"\d", candidate):
                continue

            # Ignore known section titles or document labels
            lower_tokens = set(re.findall(r"[a-z]+", candidate.lower()))
            if not lower_tokens or lower_tokens.intersection(NON_NAME_KEYWORDS):
                continue

            # Must look like 2 to 4 alphabetic name tokens (allowing dots/hyphens/apostrophes)
            words = candidate.split()
            if 2 <= len(words) <= 4 and all(re.match(r"^[A-Za-z][A-Za-z.'-]*$", w) for w in words):
                # Convert ALL CAPS header names cleanly to Title Case
                return candidate.title() if candidate.isupper() else candidate
        return None

    @staticmethod
    def _match_section_header(line: str) -> str | None:
        cleaned = re.sub(r"^[\W_]+|[\W_]+$", "", line).strip()
        if not cleaned or len(cleaned) > 45:
            return None
        for section_key, pattern in SECTION_HEADER_PATTERNS.items():
            if pattern.match(cleaned):
                return section_key
        return None

    def _extract_sections(self, lines: list[str]) -> dict[str, list[str]]:
        """Split resume lines into canonical section buckets using heading detection."""
        sections: dict[str, list[str]] = {}
        current_section: str | None = None

        for line in lines:
            matched_section = self._match_section_header(line)
            if matched_section:
                current_section = matched_section
                sections.setdefault(current_section, [])
                continue

            if current_section is not None:
                sections[current_section].append(line)

        return sections

    @staticmethod
    def _extract_section_entries(section_lines: list[str]) -> list[str]:
        """Return cleaned non-empty lines from a parsed section."""
        return [line.strip() for line in section_lines if line.strip()]
