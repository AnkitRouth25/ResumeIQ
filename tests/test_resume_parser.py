"""Unit tests for PDF validation, PyMuPDF text extraction, and resume parsing."""

from __future__ import annotations

from pathlib import Path
import pytest

from data.generate_samples import generate_pdf_from_text
from modules.config import MAX_PDF_SIZE_BYTES
from modules.resume_parser import ResumeParseError, ResumeParser


@pytest.fixture
def parser() -> ResumeParser:
    return ResumeParser()


def _make_pdf_bytes(tmp_path: Path, text: str, name: str = "test.pdf") -> bytes:
    pdf_path = tmp_path / name
    generate_pdf_from_text(text, pdf_path)
    return pdf_path.read_bytes()


def test_parse_valid_complete_pdf(parser: ResumeParser, tmp_path: Path) -> None:
    sample_text = """
    PRIYA NAIR
    priya.nair@example.com | +91 98111 22334 | github.com/priya-demo

    SUMMARY
    Final year engineering student specializing in Python and machine learning.

    EDUCATION
    B.Tech in Computer Science, Demo Institute (2022 - 2026)

    EXPERIENCE
    Software Intern | Example Labs (May 2025 - Jul 2025)
    - Built FastAPI microservices with PostgreSQL reducing latency by 25%.

    PROJECTS
    ResumeIQ Analyzer
    - Developed NLP pipeline with Python, Scikit-learn, and SQLite.

    SKILLS
    Python, FastAPI, PostgreSQL, SQLite, Docker, Git, Scikit-learn

    CERTIFICATIONS
    - AWS Cloud Practitioner (2025)
    """
    pdf_bytes = _make_pdf_bytes(tmp_path, sample_text, "priya_resume.pdf")
    parsed = parser.parse_pdf_bytes(pdf_bytes, filename="priya_resume.pdf")

    assert parsed.candidate_name == "Priya Nair"
    assert parsed.email == "priya.nair@example.com"
    assert parsed.phone is not None and "98111" in parsed.phone
    assert "github.com/priya-demo" in parsed.links
    assert parsed.page_count == 1
    assert parsed.word_count > 30
    assert len(parsed.education) >= 1
    assert len(parsed.experience) >= 1
    assert len(parsed.projects) >= 1
    assert len(parsed.certifications) >= 1
    assert "Python" in parsed.skills
    assert "FastAPI" in parsed.skills
    assert "PostgreSQL" in parsed.skills


def test_sparse_resume_does_not_invent_missing_fields(parser: ResumeParser, tmp_path: Path) -> None:
    sparse_text = """
    SKILLS
    Python, SQL, Git

    PROJECTS
    - Built a simple command line calculator in Python.
    """
    pdf_bytes = _make_pdf_bytes(tmp_path, sparse_text, "sparse.pdf")
    parsed = parser.parse_pdf_bytes(pdf_bytes, filename="sparse.pdf")

    assert parsed.candidate_name is None
    assert parsed.email is None
    assert parsed.phone is None
    assert parsed.education == []
    assert parsed.experience == []
    assert parsed.certifications == []
    assert "Python" in parsed.skills


def test_rejects_non_pdf_extension(parser: ResumeParser) -> None:
    with pytest.raises(ResumeParseError, match="Unsupported file type"):
        parser.parse_pdf_bytes(b"%PDF-1.4 dummy", filename="resume.docx")


def test_rejects_empty_file(parser: ResumeParser) -> None:
    with pytest.raises(ResumeParseError, match="empty"):
        parser.parse_pdf_bytes(b"", filename="empty.pdf")


def test_rejects_invalid_pdf_header(parser: ResumeParser) -> None:
    with pytest.raises(ResumeParseError, match="Invalid PDF format"):
        parser.parse_pdf_bytes(b"Not a real PDF file content", filename="fake.pdf")


def test_rejects_corrupted_pdf_bytes(parser: ResumeParser) -> None:
    with pytest.raises(ResumeParseError):
        parser.parse_pdf_bytes(b"%PDF-1.7\n%%corrupted garbage bytes without xref", filename="broken.pdf")


def test_rejects_oversized_pdf(parser: ResumeParser) -> None:
    oversized = b"%PDF-1.4\n" + (b"0" * (MAX_PDF_SIZE_BYTES + 1024))
    with pytest.raises(ResumeParseError, match="exceeds"):
        parser.parse_pdf_bytes(oversized, filename="huge.pdf")


def test_bundled_sample_pdfs_parse_cleanly(parser: ResumeParser) -> None:
    sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample_resumes"
    pdfs = list(sample_dir.glob("*.pdf"))
    assert len(pdfs) >= 3
    for pdf in pdfs:
        parsed = parser.parse_pdf_file(pdf)
        assert parsed.word_count > 20
        assert len(parsed.skills) >= 3
