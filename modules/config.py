"""Central configuration and path constants for ResumeIQ."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_RESUMES_DIR = DATA_DIR / "sample_resumes"

SKILLS_TAXONOMY_PATH = DATA_DIR / "skills_taxonomy.json"
JOB_ROLES_PATH = DATA_DIR / "job_roles.json"
SAMPLE_JDS_PATH = DATA_DIR / "sample_jds.json"

# Allow overriding the SQLite database path via environment variable
DEFAULT_DB_PATH = DATA_DIR / "resumeiq.db"
DB_PATH = Path(os.getenv("RESUMEIQ_DB_PATH", str(DEFAULT_DB_PATH)))

# Upload validation constraints
MAX_PDF_SIZE_MB = float(os.getenv("RESUMEIQ_MAX_PDF_MB", "5.0"))
MAX_PDF_SIZE_BYTES = int(MAX_PDF_SIZE_MB * 1024 * 1024)
ALLOWED_EXTENSIONS = {".pdf"}

# Color tokens shared across CSS and Plotly charts
COLORS = {
    "primary": "#4F46E5",      # Indigo 600
    "primary_light": "#EEF2FF",
    "secondary": "#0EA5E9",    # Sky 500
    "success": "#10B981",      # Emerald 500
    "warning": "#F59E0B",      # Amber 500
    "danger": "#EF4444",       # Rose/Red 500
    "slate_900": "#0F172A",
    "slate_700": "#334155",
    "slate_500": "#64748B",
    "slate_200": "#E2E8F0",
    "slate_50": "#F8FAFC",
    "white": "#FFFFFF",
}
