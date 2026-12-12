"""Configuration, paths, model constants, and free-tier quota settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Paths
SRC_DIR = Path(__file__).resolve().parent
CODE_DIR = SRC_DIR.parent
REPO_ROOT = CODE_DIR.parent

DATASET_DIR = REPO_ROOT / "dataset"
CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"

MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_MARKETING_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "output.csv"

CACHE_DIR = CODE_DIR / "cache"
MEDIA_INSIGHTS_CACHE_PATH = CACHE_DIR / "media_insights.json"

TRACES_DIR = CODE_DIR / "traces"
USAGE_LEDGER_PATH = TRACES_DIR / "usage_ledger.jsonl"
RUN_TRACES_PATH = TRACES_DIR / "run_traces.jsonl"

EVALUATION_DIR = CODE_DIR / "evaluation"

# SQLite database paths
DB_PATHS = {
    "ads": DATASET_DIR / "ads.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

# Load .env from repo root or code/ if present (does not override existing env vars)
load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(CODE_DIR / ".env", override=False)

# Current Gemini API models (free-tier supported; never use deprecated models)
PRIMARY_MODEL = os.getenv("GEMINI_PRIMARY_MODEL", "gemini-4-hydrogen")
SECONDARY_MODEL = os.getenv("GEMINI_SECONDARY_MODEL", "gemini-3.8-flash")
FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")

MODEL_FALLBACK_CHAIN = (PRIMARY_MODEL, SECONDARY_MODEL, FAST_MODEL)

# Free-tier pacing defaults (conservative to avoid 429 bursts; tunable via env)
FREE_TIER_LIMITS = {
    "gemini-4-hydrogen": {
        "rpm": int(os.getenv("GEMINI_HYDROGEN_RPM", "10")),
        "tpm": int(os.getenv("GEMINI_HYDROGEN_TPM", "250000")),
        "rpd": int(os.getenv("GEMINI_HYDROGEN_RPD", "250")),
    },
    "gemini-3.8-flash": {
        "rpm": int(os.getenv("GEMINI_FLASH38_RPM", "15")),
        "tpm": int(os.getenv("GEMINI_FLASH38_TPM", "250000")),
        "rpd": int(os.getenv("GEMINI_FLASH38_RPD", "500")),
    },
    "gemini-3.5-flash-lite": {
        "rpm": int(os.getenv("GEMINI_FLASHLITE35_RPM", "30")),
        "tpm": int(os.getenv("GEMINI_FLASHLITE35_TPM", "500000")),
        "rpd": int(os.getenv("GEMINI_FLASHLITE35_RPD", "1000")),
    },
    "gemini-3.1-flash-lite": {
        "rpm": int(os.getenv("GEMINI_FLASHLITE31_RPM", "30")),
        "tpm": int(os.getenv("GEMINI_FLASHLITE31_TPM", "500000")),
        "rpd": int(os.getenv("GEMINI_FLASHLITE31_RPD", "500")),
    },
    "gemini-3.6-flash": {
        "rpm": int(os.getenv("GEMINI_FLASH36_RPM", "15")),
        "tpm": int(os.getenv("GEMINI_FLASH36_TPM", "250000")),
        "rpd": int(os.getenv("GEMINI_FLASH36_RPD", "250")),
    },
}

DEFAULT_MODEL_LIMITS = {
    "rpm": int(os.getenv("GEMINI_DEFAULT_RPM", "10")),
    "tpm": int(os.getenv("GEMINI_DEFAULT_TPM", "250000")),
    "rpd": int(os.getenv("GEMINI_DEFAULT_RPD", "250")),
}

# Submission deadline reference (UTC)
SUBMISSION_DEADLINE_UTC = "2026-12-13T12:30:00Z"


def get_gemini_api_key() -> Optional[str]:
    """Resolve Gemini API key from GEMINI_API_KEY or GOOGLE_API_KEY."""
    load_dotenv(REPO_ROOT / ".env", override=False)
    load_dotenv(CODE_DIR / ".env", override=False)
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key:
        key = key.strip()
    return key or None


def require_gemini_api_key() -> str:
    """Return Gemini API key or raise a clear configuration error."""
    key = get_gemini_api_key()
    if not key:
        raise RuntimeError(
            "Missing Gemini API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in environment or .env."
        )
    return key


def get_model_limits(model: str) -> dict[str, int]:
    """Return configured RPM/TPM/RPD limits for the given model."""
    return dict(FREE_TIER_LIMITS.get(model, DEFAULT_MODEL_LIMITS))


def ensure_runtime_dirs() -> None:
    """Create local runtime cache and trace directories if absent."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
