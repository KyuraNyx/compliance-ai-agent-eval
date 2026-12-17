"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "offline").strip().lower()
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    policies_dir: Path = ROOT_DIR / "data" / "policies"
    eval_dataset_path: Path = ROOT_DIR / "data" / "eval_dataset.json"
    results_dir: Path = ROOT_DIR / "results"
    assets_dir: Path = ROOT_DIR / "assets"
    hitl_db_path: Path = Path(os.getenv("HITL_DB_PATH", str(ROOT_DIR / "hitl_reviews.db")))
    hitl_confidence_threshold: float = float(os.getenv("HITL_CONFIDENCE_THRESHOLD", "0.18"))


def get_settings() -> Settings:
    """Return fresh settings reflecting current environment variables."""
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "offline").strip().lower(),
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        hitl_db_path=Path(os.getenv("HITL_DB_PATH", str(ROOT_DIR / "hitl_reviews.db"))),
        hitl_confidence_threshold=float(os.getenv("HITL_CONFIDENCE_THRESHOLD", "0.18")),
    )
