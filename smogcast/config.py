"""Loads config.yaml, API keys from environment variables, and project paths."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parent.parent
# outputs can be redirected (the tests use this so they never touch the real files)
OUT = Path(os.environ.get("SMOGCAST_OUT", ROOT))
MODELS_DIR = OUT / "models"
DOCS_DATA_DIR = OUT / "docs" / "data"
REPORTS_DIR = OUT / "reports"
CACHE_DIR = OUT / "data" / "cache"


@dataclass
class Keys:
    openaq: str | None
    firms: str | None
    telegram_token: str | None
    telegram_chat: str | None


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_keys() -> Keys:
    """API keys come from environment variables (GitHub Actions secrets). Never hard-code them."""
    def env(name: str) -> str | None:
        value = os.environ.get(name, "").strip()
        return value or None

    return Keys(
        openaq=env("OPENAQ_API_KEY"),
        firms=env("FIRMS_MAP_KEY"),
        telegram_token=env("TELEGRAM_BOT_TOKEN"),
        telegram_chat=env("TELEGRAM_CHAT_ID"),
    )


def local_today(cfg: dict):
    """Today's date in Lahore time (the forecast is issued for local days)."""
    return datetime.now(ZoneInfo(cfg["city"]["timezone"])).date()


def ensure_dirs() -> None:
    for d in (MODELS_DIR, DOCS_DATA_DIR, REPORTS_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
