"""Central configuration: paths, model presets, defaults and secret lookup."""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from sentiment_tracker import __version__

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sentiment.db"
TOPICS_FILE = PROJECT_ROOT / "config" / "topics.toml"
DOTENV_FILE = PROJECT_ROOT / ".env"
DB_PATH_ENV = "SENTIMENT_DB_PATH"

USER_AGENT = (
    f"sentiment-trend-tracker/{__version__} "
    "(open-source topic sentiment research dashboard; python-requests)"
)
# (connect, read) timeouts in seconds for every HTTP request.
REQUEST_TIMEOUT: tuple[float, float] = (5.0, 20.0)

SOURCE_LABELS: dict[str, str] = {
    "google_news": "Google News",
    "hackernews": "Hacker News",
    "reddit": "Reddit",
}
SOURCE_NAMES: tuple[str, ...] = tuple(SOURCE_LABELS)

DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
FINBERT_MODEL = "ProsusAI/finbert"
VADER_MODEL = "vader"
MODEL_PRESETS: dict[str, str] = {
    "Social media - Twitter-RoBERTa": DEFAULT_MODEL,
    "Financial news - FinBERT": FINBERT_MODEL,
    "Lightweight - VADER (no download)": VADER_MODEL,
}

DEFAULT_LIMIT = 50
DEFAULT_DAYS = 7
DEFAULT_SOURCES: tuple[str, ...] = ("google_news", "hackernews")


def get_db_path(override: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the DB path: explicit override > ``SENTIMENT_DB_PATH`` > ``data/sentiment.db``."""
    if override:
        return Path(override)
    env_value = os.environ.get(DB_PATH_ENV, "").strip()
    return Path(env_value) if env_value else DEFAULT_DB_PATH


def _streamlit_secret(name: str) -> str | None:
    """Read a top-level key from ``st.secrets`` when running inside Streamlit."""
    if "streamlit" not in sys.modules:  # never import Streamlit just to look up a secret
        return None
    try:
        import streamlit as st

        if not st.secrets.load_if_toml_exists():
            return None
        value = st.secrets.get(name)
    except Exception:  # a missing or invalid secrets.toml must never break the caller
        return None
    return str(value).strip() if value else None


def get_setting(name: str, default: str | None = None) -> str | None:
    """Look up a setting from environment variables first, then Streamlit secrets."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    return _streamlit_secret(name) or default


def load_dotenv(path: str | os.PathLike[str] = DOTENV_FILE) -> int:
    """Load ``KEY=VALUE`` lines from a ``.env`` file without overriding existing env vars.

    Returns the number of variables that were set.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return 0
    loaded = 0
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            loaded += 1
    return loaded


@dataclass(frozen=True)
class TopicsConfig:
    """Defaults for the collector, read from ``config/topics.toml``."""

    topics: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=lambda: list(DEFAULT_SOURCES))
    limit: int = DEFAULT_LIMIT
    days: int = DEFAULT_DAYS
    model: str = "auto"
    subreddits: list[str] = field(default_factory=lambda: ["all"])


def load_topics_config(path: str | os.PathLike[str] = TOPICS_FILE) -> TopicsConfig:
    """Parse the topics TOML file (stdlib ``tomllib``) into a :class:`TopicsConfig`."""
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    defaults = TopicsConfig()
    topics = data.get("topics", [])
    sources = data.get("sources", defaults.sources)
    subreddits = data.get("subreddits", defaults.subreddits)
    if not isinstance(topics, list) or not all(isinstance(t, str) for t in topics):
        raise ValueError("'topics' must be a list of strings")
    if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
        raise ValueError("'sources' must be a list of strings")
    unknown = sorted(set(sources) - set(SOURCE_NAMES))
    if unknown:
        raise ValueError(f"unknown sources in config: {', '.join(unknown)}")
    if not isinstance(subreddits, list) or not all(isinstance(s, str) for s in subreddits):
        raise ValueError("'subreddits' must be a list of strings")
    return TopicsConfig(
        topics=[t.strip() for t in topics if t.strip()],
        sources=list(sources),
        limit=int(data.get("limit", defaults.limit)),
        days=int(data.get("days", defaults.days)),
        model=str(data.get("model", defaults.model)),
        subreddits=list(subreddits),
    )
