"""Source registry: every fetcher returns ``list[Post]`` and raises ``SourceError`` on failure."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from sentiment_tracker.config import SOURCE_LABELS
from sentiment_tracker.models import Post, SourceError, SourceNotConfiguredError
from sentiment_tracker.sources import reddit
from sentiment_tracker.sources.google_news import fetch_google_news
from sentiment_tracker.sources.hackernews import fetch_hackernews

Fetcher = Callable[..., list[Post]]


def _always_configured() -> bool:
    return True


@dataclass(frozen=True)
class SourceSpec:
    """A data source: display label, fetch function and configuration check."""

    name: str
    label: str
    fetch: Fetcher
    is_configured: Callable[[], bool] = _always_configured


SOURCES: dict[str, SourceSpec] = {
    "google_news": SourceSpec("google_news", SOURCE_LABELS["google_news"], fetch_google_news),
    "hackernews": SourceSpec("hackernews", SOURCE_LABELS["hackernews"], fetch_hackernews),
    "reddit": SourceSpec(
        "reddit", SOURCE_LABELS["reddit"], reddit.fetch_reddit, reddit.is_configured
    ),
}


def get_source(name: str) -> SourceSpec:
    """Return the registered source called ``name`` (raises ``KeyError`` with the valid names)."""
    try:
        return SOURCES[name]
    except KeyError:
        raise KeyError(f"unknown source {name!r}; choose from {', '.join(SOURCES)}") from None


__all__ = [
    "SOURCES",
    "Fetcher",
    "SourceError",
    "SourceNotConfiguredError",
    "SourceSpec",
    "fetch_google_news",
    "fetch_hackernews",
    "get_source",
]
