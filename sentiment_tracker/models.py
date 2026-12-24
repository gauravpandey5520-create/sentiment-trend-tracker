"""Core data models shared by the sources, pipeline, storage and analytics layers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

POST_KINDS: tuple[str, ...] = ("headline", "story", "comment", "post")
LABELS: tuple[str, ...] = ("positive", "neutral", "negative")


class SourceError(RuntimeError):
    """A source could not be fetched or parsed (network error, bad response, ...)."""


class SourceNotConfiguredError(SourceError):
    """A source needs credentials or an optional dependency that is not available."""


def ensure_utc(value: datetime) -> datetime:
    """Return ``value`` as a timezone-aware UTC datetime (naive values are assumed UTC)."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def make_uid(source: str, source_id: object) -> str:
    """Build the globally unique post id ``"<source>:<source_id>"``."""
    return f"{source}:{source_id}"


@dataclass(slots=True, kw_only=True)
class Post:
    """A single item (headline, story, comment or post) mentioning a topic."""

    uid: str
    source: str
    kind: str
    title: str
    body: str = ""
    url: str | None = None
    author: str | None = None
    publisher: str | None = None
    created_utc: datetime
    score: int | None = None
    num_comments: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in POST_KINDS:
            raise ValueError(f"unknown post kind {self.kind!r}; expected one of {POST_KINDS}")
        self.created_utc = ensure_utc(self.created_utc)


@dataclass(frozen=True, slots=True)
class SentimentResult:
    """Sentiment of one text: argmax label, net score in [-1, 1] and class probabilities."""

    label: str
    net_score: float
    p_pos: float
    p_neu: float
    p_neg: float
