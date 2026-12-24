"""End-to-end pipeline: collect -> clean -> dedupe -> upsert -> score missing -> report."""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from sentiment_tracker.config import SOURCE_LABELS
from sentiment_tracker.models import Post, SourceError, SourceNotConfiguredError
from sentiment_tracker.sentiment import Scorer
from sentiment_tracker.sources import SOURCES, Fetcher
from sentiment_tracker.storage import Storage
from sentiment_tracker.text import clean_text, dedupe_posts, post_text

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str], None]
SCORE_CHUNK = 64


@dataclass
class SourceReport:
    """Per-source outcome of a run."""

    source: str
    fetched: int = 0
    kept: int = 0
    new: int = 0
    updated: int = 0
    seconds: float = 0.0
    status: str = "pending"  # ok | skipped | error
    message: str | None = None

    @property
    def label(self) -> str:
        return SOURCE_LABELS.get(self.source, self.source)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass
class RunReport:
    """Summary of one pipeline run for one topic."""

    topic: str
    model: str
    started_at: datetime
    finished_at: datetime | None = None
    sources: dict[str, SourceReport] = field(default_factory=dict)
    fetched: int = 0
    dropped_empty: int = 0
    duplicates: int = 0
    new: int = 0
    updated: int = 0
    scored: int = 0

    @property
    def ok(self) -> bool:
        """True when at least one source was fetched successfully."""
        return any(report.ok for report in self.sources.values())

    @property
    def errors(self) -> dict[str, str]:
        return {
            name: report.message or "failed"
            for name, report in self.sources.items()
            if report.status == "error"
        }

    @property
    def skipped(self) -> dict[str, str]:
        return {
            name: report.message or "skipped"
            for name, report in self.sources.items()
            if report.status == "skipped"
        }

    @property
    def duration(self) -> float:
        end = self.finished_at or datetime.now(UTC)
        return (end - self.started_at).total_seconds()

    def rows(self) -> list[dict[str, Any]]:
        """Per-source table rows (for dataframes)."""
        return [
            {
                "source": report.label,
                "status": report.status,
                "fetched": report.fetched,
                "kept": report.kept,
                "new": report.new,
                "updated": report.updated,
                "seconds": round(report.seconds, 2),
                "message": report.message or "",
            }
            for report in self.sources.values()
        ]

    def format_text(self) -> str:
        """Plain-ASCII multi-line summary (used by the CLI)."""
        lines = [
            f"Topic: {self.topic} | model: {self.model} | {self.duration:.1f}s",
            f"  fetched {self.fetched}, duplicates removed {self.duplicates}, "
            f"empty dropped {self.dropped_empty}, new {self.new}, updated {self.updated}, "
            f"scored {self.scored}",
        ]
        for report in self.sources.values():
            line = (
                f"  - {report.label:<12} {report.status:<8} fetched={report.fetched:<4} "
                f"kept={report.kept:<4} new={report.new:<4} updated={report.updated:<4} "
                f"({report.seconds:.1f}s)"
            )
            if report.message:
                line += f" - {report.message}"
            lines.append(line)
        return "\n".join(lines)


def clean_post(post: Post) -> Post:
    """Return a copy of ``post`` with cleaned title, body, author and publisher."""
    return replace(
        post,
        title=clean_text(post.title),
        body=clean_text(post.body),
        author=clean_text(post.author) or None,
        publisher=clean_text(post.publisher) or None,
    )


def _noop(_: str) -> None:
    return None


def score_missing(
    storage: Storage,
    scorer: Scorer,
    *,
    topic: str | None = None,
    chunk_size: int = SCORE_CHUNK,
    progress: ProgressFn | None = None,
) -> int:
    """Score posts that have no score for ``scorer.name`` yet; returns how many were scored."""
    progress = progress or _noop
    pending = storage.posts_missing_scores(scorer.name, topic=topic)
    total = len(pending)
    for start in range(0, total, chunk_size):
        chunk = pending[start : start + chunk_size]
        results = scorer.score([post_text(p.kind, p.title, p.body) for p in chunk])
        storage.save_scores(scorer.name, zip((p.uid for p in chunk), results, strict=True))
        progress(f"Scored {min(start + chunk_size, total)}/{total} posts with {scorer.name}")
    return total


def run_pipeline(
    topic: str,
    sources: Sequence[str],
    *,
    storage: Storage,
    scorer: Scorer,
    limit: int = 50,
    days: int = 7,
    source_options: Mapping[str, Mapping[str, Any]] | None = None,
    fetchers: Mapping[str, Fetcher] | None = None,
    progress: ProgressFn | None = None,
) -> RunReport:
    """Collect ``topic`` from ``sources``, store new/updated posts and score the missing ones.

    A failing source is recorded in the report and never stops the other sources.
    """
    topic = " ".join(topic.split())
    if not topic:
        raise ValueError("topic must not be empty")
    unknown = [name for name in sources if name not in SOURCES and name not in (fetchers or {})]
    if unknown:
        raise ValueError(f"unknown sources: {', '.join(unknown)}")
    progress = progress or _noop
    source_options = source_options or {}
    report = RunReport(topic=topic, model=scorer.name, started_at=datetime.now(UTC))

    batch: list[Post] = []
    for name in dict.fromkeys(sources):
        source_report = SourceReport(name)
        report.sources[name] = source_report
        fetch = (fetchers or {}).get(name) or SOURCES[name].fetch
        progress(f"Fetching {source_report.label}...")
        started = time.perf_counter()
        try:
            raw_posts = fetch(topic, limit=limit, days=days, **source_options.get(name, {}))
        except SourceNotConfiguredError as exc:
            source_report.status, source_report.message = "skipped", str(exc)
        except SourceError as exc:
            source_report.status, source_report.message = "error", str(exc)
        except Exception as exc:  # a buggy/unexpected source must not break the others
            logger.exception("Unexpected error while fetching %s", name)
            source_report.status = "error"
            source_report.message = f"Unexpected error: {type(exc).__name__}: {exc}"
        else:
            cleaned = [clean_post(post) for post in raw_posts]
            usable = [post for post in cleaned if post_text(post.kind, post.title, post.body)]
            source_report.status = "ok"
            source_report.fetched = len(raw_posts)
            report.dropped_empty += len(cleaned) - len(usable)
            batch.extend(usable)
        source_report.seconds = time.perf_counter() - started
        progress(f"{source_report.label}: {source_report.status} ({source_report.fetched} items)")

    report.fetched = sum(r.fetched for r in report.sources.values())
    # On cross-source duplicates keep the copy that carries engagement data (HN/Reddit).
    batch.sort(key=lambda post: post.score is None and post.num_comments is None)
    unique = dedupe_posts(batch)
    report.duplicates = len(batch) - len(unique)
    kept = Counter(post.source for post in unique)

    if report.ok:
        stats = storage.upsert_posts(unique, topic)
        report.new, report.updated = stats.new, stats.updated
        for post in unique:
            owner = report.sources.get(post.source)
            if owner is None:
                continue
            if post.uid in stats.new_uids:
                owner.new += 1
            else:
                owner.updated += 1
        for name, source_report in report.sources.items():
            source_report.kept = kept.get(name, 0)
        progress(f"Stored {report.new} new and refreshed {report.updated} known posts")
    # Also scores older posts of this topic that the active model has not seen yet.
    report.scored = score_missing(storage, scorer, topic=topic, progress=progress)
    report.finished_at = datetime.now(UTC)
    return report
