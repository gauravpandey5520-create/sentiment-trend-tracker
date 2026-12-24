"""SQLite persistence: posts, topic membership and per-model sentiment scores."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sentiment_tracker.config import get_db_path
from sentiment_tracker.models import Post, SentimentResult, ensure_utc

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    uid           TEXT PRIMARY KEY,
    source        TEXT NOT NULL,
    kind          TEXT NOT NULL,
    title         TEXT NOT NULL DEFAULT '',
    body          TEXT NOT NULL DEFAULT '',
    url           TEXT,
    author        TEXT,
    publisher     TEXT,
    created_utc   TEXT NOT NULL,
    score         INTEGER,
    num_comments  INTEGER,
    fetched_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_posts_created ON posts (created_utc);

CREATE TABLE IF NOT EXISTS topics (
    topic            TEXT PRIMARY KEY,
    display_name     TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    last_fetched_at  TEXT
);

CREATE TABLE IF NOT EXISTS post_topics (
    uid    TEXT NOT NULL REFERENCES posts (uid) ON DELETE CASCADE,
    topic  TEXT NOT NULL,
    PRIMARY KEY (uid, topic)
);
CREATE INDEX IF NOT EXISTS idx_post_topics_topic ON post_topics (topic);

CREATE TABLE IF NOT EXISTS sentiment (
    uid        TEXT NOT NULL REFERENCES posts (uid) ON DELETE CASCADE,
    model      TEXT NOT NULL,
    label      TEXT NOT NULL,
    net_score  REAL NOT NULL,
    p_pos      REAL,
    p_neu      REAL,
    p_neg      REAL,
    scored_at  TEXT NOT NULL,
    PRIMARY KEY (uid, model)
);
"""

_POST_COLUMNS = (
    "uid, source, kind, title, body, url, author, publisher, created_utc, score, num_comments"
)
_CHUNK = 500  # stay well below SQLite's bound-parameter limit


def normalize_topic(topic: str) -> str:
    """Case- and whitespace-insensitive key used to match topics."""
    return " ".join(str(topic).casefold().split())


def to_iso(value: datetime) -> str:
    """Serialise a datetime as a sortable ISO-8601 UTC string (second precision)."""
    return ensure_utc(value).replace(microsecond=0).isoformat()


def from_iso(value: str | None) -> datetime | None:
    """Parse a timestamp written by :func:`to_iso`."""
    return ensure_utc(datetime.fromisoformat(value)) if value else None


def _chunks(items: Sequence[Any], size: int = _CHUNK) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


@dataclass(frozen=True)
class UpsertStats:
    """Outcome of :meth:`Storage.upsert_posts`."""

    new_uids: frozenset[str]
    updated_uids: frozenset[str]

    @property
    def new(self) -> int:
        return len(self.new_uids)

    @property
    def updated(self) -> int:
        return len(self.updated_uids)


@dataclass(frozen=True)
class TopicInfo:
    """A tracked topic with its number of linked posts."""

    key: str
    name: str
    posts: int
    last_fetched_at: datetime | None


class Storage:
    """Thin wrapper around a SQLite connection; use as a context manager."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = get_db_path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        """Close the underlying connection."""
        self.conn.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def existing_uids(self, uids: Iterable[str]) -> set[str]:
        """Subset of ``uids`` that are already stored."""
        wanted = list(dict.fromkeys(uids))
        found: set[str] = set()
        for chunk in _chunks(wanted):
            placeholders = ",".join("?" * len(chunk))
            rows = self.conn.execute(
                f"SELECT uid FROM posts WHERE uid IN ({placeholders})", tuple(chunk)
            )
            found.update(row["uid"] for row in rows)
        return found

    def upsert_posts(
        self, posts: Sequence[Post], topic: str | None = None, *, fetched_at: datetime | None = None
    ) -> UpsertStats:
        """Insert new posts, refresh engagement of known ones and link all of them to ``topic``."""
        fetched = to_iso(fetched_at or datetime.now(UTC))
        existing = self.existing_uids(p.uid for p in posts)
        rows = [
            (
                p.uid,
                p.source,
                p.kind,
                p.title or "",
                p.body or "",
                p.url,
                p.author,
                p.publisher,
                to_iso(p.created_utc),
                p.score,
                p.num_comments,
                fetched,
            )
            for p in posts
        ]
        with self.conn:
            self.conn.executemany(
                f"""
                INSERT INTO posts ({_POST_COLUMNS}, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (uid) DO UPDATE SET
                    score = COALESCE(excluded.score, posts.score),
                    num_comments = COALESCE(excluded.num_comments, posts.num_comments),
                    fetched_at = excluded.fetched_at
                """,
                rows,
            )
            if topic is not None:
                key = self._touch_topic(topic, fetched)
                self.conn.executemany(
                    "INSERT OR IGNORE INTO post_topics (uid, topic) VALUES (?, ?)",
                    [(p.uid, key) for p in posts],
                )
        uids = {p.uid for p in posts}
        return UpsertStats(frozenset(uids - existing), frozenset(uids & existing))

    def touch_topic(self, topic: str, fetched_at: datetime | None = None) -> str:
        """Register ``topic`` (keeping the latest display spelling) and return its key."""
        with self.conn:
            return self._touch_topic(topic, to_iso(fetched_at or datetime.now(UTC)))

    def _touch_topic(self, topic: str, fetched_iso: str) -> str:
        key = normalize_topic(topic)
        if not key:
            raise ValueError("topic must not be empty")
        self.conn.execute(
            """
            INSERT INTO topics (topic, display_name, created_at, last_fetched_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (topic) DO UPDATE SET
                display_name = excluded.display_name,
                last_fetched_at = excluded.last_fetched_at
            """,
            (key, " ".join(topic.split()), fetched_iso, fetched_iso),
        )
        return key

    def list_topics(self) -> list[TopicInfo]:
        """All tracked topics, most recently fetched first."""
        rows = self.conn.execute(
            """
            SELECT t.topic, t.display_name, t.last_fetched_at, COUNT(pt.uid) AS posts
            FROM topics AS t
            LEFT JOIN post_topics AS pt ON pt.topic = t.topic
            GROUP BY t.topic
            ORDER BY t.last_fetched_at DESC, t.display_name
            """
        ).fetchall()
        return [
            TopicInfo(
                row["topic"], row["display_name"], row["posts"], from_iso(row["last_fetched_at"])
            )
            for row in rows
        ]

    def get_topic(self, topic: str) -> TopicInfo | None:
        """Look up a tracked topic by any spelling."""
        key = normalize_topic(topic)
        return next((info for info in self.list_topics() if info.key == key), None)

    def posts_missing_scores(
        self, model: str, *, topic: str | None = None, uids: Iterable[str] | None = None
    ) -> list[Post]:
        """Posts without a score for ``model``, optionally limited to a topic and/or uids."""
        sql = f"""
            SELECT {", ".join("p." + c.strip() for c in _POST_COLUMNS.split(","))}
            FROM posts AS p
            LEFT JOIN sentiment AS s ON s.uid = p.uid AND s.model = ?
            WHERE s.uid IS NULL
        """
        params: list[Any] = [model]
        if topic is not None:
            sql += " AND p.uid IN (SELECT uid FROM post_topics WHERE topic = ?)"
            params.append(normalize_topic(topic))
        rows = self.conn.execute(sql + " ORDER BY p.created_utc, p.uid", params).fetchall()
        if uids is not None:
            wanted = set(uids)
            rows = [row for row in rows if row["uid"] in wanted]
        return [self._row_to_post(row) for row in rows]

    @staticmethod
    def _row_to_post(row: sqlite3.Row) -> Post:
        return Post(
            uid=row["uid"],
            source=row["source"],
            kind=row["kind"],
            title=row["title"],
            body=row["body"],
            url=row["url"],
            author=row["author"],
            publisher=row["publisher"],
            created_utc=from_iso(row["created_utc"]) or datetime.now(UTC),
            score=row["score"],
            num_comments=row["num_comments"],
        )

    def save_scores(
        self,
        model: str,
        scores: Iterable[tuple[str, SentimentResult]],
        *,
        scored_at: datetime | None = None,
    ) -> int:
        """Insert or replace sentiment rows for ``model``; returns the number written."""
        stamp = to_iso(scored_at or datetime.now(UTC))
        rows = [
            (uid, model, r.label, float(r.net_score), r.p_pos, r.p_neu, r.p_neg, stamp)
            for uid, r in scores
        ]
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO sentiment
                    (uid, model, label, net_score, p_pos, p_neu, p_neg, scored_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def scored_posts(
        self,
        topic: str,
        model: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        sources: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Posts of ``topic`` joined with their ``model`` scores, oldest first."""
        sql = f"""
            SELECT {", ".join("p." + c.strip() for c in _POST_COLUMNS.split(","))}, p.fetched_at,
                   s.label, s.net_score, s.p_pos, s.p_neu, s.p_neg, s.scored_at
            FROM posts AS p
            JOIN post_topics AS pt ON pt.uid = p.uid
            JOIN sentiment AS s ON s.uid = p.uid AND s.model = ?
            WHERE pt.topic = ?
        """
        params: list[Any] = [model, normalize_topic(topic)]
        if since is not None:
            sql += " AND p.created_utc >= ?"
            params.append(to_iso(since))
        if until is not None:
            sql += " AND p.created_utc < ?"
            params.append(to_iso(until))
        if sources:
            sql += f" AND p.source IN ({','.join('?' * len(sources))})"
            params.extend(sources)
        rows = self.conn.execute(sql + " ORDER BY p.created_utc, p.uid", params).fetchall()
        return [dict(row) for row in rows]

    def models_for_topic(self, topic: str) -> dict[str, int]:
        """Models that have scored posts of ``topic`` mapped to their row counts."""
        rows = self.conn.execute(
            """
            SELECT s.model, COUNT(*) AS n
            FROM sentiment AS s
            JOIN post_topics AS pt ON pt.uid = s.uid
            WHERE pt.topic = ?
            GROUP BY s.model
            ORDER BY n DESC
            """,
            (normalize_topic(topic),),
        ).fetchall()
        return {row["model"]: row["n"] for row in rows}

    def counts(self) -> dict[str, int]:
        """Row counts per table (handy for diagnostics and tests)."""
        return {
            table: self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("posts", "topics", "post_topics", "sentiment")
        }
