"""Google News RSS search - no API key required."""

from __future__ import annotations

import calendar
from datetime import UTC, datetime, timedelta
from typing import Any

import feedparser
import requests

from sentiment_tracker.config import REQUEST_TIMEOUT, USER_AGENT
from sentiment_tracker.models import Post, SourceError, make_uid
from sentiment_tracker.text import clean_text, split_headline

SOURCE = "google_news"
SEARCH_URL = "https://news.google.com/rss/search"


def build_query(topic: str, days: int | None = None) -> str:
    """Google News query string; ``when:Nd`` restricts results to the last N days."""
    query = " ".join(topic.split())
    if not query:
        raise ValueError("topic must not be empty")
    return f"{query} when:{int(days)}d" if days and days > 0 else query


def build_params(
    topic: str, days: int | None, language: str = "en-US", country: str = "US"
) -> dict:
    """Query-string parameters for the RSS search endpoint."""
    return {
        "q": build_query(topic, days),
        "hl": language,
        "gl": country,
        "ceid": f"{country}:{language.split('-')[0]}",
    }


def _entry_time(entry: Any) -> datetime | None:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return None
    return datetime.fromtimestamp(calendar.timegm(parsed), tz=UTC)


def parse_feed(
    content: bytes | str,
    *,
    limit: int | None = None,
    days: int | None = None,
    now: datetime | None = None,
) -> list[Post]:
    """Parse a Google News RSS document into :class:`Post` headlines (newest window only)."""
    feed = feedparser.parse(content)
    if feed.get("bozo") and not feed.entries:
        reason = feed.get("bozo_exception") or "unknown parse error"
        raise SourceError(f"Google News returned an unreadable feed: {reason}")
    cutoff = (now or datetime.now(UTC)) - timedelta(days=days) if days and days > 0 else None
    posts: list[Post] = []
    for entry in feed.entries:
        source_info = entry.get("source") or {}
        publisher = clean_text(source_info.get("title")) or None
        title, publisher = split_headline(clean_text(entry.get("title")), publisher)
        guid = entry.get("id") or entry.get("link")
        created = _entry_time(entry)
        if not title or not guid or created is None:
            continue
        if cutoff is not None and created < cutoff:
            continue
        posts.append(
            Post(
                uid=make_uid(SOURCE, guid),
                source=SOURCE,
                kind="headline",
                title=title,
                # The RSS <description> only repeats the headline and publisher (sometimes with
                # unrelated cluster headlines), so it is deliberately not used as body text.
                body="",
                url=entry.get("link"),
                author=None,
                publisher=publisher,
                created_utc=created,
            )
        )
        if limit is not None and len(posts) >= limit:
            break
    return posts


def fetch_google_news(
    topic: str,
    limit: int = 50,
    days: int = 7,
    *,
    language: str = "en-US",
    country: str = "US",
    session: requests.Session | None = None,
) -> list[Post]:
    """Search Google News for ``topic`` in the last ``days``; return up to ``limit`` headlines.

    Raises :class:`SourceError` on network/HTTP/parse failures.
    """
    params = build_params(topic, days, language, country)
    http = session or requests
    try:
        response = http.get(
            SEARCH_URL,
            params=params,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.5",
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise SourceError(f"Google News request failed: {exc}") from exc
    return parse_feed(response.content, limit=limit, days=days)
