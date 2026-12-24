"""Hacker News search via the public Algolia API (stories by default, optionally comments)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import requests

from sentiment_tracker.config import REQUEST_TIMEOUT, USER_AGENT
from sentiment_tracker.models import Post, SourceError, make_uid
from sentiment_tracker.text import clean_text

SOURCE = "hackernews"
SEARCH_URL = "https://hn.algolia.com/api/v1/search_by_date"
ITEM_URL = "https://news.ycombinator.com/item?id={id}"
MAX_HITS_PER_PAGE = 100
MAX_PAGES = 20


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _hit_time(hit: dict[str, Any]) -> datetime | None:
    epoch = _as_int(hit.get("created_at_i"))
    if epoch is not None:
        return datetime.fromtimestamp(epoch, tz=UTC)
    created = hit.get("created_at")
    if isinstance(created, str) and created:
        try:
            return datetime.fromisoformat(created.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def parse_hit(hit: dict[str, Any]) -> Post | None:
    """Convert one Algolia hit (story or comment) into a :class:`Post`; ``None`` if unusable."""
    object_id = hit.get("objectID")
    created = _hit_time(hit)
    if not object_id or created is None:
        return None
    tags = hit.get("_tags") or []
    is_comment = "comment" in tags or (bool(hit.get("comment_text")) and not hit.get("title"))
    if is_comment:
        kind = "comment"
        title = clean_text(hit.get("story_title"))
        body = clean_text(hit.get("comment_text"))
        num_comments = None
        if not body:
            return None
    else:
        kind = "story"
        title = clean_text(hit.get("title"))
        body = clean_text(hit.get("story_text"))
        num_comments = _as_int(hit.get("num_comments"))
        if not title and not body:
            return None
    return Post(
        uid=make_uid(SOURCE, object_id),
        source=SOURCE,
        kind=kind,
        title=title,
        body=body,
        url=ITEM_URL.format(id=object_id),
        author=hit.get("author") or None,
        publisher=None,
        created_utc=created,
        score=_as_int(hit.get("points")),
        num_comments=num_comments,
    )


def build_params(
    topic: str,
    *,
    days: int | None,
    include_comments: bool,
    hits_per_page: int,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Query parameters for ``search_by_date`` (without the page number)."""
    query = " ".join(topic.split())
    if not query:
        raise ValueError("topic must not be empty")
    params: dict[str, Any] = {
        "query": query,
        "tags": "(story,comment)" if include_comments else "story",
        "hitsPerPage": hits_per_page,
    }
    if days and days > 0:
        cutoff = (now or datetime.now(UTC)) - timedelta(days=days)
        params["numericFilters"] = f"created_at_i>{int(cutoff.timestamp())}"
    return params


def fetch_hackernews(
    topic: str,
    limit: int = 50,
    days: int = 7,
    *,
    include_comments: bool = False,
    session: requests.Session | None = None,
    now: datetime | None = None,
) -> list[Post]:
    """Return up to ``limit`` of the newest HN stories (and optionally comments) for ``topic``.

    Points and comment counts are kept as engagement. Raises :class:`SourceError` on failure.
    """
    if limit <= 0:
        return []
    params = build_params(
        topic,
        days=days,
        include_comments=include_comments,
        hits_per_page=min(limit, MAX_HITS_PER_PAGE),
        now=now,
    )
    http = session or requests
    posts: list[Post] = []
    page = 0
    while len(posts) < limit and page < MAX_PAGES:
        data = _get_page(http, {**params, "page": page})
        hits = data.get("hits") or []
        for hit in hits:
            post = parse_hit(hit) if isinstance(hit, dict) else None
            if post is not None:
                posts.append(post)
        page += 1
        if not hits or page >= (_as_int(data.get("nbPages")) or 0):
            break
    return posts[:limit]


def _get_page(http: Any, params: dict[str, Any]) -> dict[str, Any]:
    try:
        response = http.get(
            SEARCH_URL,
            params=params,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise SourceError(f"Hacker News request failed: {exc}") from exc
    try:
        data = response.json()
    except ValueError as exc:
        raise SourceError("Hacker News returned a response that is not valid JSON") from exc
    if not isinstance(data, dict):
        raise SourceError("Hacker News returned an unexpected JSON payload")
    return data
