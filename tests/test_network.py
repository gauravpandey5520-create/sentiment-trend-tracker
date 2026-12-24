"""Live API smoke tests - skipped unless pytest runs with ``--run-network``."""

from __future__ import annotations

import pytest

from sentiment_tracker.sources import google_news, hackernews, reddit

pytestmark = pytest.mark.network


def test_google_news_live() -> None:
    posts = google_news.fetch_google_news("electric vehicles", limit=5, days=7)
    assert posts
    assert all(p.source == "google_news" and p.title and p.created_utc.tzinfo for p in posts)


def test_hackernews_live() -> None:
    posts = hackernews.fetch_hackernews("python", limit=5, days=30)
    assert posts
    assert all(p.uid.startswith("hackernews:") and p.url for p in posts)


def test_reddit_live() -> None:
    if not reddit.is_configured():
        pytest.skip("Reddit credentials are not configured")
    posts = reddit.fetch_reddit("python", limit=5, days=30, subreddits=["python"])
    assert all(p.source == "reddit" for p in posts)
