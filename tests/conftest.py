"""Shared fixtures and the opt-in switch for live network tests."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sentiment_tracker import config
from sentiment_tracker.models import Post, make_uid
from sentiment_tracker.storage import Storage

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
ISOLATED_ENV_VARS = (
    "REDDIT_CLIENT_ID",
    "REDDIT_CLIENT_SECRET",
    "REDDIT_USER_AGENT",
    config.DB_PATH_ENV,
)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="run tests marked 'network' (they call live APIs)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-network") or os.environ.get("RUN_NETWORK_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="live network test - run with --run-network")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolated_settings(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep real credentials, secrets.toml and DB paths out of offline tests."""
    if "network" in request.keywords:
        return
    for name in ISOLATED_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "_streamlit_secret", lambda name: None)


@pytest.fixture
def make_post() -> Callable[..., Post]:
    """Factory for posts with sensible defaults (timestamps relative to ``NOW``)."""
    counter = iter(range(1, 1_000_000))

    def factory(
        *,
        source: str = "hackernews",
        kind: str = "story",
        title: str | None = None,
        body: str = "",
        hours_ago: float = 1.0,
        score: int | None = None,
        num_comments: int | None = None,
        publisher: str | None = None,
        author: str | None = None,
        url: str | None = None,
        source_id: str | None = None,
        now: datetime = NOW,
    ) -> Post:
        n = next(counter)
        sid = source_id or f"id{n}"
        return Post(
            uid=make_uid(source, sid),
            source=source,
            kind=kind,
            title=title if title is not None else f"Unique headline number {n}",
            body=body,
            url=url or f"https://example.com/{source}/{sid}",
            author=author,
            publisher=publisher,
            created_utc=now - timedelta(hours=hours_ago),
            score=score,
            num_comments=num_comments,
        )

    return factory


@pytest.fixture
def storage(tmp_path: Path) -> Iterator[Storage]:
    with Storage(tmp_path / "test.db") as store:
        yield store
