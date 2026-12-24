from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sentiment_tracker import sentiment
from sentiment_tracker.config import DEFAULT_MODEL
from sentiment_tracker.models import Post, make_uid
from sentiment_tracker.sentiment import VaderScorer
from sentiment_tracker.sources import SOURCES
from sentiment_tracker.storage import Storage
from sentiment_tracker.text import post_text

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 120

TITLES = [
    ("EV makers celebrate record sales and strong demand", "Reuters"),
    ("Strong demand lifts record sales of affordable electric cars", "CNBC"),
    ("Charging networks expand quickly, drivers love the convenience", "The Verge"),
    ("Battery fires spark a costly recall and angry owners", "AP News"),
    ("Another recall after battery fires worries regulators", "Bloomberg"),
    ("Sales slump hurts EV startups as losses mount", "Financial Times"),
    ("Automakers announce new factory investments", "Reuters"),
    ("Great news: battery prices fall to a record low", "Electrek"),
]


def make_posts(now: datetime, count: int = 36) -> list[Post]:
    posts = []
    for i in range(count):
        title, publisher = TITLES[i % len(TITLES)]
        source = "google_news" if i % 3 else "hackernews"
        posts.append(
            Post(
                uid=make_uid(source, f"seed{i}"),
                source=source,
                kind="headline" if source == "google_news" else "story",
                title=f"{title} ({i})",
                url=f"https://example.com/{i}",
                publisher=publisher if source == "google_news" else None,
                author=None if source == "google_news" else f"user{i}",
                created_utc=now - timedelta(hours=2 * i + 0.5),
                score=None if source == "google_news" else 10 * i,
                num_comments=None if source == "google_news" else i,
            )
        )
    return posts


@pytest.fixture
def seeded_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "seeded.db"
    posts = make_posts(datetime.now(UTC))
    results = VaderScorer().score([post_text(p.kind, p.title, p.body) for p in posts])
    with Storage(path) as storage:
        storage.upsert_posts(posts, "Electric vehicles")
        storage.save_scores(DEFAULT_MODEL, zip((p.uid for p in posts), results, strict=True))
    monkeypatch.setenv("SENTIMENT_DB_PATH", str(path))
    return path


def test_dashboard_renders_kpis_and_charts(seeded_db: Path) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()

    assert not at.exception
    assert at.text_input(key="topic").value == "Electric vehicles"
    metrics = {metric.label: metric for metric in at.metric}
    assert set(metrics) >= {
        "Total mentions",
        "Net sentiment",
        "Positive vs negative",
        "Sentiment, last 24h",
    }
    in_week = sum(1 for i in range(36) if 2 * i + 0.5 < 7 * 24)
    assert metrics["Total mentions"].value == str(in_week)
    assert metrics["Sentiment, last 24h"].delta.endswith("pts")
    assert len(at.get("plotly_chart")) >= 5  # trend, mix, sources, positive + negative drivers
    assert len(at.dataframe) >= 3  # two top-post tables + the full feed
    assert len(at.download_button) == 1


def test_dashboard_view_controls(seeded_db: Path) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()
    time_range = next(s for s in at.selectbox if s.label == "Time range")
    time_range.set_value("Last 24 hours").run()
    assert not at.exception
    metrics = {metric.label: metric for metric in at.metric}
    assert metrics["Total mentions"].value == str(sum(1 for i in range(36) if 2 * i + 0.5 < 24))

    at.multiselect[0].set_value(["hackernews"]).run()
    assert not at.exception
    at.multiselect[0].set_value([]).run()
    assert any("Select at least one source" in info.value for info in at.info)


def test_empty_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTIMENT_DB_PATH", str(tmp_path / "empty.db"))
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()

    assert not at.exception
    assert not at.metric
    assert any("Enter a topic" in info.value for info in at.info)
    assert any("Get started" in md.value for md in at.markdown)
    assert at.button(key="fetch").disabled

    at.text_input(key="topic").set_value("Quantum computing").run()
    assert any("has not been tracked yet" in info.value for info in at.info)


@pytest.fixture
def fake_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the live Google News / Hacker News fetchers with canned posts."""
    now = datetime.now(UTC)

    def fake_google(topic: str, **kwargs: object) -> list[Post]:
        return [p for p in make_posts(now, 12) if p.source == "google_news"]

    def fake_hn(topic: str, **kwargs: object) -> list[Post]:
        assert kwargs.get("include_comments") is False
        return [p for p in make_posts(now, 12) if p.source == "hackernews"]

    monkeypatch.setitem(SOURCES, "google_news", replace(SOURCES["google_news"], fetch=fake_google))
    monkeypatch.setitem(SOURCES, "hackernews", replace(SOURCES["hackernews"], fetch=fake_hn))


@pytest.fixture
def clean_resource_cache() -> Iterator[None]:
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def select_model(at: AppTest, label: str) -> None:
    next(s for s in at.selectbox if s.label == "Sentiment model").set_value(label)


def test_fetch_and_analyze_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_sources: None
) -> None:
    monkeypatch.setenv("SENTIMENT_DB_PATH", str(tmp_path / "flow.db"))

    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()
    assert at.button(key="fetch").disabled  # no topic yet
    at.text_input(key="topic").set_value("Solar power").run()
    select_model(at, "Lightweight - VADER (no download)")
    at.button(key="fetch").click().run()

    assert not at.exception
    assert not at.error
    reddit_box = next(c for c in at.checkbox if c.key == "use_reddit")
    assert reddit_box.disabled  # no credentials in tests
    metrics = {metric.label: metric for metric in at.metric}
    assert metrics["Total mentions"].value == "12"
    with Storage(tmp_path / "flow.db") as storage:
        assert storage.counts()["sentiment"] == 12
        assert [t.name for t in storage.list_topics()] == ["Solar power"]

    # Viewing another model is not mistaken for a failed model load.
    select_model(at, "Social media - Twitter-RoBERTa")
    at.run()
    assert not at.warning
    assert any("have been scored with" in info.value for info in at.info)


def test_model_load_failure_falls_back_to_vader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_sources: None,
    clean_resource_cache: None,
) -> None:
    monkeypatch.setenv("SENTIMENT_DB_PATH", str(tmp_path / "fallback.db"))

    def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("model download blocked")

    monkeypatch.setattr(sentiment, "TransformerScorer", unavailable)

    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()
    at.text_input(key="topic").set_value("Solar power").run()
    at.button(key="fetch").click().run()

    assert not at.exception
    assert any("could not be loaded" in warning.value for warning in at.warning)
    select_model(at, "Lightweight - VADER (no download)")
    at.run()
    assert {metric.label: metric.value for metric in at.metric}["Total mentions"] == "12"
    assert not any("could not be loaded" in warning.value for warning in at.warning)
