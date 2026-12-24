from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from sentiment_tracker.models import SentimentResult, SourceError, SourceNotConfiguredError
from sentiment_tracker.pipeline import run_pipeline, score_missing
from sentiment_tracker.sentiment import Scorer, VaderScorer
from sentiment_tracker.storage import Storage


class CountingScorer(Scorer):
    """Deterministic scorer that records how many texts it scored."""

    def __init__(self, name: str = "fake-model") -> None:
        self.name = name
        self.seen: list[str] = []

    def score(self, texts):
        self.seen.extend(texts)
        return [SentimentResult("positive", 0.5, 0.6, 0.3, 0.1) for _ in texts]


@pytest.fixture
def fake_sources(make_post) -> dict[str, Any]:
    headlines = [
        make_post(
            source="google_news",
            kind="headline",
            title="EV makers report record sales and strong demand",
            publisher="Reuters",
        ),
        make_post(
            source="google_news",
            kind="headline",
            title="Battery fires trigger a terrible, costly recall",
            publisher="AP News",
        ),
        make_post(source="google_news", kind="headline", title="   ", body="<p></p>"),
    ]
    stories = [
        make_post(
            source="hackernews",
            title="EV makers report RECORD sales and strong demand!",  # duplicate title
            score=40,
            num_comments=10,
        ),
        make_post(
            source="hackernews",
            title="Ask HN: Is an EV worth it?",
            body="<p>I&#x27;m <i>excited</i> but worried about https://example.com/range</p>",
            score=5,
            num_comments=2,
        ),
    ]
    calls: list[dict[str, Any]] = []

    def google(topic: str, **kwargs: Any):
        calls.append({"source": "google_news", "topic": topic, **kwargs})
        return [replace(p) for p in headlines]

    def hn(topic: str, **kwargs: Any):
        calls.append({"source": "hackernews", "topic": topic, **kwargs})
        return [replace(p) for p in stories]

    def reddit(topic: str, **kwargs: Any):
        raise SourceNotConfiguredError("Reddit is not configured")

    return {
        "fetchers": {"google_news": google, "hackernews": hn, "reddit": reddit},
        "calls": calls,
        "stories": stories,
    }


def test_pipeline_end_to_end_with_vader(storage: Storage, fake_sources: dict[str, Any]) -> None:
    progress: list[str] = []
    report = run_pipeline(
        "  Electric   vehicles ",
        ["google_news", "hackernews", "reddit"],
        storage=storage,
        scorer=VaderScorer(),
        limit=25,
        days=3,
        source_options={"hackernews": {"include_comments": True}},
        fetchers=fake_sources["fetchers"],
        progress=progress.append,
    )

    assert report.ok
    assert report.topic == "Electric vehicles"
    assert report.model == "vader"
    assert report.fetched == 5
    assert report.dropped_empty == 1
    assert report.duplicates == 1
    assert (report.new, report.updated, report.scored) == (3, 0, 3)
    # The duplicated headline is kept from Hacker News because it carries engagement data.
    assert report.sources["google_news"].kept == 1
    assert report.sources["hackernews"].kept == 2
    assert report.sources["reddit"].status == "skipped"
    assert report.errors == {}
    assert "not configured" in report.skipped["reddit"]
    assert fake_sources["calls"][1] == {
        "source": "hackernews",
        "topic": "Electric vehicles",
        "limit": 25,
        "days": 3,
        "include_comments": True,
    }
    assert any("Scored 3/3" in message for message in progress)

    counts = storage.counts()
    assert counts == {"posts": 3, "topics": 1, "post_topics": 3, "sentiment": 3}
    ask = storage.conn.execute("SELECT body FROM posts WHERE title LIKE 'Ask HN%'").fetchone()
    assert ask["body"] == "I'm excited but worried about"
    labels = dict(
        storage.conn.execute(
            "SELECT p.title, s.label FROM sentiment s JOIN posts p USING (uid)"
        ).fetchall()
    )
    assert labels["EV makers report RECORD sales and strong demand!"] == "positive"
    assert labels["Battery fires trigger a terrible, costly recall"] == "negative"
    assert "Reddit" in report.format_text()


def test_second_run_updates_without_rescoring(
    storage: Storage, fake_sources: dict[str, Any]
) -> None:
    kwargs = {"storage": storage, "fetchers": fake_sources["fetchers"]}
    scorer = CountingScorer()
    run_pipeline("Electric vehicles", ["google_news", "hackernews"], scorer=scorer, **kwargs)
    assert len(scorer.seen) == 3

    fake_sources["stories"][1].score = 99  # engagement changed upstream
    report = run_pipeline(
        "electric vehicles", ["google_news", "hackernews"], scorer=scorer, **kwargs
    )
    assert (report.new, report.updated, report.scored) == (0, 3, 0)
    assert len(scorer.seen) == 3
    row = storage.conn.execute("SELECT score FROM posts WHERE title LIKE 'Ask HN%'").fetchone()
    assert row["score"] == 99

    # A different model scores the whole topic history once.
    other = CountingScorer("other-model")
    report = run_pipeline(
        "Electric vehicles", ["google_news", "hackernews"], scorer=other, **kwargs
    )
    assert (report.new, report.scored) == (0, 3)
    assert storage.counts()["sentiment"] == 6


def test_failing_source_does_not_break_others(
    storage: Storage, fake_sources: dict[str, Any]
) -> None:
    def broken(topic: str, **kwargs: Any):
        raise SourceError("Hacker News request failed: timeout")

    def buggy(topic: str, **kwargs: Any):
        raise KeyError("unexpected")

    fetchers = {**fake_sources["fetchers"], "hackernews": broken, "reddit": buggy}
    report = run_pipeline(
        "EVs",
        ["google_news", "hackernews", "reddit"],
        storage=storage,
        scorer=CountingScorer(),
        fetchers=fetchers,
    )
    assert report.ok
    assert report.sources["google_news"].status == "ok"
    assert report.errors["hackernews"] == "Hacker News request failed: timeout"
    assert report.errors["reddit"].startswith("Unexpected error: KeyError")
    assert report.new == 2


def test_all_sources_failing(storage: Storage) -> None:
    def broken(topic: str, **kwargs: Any):
        raise SourceError("down")

    report = run_pipeline(
        "EVs",
        ["google_news"],
        storage=storage,
        scorer=CountingScorer(),
        fetchers={"google_news": broken},
    )
    assert not report.ok
    assert report.new == 0
    assert storage.list_topics() == []


def test_pipeline_validates_arguments(storage: Storage) -> None:
    with pytest.raises(ValueError, match="topic"):
        run_pipeline("  ", ["google_news"], storage=storage, scorer=CountingScorer())
    with pytest.raises(ValueError, match="unknown sources"):
        run_pipeline("EVs", ["twitter"], storage=storage, scorer=CountingScorer())


def test_score_missing_only_scores_unscored_posts(storage: Storage, make_post) -> None:
    posts = [
        make_post(kind="comment", title="Thread", body=f"comment {i}", hours_ago=10 - i)
        for i in range(3)
    ]
    storage.upsert_posts(posts, "topic")
    scorer = CountingScorer()
    assert score_missing(storage, scorer, topic="topic", chunk_size=2) == 3
    assert scorer.seen == ["comment 0", "comment 1", "comment 2"]  # comment text = body only
    assert score_missing(storage, scorer, topic="topic") == 0
