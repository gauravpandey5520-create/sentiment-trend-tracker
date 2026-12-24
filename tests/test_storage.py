from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from sentiment_tracker.models import SentimentResult
from sentiment_tracker.storage import Storage, normalize_topic, to_iso
from tests.conftest import NOW

POSITIVE = SentimentResult("positive", 0.8, 0.85, 0.1, 0.05)
NEGATIVE = SentimentResult("negative", -0.6, 0.1, 0.2, 0.7)


def test_upsert_inserts_then_refreshes_engagement(storage: Storage, make_post) -> None:
    first = make_post(score=10, num_comments=2)
    second = make_post(score=None, num_comments=None)

    stats = storage.upsert_posts([first, second], "Electric vehicles", fetched_at=NOW)
    assert (stats.new, stats.updated) == (2, 0)

    refreshed = replace(first, score=50, num_comments=9, title="Edited title is ignored")
    stats = storage.upsert_posts([refreshed, replace(second)], "Electric vehicles")
    assert (stats.new, stats.updated) == (0, 2)
    assert stats.updated_uids == {first.uid, second.uid}

    row = storage.conn.execute("SELECT * FROM posts WHERE uid = ?", (first.uid,)).fetchone()
    assert (row["score"], row["num_comments"]) == (50, 9)
    assert row["title"] == first.title
    assert row["created_utc"] == to_iso(first.created_utc)
    assert storage.counts()["posts"] == 2


def test_upsert_keeps_known_engagement_when_missing(storage: Storage, make_post) -> None:
    post = make_post(score=12, num_comments=4)
    storage.upsert_posts([post], "t")
    storage.upsert_posts([replace(post, score=None, num_comments=None)], "t")
    row = storage.conn.execute("SELECT score, num_comments FROM posts").fetchone()
    assert tuple(row) == (12, 4)


def test_posts_can_belong_to_several_topics(storage: Storage, make_post) -> None:
    post = make_post()
    storage.upsert_posts([post], "Electric vehicles")
    storage.upsert_posts([post], "Tesla")
    storage.upsert_posts([post], "  electric   VEHICLES ")

    counts = storage.counts()
    assert counts["posts"] == 1
    assert counts["post_topics"] == 2
    assert counts["topics"] == 2
    names = {info.key: info.name for info in storage.list_topics()}
    assert names == {"electric vehicles": "electric VEHICLES", "tesla": "Tesla"}
    assert storage.get_topic("ELECTRIC vehicles").posts == 1
    assert storage.get_topic("unknown") is None


def test_normalize_topic() -> None:
    assert normalize_topic("  AI   Regulation ") == "ai regulation"


def test_missing_scores_are_selected_per_model_and_topic(storage: Storage, make_post) -> None:
    a, b, c = make_post(), make_post(), make_post()
    other = make_post()
    storage.upsert_posts([a, b, c], "topic one")
    storage.upsert_posts([other], "topic two")
    storage.save_scores("model-a", [(a.uid, POSITIVE)])

    missing_a = {p.uid for p in storage.posts_missing_scores("model-a", topic="Topic One")}
    assert missing_a == {b.uid, c.uid}
    assert len(storage.posts_missing_scores("model-b", topic="topic one")) == 3
    assert len(storage.posts_missing_scores("model-a")) == 3  # all topics
    restricted = storage.posts_missing_scores("model-a", uids=[c.uid, other.uid])
    assert {p.uid for p in restricted} == {c.uid, other.uid}

    loaded = next(p for p in storage.posts_missing_scores("model-b") if p.uid == a.uid)
    assert loaded.created_utc == a.created_utc.replace(microsecond=0)


def test_save_scores_replaces_existing_rows(storage: Storage, make_post) -> None:
    post = make_post()
    storage.upsert_posts([post], "t")
    storage.save_scores("m", [(post.uid, POSITIVE)])
    storage.save_scores("m", [(post.uid, NEGATIVE)])
    rows = storage.conn.execute("SELECT label, net_score FROM sentiment").fetchall()
    assert [tuple(r) for r in rows] == [("negative", -0.6)]


def test_scored_posts_filters_by_time_source_and_model(storage: Storage, make_post) -> None:
    recent = make_post(source="hackernews", hours_ago=2)
    older = make_post(source="google_news", hours_ago=72)
    unscored = make_post(hours_ago=1)
    storage.upsert_posts([recent, older, unscored], "Topic")
    storage.save_scores("m", [(recent.uid, POSITIVE), (older.uid, NEGATIVE)])
    storage.save_scores("other", [(recent.uid, NEGATIVE)])

    rows = storage.scored_posts("topic", "m")
    assert [r["uid"] for r in rows] == [older.uid, recent.uid]
    assert rows[1]["label"] == "positive"
    assert rows[1]["net_score"] == pytest.approx(0.8)

    since = NOW - timedelta(hours=24)
    assert [r["uid"] for r in storage.scored_posts("topic", "m", since=since)] == [recent.uid]
    assert [r["uid"] for r in storage.scored_posts("topic", "m", until=since)] == [older.uid]
    assert [r["uid"] for r in storage.scored_posts("topic", "m", sources=["google_news"])] == [
        older.uid
    ]
    assert storage.models_for_topic("Topic") == {"m": 2, "other": 1}


def test_db_path_from_environment_creates_parent_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "nested" / "dir" / "tracker.db"
    monkeypatch.setenv("SENTIMENT_DB_PATH", str(target))
    with Storage() as store:
        assert store.path == target
    assert target.exists()
