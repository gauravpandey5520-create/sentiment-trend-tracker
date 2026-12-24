from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sentiment_tracker import analytics
from sentiment_tracker.storage import to_iso
from tests.conftest import NOW


def make_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build an analytics frame; ``hours_ago`` or ``created`` set the timestamp."""
    prepared = []
    for i, row in enumerate(rows):
        row = dict(row)
        created: datetime = row.pop("created", None) or NOW - timedelta(
            hours=row.pop("hours_ago", 1)
        )
        net = row.get("net_score", 0.0)
        label = "positive" if net > 0.05 else "negative" if net < -0.05 else "neutral"
        prepared.append(
            {
                "uid": f"u{i}",
                "source": "hackernews",
                "kind": "story",
                "title": f"title {i}",
                "body": "",
                "url": f"https://example.com/{i}",
                "author": None,
                "publisher": None,
                "score": None,
                "num_comments": None,
                "label": label,
                "p_pos": None,
                "p_neu": None,
                "p_neg": None,
                **row,
                "created_utc": to_iso(created),
            }
        )
    return analytics.prepare_posts(prepared)


def at(hour: int, minute: int) -> datetime:
    return NOW.replace(hour=hour, minute=minute)


def test_engagement_weight() -> None:
    assert analytics.engagement_weight(10, 5) == pytest.approx(1 + math.log(16))
    assert analytics.engagement_weight(-5, 3) == pytest.approx(1 + math.log(4))
    assert analytics.engagement_weight(None, None) == 1.0
    assert analytics.engagement_weight(float("nan"), 0) == 1.0
    series = analytics.engagement_weight(pd.Series([10, None, -3]), pd.Series([5, 2, None]))
    assert series.tolist() == pytest.approx([1 + math.log(16), 1 + math.log(3), 1.0])


def test_prepare_posts_adds_text_weight_and_impact() -> None:
    df = make_frame(
        [
            {"kind": "comment", "title": "Thread", "body": "Nice!", "net_score": 0.5, "score": 3},
            {"title": "Headline", "body": "", "net_score": -0.5, "num_comments": 1},
        ]
    )
    assert str(df["created_utc"].dt.tz) == "UTC"
    assert df.loc[df["uid"] == "u0", "text"].item() == "Nice!"
    assert df.loc[df["uid"] == "u1", "text"].item() == "Headline"
    assert df["weight"].tolist() == pytest.approx([1 + math.log(4), 1 + math.log(2)])
    assert df["impact"].tolist() == pytest.approx(
        [0.5 * (1 + math.log(4)), -0.5 * (1 + math.log(2))]
    )


def test_compute_kpis() -> None:
    df = make_frame(
        [
            {"net_score": 0.8, "hours_ago": 1},
            {"net_score": -0.4, "hours_ago": 2},
            {"net_score": 0.0, "hours_ago": 3},
            {"net_score": 0.6, "hours_ago": 4},
        ]
    )
    kpis = analytics.compute_kpis(df, now=NOW)
    assert kpis.total == 4
    assert kpis.net_index == pytest.approx(25.0)
    assert kpis.weighted_index == pytest.approx(25.0)
    assert (kpis.pct_positive, kpis.pct_neutral, kpis.pct_negative) == pytest.approx((50, 25, 25))
    assert kpis.last_24h_count == 4
    assert kpis.last_24h_index == pytest.approx(25.0)
    assert kpis.change_24h is None  # no posts in the previous 24h


def test_compute_kpis_24h_change() -> None:
    df = make_frame(
        [
            *({"net_score": 0.5, "hours_ago": h} for h in (1, 5, 10)),
            *({"net_score": -0.1, "hours_ago": h} for h in (25, 30, 40)),
            {"net_score": 0.9, "hours_ago": 60},
        ]
    )
    kpis = analytics.compute_kpis(df, now=NOW)
    assert (kpis.last_24h_count, kpis.prev_24h_count) == (3, 3)
    assert kpis.last_24h_index == pytest.approx(50.0)
    assert kpis.prev_24h_index == pytest.approx(-10.0)
    assert kpis.change_24h == pytest.approx(60.0)
    assert analytics.compute_kpis(df, now=NOW, min_posts=4).change_24h is None


def test_compute_kpis_empty() -> None:
    kpis = analytics.compute_kpis(analytics.prepare_posts([]))
    assert kpis.total == 0
    assert kpis.net_index is None
    assert kpis.change_24h is None


def test_hourly_timeseries_with_weighting_and_rolling() -> None:
    df = make_frame(
        [
            {"created": at(9, 30), "net_score": 0.6, "score": 10, "num_comments": 5},
            {"created": at(9, 45), "net_score": -0.2},
            {"created": at(11, 10), "net_score": 0.4},
        ]
    )
    ts = analytics.sentiment_timeseries(df, freq="h", rolling=2)
    assert list(ts.index) == [pd.Timestamp(at(h, 0)) for h in (9, 10, 11)]
    assert ts["volume"].tolist() == [2, 0, 1]
    assert ts["positive"].tolist() == [1, 0, 1]
    assert ts["negative"].tolist() == [1, 0, 0]
    assert ts["net_mean"].iloc[0] == pytest.approx(0.2)
    assert np.isnan(ts["net_mean"].iloc[1])
    weight = 1 + math.log(16)
    assert ts["weighted_mean"].iloc[0] == pytest.approx((0.6 * weight - 0.2) / (weight + 1))
    # Rolling values are ratio-of-sums over the window (empty periods add nothing).
    assert ts["net_rolling"].tolist() == pytest.approx([0.2, 0.2, 0.4])
    assert ts["weighted_rolling"].iloc[1] == pytest.approx(ts["weighted_mean"].iloc[0])
    assert ts["weighted_rolling"].iloc[2] == pytest.approx(0.4)


def test_timeseries_frequency_aliases_and_empty_input() -> None:
    df = make_frame([{"hours_ago": h, "net_score": 0.1} for h in (1, 2, 30)])
    assert analytics.sentiment_timeseries(df, freq="daily")["volume"].tolist() == [1, 2]
    assert analytics.sentiment_timeseries(df, freq="6h")["volume"].sum() == 3
    empty = analytics.sentiment_timeseries(analytics.prepare_posts([]), freq="h")
    assert empty.empty
    assert list(empty.columns) == analytics.TIMESERIES_COLUMNS


def test_source_breakdown_and_label_distribution() -> None:
    df = make_frame(
        [
            {"source": "hackernews", "net_score": 0.6},
            {"source": "hackernews", "net_score": -0.2},
            {"source": "google_news", "net_score": 0.4},
        ]
    )
    breakdown = analytics.source_breakdown(df)
    assert breakdown["source"].tolist() == ["hackernews", "google_news"]
    assert breakdown["mentions"].tolist() == [2, 1]
    assert breakdown["net_index"].tolist() == pytest.approx([20.0, 40.0])
    assert breakdown[["positive", "neutral", "negative"]].iloc[0].tolist() == pytest.approx(
        [50.0, 0.0, 50.0]
    )
    distribution = analytics.label_distribution(df)
    assert distribution["label"].tolist() == ["positive", "neutral", "negative"]
    assert distribution["count"].tolist() == [2, 0, 1]
    assert distribution["share"].sum() == pytest.approx(100.0)


DRIVER_DOCS = [
    ("Record sales boost Electric vehicles makers, says Reuters", 0.7, "Reuters"),
    ("Electric vehicles post record sales in December", 0.7, None),
    ("Strong demand lifts record sales for electric vehicles", 0.7, None),
    ("Strong demand for cheaper electric vehicles", 0.7, None),
    ("Battery fires spark recall of electric vehicles", -0.7, None),
    ("Another recall after battery fires in electric vehicles", -0.7, None),
    ("Battery fires worry electric vehicle owners", -0.7, None),
    ("Electric vehicles conference scheduled in Berlin", 0.0, None),
    ("Reuters lists electric vehicles models", 0.0, "Reuters"),
]


def driver_frame() -> pd.DataFrame:
    return make_frame(
        [
            {"title": title, "net_score": net, "publisher": publisher, "kind": "headline"}
            for title, net, publisher in DRIVER_DOCS
        ]
    )


def test_keyword_drivers_weighted_log_odds() -> None:
    drivers = analytics.keyword_drivers(driver_frame(), "Electric vehicles", top_n=5)
    positive = drivers.positive["term"].tolist()
    negative = drivers.negative["term"].tolist()
    assert positive == ["record sales", "strong demand"]
    assert negative == ["battery fires", "recall"]
    assert (drivers.positive["z_score"] > 0).all()
    assert (drivers.negative["z_score"] < 0).all()
    assert drivers.negative["z_score"].iloc[0] < drivers.negative["z_score"].iloc[1]
    top = drivers.positive.iloc[0]
    assert (top["pos_docs"], top["neg_docs"], top["docs"]) == (3, 0, 3)
    every_term = " ".join(positive + negative)
    for excluded in ("electric", "vehicle", "reuters", "berlin"):
        assert excluded not in every_term


def test_keyword_drivers_min_df_and_missing_classes() -> None:
    relaxed = analytics.keyword_drivers(driver_frame(), "Electric vehicles", min_df=1, top_n=50)
    assert "makers" in relaxed.positive["term"].tolist()
    only_positive = make_frame([{"title": "great record sales", "net_score": 0.9}] * 3)
    drivers = analytics.keyword_drivers(only_positive, "x")
    assert drivers.positive.empty
    assert drivers.negative.empty
    assert list(drivers.positive.columns) == analytics.DRIVER_COLUMNS


def test_extract_terms_trigrams_and_publisher_masking() -> None:
    phrases = analytics._publisher_phrases(["The Wall Street Journal"])
    terms = analytics.extract_terms(
        "Bank of America shares fall - The Wall Street Journal", excluded_phrases=phrases
    )
    assert {"bank", "bank of america", "shares fall", "america shares fall"} <= terms
    assert not any(word in term for term in terms for word in ("wall", "street", "journal"))
    assert "of" not in terms


def test_topic_exclusions_cover_simple_plurals() -> None:
    excluded = analytics.topic_exclusions("Electric vehicles & batteries")
    assert {"electric", "vehicles", "vehicle", "batteries", "battery"} <= excluded


def test_top_impactful_uses_net_times_weight() -> None:
    df = make_frame(
        [
            {"net_score": 0.9},
            {"net_score": 0.5, "score": 20},
            {"net_score": -0.3, "score": 100},
            {"net_score": -0.9},
            {"net_score": 0.0, "score": 1000},
        ]
    )
    assert analytics.top_impactful(df, "positive", 5)["uid"].tolist() == ["u1", "u0"]
    assert analytics.top_impactful(df, "negative", 5)["uid"].tolist() == ["u2", "u3"]
    assert analytics.top_impactful(df, "negative", 1)["uid"].tolist() == ["u2"]
    with pytest.raises(ValueError, match="direction"):
        analytics.top_impactful(df, "sideways")


def test_search_posts_and_export() -> None:
    df = driver_frame()
    assert len(analytics.search_posts(df, "BATTERY fires")) == 3
    assert len(analytics.search_posts(df, "reuters")) == 2
    assert len(analytics.search_posts(df, "  ")) == len(df)
    exported = analytics.export_frame(df)
    assert list(exported.columns) == analytics.EXPORT_COLUMNS
    assert exported["created_utc"].iloc[0] == "2026-12-24T11:00:00Z"


def test_window_start() -> None:
    assert analytics.window_start(None) is None
    assert analytics.window_start(7, now=NOW) == NOW - timedelta(days=7)
