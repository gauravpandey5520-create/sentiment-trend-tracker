from __future__ import annotations

import json

from sentiment_tracker import analytics, charts
from tests.test_analytics import driver_frame


def test_trend_chart_has_dual_axes_and_zero_line() -> None:
    df = driver_frame()
    ts = analytics.sentiment_timeseries(df, freq="h", rolling=3)
    fig = charts.trend_chart(ts, rolling=3, freq_label="Hourly")
    kinds = [(trace.type, trace.yaxis) for trace in fig.data]
    assert kinds == [("bar", "y2"), ("scatter", "y"), ("scatter", "y")]
    assert fig.layout.yaxis2.overlaying == "y"
    assert fig.layout.shapes[0].y0 == 0
    low, high = fig.layout.yaxis.range
    assert low < 0 < high
    volume_axis = fig.layout.yaxis2
    assert volume_axis.tickmode == "linear"
    assert volume_axis.tick0 == 0
    assert isinstance(volume_axis.dtick, int)
    assert volume_axis.dtick >= 1
    json.loads(fig.to_json())  # serialisable for Streamlit


def test_other_charts_render() -> None:
    df = driver_frame()
    drivers = analytics.keyword_drivers(df, "Electric vehicles")
    figures = [
        charts.distribution_chart(analytics.label_distribution(df)),
        charts.source_chart(analytics.source_breakdown(df), {"hackernews": "Hacker News"}),
        charts.drivers_chart(drivers.positive, "positive"),
        charts.drivers_chart(drivers.negative, "negative"),
    ]
    assert [len(fig.data) for fig in figures] == [1, 3, 1, 1]
    assert "Hacker News" in figures[1].data[0].y[0]
    assert list(figures[3].data[0].x) == list(drivers.negative["z_score"].abs())


def test_empty_inputs_render_placeholder_figures() -> None:
    empty = analytics.prepare_posts([])
    fig = charts.trend_chart(analytics.sentiment_timeseries(empty))
    assert fig.layout.annotations[0].text == "No posts in the selected range"
    assert charts.drivers_chart(
        analytics.keyword_drivers(empty).positive, "positive"
    ).layout.annotations
