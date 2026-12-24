"""Plotly figures for the dashboard (pure functions of analytics frames)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

POSITIVE_COLOR = "#16a34a"
NEUTRAL_COLOR = "#94a3b8"
NEGATIVE_COLOR = "#dc2626"
PRIMARY_COLOR = "#4f46e5"
WEIGHTED_COLOR = "#f59e0b"
VOLUME_COLOR = "#94a3b8"
LABEL_COLORS = {
    "positive": POSITIVE_COLOR,
    "neutral": NEUTRAL_COLOR,
    "negative": NEGATIVE_COLOR,
}
_MARGIN = {"l": 10, "r": 10, "t": 40, "b": 10}


def _nice_step(raw: float) -> int:
    """Smallest whole 1/2/5 x 10^n step that is at least ``raw`` (minimum 1)."""
    if raw <= 1:
        return 1
    magnitude = 10 ** int(np.floor(np.log10(raw)))
    for multiple in (1, 2, 5, 10):
        if multiple * magnitude >= raw:
            return int(multiple * magnitude)
    return int(10 * magnitude)


def empty_chart(message: str, height: int = 300) -> go.Figure:
    """A blank figure with a centred message."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        showarrow=False,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        font={"size": 14, "color": "#64748b"},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=height, margin=_MARGIN)
    return fig


def _sentiment_range(*series: pd.Series) -> list[float]:
    values = np.concatenate([s.to_numpy(dtype=float) for s in series])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return [-100.0, 100.0]
    low, high = min(values.min(), 0.0), max(values.max(), 0.0)
    pad = max(10.0, (high - low) * 0.15)
    return [max(low - pad, -105.0), min(high + pad, 105.0)]


def trend_chart(ts: pd.DataFrame, *, rolling: int = 1, freq_label: str = "") -> go.Figure:
    """Dual-axis trend: rolling net and engagement-weighted sentiment + volume bars."""
    if ts.empty:
        return empty_chart("No posts in the selected range", height=420)
    net = ts["net_rolling"] * 100
    weighted = ts["weighted_rolling"] * 100
    volume = ts["volume"]
    window = f"{rolling}-period rolling" if rolling > 1 else "per period"
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=ts.index,
            y=volume,
            name=f"Volume ({freq_label.lower() or 'per period'})",
            marker={"color": VOLUME_COLOR},
            opacity=0.35,
            hovertemplate="%{y:,} posts",
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=ts.index,
            y=net,
            name=f"Net sentiment ({window})",
            mode="lines+markers",
            line={"color": PRIMARY_COLOR, "width": 3, "shape": "spline", "smoothing": 0.6},
            marker={"size": 5},
            connectgaps=True,
            hovertemplate="%{y:+.1f}",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts.index,
            y=weighted,
            name="Engagement-weighted",
            mode="lines",
            line={"color": WEIGHTED_COLOR, "width": 2, "dash": "dash"},
            connectgaps=True,
            hovertemplate="%{y:+.1f}",
        ),
        secondary_y=False,
    )
    fig.add_shape(
        type="line",
        xref="paper",
        x0=0,
        x1=1,
        yref="y",
        y0=0,
        y1=0,
        line={"color": "#64748b", "width": 1, "dash": "dot"},
    )
    max_volume = float(volume.max()) if len(volume) else 1.0
    volume_top = max(max_volume, 1.0) * 3
    fig.update_yaxes(
        title_text="Net sentiment index",
        range=_sentiment_range(net, weighted),
        zeroline=False,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Posts",
        range=[0, volume_top],
        showgrid=False,
        # Whole-number ticks instead of ticks synced to the sentiment gridlines (e.g. 112.6 posts).
        tickmode="linear",
        tick0=0,
        dtick=_nice_step(volume_top / 4),
        secondary_y=True,
    )
    fig.update_layout(
        height=420,
        margin=_MARGIN,
        hovermode="x unified",
        bargap=0.15,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    return fig


def distribution_chart(distribution: pd.DataFrame) -> go.Figure:
    """Donut chart of positive / neutral / negative shares."""
    total = int(distribution["count"].sum())
    if total == 0:
        return empty_chart("No posts")
    fig = go.Figure(
        go.Pie(
            labels=[label.title() for label in distribution["label"]],
            values=distribution["count"],
            hole=0.62,
            sort=False,
            direction="clockwise",
            marker={"colors": [LABEL_COLORS[label] for label in distribution["label"]]},
            textinfo="percent",
            hovertemplate="%{label}: %{value:,} posts (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        height=330,
        margin=_MARGIN,
        legend={"orientation": "h", "yanchor": "top", "y": -0.02, "xanchor": "center", "x": 0.5},
        annotations=[
            {
                "text": f"<b>{total:,}</b><br>posts",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 18},
            }
        ],
    )
    return fig


def source_chart(breakdown: pd.DataFrame, labels: Mapping[str, str] | None = None) -> go.Figure:
    """100% stacked bars of the label mix per source, with mentions and net index."""
    if breakdown.empty:
        return empty_chart("No posts")
    labels = labels or {}
    names = [
        f"<b>{labels.get(source, source)}</b><br>{int(n):,} posts | net {idx:+.0f}"
        for source, n, idx in zip(
            breakdown["source"], breakdown["mentions"], breakdown["net_index"], strict=True
        )
    ]
    fig = go.Figure()
    for label in ("negative", "neutral", "positive"):
        shares = breakdown[label].astype(float)
        fig.add_trace(
            go.Bar(
                y=names,
                x=shares,
                name=label.title(),
                orientation="h",
                marker={"color": LABEL_COLORS[label]},
                text=[f"{value:.0f}%" if value >= 8 else "" for value in shares],
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate=f"{label.title()}: %{{x:.1f}}%<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        height=max(220, 90 * len(names) + 80),
        margin=_MARGIN,
        xaxis={"range": [0, 100], "ticksuffix": "%", "showgrid": False},
        yaxis={"autorange": "reversed"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    return fig


def drivers_chart(drivers: pd.DataFrame, direction: str) -> go.Figure:
    """Horizontal bars of keyword-driver strength (|z|) for one direction."""
    if drivers.empty:
        return empty_chart("Not enough data yet")
    color = POSITIVE_COLOR if direction == "positive" else NEGATIVE_COLOR
    fig = go.Figure(
        go.Bar(
            x=drivers["z_score"].abs(),
            y=drivers["term"],
            orientation="h",
            marker={"color": color},
            customdata=drivers[["pos_docs", "neg_docs", "docs"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>strength |z| = %{x:.2f}<br>positive posts: %{customdata[0]}"
                "<br>negative posts: %{customdata[1]}<br>all posts: %{customdata[2]}"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=max(260, 30 * len(drivers) + 70),
        margin=_MARGIN,
        xaxis={"title": {"text": "Strength (|z|, weighted log-odds)"}},
        yaxis={"autorange": "reversed"},
        showlegend=False,
    )
    return fig
