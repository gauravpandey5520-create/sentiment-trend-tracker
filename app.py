"""Streamlit dashboard for the Live Sentiment & Trend Tracker.

Run with ``streamlit run app.py``.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from sentiment_tracker import analytics, charts
from sentiment_tracker.config import (
    DEFAULT_DAYS,
    DEFAULT_LIMIT,
    MODEL_PRESETS,
    PROJECT_ROOT,
    SOURCE_LABELS,
    SOURCE_NAMES,
    get_db_path,
    load_dotenv,
)
from sentiment_tracker.pipeline import RunReport, run_pipeline
from sentiment_tracker.sentiment import Scorer, get_scorer
from sentiment_tracker.sources import SOURCES
from sentiment_tracker.storage import Storage, TopicInfo

st.set_page_config(
    page_title="Live Sentiment & Trend Tracker",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_dotenv()

TIME_RANGES: dict[str, float | None] = {
    "Last 24 hours": 1,
    "Last 3 days": 3,
    "Last 7 days": 7,
    "Last 30 days": 30,
    "Last 90 days": 90,
    "All time": None,
}
FREQUENCIES: dict[str, str] = {"Hourly": "h", "6-hourly": "6h", "Daily": "D"}
SOURCE_ICONS = {"google_news": "📰", "hackernews": "🟧", "reddit": "👽"}
LABEL_BADGES = {"positive": "🟢 positive", "neutral": "⚪ neutral", "negative": "🔴 negative"}
MODEL_NAMES = {model_id: label for label, model_id in MODEL_PRESETS.items()}
REDDIT_HINT = (
    "Reddit needs API credentials: set REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET and "
    "REDDIT_USER_AGENT (env vars or .streamlit/secrets.toml). See the README."
)


@dataclass(frozen=True)
class Controls:
    """Everything the user chose in the sidebar."""

    topic: str
    sources: list[str]
    subreddits: str
    limit: int
    days: int
    model_id: str
    hn_comments: bool
    reddit_comments: bool
    fetch: bool
    range_label: str
    freq: str
    freq_label: str
    rolling: int
    source_filter: list[str]


@st.cache_resource(show_spinner="Loading the sentiment model (the first run downloads it)...")
def load_scorer(model_id: str) -> Scorer:
    """Load a scorer once per server process; falls back to VADER if the model can't load."""
    return get_scorer(model_id, fallback=True)


def model_name(model_id: str) -> str:
    return MODEL_NAMES.get(model_id, model_id)


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "topic"


def humanize_age(moment: datetime | None) -> str:
    if moment is None:
        return "never"
    seconds = max((datetime.now(UTC) - moment).total_seconds(), 0)
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{int(seconds // size)} {unit} ago"
    return "just now"


def _use_tracked_topic() -> None:
    picked = st.session_state.get("tracked_topic")
    if picked:
        st.session_state["topic"] = picked
    st.session_state["tracked_topic"] = None


def sidebar(topics: list[TopicInfo]) -> Controls:
    """Render the sidebar and return the selected controls."""
    with st.sidebar:
        st.header("🔎 Track a topic")
        st.session_state.setdefault("topic", topics[0].name if topics else "")
        topic = st.text_input(
            "Topic",
            key="topic",
            placeholder="e.g. Electric vehicles, AI regulation",
            help="Any keyword or phrase. Results are stored per topic, so you can revisit it.",
        )
        if topics:
            counts = {t.name: t.posts for t in topics}
            st.selectbox(
                "Previously tracked",
                options=list(counts),
                index=None,
                key="tracked_topic",
                placeholder=f"Pick one of {len(counts)} tracked topics",
                format_func=lambda name: f"{name} ({counts.get(name, 0):,} posts)",
                on_change=_use_tracked_topic,
            )

        st.subheader("Sources")
        reddit_ready = SOURCES["reddit"].is_configured()
        selected: list[str] = []
        for name in SOURCE_NAMES:
            available = name != "reddit" or reddit_ready
            checked = st.checkbox(
                f"{SOURCE_ICONS[name]} {SOURCE_LABELS[name]}",
                value=available,
                key=f"use_{name}",
                disabled=not available,
                help=None if available else REDDIT_HINT,
            )
            if checked and available:
                selected.append(name)
        if not reddit_ready:
            st.caption("Reddit is disabled until API credentials are configured.")
        subreddits = st.text_input(
            "Subreddits",
            value="all",
            disabled=not reddit_ready,
            help="Comma-separated subreddit names, e.g. technology, electricvehicles",
        )
        limit = st.slider("Max items per source", 10, 200, DEFAULT_LIMIT, step=10)
        days = st.slider("Lookback (days)", 1, 30, DEFAULT_DAYS)
        model_label = st.selectbox(
            "Sentiment model",
            list(MODEL_PRESETS),
            help=(
                "Twitter-RoBERTa suits short social text, FinBERT suits financial news, "
                "VADER is a fast lexicon model that needs no download."
            ),
        )
        with st.expander("Advanced options"):
            hn_comments = st.checkbox(
                "Include Hacker News comments", help="Search comments as well as stories."
            )
            reddit_comments = st.checkbox(
                "Include top Reddit comments",
                disabled=not reddit_ready,
                help="Top-level comments of the 5 highest-scoring submissions.",
            )
        fetch = st.button(
            "🚀 Fetch & analyze",
            key="fetch",
            type="primary",
            width="stretch",
            disabled=not topic.strip() or not selected,
        )

        st.divider()
        st.header("🎛️ View")
        range_label = st.selectbox(
            "Time range", list(TIME_RANGES), index=list(TIME_RANGES).index("Last 7 days")
        )
        freq_label = (
            st.segmented_control("Resample", list(FREQUENCIES), default="6-hourly", key="freq")
            or "6-hourly"
        )
        rolling = st.slider(
            "Rolling window (periods)",
            1,
            24,
            4,
            help="Smooths the trend line over this many resample periods.",
        )
        source_filter = st.multiselect(
            "Show sources",
            list(SOURCE_NAMES),
            default=list(SOURCE_NAMES),
            format_func=lambda name: SOURCE_LABELS[name],
        )
    return Controls(
        topic=" ".join(topic.split()),
        sources=selected,
        subreddits=subreddits,
        limit=int(limit),
        days=int(days),
        model_id=MODEL_PRESETS[model_label],
        hn_comments=hn_comments,
        reddit_comments=reddit_comments,
        fetch=fetch,
        range_label=range_label,
        freq=FREQUENCIES[freq_label],
        freq_label=freq_label,
        rolling=int(rolling),
        source_filter=list(source_filter),
    )


def run_fetch(storage: Storage, controls: Controls) -> None:
    """Run the pipeline for the chosen topic with live progress in an ``st.status`` box."""
    options = {
        "hackernews": {"include_comments": controls.hn_comments},
        "reddit": {
            "subreddits": controls.subreddits,
            "include_comments": controls.reddit_comments,
        },
    }
    with st.status(f'Fetching and analysing "{controls.topic}"...', expanded=True) as status:
        status.write(f"Loading sentiment model **{model_name(controls.model_id)}**...")
        try:
            scorer = load_scorer(controls.model_id)
        except Exception as exc:
            status.update(label="Could not load the sentiment model", state="error")
            st.error(f"Could not load `{controls.model_id}`: {exc}")
            return
        fallback = getattr(scorer, "fallback_reason", None)
        if fallback:
            status.warning(fallback)
        try:
            report = run_pipeline(
                controls.topic,
                controls.sources,
                storage=storage,
                scorer=scorer,
                limit=controls.limit,
                days=controls.days,
                source_options=options,
                progress=status.write,
            )
        except Exception as exc:
            status.update(label="The run failed", state="error")
            st.error(f"Something went wrong while processing the data: {exc}")
            return
        if report.ok:
            status.update(
                label=(
                    f"Done - {report.fetched} fetched, {report.new} new, "
                    f"{report.updated} updated, {report.scored} scored "
                    f"in {report.duration:.1f}s"
                ),
                state="complete",
                expanded=False,
            )
        else:
            status.update(label="All sources failed - see the run report", state="error")
    st.session_state["last_run"] = {
        "report": report,
        "requested_model": controls.model_id,
        "fallback": fallback,
    }


def render_last_report(controls: Controls) -> None:
    """Show the most recent run report (kept across reruns)."""
    last_run = st.session_state.get("last_run")
    if last_run is None:
        return
    report: RunReport = last_run["report"]
    finished = report.finished_at or report.started_at
    with st.expander(
        f"📋 Last run report - {report.topic} ({finished:%H:%M} UTC)",
        expanded=bool(report.errors) or not report.ok,
    ):
        st.markdown(
            f"**{report.fetched}** fetched | **{report.duplicates}** duplicates removed | "
            f"**{report.new}** new | **{report.updated}** updated | **{report.scored}** scored "
            f"with `{report.model}`"
        )
        st.dataframe(pd.DataFrame(report.rows()), hide_index=True, width="stretch")
        for name, message in report.errors.items():
            st.warning(f"**{SOURCE_LABELS.get(name, name)}** failed: {message}")
        for name, message in report.skipped.items():
            st.info(f"**{SOURCE_LABELS.get(name, name)}** skipped: {message}")
    if last_run["fallback"] and last_run["requested_model"] == controls.model_id:
        st.warning(
            f"The last run was scored with **{model_name(report.model)}** because "
            f"**{model_name(controls.model_id)}** could not be loaded. Select "
            f"**{model_name(report.model)}** in the sidebar to see those results."
        )


def render_get_started(message: str) -> None:
    st.info(message, icon="👋")
    st.markdown(
        """
#### Get started in three steps
1. **Type a topic** in the sidebar - e.g. *Electric vehicles* or *AI regulation*.
2. **Pick sources and a model.** Google News and Hacker News work without any API keys.
3. Click **🚀 Fetch & analyze**.

Every run is stored in SQLite, so repeated runs (or the scheduled collector) build a
sentiment timeline. Prefer the terminal?
`python -m sentiment_tracker.collect --topic "Electric vehicles"`
"""
    )


def render_no_data(storage: Storage, controls: Controls, info: TopicInfo | None) -> None:
    topic = controls.topic
    if info is None:
        render_get_started(
            f'"{topic}" has not been tracked yet - click **Fetch & analyze** to collect it.'
        )
        return
    models = storage.models_for_topic(topic)
    if controls.model_id not in models:
        others = ", ".join(f"{model_name(m)} ({n})" for m, n in models.items()) or "none"
        st.info(
            f"No posts of **{info.name}** have been scored with "
            f"**{model_name(controls.model_id)}** yet. Click **Fetch & analyze** to score them, "
            f"or switch the model. Scored so far: {others}.",
            icon="🧠",
        )
    else:
        st.info(
            f"No posts of **{info.name}** in the selected time range and sources. "
            "Try a wider time range or fetch fresh data.",
            icon="🗓️",
        )


def posts_table(frame: pd.DataFrame, *, key: str, full: bool = False) -> None:
    """Render posts with clickable links."""
    if frame.empty:
        st.caption("No matching posts.")
        return
    who = frame["publisher"].fillna(frame["author"]).fillna("")
    view = pd.DataFrame(
        {
            "When": frame["created_utc"],
            "Source": frame["source"].map(SOURCE_LABELS).fillna(frame["source"]),
            "Sentiment": frame["label"].map(LABEL_BADGES).fillna(frame["label"]),
            "Net": (frame["net_score"] * 100).round(1),
            "Post": frame["text"].str.slice(0, 280),
            "By": who,
            "Engagement": frame["engagement"].round(0),
            "Link": frame["url"],
        }
    )
    columns = ["When", "Source", "Sentiment", "Net", "Post", "By", "Engagement", "Link"]
    if not full:
        columns = ["Net", "Post", "Source", "Engagement", "Link"]
    st.dataframe(
        view[columns],
        hide_index=True,
        width="stretch",
        key=key,
        column_config={
            "When": st.column_config.DatetimeColumn("When (UTC)", format="MMM D, HH:mm"),
            "Net": st.column_config.NumberColumn(
                "Net", format="%+.0f", help="Net sentiment (-100 to +100)"
            ),
            "Post": st.column_config.TextColumn("Post", width="large"),
            "Engagement": st.column_config.NumberColumn(
                "Engagement", format="%d", help="Points/score + comments"
            ),
            "Link": st.column_config.LinkColumn("Link", display_text="Open ↗"),
        },
    )


def render_kpis(kpis: analytics.Kpis, ts: pd.DataFrame) -> None:
    volume = ts["volume"].tolist()[-60:]
    trend = (ts["net_rolling"] * 100).dropna().round(1).tolist()[-60:]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Total mentions",
        f"{kpis.total:,}",
        delta=f"+{kpis.last_24h_count:,}" if kpis.last_24h_count else None,
        delta_description="in the last 24h",
        delta_color="primary",
        delta_arrow="off",
        border=True,
        chart_data=volume or None,
        chart_type="bar",
        help="Scored posts in the selected time range and sources.",
    )
    weighted = kpis.weighted_index
    col2.metric(
        "Net sentiment",
        f"{kpis.net_index:+.1f}" if kpis.net_index is not None else "n/a",
        delta=f"{weighted:+.1f}" if weighted is not None else None,
        delta_description="engagement-weighted",
        delta_arrow="off",
        border=True,
        chart_data=trend or None,
        chart_type="area",
        help="Mean of P(positive) - P(negative) x 100, from -100 (all negative) to +100.",
    )
    col3.metric(
        "Positive vs negative",
        f"{kpis.pct_positive:.0f}% / {kpis.pct_negative:.0f}%",
        delta=f"{kpis.pct_neutral:.0f}%",
        delta_description="neutral",
        delta_color="off",
        delta_arrow="off",
        border=True,
        help="Share of posts whose most likely label is positive / negative.",
    )
    if kpis.change_24h is not None and kpis.last_24h_index is not None:
        col4.metric(
            "Sentiment, last 24h",
            f"{kpis.last_24h_index:+.1f}",
            delta=f"{kpis.change_24h:+.1f} pts",
            delta_description="vs previous 24h",
            border=True,
            help="Net sentiment index of the last 24 hours and its change vs the 24 hours before.",
        )
    else:
        col4.metric(
            "Sentiment, last 24h",
            f"{kpis.last_24h_index:+.1f}" if kpis.last_24h_index is not None else "n/a",
            delta="not enough data" if kpis.last_24h_index is None else "no prior-day baseline",
            delta_color="off",
            delta_arrow="off",
            border=True,
            help="The 24h change needs at least 3 posts in each of the last two 24h windows.",
        )


def render_dashboard(storage: Storage, controls: Controls) -> None:
    """Main area: KPIs, charts, drivers and post tables for the selected topic."""
    topic = controls.topic
    if not topic:
        render_get_started("Enter a topic in the sidebar to start tracking sentiment.")
        return
    info = storage.get_topic(topic)
    if not controls.source_filter:
        st.info("Select at least one source under **View > Show sources**.", icon="🎛️")
        return
    since = analytics.window_start(TIME_RANGES[controls.range_label])
    df = analytics.load_scored_posts(
        storage, topic, controls.model_id, since=since, sources=controls.source_filter
    )
    if df.empty:
        render_no_data(storage, controls, info)
        return

    name = info.name if info else topic
    st.markdown(f"### {name}")
    st.caption(
        f"{len(df):,} posts | {controls.range_label.lower()} | "
        f"model: {model_name(controls.model_id)} | "
        f"last fetched {humanize_age(info.last_fetched_at if info else None)}"
    )
    kpis = analytics.compute_kpis(df)
    ts = analytics.sentiment_timeseries(df, freq=controls.freq, rolling=controls.rolling)
    render_kpis(kpis, ts)

    st.subheader("📊 Sentiment trend")
    st.plotly_chart(
        charts.trend_chart(ts, rolling=controls.rolling, freq_label=controls.freq_label),
        width="stretch",
        key="trend_chart",
    )
    mix_col, source_col = st.columns([2, 3], gap="large")
    with mix_col:
        st.subheader("🥧 Sentiment mix")
        st.plotly_chart(
            charts.distribution_chart(analytics.label_distribution(df)),
            width="stretch",
            key="mix_chart",
        )
    with source_col:
        st.subheader("🧭 By source")
        st.plotly_chart(
            charts.source_chart(analytics.source_breakdown(df), SOURCE_LABELS),
            width="stretch",
            key="source_chart",
        )

    st.subheader("🔑 What's driving the sentiment")
    st.caption(
        "Words and phrases over-represented in positive vs negative posts - weighted log-odds "
        "with an informative Dirichlet prior (Monroe et al., 2008). Topic words and publisher "
        "names are excluded; terms must appear in at least 2 posts."
    )
    drivers = analytics.keyword_drivers(df, topic, top_n=12)
    pos_col, neg_col = st.columns(2, gap="large")
    for column, frame, direction, title in (
        (pos_col, drivers.positive, "positive", "👍 Positive drivers"),
        (neg_col, drivers.negative, "negative", "👎 Negative drivers"),
    ):
        with column:
            st.markdown(f"**{title}**")
            if frame.empty:
                st.info("Not enough positive and negative posts yet to find drivers.")
            else:
                st.plotly_chart(
                    charts.drivers_chart(frame, direction),
                    width="stretch",
                    key=f"drivers_{direction}",
                )

    st.subheader("📰 Most impactful posts")
    st.caption(
        "Impact = net sentiment x engagement weight, so popular, strongly worded posts rank first."
    )
    query = st.text_input(
        "Filter posts", placeholder="Search titles, text and publishers...", key="post_filter"
    )
    filtered = analytics.search_posts(df, query)
    pos_col, neg_col = st.columns(2, gap="large")
    with pos_col:
        st.markdown("**Most positive**")
        posts_table(analytics.top_impactful(filtered, "positive", 10), key="top_positive")
    with neg_col:
        st.markdown("**Most negative**")
        posts_table(analytics.top_impactful(filtered, "negative", 10), key="top_negative")

    with st.expander(f"🗂️ Full feed - {len(filtered):,} posts"):
        posts_table(filtered.sort_values("created_utc", ascending=False), key="feed", full=True)
    st.download_button(
        "⬇️ Download scored posts (CSV)",
        data=analytics.export_frame(df).to_csv(index=False).encode("utf-8"),
        file_name=f"{slugify(name)}_{slugify(controls.model_id)}.csv",
        mime="text/csv",
    )


def display_path(path: str | Path) -> str:
    """Show the database path relative to the project, so local folder names are not exposed."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).name


def main() -> None:
    db_path = get_db_path()
    try:
        storage = Storage(db_path)
    except (sqlite3.Error, OSError) as exc:
        st.error(f"Could not open the database at `{display_path(db_path)}`: {exc}")
        st.stop()
    with storage:
        topics = storage.list_topics()
        controls = sidebar(topics)
        st.title("📈 Live Sentiment & Trend Tracker")
        st.caption(
            "Public sentiment for any topic from news headlines and online discussions, "
            "scored with Hugging Face transformers and tracked over time."
        )
        if controls.fetch:
            run_fetch(storage, controls)
        render_last_report(controls)
        try:
            render_dashboard(storage, controls)
        except sqlite3.Error as exc:
            st.error(f"Could not read from the database: {exc}")
        st.caption(
            f"Database: `{display_path(storage.path)}` | Sources: Google News RSS, "
            "Hacker News (Algolia), Reddit API (optional) | Respect each source's terms of service."
        )


main()
