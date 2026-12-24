"""Pure-pandas analytics: KPIs, time series, breakdowns, keyword drivers and top posts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from sentiment_tracker.models import LABELS
from sentiment_tracker.text import STOPWORDS, post_text, tokenize

if TYPE_CHECKING:
    from sentiment_tracker.storage import Storage

FREQUENCIES: dict[str, str] = {"h": "Hourly", "6h": "6-hourly", "D": "Daily"}
_FREQ_ALIASES = {
    "h": "h",
    "1h": "h",
    "hour": "h",
    "hourly": "h",
    "6h": "6h",
    "6-hourly": "6h",
    "d": "D",
    "1d": "D",
    "day": "D",
    "daily": "D",
}
POST_COLUMNS = [
    "uid",
    "source",
    "kind",
    "title",
    "body",
    "url",
    "author",
    "publisher",
    "created_utc",
    "score",
    "num_comments",
    "label",
    "net_score",
    "p_pos",
    "p_neu",
    "p_neg",
]
EXPORT_COLUMNS = [*POST_COLUMNS, "engagement", "weight", "impact"]
TIMESERIES_COLUMNS = [
    "volume",
    "positive",
    "neutral",
    "negative",
    "net_mean",
    "weighted_mean",
    "net_rolling",
    "weighted_rolling",
    "engagement",
]
DRIVER_COLUMNS = ["term", "z_score", "pos_docs", "neg_docs", "docs"]


def normalize_freq(freq: str) -> str:
    """Map user-friendly frequency names to pandas offset aliases (``h``, ``6h``, ``D``)."""
    key = str(freq).strip()
    return _FREQ_ALIASES.get(key.lower(), key)


def engagement_weight(score: Any, num_comments: Any) -> Any:
    """Engagement weight ``1 + log1p(max(score, 0) + max(comments, 0))`` (missing counts = 0).

    Works on scalars and on pandas Series.
    """
    if isinstance(score, pd.Series) or isinstance(num_comments, pd.Series):
        s = pd.to_numeric(score, errors="coerce").fillna(0).clip(lower=0)
        c = pd.to_numeric(num_comments, errors="coerce").fillna(0).clip(lower=0)
        return 1.0 + np.log1p(s + c)
    s = 0.0 if score is None or pd.isna(score) else max(float(score), 0.0)
    c = 0.0 if num_comments is None or pd.isna(num_comments) else max(float(num_comments), 0.0)
    return 1.0 + float(np.log1p(s + c))


def _to_utc(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, utc=True)
    return pd.to_datetime(values, utc=True, format="ISO8601")


def prepare_posts(rows: Iterable[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Normalise scored-post rows into a typed frame with ``text``, ``weight`` and ``impact``."""
    df = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    for column in POST_COLUMNS:
        if column not in df.columns:
            df[column] = None
    df["created_utc"] = _to_utc(df["created_utc"])
    for column in ("score", "num_comments", "net_score", "p_pos", "p_neu", "p_neg"):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    for column in ("title", "body"):
        df[column] = df[column].fillna("").astype(str)
    df["text"] = [
        post_text(kind, title, body)
        for kind, title, body in zip(df["kind"], df["title"], df["body"], strict=True)
    ]
    df["engagement"] = df["score"].fillna(0).clip(lower=0) + df["num_comments"].fillna(0).clip(
        lower=0
    )
    df["weight"] = engagement_weight(df["score"], df["num_comments"]).astype(float)
    df["impact"] = df["net_score"] * df["weight"]
    return df.sort_values(["created_utc", "uid"], kind="stable").reset_index(drop=True)


def load_scored_posts(
    storage: Storage,
    topic: str,
    model: str,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    sources: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load the posts of ``topic`` scored by ``model`` within ``[since, until)`` as a frame."""
    return prepare_posts(
        storage.scored_posts(topic, model, since=since, until=until, sources=sources)
    )


def _utc_timestamp(value: datetime | pd.Timestamp | None) -> pd.Timestamp:
    stamp = pd.Timestamp.now(tz="UTC") if value is None else pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


@dataclass(frozen=True)
class Kpis:
    """Headline numbers; indices are on a -100 (all negative) .. +100 (all positive) scale."""

    total: int
    net_index: float | None
    weighted_index: float | None
    pct_positive: float
    pct_neutral: float
    pct_negative: float
    last_24h_count: int
    prev_24h_count: int
    last_24h_index: float | None
    prev_24h_index: float | None
    change_24h: float | None


def _index(values: pd.Series) -> float | None:
    return float(values.mean() * 100) if len(values) else None


def compute_kpis(
    df: pd.DataFrame, *, now: datetime | pd.Timestamp | None = None, min_posts: int = 3
) -> Kpis:
    """KPIs: volume, net sentiment index, label shares and the 24h change.

    ``change_24h`` compares the mean net score of the last 24 hours with the previous 24 hours
    (in index points) and is ``None`` unless both windows have at least ``min_posts`` posts.
    """
    if df.empty:
        return Kpis(0, None, None, 0.0, 0.0, 0.0, 0, 0, None, None, None)
    shares = df["label"].value_counts(normalize=True) * 100
    weight_sum = float(df["weight"].sum())
    weighted = (
        float((df["net_score"] * df["weight"]).sum() / weight_sum * 100) if weight_sum else None
    )
    end = _utc_timestamp(now)
    day = pd.Timedelta(hours=24)
    created = df["created_utc"]
    last = df.loc[(created > end - day) & (created <= end), "net_score"]
    prev = df.loc[(created > end - 2 * day) & (created <= end - day), "net_score"]
    enough = len(last) >= min_posts and len(prev) >= min_posts
    return Kpis(
        total=len(df),
        net_index=_index(df["net_score"]),
        weighted_index=weighted,
        pct_positive=float(shares.get("positive", 0.0)),
        pct_neutral=float(shares.get("neutral", 0.0)),
        pct_negative=float(shares.get("negative", 0.0)),
        last_24h_count=len(last),
        prev_24h_count=len(prev),
        last_24h_index=_index(last),
        prev_24h_index=_index(prev),
        change_24h=float((last.mean() - prev.mean()) * 100) if enough else None,
    )


def sentiment_timeseries(df: pd.DataFrame, freq: str = "6h", rolling: int = 4) -> pd.DataFrame:
    """Resample posts into periods of ``freq`` (``"h"``, ``"6h"``, ``"D"``).

    Columns: ``volume``, label counts, ``net_mean`` (mean net score), ``weighted_mean``
    (engagement-weighted mean), ``engagement`` and rolling versions over ``rolling`` periods.
    Rolling values are ratio-of-sums (sum of scores / number of posts in the window), so busy
    periods count more than near-empty ones. Periods without posts have NaN means.
    """
    freq = normalize_freq(freq)
    if df.empty:
        return pd.DataFrame(
            {column: pd.Series(dtype=float) for column in TIMESERIES_COLUMNS},
            index=pd.DatetimeIndex([], tz="UTC", name="period"),
        )
    frame = df[["created_utc", "net_score", "weight", "engagement", "label"]].copy()
    frame["weighted_net"] = frame["net_score"] * frame["weight"]
    for label in LABELS:
        frame[label] = (frame["label"] == label).astype(int)
    resampled = frame.drop(columns="label").set_index("created_utc").sort_index().resample(freq)
    sums = resampled.sum()
    out = pd.DataFrame(index=sums.index)
    out["volume"] = resampled["net_score"].count().astype(int)
    for label in LABELS:
        out[label] = sums[label].astype(int)
    volume = out["volume"].where(out["volume"] > 0)
    weight = sums["weight"].where(sums["weight"] > 0)
    out["net_mean"] = sums["net_score"] / volume
    out["weighted_mean"] = sums["weighted_net"] / weight
    window = max(int(rolling), 1)
    rolling_volume = out["volume"].rolling(window, min_periods=1).sum()
    rolling_weight = sums["weight"].rolling(window, min_periods=1).sum()
    out["net_rolling"] = sums["net_score"].rolling(window, min_periods=1).sum() / (
        rolling_volume.where(rolling_volume > 0)
    )
    out["weighted_rolling"] = sums["weighted_net"].rolling(window, min_periods=1).sum() / (
        rolling_weight.where(rolling_weight > 0)
    )
    out["engagement"] = sums["engagement"]
    out.index.name = "period"
    return out[TIMESERIES_COLUMNS]


def label_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage share of each sentiment label (always all three labels)."""
    counts = df["label"].value_counts().reindex(list(LABELS), fill_value=0).astype(int)
    total = int(counts.sum())
    return pd.DataFrame(
        {
            "label": list(LABELS),
            "count": counts.to_numpy(),
            "share": counts.to_numpy() / total * 100 if total else np.zeros(len(LABELS)),
        }
    )


def source_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Per-source mentions, net/weighted index, label shares (%) and mean engagement."""
    columns = [
        "source",
        "mentions",
        "net_index",
        "weighted_index",
        "positive",
        "neutral",
        "negative",
        "avg_engagement",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)
    grouped = df.assign(weighted_net=df["net_score"] * df["weight"]).groupby("source")
    sums = grouped[["weighted_net", "weight"]].sum()
    shares = (
        pd.crosstab(df["source"], df["label"], normalize="index")
        .reindex(columns=list(LABELS), fill_value=0.0)
        .mul(100)
    )
    out = pd.DataFrame(
        {
            "mentions": grouped.size(),
            "net_index": grouped["net_score"].mean() * 100,
            "weighted_index": sums["weighted_net"] / sums["weight"] * 100,
            "avg_engagement": grouped["engagement"].mean(),
        }
    ).join(shares)
    out = out.sort_values("mentions", ascending=False).rename_axis("source").reset_index()
    return out[columns]


class Drivers(NamedTuple):
    """Top keyword drivers for positive and negative sentiment."""

    positive: pd.DataFrame
    negative: pd.DataFrame


def topic_exclusions(topic: str | None) -> set[str]:
    """Tokens of the topic plus simple singular/plural variants (excluded from drivers)."""
    excluded: set[str] = set()
    for token in tokenize(topic):
        excluded.update({token, f"{token}s", f"{token}es"})
        if len(token) > 3 and token.endswith("s"):
            excluded.add(token[:-1])
        if len(token) > 4 and token.endswith("es"):
            excluded.add(token[:-2])
        if len(token) > 4 and token.endswith("ies"):
            excluded.add(f"{token[:-3]}y")
        if len(token) > 3 and token.endswith("y"):
            excluded.add(f"{token[:-1]}ies")
    return excluded


def _publisher_phrases(publishers: Iterable[Any]) -> dict[str, list[tuple[str, ...]]]:
    """Publisher names as token tuples, indexed by first token (longest phrases first)."""
    phrases: set[tuple[str, ...]] = set()
    for name in publishers:
        if not isinstance(name, str) or not name.strip():
            continue
        tokens = tuple(tokenize(name.removeprefix("r/")))
        if tokens:
            phrases.add(tokens)
            if tokens[0] == "the" and len(tokens) > 1:
                phrases.add(tokens[1:])
    index: dict[str, list[tuple[str, ...]]] = {}
    for phrase in sorted(phrases, key=len, reverse=True):
        index.setdefault(phrase[0], []).append(phrase)
    return index


def _is_content(token: str | None) -> bool:
    return token is not None and token not in STOPWORDS and len(token) >= 2


def extract_terms(
    text: str,
    *,
    excluded_tokens: set[str] | frozenset[str] = frozenset(),
    excluded_phrases: Mapping[str, Sequence[tuple[str, ...]]] | None = None,
    max_n: int = 3,
) -> set[str]:
    """Distinct uni/bi/trigrams of ``text``.

    Uni- and bigrams contain no stopwords; trigrams may have a stopword in the middle
    ("bank of america"). Excluded tokens and phrases break n-grams instead of being skipped,
    so no artificial n-grams are created across them.
    """
    tokens: list[str | None] = list(tokenize(text))
    if excluded_phrases:
        i = 0
        while i < len(tokens):
            for phrase in excluded_phrases.get(tokens[i] or "", ()):
                if tuple(tokens[i : i + len(phrase)]) == phrase:
                    tokens[i : i + len(phrase)] = [None] * len(phrase)
                    i += len(phrase) - 1
                    break
            i += 1
    seq = [None if token is None or token in excluded_tokens else token for token in tokens]
    terms: set[str] = set()
    for i, token in enumerate(seq):
        if not _is_content(token):
            continue
        terms.add(token)  # type: ignore[arg-type]
        if max_n >= 2 and i + 1 < len(seq) and _is_content(seq[i + 1]):
            terms.add(f"{token} {seq[i + 1]}")
        if max_n >= 3 and i + 2 < len(seq) and seq[i + 1] is not None and _is_content(seq[i + 2]):
            terms.add(f"{token} {seq[i + 1]} {seq[i + 2]}")
    return terms


def _empty_drivers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "term": pd.Series(dtype=str),
            "z_score": pd.Series(dtype=float),
            "pos_docs": pd.Series(dtype=int),
            "neg_docs": pd.Series(dtype=int),
            "docs": pd.Series(dtype=int),
        }
    )


def _select_distinct(ranked: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Take the best ``top_n`` terms, skipping sub/super-phrases with identical doc counts."""
    chosen: list[dict[str, Any]] = []
    for row in ranked.to_dict("records"):
        padded = f" {row['term']} "
        redundant = any(
            (padded in f" {other['term']} " or f" {other['term']} " in padded)
            and row["pos_docs"] == other["pos_docs"]
            and row["neg_docs"] == other["neg_docs"]
            for other in chosen
        )
        if not redundant:
            chosen.append(row)
        if len(chosen) >= top_n:
            break
    if not chosen:
        return _empty_drivers()
    return pd.DataFrame(chosen)[DRIVER_COLUMNS].reset_index(drop=True)


def keyword_drivers(
    df: pd.DataFrame,
    topic: str | None = None,
    *,
    top_n: int = 10,
    min_df: int = 2,
    max_n: int = 3,
    prior_scale: float = 1.0,
) -> Drivers:
    """Terms that separate positive from negative posts.

    Uses the weighted log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi &
    Quinn, 2008, "Fightin' Words"). Counts are document frequencies; the prior is the term's
    document frequency over *all* posts (incl. neutral) times ``prior_scale``. Terms must
    appear in at least ``min_df`` posts; topic words and publisher names are excluded.
    The z-score is positive for positive drivers and negative for negative drivers.
    """
    if df.empty:
        return Drivers(_empty_drivers(), _empty_drivers())
    labels = df["label"].tolist()
    if "positive" not in labels or "negative" not in labels:
        return Drivers(_empty_drivers(), _empty_drivers())
    excluded_tokens = topic_exclusions(topic)
    phrases = _publisher_phrases(df["publisher"])
    all_docs: Counter[str] = Counter()
    pos_docs: Counter[str] = Counter()
    neg_docs: Counter[str] = Counter()
    for text, label in zip(df["text"], labels, strict=True):
        terms = extract_terms(
            text, excluded_tokens=excluded_tokens, excluded_phrases=phrases, max_n=max_n
        )
        all_docs.update(terms)
        if label == "positive":
            pos_docs.update(terms)
        elif label == "negative":
            neg_docs.update(terms)
    vocab = [term for term, count in all_docs.items() if count >= max(min_df, 1)]
    if not vocab:
        return Drivers(_empty_drivers(), _empty_drivers())
    table = pd.DataFrame(
        {
            "term": vocab,
            "docs": [all_docs[t] for t in vocab],
            "pos_docs": [pos_docs.get(t, 0) for t in vocab],
            "neg_docs": [neg_docs.get(t, 0) for t in vocab],
        }
    )
    y_pos = table["pos_docs"].to_numpy(dtype=float)
    y_neg = table["neg_docs"].to_numpy(dtype=float)
    alpha = prior_scale * table["docs"].to_numpy(dtype=float)
    alpha0, n_pos, n_neg = alpha.sum(), y_pos.sum(), y_neg.sum()
    tiny = 1e-9
    log_odds_pos = np.log((y_pos + alpha) / np.maximum(n_pos + alpha0 - y_pos - alpha, tiny))
    log_odds_neg = np.log((y_neg + alpha) / np.maximum(n_neg + alpha0 - y_neg - alpha, tiny))
    variance = 1.0 / (y_pos + alpha) + 1.0 / (y_neg + alpha)
    table["z_score"] = (log_odds_pos - log_odds_neg) / np.sqrt(variance)
    table["ngram"] = table["term"].str.count(" ") + 1
    positive = table[(table["z_score"] > 0) & (table["pos_docs"] > 0)].sort_values(
        ["z_score", "pos_docs", "ngram"], ascending=[False, False, False], kind="stable"
    )
    negative = table[(table["z_score"] < 0) & (table["neg_docs"] > 0)].sort_values(
        ["z_score", "neg_docs", "ngram"], ascending=[True, False, False], kind="stable"
    )
    return Drivers(_select_distinct(positive, top_n), _select_distinct(negative, top_n))


def top_impactful(df: pd.DataFrame, direction: str = "positive", n: int = 10) -> pd.DataFrame:
    """Most impactful posts by ``net_score x weight`` in the given direction."""
    if direction not in ("positive", "negative"):
        raise ValueError("direction must be 'positive' or 'negative'")
    if df.empty:
        return df.head(0)
    if direction == "positive":
        return df[df["net_score"] > 0].nlargest(n, "impact")
    return df[df["net_score"] < 0].nsmallest(n, "impact")


def search_posts(df: pd.DataFrame, query: str | None) -> pd.DataFrame:
    """Case-insensitive substring filter over post text, title and publisher."""
    needle = (query or "").strip()
    if not needle or df.empty:
        return df
    haystack = (
        df["title"].fillna("").astype(str)
        + " "
        + df["text"].fillna("").astype(str)
        + " "
        + df["publisher"].fillna("").astype(str)
    )
    return df[haystack.str.contains(needle, case=False, regex=False)]


def window_start(
    days: float | None, *, now: datetime | pd.Timestamp | None = None
) -> datetime | None:
    """Start of a "last N days" window (``None`` means all time)."""
    if days is None:
        return None
    return (_utc_timestamp(now) - timedelta(days=days)).to_pydatetime()


def export_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Columns for CSV export with ISO timestamps."""
    out = df.reindex(columns=EXPORT_COLUMNS).copy()
    if not out.empty:
        out["created_utc"] = out["created_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out
