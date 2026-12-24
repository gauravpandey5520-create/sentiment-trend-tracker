"""Command-line collector for cron jobs, GitHub Actions or a local loop.

Examples::

    python -m sentiment_tracker.collect --topic "Electric vehicles" --limit 60
    python -m sentiment_tracker.collect                 # topics from config/topics.toml
    python -m sentiment_tracker.collect --every 6h      # repeat until Ctrl+C
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import re
import sys
import time
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sentiment_tracker.config import (
    SOURCE_NAMES,
    TOPICS_FILE,
    TopicsConfig,
    get_db_path,
    load_dotenv,
    load_topics_config,
)
from sentiment_tracker.pipeline import RunReport, run_pipeline
from sentiment_tracker.sentiment import get_scorer
from sentiment_tracker.storage import Storage

logger = logging.getLogger("sentiment_tracker.collect")

_INTERVAL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$", re.I)
_UNIT_SECONDS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
sleep = time.sleep  # indirection so tests can avoid real sleeping


def parse_interval(value: str) -> float:
    """Parse ``90``, ``90s``, ``30m``, ``6h`` or ``1d`` into seconds."""
    match = _INTERVAL_RE.match(str(value))
    if not match:
        raise argparse.ArgumentTypeError(f"invalid interval {value!r}; use e.g. 30m, 6h or 1d")
    seconds = float(match.group(1)) * _UNIT_SECONDS[match.group(2).lower()]
    if seconds <= 0:
        raise argparse.ArgumentTypeError("interval must be greater than zero")
    return seconds


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {value!r}") from None
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for ``python -m sentiment_tracker.collect``."""
    parser = argparse.ArgumentParser(
        prog="python -m sentiment_tracker.collect",
        description="Fetch, score and store posts for one or more topics.",
    )
    parser.add_argument(
        "-t",
        "--topic",
        dest="topics",
        action="append",
        metavar="TOPIC",
        help="topic to track (repeatable); defaults to the topics in config/topics.toml",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=SOURCE_NAMES,
        metavar="SOURCE",
        help=f"sources to query ({', '.join(SOURCE_NAMES)}); default from config",
    )
    parser.add_argument("--limit", type=_positive_int, help="max items per source")
    parser.add_argument("--days", type=_positive_int, help="lookback window in days")
    parser.add_argument(
        "--model", help="'auto' (transformer, VADER fallback), 'vader' or a Hugging Face model id"
    )
    parser.add_argument(
        "--db", type=Path, help="SQLite path (default: $SENTIMENT_DB_PATH or data/sentiment.db)"
    )
    parser.add_argument("--subreddits", nargs="+", metavar="NAME", help="subreddits for Reddit")
    parser.add_argument(
        "--comments", action="store_true", help="also collect comments (Hacker News, Reddit)"
    )
    parser.add_argument(
        "--every",
        type=parse_interval,
        metavar="INTERVAL",
        help="repeat every INTERVAL (e.g. 30m, 6h, 1d) until Ctrl+C",
    )
    parser.add_argument(
        "--config", type=Path, default=TOPICS_FILE, help="topics TOML file (default: %(default)s)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser


def resolve_settings(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Merge CLI arguments with the TOML defaults."""
    try:
        config = load_topics_config(args.config)
    except FileNotFoundError:
        if not args.topics:
            parser.error(f"config file not found: {args.config} (or pass --topic)")
        config = TopicsConfig()
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        parser.error(f"invalid config file {args.config}: {exc}")
    topics = list(dict.fromkeys(" ".join(t.split()) for t in (args.topics or config.topics)))
    topics = [t for t in topics if t]
    if not topics:
        parser.error("no topics: pass --topic or add topics to config/topics.toml")
    return {
        "topics": topics,
        "sources": list(dict.fromkeys(args.sources or config.sources)),
        "limit": args.limit or config.limit,
        "days": args.days or config.days,
        "model": args.model or config.model,
        "db": get_db_path(args.db),
        "subreddits": args.subreddits or config.subreddits,
        "comments": bool(args.comments),
    }


def source_options(settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-source keyword arguments derived from the settings."""
    return {
        "hackernews": {"include_comments": settings["comments"]},
        "reddit": {
            "subreddits": settings["subreddits"],
            "include_comments": settings["comments"],
        },
    }


def _configure_output(verbose: bool) -> None:
    # Never crash on characters the console code page can't encode (e.g. cp1252 pipes).
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Progress of our own pipeline is always shown; third-party chatter only with --verbose.
    logging.getLogger("sentiment_tracker").setLevel(logging.DEBUG if verbose else logging.INFO)


def run_once(settings: dict[str, Any], storage: Storage, scorer: Any) -> list[RunReport]:
    """Collect every configured topic once and print a report per topic."""
    reports = []
    for topic in settings["topics"]:
        print(f"\n=== {topic} ===", flush=True)
        report = run_pipeline(
            topic,
            settings["sources"],
            storage=storage,
            scorer=scorer,
            limit=settings["limit"],
            days=settings["days"],
            source_options=source_options(settings),
            progress=logger.info,
        )
        print(report.format_text(), flush=True)
        reports.append(report)
    return reports


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_output(args.verbose)
    load_dotenv()
    settings = resolve_settings(args, parser)
    print(
        f"Topics: {', '.join(settings['topics'])} | sources: {', '.join(settings['sources'])} | "
        f"limit {settings['limit']} | {settings['days']} days | db {settings['db']}",
        flush=True,
    )
    scorer = get_scorer(settings["model"])
    print(f"Sentiment model: {scorer.name}", flush=True)
    fallback_reason = getattr(scorer, "fallback_reason", None)
    if fallback_reason:
        print(f"WARNING: {fallback_reason}", flush=True)
    try:
        with Storage(settings["db"]) as storage:
            while True:
                try:
                    reports = run_once(settings, storage, scorer)
                except Exception:
                    if args.every is None:
                        raise
                    logger.exception("Collection run failed; retrying at the next interval")
                    reports = []
                failed = [r.topic for r in reports if not r.ok]
                if args.every is None:
                    if failed:
                        print(f"\nAll sources failed for: {', '.join(failed)}", flush=True)
                        return 1
                    return 0
                next_run = datetime.now(UTC) + timedelta(seconds=args.every)
                print(
                    f"\nNext run at {next_run:%Y-%m-%d %H:%M} UTC - press Ctrl+C to stop.",
                    flush=True,
                )
                sleep(args.every)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
        return 0 if args.every is not None else 130


if __name__ == "__main__":
    raise SystemExit(main())
