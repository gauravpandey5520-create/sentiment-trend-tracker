from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from sentiment_tracker import collect
from sentiment_tracker.pipeline import RunReport, SourceReport
from sentiment_tracker.sentiment import VaderScorer
from sentiment_tracker.storage import Storage

TOPICS_TOML = """
topics = ["Electric vehicles", "AI regulation"]
sources = ["google_news", "hackernews"]
limit = 15
days = 3
model = "vader"
subreddits = ["technology"]
"""


@pytest.fixture
def topics_file(tmp_path: Path) -> Path:
    path = tmp_path / "topics.toml"
    path.write_text(TOPICS_TOML, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("value", "seconds"),
    [("90", 90), ("90s", 90), ("30m", 1800), ("6h", 21600), ("1.5h", 5400), ("1d", 86400)],
)
def test_parse_interval(value: str, seconds: float) -> None:
    assert collect.parse_interval(value) == seconds


@pytest.mark.parametrize("value", ["abc", "0h", "-1h", "6 hours", ""])
def test_parse_interval_rejects_bad_values(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        collect.parse_interval(value)


def test_parser_handles_repeatable_topics_and_options(tmp_path: Path) -> None:
    args = collect.build_parser().parse_args(
        [
            "--topic",
            "Electric vehicles",
            "-t",
            "AI regulation",
            "--sources",
            "google_news",
            "hackernews",
            "--limit",
            "60",
            "--days",
            "2",
            "--model",
            "vader",
            "--db",
            str(tmp_path / "x.db"),
            "--every",
            "6h",
        ]
    )
    assert args.topics == ["Electric vehicles", "AI regulation"]
    assert args.sources == ["google_news", "hackernews"]
    assert (args.limit, args.days, args.model, args.every) == (60, 2, "vader", 21600)
    assert args.db == tmp_path / "x.db"


@pytest.mark.parametrize(
    "argv",
    [["--sources", "twitter"], ["--limit", "0"], ["--days", "abc"], ["--every", "soon"]],
)
def test_parser_rejects_invalid_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        collect.build_parser().parse_args(argv)
    assert exc.value.code == 2


def test_resolve_settings_uses_config_defaults(topics_file: Path) -> None:
    parser = collect.build_parser()
    settings = collect.resolve_settings(parser.parse_args(["--config", str(topics_file)]), parser)
    assert settings["topics"] == ["Electric vehicles", "AI regulation"]
    assert settings["sources"] == ["google_news", "hackernews"]
    assert (settings["limit"], settings["days"], settings["model"]) == (15, 3, "vader")
    assert settings["subreddits"] == ["technology"]

    args = parser.parse_args(
        ["--config", str(topics_file), "--topic", " Solar  power ", "--limit", "5", "--comments"]
    )
    settings = collect.resolve_settings(args, parser)
    assert settings["topics"] == ["Solar power"]
    assert settings["limit"] == 5
    assert collect.source_options(settings)["hackernews"] == {"include_comments": True}


def test_resolve_settings_requires_topics(tmp_path: Path) -> None:
    parser = collect.build_parser()
    missing = parser.parse_args(["--config", str(tmp_path / "missing.toml")])
    with pytest.raises(SystemExit):
        collect.resolve_settings(missing, parser)
    empty = tmp_path / "empty.toml"
    empty.write_text("topics = []\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        collect.resolve_settings(parser.parse_args(["--config", str(empty)]), parser)
    bad = tmp_path / "bad.toml"
    bad.write_text('sources = ["myspace"]\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        collect.resolve_settings(parser.parse_args(["--config", str(bad), "-t", "x"]), parser)


def fake_report(topic: str, ok: bool = True) -> RunReport:
    report = RunReport(topic=topic, model="vader", started_at=datetime.now(UTC))
    report.sources["google_news"] = SourceReport("google_news", status="ok" if ok else "error")
    report.finished_at = report.started_at
    return report


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def run_pipeline(topic: str, sources: list[str], **kwargs: Any) -> RunReport:
        calls.append({"topic": topic, "sources": sources, **kwargs})
        return fake_report(topic, ok=topic != "broken")

    monkeypatch.setattr(collect, "run_pipeline", run_pipeline)
    monkeypatch.setattr(collect, "get_scorer", lambda spec: VaderScorer())
    return calls


def test_main_runs_each_topic_once(
    fake_run: list[dict[str, Any]], topics_file: Path, tmp_path: Path, capsys
) -> None:
    db = tmp_path / "out" / "collect.db"
    code = collect.main(
        ["--config", str(topics_file), "--db", str(db), "--sources", "hackernews", "--days", "2"]
    )
    assert code == 0
    assert [c["topic"] for c in fake_run] == ["Electric vehicles", "AI regulation"]
    first = fake_run[0]
    assert first["sources"] == ["hackernews"]
    assert (first["limit"], first["days"]) == (15, 2)
    assert first["source_options"]["reddit"]["subreddits"] == ["technology"]
    assert isinstance(first["storage"], Storage)
    assert db.exists()
    out = capsys.readouterr().out
    assert "Sentiment model: vader" in out
    assert "=== AI regulation ===" in out


def test_main_returns_error_when_all_sources_fail(
    fake_run: list[dict[str, Any]], topics_file: Path, tmp_path: Path
) -> None:
    code = collect.main(
        ["--config", str(topics_file), "--db", str(tmp_path / "x.db"), "-t", "broken"]
    )
    assert code == 1


def test_main_loop_mode_stops_on_ctrl_c(
    fake_run: list[dict[str, Any]], topics_file: Path, tmp_path: Path, monkeypatch, capsys
) -> None:
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(collect, "sleep", fake_sleep)
    code = collect.main(
        [
            "--config",
            str(topics_file),
            "--db",
            str(tmp_path / "x.db"),
            "-t",
            "EVs",
            "--every",
            "30m",
        ]
    )
    assert code == 0
    assert sleeps == [1800, 1800]
    assert len(fake_run) == 2
    assert "Stopped." in capsys.readouterr().out
