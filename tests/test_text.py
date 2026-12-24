from __future__ import annotations

from datetime import UTC, datetime

from sentiment_tracker.models import Post
from sentiment_tracker.text import (
    clean_text,
    dedupe_posts,
    normalize_title,
    normalize_url,
    post_text,
    split_headline,
    tokenize,
)


def test_clean_text_strips_html_and_unescapes_entities() -> None:
    raw = "<p>Hello &amp; <b>world</b></p><p>It&#x27;s a&nbsp;test</p><!-- hidden -->"
    assert clean_text(raw) == "Hello & world It's a test"


def test_clean_text_removes_urls_markdown_and_extra_whitespace() -> None:
    raw = (
        "# Big news\n> quoted line\n- first item\n1. second item\n"
        "**Bold** and ~~gone~~ `code` [the link](https://example.com/a) "
        "![chart](https://img.example.com/c.png) see https://example.com/x?y=1 and www.test.org\n\n"
        "end\u200b   here"
    )
    assert clean_text(raw) == (
        "Big news quoted line first item second item Bold and gone code the link chart "
        "see and end here"
    )


def test_clean_text_handles_empty_and_removed_content() -> None:
    assert clean_text(None) == ""
    assert clean_text("") == ""
    assert clean_text("[deleted]") == ""
    assert clean_text("  [removed] ") == ""


def test_clean_text_keeps_comparisons_that_look_like_tags() -> None:
    assert clean_text("prices x < y and z > w") == "prices x < y and z > w"


def test_split_headline() -> None:
    assert split_headline("EV sales hit a record - Reuters") == ("EV sales hit a record", "Reuters")
    assert split_headline("Ford - GM rivalry heats up - The Verge", "The Verge") == (
        "Ford - GM rivalry heats up",
        "The Verge",
    )
    assert split_headline("Charging push | Fox Business", "Fox Business") == (
        "Charging push",
        "Fox Business",
    )
    assert split_headline("No publisher here") == ("No publisher here", None)


def test_normalize_title_and_url() -> None:
    assert normalize_title("  EV Sales: Hit a RECORD!!  ") == "ev sales hit a record"
    assert (
        normalize_url("http://www.Example.com/path/?utm_source=x&b=2&a=1#frag")
        == "https://example.com/path?a=1&b=2"
    )
    assert normalize_url("https://news.ycombinator.com/item?id=1") != normalize_url(
        "https://news.ycombinator.com/item?id=2"
    )
    assert normalize_url(None) is None


def _post(uid: str, title: str, url: str | None = None, kind: str = "story") -> Post:
    return Post(
        uid=uid,
        source=uid.split(":")[0],
        kind=kind,
        title=title,
        url=url,
        created_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_dedupe_by_uid_url_and_normalized_title() -> None:
    posts = [
        _post("hackernews:1", "Battery breakthrough announced", "https://a.com/x"),
        _post("hackernews:1", "Different title, same uid", "https://b.com/y"),
        _post("hackernews:2", "Another title entirely", "http://www.a.com/x/?utm_medium=rss"),
        _post("google_news:9", "BATTERY breakthrough announced!", "https://c.com/z"),
        _post("google_news:10", "Fresh unrelated headline", "https://d.com/w"),
    ]
    assert [p.uid for p in dedupe_posts(posts)] == ["hackernews:1", "google_news:10"]


def test_dedupe_keeps_comments_and_short_titles() -> None:
    posts = [
        _post("hackernews:1", "Same thread title for comments", kind="comment"),
        _post("hackernews:2", "Same thread title for comments", kind="comment"),
        _post("reddit:3", "Short"),
        _post("reddit:4", "short"),
    ]
    assert len(dedupe_posts(posts)) == 4


def test_post_text_uses_body_for_comments_and_title_plus_body_otherwise() -> None:
    assert post_text("comment", "Thread title", "I disagree.") == "I disagree."
    assert post_text("story", "Ask HN: Is it worth it?", "Details here") == (
        "Ask HN: Is it worth it? Details here"
    )
    assert post_text("post", "Title", "Body") == "Title. Body"
    assert post_text("headline", "Only a title", "") == "Only a title"
    assert len(post_text("post", "T", "x" * 5000, max_chars=100)) == 100


def test_tokenize() -> None:
    assert tokenize("EV's self-driving AI, U.S. 2024 rally!") == [
        "ev",
        "self-driving",
        "ai",
        "rally",
    ]
    assert tokenize(None) == []
