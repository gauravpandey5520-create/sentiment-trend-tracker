from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
import requests

from sentiment_tracker.config import REQUEST_TIMEOUT, USER_AGENT
from sentiment_tracker.models import SourceError, SourceNotConfiguredError
from sentiment_tracker.sources import SOURCES, get_source, google_news, hackernews, reddit

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)

RSS_FIXTURE = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/"><channel>
<generator>NFE/5.0</generator>
<title>"Electric vehicles when:7d" - Google News</title>
<link>https://news.google.com/search?q=Electric+vehicles+when:7d&amp;hl=en-US&amp;gl=US&amp;ceid=US:en</link>
<language>en-US</language>
<description>Google News</description>
<item>
  <title>EV sales hit record high as prices fall - Reuters</title>
  <link>https://news.google.com/rss/articles/CBMiAAA?oc=5</link>
  <guid isPermaLink="false">CBMiAAA</guid>
  <pubDate>Wed, 23 Dec 2026 10:00:00 GMT</pubDate>
  <description>&lt;a href="https://news.google.com/rss/articles/CBMiAAA?oc=5"
    target="_blank"&gt;EV sales hit record high as prices fall&lt;/a&gt;&amp;nbsp;&amp;nbsp;
    &lt;font color="#6f6f6f"&gt;Reuters&lt;/font&gt;</description>
  <source url="https://www.reuters.com">Reuters</source>
</item>
<item>
  <title>Charging networks &amp; grid upgrades - expand in Europe - The Verge</title>
  <link>https://news.google.com/rss/articles/CBMiBBB?oc=5</link>
  <guid isPermaLink="false">CBMiBBB</guid>
  <pubDate>Thu, 24 Dec 2026 06:30:00 GMT</pubDate>
  <source url="https://www.theverge.com">The Verge</source>
</item>
<item>
  <title>An old story about batteries - Old Times</title>
  <link>https://news.google.com/rss/articles/CBMiOLD?oc=5</link>
  <guid isPermaLink="false">CBMiOLD</guid>
  <pubDate>Mon, 23 Nov 2026 10:00:00 GMT</pubDate>
  <source url="https://old.example.com">Old Times</source>
</item>
<item>
  <title>Undated headline - Somewhere</title>
  <link>https://news.google.com/rss/articles/CBMiNODATE?oc=5</link>
  <guid isPermaLink="false">CBMiNODATE</guid>
</item>
</channel></rss>
"""

HN_STORY = {
    "_tags": ["story", "author_gehwartzen", "story_51015562"],
    "author": "gehwartzen",
    "created_at": "2026-12-22T23:18:06Z",
    "created_at_i": 1797981486,
    "num_comments": 18,
    "objectID": "51015562",
    "points": 45,
    "title": "US bans Chinese cars for 15 years despite global shift to electric vehicles",
    "url": "https://www.theguardian.com/business/2026/dec/22/us-bans-chinese-electric-cars",
}
HN_ASK = {
    "_tags": ["story", "author_alice", "story_1", "ask_hn"],
    "author": "alice",
    "created_at": "2026-12-23T08:00:00Z",
    "created_at_i": 1798012800,
    "num_comments": 3,
    "objectID": "1",
    "points": 7,
    "title": "Ask HN: Is an EV worth it in a cold climate?",
    "story_text": "I&#x27;m considering one.<p>Range &amp; winter <i>really</i> worry me.",
    "url": None,
}
HN_COMMENT = {
    "_tags": ["comment", "author_bruce511", "story_51018742"],
    "author": "bruce511",
    "comment_text": (
        "Yes, if you immerse electric cars in water you can have problems.<p>On the "
        'other hand ICE vehicles don&#x27;t <a href="https://example.com">fare better</a>.'
    ),
    "created_at": "2026-12-23T06:24:16Z",
    "created_at_i": 1798007056,
    "objectID": "51019150",
    "story_id": 51018742,
    "story_title": "Sorry, Americans: Canadians just got a shipment of Chinese EVs",
}


class FakeResponse:
    def __init__(self, *, content: bytes = b"", payload: Any = None, status: int = 200) -> None:
        self.content = content
        self._payload = payload
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Stands in for ``requests``: records calls and replays canned responses."""

    def __init__(self, *responses: FakeResponse | Exception) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


# --------------------------------------------------------------------------- Google News


def test_google_news_parse_feed_splits_publisher_and_filters_window() -> None:
    posts = google_news.parse_feed(RSS_FIXTURE.encode(), days=7, now=NOW)
    assert [p.title for p in posts] == [
        "EV sales hit record high as prices fall",
        "Charging networks & grid upgrades - expand in Europe",
    ]
    first = posts[0]
    assert first.uid == "google_news:CBMiAAA"
    assert first.source == "google_news"
    assert first.kind == "headline"
    assert first.publisher == "Reuters"
    assert first.body == ""
    assert first.url == "https://news.google.com/rss/articles/CBMiAAA?oc=5"
    assert first.created_utc == datetime(2026, 12, 23, 10, 0, tzinfo=UTC)
    assert posts[1].publisher == "The Verge"


def test_google_news_parse_feed_respects_limit_and_no_window() -> None:
    posts = google_news.parse_feed(RSS_FIXTURE, days=None, limit=3, now=NOW)
    assert len(posts) == 3  # the undated entry is always skipped
    assert posts[-1].title == "An old story about batteries"


def test_fetch_google_news_builds_request() -> None:
    session = FakeSession(FakeResponse(content=RSS_FIXTURE.encode()))
    posts = google_news.fetch_google_news(
        "  Electric   vehicles ", limit=1, days=7, session=session
    )
    assert len(posts) <= 1
    call = session.calls[0]
    assert call["url"] == google_news.SEARCH_URL
    assert call["params"] == {
        "q": "Electric vehicles when:7d",
        "hl": "en-US",
        "gl": "US",
        "ceid": "US:en",
    }
    assert call["headers"]["User-Agent"] == USER_AGENT
    assert call["timeout"] == REQUEST_TIMEOUT


@pytest.mark.parametrize(
    "response",
    [
        requests.ConnectionError("network down"),
        requests.Timeout("too slow"),
        FakeResponse(status=503),
        FakeResponse(content=b"\x00\x01 definitely not a feed <<<"),
    ],
)
def test_fetch_google_news_raises_source_error(response: Any) -> None:
    with pytest.raises(SourceError):
        google_news.fetch_google_news("ev", session=FakeSession(response))


def test_google_news_empty_feed_is_not_an_error() -> None:
    empty = b'<?xml version="1.0"?><rss version="2.0"><channel><title>x</title></channel></rss>'
    assert (
        google_news.fetch_google_news("ev", session=FakeSession(FakeResponse(content=empty))) == []
    )


def test_google_news_rejects_empty_topic() -> None:
    with pytest.raises(ValueError, match="topic"):
        google_news.build_query("   ")


# --------------------------------------------------------------------------- Hacker News


def test_hackernews_parse_story_and_comment() -> None:
    story = hackernews.parse_hit(HN_STORY)
    assert story is not None
    assert story.uid == "hackernews:51015562"
    assert story.kind == "story"
    assert story.score == 45
    assert story.num_comments == 18
    assert story.url == "https://news.ycombinator.com/item?id=51015562"
    assert story.created_utc == datetime.fromtimestamp(1797981486, tz=UTC)

    ask = hackernews.parse_hit(HN_ASK)
    assert ask is not None
    assert ask.body == "I'm considering one. Range & winter really worry me."

    comment = hackernews.parse_hit(HN_COMMENT)
    assert comment is not None
    assert comment.kind == "comment"
    assert comment.title == "Sorry, Americans: Canadians just got a shipment of Chinese EVs"
    assert comment.body.endswith("ICE vehicles don't fare better.")
    assert comment.num_comments is None
    assert hackernews.parse_hit({"title": "no id", "created_at_i": 1}) is None


def test_fetch_hackernews_pages_and_filters() -> None:
    page0 = {"hits": [HN_STORY, HN_ASK], "nbPages": 2, "page": 0}
    page1 = {"hits": [HN_COMMENT, {**HN_STORY, "objectID": "999"}], "nbPages": 2, "page": 1}
    session = FakeSession(FakeResponse(payload=page0), FakeResponse(payload=page1))
    posts = hackernews.fetch_hackernews(
        "electric vehicles", limit=3, days=7, include_comments=True, session=session, now=NOW
    )
    assert [p.uid for p in posts] == ["hackernews:51015562", "hackernews:1", "hackernews:51019150"]
    first, second = (call["params"] for call in session.calls)
    cutoff = int((NOW - timedelta(days=7)).timestamp())
    assert first["numericFilters"] == f"created_at_i>{cutoff}"
    assert first["tags"] == "(story,comment)"
    assert first["hitsPerPage"] == 3
    assert (first["page"], second["page"]) == (0, 1)
    assert session.calls[0]["headers"]["User-Agent"] == USER_AGENT
    assert session.calls[0]["timeout"] == REQUEST_TIMEOUT


def test_fetch_hackernews_defaults_to_stories_and_stops_on_last_page() -> None:
    session = FakeSession(FakeResponse(payload={"hits": [HN_STORY], "nbPages": 1}))
    posts = hackernews.fetch_hackernews("ev", limit=50, session=session)
    assert len(posts) == 1
    assert len(session.calls) == 1
    assert session.calls[0]["params"]["tags"] == "story"


@pytest.mark.parametrize(
    "response",
    [
        requests.ConnectionError("boom"),
        FakeResponse(status=500),
        FakeResponse(payload=ValueError("bad json")),
        FakeResponse(payload=["not", "a", "dict"]),
    ],
)
def test_fetch_hackernews_raises_source_error(response: Any) -> None:
    with pytest.raises(SourceError):
        hackernews.fetch_hackernews("ev", session=FakeSession(response))


# --------------------------------------------------------------------------- Reddit


class FakeForest:
    def __init__(self, comments: list[Any]) -> None:
        self._comments = comments
        self.replace_more_limit: int | None = None

    def replace_more(self, limit: int | None = None) -> list[Any]:
        self.replace_more_limit = limit
        return []

    def __iter__(self):
        return iter(self._comments)


def fake_comment(cid: str, body: str, *, hours_ago: float = 1, score: int = 5) -> Any:
    return SimpleNamespace(
        id=cid,
        body=body,
        permalink=f"/r/electricvehicles/comments/abc/slug/{cid}/",
        author=SimpleNamespace(name="commenter"),
        created_utc=(NOW - timedelta(hours=hours_ago)).timestamp(),
        score=score,
    )


def fake_submission(
    sid: str, title: str, *, score: int, hours_ago: float, comments: list[Any] | None = None
) -> Any:
    return SimpleNamespace(
        id=sid,
        title=title,
        selftext="Long **markdown** body with a [link](https://example.com).",
        permalink=f"/r/electricvehicles/comments/{sid}/slug/",
        author=None if sid == "zzz" else SimpleNamespace(name="alice"),
        subreddit=SimpleNamespace(display_name="electricvehicles"),
        created_utc=(NOW - timedelta(hours=hours_ago)).timestamp(),
        score=score,
        num_comments=len(comments or []),
        comments=FakeForest(comments or []),
        comment_sort=None,
    )


class FakeReddit:
    def __init__(self, submissions: list[Any], error: Exception | None = None) -> None:
        self.submissions = submissions
        self.error = error
        self.calls: list[tuple[str, Any]] = []

    def subreddit(self, name: str) -> Any:
        self.calls.append(("subreddit", name))

        def search(query: str, **kwargs: Any) -> Any:
            self.calls.append(("search", {"query": query, **kwargs}))
            if self.error:
                raise self.error
            return iter(self.submissions[: kwargs["limit"]])

        return SimpleNamespace(search=search)


def test_fetch_reddit_parses_submissions_and_top_comments() -> None:
    popular = fake_submission(
        "abc",
        "EV range anxiety is overblown",
        score=120,
        hours_ago=5,
        comments=[
            fake_comment("c1", "Totally agree, my EV is great."),
            fake_comment("c2", "[deleted]"),
            fake_comment("c3", "Charging is still a pain."),
        ],
    )
    quiet = fake_submission("zzz", "Thinking about an EV", score=2, hours_ago=2)
    too_old = fake_submission("old", "Ancient post", score=999, hours_ago=24 * 30)
    client = FakeReddit([popular, quiet, too_old])

    posts = reddit.fetch_reddit(
        "Electric vehicles",
        limit=10,
        days=7,
        subreddits="r/electricvehicles, technology",
        include_comments=True,
        comment_posts=1,
        client=client,
        now=NOW,
    )

    assert client.calls[0] == ("subreddit", "electricvehicles+technology")
    search = client.calls[1][1]
    assert search == {
        "query": "Electric vehicles",
        "sort": "new",
        "time_filter": "week",
        "limit": 10,
    }
    assert [p.uid for p in posts] == [
        "reddit:t3_abc",
        "reddit:t3_zzz",
        "reddit:t1_c1",
        "reddit:t1_c3",
    ]
    first = posts[0]
    assert first.kind == "post"
    assert first.body == "Long markdown body with a link."
    assert first.url == "https://www.reddit.com/r/electricvehicles/comments/abc/slug/"
    assert first.publisher == "r/electricvehicles"
    assert first.author == "alice"
    assert (first.score, first.num_comments) == (120, 3)
    assert posts[1].author is None
    assert posts[2].kind == "comment"
    assert posts[2].title == "EV range anxiety is overblown"
    assert popular.comment_sort == "top"
    assert popular.comments.replace_more_limit == 0


def test_fetch_reddit_without_credentials_is_not_configured() -> None:
    assert reddit.is_configured() is False
    assert SOURCES["reddit"].is_configured() is False
    with pytest.raises(SourceNotConfiguredError, match="REDDIT_CLIENT_ID"):
        reddit.fetch_reddit("ev")


def test_reddit_credentials_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDDIT_CLIENT_ID", "id")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "secret")
    assert reddit.is_configured() is False
    monkeypatch.setenv("REDDIT_USER_AGENT", "agent by u/me")
    assert reddit.get_credentials() == reddit.RedditCredentials("id", "secret", "agent by u/me")
    assert reddit.is_configured() is True


def test_fetch_reddit_wraps_api_errors() -> None:
    client = FakeReddit([], error=RuntimeError("received 401 HTTP response"))
    with pytest.raises(SourceError, match="401"):
        reddit.fetch_reddit("ev", client=client)


@pytest.mark.parametrize(
    ("days", "expected"),
    [(None, "all"), (1, "day"), (7, "week"), (30, "month"), (200, "year"), (400, "all")],
)
def test_reddit_time_filter(days: int | None, expected: str) -> None:
    assert reddit.time_filter_for(days) == expected


def test_normalize_subreddits() -> None:
    assert reddit.normalize_subreddits(" r/Python, /r/learnpython/ ,python+rust") == [
        "Python",
        "learnpython",
        "python",
        "rust",
    ]
    assert reddit.normalize_subreddits("") == ["all"]
    assert reddit.normalize_subreddits(None) == ["all"]


def test_source_registry() -> None:
    assert set(SOURCES) == {"google_news", "hackernews", "reddit"}
    assert get_source("hackernews").label == "Hacker News"
    with pytest.raises(KeyError, match="unknown source"):
        get_source("twitter")
