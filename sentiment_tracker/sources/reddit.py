"""Reddit search via PRAW (optional - requires API credentials, read-only access)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sentiment_tracker.config import get_setting
from sentiment_tracker.models import Post, SourceError, SourceNotConfiguredError, make_uid
from sentiment_tracker.text import clean_text

SOURCE = "reddit"
CREDENTIAL_VARS: tuple[str, ...] = ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT")
NOT_CONFIGURED_MESSAGE = (
    "Reddit is not configured: set REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET and REDDIT_USER_AGENT "
    "as environment variables or in .streamlit/secrets.toml."
)
REQUEST_TIMEOUT_SECONDS = 20
BASE_URL = "https://www.reddit.com"


@dataclass(frozen=True)
class RedditCredentials:
    """Script-app credentials for the Reddit API."""

    client_id: str
    client_secret: str
    user_agent: str


def get_credentials() -> RedditCredentials | None:
    """Read credentials from env vars (or ``st.secrets``); ``None`` if any is missing."""
    values = [get_setting(name) for name in CREDENTIAL_VARS]
    if not all(values):
        return None
    client_id, client_secret, user_agent = (str(v) for v in values)
    return RedditCredentials(client_id, client_secret, user_agent)


def is_configured() -> bool:
    """True when all three Reddit credentials are available."""
    return get_credentials() is not None


def normalize_subreddits(value: str | Iterable[str] | None) -> list[str]:
    """Accept ``"r/python, technology"`` or a list and return clean subreddit names."""
    if value is None:
        return ["all"]
    items = value.replace("+", ",").split(",") if isinstance(value, str) else list(value)
    names = []
    for item in items:
        name = str(item).strip().removeprefix("/").removeprefix("r/").strip("/ ")
        if name and name not in names:
            names.append(name)
    return names or ["all"]


def time_filter_for(days: int | None) -> str:
    """Smallest Reddit ``time_filter`` window that covers ``days``."""
    if not days or days <= 0:
        return "all"
    if days <= 1:
        return "day"
    if days <= 7:
        return "week"
    if days <= 31:
        return "month"
    return "year" if days <= 365 else "all"


def create_client(credentials: RedditCredentials) -> Any:
    """Create a read-only ``praw.Reddit`` client (PRAW is imported lazily)."""
    try:
        import praw
    except ImportError as exc:  # pragma: no cover - praw is in requirements
        raise SourceNotConfiguredError("Reddit support needs the 'praw' package.") from exc
    client = praw.Reddit(
        client_id=credentials.client_id,
        client_secret=credentials.client_secret,
        user_agent=credentials.user_agent,
        check_for_async=False,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    client.read_only = True
    return client


def _author_name(author: Any) -> str | None:
    if author is None:
        return None
    return getattr(author, "name", None) or str(author)


def _created(thing: Any) -> datetime:
    return datetime.fromtimestamp(float(thing.created_utc), tz=UTC)


def parse_submission(submission: Any) -> Post:
    """Convert a PRAW ``Submission`` into a :class:`Post`."""
    subreddit = getattr(getattr(submission, "subreddit", None), "display_name", None)
    return Post(
        uid=make_uid(SOURCE, f"t3_{submission.id}"),
        source=SOURCE,
        kind="post",
        title=clean_text(submission.title),
        body=clean_text(getattr(submission, "selftext", "")),
        url=f"{BASE_URL}{submission.permalink}",
        author=_author_name(getattr(submission, "author", None)),
        publisher=f"r/{subreddit}" if subreddit else None,
        created_utc=_created(submission),
        score=int(getattr(submission, "score", 0) or 0),
        num_comments=int(getattr(submission, "num_comments", 0) or 0),
    )


def parse_comment(comment: Any, submission: Any) -> Post | None:
    """Convert a PRAW top-level ``Comment`` into a :class:`Post` (``None`` if deleted/empty)."""
    body = clean_text(getattr(comment, "body", ""))
    if not body:
        return None
    subreddit = getattr(getattr(submission, "subreddit", None), "display_name", None)
    return Post(
        uid=make_uid(SOURCE, f"t1_{comment.id}"),
        source=SOURCE,
        kind="comment",
        title=clean_text(submission.title),
        body=body,
        url=f"{BASE_URL}{comment.permalink}",
        author=_author_name(getattr(comment, "author", None)),
        publisher=f"r/{subreddit}" if subreddit else None,
        created_utc=_created(comment),
        score=int(getattr(comment, "score", 0) or 0),
        num_comments=None,
    )


def _top_level_comments(submission: Any, max_comments: int) -> list[Any]:
    submission.comment_sort = "top"
    forest = submission.comments
    forest.replace_more(limit=0)
    comments = []
    for comment in forest:
        comments.append(comment)
        if len(comments) >= max_comments:
            break
    return comments


def fetch_reddit(
    topic: str,
    limit: int = 50,
    days: int = 7,
    *,
    subreddits: str | Iterable[str] | None = ("all",),
    include_comments: bool = False,
    comment_posts: int = 5,
    comments_per_post: int = 10,
    client: Any | None = None,
    now: datetime | None = None,
) -> list[Post]:
    """Search submissions about ``topic`` in ``subreddits`` (newest first, read-only).

    With ``include_comments`` the top-level comments of the ``comment_posts`` highest-scoring
    submissions are added too. Raises :class:`SourceNotConfiguredError` without credentials and
    :class:`SourceError` on API failures.
    """
    query = " ".join(topic.split())
    if not query:
        raise ValueError("topic must not be empty")
    if client is None:
        credentials = get_credentials()
        if credentials is None:
            raise SourceNotConfiguredError(NOT_CONFIGURED_MESSAGE)
        client = create_client(credentials)
    cutoff = (now or datetime.now(UTC)) - timedelta(days=days) if days and days > 0 else None
    subreddit_expr = "+".join(normalize_subreddits(subreddits))
    try:
        submissions = list(
            client.subreddit(subreddit_expr).search(
                query, sort="new", time_filter=time_filter_for(days), limit=limit
            )
        )
        submissions = [s for s in submissions if cutoff is None or _created(s) >= cutoff]
        posts = [parse_submission(s) for s in submissions]
        if include_comments and comment_posts > 0:
            ranked = sorted(submissions, key=lambda s: getattr(s, "score", 0) or 0, reverse=True)
            for submission in ranked[:comment_posts]:
                for comment in _top_level_comments(submission, comments_per_post):
                    post = parse_comment(comment, submission)
                    if post is not None and (cutoff is None or post.created_utc >= cutoff):
                        posts.append(post)
    except SourceError:
        raise
    except Exception as exc:  # praw/prawcore raise many exception types (401, 403, timeouts, ...)
        raise SourceError(f"Reddit request failed: {type(exc).__name__}: {exc}") from exc
    return posts
