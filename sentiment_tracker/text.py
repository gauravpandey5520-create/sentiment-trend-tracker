"""Text cleaning, normalisation, tokenisation and batch de-duplication."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sentiment_tracker.models import Post

# Block-level tags become line breaks so markdown line prefixes can still be detected.
_BLOCK_TAG_RE = re.compile(r"<\s*/?\s*(?:br|p|div|li|ul|ol|tr|h[1-6]|blockquote|pre)\b[^>]*>", re.I)
_TAG_RE = re.compile(r"</?[a-zA-Z][^<>]*>")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
_MD_LINE_PREFIX_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+|>+[ \t]?|[-*+][ \t]+|\d{1,2}[.)][ \t]+)", re.M
)
_MD_EMPHASIS_RE = re.compile(r"\*{1,3}|_{2,3}|~~|`+")
_ZERO_WIDTH_RE = re.compile("[\u200b-\u200f\u2060\ufeff]")
_SMART_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
_WS_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s]")
_TOKEN_RE = re.compile(r"[^\W\d_](?:[\w'-]*[^\W_])?")

REMOVED_MARKERS = frozenset({"[deleted]", "[removed]", "deleted", "removed"})
TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src", "cmpid"})
MIN_TITLE_KEY_LENGTH = 12

STOPWORDS: frozenset[str] = frozenset(
    """
    a about above according across actually after again against ago ahead all almost along
    already also although always am among an and another any anyone anything are aren't around
    as at away back be became because become been before being below between both but by can
    can't cannot could couldn't did didn't do does doesn't doing don't done down during each
    either else enough even ever every everyone everything few first for from further get gets
    getting go goes going gone got had hadn't has hasn't have haven't having he he'd he'll he's
    her here here's hers herself him himself his how how's however i i'd i'll i'm i've if in
    into is isn't it it's its itself just let let's like likely made make makes many may maybe
    me might more most much must mustn't my myself near need needs neither never next no nor not
    nothing now of off often on once one only onto or other others otherwise our ours ourselves
    out over own per perhaps put quite rather really said same say says see seem seems several
    shall shan't she she'd she'll she's should shouldn't since so some someone something soon
    still such take than that that's the their theirs them themselves then there there's these
    they they'd they'll they're they've thing things this those though through thus to too
    toward towards under until up upon us use used using very via want was wasn't way we we'd
    we'll we're we've well were weren't what what's whatever when when's where where's whether
    which while who who's whom whose why why's will with within without won't would wouldn't
    yet you you'd you'll you're you've your yours yourself yourselves
    dont doesnt didnt cant wont isnt arent wasnt werent im ive youre theyre thats theres whats
    lets hes shes weve youve theyve wouldnt couldnt shouldnt
    amp quot nbsp http https www com html href
    new news report reports reported update updates today yesterday tomorrow week weeks month
    months year years day days time times live latest breaking watch video videos photo photos
    read article articles story stories post posts comment comments thread edit edited deleted
    removed source sources link links hn ask tell show reddit subreddit lol yeah yes ok okay etc
    via mr mrs ms dr vs
    """.split()  # noqa: SIM905 - a word block is easier to maintain than a long list literal
)


def clean_text(raw: str | None) -> str:
    """Strip HTML/markdown/URLs from ``raw``, unescape entities and collapse whitespace."""
    if not raw:
        return ""
    text = _COMMENT_RE.sub(" ", str(raw))
    text = _BLOCK_TAG_RE.sub("\n", text)
    text = _TAG_RE.sub("", text)
    text = html.unescape(text)
    text = _ZERO_WIDTH_RE.sub("", text).translate(_SMART_QUOTES).replace("\xa0", " ")
    if text.strip().lower() in REMOVED_MARKERS:
        return ""
    text = _MD_IMAGE_RE.sub(r"\1", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub(" ", text)
    text = _MD_LINE_PREFIX_RE.sub("", text)
    text = _MD_EMPHASIS_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()


def split_headline(title: str, publisher: str | None = None) -> tuple[str, str | None]:
    """Split a Google-News style ``"Headline - Publisher"`` title into its two parts."""
    title = title.strip()
    publisher = publisher.strip() if publisher else None
    if publisher:
        for separator in (" - ", " | "):
            suffix = f"{separator}{publisher}"
            if title.lower().endswith(suffix.lower()) and len(title) > len(suffix):
                return title[: -len(suffix)].strip(), publisher
    head, sep, tail = title.rpartition(" - ")
    if sep and head.strip() and tail.strip() and len(tail) <= 80:
        return head.strip(), publisher or tail.strip()
    return title, publisher


def normalize_title(title: str | None) -> str:
    """Lower-case, punctuation-free, whitespace-collapsed title used for de-duplication."""
    if not title:
        return ""
    return _WS_RE.sub(" ", _NON_WORD_RE.sub(" ", title.casefold())).strip()


def normalize_url(url: str | None) -> str | None:
    """Canonical URL for de-duplication: lower-case host, no ``www.``/fragment/tracking params."""
    if not url or not url.strip():
        return None
    parts = urlsplit(url.strip())
    if not parts.scheme or not parts.netloc:
        return url.strip().lower()
    host = parts.netloc.lower().removeprefix("www.")
    scheme = "https" if parts.scheme.lower() in ("http", "https") else parts.scheme.lower()
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in TRACKING_PARAMS
    ]
    return urlunsplit((scheme, host, parts.path.rstrip("/"), urlencode(sorted(query)), ""))


def dedupe_posts(posts: Iterable[Post]) -> list[Post]:
    """Drop repeats within a batch by uid, normalised URL and normalised title (first wins).

    Comments are only matched by uid/URL: many comments legitimately share a thread title.
    """
    seen_uids: set[str] = set()
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[Post] = []
    for post in posts:
        url_key = normalize_url(post.url)
        title_key = normalize_title(post.title) if post.kind != "comment" else ""
        if len(title_key) < MIN_TITLE_KEY_LENGTH:
            title_key = ""
        if (
            post.uid in seen_uids
            or (url_key and url_key in seen_urls)
            or (title_key and title_key in seen_titles)
        ):
            continue
        seen_uids.add(post.uid)
        if url_key:
            seen_urls.add(url_key)
        if title_key:
            seen_titles.add(title_key)
        unique.append(post)
    return unique


def post_text(kind: str, title: str | None, body: str | None, max_chars: int = 2000) -> str:
    """Text that represents a post for scoring and keyword analysis.

    Comments use their body only (their title is the parent thread's); other kinds use
    ``title + body``.
    """
    title = (title or "").strip()
    body = (body or "").strip()
    if kind == "comment":
        text = body
    elif body and body != title:
        joiner = " " if not title or title[-1] in ".!?:;" else ". "
        text = f"{title}{joiner}{body}" if title else body
    else:
        text = title
    return text[:max_chars].strip()


def tokenize(text: str | None) -> list[str]:
    """Lower-case word tokens (letters first; keeps inner hyphens/apostrophes, drops ``'s``)."""
    if not text:
        return []
    tokens = []
    for token in _TOKEN_RE.findall(text.casefold().translate(_SMART_QUOTES)):
        if token.endswith("'s"):
            token = token[:-2]
        if len(token) >= 2:
            tokens.append(token)
    return tokens
