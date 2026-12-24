# 📈 Live Sentiment & Trend Tracker

**Type a topic, pull fresh headlines and discussions from Google News, Hacker News and Reddit, score them with a Hugging Face transformer, and watch how public sentiment moves over time — in a Streamlit dashboard backed by a growing SQLite history.**

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-dashboard-ff4b4b)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97-transformers-yellow)
![Tests](https://img.shields.io/badge/tests-pytest-green)
![Lint](https://img.shields.io/badge/lint-ruff-purple)

## Screenshots

![Dashboard: KPIs and the sentiment trend for "AI regulation"](docs/screenshots/dashboard.png)

![Sentiment mix, per-source breakdown and keyword drivers](docs/screenshots/drivers.png)

## Features

- **Any topic, several sources** – Google News RSS search (no key), Hacker News via the Algolia API (stories, optionally comments, with points and comment counts) and Reddit via PRAW (optional, read-only, with top-level comments).
- **Robust ingestion** – timeouts, a descriptive User-Agent and a clear `SourceError` for every fetcher, so one failing source never breaks the others; HTML/markdown/URL cleaning and de-duplication by id, URL and normalised title.
- **Transformer sentiment** – `cardiffnlp/twitter-roberta-base-sentiment-latest` by default, `ProsusAI/finbert` for financial news, or lightweight **VADER** (automatic fallback when no model can be loaded).
- **History, not snapshots** – posts, topic membership and per-model scores live in SQLite; repeated runs refresh engagement and only score what is new, building a timeline.
- **Analytics that explain** – net sentiment index, label mix, 24h change, hourly / 6-hourly / daily trends with rolling and engagement-weighted lines, per-source breakdown, and **keyword drivers** ranked by weighted log-odds (Monroe et al., 2008).
- **Interactive dashboard** – KPI cards with sparklines, a dual-axis trend chart, positive vs negative driver charts, filterable tables of the most impactful posts with clickable links, the full feed and a CSV export.
- **Automation** – `python -m sentiment_tracker.collect` CLI with a built-in `--every 6h` loop, plus a GitHub Actions template that collects every 6 hours.
- **Tested** – 110+ fast offline tests (fixtures for every source, fake HF pipeline, Streamlit `AppTest`), `ruff` clean.

## How it works

```mermaid
flowchart LR
    subgraph Sources
        GN["Google News RSS"]
        HN["Hacker News<br/>(Algolia API)"]
        RD["Reddit API<br/>(PRAW, optional)"]
    end
    UI["Streamlit dashboard<br/>app.py"] -- "Fetch & analyze" --> P
    CLI["collect CLI<br/>--every 6h / cron / GitHub Actions"] --> P
    GN & HN & RD --> P["Pipeline<br/>collect → clean → dedupe"]
    P -- "upsert posts + topic links" --> DB[("SQLite<br/>posts · topics · post_topics · sentiment")]
    DB -- "posts without a score<br/>for the active model" --> S["Scorer<br/>transformers / VADER"]
    S -- "label + probabilities" --> DB
    DB --> AN["Analytics (pandas)<br/>KPIs · time series · drivers"]
    AN --> CH["Plotly charts"] --> UI
```

1. **Collect** – each enabled source returns `Post` objects (`uid = "<source>:<id>"`, kind, title, body, url, author, publisher, UTC timestamp, score, comment count).
2. **Clean & dedupe** – HTML is stripped and unescaped, URLs and markdown removed, whitespace collapsed; duplicates within the batch are dropped by uid, normalised URL and normalised title.
3. **Store** – new posts are inserted, known posts get their engagement refreshed, and every post is linked to the topic (one post can belong to several topics).
4. **Score** – only posts that have no score for the active model are sent to the model, in batches (`truncation=True, max_length=512`).
5. **Analyse & display** – the dashboard reads a topic's scored posts for the chosen model and time range and computes everything with pure pandas functions.

### The numbers behind the dashboard

| Metric | Definition |
| --- | --- |
| **Net score** (per post) | `P(positive) − P(negative)` from the model's full label distribution, in **[−1, 1]**. The label is the most likely class. VADER uses its compound score (±0.05 neutral band). |
| **Net sentiment index** | `100 × mean(net score)`, from −100 (everything negative) to +100 (everything positive). |
| **Engagement weight** | `w = 1 + ln(1 + max(score, 0) + max(comments, 0))`. A headline without engagement data has `w = 1`; an HN story with 100 points and 50 comments has `w ≈ 6`. The log keeps one viral post from drowning out everything else. |
| **Engagement-weighted sentiment** | `Σ w·net / Σ w` – what the *popular* conversation feels like. |
| **Trend lines** | Posts are resampled into hourly / 6-hourly / daily buckets. Rolling lines are ratio-of-sums over the last *N* buckets (`Σ net / #posts`), so busy periods count more than near-empty ones. |
| **24h change** | Mean net score of the last 24 h minus the previous 24 h (index points); shown only when both windows have at least 3 posts. |
| **Keyword drivers** | Uni-, bi- and trigrams from the cleaned text (built-in stopword list, topic words and publisher names excluded, minimum document frequency 2) ranked by the **weighted log-odds ratio with an informative Dirichlet prior** (Monroe, Colaresi & Quinn, 2008) between positive and negative posts. Bars show the z-score magnitude. |
| **Impact** | `net × w` – used to rank the most impactful positive and negative posts. |

## Quickstart

Requires Python 3.11+ (developed on 3.12). The first transformer run downloads the model (~500 MB) into the Hugging Face cache.

**Windows (PowerShell)**

```powershell
git clone https://github.com/gauravpandey5520-create/sentiment-trend-tracker.git
cd sentiment-trend-tracker
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: small CPU-only build
pip install -r requirements.txt -r requirements-dev.txt
streamlit run app.py
```

**macOS / Linux**

```bash
git clone https://github.com/gauravpandey5520-create/sentiment-trend-tracker.git
cd sentiment-trend-tracker
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional on Linux
pip install -r requirements.txt -r requirements-dev.txt
streamlit run app.py
```

Open <http://localhost:8501>, type a topic such as *Electric vehicles*, keep Google News and Hacker News selected and click **🚀 Fetch & analyze**.

> **No GPU or no room for PyTorch?** `pip install -r requirements-lite.txt` installs everything except `torch`/`transformers`; choose **Lightweight - VADER** in the sidebar (or `--model vader` in the CLI).

## Configuration

Settings come from environment variables, an optional `.env` file in the project root (copy `.env.example`) or `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`). Real environment variables always win; `.env` and `secrets.toml` are git-ignored.

| Setting | Purpose | Default |
| --- | --- | --- |
| `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT` | Enables the Reddit source (create a *script* app at <https://www.reddit.com/prefs/apps>). Without them Reddit is shown as disabled in the app and reported as *skipped* by the CLI. | unset |
| `SENTIMENT_DB_PATH` | SQLite file (parent folders are created automatically). | `data/sentiment.db` |
| `HF_HOME` / `HF_TOKEN` | Hugging Face cache location / token (only for gated models). | HF defaults |

**Models**

| Preset | Model id | Best for |
| --- | --- | --- |
| Social media - Twitter-RoBERTa *(default)* | `cardiffnlp/twitter-roberta-base-sentiment-latest` | short, informal text: headlines, HN, Reddit |
| Financial news - FinBERT | `ProsusAI/finbert` | markets, earnings and company news |
| Lightweight - VADER | `vader` | no download, very fast, lexicon-based |

Scores are stored per model, so you can compare models on the same posts: switch the model and click *Fetch & analyze* again – existing posts of the topic are scored with the new model too. The CLI accepts `--model auto` (transformer, VADER fallback with a warning), `--model vader` or any Hugging Face `text-classification` model id whose labels are positive/neutral/negative-like or `LABEL_0..2`.

## Command-line collector & scheduling

```text
python -m sentiment_tracker.collect --topic "Electric vehicles" --sources google_news hackernews --limit 60
python -m sentiment_tracker.collect                     # topics/defaults from config/topics.toml
python -m sentiment_tracker.collect -t "AI regulation" -t "Remote work" --days 2 --model vader
python -m sentiment_tracker.collect --every 6h          # simple local scheduler, Ctrl+C to stop
```

| Option | Meaning |
| --- | --- |
| `-t, --topic` | Topic to track; repeatable. Defaults to `topics` in `config/topics.toml`. |
| `--sources` | Any of `google_news hackernews reddit`. |
| `--limit` / `--days` | Max items per source / lookback window. |
| `--model` | `auto`, `vader` or a Hugging Face model id. |
| `--db` | SQLite path (overrides `SENTIMENT_DB_PATH`). |
| `--subreddits`, `--comments` | Reddit subreddits; also collect HN/Reddit comments. |
| `--every` | Repeat every interval (`30m`, `6h`, `1d`). |

The exit code is `1` when every source failed for a topic, so schedulers can alert on it.

**Other schedulers** – cron: `17 */6 * * * cd /path/to/sentiment-trend-tracker && .venv/bin/python -m sentiment_tracker.collect >> collect.log 2>&1`. On Windows, point Task Scheduler at `.venv\Scripts\python.exe` with arguments `-m sentiment_tracker.collect` and *Start in* set to the project folder.

**GitHub Actions (every 6 hours)** – a ready-made workflow lives in [`ops/github-actions/collect.yml`](ops/github-actions/collect.yml). It is kept outside `.github/workflows/` on purpose (pushing workflow files requires a token with the `workflow` scope). To enable it:

1. On GitHub open the repository → **Add file → Create new file**, name it `.github/workflows/collect.yml` and paste the contents of `ops/github-actions/collect.yml`; commit.
2. **Settings → Actions → General → Workflow permissions** → *Read and write permissions* (the job commits the updated database).
3. Optional: add `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT` under **Settings → Secrets and variables → Actions**.
4. Trigger it once from the **Actions** tab (*Run workflow*) to check it.

The job installs CPU-only PyTorch, caches the Hugging Face model between runs, collects the topics from `config/topics.toml` for the last 2 days and commits `data/sentiment.db` – each run extends the timeline.

## Project structure

```text
sentiment-trend-tracker/
├── app.py                      # Streamlit dashboard
├── sentiment_tracker/
│   ├── config.py               # paths, presets, defaults, env/secrets lookup, .env loader
│   ├── models.py               # Post, SentimentResult, SourceError
│   ├── text.py                 # cleaning, normalisation, tokenising, de-duplication
│   ├── sources/
│   │   ├── __init__.py         # source registry
│   │   ├── google_news.py      # Google News RSS search
│   │   ├── hackernews.py       # Hacker News Algolia search
│   │   └── reddit.py           # Reddit via PRAW (optional)
│   ├── sentiment.py            # Scorer interface, TransformerScorer, VaderScorer, get_scorer
│   ├── storage.py              # SQLite schema and queries
│   ├── pipeline.py             # collect → clean → dedupe → upsert → score → report
│   ├── analytics.py            # KPIs, time series, breakdowns, keyword drivers (pandas)
│   ├── charts.py               # Plotly figures
│   └── collect.py              # CLI: python -m sentiment_tracker.collect
├── config/topics.toml          # default topics for the collector
├── ops/github-actions/collect.yml   # scheduled-collection workflow template
├── tests/                      # pytest suite (offline by default)
├── .streamlit/config.toml      # theme
├── .streamlit/secrets.toml.example
├── .env.example
├── requirements.txt            # full install (transformers + torch)
├── requirements-lite.txt       # VADER-only install
├── requirements-dev.txt        # pytest, ruff
└── pyproject.toml              # metadata, pytest and ruff config
```

**Database schema** – `posts(uid PK, source, kind, title, body, url, author, publisher, created_utc, score, num_comments, fetched_at)`, `topics(topic PK, display_name, created_at, last_fetched_at)`, `post_topics(uid, topic)` and `sentiment(uid, model, label, net_score, p_pos, p_neu, p_neg, scored_at, PK(uid, model))`. All queries are parameterised.

## Testing

```text
pip install -r requirements-dev.txt
pytest                    # fast offline suite; live API tests are skipped
pytest --run-network      # also run live smoke tests (Google News, Hacker News, Reddit if configured)
ruff check .
ruff format --check .
```

The offline suite parses fixture data for every source (RSS XML, an Algolia JSON payload, fake PRAW objects), checks cleaning and de-duplication, storage upserts and missing-score selection, label mapping with a fake Hugging Face pipeline, real VADER scoring, the analytics maths on synthetic data, the full pipeline into a temporary database, the CLI, and the dashboard itself via Streamlit's `AppTest` (seeded database, empty state and the fetch flow).

## Deploying to Streamlit Community Cloud

1. Push the repository to GitHub.
2. At <https://share.streamlit.io> choose **Create app**, select the repository/branch and `app.py`; set Python 3.12 under *Advanced settings*.
3. Optional: paste the Reddit keys into the app's **Secrets** (same format as `.streamlit/secrets.toml.example`).

Free Community Cloud containers have limited memory, and PyTorch + a 500 MB model can exceed it. For a lean deployment use the VADER-only stack: deploy from a branch whose `requirements.txt` contains the contents of `requirements-lite.txt` and select **Lightweight - VADER** in the app (transformer presets automatically fall back to VADER with a warning). The container's disk is ephemeral; pair the app with the GitHub Actions collector if you want a history that survives restarts – every committed database update redeploys the app with fresh data.

## Limitations & ethics

- **Models are imperfect.** Sarcasm, negation, domain shift (a Twitter model reading news headlines) and mixed-sentiment text all cause errors; treat the index as a trend signal, not ground truth. Headlines measure *media framing*, HN/Reddit measure *specific communities* – neither is a representative sample of public opinion.
- **Coverage is partial.** Google News RSS returns at most ~100 items per query, Algolia matching is keyword-based, Reddit search is limited and rate-limited, and news items carry no engagement data (weight 1).
- **Respect the sources' terms.** Google News RSS is offered for personal, non-commercial feed reading; Reddit requires a registered API app and adherence to its Data API terms and rate limits; the HN API is public but should not be hammered. The tracker only uses official feeds/APIs with a descriptive User-Agent, never scrapes article pages, and stores titles, short texts and metadata only.
- **No scraped data in the repository.** `data/*.db` is git-ignored. The optional Actions workflow commits the database it builds – enable it only if that is compatible with the sources' terms (e.g. keep the repository private) or swap that step for an artifact upload.
- **Privacy.** Public usernames are stored for context; do not use the data to profile individuals.
