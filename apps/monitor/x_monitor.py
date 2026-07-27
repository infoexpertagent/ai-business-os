#!/usr/bin/env python3
"""
X (Twitter) Monitor — Fetches and analyses tweets from monitored accounts.

Sources:
    - X API v2 via Tweepy (preferred, requires credentials)
    - Demo / synthetic data mode (when credentials are absent)

Outputs:
    Normalised Tweet objects with sentiment, engagement scores, and topic tags.
"""

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

import yaml

from apps.shared.logger import app_logger

logger = app_logger.bind(module="monitor.x_monitor")

# ── Constants ─────────────────────────────────────────────────────────────────

DEFAULT_TWEET_LIMIT = 20

# Nitter instances for RSS-based tweet fetching (used when X API credentials
# are absent or the API call fails).  Multiple instances are tried in order
# because some Nitter instances may be rate-limited or down.
_NITTER_INSTANCES = [
    "https://nitter.net",
    "https://nitter.skep.one",
    "https://nitter.litter.tf",
    "https://nitter.rawbit.ninja",
    "https://nitter.privacydev.net",
    "https://nitter.poast.org",
]

POSITIVE_WORDS = {
    "amazing", "excellent", "breakthrough", "thrilled", "excited", "proud",
    "incredible", "fantastic", "outstanding", "milestone", "growing", "growth",
    "profit", "record", "success", "winning", "progress", "innovation", "launching",
    "ship", "shipped", "released", "hiring", "profitability", "revenue",
}
NEGATIVE_WORDS = {
    "terrible", "horrible", "awful", "disappointed", "unfortunately", "sorry",
    "regret", "fail", "failure", "broken", "bug", "crash", "layoff", "layoffs",
    "firing", "concern", "worried", "problem", "crisis", "risk", "deprecated",
    "sunset", "shutdown", "decline", "dropping",
}
INTENSIFIERS = {"very", "really", "extremely", "incredibly", "absolutely", "highly"}

# ── Data Models ────────────────────────────────────────────────────────────────


@dataclass
class AccountConfig:
    """Configuration for a single monitored account."""
    handle: str
    name: str
    category: str          # "founder", "investor", "competitor"
    tags: List[str] = field(default_factory=list)
    priority: str = "medium"

    @property
    def x_url(self) -> str:
        return f"https://x.com/{self.handle}"


@dataclass
class Tweet:
    """Normalised tweet data from any source."""
    id: str
    account_handle: str
    account_name: str
    account_category: str
    text: str
    created_at: str               # ISO-8601 string
    like_count: int = 0
    retweet_count: int = 0
    reply_count: int = 0
    quote_count: int = 0
    url: str = ""
    is_retweet: bool = False
    sentiment: float = 0.0        # -1.0 to 1.0
    topics: List[str] = field(default_factory=list)
    engagement_score: float = 0.0
    followers_count: int = 0
    fetched_at: float = 0.0

    def __post_init__(self):
        if not self.fetched_at:
            self.fetched_at = time.time()
        if not self.url and self.id:
            self.url = f"https://x.com/{self.account_handle}/status/{self.id}"


# ── Config Loader ──────────────────────────────────────────────────────────────


def load_accounts(path: str = "config/monitored_accounts.yaml") -> dict:
    """Load monitored accounts configuration from YAML."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Loaded monitored accounts config from {path}")
    return cfg


def parse_accounts(cfg: dict) -> List[AccountConfig]:
    """Parse founder and competitor account lists into AccountConfig objects."""
    accounts: List[AccountConfig] = []
    for entry in cfg.get("founders", []):
        accounts.append(AccountConfig(
            handle=entry["handle"].lstrip("@"),
            name=entry.get("name", entry["handle"]),
            category=entry.get("category", "founder"),
            tags=entry.get("tags", []),
            priority=entry.get("priority", "medium"),
        ))
    for entry in cfg.get("competitors", []):
        accounts.append(AccountConfig(
            handle=entry["handle"].lstrip("@"),
            name=entry.get("name", entry["handle"]),
            category=entry.get("category", "competitor"),
            tags=entry.get("tags", []),
            priority=entry.get("priority", "medium"),
        ))
    logger.info(f"Parsed {len(accounts)} monitored accounts ({len(cfg.get('founders', []))} founders, {len(cfg.get('competitors', []))} competitors)")
    return accounts


# ── Sentiment Analysis ─────────────────────────────────────────────────────────


def compute_sentiment(text: str) -> float:
    """
    Compute a sentiment score (-1.0 to 1.0) using lexicon matching.

    Uses a simple bag-of-words approach with intensifier modification.
    Returns 0.0 for neutral or ambiguous text.
    """
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if not words:
        return 0.0

    score = 0.0
    hit_count = 0
    for i, word in enumerate(words):
        if word in POSITIVE_WORDS:
            # Check for intensifier before this word
            boost = 1.5 if i > 0 and words[i - 1] in INTENSIFIERS else 1.0
            score += 0.15 * boost
            hit_count += 1
        elif word in NEGATIVE_WORDS:
            boost = 1.5 if i > 0 and words[i - 1] in INTENSIFIERS else 1.0
            score -= 0.2 * boost
            hit_count += 1

    # Normalise by hit count, cap at [-1.0, 1.0]
    if hit_count > 0:
        score = max(-1.0, min(1.0, score / hit_count))
    return round(score, 3)


# ── Topic Classification ────────────────────────────────────────────────────────


def classify_topics(text: str) -> List[str]:
    """Extract topic labels from tweet text using keyword matching."""
    topics = []
    lower = text.lower()

    topic_map = {
        "ai": r"\b(ai|artificial intelligence|machine learning|deep learning|neural net)\b",
        "llm": r"\b(llm|gpt|claude|gemini|mistral|language model)\b",
        "funding": r"\b(fundraising|raise|series [a-z]|seed|venture|investor|valuation)\b",
        "product": r"\b(launch|ship|release|beta|preview|announce|new feature)\b",
        "hiring": r"\b(hiring|job|career|we are looking|join us|opening)\b",
        "open_source": r"\b(open source|github|repo|mit license|apache)\b",
        "regulation": r"\b(regulation|policy|compliance|law|governance|eu ai act)\b",
        "safety": r"\b(safety|alignment|responsible|ethics|harm)\b",
        "acquisition": r"\b(acquir|merger|acqui-hire|buy|purchase)\b",
        "growth": r"\b(growth|milestone|record|users|subscribers|revenue)\b",
    }

    for topic, pattern in topic_map.items():
        if re.search(pattern, lower):
            topics.append(topic)

    return topics


# ── Engagement Score ────────────────────────────────────────────────────────────


def compute_engagement_score(tweet: Tweet) -> float:
    """
    Compute a normalised engagement score (0–100).

    Uses raw interaction counts with diminishing-returns scaling.
    """
    total_engagements = tweet.like_count + tweet.retweet_count * 2 + tweet.reply_count * 1.5 + tweet.quote_count * 2
    # Logarithmic scaling to handle wide dynamic range
    if total_engagements <= 0:
        return 0.0
    score = min(100.0, 10 * (total_engagements ** 0.3))
    return round(score, 1)


# ── X API Fetcher (Tweepy) ──────────────────────────────────────────────────────


def _init_tweepy_client() -> Optional[object]:
    """Initialise a Tweepy client with credentials from the environment."""
    try:
        import tweepy
    except ImportError:
        logger.info("Tweepy not installed — skipping live X API")
        return None

    bearer_token = os.getenv("X_BEARER_TOKEN", "")
    api_key = os.getenv("X_API_KEY", "")
    api_secret = os.getenv("X_API_SECRET_KEY", "")
    access_token = os.getenv("X_ACCESS_TOKEN", "")
    access_token_secret = os.getenv("X_ACCESS_TOKEN_SECRET", "")

    # Try OAuth 2.0 Bearer token first, then OAuth 1.0a
    if bearer_token and bearer_token != "your_bearer_token_here":
        try:
            client = tweepy.Client(bearer_token=bearer_token)
            logger.info("X API client initialised with Bearer token")
            return client
        except Exception as e:
            logger.warning(f"Bearer token auth failed: {e}")

    if (api_key and api_key != "your_x_api_key_here"
            and access_token and access_token != "your_x_access_token_here"):
        try:
            auth = tweepy.OAuth1UserHandler(api_key, api_secret, access_token, access_token_secret)
            client = tweepy.Client(
                consumer_key=api_key,
                consumer_secret=api_secret,
                access_token=access_token,
                access_token_secret=access_token_secret,
            )
            logger.info("X API client initialised with OAuth 1.0a")
            return client
        except Exception as e:
            logger.warning(f"OAuth 1.0a auth failed: {e}")

    logger.info("No valid X API credentials found — will use demo mode")
    return None


def _tweepy_fetch_tweets(client, account: AccountConfig, limit: int) -> List[Tweet]:
    """Fetch recent tweets via Tweepy Client (v2 API) for a single account."""
    tweets: List[Tweet] = []
    try:
        # Resolve user ID from handle
        user_resp = client.get_user(username=account.handle)
        if not user_resp.data:
            logger.warning(f"User {account.handle} not found on X")
            return []
        user_id = user_resp.data.id

        # Fetch recent tweets
        resp = client.get_users_tweets(
            id=user_id,
            max_results=min(limit, 100),
            tweet_fields=["created_at", "public_metrics", "referenced_tweets"],
            user_fields=["public_metrics"],
            expansions=["author_id"],
        )
        if not resp.data:
            return []

        # Build user metrics lookup
        user_metrics = {}
        if resp.includes and resp.includes.get("users"):
            for u in resp.includes["users"]:
                if u.get("public_metrics"):
                    user_metrics[u.id] = u.public_metrics.get("followers_count", 0)

        for tw in resp.data:
            metrics = tw.get("public_metrics", {}) or {}
            refs = tw.get("referenced_tweets", []) or []
            is_retweet = any(r.get("type") == "retweeted" for r in refs)
            followers = user_metrics.get(user_id, 0)

            tweet = Tweet(
                id=str(tw.id),
                account_handle=account.handle,
                account_name=account.name,
                account_category=account.category,
                text=tw.text,
                created_at=str(tw.get("created_at", "")),
                like_count=metrics.get("like_count", 0),
                retweet_count=metrics.get("retweet_count", 0),
                reply_count=metrics.get("reply_count", 0),
                quote_count=metrics.get("quote_count", 0),
                is_retweet=is_retweet,
                followers_count=followers,
            )
            tweet.sentiment = compute_sentiment(tweet.text)
            tweet.topics = classify_topics(tweet.text)
            tweet.engagement_score = compute_engagement_score(tweet)
            tweets.append(tweet)

    except Exception as e:
        logger.error(f"Tweepy fetch failed for {account.handle}: {e}")

    logger.info(f"X API: fetched {len(tweets)} tweets from @{account.handle}")
    return tweets


# ── Demo / Synthetic Data Generator ─────────────────────────────────────────────


_DEMO_TEXTS = [
    "Excited to announce our latest breakthrough in AI reasoning capabilities! 🚀",
    "We're hiring! Looking for talented ML engineers to join our team.",
    "Big milestone today — crossed 1M users on our platform. Grateful to everyone who made this possible.",
    "Just published a new blog post on scaling language models efficiently. Link in bio.",
    "Had a great conversation about the future of open-source AI. Regulation needs to catch up with innovation.",
    "Thrilled to share our Series B fundraising announcement! $50M to accelerate our mission.",
    "The pace of progress in AI is incredible. We're just getting started.",
    "Important safety update: we're implementing new guardrails for our API to prevent misuse.",
    "Proud of the team for shipping this release. Performance improvements across the board.",
    "Concerned about recent regulatory proposals. Innovation thrives when policy enables, not restricts.",
    "Reflecting on our journey — from a garage startup to serving enterprise customers worldwide.",
    "Acquisition news: we're thrilled to join forces with a partner who shares our vision!",
    "New partnership announcement! Together we'll bring AI to more developers globally.",
    "Shutting down our legacy API v1 on March 1st. Please migrate to v2 to avoid disruption.",
    "Revenue growth is accelerating. Q2 was our best quarter yet with 40% YoY growth.",
    "Open sourcing our training framework. Hope the community finds this useful!",
    "Major product launch next week. Stay tuned — you won't want to miss this.",
    "Had some setbacks this quarter but we're learning and iterating fast.",
    "Proud to be recognized as one of the top AI companies to watch in 2026.",
    "The future of work is being redefined by AI. We're building tools to empower creators.",
    "Just raised a seed round from top investors. Time to build!",
    "Deprecating several legacy endpoints. Check our changelog for migration guides.",
    "New milestone: processed 1 billion API requests this month. Scaling has been our focus.",
    "Our latest research paper was accepted at NeurIPS! Will share preprint soon.",
    "Layoffs are never easy. Today we said goodbye to some incredible team members.",
]


def _demo_fetch_tweets(account: AccountConfig, limit: int) -> List[Tweet]:
    """Generate synthetic tweets for demo / testing when API credentials are absent."""
    import random
    random.seed(hash(account.handle + str(time.time() // 3600)))

    tweets: List[Tweet] = []
    num_tweets = min(random.randint(3, limit), limit)

    base_followers = random.choice([5000, 15000, 50000, 200000, 1000000, 5000000])
    now = datetime.now(timezone.utc)

    for i in range(num_tweets):
        idx = random.randint(0, len(_DEMO_TEXTS) - 1)
        text = _DEMO_TEXTS[idx]

        # Vary engagement metrics realistically
        follower_ratio = random.uniform(0.001, 0.05)
        likes = int(base_followers * follower_ratio * random.uniform(0.5, 2.0))
        retweets = int(likes * random.uniform(0.1, 0.4))
        replies = int(likes * random.uniform(0.02, 0.15))
        quotes = int(likes * random.uniform(0.01, 0.05))

        tweet_time = now - timedelta(hours=random.randint(0, 48))
        tweet_id = f"demo_{account.handle}_{i}_{int(tweet_time.timestamp())}"

        tweet = Tweet(
            id=tweet_id,
            account_handle=account.handle,
            account_name=account.name,
            account_category=account.category,
            text=text,
            created_at=tweet_time.isoformat(),
            like_count=likes,
            retweet_count=retweets,
            reply_count=replies,
            quote_count=quotes,
            is_retweet=random.random() < 0.1,
            followers_count=base_followers,
        )
        tweet.sentiment = compute_sentiment(tweet.text)
        tweet.topics = classify_topics(tweet.text)
        tweet.engagement_score = compute_engagement_score(tweet)
        tweets.append(tweet)

    logger.info(f"Demo: generated {len(tweets)} synthetic tweets for @{account.handle}")
    return tweets


# ── Nitter RSS Fetcher (public, no auth required) ───────────────────────────────


async def _nitter_fetch_tweets(account: AccountConfig, limit: int) -> List[Tweet]:
    """
    Fetch recent tweets via Nitter RSS feeds (public, no authentication).

    Tries multiple Nitter instances in order — the first one that returns
    results wins.  Each instance attempt has a 5-second HTTP timeout.
    If all instances fail the account is skipped gracefully.

    Returns:
        List of Tweet objects, or empty list if all instances failed.
    """
    import feedparser
    from email.utils import parsedate_to_datetime
    from urllib.request import urlopen, Request
    from urllib.error import URLError

    for instance in _NITTER_INSTANCES:
        url = f"{instance}/{account.handle}/rss"
        try:
            # Fetch RSS content with user-agent and 5-second timeout
            def _do_fetch(url):
                req = Request(url, headers={
                    "User-Agent": "Mozilla/5.0 (compatible; AIBusinessOS/1.0)",
                })
                with urlopen(req, timeout=5) as resp:
                    return resp.read()

            content = await asyncio.to_thread(_do_fetch, url)
            parsed = feedparser.parse(content)

            if parsed.bozo and not parsed.entries:
                logger.debug(f"Nitter bozo feed for @{account.handle} on {instance}")
                continue

            tweets: List[Tweet] = []
            for entry in parsed.entries[:limit]:
                title = (getattr(entry, "title", "") or "").strip()
                link = getattr(entry, "link", "") or ""
                published = getattr(entry, "published", "") or ""

                if not title:
                    continue

                # Extract tweet ID from the Nitter URL path
                tweet_id = ""
                if link:
                    match = re.search(r"/status/(\d+)", link)
                    if match:
                        tweet_id = match.group(1)

                # Parse the publication date (RFC 2822 in Nitter feeds)
                created_at = ""
                try:
                    if published:
                        dt = parsedate_to_datetime(published)
                        created_at = dt.isoformat()
                except Exception:
                    created_at = published or ""

                tweet = Tweet(
                    id=tweet_id or f"nitter_{account.handle}_{int(time.time())}",
                    account_handle=account.handle,
                    account_name=account.name,
                    account_category=account.category,
                    text=title,
                    created_at=created_at,
                    url=link or (
                        f"https://x.com/{account.handle}/status/{tweet_id}"
                        if tweet_id else ""
                    ),
                )
                tweet.sentiment = compute_sentiment(tweet.text)
                tweet.topics = classify_topics(tweet.text)
                tweet.engagement_score = compute_engagement_score(tweet)
                tweets.append(tweet)

            if tweets:
                logger.info(
                    f"Nitter: fetched {len(tweets)} tweets from @{account.handle} "
                    f"via {instance}"
                )
                return tweets

        except (URLError, OSError, ValueError) as e:
            logger.debug(f"Nitter fetch failed for @{account.handle} on {instance}: {e}")
            continue

    logger.warning(f"Nitter: all instances failed for @{account.handle}")
    return []


# ── Account Fetching ────────────────────────────────────────────────────────────


async def fetch_account_tweets(
    account: AccountConfig,
    limit: int = DEFAULT_TWEET_LIMIT,
    use_api: bool = True,
    client=None,
) -> List[Tweet]:
    """
    Fetch recent tweets for a single monitored account with 10-second timeout.

    Fetches in priority order:
        1. Live X API (Tweepy) — when credentials are available.
        2. Nitter RSS feeds — public, no authentication required.
        3. Graceful skip — returns empty list if all methods fail.

    Each account gets a hard 10-second timeout — exceeding it returns empty
    rather than blocking the rest of the pipeline.

    Args:
        account: The account config to fetch.
        limit: Max tweets to retrieve.
        use_api: Whether to attempt API fetch (falls back to Nitter if False).
        client: Optional pre-initialised Tweepy client.

    Returns:
        List of Tweet objects (empty if all fetch methods failed or timed out).
    """
    ACCOUNT_TIMEOUT = 10.0

    async def _fetch():
        # 1. Try live X API via Tweepy
        if use_api and client is not None:
            tweets = await asyncio.to_thread(_tweepy_fetch_tweets, client, account, limit)
            if tweets:
                return tweets

        # 2. Try Nitter RSS feeds (public, no auth)
        tweets = await _nitter_fetch_tweets(account, limit)
        if tweets:
            return tweets

        # 3. All methods failed — skip gracefully
        return []

    try:
        return await asyncio.wait_for(_fetch(), timeout=ACCOUNT_TIMEOUT)
    except asyncio.TimeoutError:
        logger.warning(f"Timeout fetching @{account.handle} after {ACCOUNT_TIMEOUT}s — returning empty")
        return []


async def fetch_all_accounts(
    accounts: List[AccountConfig],
    limit: int = DEFAULT_TWEET_LIMIT,
) -> List[Tweet]:
    """
    Fetch tweets from all monitored accounts CONCURRENTLY with per-account timeout.

    Attempts live X API first, then Nitter RSS; skips accounts that fail or time out.
    Runs all account fetches in parallel via asyncio.gather so total wall-clock time
    is bounded by the slowest single account (~10s max) rather than (N × slowest).
    """
    client = _init_tweepy_client()
    use_api = client is not None

    tasks = [
        fetch_account_tweets(account, limit, use_api=use_api, client=client)
        for account in accounts
    ]
    results = await asyncio.gather(*tasks)

    all_tweets = [tweet for batch in results for tweet in batch]

    logger.info(
        f"Fetched {len(all_tweets)} tweets from {len(accounts)} accounts "
        f"({'live' if use_api else 'demo'} mode)"
    )
    return all_tweets


# ── Utility ─────────────────────────────────────────────────────────────────────


def tweets_to_dicts(tweets: List[Tweet]) -> List[dict]:
    """Convert Tweet dataclasses to plain dicts for serialisation."""
    return [
        {
            "id": t.id,
            "account_handle": t.account_handle,
            "account_name": t.account_name,
            "account_category": t.account_category,
            "text": t.text,
            "created_at": t.created_at,
            "like_count": t.like_count,
            "retweet_count": t.retweet_count,
            "reply_count": t.reply_count,
            "quote_count": t.quote_count,
            "url": t.url,
            "is_retweet": t.is_retweet,
            "sentiment": t.sentiment,
            "topics": t.topics,
            "engagement_score": t.engagement_score,
            "followers_count": t.followers_count,
            "fetched_at": t.fetched_at,
        }
        for t in tweets
    ]


if __name__ == "__main__":
    cfg = load_accounts()
    accounts = parse_accounts(cfg)
    tweets = asyncio.run(fetch_all_accounts(accounts[:3]))
    for t in tweets[:5]:
        print(f"[{t.account_handle}] {t.text[:80]}... (score={t.engagement_score})")
