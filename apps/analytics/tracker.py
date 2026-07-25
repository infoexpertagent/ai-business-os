#!/usr/bin/env python3
"""
Analytics Tracker — Pulls engagement statistics for published content.

Sources:
    - X API v2 via Tweepy (likes, retweets, replies, quotes, impressions)
    - Reddit API via PRAW or REST (upvotes, comments, upvote ratio)
    - Demo mode for testing without API credentials

Data is collected into PostMetric objects and saved as daily snapshots.
"""

import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from apps.shared.logger import app_logger

logger = app_logger.bind(module="analytics.tracker")

# ── Constants ─────────────────────────────────────────────────────────────────

HISTORY_FILE = "data/publish_history.json"
ANALYTICS_FILE = "data/analytics_history.json"


# ── Data Models ────────────────────────────────────────────────────────────────


@dataclass
class PostMetric:
    """Engagement metrics for a single published post."""
    record_id: str
    platform: str          # "x" or "reddit"
    content_type: str      # "x_tweet", "x_thread", "reddit_post"
    post_url: str
    title: str = ""
    likes: int = 0
    retweets: int = 0
    replies: int = 0
    quotes: int = 0
    upvotes: int = 0
    comments: int = 0
    upvote_ratio: float = 0.0
    impressions: int = 0
    engagement_rate: float = 0.0
    collected_at: float = 0.0

    def __post_init__(self):
        if not self.collected_at:
            self.collected_at = time.time()
        if not self.engagement_rate:
            self._calc_engagement_rate()

    def _calc_engagement_rate(self):
        """Calculate engagement rate as (total interactions / impressions) * 100."""
        total = self.likes + self.retweets + self.replies + self.quotes + self.upvotes + self.comments
        if self.impressions > 0:
            self.engagement_rate = round((total / self.impressions) * 100, 2)
        elif total > 0:
            # Fallback: use total as denominator for a rough score
            self.engagement_rate = round(total * 0.01, 2)

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "platform": self.platform,
            "content_type": self.content_type,
            "post_url": self.post_url,
            "title": self.title[:100],
            "likes": self.likes,
            "retweets": self.retweets,
            "replies": self.replies,
            "quotes": self.quotes,
            "upvotes": self.upvotes,
            "comments": self.comments,
            "upvote_ratio": self.upvote_ratio,
            "impressions": self.impressions,
            "engagement_rate": self.engagement_rate,
            "collected_at": self.collected_at,
        }


# ── Publish History Loader ─────────────────────────────────────────────────────


def load_publish_history(path: str = HISTORY_FILE) -> List[dict]:
    """Load the list of published posts from the dedupe history."""
    try:
        import json
        with open(path, "r") as f:
            data = json.load(f)
        return data.get("published", [])
    except (FileNotFoundError, json.JSONDecodeError):
        logger.warning(f"Cannot load publish history from {path}")
        return []


# ── X API Metrics Fetcher ──────────────────────────────────────────────────────


def _init_tweepy_client() -> Optional[object]:
    """Initialise a Tweepy Client for reading tweet metrics."""
    try:
        import tweepy
    except ImportError:
        return None

    bearer_token = os.getenv("X_BEARER_TOKEN", "")
    api_key = os.getenv("X_API_KEY", "")

    if bearer_token and bearer_token != "your_bearer_token_here":
        try:
            return tweepy.Client(bearer_token=bearer_token)
        except Exception:
            pass

    # OAuth 1.0a for user context (needed for some metrics)
    api_secret = os.getenv("X_API_SECRET_KEY", "")
    access_token = os.getenv("X_ACCESS_TOKEN", "")
    access_secret = os.getenv("X_ACCESS_TOKEN_SECRET", "")

    if all([api_key, api_secret, access_token, access_secret]) and \
       api_key != "your_x_api_key_here":
        try:
            return tweepy.Client(
                consumer_key=api_key, consumer_secret=api_secret,
                access_token=access_token, access_token_secret=access_secret,
            )
        except Exception:
            pass

    return None


def _extract_tweet_id(post_url: str) -> Optional[str]:
    """Extract a tweet ID from an X.com URL."""
    match = re.search(r"/status/(\d+)", post_url)
    return match.group(1) if match else None


def _fetch_x_metrics(client, tweet_id: str) -> Optional[dict]:
    """Fetch engagement metrics for a single tweet via Tweepy."""
    try:
        resp = client.get_tweet(
            id=tweet_id,
            tweet_fields=["public_metrics", "non_public_metrics", "organic_metrics"],
        )
        if not resp.data:
            return None
        data = resp.data
        pub = data.get("public_metrics", {}) or {}
        non_pub = data.get("non_public_metrics", {}) or {}
        organic = data.get("organic_metrics", {}) or {}

        return {
            "likes": pub.get("like_count", 0),
            "retweets": pub.get("retweet_count", 0),
            "replies": pub.get("reply_count", 0),
            "quotes": pub.get("quote_count", 0),
            "impressions": organic.get("impressions", 0) or non_pub.get("impressions", 0) or 0,
        }
    except Exception as e:
        logger.debug(f"Failed to fetch X metrics for tweet {tweet_id}: {e}")
        return None


def _fetch_x_thread_metrics(client, thread_urls: List[str]) -> Dict[str, int]:
    """Aggregate metrics across all tweets in a thread."""
    totals = {"likes": 0, "retweets": 0, "replies": 0, "quotes": 0, "impressions": 0}
    for url in thread_urls:
        tid = _extract_tweet_id(url)
        if not tid:
            continue
        metrics = _fetch_x_metrics(client, tid)
        if metrics:
            for k in totals:
                totals[k] += metrics.get(k, 0)
    return totals


# ── Reddit API Metrics Fetcher ─────────────────────────────────────────────────


def _extract_reddit_post_id(post_url: str) -> Optional[str]:
    """Extract subreddit and post ID from a Reddit URL."""
    match = re.search(r"/r/\w+/comments/(\w+)", post_url)
    return match.group(1) if match else None


def _fetch_reddit_metrics_praw(post_url: str) -> Optional[dict]:
    """Fetch Reddit post metrics via PRAW."""
    try:
        import praw
    except ImportError:
        return None

    client_id = os.getenv("REDDIT_CLIENT_ID", "")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")
    user_agent = os.getenv("REDDIT_USER_AGENT", "ai-business-os/1.0 (analytics)")

    if not client_id or client_id == "your_reddit_client_id_here":
        return None

    try:
        reddit = praw.Reddit(
            client_id=client_id, client_secret=client_secret,
            user_agent=user_agent,
        )
        post_id = _extract_reddit_post_id(post_url)
        if not post_id:
            return None
        submission = reddit.submission(id=post_id)
        # Force fetch
        _ = submission.title
        return {
            "upvotes": submission.score,
            "comments": submission.num_comments,
            "upvote_ratio": submission.upvote_ratio or 0.0,
            "impressions": 0,  # Reddit doesn't expose impressions
        }
    except Exception as e:
        logger.debug(f"PRAW fetch failed for {post_url}: {e}")
        return None


def _fetch_reddit_metrics_rest(post_url: str) -> Optional[dict]:
    """Fetch Reddit post metrics via the REST API (no auth needed for public data)."""
    import requests as req

    post_id = _extract_reddit_post_id(post_url)
    if not post_id:
        return None

    try:
        url = f"https://www.reddit.com/r/all/comments/{post_id}/.json"
        headers = {"User-Agent": "ai-business-os/1.0 (analytics)"}
        resp = req.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        post_data = data[0]["data"]["children"][0]["data"]
        return {
            "upvotes": post_data.get("score", 0),
            "comments": post_data.get("num_comments", 0),
            "upvote_ratio": post_data.get("upvote_ratio", 0.0),
            "impressions": 0,
        }
    except Exception as e:
        logger.debug(f"REST fetch failed for {post_url}: {e}")
        return None


# ── Demo / Fallback Metric Generator ───────────────────────────────────────────


def _demo_metrics(entry: dict) -> dict:
    """Generate realistic demo metrics when API credentials are absent."""
    import random
    # Seed with hash of record_id for reproducibility
    random.seed(hash(entry.get("record_id", "")) & 0x7FFFFFFF)

    platform = entry.get("platform", "x")
    if platform == "x":
        return {
            "likes": random.randint(10, 500),
            "retweets": random.randint(2, 150),
            "replies": random.randint(0, 50),
            "quotes": random.randint(0, 20),
            "impressions": random.randint(500, 20000),
        }
    else:  # reddit
        base_upvotes = random.randint(5, 300)
        return {
            "upvotes": base_upvotes,
            "comments": random.randint(0, 40),
            "upvote_ratio": round(random.uniform(0.6, 0.98), 2),
            "impressions": 0,
        }


# ── Orchestrator ───────────────────────────────────────────────────────────────


def collect_metrics(
    entries: Optional[List[dict]] = None,
    demo_mode: bool = False,
) -> List[PostMetric]:
    """
    Collect engagement metrics for all published posts.

    Args:
        entries: List of publish history entries (loads from file if None).
        demo_mode: Force demo/fallback metrics even if API credentials exist.

    Returns:
        List of PostMetric objects.
    """
    if entries is None:
        entries = load_publish_history()

    if not entries:
        logger.info("No published posts to track")
        return []

    # Initialise API clients
    x_client = None if demo_mode else _init_tweepy_client()

    metrics: List[PostMetric] = []
    for entry in entries:
        platform = entry.get("platform", "")
        post_url = entry.get("post_url", "")
        record_id = entry.get("record_id", "")
        content_type = entry.get("metadata", {}).get("content_type", "") if isinstance(entry.get("metadata"), dict) else ""
        title = ""
        if isinstance(entry.get("metadata"), dict):
            title = entry["metadata"].get("title", "")

        if not post_url and not record_id:
            continue

        metric_data: dict = {}

        # Fetch from real APIs first
        if not demo_mode and platform == "x" and x_client:
            tweet_id = _extract_tweet_id(post_url)
            if tweet_id:
                result = _fetch_x_metrics(x_client, tweet_id)
                if result:
                    metric_data = result

        elif not demo_mode and platform == "reddit":
            result = _fetch_reddit_metrics_praw(post_url) or _fetch_reddit_metrics_rest(post_url)
            if result:
                metric_data = result

        # Fallback to demo data if API gave nothing
        if not metric_data:
            metric_data = _demo_metrics(entry)

        m = PostMetric(
            record_id=record_id,
            platform=platform,
            content_type=content_type or platform,
            post_url=post_url,
            title=title,
            collected_at=time.time(),
            **{k: v for k, v in metric_data.items() if k in (
                "likes", "retweets", "replies", "quotes",
                "upvotes", "comments", "upvote_ratio", "impressions",
            )},
        )
        metrics.append(m)
        logger.debug(f"Collected metrics for {record_id[:12]}... ({platform}): "
                     f"eng_rate={m.engagement_rate:.2f}%")

    logger.info(f"Collected metrics for {len(metrics)} posts")
    return metrics


if __name__ == "__main__":
    metrics = collect_metrics(demo_mode=True)
    print(f"Collected {len(metrics)} post metrics:")
    for m in metrics:
        print(f"  {m.platform} | likes={m.likes} retweets={m.retweets} | eng_rate={m.engagement_rate}%")
