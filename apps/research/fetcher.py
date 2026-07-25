#!/usr/bin/env python3
"""
Research Fetcher - Pulls top news and trending topics from RSS feeds and Reddit JSON endpoints.

Supported sources:
    - RSS / Atom feeds (via feedparser)
    - Reddit JSON endpoints (hot / top posts via requests)
"""

import asyncio
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional
from xml.etree import ElementTree

import requests
import yaml

from apps.shared.logger import app_logger

logger = app_logger.bind(module="research.fetcher")

# ── Data structures ───────────────────────────────────────────────────────────


@dataclass
class ResearchItem:
    """Normalized item from any source."""
    source: str                 # e.g. "rss:techcrunch" or "reddit:r/artificial"
    source_url: str             # The feed / subreddit URL
    title: str
    url: str
    summary: str = ""
    author: str = ""
    published: str = ""
    score: int = 0              # Upvotes / points (0 if not available)
    category: str = "general"   # From config category
    fetched_at: float = 0.0

    def __post_init__(self):
        if not self.fetched_at:
            self.fetched_at = time.time()


# ── Config loader ─────────────────────────────────────────────────────────────


def load_sources(path: str = "config/research_sources.yaml") -> dict:
    """Load research sources configuration from YAML."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Loaded research sources config from {path}")
    return cfg


# ── RSS Fetcher ───────────────────────────────────────────────────────────────


def _parse_rss_item(entry, feed_url: str, category: str) -> Optional[ResearchItem]:
    """Parse a single RSS entry into a ResearchItem."""
    try:
        title = getattr(entry, "title", "") or ""
        link = getattr(entry, "link", "") or ""
        summary = getattr(entry, "summary", "") or ""
        author = getattr(entry, "author", "") or ""
        published = getattr(entry, "published", "") or ""

        # Try to get a score from relevant fields
        score = 0
        for ns_entry in getattr(entry, "ns_entry", []):
            if hasattr(ns_entry, "score"):
                score = int(getattr(ns_entry, "score", 0))

        if not title or not link:
            return None

        return ResearchItem(
            source=f"rss:{feed_url}",
            source_url=feed_url,
            title=title,
            url=link,
            summary=summary,
            author=author,
            published=published,
            score=score,
            category=category,
        )
    except Exception as e:
        logger.warning(f"Failed to parse RSS entry: {e}")
        return None


def fetch_rss_feed(url: str, category: str, max_items: int = 10) -> List[ResearchItem]:
    """Fetch items from a single RSS/Atom feed."""
    try:
        import feedparser
        parsed = feedparser.parse(url)
        if parsed.bozo and not parsed.entries:
            logger.warning(f"Bozo feed (malformed XML) at {url}: {parsed.bozo_exception}")
            return []

        items = []
        for entry in parsed.entries[:max_items]:
            item = _parse_rss_item(entry, url, category)
            if item:
                items.append(item)

        logger.info(f"Fetched {len(items)} items from RSS feed {url}")
        return items
    except ImportError:
        logger.error("feedparser is not installed. Install it with: pip install feedparser")
        return []
    except Exception as e:
        logger.error(f"Failed to fetch RSS feed {url}: {e}")
        return []


# ── Reddit JSON Fetcher ───────────────────────────────────────────────────────


def _parse_reddit_post(post, subreddit: str, category: str) -> Optional[ResearchItem]:
    """Parse a Reddit JSON post object into a ResearchItem."""
    try:
        data = post.get("data", {})
        title = data.get("title", "")
        url = data.get("url", "")
        # Prefer permalink (reddit discussion) over external link for reference
        permalink = f"https://www.reddit.com{data.get('permalink', '')}"
        summary = data.get("selftext", "") or ""
        author = data.get("author", "")
        created_utc = data.get("created_utc", 0)
        score = data.get("score", 0)

        if not title:
            return None

        return ResearchItem(
            source=f"reddit:r/{subreddit}",
            source_url=f"https://www.reddit.com/r/{subreddit}/",
            title=title,
            url=permalink,
            summary=summary[:500],  # truncate long selftext
            author=f"u/{author}",
            published=str(created_utc),
            score=score,
            category=category,
        )
    except Exception as e:
        logger.warning(f"Failed to parse Reddit post: {e}")
        return None


def fetch_subreddit_hot(subreddit: str, category: str, limit: int = 15) -> List[ResearchItem]:
    """Fetch hot posts from a subreddit using the public JSON endpoint."""
    url = f"https://www.reddit.com/r/{subreddit}/hot.json?limit={limit}"
    headers = {"User-Agent": "ai-business-os/1.0 (research-fetcher)"}

    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        posts = data.get("data", {}).get("children", [])
    except Exception as e:
        logger.error(f"Failed to fetch Reddit r/{subreddit}: {e}")
        return []

    items = []
    for post in posts:
        item = _parse_reddit_post(post, subreddit, category)
        if item:
            items.append(item)

    logger.info(f"Fetched {len(items)} hot posts from r/{subreddit}")
    return items


# ── Orchestrator ──────────────────────────────────────────────────────────────


async def fetch_all(cfg: dict) -> List[ResearchItem]:
    """Fetch items from all configured sources and return a flat list."""
    all_items: List[ResearchItem] = []
    logger.info("Starting fetch from all sources…")

    # 1. RSS feeds (use to_thread for blocking I/O)
    for feed_cfg in cfg.get("rss_feeds", []):
        url = feed_cfg["url"]
        category = feed_cfg.get("category", "general")
        max_items = feed_cfg.get("max_items", 10)
        items = await asyncio.to_thread(fetch_rss_feed, url, category, max_items)
        all_items.extend(items)

    # 2. Subreddits
    for sub_cfg in cfg.get("subreddits", []):
        name = sub_cfg["name"]
        category = sub_cfg.get("category", "general")
        limit = sub_cfg.get("post_limit", 15)
        items = await asyncio.to_thread(fetch_subreddit_hot, name, category, limit)
        all_items.extend(items)

    logger.info(f"Fetched {len(all_items)} total items from all sources")
    return all_items


if __name__ == "__main__":
    cfg = load_sources()
    items = asyncio.run(fetch_all(cfg))
    for item in items:
        print(f"[{item.source}] {item.title}")
