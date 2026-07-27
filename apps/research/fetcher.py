#!/usr/bin/env python3
"""
Research Fetcher - Pulls top news and trending topics from RSS feeds and Reddit JSON endpoints.

Supported sources:
    - RSS / Atom feeds (via feedparser)
    - Reddit JSON endpoints (hot / top posts via requests)
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import List, Optional
from urllib.parse import urlparse
from xml.etree import ElementTree

import requests
import yaml

from apps.shared.dedupe import check_and_mark
from apps.shared.logger import app_logger

logger = app_logger.bind(module="research.fetcher")

# Minimum publication date: items older than this are discarded as stale.
# Real-time tech developments should reflect 2025+ content.
MIN_PUB_DATE = datetime(2025, 1, 1, tzinfo=timezone.utc)

# Placeholder / fake domains that must never appear in output.
_PLACEHOLDER_DOMAINS = {
    "example.com", "example.org", "example.net", "test.com",
    "placeholder.com", "localhost", "domain.com",
}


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


# ── Freshness Filter ────────────────────────────────────────────────────────────

# Maximum age for items in the daily pipeline (24 hours in seconds)
MAX_ITEM_AGE_HOURS = 24


def _parse_datetime(item: ResearchItem) -> Optional[datetime]:
    """
    Parse a ResearchItem's published field into a timezone-aware datetime.

    Handles:
      - Unix timestamps (Reddit JSON endpoints).
      - RFC 2822 strings (most RSS feeds).
      - ISO 8601 strings (some RSS / Atom feeds).

    Returns None if the date cannot be parsed (caller decides fallback).
    """
    if not item.published:
        return None

    dt = None

    if item.source.startswith("reddit:"):
        # Reddit JSON uses Unix timestamps
        try:
            ts = float(item.published)
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        except (ValueError, OSError):
            pass

    # Try RFC 2822 (most RSS feeds)
    if dt is None:
        try:
            dt = parsedate_to_datetime(item.published)
        except (ValueError, TypeError):
            pass

    # Try ISO 8601
    if dt is None:
        try:
            dt = datetime.fromisoformat(
                item.published.replace("Z", "+00:00")
            )
        except (ValueError, AttributeError):
            pass

    if dt is not None and dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt


def _is_fresh(item: ResearchItem) -> bool:
    """
    Check whether a ResearchItem was published after MIN_PUB_DATE.

    Items with no parseable date are *kept* (fail open) rather than silently
    discarded, so a temporary date-parsing issue never drops legitimate items.
    """
    dt = _parse_datetime(item)
    if dt is None:
        return True  # can't parse — keep the item
    return dt >= MIN_PUB_DATE


def _is_recent_24h(item: ResearchItem) -> bool:
    """
    Check whether a ResearchItem was published in the last 24 hours.

    Used by the daily pipeline to enforce strict freshness filtering.
    Items with no parseable date are *kept* (fail open).
    """
    dt = _parse_datetime(item)
    if dt is None:
        return True  # can't parse — keep the item
    age = datetime.now(timezone.utc) - dt
    return age.total_seconds() <= MAX_ITEM_AGE_HOURS * 3600


def _is_authentic_url(url: str) -> bool:
    """
    Verify that a URL points to a real external domain, not a placeholder.

    Returns False for empty URLs, placeholder domains, or malformed URLs.
    Items with placeholder URLs MUST be discarded to prevent publishing
    fake/example.com content downstream.
    """
    if not url:
        return False
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        # Remove www. prefix for comparison
        if domain.startswith("www."):
            domain = domain[4:]
        if not domain:
            return False
        if domain in _PLACEHOLDER_DOMAINS:
            return False
        return True
    except Exception:
        return False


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


async def fetch_all(cfg: dict, daily_mode: bool = False) -> List[ResearchItem]:
    """Fetch items from all configured sources and return a flat list.

    Applies a freshness filter (:func:`_is_fresh`) to discard items published
    before ``MIN_PUB_DATE`` so that top research items reflect real-time tech
    developments rather than archived articles.

    When ``daily_mode`` is True (daily pipeline):
        - Enforces strict 24-hour freshness filter.
        - Validates all URLs are authentic (rejects placeholders).
        - Filters to only allowed categories from config.
    """
    all_items: List[ResearchItem] = []
    logger.info("Starting fetch from all sources…")

    # Allowed categories for daily pipeline
    allowed_categories = set(cfg.get("allowed_categories", []))

    # 1. RSS feeds (use to_thread for blocking I/O)
    for feed_cfg in cfg.get("rss_feeds", []):
        url = feed_cfg["url"]
        category = feed_cfg.get("category", "general")
        max_items = feed_cfg.get("max_items", 10)

        # Skip feeds not in allowed categories when in daily mode
        if daily_mode and allowed_categories and category not in allowed_categories:
            logger.info(f"Skipping RSS feed {url} — category '{category}' not in allowed list")
            continue

        items = await asyncio.to_thread(fetch_rss_feed, url, category, max_items)

        # Type-based freshness filter (MIN_PUB_DATE)
        fresh = [it for it in items if _is_fresh(it)]
        stale = len(items) - len(fresh)
        if stale:
            logger.info(
                f"Filtered out {stale} stale item(s) from RSS feed {url} "
                f"(published before {MIN_PUB_DATE.date()})"
            )

        # 24-hour freshness filter (daily mode only)
        if daily_mode:
            fresh = [it for it in fresh if _is_recent_24h(it)]
            logger.info(
                f"24h filter applied to RSS feed {url}: {len(fresh)} items remain "
                f"(discarded items older than {MAX_ITEM_AGE_HOURS}h)"
            )

        # Authentic URL validation (daily mode only)
        if daily_mode:
            fresh = [it for it in fresh if _is_authentic_url(it.url)]
            logger.info(
                f"Authentic URL check for RSS feed {url}: {len(fresh)} items remain"
            )

        # Deduplication: skip items already seen in previous runs (always on)
        duo_before = len(fresh)
        fresh = [it for it in fresh
                 if check_and_mark(it.url, it.title, source=it.source)]
        skipped = duo_before - len(fresh)
        if skipped:
            logger.info(
                f"Dedup: skipped {skipped} already-seen item(s) from RSS feed {url}"
            )

        all_items.extend(fresh)

    # 2. Subreddits
    for sub_cfg in cfg.get("subreddits", []):
        name = sub_cfg["name"]
        category = sub_cfg.get("category", "general")
        limit = sub_cfg.get("post_limit", 15)

        # Skip subreddits not in allowed categories when in daily mode
        if daily_mode and allowed_categories and category not in allowed_categories:
            logger.info(f"Skipping subreddit r/{name} — category '{category}' not in allowed list")
            continue

        items = await asyncio.to_thread(fetch_subreddit_hot, name, category, limit)

        # Type-based freshness filter (MIN_PUB_DATE)
        fresh = [it for it in items if _is_fresh(it)]
        stale = len(items) - len(fresh)
        if stale:
            logger.info(
                f"Filtered out {stale} stale item(s) from r/{name} "
                f"(published before {MIN_PUB_DATE.date()})"
            )

        # 24-hour freshness filter (daily mode only)
        if daily_mode:
            fresh = [it for it in fresh if _is_recent_24h(it)]
            logger.info(
                f"24h filter applied to r/{name}: {len(fresh)} items remain "
                f"(discarded items older than {MAX_ITEM_AGE_HOURS}h)"
            )

        # Authentic URL validation (daily mode only)
        if daily_mode:
            fresh = [it for it in fresh if _is_authentic_url(it.url)]
            logger.info(
                f"Authentic URL check for r/{name}: {len(fresh)} items remain"
            )

        # Deduplication: skip items already seen in previous runs (always on)
        duo_before = len(fresh)
        fresh = [it for it in fresh
                 if check_and_mark(it.url, it.title, source=it.source)]
        skipped = duo_before - len(fresh)
        if skipped:
            logger.info(
                f"Dedup: skipped {skipped} already-seen item(s) from r/{name}"
            )

        all_items.extend(fresh)

    logger.info(
        f"Fetched {len(all_items)} total items from all sources "
        f"(after freshness filtering)"
    )
    return all_items


if __name__ == "__main__":
    cfg = load_sources()
    items = asyncio.run(fetch_all(cfg))
    for item in items:
        print(f"[{item.source}] {item.title}")
