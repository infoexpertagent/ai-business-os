#!/usr/bin/env python3
"""
Reddit Publisher — Posts approved content to targeted subreddits via PRAW or REST.

Supports:
    - Self-text (text) posts to configured subreddits
    - Demo mode for testing without API credentials
    - Content extraction from ContentRecord (title + body)
"""

import os
import time
from typing import Optional, Tuple

from apps.shared.logger import app_logger

logger = app_logger.bind(module="publisher.reddit_publisher")

# ── Constants ─────────────────────────────────────────────────────────────────

SUBREDDIT_MAP = {
    "ai": "artificial",
    "tech": "technology",
    "business": "startups",
    "general": "technology",
}

REDDIT_TITLE_MAX = 300


# ── Subreddit Selection ──────────────────────────────────────────────────────


def select_subreddit(category: str, content_type: str) -> str:
    """
    Select the best subreddit for a piece of content based on category.

    Args:
        category: Content category (ai, tech, business, general).
        content_type: Content type (reddit_post, x_tweet, x_thread).

    Returns:
        Subreddit name string.
    """
    # Use category map, fall back to technology
    return SUBREDDIT_MAP.get(category, "technology")


# ── Reddit API Publisher ──────────────────────────────────────────────────────


def _init_praw_reddit() -> Optional[object]:
    """Initialise a PRAW Reddit instance with configured credentials."""
    try:
        import praw
    except ImportError:
        logger.info("PRAW not installed — cannot post to Reddit")
        return None

    client_id = os.getenv("REDDIT_CLIENT_ID", "")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")
    user_agent = os.getenv("REDDIT_USER_AGENT", "ai-business-os/1.0 (publisher)")
    username = os.getenv("REDDIT_USERNAME", "")
    password = os.getenv("REDDIT_PASSWORD", "")

    if not client_id or client_id == "your_reddit_client_id_here":
        logger.info("Missing REDDIT_CLIENT_ID — will use demo mode")
        return None

    try:
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
            username=username,
            password=password,
        )
        logger.info(f"Reddit API client authenticated as u/{reddit.user.me()}")
        return reddit
    except Exception as e:
        logger.warning(f"Reddit API auth failed: {e}")
        return None


def post_to_reddit(
    title: str,
    body: str,
    subreddit_name: str,
    dry_run: bool = False,
) -> Tuple[bool, str]:
    """
    Post a text/self post to a subreddit via PRAW.

    Args:
        title: Post title (max 300 chars).
        body: Post body text (self-text, supports Markdown).
        subreddit_name: Target subreddit (without "r/").
        dry_run: If True, simulate without posting.

    Returns:
        Tuple of (success, post_url_or_error).
    """
    # Validate title
    if not title or len(title.strip()) < 10:
        msg = f"Title too short or empty ({len(title.strip()) if title else 0} chars)"
        logger.warning(msg)
        return False, msg

    display_title = title[:REDDIT_TITLE_MAX] + "…" if len(title) > REDDIT_TITLE_MAX else title

    if dry_run:
        logger.info(
            f"[DRY RUN] Would post to r/{subreddit_name}: "
            f"\"{display_title[:60]}…\" ({len(body)} chars)"
        )
        return True, f"dry-run:r/{subreddit_name}"

    reddit = _init_praw_reddit()
    if reddit is None:
        # Demo mode fallback
        fake_url = f"https://reddit.com/r/{subreddit_name}/comments/demo_{int(time.time())}"
        logger.info(f"[DEMO] Would post to r/{subreddit_name}: \"{display_title[:60]}…\"")
        return True, fake_url

    try:
        submission = reddit.subreddit(subreddit_name).submit(
            title=display_title,
            selftext=body,
        )
        url = f"https://reddit.com{submission.permalink}"
        logger.info(f"Posted to r/{subreddit_name}: {url}")
        return True, url
    except Exception as e:
        logger.error(f"Failed to post to r/{subreddit_name}: {e}")
        return False, str(e)


def rest_post_to_reddit(
    title: str,
    body: str,
    subreddit_name: str,
    dry_run: bool = False,
) -> Tuple[bool, str]:
    """
    Fallback Reddit poster using direct REST API requests (no PRAW).

    Uses OAuth 2.0 password/script flow directly.
    """
    import requests

    client_id = os.getenv("REDDIT_CLIENT_ID", "")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")
    username = os.getenv("REDDIT_USERNAME", "")
    password_env = os.getenv("REDDIT_PASSWORD", "")
    user_agent = os.getenv("REDDIT_USER_AGENT", "ai-business-os/1.0")

    if not client_id or client_id == "your_reddit_client_id_here":
        logger.info("Missing Reddit API credentials for REST fallback")
        return False, "No Reddit API credentials"

    if dry_run:
        logger.info(f"[DRY RUN] Would REST-post to r/{subreddit_name}: \"{title[:60]}…\"")
        return True, f"dry-run:r/{subreddit_name}"

    try:
        # Get OAuth token
        auth = requests.auth.HTTPBasicAuth(client_id, client_secret)
        data = {
            "grant_type": "password",
            "username": username,
            "password": password_env,
        }
        headers = {"User-Agent": user_agent}
        resp = requests.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=auth,
            data=data,
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()
        token = resp.json()["access_token"]
        headers["Authorization"] = f"bearer {token}"

        # Submit post
        post_data = {
            "kind": "self",
            "sr": subreddit_name,
            "title": title[:REDDIT_TITLE_MAX],
            "text": body,
        }
        submit = requests.post(
            "https://oauth.reddit.com/api/submit",
            data=post_data,
            headers=headers,
            timeout=15,
        )
        submit.raise_for_status()
        result = submit.json()
        post_url = result.get("data", {}).get("url", f"https://reddit.com/r/{subreddit_name}/")
        logger.info(f"REST-posted to r/{subreddit_name}: {post_url}")
        return True, post_url
    except Exception as e:
        logger.error(f"REST post to Reddit failed: {e}")
        return False, str(e)


if __name__ == "__main__":
    import sys
    test_title = sys.argv[1] if len(sys.argv) > 1 else "Test Post from AI Business OS"
    test_body = sys.argv[2] if len(sys.argv) > 2 else "This is a test post body for validation."
    sub = select_subreddit("ai", "reddit_post")

    success, url = post_to_reddit(test_title, test_body, sub, dry_run=True)
    print(f"Reddit post: {'✅' if success else '❌'} {url}")

    success2, url2 = rest_post_to_reddit(test_title, test_body, sub, dry_run=True)
    print(f"Reddit REST fallback: {'✅' if success2 else '❌'} {url2}")
