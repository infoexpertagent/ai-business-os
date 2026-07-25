#!/usr/bin/env python3
"""
X Publisher — Posts tweets and multi-post threads via the X API (Tweepy).

Supports:
    - Single tweets (x_tweet)
    - Multi-tweet threads (x_thread) — posts sequentially as replies
    - Demo mode for testing without API credentials

Thread parsing:
    Expects the post_body to contain tweets separated by double newlines.
    Numbered prefixes (e.g. "1/", "2/", "1️⃣") are stripped before posting.
"""

import os
import re
import time
from typing import List, Optional, Tuple

from apps.shared.logger import app_logger

logger = app_logger.bind(module="publisher.x_publisher")

# ── Constants ─────────────────────────────────────────────────────────────────

MAX_TWEET_LENGTH = 280


# ── Thread Parsing ────────────────────────────────────────────────────────────


def parse_thread(text: str) -> List[str]:
    """
    Parse a thread body into individual tweet segments.

    Splits on double newlines and strips common numbering prefixes.

    Args:
        text: The full thread body text.

    Returns:
        List of individual tweet strings.
    """
    # Split by double newlines (paragraphs)
    raw_segments = re.split(r"\n\n+", text)
    tweets: List[str] = []

    for seg in raw_segments:
        clean = seg.strip()
        if not clean:
            continue

        # Strip numbering prefixes: "1/ ", "2. ", "1️⃣ ", "Tweet 1: "
        clean = re.sub(r"^\d+[\.\:\)/]\s*", "", clean)
        clean = re.sub(r"^Tweet\s+\d+\s*[:\-]?\s*", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"^[\U0001F1E0-\U0001F1FF\U0001F51F\U0001F522]", "", clean).strip()

        if clean:
            tweets.append(clean)

    # Fallback: if parsing produced nothing, treat the whole text as one tweet
    if not tweets and text.strip():
        tweets = [text.strip()]

    return tweets


def validate_tweet_length(tweets: List[str]) -> Tuple[List[str], List[int]]:
    """
    Validate tweet lengths, returning (valid_tweets, overage_indices).

    Tweets exceeding MAX_TWEET_LENGTH are flagged but not truncated —
    the caller can decide to skip or notify.
    """
    valid = []
    overage = []
    for i, tw in enumerate(tweets):
        if len(tw) <= MAX_TWEET_LENGTH:
            valid.append(tw)
        else:
            valid.append(tw)
            overage.append(i)
    return valid, overage


# ── X API Publisher ───────────────────────────────────────────────────────────


def _init_tweepy_client() -> Optional[object]:
    """Initialise a Tweepy Client with OAuth 1.0a write credentials."""
    try:
        import tweepy
    except ImportError:
        logger.info("Tweepy not installed — cannot post to X")
        return None

    api_key = os.getenv("X_API_KEY", "")
    api_secret = os.getenv("X_API_SECRET_KEY", "")
    access_token = os.getenv("X_ACCESS_TOKEN", "")
    access_token_secret = os.getenv("X_ACCESS_TOKEN_SECRET", "")

    # OAuth 1.0a is required for write access
    if not all([api_key, api_secret, access_token, access_token_secret]):
        missing = []
        if not api_key or api_key == "your_x_api_key_here":
            missing.append("X_API_KEY")
        if not api_secret or api_secret == "your_x_api_secret_key_here":
            missing.append("X_API_SECRET_KEY")
        if not access_token or access_token == "your_x_access_token_here":
            missing.append("X_ACCESS_TOKEN")
        if not access_token_secret or access_token_secret == "your_x_access_token_secret_here":
            missing.append("X_ACCESS_TOKEN_SECRET")
        logger.info(f"Missing X API credentials ({', '.join(missing)}) — will use demo mode")
        return None

    try:
        client = tweepy.Client(
            consumer_key=api_key,
            consumer_secret=api_secret,
            access_token=access_token,
            access_token_secret=access_token_secret,
        )
        # Quick connectivity test
        me = client.get_me()
        if me.data:
            logger.info(f"X API client authenticated as @{me.data.username}")
        return client
    except Exception as e:
        logger.warning(f"X API auth failed: {e}")
        return None


def post_tweet(client: object, text: str) -> Tuple[bool, str]:
    """
    Post a single tweet via the X API.

    Args:
        client: Authenticated Tweepy Client.
        text: Tweet text (must be ≤ 280 chars).

    Returns:
        Tuple of (success, post_url_or_error_message).
    """
    try:
        resp = client.create_tweet(text=text[:MAX_TWEET_LENGTH])
        tweet_id = resp.data["id"]
        username = _get_username(client)
        url = f"https://x.com/{username}/status/{tweet_id}"
        logger.info(f"Posted tweet: {url}")
        return True, url
    except Exception as e:
        logger.error(f"Failed to post tweet: {e}")
        return False, str(e)


def post_thread(client: object, tweets: List[str]) -> Tuple[bool, List[str]]:
    """
    Post a thread of tweets via the X API.

    Each tweet after the first is posted as a reply to the previous one.

    Args:
        client: Authenticated Tweepy Client.
        tweets: List of tweet texts.

    Returns:
        Tuple of (all_succeeded, list_of_post_urls_or_errors).
    """
    urls: List[str] = []
    in_reply_to_id: Optional[str] = None

    for i, text in enumerate(tweets):
        try:
            kwargs = {"text": text[:MAX_TWEET_LENGTH]}
            if in_reply_to_id:
                kwargs["in_reply_to_tweet_id"] = in_reply_to_id

            resp = client.create_tweet(**kwargs)
            tweet_id = resp.data["id"]
            in_reply_to_id = tweet_id
            username = _get_username(client)
            url = f"https://x.com/{username}/status/{tweet_id}"
            urls.append(url)
            logger.info(f"Posted tweet {i + 1}/{len(tweets)}: {url}")
        except Exception as e:
            logger.error(f"Failed to post tweet {i + 1}/{len(tweets)}: {e}")
            urls.append(f"error:{e}")
            # Stop the thread on failure
            return False, urls

    return True, urls


def _get_username(client) -> str:
    """Get the authenticated user's handle."""
    try:
        me = client.get_me()
        if me.data:
            return me.data.username
    except Exception:
        pass
    return "unknown"


# ── Demo Mode (no credentials) ────────────────────────────────────────────────


def _demo_post(content_type: str, text: str) -> Tuple[bool, str]:
    """Simulate posting for testing without live credentials."""
    import hashlib
    fake_id = hashlib.md5(text.encode()).hexdigest()[:12]
    url = f"https://x.com/demo_account/status/{fake_id}"
    logger.info(f"[DEMO] Would post {content_type} to X: {url}")
    logger.debug(f"[DEMO] Content: {text[:100]}...")
    return True, url


def _demo_post_thread(tweets: List[str]) -> Tuple[bool, List[str]]:
    """Simulate posting a thread."""
    urls = []
    for i, tw in enumerate(tweets):
        import hashlib
        fake_id = hashlib.md5(tw.encode()).hexdigest()[:12]
        url = f"https://x.com/demo_account/status/{fake_id}"
        urls.append(url)
        logger.info(f"[DEMO] Would post tweet {i + 1}/{len(tweets)} to X: {url}")
    return True, urls


# ── Public API ────────────────────────────────────────────────────────────────


def publish_x_tweet(body: str, dry_run: bool = False) -> Tuple[bool, str]:
    """
    Publish a single tweet to X.

    Args:
        body: Tweet text.
        dry_run: If True, simulate without posting.

    Returns:
        Tuple of (success, post_url_or_error).
    """
    # Validate length
    if len(body) > MAX_TWEET_LENGTH:
        msg = f"Tweet too long ({len(body)} chars, max {MAX_TWEET_LENGTH})"
        logger.warning(msg)
        if not dry_run:
            return False, msg

    if dry_run:
        logger.info(f"[DRY RUN] Would post tweet ({len(body)} chars): {body[:80]}...")
        return True, "dry-run:no-post"

    client = _init_tweepy_client()
    if client is None:
        return _demo_post("x_tweet", body)

    return post_tweet(client, body)


def publish_x_thread(body: str, dry_run: bool = False) -> Tuple[bool, List[str]]:
    """
    Publish a thread of tweets to X.

    Args:
        body: Thread body text (tweets separated by double newlines).
        dry_run: If True, simulate without posting.

    Returns:
        Tuple of (all_succeeded, list_of_urls_or_errors).
    """
    tweets = parse_thread(body)

    if not tweets:
        return False, ["No tweet content could be parsed from thread body"]

    # Validate lengths
    _, overage = validate_tweet_length(tweets)
    if overage:
        for idx in overage:
            logger.warning(f"Tweet {idx + 1} exceeds {MAX_TWEET_LENGTH} chars ({len(tweets[idx])})")

    if dry_run:
        logger.info(f"[DRY RUN] Would post thread with {len(tweets)} tweets")
        for i, tw in enumerate(tweets):
            logger.info(f"  Tweet {i + 1} ({len(tw)} chars): {tw[:60]}...")
        return True, [f"dry-run:tweet-{i + 1}" for i in range(len(tweets))]

    client = _init_tweepy_client()
    if client is None:
        return _demo_post_thread(tweets)

    return post_thread(client, tweets)


if __name__ == "__main__":
    import sys

    test_body = " ".join(sys.argv[1:]) or "Hello from AI Business OS! Testing X publisher. #AI"
    success, url = publish_x_tweet(test_body, dry_run=True)
    print(f"Tweet: {'✅' if success else '❌'} {url}")

    thread_body = "1/ First tweet of the thread\n\n2/ Second tweet with more detail\n\n3/ Final thoughts and CTA"
    success, urls = publish_x_thread(thread_body, dry_run=True)
    print(f"Thread: {'✅' if success else '❌'}")
    for u in urls:
        print(f"  {u}")
