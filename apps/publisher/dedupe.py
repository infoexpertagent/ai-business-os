#!/usr/bin/env python3
"""
Deduplication Engine — Prevents duplicate posts by hashing content
and verifying against the published post history.

Stores a history of all published content hashes in data/publish_history.json.
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import List, Optional

from apps.shared.logger import app_logger

logger = app_logger.bind(module="publisher.dedupe")

# ── Constants ─────────────────────────────────────────────────────────────────

HISTORY_FILE = "data/publish_history.json"


# ── Hashing ───────────────────────────────────────────────────────────────────


def hash_content(text: str, record_id: str = "") -> str:
    """
    Generate a deterministic SHA-256 hash for a piece of content.

    Includes the record_id to distinguish regenerated content that
    happens to be textually identical.

    Args:
        text: The post body text.
        record_id: Optional record ID for additional uniqueness.

    Returns:
        Hex-encoded SHA-256 hash (first 32 chars).
    """
    raw = f"{text}||{record_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


# ── History Persistence ──────────────────────────────────────────────────────


def load_history() -> dict:
    """Load published post history from disk."""
    if not os.path.isfile(HISTORY_FILE):
        return {"published": []}
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        logger.warning(f"Corrupt history file {HISTORY_FILE}, resetting")
        return {"published": []}


def save_history(history: dict):
    """Persist published post history."""
    Path(os.path.dirname(HISTORY_FILE)).mkdir(parents=True, exist_ok=True)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


# ── Deduplication Checks ──────────────────────────────────────────────────────


def is_duplicate(
    content_hash: str,
    platform: str,
    history: Optional[dict] = None,
) -> bool:
    """
    Check if a content hash has already been published on a platform.

    Args:
        content_hash: SHA-256 hash of the content.
        platform: Target platform ("x" or "reddit").
        history: Pre-loaded history (loads if None).

    Returns:
        True if this content+platform combination exists in history.
    """
    if history is None:
        history = load_history()

    for entry in history.get("published", []):
        if entry["hash"] == content_hash and entry["platform"] == platform:
            return True
    return False


def find_duplicates(
    record_ids: List[str],
    texts: List[str],
    platform: str,
) -> List[str]:
    """
    Given parallel lists of record IDs and texts, return which are duplicates
    that should be skipped.

    Args:
        record_ids: List of content record IDs.
        texts: Corresponding post body texts.
        platform: Target platform.

    Returns:
        List of duplicate record IDs.
    """
    history = load_history()
    duplicates: List[str] = []
    for rid, text in zip(record_ids, texts):
        ch = hash_content(text, rid)
        if is_duplicate(ch, platform, history):
            duplicates.append(rid)
    return duplicates


# ── Recording Published Posts ──────────────────────────────────────────────────


def mark_published(
    content_hash: str,
    platform: str,
    record_id: str,
    post_url: str = "",
    metadata: Optional[dict] = None,
):
    """
    Record a successful publish in the history.

    Args:
        content_hash: Hash of the published content.
        platform: Platform it was posted to.
        record_id: Content record ID.
        post_url: URL of the published post.
        metadata: Optional extra data to store.
    """
    history = load_history()
    entry = {
        "hash": content_hash,
        "platform": platform,
        "record_id": record_id,
        "post_url": post_url,
        "published_at": time.time(),
        "published_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if metadata:
        entry["metadata"] = metadata

    history.setdefault("published", []).append(entry)
    # Keep last 500 entries to prevent unbounded growth
    history["published"] = history["published"][-500:]

    save_history(history)
    logger.info(f"Recorded publish: {record_id} -> {platform} ({post_url})")


def get_publish_count(platform: Optional[str] = None) -> int:
    """Get total published post count, optionally filtered by platform."""
    history = load_history()
    published = history.get("published", [])
    if platform:
        published = [e for e in published if e["platform"] == platform]
    return len(published)


def get_history_stats() -> dict:
    """Get summary statistics about publishing history."""
    history = load_history()
    published = history.get("published", [])
    by_platform: dict = {}
    for entry in published:
        pf = entry.get("platform", "unknown")
        by_platform[pf] = by_platform.get(pf, 0) + 1
    return {
        "total": len(published),
        "by_platform": by_platform,
        "latest": published[-1] if published else None,
    }


if __name__ == "__main__":
    stats = get_history_stats()
    print(f"Publishing History:")
    print(f"  Total posts: {stats['total']}")
    print(f"  By platform: {stats['by_platform']}")
    if stats.get("latest"):
        print(f"  Latest: {stats['latest'].get('record_id')} -> {stats['latest'].get('platform')}")
