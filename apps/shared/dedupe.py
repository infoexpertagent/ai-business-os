#!/usr/bin/env python3
"""
Shared Deduplication Engine — SHA-256 URL/Text Hashing.

Prevents duplicate research items from being processed multiple times
by storing SHA-256 hashes of (canonical_url + title) in
``data/seen_hashes.json``.

This is a *fetch-time* dedup (research pipeline), separate from the
publish-time dedup in ``apps/publisher/dedupe.py``.  It catches items
that have already been fetched and scored in a previous run so they
never enter the content pipeline at all.

Usage::

    from apps.shared.dedupe import check_and_mark, is_seen

    if check_and_mark(url, title, source=source):
        # new item — process normally
    else:
        # duplicate — skip silently
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Optional

from apps.shared.logger import app_logger

logger = app_logger.bind(module="shared.dedupe")

# ── Constants ─────────────────────────────────────────────────────────────────

HASHES_FILE = "data/seen_hashes.json"
"""Path to the persistent hash store (relative to project root)."""

MAX_HASHES = 5000
"""Maximum entries before oldest are pruned — prevents unbounded growth."""


# ── Persistence ───────────────────────────────────────────────────────────────


def _load_hashes_data() -> dict:
    """Load the full hash-store dict from disk (empty dict if missing/corrupt)."""
    if not os.path.isfile(HASHES_FILE):
        return {"hashes": {}, "last_updated": 0.0}
    try:
        with open(HASHES_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        logger.warning(f"Corrupt hashes file {HASHES_FILE}, resetting")
        return {"hashes": {}, "last_updated": 0.0}


def _save_hashes_data(data: dict):
    """Persist the hash-store dict to disk."""
    Path(os.path.dirname(HASHES_FILE)).mkdir(parents=True, exist_ok=True)
    data["last_updated"] = time.time()
    # Trim oldest entries if over limit
    hashes = data.get("hashes", {})
    if len(hashes) > MAX_HASHES:
        sorted_items = sorted(hashes.items(), key=lambda x: x[1].get("seen_at", 0))
        for k, _ in sorted_items[: len(hashes) - MAX_HASHES]:
            del hashes[k]
        data["hashes"] = hashes
    with open(HASHES_FILE, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ── Hashing ───────────────────────────────────────────────────────────────────


def _make_hash(url: str, title: str) -> str:
    """
    Produce a deterministic SHA-256 hex digest for a URL + title pair.

    Both values are lowercased and stripped so minor whitespace / casing
    differences do not cause false negatives.
    """
    raw = f"{url.strip().lower()}||{title.strip().lower()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ── Public API ────────────────────────────────────────────────────────────────


def is_seen(url: str, title: str) -> bool:
    """
    Check whether a URL + title has already been recorded as seen.

    Pure check — does *not* record the item.  See :func:`check_and_mark`
    for the combined check-and-record operation.

    Returns:
        True if the hash already exists in the store.
    """
    data = _load_hashes_data()
    h = _make_hash(url, title)
    return h in data.get("hashes", {})


def mark_seen(url: str, title: str, source: str = "") -> bool:
    """
    Record a URL + title as seen.

    Returns:
        True if this is a NEW entry.  False if it was already recorded.
    """
    data = _load_hashes_data()
    h = _make_hash(url, title)
    hashes = data.setdefault("hashes", {})

    if h in hashes:
        return False  # already seen

    hashes[h] = {
        "url": url.strip()[:500],
        "title": title.strip()[:200],
        "source": source,
        "seen_at": time.time(),
    }
    _save_hashes_data(data)
    return True


def check_and_mark(url: str, title: str, source: str = "") -> bool:
    """
    Combined check-and-record.

    If the item is **new** (not in the store), it is recorded and the
    function returns True.  If it is a **duplicate**, the store is not
    modified and the function returns False.

    This is the primary entry point for the research fetcher::

        if check_and_mark(item.url, item.title, item.source):
            items.append(item)          # new item, include it
        else:
            # duplicate — skip silently
            logger.info(f"Skipping duplicate: {item.title[:60]}...")

    Returns:
        True if the item is new and was recorded.  False if duplicate.
    """
    data = _load_hashes_data()
    h = _make_hash(url, title)
    hashes = data.setdefault("hashes", {})

    if h in hashes:
        return False  # duplicate

    hashes[h] = {
        "url": url.strip()[:500],
        "title": title.strip()[:200],
        "source": source,
        "seen_at": time.time(),
    }
    _save_hashes_data(data)
    return True


def get_stats() -> dict:
    """Return summary statistics about the hash store."""
    data = _load_hashes_data()
    hashes = data.get("hashes", {})
    return {
        "total_seen": len(hashes),
        "last_updated": data.get("last_updated", 0),
    }


# ── Cleanup / CLI ─────────────────────────────────────────────────────────────


def clear_all() -> int:
    """Wipe the entire hash store.  Returns number of entries removed."""
    data = _load_hashes_data()
    count = len(data.get("hashes", {}))
    _save_hashes_data({"hashes": {}, "last_updated": 0.0})
    logger.info(f"Cleared {count} entries from {HASHES_FILE}")
    return count


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--clear":
        removed = clear_all()
        print(f"Cleared {removed} hash entries.")
    else:
        stats = get_stats()
        print(f"Seen Hashes Store: {HASHES_FILE}")
        print(f"  Total entries: {stats['total_seen']}")
        print(f"  Last updated:  {stats['last_updated']}")
