#!/usr/bin/env python3
"""
Content Queue Manager — Handles the content lifecycle:

    research_found → draft_generated → awaiting_approval → approved → published
                                                            ↘ scheduled ↗
                                                            → rejected

Supports:
    - Adding new drafts from the content generator
    - Status transitions with validation (inline button callbacks)
    - Calendar view for scheduling
    - Loading / saving to a persistent JSON file
"""

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from apps.content.generator import ContentDraft
from apps.shared.logger import app_logger

logger = app_logger.bind(module="content.queue_manager")

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

CALENDAR_FILE = "data/content_calendar.json"

VALID_TRANSITIONS = {
    "research_found": ["draft_generated", "archived"],
    "draft_generated": ["awaiting_approval", "archived"],
    "awaiting_approval": ["approved", "draft_generated", "rejected", "archived"],
    "approved": ["published", "scheduled", "archived"],
    "scheduled": ["published", "awaiting_approval", "archived"],
    "published": ["archived"],
    "rejected": ["draft_generated", "archived"],
    "archived": [],
}

# ═══════════════════════════════════════════════════════════════════════════════
# Data Model
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class ContentRecord:
    """
    A content item tracked through its lifecycle in the content calendar.
    """
    id: str
    content_type: str          # "x_tweet" | "x_thread" | "reddit_post"
    target_platform: str       # "x" | "reddit"
    post_body: str
    status: str = "draft_generated"
    source_item_title: str = ""
    source_item_url: str = ""
    source_item_category: str = ""
    metadata: dict = field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0
    published_at: Optional[float] = None
    scheduled_for: Optional[float] = None
    approval_note: str = ""

    def __post_init__(self):
        now = time.time()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now
        if not self.metadata:
            self.metadata = {
                "char_count": len(self.post_body),
                "word_count": len(self.post_body.split()),
            }

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content_type": self.content_type,
            "target_platform": self.target_platform,
            "post_body": self.post_body,
            "status": self.status,
            "source_item_title": self.source_item_title,
            "source_item_url": self.source_item_url,
            "source_item_category": self.source_item_category,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "published_at": self.published_at,
            "scheduled_for": self.scheduled_for,
            "approval_note": self.approval_note,
        }

    @staticmethod
    def from_draft(draft: ContentDraft) -> "ContentRecord":
        """Create a ContentRecord from a ContentDraft (status: draft_generated)."""
        return ContentRecord(
            id=draft.id,
            content_type=draft.content_type,
            target_platform=draft.target_platform,
            post_body=draft.post_body,
            status="draft_generated",
            source_item_title=draft.source_item_title,
            source_item_url=draft.source_item_url,
            source_item_category=draft.source_item_category,
            metadata=draft.metadata,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Calendar Persistence
# ═══════════════════════════════════════════════════════════════════════════════


def load_calendar(path: str = CALENDAR_FILE) -> dict:
    """Load the content calendar from disk, migrating legacy status names."""
    if not os.path.isfile(path):
        return {"records": [], "last_updated": 0}
    try:
        with open(path, "r") as f:
            data = json.load(f)
        # Migrate legacy status names to the new standard lifecycle
        legacy_map = {
            "draft": "draft_generated",
            "pending_approval": "awaiting_approval",
            "queued_for_posting": "approved",
        }
        migrated = 0
        for record in data.get("records", []):
            old_status = record.get("status", "")
            if old_status in legacy_map:
                record["status"] = legacy_map[old_status]
                migrated += 1
        if migrated:
            logger.info(f"Migrated {migrated} record(s) from legacy status names")
        return data
    except (json.JSONDecodeError, FileNotFoundError):
        logger.warning(f"Corrupt calendar file {path}, resetting")
        return {"records": [], "last_updated": 0}


def save_calendar(records: List[ContentRecord], path: str = CALENDAR_FILE) -> int:
    """Persist content records to the calendar file."""
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    now = time.time()
    payload = {
        "last_updated": now,
        "last_updated_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "total_records": len(records),
        "records": [r.to_dict() for r in records],
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(records)} records to {path}")
    return len(records)


# ═══════════════════════════════════════════════════════════════════════════════
# Lifecycle Operations
# ═══════════════════════════════════════════════════════════════════════════════


def add_drafts(drafts: List[ContentDraft]) -> List[ContentRecord]:
    """
    Add new content drafts to the calendar.
    Deduplicates by ID and source_item_url to avoid re-adding existing content.

    Returns:
        List of newly added ContentRecords.
    """
    calendar = load_calendar()
    existing_ids = {r["id"] for r in calendar["records"]}
    existing_urls = {r.get("source_item_url", "") for r in calendar["records"] if r.get("source_item_url")}

    records = []
    for d in drafts:
        if d.id in existing_ids:
            continue
        if d.source_item_url and d.source_item_url in existing_urls:
            logger.info(
                f"Skipping draft '{d.source_item_title[:50]}...' — "
                f"source_item_url '{d.source_item_url}' already in calendar"
            )
            continue
        records.append(ContentRecord.from_draft(d))
        existing_ids.add(d.id)
        existing_urls.add(d.source_item_url)

    if records:
        calendar["records"].extend(r.to_dict() for r in records)
        # Reconstruct full record list
        all_records = [ContentRecord(**r) for r in calendar["records"]]
        save_calendar(all_records)

    logger.info(f"Added {len(records)} new drafts to calendar ({len(drafts) - len(records)} duplicates skipped)")
    return records


def deduplicate_calendar_by_source_url(path: str = CALENDAR_FILE) -> int:
    """
    Find and remove duplicate records that share the same source_item_url.

    For each group of records with the same source_item_url, only the most
    recently created record is kept and older duplicates are removed.

    Returns:
        Number of duplicate records removed.
    """
    calendar = load_calendar(path)
    records = [ContentRecord(**r) for r in calendar["records"]]

    # Group by source_item_url (skip empty URLs)
    url_groups: dict = {}
    for r in records:
        url = r.source_item_url
        if url:
            url_groups.setdefault(url, []).append(r)

    # Collect IDs of duplicates to remove
    to_remove: set = set()
    for url, group in url_groups.items():
        if len(group) > 1:
            # Sort by created_at descending — keep the newest
            group.sort(key=lambda r: r.created_at, reverse=True)
            keeper = group[0]
            for dup in group[1:]:
                to_remove.add(dup.id)
                logger.info(
                    f"Duplicate found: '{dup.source_item_title[:50]}...' "
                    f"(ID: {dup.id[:12]}..., URL: {url}) — "
                    f"keeping ID: {keeper.id[:12]}... (created {keeper.created_at})"
                )

    if not to_remove:
        logger.info("No duplicate source URLs found in calendar")
        return 0

    # Keep only records not in the removal set
    cleaned = [r for r in records if r.id not in to_remove]
    save_calendar(cleaned, path)

    removed = len(records) - len(cleaned)
    logger.info(f"Removed {removed} duplicate records from calendar (kept {len(cleaned)} unique)")
    return removed


def transition_status(
    record_id: str,
    new_status: str,
    note: str = "",
    scheduled_time: Optional[float] = None,
) -> Optional[ContentRecord]:
    """
    Transition a content record's status through the lifecycle.

    Valid flow:
        research_found → draft_generated → awaiting_approval → approved → published
                                                               → scheduled ↗

    Args:
        record_id: The content record ID.
        new_status: Target status.
        note: Optional approval note.
        scheduled_time: For scheduling posts.

    Returns:
        Updated ContentRecord, or None if transition is invalid / not found.
    """
    calendar = load_calendar()
    records = [ContentRecord(**r) for r in calendar["records"]]

    target = None
    for r in records:
        if r.id == record_id:
            target = r
            break

    if target is None:
        logger.warning(f"Content record {record_id} not found")
        return None

    # Validate transition
    allowed = VALID_TRANSITIONS.get(target.status, [])
    if new_status not in allowed:
        logger.warning(
            f"Invalid transition: {target.status} -> {new_status}. "
            f"Allowed: {allowed}"
        )
        return None

    # Apply transition
    old_status = target.status
    target.status = new_status
    target.updated_at = time.time()

    if note:
        target.approval_note = note

    if new_status == "published":
        target.published_at = time.time()

    if new_status == "scheduled" and scheduled_time:
        target.scheduled_for = scheduled_time

    save_calendar(records)
    logger.info(f"Transitioned {record_id}: {old_status} -> {new_status}")
    return target


# ═══════════════════════════════════════════════════════════════════════════════
# Querying
# ═══════════════════════════════════════════════════════════════════════════════


def get_records(
    status: Optional[str] = None,
    platform: Optional[str] = None,
    content_type: Optional[str] = None,
    limit: int = 50,
) -> List[ContentRecord]:
    """Query content records with optional filters."""
    calendar = load_calendar()
    records = [ContentRecord(**r) for r in calendar["records"]]

    if status:
        records = [r for r in records if r.status == status]
    if platform:
        records = [r for r in records if r.target_platform == platform]
    if content_type:
        records = [r for r in records if r.content_type == content_type]

    # Sort by created_at descending
    records.sort(key=lambda r: r.created_at, reverse=True)
    return records[:limit]


def get_pending_approval() -> List[ContentRecord]:
    """Get all items awaiting approval (status = awaiting_approval)."""
    return get_records(status="awaiting_approval")


def get_pending_and_draft(limit: int = 50) -> List[ContentRecord]:
    """
    Get all items with status 'draft_generated' or 'awaiting_approval'.

    This is the comprehensive query used by the approval dispatch to
    catch both pre-existing draft items and items explicitly awaiting
    approval.  Items are sorted most-recent-first.

    Args:
        limit: Max items to return.

    Returns:
        List of ContentRecords with status draft_generated or awaiting_approval.
    """
    calendar = load_calendar()
    records = [ContentRecord(**r) for r in calendar["records"]]
    records = [r for r in records if r.status in ("draft_generated", "awaiting_approval")]
    records.sort(key=lambda r: r.created_at, reverse=True)
    return records[:limit]


def get_upcoming_scheduled(days: int = 3) -> List[ContentRecord]:
    """Get items scheduled for the next N days."""
    now = time.time()
    cutoff = now + (days * 86400)
    records = get_records(status="scheduled")
    return [r for r in records if r.scheduled_for and now <= r.scheduled_for <= cutoff]


def get_stats() -> dict:
    """Get content calendar statistics."""
    records = get_records(limit=9999)
    by_status: dict = {}
    by_platform: dict = {}
    by_type: dict = {}

    for r in records:
        by_status[r.status] = by_status.get(r.status, 0) + 1
        by_platform[r.target_platform] = by_platform.get(r.target_platform, 0) + 1
        by_type[r.content_type] = by_type.get(r.content_type, 0) + 1

    return {
        "total": len(records),
        "by_status": by_status,
        "by_platform": by_platform,
        "by_type": by_type,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Approval Bot Helpers
# ═══════════════════════════════════════════════════════════════════════════════


def get_record_by_id(record_id: str) -> Optional[ContentRecord]:
    """Fetch a single content record by ID."""
    records = get_records(limit=9999)
    for r in records:
        if r.id == record_id:
            return r
    return None


def update_record_body(record_id: str, new_body: str) -> Optional[ContentRecord]:
    """
    Update the body text of a content record (used by the Edit function).

    Resets status to draft so the updated version can be re-reviewed.
    """
    calendar = load_calendar()
    records = [ContentRecord(**r) for r in calendar["records"]]

    target = None
    for r in records:
        if r.id == record_id:
            target = r
            break

    if target is None:
        logger.warning(f"Cannot edit — record {record_id} not found")
        return None

    old_body = target.post_body
    target.post_body = new_body
    target.updated_at = time.time()
    target.metadata["char_count"] = len(new_body)
    target.metadata["word_count"] = len(new_body.split())

    # Reset to draft_generated so it goes through review again
    if target.status in ("approved", "rejected", "awaiting_approval"):
        target.status = "draft_generated"

    save_calendar(records)
    logger.info(f"Updated body for {record_id} ({len(old_body)} -> {len(new_body)} chars, reset to draft)")
    return target


# ═══════════════════════════════════════════════════════════════════════════════
# CLI / Standalone
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    action = sys.argv[1] if len(sys.argv) > 1 else "stats"

    if action == "stats":
        stats = get_stats()
        print(f"Content Calendar Stats:")
        print(f"  Total records: {stats['total']}")
        print(f"  By status: {stats['by_status']}")
        print(f"  By platform: {stats['by_platform']}")
        print(f"  By type: {stats['by_type']}")

    elif action == "pending":
        items = get_pending_approval()
        print(f"Pending Approval ({len(items)}):")
        for item in items:
            print(f"  [{item.content_type}] {item.source_item_title[:60]}...")

    elif action == "list":
        status_filter = sys.argv[2] if len(sys.argv) > 2 else None
        items = get_records(status=status_filter)
        print(f"Records ({len(items)}):")
        for item in items[:10]:
            status_icon = {
                "research_found": "🔍", "draft_generated": "📝",
                "awaiting_approval": "⏳", "approved": "✅",
                "scheduled": "📅", "published": "🚀", "rejected": "❌",
                "archived": "🗄️",
            }.get(item.status, "📌")
            print(f"  {status_icon} [{item.status}] {item.content_type} → {item.target_platform}: {item.source_item_title[:50]}...")

    elif action == "cleanup":
        removed = deduplicate_calendar_by_source_url()
        print(f"Cleanup complete. Removed {removed} duplicate records.")
