#!/usr/bin/env python3
"""
Publisher Agent — Automated Publishing Layer.

Master runner that:
    1. Checks the content calendar for items with status 'queued_for_posting'.
    2. Validates against the deduplication engine (no double-posting).
    3. Routes to the correct platform publisher (X or Reddit).
    4. Transitions successfully posted items to 'published'.
    5. Logs failures for manual review.

Usage:
    python -m apps.publisher.main                       # publish all queued items
    python -m apps.publisher.main --dry-run             # simulate, no actual API calls
    python -m apps.publisher.main --record-id RECORD_ID # publish one specific item
"""

import argparse
import asyncio
import os
import sys
from typing import List, Optional, Tuple

from apps.content.queue_manager import (
    ContentRecord,
    get_records,
    get_record_by_id,
    transition_status,
)
from apps.publisher.dedupe import (
    hash_content,
    is_duplicate,
    mark_published,
    get_publish_count,
)
from apps.publisher.x_publisher import (
    publish_x_tweet,
    publish_x_thread,
)
from apps.publisher.reddit_publisher import (
    post_to_reddit,
    select_subreddit,
)
from apps.shared.logger import app_logger
from apps.shared.telegram import TelegramNotifier

logger = app_logger.bind(module="publisher")

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ── Platform Dispatchers ──────────────────────────────────────────────────────


def _publish_to_x(record: ContentRecord, dry_run: bool) -> Tuple[bool, str]:
    """Route a content record to the X publisher based on content_type."""
    if record.content_type == "x_tweet":
        return publish_x_tweet(record.post_body, dry_run=dry_run)
    elif record.content_type == "x_thread":
        success, urls = publish_x_thread(record.post_body, dry_run=dry_run)
        if success and urls:
            return True, urls[0]  # Return first tweet URL as canonical
        return success, str(urls)
    else:
        return False, f"Unsupported content type for X: {record.content_type}"


def _publish_to_reddit(record: ContentRecord, dry_run: bool) -> Tuple[bool, str]:
    """Route a content record to the Reddit publisher."""
    title = record.source_item_title or "AI Business OS Update"
    subreddit = select_subreddit(
        record.source_item_category or "general",
        record.content_type,
    )
    return post_to_reddit(
        title=title,
        body=record.post_body,
        subreddit_name=subreddit,
        dry_run=dry_run,
    )


# ── Publishing Pipeline ───────────────────────────────────────────────────────


def publish_record(
    record: ContentRecord,
    dry_run: bool = False,
    force: bool = False,
) -> dict:
    """
    Publish a single content record to its target platform.

    Args:
        record: The content record to publish.
        dry_run: Simulate without actual API calls.
        force: Skip deduplication check.

    Returns:
        Dict with keys: record_id, platform, success, url, error, skipped.
    """
    result = {
        "record_id": record.id,
        "platform": record.target_platform,
        "content_type": record.content_type,
        "title": record.source_item_title[:80],
        "success": False,
        "url": "",
        "error": "",
        "skipped": False,
    }

    # 1. Deduplication check (skip if already published)
    if not force:
        ch = hash_content(record.post_body, record.id)
        if is_duplicate(ch, record.target_platform):
            logger.info(f"DUPLICATE SKIP: {record.id} already published to {record.target_platform}")
            result["skipped"] = True
            result["error"] = "Duplicate - already published"
            return result

    # 2. Route to platform publisher
    if record.target_platform == "x":
        success, url_or_error = _publish_to_x(record, dry_run)
    elif record.target_platform == "reddit":
        success, url_or_error = _publish_to_reddit(record, dry_run)
    else:
        result["error"] = f"Unknown platform: {record.target_platform}"
        return result

    result["success"] = success
    result["url"] = url_or_error if success else ""

    if not success:
        result["error"] = url_or_error
        logger.error(f"FAILED: {record.id} -> {record.target_platform}: {url_or_error}")
        return result

    # 3. Record in publish history + update calendar status
    if not dry_run:
        ch = hash_content(record.post_body, record.id)
        mark_published(
            content_hash=ch,
            platform=record.target_platform,
            record_id=record.id,
            post_url=result["url"],
            metadata={
                "content_type": record.content_type,
                "title": record.source_item_title,
            },
        )
        transition_status(record.id, "published", note=f"Published to {record.target_platform}")
    else:
        logger.info(f"[DRY RUN] Would mark {record.id} as published on {record.target_platform}")

    logger.info(
        f"{'[DRY RUN] ' if dry_run else ''}"
        f"PUBLISHED: {record.id} ({record.content_type}) -> {record.target_platform}: {result['url']}"
    )
    return result


def publish_queued(
    dry_run: bool = False,
    max_items: int = 10,
    force: bool = False,
    platform_filter: Optional[str] = None,
) -> List[dict]:
    """
    Publish all items currently queued for posting.

    Args:
        dry_run: Simulate without API calls.
        max_items: Maximum items to publish this cycle.
        force: Skip deduplication check.
        platform_filter: Optional "x" or "reddit" filter.

    Returns:
        List of result dicts.
    """
    # Fetch records with status 'queued_for_posting'
    records = get_records(status="queued_for_posting", limit=max_items)

    if platform_filter:
        records = [r for r in records if r.target_platform == platform_filter]

    if not records:
        logger.info("No items queued for posting")
        return []

    logger.info(f"Found {len(records)} items queued for posting")

    results: List[dict] = []
    for record in records:
        result = publish_record(record, dry_run=dry_run, force=force)
        results.append(result)

    # Summary
    successes = [r for r in results if r["success"]]
    skips = [r for r in results if r["skipped"]]
    failures = [r for r in results if not r["success"] and not r["skipped"]]

    logger.info(
        f"Publishing cycle complete: "
        f"{len(successes)} published, {len(skips)} skipped (duplicate), "
        f"{len(failures)} failed"
    )
    return results


# ── Telegram Notification ─────────────────────────────────────────────────────


def build_publish_summary(results: List[dict]) -> str:
    """Build an HTML summary of publish results for Telegram."""
    successes = [r for r in results if r["success"]]
    skips = [r for r in results if r["skipped"]]
    failures = [r for r in results if not r["success"] and not r["skipped"]]

    lines = [
        "<b>🚀 Publishing Cycle Complete</b>\n",
    ]

    if not results:
        lines.append("No items were queued for posting.")
        return "\n".join(lines)

    lines.append(f"✅ Published: {len(successes)}")
    if skips:
        lines.append(f"⏭️  Skipped (duplicate): {len(skips)}")
    if failures:
        lines.append(f"❌ Failed: {len(failures)}")

    if successes:
        lines.append("")
        lines.append("<b>Published items:</b>")
        for r in successes[:5]:
            lines.append(
                f"  * {r['content_type']} -> {r['platform']}: "
                f"<a href=\"{r['url']}\">View</a>"
            )

    if failures:
        lines.append("")
        lines.append("<b>Failures:</b>")
        for r in failures[:3]:
            lines.append(f"  * {r['record_id'][:8]}...: {r['error'][:100]}")

    total_published = get_publish_count()
    lines.append(f"\n📊 <b>Total published all-time:</b> {total_published}")
    lines.append("\n<i>- AI Business OS Publisher</i>")
    return "\n".join(lines)


# ── Publisher Agent ────────────────────────────────────────────────────────────


class PublisherAgent:
    """Publisher Agent - automated content distribution."""

    def __init__(self, dry_run: bool = False, enable_telegram: bool = True):
        self.name = "Publisher Agent"
        self.description = "Automated content distribution and publishing"
        self.dry_run = dry_run
        self.notifier: Optional[TelegramNotifier] = None
        if enable_telegram and not dry_run:
            self.notifier = TelegramNotifier()
        logger.info(
            f"{self.name} initialized (dry_run={dry_run}, telegram={enable_telegram})"
        )

    def run_once(
        self,
        max_items: int = 10,
        force: bool = False,
        platform: Optional[str] = None,
    ) -> List[dict]:
        """Execute one publishing cycle."""
        logger.info(f"Starting {self.name} pipeline...")
        results = publish_queued(
            dry_run=self.dry_run,
            max_items=max_items,
            force=force,
            platform_filter=platform,
        )

        # Send Telegram summary
        if self.notifier and not self.dry_run:
            summary = build_publish_summary(results)
            self.notifier.send_message(summary)

        logger.info(f"{self.name} pipeline completed - {len(results)} items processed")
        return results

    async def start(self):
        """Continuously check for queued items (daemon mode)."""
        logger.info(f"Starting {self.name} in daemon mode")
        while True:
            self.run_once(max_items=10)
            logger.info(f"{self.name} sleeping 1 hour until next cycle...")
            await asyncio.sleep(3600)

    def stop(self):
        logger.info(f"Stopping {self.name}")


# ── CLI entry point ───────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Business OS - Publisher Agent (Automated Publishing)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate without actual API calls",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="Skip Telegram notification",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=10,
        help="Maximum items to publish (default: 10)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Skip deduplication check",
    )
    parser.add_argument(
        "--platform",
        choices=["x", "reddit"],
        default=None,
        help="Filter by target platform",
    )
    parser.add_argument(
        "--record-id",
        default=None,
        help="Publish a single specific record by ID",
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    agent = PublisherAgent(
        dry_run=args.dry_run,
        enable_telegram=not args.no_telegram,
    )

    try:
        if args.record_id:
            record = get_record_by_id(args.record_id)
            if record is None:
                logger.error(f"Record not found: {args.record_id}")
                return
            result = publish_record(record, dry_run=args.dry_run, force=args.force)
            status = "✅" if result["success"] else "❌"
            print(f"{status} {result.get('url', result.get('error', 'unknown'))}")
        else:
            results = agent.run_once(
                max_items=args.max,
                force=args.force,
                platform=args.platform,
            )
            print(f"Processed {len(results)} items.")
            for r in results:
                status = "✅" if r["success"] else ("⏭️" if r["skipped"] else "❌")
                print(
                    f"  {status} {r['record_id'][:8]}... -> "
                    f"{r['platform']}: {r.get('url', r.get('error', ''))}"
                )
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
        agent.stop()


if __name__ == "__main__":
    asyncio.run(main())
