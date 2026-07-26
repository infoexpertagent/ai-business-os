#!/usr/bin/env python3
"""
Content Agent — AI Content Generation Engine.

Orchestrates the full pipeline:
    1. Load top-scoring items from the research content queue.
    2. Generate platform-optimised content (tweets, threads, Reddit posts) via LLM.
    3. Add drafts to the content calendar (Draft → Pending Approval).
    4. Log summary of generated content.

Usage:
    python -m apps.content.main                      # full generation cycle
    python -m apps.content.main --dry-run            # log only, no file writes
    python -m apps.content.main --queue path.json    # custom queue file
"""

import argparse
import asyncio
import json
import os
import sys
from typing import List, Optional

from apps.content.generator import (
    ContentDraft,
    generate_batch,
    save_drafts,
    DRAFTS_FILE,
)
from apps.content.queue_manager import (
    add_drafts,
    transition_status,
    get_stats,
    get_pending_approval,
    deduplicate_calendar_by_source_url,
)
from apps.shared.logger import app_logger
from apps.shared.telegram import TelegramNotifier, send_telegram_approval_card
from apps.shared.approval_bot import dispatch_pending_for_approval

logger = app_logger.bind(module="content")

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

QUEUE_FILE = "data/content_queue.json"
MAX_DRAFTS = 15

# ── Approval mode ──────────────────────────────────────────────────────────────
# When AUTO_APPROVE=true, generated drafts are transitioned straight to
# queued_for_posting (bypassing Telegram approval cards).  The default
# (False) dispatches interactive approval cards so an operator can
# Approve / Reject from Telegram.
AUTO_APPROVE = os.getenv("AUTO_APPROVE", "").strip().lower() == "true"


# ── Telegram Notifications ─────────────────────────────────────────────────────


def build_telegram_summary(
    drafts: List[ContentDraft],
    total_items: int,
) -> str:
    """Build an HTML summary of generated content for Telegram."""
    if not drafts:
        return "<b>✍️ Content Generation Summary</b>\n\nNo content generated this cycle."

    by_type: dict = {}
    for d in drafts:
        by_type[d.content_type] = by_type.get(d.content_type, 0) + 1
    by_platform: dict = {}
    for d in drafts:
        by_platform[d.target_platform] = by_platform.get(d.target_platform, 0) + 1

    lines = [
        "<b>✍️ Content Generation Complete</b>",
        f"<i>{len(drafts)} drafts from {total_items} research items</i>\n",
        "<b>By format:</b>",
    ]
    type_labels = {"x_tweet": "🐦 X Tweets", "x_thread": "🧵 X Threads", "reddit_post": "📝 Reddit Posts"}
    for ct, count in sorted(by_type.items()):
        label = type_labels.get(ct, ct)
        lines.append(f"  • {label}: {count}")

    lines.append("")
    lines.append("<b>By platform:</b>")
    platform_labels = {"x": "𝕏 Twitter/X", "reddit": "🤖 Reddit"}
    for pf, count in sorted(by_platform.items()):
        label = platform_labels.get(pf, pf)
        lines.append(f"  • {label}: {count}")

    lines.append("")
    # Show a few sample titles
    lines.append("<b>Sample drafts:</b>")
    for d in drafts[:5]:
        preview = d.post_body[:80].replace("\n", " ").strip() + "…"
        lines.append(f"  • [{d.content_type}] {preview}")

    # Calendar stats
    stats = get_stats()
    pending = stats.get("by_status", {}).get("pending_approval", 0)
    lines.append(f"\n<b>Calendar status:</b> {pending} pending approval, {stats['total']} total records")

    lines.append("\n<i>— AI Business OS Content Engine</i>")
    return "\n".join(lines)


def dispatch_summary(notifier: TelegramNotifier, drafts: List[ContentDraft], total_items: int):
    """Send the generation summary to Telegram."""
    message = build_telegram_summary(drafts, total_items)
    success = notifier.send_message(message)
    if success:
        logger.info(f"Telegram summary sent ({len(message)} chars)")
    else:
        logger.warning("Failed to send Telegram summary")


# ── Content Agent ──────────────────────────────────────────────────────────────


class ContentAgent:
    """Content Agent — AI content generation and lifecycle management."""

    def __init__(
        self,
        enable_telegram: bool = True,
        dry_run: bool = False,
    ):
        self.name = "Content Agent"
        self.description = "AI content creation and social media management"
        self.enable_telegram = enable_telegram
        self.dry_run = dry_run
        self.notifier: Optional[TelegramNotifier] = None

        if enable_telegram and not dry_run:
            self.notifier = TelegramNotifier()
        logger.info(
            f"{self.name} initialized (telegram={enable_telegram}, dry_run={dry_run})"
        )

    async def run_once(self, queue_path: str = QUEUE_FILE) -> int:
        """
        Execute one full content generation cycle.

        1. Load items from the research content queue.
        2. Generate content drafts using prompt templates + LLM.
        3. Add drafts to content calendar → pending_approval.
        4. Dispatch Telegram approval requests with inline buttons.
        5. Send summary to Telegram.

        Returns:
            Number of drafts generated.
        """
        logger.info(f"Starting {self.name} pipeline...")

        # Step 0: Clean up any duplicate source URLs in the calendar
        if not self.dry_run:
            removed = deduplicate_calendar_by_source_url()
            if removed > 0:
                logger.info(f"Cleaned up {removed} duplicate records from calendar")

        # Step 1: Load research queue
        if not os.path.isfile(queue_path):
            logger.warning(f"Queue file not found: {queue_path}")
            return 0

        with open(queue_path, "r") as f:
            queue = json.load(f)
        items = queue.get("items", [])
        logger.info(f"Loaded {len(items)} items from research queue")

        if not items:
            logger.info("No research items to process")
            if self.notifier:
                dispatch_summary(self.notifier, [], 0)
            return 0

        # Step 2: Generate content drafts
        drafts = generate_batch(items, max_drafts=MAX_DRAFTS)

        if not drafts:
            logger.info("No content drafts generated this cycle")
            if self.notifier:
                dispatch_summary(self.notifier, [], len(items))
            return 0

        # Step 3-4: Save, add to calendar, move to pending_approval
        if not self.dry_run:
            save_drafts(drafts, DRAFTS_FILE)

            added = add_drafts(drafts)
            for rec in added:
                transition_status(rec.id, "pending_approval", note="Ready for review")
            logger.info(f"Added {len(added)} drafts to content calendar (pending approval)")

            # Step 5: Dispatch Telegram approval cards or auto-approve
            if self.notifier and not AUTO_APPROVE:
                # Manual approval mode — send interactive cards to Telegram
                print(f"[TELEGRAM] AUTO_APPROVE=False — sending approval cards "
                      f"for {len(added)} pending draft(s)")
                logger.info(f"AUTO_APPROVE=False — dispatching approval cards "
                            f"for {len(added)} drafts")
                for rec in added:
                    from apps.shared.approval_bot import build_content_preview
                    preview = build_content_preview(rec)
                    sent = send_telegram_approval_card(rec.id, preview)
                    if sent:
                        print(f"[TELEGRAM] Approval card dispatched for "
                              f"record {rec.id[:12]}…")
                    else:
                        print(f"[TELEGRAM ERROR] Approval card failed for "
                              f"record {rec.id[:12]}…")

            elif self.notifier and AUTO_APPROVE:
                # Auto-approve mode — transition straight to queued_for_posting
                print(f"[TELEGRAM] AUTO_APPROVE=True — auto-approving "
                      f"{len(added)} draft(s), skipping Telegram approval cards")
                logger.info(f"AUTO_APPROVE=True — auto-approving {len(added)} drafts "
                            f"(skipping Telegram approval dispatch)")
                for rec in added:
                    transition_status(
                        rec.id,
                        "queued_for_posting",
                        note="Auto-approved via AUTO_APPROVE env var",
                    )
                print(f"[TELEGRAM] Auto-approved {len(added)} item(s)")
        else:
            logger.info(f"[DRY RUN] Would save {len(drafts)} drafts and add {len(drafts)} to calendar")

        # Step 6: Send Telegram summary
        if self.notifier and not self.dry_run:
            dispatch_summary(self.notifier, drafts, len(items))

        logger.info(f"{self.name} pipeline completed — {len(drafts)} drafts generated")
        return len(drafts)

    async def start(self):
        """Continuously run generation cycles (daemon mode)."""
        logger.info(f"Starting {self.name} in daemon mode")
        while True:
            await self.run_once()
            logger.info(f"{self.name} sleeping 12 hours until next cycle...")
            await asyncio.sleep(12 * 3600)

    def stop(self):
        logger.info(f"Stopping {self.name}")


# ── CLI entry point ───────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Business OS — Content Agent (AI Content Generation Engine)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log actions without writing files or sending messages",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="Skip Telegram dispatch",
    )
    parser.add_argument(
        "--queue",
        default=QUEUE_FILE,
        help=f"Path to research queue JSON (default: {QUEUE_FILE})",
    )
    return parser.parse_args()


async def main():
    args = parse_args()
    agent = ContentAgent(
        enable_telegram=not args.no_telegram,
        dry_run=args.dry_run,
    )
    try:
        await agent.run_once(queue_path=args.queue)
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
        agent.stop()


if __name__ == "__main__":
    asyncio.run(main())
