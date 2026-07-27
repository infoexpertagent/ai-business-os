#!/usr/bin/env python3
"""
Publisher Agent — Automated Publishing Layer.

Master runner that:
    1. Checks the content calendar for items with status 'approved'.
    2. Validates against the deduplication engine (no double-posting).
    3. Routes to the correct platform publisher (X or Reddit).
    4. Transitions successfully posted items to 'published'.
    5. Logs failures for manual review.

Environment Overrides (take precedence over CLI flags):
    FORCE_PUBLISH=true        Auto-approve all awaiting/draft content and publish it.
    SKIP_DEDUPLICATION=true   Skip the deduplication check entirely.
    DRY_RUN=false             Explicitly force real publishing (negates --dry-run).
    LOG_LEVEL=debug           Enable verbose checkpoint logging.

Usage:
    python -m apps.publisher.main                       # publish all approved items
    python -m apps.publisher.main --dry-run             # simulate, no actual API calls
    python -m apps.publisher.main --force               # skip deduplication
    python -m apps.publisher.main --record-id RECORD_ID # publish one specific item
    FORCE_PUBLISH=true python -m apps.publisher.main    # auto-approve + publish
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


# ═══════════════════════════════════════════════════════════════════════════════
# Environment Variable Overrides
# ═══════════════════════════════════════════════════════════════════════════════

FORCE_PUBLISH = os.getenv("FORCE_PUBLISH", "").strip().lower() == "true"
# AUTO_APPROVE acts as an alias for FORCE_PUBLISH in the publisher
AUTO_APPROVE = os.getenv("AUTO_APPROVE", "").strip().lower() == "true"
SKIP_DEDUPLICATION_ENV = os.getenv("SKIP_DEDUPLICATION", "").strip().lower() == "true"
DRY_RUN_ENV_RAW = os.getenv("DRY_RUN", "").strip().lower()
# DRY_RUN=false explicitly means "do NOT dry-run"; DRY_RUN=true means dry-run
DRY_RUN_ENV_OVERRIDE = None  # None = no env override
if DRY_RUN_ENV_RAW == "true":
    DRY_RUN_ENV_OVERRIDE = True
elif DRY_RUN_ENV_RAW == "false":
    DRY_RUN_ENV_OVERRIDE = False

LOG_LEVEL = os.getenv("LOG_LEVEL", "info").strip().lower()


# ═══════════════════════════════════════════════════════════════════════════════
# Checkpoint Logging
# ═══════════════════════════════════════════════════════════════════════════════

CHECKPOINT_ICONS = {
    "fetch":     "🔍",
    "generate":  "🤖",
    "telegram":  "📱",
    "playwright":"🌐",
    "publish":   "🚀",
    "confirm":   "✅",
    "error":     "❌",
    "dedup":     "🔄",
    "route":     "📋",
}

VERBOSE = LOG_LEVEL in ("debug", "verbose")


def log_checkpoint(stage: str, message: str, detail: str = ""):
    """
    Emit a visually prominent checkpoint log line with a stage icon.

    Args:
        stage: One of the CHECKPOINT_ICONS keys.
        message: Short description of what is happening.
        detail: Optional supplementary info (record IDs, URLs, etc.).
    """
    icon = CHECKPOINT_ICONS.get(stage, "📌")
    sep = "=" * 16
    logger.info(f"{sep} {icon} CHECKPOINT: {stage.upper()} {sep}")
    logger.info(f"  {message}")
    if detail:
        # Indent multi-line detail for readability
        for line in detail.split("\n"):
            logger.info(f"  | {line}")
    logger.info(f"{'=' * 48}")
    sys.stdout.flush()  # Ensure output appears immediately in CI/terminal


# ═══════════════════════════════════════════════════════════════════════════════
# Auto-approval (FORCE_PUBLISH)
# ═══════════════════════════════════════════════════════════════════════════════


def auto_approve_all() -> int:
    """
    Transition ALL draft_generated + awaiting_approval items to approved.

    Called when FORCE_PUBLISH=true, bypassing the Telegram approval waiting loop
    so that manually triggered runs publish immediately.

    Returns:
        Number of items auto-approved.
    """
    log_checkpoint("telegram", "FORCE_PUBLISH enabled — auto-approving all content")
    count = 0
    for status in ("awaiting_approval", "draft_generated"):
        records = get_records(status=status)
        for record in records:
            result = transition_status(
                record.id,
                "approved",
                note="Force-approved via FORCE_PUBLISH env var",
            )
            if result is not None:
                count += 1
                logger.info(f"  ✅ Auto-approved {record.id[:8]}... "
                            f"({record.content_type} → {record.target_platform})")
            else:
                logger.warning(f"  ⚠️  Could not transition {record.id[:8]}... "
                               f"(current status: {record.status})")

    logger.info(f"Auto-approved {count} items total")
    return count


def auto_generate_and_queue() -> int:
    """
    Generate fresh content from the research queue and queue it for posting.

    This is the on-the-fly LLM generation path used when FORCE_PUBLISH is set
    and there are no pending or draft items. It loads unpublished research items,
    generates platform-optimised content, and transitions it straight to
    approved.

    Returns:
        Number of items generated and queued.
    """
    log_checkpoint("generate", "Generating fresh content on the fly (LLM path)")

    from apps.content.generator import generate_batch, load_drafts
    from apps.content.queue_manager import add_drafts

    # 1. Load research queue items that haven't been drafted yet
    #    (try the content queue file first, fall back to saved drafts)
    queue_path = os.path.join(PROJECT_ROOT, "data", "content_queue.json")
    items = []
    if os.path.isfile(queue_path):
        import json
        try:
            with open(queue_path) as f:
                queue_data = json.load(f)
            items = queue_data.get("items", [])
            log_checkpoint("fetch",
                           f"Loaded {len(items)} items from research queue",
                           f"Source: {queue_path}")
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Could not read research queue: {e}")

    # Also try previously saved drafts
    saved_drafts = load_drafts()
    if saved_drafts:
        log_checkpoint("fetch",
                       f"Loaded {len(saved_drafts)} previously saved drafts",
                       f"Source: data/content_drafts.json")

    if not items and not saved_drafts:
        logger.warning("No research items or saved drafts available for generation")
        return 0

    # 2. Generate content drafts via LLM (or template fallback)
    drafts = generate_batch(items, max_drafts=15)
    if not drafts:
        logger.warning("LLM generation produced no content drafts")
        return 0

    log_checkpoint("generate",
                   f"LLM/template generation produced {len(drafts)} drafts",
                   detail="\n".join(
                       f"  [{d.content_type}] → {d.target_platform}: {d.source_item_title[:60]}"
                       for d in drafts[:10]
                   ))

    # 3. Add to content calendar and auto-approve
    added = add_drafts(drafts)
    log_checkpoint("fetch",
                   f"Added {len(added)} new drafts to content calendar",
                   detail=f"Total drafts generated: {len(drafts)}, new: {len(added)}")

    approved = 0
    for record in added:
        # Skip straight to approved (bypass approval loop)
        result = transition_status(
            record.id,
            "approved",
            note="Auto-generated and approved via FORCE_PUBLISH",
        )
        if result is not None:
            approved += 1

    logger.info(f"Generated and queued {approved} fresh items for publishing")
    return approved


# ═══════════════════════════════════════════════════════════════════════════════
# Playwright Integration
# ═══════════════════════════════════════════════════════════════════════════════


def publish_via_playwright(
    title: str,
    body: str,
    subreddit: str,
    dry_run: bool = False,
) -> Tuple[bool, str]:
    """
    Publish a Reddit post using Playwright headless browser automation.

    This is an alternative to the PRAW/REST publishers, useful when API
    credentials are unavailable or when browser-based posting is preferred.

    Args:
        title: Post title.
        body: Post body (Markdown).
        subreddit: Target subreddit name.
        dry_run: Simulate without launching browser.

    Returns:
        Tuple of (success, url_or_error).
    """
    log_checkpoint("playwright",
                   f"Launching Playwright browser automation for Reddit",
                   detail=f"Subreddit: r/{subreddit} | "
                          f"Title: {title[:60]}... | "
                          f"Body: {len(body)} chars")

    if dry_run:
        logger.info("[DRY RUN] Would launch Playwright browser and submit post")
        return True, f"dry-playwright:r/{subreddit}"

    # Dynamic import so Playwright is only required when this path is used
    try:
        from apps.publishing.reddit_bot import publish_to_reddit
    except ImportError as e:
        logger.error(f"Playwright Reddit bot module not available: {e}")
        logger.info("Falling back to PRAW/REST Reddit publisher")
        return False, f"Playwright not available: {e}"

    try:
        success = publish_to_reddit(subreddit, title, body)
        if success:
            log_checkpoint("confirm",
                           f"✅ Playwright post published to r/{subreddit}",
                           detail=f"Title: {title[:60]}...")
            return True, f"https://reddit.com/r/{subreddit}/"
        else:
            log_checkpoint("error",
                           f"❌ Playwright submission failed for r/{subreddit}",
                           detail="Check browser logs for details")
            return False, "Playwright submission returned failure"
    except Exception as e:
        log_checkpoint("error",
                       f"❌ Playwright exception for r/{subreddit}",
                       detail=str(e))
        return False, str(e)


# ═══════════════════════════════════════════════════════════════════════════════
# Platform Dispatchers
# ═══════════════════════════════════════════════════════════════════════════════


def _publish_to_x(record: ContentRecord, dry_run: bool) -> Tuple[bool, str]:
    """Route a content record to the X publisher based on content_type."""
    log_checkpoint("route",
                   f"Routing to X publisher",
                   detail=f"Content type: {record.content_type} | "
                          f"Chars: {len(record.post_body)}")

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

    log_checkpoint("route",
                   f"Routing to Reddit publisher",
                   detail=f"Subreddit: r/{subreddit} | "
                          f"Title: {title[:60]}...")

    # Prefer Playwright if REDDIT_COOKIES_JSON is set; fall back to PRAW
    cookies_json = os.getenv("REDDIT_COOKIES_JSON", "")
    if cookies_json and not dry_run:
        log_checkpoint("playwright",
                       "REDDIT_COOKIES_JSON detected — using Playwright browser path")
        return publish_via_playwright(
            title=title,
            body=record.post_body,
            subreddit=subreddit,
            dry_run=dry_run,
        )

    # Default PRAW/REST path
    return post_to_reddit(
        title=title,
        body=record.post_body,
        subreddit_name=subreddit,
        dry_run=dry_run,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Publishing Pipeline
# ═══════════════════════════════════════════════════════════════════════════════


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

    log_checkpoint("fetch",
                   f"Processing content record",
                   detail=f"Record ID: {record.id[:16]}... | "
                          f"Platform: {record.target_platform} | "
                          f"Type: {record.content_type} | "
                          f"Title: {record.source_item_title[:60]} | "
                          f"Body: {len(record.post_body)} chars")

    # 1. Deduplication check (skip if already published)
    if not force:
        ch = hash_content(record.post_body, record.id)
        log_checkpoint("dedup",
                       "Checking deduplication history",
                       detail=f"Hash: {ch} | Platform: {record.target_platform}")

        if is_duplicate(ch, record.target_platform):
            logger.info(f"DUPLICATE SKIP: {record.id} already published to {record.target_platform}")
            result["skipped"] = True
            result["error"] = "Duplicate - already published"
            return result
        else:
            logger.info(f"Dedup OK: {record.id} is fresh for {record.target_platform}")
    else:
        log_checkpoint("dedup",
                       "Deduplication check SKIPPED (--force or env override)",
                       detail=f"force={force}, "
                              f"SKIP_DEDUPLICATION={SKIP_DEDUPLICATION_ENV}, "
                              f"FORCE_PUBLISH={FORCE_PUBLISH}")

    # 2. Route to platform publisher
    log_checkpoint("publish",
                   f"Dispatching to platform: {record.target_platform}",
                   detail=f"dry_run={dry_run}")

    if record.target_platform == "x":
        success, url_or_error = _publish_to_x(record, dry_run)
    elif record.target_platform == "reddit":
        success, url_or_error = _publish_to_reddit(record, dry_run)
    else:
        result["error"] = f"Unknown platform: {record.target_platform}"
        log_checkpoint("error",
                       f"Unknown platform",
                       detail=record.target_platform)
        return result

    result["success"] = success
    result["url"] = url_or_error if success else ""

    if not success:
        result["error"] = url_or_error
        log_checkpoint("error",
                       f"FAILED: {record.id[:8]}... -> {record.target_platform}",
                       detail=url_or_error)
        return result

    log_checkpoint("confirm",
                   f"✅ Successfully published",
                   detail=f"URL: {result['url']} | "
                          f"Platform: {record.target_platform} | "
                          f"Type: {record.content_type}")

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
    Publish all items currently approved for posting (status = approved).

    Args:
        dry_run: Simulate without API calls.
        max_items: Maximum items to publish this cycle.
        force: Skip deduplication check.
        platform_filter: Optional "x" or "reddit" filter.

    Returns:
        List of result dicts.
    """
    log_checkpoint("fetch",
                   "Fetching approved content from calendar",
                   detail=f"max_items={max_items}, "
                          f"dry_run={dry_run}, "
                          f"force={force}, "
                          f"platform_filter={platform_filter or 'all'}")

    # Only process records with status 'approved' (ready to publish)
    records = get_records(status="approved", limit=max_items)

    if platform_filter:
        records = [r for r in records if r.target_platform == platform_filter]

    if not records:
        logger.info("No items approved for posting")
        return []

    logger.info(f"Found {len(records)} items approved for posting")
    if VERBOSE:
        for r in records:
            logger.info(f"  Queued: [{r.content_type}] -> {r.target_platform}: "
                        f"{r.source_item_title[:60]}...")

    results: List[dict] = []
    for record in records:
        result = publish_record(record, dry_run=dry_run, force=force)
        results.append(result)

    # Summary
    successes = [r for r in results if r["success"]]
    skips = [r for r in results if r["skipped"]]
    failures = [r for r in results if not r["success"] and not r["skipped"]]

    summary_detail = (
        f"✅ Published: {len(successes)}\n"
        f"⏭️  Skipped (duplicate): {len(skips)}\n"
        f"❌ Failed: {len(failures)}"
    )
    log_checkpoint("confirm",
                   f"Publishing cycle complete",
                   detail=summary_detail)

    logger.info(
        f"Publishing cycle complete: "
        f"{len(successes)} published, {len(skips)} skipped (duplicate), "
        f"{len(failures)} failed"
    )
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Telegram Notification
# ═══════════════════════════════════════════════════════════════════════════════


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


# ═══════════════════════════════════════════════════════════════════════════════
# Approval Notification Dispatch (non-auto-approve path)
# ═══════════════════════════════════════════════════════════════════════════════


_STATUS_EMOJI = {
    "research_found": "🔍",
    "draft_generated": "📝",
    "awaiting_approval": "⏳",
    "approved": "✅",
    "rejected": "❌",
    "published": "🚀",
    "scheduled": "📅",
    "archived": "🗄️",
}


def _build_approval_preview(record) -> str:
    """Build an HTML-formatted content preview for Telegram approval cards."""
    body = record.post_body
    # Telegram supports up to ~4096 chars per message; reserve ~500 for the
    # surrounding metadata so we can safely show the full body in most cases.
    MAX_BODY_DISPLAY = 3500
    truncated = len(body) > MAX_BODY_DISPLAY
    display = body[:MAX_BODY_DISPLAY] + "…" if truncated else body

    emoji = _STATUS_EMOJI.get(record.status, "📌")
    label = record.status.replace("_", " ").title()

    lines = [
        f"<b>📄 Content for Review</b>",
        f"<i>{record.content_type.replace('_', ' ').title()}</i>"
        f"  →  <i>{record.target_platform}</i>\n",
        f"<b>Source:</b> {record.source_item_title}",
        f"<b>Status:</b> {emoji}  {label}",
        "",
        f"<code>{display}</code>",
    ]
    if truncated:
        lines.append(
            "<i>… (content exceeds Telegram display limit — "
            "view full record in the content calendar)</i>"
        )

    return "\n".join(lines)


def send_approval_notifications(max_items: int = 10) -> int:
    """
    Send Telegram approval cards for all draft_generated + awaiting_approval items.

    Called when AUTO_APPROVE is False, so that operators can review and
    approve content via Telegram inline buttons before it gets published.

    Fixes the "silent exit" problem: if the queue contains valid drafts,
    approval cards are dispatched *before* the publishing pipeline runs.

    Returns:
        Number of approval cards successfully sent.
    """
    from apps.content.queue_manager import get_pending_and_draft
    from apps.shared.telegram import send_telegram_approval_card

    pending = get_pending_and_draft(limit=max_items)
    if not pending:
        logger.info("No draft_generated or awaiting_approval items to send for approval")
        return 0

    log_checkpoint(
        "telegram",
        f"Found {len(pending)} draft/awaiting items — sending approval cards",
        detail="AUTO_APPROVE=False, sending cards for operator review",
    )

    sent = 0
    for record in pending:
        logger.info(
            f"[PUBLISHER] Sending Telegram approval card for item id: {record.id}"
        )
        preview = _build_approval_preview(record)
        if send_telegram_approval_card(record.id, preview):
            sent += 1
            logger.info(f"  ✅ Approval card sent for {record.id[:12]}...")
        else:
            logger.warning(
                f"  ⚠️  Failed to send approval card for {record.id[:12]}..."
            )

    if sent:
        logger.info(f"Sent {sent}/{len(pending)} approval cards via Telegram")
    else:
        logger.warning(
            f"Failed to send {len(pending) - sent}/{len(pending)} "
            f"approval cards"
        )
    return sent


# ═══════════════════════════════════════════════════════════════════════════════
# Publisher Agent
# ═══════════════════════════════════════════════════════════════════════════════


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
            log_checkpoint("telegram",
                           "Sending publish summary via Telegram",
                           detail=f"Chat ID: {os.getenv('TELEGRAM_CHAT_ID', 'not set')}")
            summary = build_publish_summary(results)
            self.notifier.send_message(summary)
            log_checkpoint("telegram",
                           "Telegram summary sent",
                           detail=f"{len(results)} items reported")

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


# ═══════════════════════════════════════════════════════════════════════════════
# Telegram Callback Processing
# ═══════════════════════════════════════════════════════════════════════════════


def process_telegram_callback(
    callback_data: str,
    callback_query_id: str = "",
    chat_id: str = "",
    message_id: int = 0,
    auto_publish: bool = True,
) -> dict:
    """
    Process a Telegram approval callback and update the content lifecycle.

    This is the publisher-level entry point for handling inline button
    clicks from Telegram approval cards.  It delegates to the shared
    telegram module's callback processor and optionally edits the
    Telegram message.

    Args:
        callback_data: Raw callback data string
                       (e.g. ``"approve_74aedbfc4ea6c2b8"``).
        callback_query_id: The callback query ID (for answering).
        chat_id: Chat ID where the message lives.
        message_id: Message ID to edit.
        auto_publish: If True, auto-publish on approve.

    Returns:
        Dict with action result (see ``telegram.process_approval_callback``).
    """
    # If we have full callback details, use the full-flow handler
    if callback_query_id and chat_id and message_id:
        from apps.shared.telegram import handle_telegram_approval_callback
        return handle_telegram_approval_callback(
            callback_query_id=callback_query_id,
            chat_id=chat_id,
            message_id=message_id,
            callback_data=callback_data,
            auto_publish=auto_publish,
        )

    # Otherwise just process the action without Telegram API calls
    from apps.shared.telegram import process_approval_callback
    return process_approval_callback(callback_data, auto_publish=auto_publish)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════════════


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
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate fresh content from research queue and publish it",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose checkpoint logging",
    )
    parser.add_argument(
        "--process-callback",
        default=None,
        help="Process a Telegram callback data string (e.g. 'approve_<id>')",
    )
    parser.add_argument(
        "--callback-chat-id",
        default=None,
        help="Chat ID for --process-callback (defaults to TELEGRAM_CHAT_ID)",
    )
    parser.add_argument(
        "--callback-msg-id",
        type=int,
        default=0,
        help="Message ID for --process-callback (message to edit on approve/reject)",
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    # ── Environment variable overrides (take precedence over CLI flags) ─────────
    effective_dry_run = args.dry_run
    if DRY_RUN_ENV_OVERRIDE is not None:
        effective_dry_run = DRY_RUN_ENV_OVERRIDE
        logger.info(f"DRY_RUN env var override: dry_run={effective_dry_run}")

    effective_force = args.force or SKIP_DEDUPLICATION_ENV or FORCE_PUBLISH or AUTO_APPROVE
    if effective_force and not args.force:
        sources = []
        if FORCE_PUBLISH:
            sources.append("FORCE_PUBLISH")
        if AUTO_APPROVE:
            sources.append("AUTO_APPROVE")
        if SKIP_DEDUPLICATION_ENV:
            sources.append("SKIP_DEDUPLICATION")
        logger.info(f"Force mode activated via env var override: {', '.join(sources)}")

    # ── Process a Telegram callback (no publishing) ──────────────────────────
    if args.process_callback:
        callback_chat = args.callback_chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
        log_checkpoint(
            "telegram",
            "Processing Telegram approval callback",
            detail=f"callback_data={args.process_callback[:40]}... | "
                   f"chat_id={callback_chat} | msg_id={args.callback_msg_id}",
        )
        result = process_telegram_callback(
            callback_data=args.process_callback,
            callback_query_id="",
            chat_id=callback_chat,
            message_id=args.callback_msg_id,
            auto_publish=True,
        )
        status = "✅" if result.get("success") else "❌"
        print(f"{status} Callback result: {result.get('action', 'error')} "
              f"- {result.get('new_text', result.get('error', 'unknown'))}")
        return

    if args.verbose or VERBOSE:
        logger.info("Verbose diagnostic logging enabled")
        logger.info(f"  FORCE_PUBLISH       = {FORCE_PUBLISH}")
        logger.info(f"  AUTO_APPROVE        = {AUTO_APPROVE}")
        logger.info(f"  SKIP_DEDUPLICATION  = {SKIP_DEDUPLICATION_ENV}")
        logger.info(f"  DRY_RUN env         = {DRY_RUN_ENV_RAW or '(not set)'}")
        logger.info(f"  LOG_LEVEL           = {LOG_LEVEL}")
        logger.info(f"  Effective dry_run   = {effective_dry_run}")
        logger.info(f"  Effective force     = {effective_force}")

    # ── Auto-approve when FORCE_PUBLISH or AUTO_APPROVE is set ──────────────────
    if FORCE_PUBLISH or AUTO_APPROVE:
        flag = "FORCE_PUBLISH" if FORCE_PUBLISH else "AUTO_APPROVE"
        log_checkpoint("telegram",
                       f"{flag}=true detected — bypassing approval loop",
                       detail="All draft_generated + awaiting_approval items will be auto-approved")

        count = auto_approve_all()

        # If nothing was pending/draft, optionally generate fresh content
        if count == 0 and args.generate:
            log_checkpoint("generate",
                           "No existing content to approve — generating fresh content",
                           detail="--generate flag is set, calling LLM generator")
            generated = auto_generate_and_queue()
            if generated == 0:
                logger.warning("No content was generated or queued — nothing to publish")
                return
        elif count == 0:
            logger.info("No pending/draft items found to auto-approve. "
                        "Use --generate to create fresh content from the research queue.")
    elif args.generate:
        # --generate without FORCE_PUBLISH/AUTO_APPROVE: just generate and queue (no auto-approve)
        log_checkpoint("generate",
                       "Generating fresh content (--generate flag)",
                       detail="Items will be added as drafts for manual approval")
        generated = auto_generate_and_queue()
        if generated == 0:
            logger.warning("No content was generated")
            return

    # ── Send approval cards for awaiting_approval/draft_generated items ──
    # This ensures drafts are surfaced for operator review BEFORE the publishing
    # pipeline runs, preventing a premature exit when there are valid drafts.
    if not FORCE_PUBLISH and not AUTO_APPROVE:
        approval_sent = send_approval_notifications(max_items=args.max)
        if approval_sent > 0:
            logger.info(
                f"Dispatched {approval_sent} approval card(s) — "
                f"operators can approve via Telegram inline buttons"
            )

    # ── Run the publishing pipeline ─────────────────────────────────────────────
    agent = PublisherAgent(
        dry_run=effective_dry_run,
        enable_telegram=not args.no_telegram,
    )

    try:
        if args.record_id:
            log_checkpoint("fetch",
                           "Single-record publish mode",
                           detail=f"record_id={args.record_id}")
            record = get_record_by_id(args.record_id)
            if record is None:
                log_checkpoint("error",
                               f"Record not found: {args.record_id}")
                return
            result = publish_record(record, dry_run=effective_dry_run, force=effective_force)
            status = "✅" if result["success"] else "❌"
            print(f"{status} {result.get('url', result.get('error', 'unknown'))}")
        else:
            results = agent.run_once(
                max_items=args.max,
                force=effective_force,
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
