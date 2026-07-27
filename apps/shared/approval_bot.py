#!/usr/bin/env python3
"""
Telegram Interactive Approval Bot — Handles content approval workflows
via inline button callbacks.

Provides:
    - Inline buttons: ✅ Approve | ❌ Reject | 🔄 Regenerate | ✏️ Edit
    - Polling loop to listen for button callbacks
    - State transition via queue_manager
    - Live message updates showing current status
    - Edit support via reply-to-message flow

Usage:
    python -m apps.shared.approval_bot                    # start polling daemon
    python -m apps.shared.approval_bot --send-pending     # send pending items once
"""

import argparse
import asyncio
import json
import os
import sys
from typing import Dict, Optional, Tuple

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

from apps.content.generator import generate_content, load_drafts
from apps.content.queue_manager import (
    ContentRecord,
    transition_status,
    get_record_by_id,
    update_record_body,
    get_pending_approval,
    get_pending_and_draft,
    get_records,
    VALID_TRANSITIONS,
)
from apps.shared.logger import app_logger

# ── Auto-publish on approval ──────────────────────────────────────────────────
AUTO_PUBLISH_ON_APPROVE = os.getenv("AUTO_PUBLISH_ON_APPROVE", "").strip().lower() == "true"
"""When True, approved content is immediately published to the target platform."""

logger = app_logger.bind(module="approval_bot")

# ── Constants ─────────────────────────────────────────────────────────────────

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
ALLOWED_CHAT_IDS_ENV = os.getenv("TELEGRAM_APPROVAL_CHAT_IDS", "")

# Callback data prefix format: "action_record_id"  e.g. "approve_74aedbfc4ea6c2b8"
CB_APPROVE = "approve"
CB_REJECT = "reject"
CB_REGENERATE = "rgn"
CB_EDIT = "edt"

# In-memory store: user_id -> record_id for pending edits
_pending_edits: Dict[int, str] = {}

# ── Helpers ──────────────────────────────────────────────────────────────────


def parse_action(action: str) -> str:
    """Map callback prefix to human-readable action name."""
    return {
        CB_APPROVE: "approve",
        CB_REJECT: "reject",
        CB_REGENERATE: "regenerate",
        CB_EDIT: "edit",
    }.get(action, "unknown")


def callback_data(action_prefix: str, record_id: str) -> str:
    """Build callback data string (underscore separator for 64-byte limit)."""
    return f"{action_prefix}_{record_id}"


def parse_callback_data(data: str) -> Tuple[str, str]:
    """
    Parse callback data into (action, record_id).

    Format: ``"action_record_id"``  e.g. ``"approve_74aedbfc4ea6c2b8"``
    """
    parts = data.split("_", 1)
    if len(parts) != 2:
        return ("unknown", "")
    return (parse_action(parts[0]), parts[1])


def status_emoji(status: str) -> str:
    return {
        "research_found": "🔍",
        "draft_generated": "📝",
        "awaiting_approval": "⏳",
        "approved": "✅",
        "rejected": "❌",
        "published": "🚀",
        "scheduled": "📅",
        "archived": "🗄️",
    }.get(status, "📌")


def status_label(status: str) -> str:
    return status.replace("_", " ").title()


# ── Message Formatting ──────────────────────────────────────────────────────


def build_content_preview(record: ContentRecord) -> str:
    """Build an HTML-formatted content preview for the approval message."""
    body = record.post_body
    # Telegram supports up to ~4096 chars per message; reserve ~500 for the
    # surrounding metadata so we can safely show the full body in most cases.
    MAX_BODY_DISPLAY = 3500
    truncated = len(body) > MAX_BODY_DISPLAY
    display = body[:MAX_BODY_DISPLAY] + "…" if truncated else body

    lines = [
        f"<b>📄 Content for Review</b>",
        f"<i>{record.content_type.replace('_', ' ').title()}</i>"
        f"  →  <i>{record.target_platform}</i>\n",
        f"<b>Source:</b> {record.source_item_title}",
        f"<b>Status:</b> {status_emoji(record.status)}  {status_label(record.status)}",
        "",
        f"<code>{display}</code>",
    ]

    if truncated:
        lines.append(
            "<i>… (content exceeds Telegram display limit — "
            "view full record in the content calendar)</i>"
        )

    char_count = record.metadata.get("char_count", len(record.post_body))
    word_count = record.metadata.get("word_count", len(record.post_body.split()))
    lines.append(f"\n{char_count} chars · {word_count} words · {record.id[:8]}…")
    return "\n".join(lines)


def build_status_update(record: ContentRecord) -> str:
    """Build a compact status-update message (edits the original)."""
    return (
        f"<b>📄 Content Update</b>\n"
        f"<i>{record.content_type.replace('_', ' ').title()} → {record.target_platform}</i>\n\n"
        f"<b>Status:</b> {status_emoji(record.status)}  {status_label(record.status)}\n"
        f"<b>Source:</b> {record.source_item_title}\n"
        f"{('📎 ' + record.approval_note) if record.approval_note else ''}"
    )


# ── Inline Keyboard ──────────────────────────────────────────────────────────


def build_approval_keyboard(record_id: str) -> InlineKeyboardMarkup:
    """Build the four-button inline keyboard for approval actions."""
    keyboard = [
        [
            InlineKeyboardButton("✅ Approve", callback_data=callback_data(CB_APPROVE, record_id)),
            InlineKeyboardButton("❌ Reject", callback_data=callback_data(CB_REJECT, record_id)),
        ],
        [
            InlineKeyboardButton("🔄 Regenerate", callback_data=callback_data(CB_REGENERATE, record_id)),
            InlineKeyboardButton("✏️ Edit", callback_data=callback_data(CB_EDIT, record_id)),
        ],
    ]
    return InlineKeyboardMarkup(keyboard)


def build_disabled_keyboard(record_id: str, status: str) -> InlineKeyboardMarkup:
    """Build a keyboard with only disabled buttons (after action taken)."""
    label = status_label(status)
    emoji = status_emoji(status)
    keyboard = [[InlineKeyboardButton(f"{emoji} {label} — no further actions", callback_data="done")]]
    return InlineKeyboardMarkup(keyboard)


# ── Bot Handlers ─────────────────────────────────────────────────────────────


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle inline button callbacks: approve, reject, regenerate, edit."""
    query = update.callback_query
    await query.answer()

    # Ignore "done" dummy callbacks
    if query.data == "done":
        return

    action, record_id = parse_callback_data(query.data)
    if action == "unknown":
        await query.edit_message_text("⚠️ Unknown action. Please try again.")
        return

    record = get_record_by_id(record_id)
    if record is None:
        await query.edit_message_text(f"⚠️ Content record `{record_id[:8]}…` not found.")
        return

    # ── Approve → transitions to 'approved', triggers auto-publish if enabled ──
    if action == "approve":
        result = transition_status(record_id, "approved", note="Approved via Telegram")
        if result:
            message = "✅ Approved — Status: Approved"
            if AUTO_PUBLISH_ON_APPROVE:
                # Reload the record to get the updated status
                updated_record = get_record_by_id(record_id)
                if updated_record:
                    publish_msg = await _publish_record_now(updated_record)
                    message += f"\n{publish_msg}"
                else:
                    message += "\n⚠️ Could not reload record for publishing"
            await _update_message_after_action(query, result, message)
        else:
            await query.edit_message_text(
                f"⚠️ Could not approve. Current status: {record.status}"
            )

    # ── Reject ──────────────────────────────────────────────────────────
    elif action == "reject":
        result = transition_status(record_id, "rejected", note="Rejected via Telegram")
        if result:
            await _update_message_after_action(query, result, "❌ Rejected — moved to rejected")
        else:
            await query.edit_message_text(
                f"⚠️ Could not reject. Current status: {record.status}"
            )

    # ── Regenerate ──────────────────────────────────────────────────────
    elif action == "regenerate":
        await _handle_regenerate(query, context, record)

    # ── Edit ────────────────────────────────────────────────────────────
    elif action == "edit":
        await _handle_edit(query, context, record)


async def _update_message_after_action(
    query, result: ContentRecord, action_text: str
):
    """Update the Telegram message after a successful action with disabled buttons."""
    status_msg = build_status_update(result)
    full_msg = f"{action_text}\n\n{status_msg}"
    disabled_kb = build_disabled_keyboard(result.id, result.status)
    try:
        await query.edit_message_text(
            text=full_msg,
            parse_mode="HTML",
            reply_markup=disabled_kb,
        )
    except Exception as e:
        logger.warning(f"Failed to edit message: {e}")


async def _handle_regenerate(query, context, record: ContentRecord):
    """Handle regenerate: create new draft from source, archive old."""
    # Build a minimal research item from the record's metadata
    item = {
        "title": record.source_item_title,
        "summary": record.source_item_summary,
        "category": record.source_item_category,
        "url": record.source_item_url,
        "metrics": {"relevance": 0.7, "virality": 0.6, "authority": 0.6},
    }

    # Generate new version
    try:
        new_draft = generate_content(item, content_type=record.content_type)
    except Exception as e:
        logger.error(f"Regeneration failed: {e}")
        await query.edit_message_text(
            f"⚠️ Regeneration failed: {e}\n\nOriginal content preserved."
        )
        return

    if new_draft is None:
        await query.edit_message_text(
            "⚠️ Regeneration produced no output. Original content preserved."
        )
        return

    # Archive old record
    transition_status(record.id, "archived", note="Replaced by regeneration")

    # Add new draft to calendar as awaiting_approval
    from apps.content.queue_manager import add_drafts
    added = add_drafts([new_draft])
    if added:
        new_record = added[0]
        # Move to awaiting_approval immediately
        transition_status(new_record.id, "awaiting_approval", note="Regenerated via Telegram")
        new_record = get_record_by_id(new_record.id)

        # Send the new version
        preview = build_content_preview(new_record)
        keyboard = build_approval_keyboard(new_record.id)
        try:
            await query.edit_message_text(
                text=preview,
                parse_mode="HTML",
                reply_markup=keyboard,
            )
        except Exception as e:
            logger.warning(f"Failed to edit message with regenerated content: {e}")
    else:
        await query.edit_message_text("⚠️ Could not add regenerated draft to calendar.")


async def _handle_edit(query, context, record: ContentRecord):
    """Handle edit: prompt user to reply with edited text."""
    user_id = query.from_user.id
    _pending_edits[user_id] = record.id

    await query.edit_message_text(
        text=(
            f"✏️ <b>Edit mode enabled</b>\n\n"
            f"Reply to <b>this message</b> with your edited version of:\n"
            f"<i>{record.source_item_title}</i>\n\n"
            f"Current content ({record.content_type}):\n"
            f"<code>{record.post_body[:300]}</code>\n\n"
            f"⏳ Waiting for your reply… (or send /cancel to abort)"
        ),
        parse_mode="HTML",
    )


async def _publish_record_now(record: ContentRecord) -> str:
    """
    Immediately publish an approved content record to its target platform.

    Called by the approve handler when ``AUTO_PUBLISH_ON_APPROVE`` is True.
    Imports the publisher pipeline on demand to avoid circular imports.

    Returns:
        A short status message (HTML-safe) describing the result.
    """
    try:
        from apps.publisher.main import publish_record
        # Run the synchronous publisher in a thread to avoid blocking the bot
        result = await asyncio.to_thread(
            publish_record,
            record,
            dry_run=False,
            force=False,
        )
        if result.get("success"):
            url = result.get("url", "")
            platform = result.get("platform", "unknown")
            logger.info(f"Auto-published {record.id[:12]}... to {platform}: {url}")
            return f"🚀 <b>Published to {platform}</b>: <a href=\"{url}\">View</a>"
        elif result.get("skipped"):
            logger.info(f"Auto-publish skipped for {record.id[:12]}... (duplicate)")
            return "⏭️ <b>Already published</b> (duplicate)"
        else:
            error = result.get("error", "Unknown error")
            logger.error(f"Auto-publish failed for {record.id[:12]}...: {error}")
            return f"❌ <b>Publish failed</b>: {error[:100]}"
    except Exception as e:
        logger.error(f"Auto-publish exception for {record.id[:12]}...: {e}")
        return f"❌ <b>Publish error</b>: {str(e)[:100]}"


async def handle_edit_reply(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle a user's reply with edited content text."""
    user_id = update.effective_user.id
    if user_id not in _pending_edits:
        return  # Not expecting an edit from this user

    record_id = _pending_edits.pop(user_id)
    new_text = update.message.text.strip()

    if not new_text or len(new_text) < 10:
        await update.message.reply_text(
            "⚠️ Edited content must be at least 10 characters. Edit cancelled.",
        )
        return

    result = update_record_body(record_id, new_text)
    if result is None:
        await update.message.reply_text("⚠️ Could not update record. It may have been deleted.")
        return

    # Send the updated version for re-review
    preview = build_content_preview(result)
    keyboard = build_approval_keyboard(result.id)
    await update.message.reply_text(
        text=(
            f"✅ <b>Content updated!</b>\n\n"
            f"Status reset to {status_emoji('draft_generated')} Draft Generated for re-review.\n"
            f"{preview}"
        ),
        parse_mode="HTML",
        reply_markup=keyboard,
    )
    logger.info(f"Record {record_id} edited by user {user_id}")


async def handle_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Cancel a pending edit operation."""
    user_id = update.effective_user.id
    if user_id in _pending_edits:
        record_id = _pending_edits.pop(user_id)
        record = get_record_by_id(record_id)
        if record:
            preview = build_content_preview(record)
            keyboard = build_approval_keyboard(record.id)
            await update.message.reply_text(
                text=f"❌ Edit cancelled. Returning to review:\n\n{preview}",
                parse_mode="HTML",
                reply_markup=keyboard,
            )
        else:
            await update.message.reply_text("❌ Edit cancelled.")
    else:
        await update.message.reply_text("No active edit to cancel.")


# ── Commands ─────────────────────────────────────────────────────────────────


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /start command."""
    await update.message.reply_text(
        "🤖 <b>AI Business OS — Approval Bot</b>\n\n"
        "I handle content approval workflows via inline buttons.\n\n"
        "Commands:\n"
        "/pending — List items awaiting approval\n"
        "/stats — Content calendar statistics\n"
        "/cancel — Cancel an in-progress edit\n"
        "/help — This message",
        parse_mode="HTML",
    )


async def pending_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """List all pending approval items."""
    pending = get_pending_approval()
    if not pending:
        await update.message.reply_text("✅ No items pending approval.")
        return

    lines = [f"<b>⏳ Pending Approval ({len(pending)} items)</b>\n"]
    for i, rec in enumerate(pending[:10], 1):
        lines.append(
            f"{i}. {status_emoji(rec.status)} "
            f"<b>{rec.content_type.replace('_', ' ').title()}</b>"
            f" → {rec.target_platform}\n"
            f"   <i>{rec.source_item_title[:80]}</i>\n"
            f"   ID: <code>{rec.id[:12]}…</code>"
        )
    if len(pending) > 10:
        lines.append(f"\n… and {len(pending) - 10} more")

    await update.message.reply_text("\n".join(lines), parse_mode="HTML")


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show content calendar statistics."""
    from apps.content.queue_manager import get_stats as qm_stats
    stats = qm_stats()
    lines = [
        "<b>📊 Content Calendar Stats</b>\n",
        f"<b>Total:</b> {stats['total']}",
    ]
    if stats.get("by_status"):
        lines.append("\n<b>By Status:</b>")
        for status, count in sorted(stats["by_status"].items()):
            lines.append(f"  {status_emoji(status)} {status_label(status)}: {count}")
    await update.message.reply_text("\n".join(lines), parse_mode="HTML")


# ── Public API: Send for Approval ────────────────────────────────────────────


async def _send_approval_for_record(
    app: Application,
    chat_id: str,
    record: ContentRecord,
) -> bool:
    """Send a single content record as an approval message with inline buttons."""
    preview = build_content_preview(record)
    keyboard = build_approval_keyboard(record.id)
    try:
        await app.bot.send_message(
            chat_id=chat_id,
            text=preview,
            parse_mode="HTML",
            reply_markup=keyboard,
        )
        logger.info(f"Sent approval request for {record.id} to {chat_id}")
        return True
    except Exception as e:
        logger.error(f"Failed to send approval for {record.id} to {chat_id}: {e}")
        return False


async def dispatch_pending_for_approval(
    chat_id: Optional[str] = None,
    max_items: int = 10,
    app: Optional[Application] = None,
) -> int:
    """
    Send all draft_generated + awaiting_approval content items as approval messages
    with inline buttons.

    Queries for BOTH ``draft_generated`` and ``awaiting_approval`` statuses so that
    pre-existing drafts (e.g. items reset after an edit) are not silently skipped.

    Args:
        chat_id: Target Telegram chat ID (uses env var TELEGRAM_CHAT_ID if None).
        max_items: Max items to send.
        app: Optional pre-built Application (creates one if None).

    Returns:
        Number of items sent.
    """
    target_chat = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
    if not target_chat:
        logger.warning("No chat ID configured for approval dispatch")
        return 0

    pending = get_pending_and_draft()[:max_items]
    if not pending:
        logger.info("No pending or draft items to dispatch")
        return 0

    print(f"[PUBLISHER DEBUG] Total queue items (all statuses): "
          f"{len(get_records(limit=9999))}")
    print(f"[PUBLISHER DEBUG] Filtered pending/draft items: {len(pending)}")

    own_app = False
    if app is None:
        if not BOT_TOKEN:
            logger.warning("No TELEGRAM_BOT_TOKEN set — cannot dispatch approval messages")
            return 0
        app = Application.builder().token(BOT_TOKEN).build()
        await app.initialize()
        own_app = True

    sent = 0
    for record in pending:
        print(f"[PUBLISHER DEBUG] Dispatching Telegram alert for ID: {record.id}")
        success = await _send_approval_for_record(app, target_chat, record)
        if success:
            sent += 1

    if own_app:
        await app.shutdown()

    logger.info(f"Dispatched {sent}/{len(pending)} pending/draft items for approval")
    return sent


# ── Polling Bot ──────────────────────────────────────────────────────────────


class ApprovalBot:
    """Telegram polling bot that handles content approval inline callbacks."""

    def __init__(self, token: Optional[str] = None):
        self.token = token or BOT_TOKEN
        self.application: Optional[Application] = None
        self._running = False

    def _build_application(self) -> Application:
        """Build the Application with all handlers registered."""
        app = Application.builder().token(self.token).build()

        # Callback handler for inline buttons
        app.add_handler(CallbackQueryHandler(handle_callback))

        # Command handlers
        app.add_handler(CommandHandler("start", start_command))
        app.add_handler(CommandHandler("pending", pending_command))
        app.add_handler(CommandHandler("stats", stats_command))
        app.add_handler(CommandHandler("cancel", handle_cancel))
        app.add_handler(CommandHandler("help", start_command))

        # Message handler for edit replies (must be after command handlers)
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_edit_reply))

        return app

    async def start_polling(self):
        """Start the polling loop (blocking)."""
        logger.info("Starting Approval Bot polling loop…")
        self.application = self._build_application()
        self._running = True

        try:
            await self.application.run_polling(
                allowed_updates=["callback_query", "message"],
                drop_pending_updates=True,
            )
        except Exception as e:
            logger.error(f"Polling error: {e}")
        finally:
            self._running = False

    def stop(self):
        """Gracefully stop the bot."""
        self._running = False
        if self.application:
            self.application.stop()


# ── CLI Entry Point ─────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Business OS — Telegram Approval Bot",
    )
    parser.add_argument(
        "--send-pending",
        action="store_true",
        help="Send all awaiting_approval items as approval messages and exit",
    )
    parser.add_argument(
        "--chat-id",
        default=None,
        help="Chat ID for --send-pending (defaults to TELEGRAM_CHAT_ID env var)",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run as a long-lived polling daemon (default if no flags)",
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    if args.send_pending:
        count = await dispatch_pending_for_approval(chat_id=args.chat_id)
        print(f"Dispatched {count} items for approval.")
        return

    # Default: run polling daemon
    bot = ApprovalBot()
    print("🤖 Approval Bot starting (polling mode)…")
    print("Press Ctrl+C to stop.")
    await bot.start_polling()


if __name__ == "__main__":
    asyncio.run(main())
