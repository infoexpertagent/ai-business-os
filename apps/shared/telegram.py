"""
Telegram Notification Module

Provides the TelegramNotifier class and convenience functions for sending
messages and interactive approval cards (with inline Approve/Reject buttons)
to a Telegram chat. Uses direct HTTPS requests so HTTP status codes and
response bodies are always visible in terminal logs.

Environment variables:
    TELEGRAM_BOT_TOKEN  — Bot token from @BotFather
    TELEGRAM_CHAT_ID    — Target chat / channel ID
    AUTO_APPROVE        — When "true", skip sending approval notifications
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional

import requests

from .logger import app_logger

TELEGRAM_API_BASE = "https://api.telegram.org/bot{token}/{method}"


# ═══════════════════════════════════════════════════════════════════════════════
# Helper: build full callback data matching approval_bot.py format
# ═══════════════════════════════════════════════════════════════════════════════

def _approve_callback(record_id: str) -> str:
    """Return callback data for the Approve button on an approval card."""
    return f"approve_{record_id}"


def _reject_callback(record_id: str) -> str:
    """Return callback data for the Reject button on an approval card."""
    return f"reject_{record_id}"


# ═══════════════════════════════════════════════════════════════════════════════
# Notifier class
# ═══════════════════════════════════════════════════════════════════════════════

class TelegramNotifier:
    """
    Sends messages and interactive approval cards to a Telegram chat.
    Every API call is made over HTTPS so raw HTTP responses are inspectable.
    """

    def __init__(self, bot_token: Optional[str] = None,
                 chat_id: Optional[str] = None):
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID")

        # ── Verify environment variables ──────────────────────────────────
        if self.bot_token:
            print(f"[TELEGRAM] TELEGRAM_BOT_TOKEN loaded "
                  f"(prefix={self.bot_token[:8]}..., len={len(self.bot_token)})")
            app_logger.info(f"TELEGRAM_BOT_TOKEN loaded (len={len(self.bot_token)})")
        else:
            print("[TELEGRAM] TELEGRAM_BOT_TOKEN is NOT set — "
                  "notifications will be disabled")
            app_logger.warning("TELEGRAM_BOT_TOKEN is not set")

        if self.chat_id:
            print(f"[TELEGRAM] TELEGRAM_CHAT_ID loaded: {self.chat_id}")
            app_logger.info(f"TELEGRAM_CHAT_ID loaded: {self.chat_id}")
        else:
            print("[TELEGRAM] TELEGRAM_CHAT_ID is NOT set — "
                  "notifications will be disabled")
            app_logger.warning("TELEGRAM_CHAT_ID is not set")

    # ── Low-level request ─────────────────────────────────────────────────

    def _api_request(self, method: str, payload: dict,
                     timeout: int = 30) -> dict:
        """
        Make a raw POST to the Telegram Bot API and return the parsed JSON.

        The full HTTP status code and response body are always logged —
        both on success and on failure — so callers never lose visibility
        of what the Telegram server returned.
        """
        if not self.bot_token:
            reason = "TELEGRAM_BOT_TOKEN not set"
            print(f"[TELEGRAM ERROR] {reason}")
            return {"ok": False, "description": reason}

        url = TELEGRAM_API_BASE.format(token=self.bot_token, method=method)

        try:
            response = requests.post(url, json=payload, timeout=10)
            response.raise_for_status()
            print(f"✅ [TELEGRAM SUCCESS] Notification sent. Response: {response.json()}")
            app_logger.info(f"Telegram API success: {method} to {self.chat_id}")
            return response.json()

        except Exception as e:
            print(f"❌ [TELEGRAM ERROR] Failed to send notification: {str(e)}")
            app_logger.error(f"Telegram API failed: {e}")
            if "response" in locals() and response is not None:
                print(f"❌ [TELEGRAM HTTP STATUS]: {response.status_code}")
                print(f"❌ [TELEGRAM RESPONSE BODY]: {response.text}")
                app_logger.error(f"Telegram HTTP {response.status_code}: {response.text}")
            return {"ok": False, "description": str(e)}

    # ── Public methods ────────────────────────────────────────────────────

    def edit_message(self, chat_id: str, message_id: int, text: str,
                     parse_mode: str = "HTML",
                     reply_markup: Optional[dict] = None) -> bool:
        """
        Edit a previously sent Telegram message.

        Args:
            chat_id: Target chat ID.
            message_id: The message ID to edit (returned by the original send).
            text: New message text (HTML supported).
            parse_mode: "HTML" or "MarkdownV2".
            reply_markup: Optional inline keyboard dict. Pass {} to remove buttons.

        Returns:
            True if Telegram confirmed the edit.
        """
        if not self.bot_token or not chat_id:
            reason = ("TELEGRAM_BOT_TOKEN not set" if not self.bot_token
                      else "chat_id not provided")
            print(f"[TELEGRAM ERROR] {reason}")
            return False

        payload: dict = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "parse_mode": parse_mode,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        result = self._api_request("editMessageText", payload)

        if result.get("ok"):
            print(f"[TELEGRAM] Message {message_id} edited in chat {chat_id}")
            app_logger.info(f"Message {message_id} edited in {chat_id}")
            return True

        desc = result.get("description", "Unknown error")
        print(f"[TELEGRAM ERROR] Failed to edit message: {desc}")
        return False

    def answer_callback(self, callback_query_id: str,
                        text: str = "",
                        show_alert: bool = False) -> bool:
        """
        Answer a Telegram callback query (removes the loading spinner on the
        inline button).

        Args:
            callback_query_id: The callback query ID from the update.
            text: Optional toast message shown to the user.
            show_alert: If True, show a modal alert instead of a toast.

        Returns:
            True if Telegram confirmed the answer.
        """
        if not self.bot_token:
            print(f"[TELEGRAM ERROR] TELEGRAM_BOT_TOKEN not set")
            return False

        payload: dict = {
            "callback_query_id": callback_query_id,
        }
        if text:
            payload["text"] = text
        if show_alert:
            payload["show_alert"] = True

        result = self._api_request("answerCallbackQuery", payload)

        if result.get("ok"):
            app_logger.debug(f"Answered callback {callback_query_id[:16]}...")
            return True

        desc = result.get("description", "Unknown error")
        print(f"[TELEGRAM ERROR] Failed to answer callback: {desc}")
        return False

    def send_message(self, text: str, parse_mode: str = "HTML") -> bool:
        """
        Send a plain text message to the configured chat.

        Returns True if Telegram confirmed receipt (HTTP 200 + ok=True).
        """
        if not self.bot_token or not self.chat_id:
            reason = ("TELEGRAM_BOT_TOKEN not set" if not self.bot_token
                      else "TELEGRAM_CHAT_ID not set")
            print(f"[TELEGRAM ERROR] {reason}")
            return False

        payload: dict = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": False,
        }

        result = self._api_request("sendMessage", payload)

        if result.get("ok"):
            print(f"[TELEGRAM] Notification dispatched to chat_id: {self.chat_id}")
            app_logger.info(f"Message sent to {self.chat_id} ({len(text)} chars)")
            return True

        desc = result.get("description", "Unknown error")
        print(f"[TELEGRAM ERROR] Failed to send message: {desc}")
        return False

    def send_approval_card(self, record_id: str,
                           preview_text: str) -> bool:
        """
        Send an interactive approval card (preview text + inline buttons)
        for a specific content record.

        The inline buttons use callback data that matches the
        ``approval_bot.py`` polling daemon, so they remain actionable
        if that daemon is running.

        Args:
            record_id: The content-record ID (used in callback data).
            preview_text: HTML-formatted preview shown above the buttons.

        Returns:
            True if Telegram confirmed delivery.
        """
        if not self.bot_token or not self.chat_id:
            reason = ("TELEGRAM_BOT_TOKEN not set" if not self.bot_token
                      else "TELEGRAM_CHAT_ID not set")
            print(f"[TELEGRAM ERROR] {reason}")
            return False

        keyboard = {
            "inline_keyboard": [
                [
                    {
                        "text": "✅ Approve",
                        "callback_data": _approve_callback(record_id),
                    },
                    {
                        "text": "❌ Reject",
                        "callback_data": _reject_callback(record_id),
                    },
                ],
            ],
        }

        payload: dict = {
            "chat_id": self.chat_id,
            "text": preview_text,
            "parse_mode": "HTML",
            "reply_markup": keyboard,
            "disable_web_page_preview": False,
        }

        result = self._api_request("sendMessage", payload)

        if result.get("ok"):
            print(f"[TELEGRAM] Approval card dispatched to "
                  f"chat_id: {self.chat_id} (record: {record_id[:12]}…)")
            app_logger.info(f"Approval card sent for {record_id} "
                            f"to {self.chat_id}")
            return True

        desc = result.get("description", "Unknown error")
        print(f"[TELEGRAM ERROR] Approval card failed for "
              f"{record_id[:12]}…: {desc}")
        return False

    # ── High-priority strategic alert (fast-monitor) ─────────────────────────

    def send_strategic_alert(self,
                              tweet_url: str,
                              tweet_text: str,
                              account_handle: str,
                              strategic_summary: str,
                              relevance_score: float) -> bool:
        """
        Send an instant, high-priority Telegram alert for a newly detected
        relevant tweet from a monitored founder.

        Includes:
          - The tweet's direct X URL
          - A 1-sentence strategic summary (why this matters)
          - The relevance score
          - The tweet text

        Args:
            tweet_url:         Direct URL to the tweet on X.
            tweet_text:        The tweet body text.
            account_handle:    X handle of the account that tweeted.
            strategic_summary: One-sentence strategic summary of why this matters.
            relevance_score:   AI relevance score (0-10).

        Returns:
            True if Telegram confirmed delivery.
        """
        if not self.bot_token or not self.chat_id:
            reason = ("TELEGRAM_BOT_TOKEN not set" if not self.bot_token
                      else "TELEGRAM_CHAT_ID not set")
            print(f"[TELEGRAM ERROR] {reason}")
            return False

        truncated_tweet = tweet_text[:300]
        if len(tweet_text) > 300:
            truncated_tweet += "…"

        text = (
            "<b>🚨 High-Priority Founder Signal</b>\n\n"
            f"<b>Account:</b> @{account_handle}\n"
            f"<b>Relevance:</b> {relevance_score:.1f}/10\n\n"
            "<b>📝 Tweet:</b>\n"
            f"<i>{truncated_tweet}</i>\n\n"
            "<b>💡 Strategic Summary:</b>\n"
            f"{strategic_summary}\n\n"
            f"🔗 <a href=\"{tweet_url}\">View on X</a>"
        )

        payload: dict = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": False,
        }

        result = self._api_request("sendMessage", payload)

        if result.get("ok"):
            print(f"[TELEGRAM] Strategic alert dispatched for @{account_handle}")
            app_logger.info(f"Strategic alert sent for @{account_handle}")
            return True

        desc = result.get("description", "Unknown error")
        print(f"[TELEGRAM ERROR] Strategic alert failed: {desc}")
        return False

    # ── Urgent tweet-reply approval card (fast-monitor) ──────────────────────

    def send_tweet_approval_card(self,
                                  tweet_url: str,
                                  tweet_text: str,
                                  account_handle: str,
                                  account_category: str,
                                  proposed_reply: str,
                                  pending_id: str) -> bool:
        """
        Send an urgent interactive approval card for a newly detected,
        AI-scored relevant tweet.

        The card includes the tweet link, the proposed AI reply, and an inline
        [Approve & Post] button.  The callback data ``twt_app:{pending_id}``
        can be consumed by the approval bot to actually post the reply to X.

        Args:
            tweet_url:         Direct URL to the tweet.
            tweet_text:        The tweet body text (truncated to 200 chars
                               inside the message).
            account_handle:    X handle of the account that tweeted.
            account_category:  e.g. "founder", "competitor", "investor".
            proposed_reply:    The AI-generated reply text.
            pending_id:        UUID referencing the pending reply record stored
                               in the fast-monitor state file.

        Returns:
            True if Telegram confirmed delivery.
        """
        if not self.bot_token or not self.chat_id:
            reason = ("TELEGRAM_BOT_TOKEN not set" if not self.bot_token
                      else "TELEGRAM_CHAT_ID not set")
            print(f"[TELEGRAM ERROR] {reason}")
            return False

        truncated_tweet = tweet_text[:200]
        if len(tweet_text) > 200:
            truncated_tweet += "…"

        text = (
            "<b>🚨 Urgent — Relevant Tweet Detected</b>\n\n"
            f"<b>Account:</b> @{account_handle}\n"
            f"<b>Category:</b> {account_category}\n\n"
            "<b>📝 Tweet:</b>\n"
            f"<i>{truncated_tweet}</i>\n\n"
            f"🔗 <a href=\"{tweet_url}\">View on X</a>\n\n"
            "<b>💬 Proposed AI Reply:</b>\n"
            f"<code>{proposed_reply}</code>\n\n"
            "⬇️ Approve to post this reply on X, or Skip to ignore."
        )

        keyboard = {
            "inline_keyboard": [
                [
                    {
                        "text": "✅ Approve & Post",
                        "callback_data": f"twt_app:{pending_id}",
                    },
                    {
                        "text": "❌ Skip",
                        "callback_data": f"twt_skip:{pending_id}",
                    },
                ],
            ],
        }

        payload: dict = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "reply_markup": keyboard,
            "disable_web_page_preview": False,
        }

        result = self._api_request("sendMessage", payload)

        if result.get("ok"):
            print(f"[TELEGRAM] Tweet-approval card dispatched for "
                  f"@{account_handle} (pending_id={pending_id[:12]}…)")
            app_logger.info(f"Tweet-approval card sent for {pending_id[:12]}… "
                            f"to {self.chat_id}")
            return True

        desc = result.get("description", "Unknown error")
        print(f"[TELEGRAM ERROR] Tweet-approval card failed: {desc}")
        return False

    # ── Convenience: send approval card for a single pending record ────────

    def send_pending_approval_card(self, record_id: str,
                                   preview_text: str) -> bool:
        """
        Alias for send_approval_card — dispatches an interactive approval
        card for one pending content record.
        """
        return self.send_approval_card(record_id, preview_text)

    # ── Legacy compat ────────────────────────────────────────────────────

    def send_approval_message(self, text: str,
                              approval_data: Dict[str, Any],
                              reject_data: Dict[str, Any],
                              parse_mode: str = "HTML") -> bool:
        """
        Legacy method — kept for backward compatibility with older callers.

        Sends a message with generic Approve / Reject inline buttons that
        pass opaque JSON data (NOT compatible with the approval-bot
        callback handler).  Prefer ``send_approval_card`` for new code.
        """
        if not self.bot_token or not self.chat_id:
            reason = ("TELEGRAM_BOT_TOKEN not set" if not self.bot_token
                      else "TELEGRAM_CHAT_ID not set")
            print(f"[TELEGRAM ERROR] {reason}")
            return False

        keyboard = {
            "inline_keyboard": [
                [
                    {
                        "text": "✅ Approve",
                        "callback_data": f"APPROVE:{json.dumps(approval_data)}",
                    },
                    {
                        "text": "❌ Reject",
                        "callback_data": f"REJECT:{json.dumps(reject_data)}",
                    },
                ],
            ],
        }

        payload: dict = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "reply_markup": keyboard,
        }

        result = self._api_request("sendMessage", payload)

        if result.get("ok"):
            print(f"[TELEGRAM] Approval message sent to {self.chat_id}")
            return True

        desc = result.get("description", "Unknown error")
        print(f"[TELEGRAM ERROR] Approval message failed: {desc}")
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience functions (module-level, single-shot use)
# ═══════════════════════════════════════════════════════════════════════════════


def send_telegram_message(text: str) -> bool:
    """
    Convenience: send a simple Telegram message using env var config.

    Returns True on success.
    """
    notifier = TelegramNotifier()
    return notifier.send_message(text)


def send_telegram_approval_card(record_id: str,
                                preview_text: str) -> bool:
    """
    Convenience: send an interactive approval card for one content record.

    This is the function name used in the AUTO_APPROVE / manual-approval
    workflow.  When AUTO_APPROVE is False, call this for every pending
    draft so an operator can Approve / Reject from Telegram.

    Args:
        record_id:   The content record's UUID (first 16 hex chars).
        preview_text: HTML-formatted content preview + metadata.

    Returns:
        True if the card was dispatched successfully.
    """
    notifier = TelegramNotifier()
    return notifier.send_approval_card(record_id, preview_text)


def send_telegram_approval(text: str,
                           approval_data: Dict[str, Any],
                           reject_data: Dict[str, Any]) -> bool:
    """
    Legacy convenience: send an approval message with general-purpose
    Approve / Reject buttons (no record binding).

    Prefer ``send_telegram_approval_card`` for content-record workflows
    as its callback data integrates with the polling approval bot.
    """
    notifier = TelegramNotifier()
    return notifier.send_approval_message(text, approval_data, reject_data)


# ═══════════════════════════════════════════════════════════════════════════════
# Approval Callback Processor — handles inline button actions
# ═══════════════════════════════════════════════════════════════════════════════


def process_approval_callback(
    callback_data: str,
    auto_publish: bool = True,
) -> dict:
    """
    Process a Telegram inline button callback for content approval.

    Accepts callback data in the format ``"approve_<record_id>"`` or
    ``"reject_<record_id>"``.  Updates the content calendar status,
    optionally triggers live publishing, and returns the updated message
    info that the caller can use to edit the Telegram message.

    This is the core logic used by both the polling ``approval_bot.py``
    daemon and any webhook-style handler.  It does **not** make Telegram
    API calls itself — the caller is responsible for editing the message
    and answering the callback query.

    Args:
        callback_data: The raw callback data string from the inline button
                       (e.g. ``"approve_74aedbfc4ea6c2b8"``).
        auto_publish:  If True and action is "approve", immediately
                       dispatch the content to the target platform.

    Returns:
        A dict with:

        **success** (bool): True if the action was applied.
        **action** (str): ``"approved"`` | ``"rejected"`` | ``""``.
        **record_id** (str): The content record ID.
        **new_text** (str): Updated message text suitable for Telegram.
           Example: ``"✅ APPROVED & PUBLISHED"`` or ``"❌ REJECTED"``.
        **remove_keyboard** (bool): Always True — buttons should be removed
           after action.
        **publish_success** (bool, optional): Whether auto-publishing
           succeeded (only present when action is ``approved`` and
           ``auto_publish`` is True).
        **publish_url** (str, optional): URL of the published post.
        **error** (str, optional): Error message if something went wrong.
    """
    result: dict = {
        "success": False,
        "action": "",
        "record_id": "",
        "new_text": "",
        "remove_keyboard": True,
        "error": "",
    }

    # Parse callback data: "approve_<record_id>" or "reject_<record_id>"
    parts = callback_data.split("_", 1)
    if len(parts) != 2:
        result["error"] = f"Invalid callback data format: {callback_data}"
        app_logger.warning(result["error"])
        return result

    action_prefix, record_id = parts
    result["record_id"] = record_id

    # Map prefix to action
    if action_prefix == "approve":
        action = "approved"
    elif action_prefix == "reject":
        action = "rejected"
    elif action_prefix == "twt_app":
        # Fast-monitor tweet approval — handled separately
        result["error"] = f"Tweet approval not supported here: {callback_data}"
        return result
    else:
        result["error"] = f"Unknown action prefix: {action_prefix}"
        return result

    # ── Approve ───────────────────────────────────────────────────────────
    if action == "approved":
        from apps.content.queue_manager import (
            get_record_by_id,
            transition_status,
        )

        record = transition_status(record_id, "approved",
                                   note="Approved via Telegram inline button")
        if record is None:
            result["error"] = (
                f"Could not approve record {record_id[:12]}... — "
                f"invalid transition or not found"
            )
            return result

        # Auto-publish
        publish_ok = False
        publish_url = ""
        if auto_publish:
            try:
                from apps.publisher.main import publish_record

                pub_result = publish_record(record, dry_run=False, force=False)
                publish_ok = pub_result.get("success", False)
                publish_url = pub_result.get("url", "")
                if pub_result.get("skipped"):
                    publish_ok = True  # already published — treat as success
                    publish_url = pub_result.get("url", "")
            except Exception as e:
                app_logger.error(f"Auto-publish failed for {record_id[:12]}...: {e}")

        if publish_ok:
            result["new_text"] = f"✅ APPROVED & PUBLISHED"
            result["publish_success"] = True
            if publish_url:
                result["publish_url"] = publish_url
                result["new_text"] += f"\n🔗 {publish_url}"
        else:
            result["new_text"] = f"✅ APPROVED"
            result["publish_success"] = False

        result["success"] = True
        result["action"] = "approved"

    # ── Reject ────────────────────────────────────────────────────────────
    elif action == "rejected":
        from apps.content.queue_manager import transition_status

        record = transition_status(record_id, "rejected",
                                   note="Rejected via Telegram inline button")
        if record is None:
            result["error"] = (
                f"Could not reject record {record_id[:12]}... — "
                f"invalid transition or not found"
            )
            return result

        result["success"] = True
        result["action"] = "rejected"
        result["new_text"] = f"❌ REJECTED"

    return result


def handle_telegram_approval_callback(
    callback_query_id: str,
    chat_id: str,
    message_id: int,
    callback_data: str,
    auto_publish: bool = True,
    notifier: Optional[TelegramNotifier] = None,
) -> dict:
    """
    **Full-flow** Telegram approval callback handler.

    Combines:
        1. Answer the callback query (removes the loading spinner).
        2. Process the approval/reject action via :func:`process_approval_callback`.
        3. Edit the Telegram message with the new status and remove inline buttons.

    This is the main entry point for processing inline button clicks
    outside of the polling ``approval_bot.py`` daemon — e.g. from a
    webhook endpoint or a scheduled pipeline.

    Args:
        callback_query_id: The ``callback_query.id`` from the Telegram update.
        chat_id: The chat where the original message lives.
        message_id: The message ID to edit.
        callback_data: Raw callback data (e.g. ``"approve_<record_id>"``).
        auto_publish: If True and action is "approve", publish immediately.
        notifier: Optional pre-built ``TelegramNotifier`` (creates one if None).

    Returns:
        Dict from :func:`process_approval_callback` with the action result.
    """
    if notifier is None:
        notifier = TelegramNotifier()

    # 1. Answer the callback (stops the loading spinner)
    notifier.answer_callback(callback_query_id)

    # 2. Process the action
    result = process_approval_callback(callback_data, auto_publish=auto_publish)

    if not result.get("success"):
        error_text = result.get("error", "Unknown error")
        notifier.edit_message(
            chat_id=chat_id,
            message_id=message_id,
            text=f"⚠️ Action failed: {error_text}",
            reply_markup={},  # remove buttons
        )
        return result

    # 3. Edit the message with the new status, remove inline buttons
    new_text = result.get("new_text", "")
    notifier.edit_message(
        chat_id=chat_id,
        message_id=message_id,
        text=new_text,
        reply_markup={},  # empty dict removes inline keyboard
    )

    app_logger.info(
        f"Telegram callback processed: "
        f"{result.get('action', '?')} "
        f"{result.get('record_id', '?')[:12]}... "
        f"in chat {chat_id} message {message_id}"
    )
    return result
