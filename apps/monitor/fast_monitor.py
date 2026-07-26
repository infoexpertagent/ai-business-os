#!/usr/bin/env python3
"""
Fast Monitor — Quick 15-minute monitoring loop with AI relevance scoring.

Designed for the ``--fast-mode`` GitHub Actions workflow that runs every
15 minutes.  Flow:

    1. Fetch latest tweets from monitored accounts
    2. Detect genuinely *new* tweets (not seen in prior runs)
    3. For each new tweet, run AI relevance scoring via multi-provider LLM
    4. If relevant, generate a proposed AI reply
    5. Dispatch an urgent Telegram approval card with [Approve & Post] button

Usage:
    python -m apps.monitor.main --fast-mode
"""

import json
import os
import time
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from apps.monitor.x_monitor import (
    Tweet,
    load_accounts,
    parse_accounts,
    fetch_all_accounts,
)
from apps.shared.logger import app_logger
from apps.shared.llm import llm_client
from apps.shared.telegram import TelegramNotifier

logger = app_logger.bind(module="fast_monitor")

# ── Constants ─────────────────────────────────────────────────────────────────

FAST_STATE_FILE = "data/fast_monitor_state.json"
"""Separate state file used exclusively by the fast-monitor pipeline."""

RELEVANCE_THRESHOLD = 7
"""
Minimum relevance score (out of 10) required before a tweet triggers an urgent
approval notification.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# State Management
# ═══════════════════════════════════════════════════════════════════════════════


def load_fast_state() -> dict:
    """Load fast-monitor state for tweet dedup + pending-reply tracking."""
    if not os.path.isfile(FAST_STATE_FILE):
        return {"seen_tweets": [], "pending_replies": {}, "last_run": 0.0}
    try:
        with open(FAST_STATE_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        logger.warning(f"Corrupt fast-state file {FAST_STATE_FILE}, resetting")
        return {"seen_tweets": [], "pending_replies": {}, "last_run": 0.0}


def save_fast_state(state: dict):
    """Persist fast-monitor state so the next run can deduplicate."""
    Path(os.path.dirname(FAST_STATE_FILE)).mkdir(parents=True, exist_ok=True)
    with open(FAST_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    logger.info(f"Fast-monitor state saved to {FAST_STATE_FILE}")


# ═══════════════════════════════════════════════════════════════════════════════
# New-Tweet Detection (dedup against prior runs)
# ═══════════════════════════════════════════════════════════════════════════════


def detect_new_tweets(tweets: List[Tweet], state: dict) -> List[Tweet]:
    """
    Return only tweets whose ``account_handle:tweet_id`` key has not been seen
    in a previous fast-monitor run.  Updates the in-memory state set as a side
    effect (caller must persist to disk).
    """
    seen: set = set(state.get("seen_tweets", []))
    new = []
    for tw in tweets:
        key = f"{tw.account_handle}:{tw.id}"
        if key not in seen:
            new.append(tw)
        seen.add(key)
    state["seen_tweets"] = list(seen)
    logger.info(f"New tweets detected: {len(new)}/{len(tweets)}")
    return new


# ═══════════════════════════════════════════════════════════════════════════════
# AI Relevance Scoring
# ═══════════════════════════════════════════════════════════════════════════════


def score_tweet_relevance(tweet: Tweet) -> Tuple[float, str]:
    """
    Score a tweet's business relevance on a scale 1-10 via multi-provider LLM.

    Returns
        ``(score, one_line_reason)``.  Score is always clamped to [1, 10]
        regardless of what the LLM returns.
    """
    prompt = (
        "You are an AI analyst for a business intelligence system monitoring "
        "founders, investors, and competitors in the AI / tech space.\n\n"
        "Assess this tweet's relevance on a scale of 1–10:\n"
        "  • 9–10: Strategic business signal"
        " (funding, acquisition, pivot, major product launch)\n"
        "  • 7–8: Important update"
        " (hiring news, partnership, milestone, new feature)\n"
        "  • 5–6: Notable but not urgent"
        " (general industry commentary, opinion)\n"
        "  • 3–4: Low value"
        " (personal update, meme, casual interaction)\n"
        "  • 1–2: Irrelevant\n\n"
        f"Account: @{tweet.account_handle} ({tweet.account_category})\n"
        f"Tweet: \"{tweet.text}\"\n\n"
        "Respond in exactly this format with no other text:\n"
        "SCORE: <number 1-10>\n"
        "REASON: <one-line reason>"
    )

    try:
        response = llm_client.generate(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        lines = response.strip().split("\n")
        score = 0.0
        reason = "Could not parse LLM response"
        for line in lines:
            upper = line.upper().strip()
            if upper.startswith("SCORE:"):
                try:
                    score = float(upper.split(":", 1)[1].strip())
                except ValueError:
                    score = 0.0
            elif upper.startswith("REASON:"):
                reason = line.split(":", 1)[1].strip()

        score = max(1.0, min(10.0, score))
        logger.info(
            f"Relevance for @{tweet.account_handle}: {score}/10 — {reason}"
        )
        return score, reason
    except Exception as e:
        logger.error(f"LLM relevance scoring failed: {e}")
        return 0.0, f"LLM error: {e}"


# ═══════════════════════════════════════════════════════════════════════════════
# AI Reply Generation
# ═══════════════════════════════════════════════════════════════════════════════


def generate_ai_reply(tweet: Tweet, max_chars: int = 280) -> str:
    """
    Draft a thoughtful professional reply for a relevant tweet (max 280 chars).

    Falls back to a generic template if the LLM call fails.
    """
    prompt = (
        "You draft professional social-media replies on behalf of an AI"
        " startup.\n\n"
        f"Tweet from @{tweet.account_handle}: \"{tweet.text}\"\n\n"
        "Write a reply (max 280 characters) that:\n"
        "  • Shows genuine engagement with the content\n"
        "  • Adds value to the conversation\n"
        "  • Does not sound like a bot\n"
        "  • Relates it to the AI / tools space naturally\n\n"
        "Reply text only (no quotes, no prefix, no @mention):"
    )

    try:
        reply = llm_client.generate(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        ).strip().strip('"').strip("'")

        if len(reply) > max_chars:
            reply = reply[: max_chars - 3] + "..."
        logger.info(
            f"Generated AI reply ({len(reply)} chars) for @{tweet.account_handle}"
        )
        return reply
    except Exception as e:
        logger.error(f"AI reply generation failed: {e}")
        return (
            f"Great perspective, @{tweet.account_handle}! "
            f"Thanks for sharing this update."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Telegram Dispatch — Urgent Approval with [Approve & Post] button
# ═══════════════════════════════════════════════════════════════════════════════


def dispatch_urgent_approval(
    tweet: Tweet,
    proposed_reply: str,
    pending_id: str,
    notifier: TelegramNotifier,
) -> bool:
    """
    Send an interactive Telegram card with the tweet link, AI reply, and an
    inline [Approve & Post] button.

    Delegates to :meth:`TelegramNotifier.send_tweet_approval_card` for the
    actual API call so all Telegram payloads stay in one module.

    Returns ``True`` if Telegram confirmed delivery.
    """
    return notifier.send_tweet_approval_card(
        tweet_url=tweet.url,
        tweet_text=tweet.text,
        account_handle=tweet.account_handle,
        account_category=tweet.account_category,
        proposed_reply=proposed_reply,
        pending_id=pending_id,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Main Orchestration
# ═══════════════════════════════════════════════════════════════════════════════


async def run_fast_monitor(
    enable_telegram: bool = True,
    dry_run: bool = False,
) -> dict:
    """
    Execute one full fast-monitor cycle.

    Steps
        fetch → dedup → score → reply → dispatch

    Returns a summary dict (logged and also returned for programmatic use).
    """
    logger.info("=" * 50)
    logger.info("Fast Monitor — starting cycle")

    # ── 1. Load config & accounts ───────────────────────────────────────────
    cfg = load_accounts()
    accounts = parse_accounts(cfg)

    if not accounts:
        logger.warning("No monitored accounts configured")
        return {"accounts": 0, "tweets": 0, "new": 0, "relevant": 0, "dispatched": 0}

    # ── 2. Fetch tweets ─────────────────────────────────────────────────────
    limit = cfg.get("alert_thresholds", {}).get("tweet_limit_per_account", 20)
    tweets = await fetch_all_accounts(accounts, limit=limit)

    if not tweets:
        logger.info("No tweets fetched this cycle")
        return {
            "accounts": len(accounts),
            "tweets": 0,
            "new": 0,
            "relevant": 0,
            "dispatched": 0,
        }

    # ── 3. Detect new tweets ────────────────────────────────────────────────
    state = load_fast_state()
    new_tweets = detect_new_tweets(tweets, state)

    if not new_tweets:
        logger.info("No new tweets since last fast-monitor run")
        state["last_run"] = time.time()
        save_fast_state(state)
        return {
            "accounts": len(accounts),
            "tweets": len(tweets),
            "new": 0,
            "relevant": 0,
            "dispatched": 0,
        }

    # ── 4. Initialise Telegram notifier ─────────────────────────────────────
    notifier: Optional[TelegramNotifier] = None
    if enable_telegram and not dry_run:
        notifier = TelegramNotifier()

    # ── 5. Score + reply + dispatch for each new tweet ──────────────────────
    relevant_count = 0
    dispatched_count = 0

    for tweet in new_tweets:
        logger.info(
            f"Scoring: @{tweet.account_handle} — "
            f"\"{tweet.text[:60]}…\""
        )

        score, reason = score_tweet_relevance(tweet)

        if score >= RELEVANCE_THRESHOLD:
            relevant_count += 1
            logger.info(f"✅ Relevant (score={score:.1f}) — {reason}")

            # Generate AI reply
            reply = generate_ai_reply(tweet)

            # Create pending record
            pending_id = str(uuid.uuid4())
            pending_replies = state.setdefault("pending_replies", {})
            pending_replies[pending_id] = {
                "tweet_id": tweet.id,
                "account_handle": tweet.account_handle,
                "tweet_url": tweet.url,
                "tweet_text": tweet.text,
                "proposed_reply": reply,
                "relevance_score": score,
                "reason": reason,
                "created_at": time.time(),
                "status": "pending",
            }

            # Dispatch urgent approval card
            if notifier:
                ok = dispatch_urgent_approval(tweet, reply, pending_id, notifier)
                if ok:
                    dispatched_count += 1
                    pending_replies[pending_id]["dispatched"] = True
                else:
                    logger.warning(
                        f"Dispatch failed for pending_id={pending_id[:12]}…"
                    )
        else:
            logger.info(f"⏭️ Low relevance (score={score:.1f}) — {reason}")

    # ── 6. Persist (seen-tweets + pending replies) ──────────────────────────
    state["last_run"] = time.time()
    save_fast_state(state)

    # ── 7. Summary notification ─────────────────────────────────────────────
    summary = (
        f"<b>⏱ Fast-Monitor Summary</b>\n"
        f"• {len(accounts)} accounts checked\n"
        f"• {len(tweets)} tweets fetched\n"
        f"• {len(new_tweets)} new, {relevant_count} relevant\n"
        f"• {dispatched_count} urgent approvals sent 🚀"
    )
    logger.info(summary.replace("<b>", "").replace("</b>", ""))

    if dispatched_count > 0 and notifier:
        notifier.send_message(summary)

    stats = {
        "accounts": len(accounts),
        "tweets": len(tweets),
        "new": len(new_tweets),
        "relevant": relevant_count,
        "dispatched": dispatched_count,
    }

    logger.info(f"Fast-monitor cycle complete — {stats}")
    return stats
