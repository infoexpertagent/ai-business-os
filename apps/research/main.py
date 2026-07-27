#!/usr/bin/env python3
"""
Research Agent — Market research & competitive analysis.

Orchestrates the full pipeline:
    1. Fetch trending items from RSS feeds and Reddit JSON endpoints.
    2. Score items for relevancy, virality, and authority (LLM + keyword fallback).
    3. Persist top-scoring items to data/content_queue.json.
    4. Dispatch a daily summary report to Telegram.

Usage:
    python -m apps.research.main                   # single run (fetch → score → queue → telegram)
    python -m apps.research.main --no-telegram     # skip Telegram dispatch
    python -m apps.research.main --dry-run         # log only, no file writes or network sends
"""

import argparse
import asyncio
import os
import sys
from typing import Optional

from apps.research.analyzer import run_pipeline, load_queue
from apps.research.fetcher import load_sources
from apps.shared.logger import app_logger
from apps.shared.telegram import TelegramNotifier

logger = app_logger.bind(module="research")

# Ensure project root is on sys.path so that imports work from any CWD
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CONFIG_PATH = "config/research_sources.yaml"
QUEUE_FILE = "data/content_queue.json"


# ── Telegram Summary ──────────────────────────────────────────────────────────


def _truncate(text: str, max_len: int = 120) -> str:
    return text[:max_len] + "…" if len(text) > max_len else text


def build_summary_message(items: list, category_filter: Optional[str] = None) -> str:
    """
    Build an HTML-formatted Telegram message from the queue items.

    Args:
        items: List of item dicts from the queue.
        category_filter: Optional category to filter by.

    Returns:
        HTML string suitable for Telegram.
    """
    if not items:
        return "<b>📡 Research Summary</b>\n\nNo items in queue today."

    if category_filter:
        items = [it for it in items if it.get("category") == category_filter]

    lines = [
        "<b>📡 Daily Research Summary</b>",
        f"<i>{len(items)} top items</i>\n",
    ]

    for idx, item in enumerate(items[:15], 1):
        title = _truncate(item.get("title", "Untitled"), 100)
        url = item.get("url", "")
        source = item.get("source", "unknown")
        cat = item.get("category", "general")
        metrics = item.get("metrics", {})
        composite = metrics.get("composite", 0)

        # Category emoji
        emoji = {"ai": "🤖", "tech": "💻", "business": "📊"}.get(cat, "📌")

        line = (
            f"{idx}. {emoji} <a href=\"{url}\">{title}</a>\n"
            f"   📎 <i>{source}</i> · ⭐ {composite:.2f}"
        )
        lines.append(line)

    lines.append("\n<i>— AI Business OS Research Engine</i>")
    return "\n".join(lines)


async def dispatch_telegram_summary(
    notifier: TelegramNotifier,
    queue_file: str = QUEUE_FILE,
) -> bool:
    """Load the queue and send a summary to Telegram."""
    items = load_queue(queue_file)
    message = build_summary_message(items)
    return notifier.send_message(message)


# ── Research Agent (full pipeline) ────────────────────────────────────────────


class ResearchAgent:
    """Research Agent — market research & competitive analysis."""

    def __init__(
        self,
        enable_telegram: bool = True,
        dry_run: bool = False,
    ):
        self.name = "Research Agent"
        self.description = "Market research and competitive analysis"
        self.enable_telegram = enable_telegram
        self.dry_run = dry_run
        self.notifier: Optional[TelegramNotifier] = None

        if enable_telegram and not dry_run:
            self.notifier = TelegramNotifier()
        logger.info(f"{self.name} initialized (telegram={enable_telegram}, dry_run={dry_run})")

    async def run_once(self, daily_mode: bool = False) -> int:
        """
        Execute one full research cycle:
        fetch → score → save → notify (optional)

        Args:
            daily_mode: If True, enforces 24-hour freshness, authentic URLs,
                       and category filtering for the daily master pipeline.
        """
        logger.info(f"Starting {self.name} pipeline…")

        # Step 1-3: Fetch, score, save to queue
        config = load_sources(CONFIG_PATH)
        items = await run_pipeline(
            config_path=CONFIG_PATH,
            queue_file=QUEUE_FILE,
            use_llm=True,
            daily_mode=daily_mode,
        )

        if items == 0:
            logger.info("No items qualified for the queue.")
            return 0

        # Step 4: Telegram notification
        if self.enable_telegram and self.notifier:
            success = await dispatch_telegram_summary(self.notifier)
            if success:
                logger.info("Telegram summary dispatched successfully")
            else:
                logger.warning("Telegram dispatch failed")

        logger.info(f"{self.name} pipeline completed — {items} items enqueued")
        return items

    async def start(self):
        """Continuously run research cycles (for long-running daemon mode)."""
        logger.info(f"Starting {self.name} in daemon mode")
        while True:
            await self.run_once()
            logger.info(f"{self.name} sleeping 6 hours until next cycle…")
            await asyncio.sleep(6 * 3600)

    def stop(self):
        logger.info(f"Stopping {self.name}")


# ── CLI entry point ───────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Business OS — Research Agent",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="Skip Telegram dispatch",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log actions without writing files or sending messages",
    )
    parser.add_argument(
        "--daily-mode",
        action="store_true",
        help="Daily pipeline mode: 24h freshness, authentic URLs, strict categories",
    )
    return parser.parse_args()


async def main():
    args = parse_args()
    agent = ResearchAgent(
        enable_telegram=not args.no_telegram,
        dry_run=args.dry_run,
    )
    try:
        await agent.run_once(daily_mode=args.daily_mode)
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
        agent.stop()


if __name__ == "__main__":
    asyncio.run(main())
