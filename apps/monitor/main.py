#!/usr/bin/env python3
"""
Monitor Agent — Founder & Competitor Monitoring.

Orchestrates the full pipeline:
    1. Fetch recent tweets from monitored founder and competitor X accounts.
    2. Analyse for viral posts, strategic signals, and sentiment shifts.
    3. Dispatch high-priority alerts immediately to Telegram.
    4. Persist analysis state and alerts for cross-run comparison.

Usage:
    python -m apps.monitor.main                   # full cycle
    python -m apps.monitor.main --no-telegram     # skip Telegram dispatch
    python -m apps.monitor.main --dry-run         # log only, no file writes or sends
    python -m apps.monitor.main --demo            # force demo/synthetic data mode
"""

import argparse
import asyncio
import os
import sys
from typing import Optional

from apps.monitor.x_monitor import (
    load_accounts,
    parse_accounts,
    fetch_all_accounts,
)
from apps.monitor.alert_engine import (
    run_analysis,
    persist_alerts,
    dispatch_immediate_alerts,
    build_summary_report,
)
from apps.shared.logger import app_logger
from apps.shared.telegram import TelegramNotifier

logger = app_logger.bind(module="monitor")

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CONFIG_PATH = "config/monitored_accounts.yaml"


# ── Monitor Agent ──────────────────────────────────────────────────────────────


class MonitorAgent:
    """Monitor Agent — Founder & Competitor monitoring."""

    def __init__(
        self,
        enable_telegram: bool = True,
        dry_run: bool = False,
    ):
        self.name = "Monitor Agent"
        self.description = "Founder and competitor monitoring on X"
        self.enable_telegram = enable_telegram
        self.dry_run = dry_run
        self.notifier: Optional[TelegramNotifier] = None

        if enable_telegram and not dry_run:
            self.notifier = TelegramNotifier()
        logger.info(
            f"{self.name} initialized "
            f"(telegram={enable_telegram}, dry_run={dry_run})"
        )

    async def run_once(self) -> dict:
        """
        Execute one full monitoring cycle: fetch -> analyse -> alert -> persist.

        Returns:
            Dict with summary stats.
        """
        logger.info(f"Starting {self.name} pipeline...")

        # Step 1: Load config and accounts
        cfg = load_accounts(CONFIG_PATH)
        accounts = parse_accounts(cfg)

        if not accounts:
            logger.warning("No monitored accounts configured")
            return {"accounts": 0, "tweets": 0, "alerts": 0}

        # Step 2: Fetch tweets from all accounts
        limit = cfg.get("alert_thresholds", {}).get("tweet_limit_per_account", 20)
        tweets = await fetch_all_accounts(accounts, limit=limit)

        if not tweets:
            logger.info("No tweets fetched this cycle")
            return {"accounts": len(accounts), "tweets": 0, "alerts": 0}

        # Step 3: Run analysis (viral, strategic signals, sentiment shifts)
        alerts, state = run_analysis(tweets, cfg)

        # Step 4: Persist alerts
        if not self.dry_run:
            persist_alerts(alerts)

        # Step 5: Dispatch high-priority alerts immediately to Telegram
        if self.enable_telegram and self.notifier and not self.dry_run:
            sent, total_high = dispatch_immediate_alerts(alerts, self.notifier)
            if sent > 0:
                logger.info(f"Dispatched {sent}/{total_high} high-priority alerts to Telegram")
            else:
                logger.info("No high-priority alerts to dispatch")

            # Also send a summary report
            summary = build_summary_report(alerts, len(tweets), len(accounts))
            self.notifier.send_message(summary)

        # Log summary
        summary_stats = {
            "accounts": len(accounts),
            "tweets": len(tweets),
            "alerts": len(alerts),
            "high_priority": len([a for a in alerts if a.priority == "high"]),
            "medium_priority": len([a for a in alerts if a.priority == "medium"]),
            "low_priority": len([a for a in alerts if a.priority == "low"]),
        }

        logger.info(
            f"{self.name} pipeline completed - "
            f"{summary_stats['accounts']} accounts, "
            f"{summary_stats['tweets']} tweets, "
            f"{summary_stats['alerts']} alerts "
            f"(H:{summary_stats['high_priority']} "
            f"M:{summary_stats['medium_priority']} "
            f"L:{summary_stats['low_priority']})"
        )
        return summary_stats

    async def start(self):
        """Continuously run monitoring cycles (daemon mode)."""
        logger.info(f"Starting {self.name} in daemon mode")
        while True:
            await self.run_once()
            logger.info(f"{self.name} sleeping 3 hours until next cycle...")
            await asyncio.sleep(3 * 3600)

    def stop(self):
        logger.info(f"Stopping {self.name}")


# ── CLI entry point ───────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Business OS - Monitor Agent (Founder & Competitor Monitoring)",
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
        "--fast-mode",
        action="store_true",
        help="Run fast monitor cycle (every 15 min): AI relevance scoring + urgent Telegram dispatch",
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    if args.fast_mode:
        from apps.monitor.fast_monitor import run_fast_monitor

        logger.info("Starting fast-mode monitor cycle")
        stats = await run_fast_monitor(
            enable_telegram=not args.no_telegram,
            dry_run=args.dry_run,
        )
        logger.info(f"Fast-mode cycle finished: {stats}")
        return

    agent = MonitorAgent(
        enable_telegram=not args.no_telegram,
        dry_run=args.dry_run,
    )
    try:
        await agent.run_once()
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
        agent.stop()


if __name__ == "__main__":
    asyncio.run(main())
