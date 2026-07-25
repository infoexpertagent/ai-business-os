#!/usr/bin/env python3
"""
Analytics Agent — Performance and metrics tracking.

Orchestrates the full pipeline:
    1. Collect engagement metrics for all published posts (X + Reddit).
    2. Save as daily analytics snapshots.
    3. Generate weekly performance digest with highlights and takeaways.
    4. Dispatch digest to Telegram.

Usage:
    python -m apps.analytics.main                # daily analytics run
    python -m apps.analytics.main --weekly       # weekly digest report
    python -m apps.analytics.main --demo         # use demo metrics (no API calls)
    python -m apps.analytics.main --dry-run      # log only
"""

import argparse
import asyncio
import os
import sys
from typing import Optional

from apps.analytics.tracker import collect_metrics, load_publish_history
from apps.analytics.reporter import (
    run_daily_analytics,
    build_weekly_digest_report,
    load_analytics_history,
)
from apps.shared.logger import app_logger
from apps.shared.telegram import TelegramNotifier

logger = app_logger.bind(module="analytics")

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ── Analytics Agent ────────────────────────────────────────────────────────────


class AnalyticsAgent:
    """Analytics Agent - performance tracking and reporting."""

    def __init__(
        self,
        enable_telegram: bool = True,
        dry_run: bool = False,
        demo_mode: bool = False,
    ):
        self.name = "Analytics Agent"
        self.description = "Performance and metrics tracking"
        self.enable_telegram = enable_telegram
        self.dry_run = dry_run
        self.demo_mode = demo_mode
        self.notifier: Optional[TelegramNotifier] = None

        if enable_telegram and not dry_run:
            self.notifier = TelegramNotifier()
        logger.info(
            f"{self.name} initialized (telegram={enable_telegram}, "
            f"dry_run={dry_run}, demo={demo_mode})"
        )

    def run_daily(self) -> dict:
        """Run a daily analytics collection and save snapshot."""
        logger.info(f"Starting {self.name} daily collection...")

        if self.dry_run:
            entries = load_publish_history()
            metrics = collect_metrics(entries, demo_mode=self.demo_mode)
            logger.info(f"[DRY RUN] Collected {len(metrics)} metrics")
            return {"total_posts": len(metrics)}

        summary = run_daily_analytics(demo_mode=self.demo_mode)
        logger.info(f"Daily analytics: {summary['total_posts']} posts, "
                    f"{summary['total_engagements']} engagements, "
                    f"{summary['avg_engagement_rate']}% avg rate")
        return summary

    def run_weekly(self) -> Optional[str]:
        """Run a full weekly digest and dispatch to Telegram."""
        logger.info(f"Starting {self.name} weekly digest...")

        if self.dry_run:
            report = build_weekly_digest_report(demo_mode=self.demo_mode)
            logger.info(f"[DRY RUN] Weekly digest built ({len(report)} chars)")
            print(report)
            return report

        report = build_weekly_digest_report(demo_mode=self.demo_mode)

        if self.notifier:
            success = self.notifier.send_message(report)
            if success:
                logger.info("Weekly digest dispatched to Telegram")
            else:
                logger.warning("Failed to dispatch weekly digest")

        return report

    async def start(self):
        """Continuously run analytics (daemon mode)."""
        logger.info(f"Starting {self.name} in daemon mode")
        while True:
            self.run_daily()
            logger.info(f"{self.name} sleeping 24 hours...")
            await asyncio.sleep(24 * 3600)

    def stop(self):
        logger.info(f"Stopping {self.name}")


# ── CLI entry point ───────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Business OS - Analytics Agent (Performance Tracking)",
    )
    parser.add_argument(
        "--weekly",
        action="store_true",
        help="Generate and dispatch weekly performance digest",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use demo metrics (no live API calls)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log only, no file writes or messages",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="Skip Telegram dispatch",
    )
    return parser.parse_args()


async def main():
    args = parse_args()
    agent = AnalyticsAgent(
        enable_telegram=not args.no_telegram,
        dry_run=args.dry_run,
        demo_mode=args.demo,
    )

    try:
        if args.weekly:
            report = agent.run_weekly()
            if args.dry_run or args.no_telegram:
                print(report if report else "No report generated.")
        else:
            summary = agent.run_daily()
            print(
                f"Daily analytics: {summary['total_posts']} posts tracked, "
                f"{summary.get('total_engagements', 0)} engagements"
            )
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
        agent.stop()


if __name__ == "__main__":
    asyncio.run(main())
