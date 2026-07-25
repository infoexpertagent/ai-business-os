#!/usr/bin/env python3
"""
Analytics Reporter — Computes engagement rates, identifies top-performing
patterns, compares against historical data, and generates weekly digest reports.

Outputs:
    - Daily analytics snapshots saved to data/analytics_history.json
    - Weekly digest reports formatted for Telegram dispatch
    - Actionable takeaways based on content-type and platform performance
"""

import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from apps.analytics.tracker import PostMetric, load_publish_history, collect_metrics
from apps.shared.logger import app_logger

logger = app_logger.bind(module="analytics.reporter")

# ── Constants ─────────────────────────────────────────────────────────────────

ANALYTICS_FILE = "data/analytics_history.json"


# ═══════════════════════════════════════════════════════════════════════════════
# Data Persistence
# ═══════════════════════════════════════════════════════════════════════════════


def load_analytics_history(path: str = ANALYTICS_FILE) -> dict:
    """Load the analytics history from disk."""
    if not os.path.isfile(path):
        return {"snapshots": [], "aggregates": {}}
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        logger.warning(f"Corrupt analytics file {path}, resetting")
        return {"snapshots": [], "aggregates": {}}


def save_analytics_history(data: dict, path: str = ANALYTICS_FILE):
    """Persist analytics history."""
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"Analytics history saved to {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Daily Snapshot
# ═══════════════════════════════════════════════════════════════════════════════


def compute_snapshot_summary(metrics: List[PostMetric]) -> dict:
    """Compute aggregate statistics for a set of post metrics."""
    if not metrics:
        return {
            "total_posts": 0,
            "total_engagements": 0,
            "avg_engagement_rate": 0.0,
            "by_platform": {},
            "by_content_type": {},
            "top_posts": [],
        }

    total_engagements = sum(
        m.likes + m.retweets + m.replies + m.quotes + m.upvotes + m.comments
        for m in metrics
    )
    avg_rate = round(
        sum(m.engagement_rate for m in metrics) / len(metrics), 2
    ) if metrics else 0.0

    # Group by platform
    by_platform: dict = {}
    for m in metrics:
        pf = m.platform
        if pf not in by_platform:
            by_platform[pf] = {"count": 0, "total_engagements": 0, "sum_rates": 0.0}
        by_platform[pf]["count"] += 1
        by_platform[pf]["total_engagements"] += m.likes + m.retweets + m.replies + m.quotes + m.upvotes + m.comments
        by_platform[pf]["sum_rates"] += m.engagement_rate

    for pf, data in by_platform.items():
        data["avg_engagement_rate"] = round(data["sum_rates"] / data["count"], 2) if data["count"] else 0.0
        del data["sum_rates"]

    # Group by content type
    by_type: dict = {}
    for m in metrics:
        ct = m.content_type or "unknown"
        if ct not in by_type:
            by_type[ct] = {"count": 0, "total_engagements": 0, "sum_rates": 0.0}
        by_type[ct]["count"] += 1
        by_type[ct]["total_engagements"] += m.likes + m.retweets + m.replies + m.quotes + m.upvotes + m.comments
        by_type[ct]["sum_rates"] += m.engagement_rate

    for ct, data in by_type.items():
        data["avg_engagement_rate"] = round(data["sum_rates"] / data["count"], 2) if data["count"] else 0.0
        del data["sum_rates"]

    # Top 5 posts by engagement rate
    sorted_metrics = sorted(metrics, key=lambda m: m.engagement_rate, reverse=True)
    top_posts = [
        {
            "record_id": m.record_id,
            "platform": m.platform,
            "content_type": m.content_type,
            "post_url": m.post_url,
            "title": m.title,
            "engagement_rate": m.engagement_rate,
        }
        for m in sorted_metrics[:5]
    ]

    return {
        "total_posts": len(metrics),
        "total_engagements": total_engagements,
        "avg_engagement_rate": avg_rate,
        "by_platform": by_platform,
        "by_content_type": by_type,
        "top_posts": top_posts,
    }


def save_daily_snapshot(
    metrics: List[PostMetric],
    path: str = ANALYTICS_FILE,
) -> dict:
    """
    Save today's metrics as a daily snapshot in the analytics history.

    Merges with existing history to avoid overwriting previous days.

    Returns:
        The summary dict for today.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    summary = compute_snapshot_summary(metrics)

    snapshot = {
        "date": today,
        "collected_at": time.time(),
        "post_count": len(metrics),
        "summary": summary,
        "posts": [m.to_dict() for m in metrics],
    }

    history = load_analytics_history(path)

    # Replace existing snapshot for today, or append
    history["snapshots"] = [s for s in history.get("snapshots", []) if s.get("date") != today]
    history["snapshots"].append(snapshot)

    # Recompute all-time aggregates
    history["aggregates"] = compute_all_time_aggregates(history["snapshots"])

    save_analytics_history(history, path)
    logger.info(f"Saved daily snapshot for {today} ({len(metrics)} posts)")
    return summary


# ═══════════════════════════════════════════════════════════════════════════════
# Aggregates
# ═══════════════════════════════════════════════════════════════════════════════


def compute_all_time_aggregates(snapshots: List[dict]) -> dict:
    """Compute all-time aggregate statistics from all snapshots."""
    if not snapshots:
        return {
            "total_snapshots": 0,
            "total_posts": 0,
            "total_engagements": 0,
            "avg_engagement_rate": 0.0,
            "best_content_type": "",
            "best_platform": "",
        }

    all_posts = []
    for snap in snapshots:
        all_posts.extend(snap.get("posts", []))

    if not all_posts:
        return {"total_snapshots": len(snapshots), "total_posts": 0}

    total_engagements = sum(
        p.get("likes", 0) + p.get("retweets", 0) + p.get("replies", 0)
        + p.get("quotes", 0) + p.get("upvotes", 0) + p.get("comments", 0)
        for p in all_posts
    )
    rates = [p.get("engagement_rate", 0) for p in all_posts if p.get("engagement_rate", 0) > 0]
    avg_rate = round(sum(rates) / len(rates), 2) if rates else 0.0

    # Best content type by avg engagement rate
    by_type: dict = defaultdict(list)
    for p in all_posts:
        ct = p.get("content_type", "unknown")
        if p.get("engagement_rate", 0) > 0:
            by_type[ct].append(p["engagement_rate"])
    best_ct = max(by_type, key=lambda k: sum(by_type[k]) / len(by_type[k])) if by_type else ""

    # Best platform by avg engagement rate
    by_platform: dict = defaultdict(list)
    for p in all_posts:
        pf = p.get("platform", "unknown")
        if p.get("engagement_rate", 0) > 0:
            by_platform[pf].append(p["engagement_rate"])
    best_pf = max(by_platform, key=lambda k: sum(by_platform[k]) / len(by_platform[k])) if by_platform else ""

    return {
        "total_snapshots": len(snapshots),
        "total_posts": len(all_posts),
        "total_engagements": total_engagements,
        "avg_engagement_rate": avg_rate,
        "best_content_type": best_ct,
        "best_platform": best_pf,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Digest Report Builder
# ═══════════════════════════════════════════════════════════════════════════════


def _rate_to_stars(rate: float) -> str:
    """Convert a 0-100 engagement rate to a visual star rating."""
    if rate >= 10:
        return "⭐⭐⭐"
    elif rate >= 5:
        return "⭐⭐"
    elif rate >= 2:
        return "⭐"
    return "·"


def build_weekly_digest(snapshots: List[dict]) -> str:
    """
    Build an HTML-formatted weekly performance digest for Telegram.

    Includes:
        - Overall stats (posts, engagements, avg rate)
        - Performance by platform and content type
        - Top 3 performing posts with links
        - Comparison with previous week
        - Actionable takeaways

    Args:
        snapshots: List of daily snapshot dicts from the past 7 days.

    Returns:
        HTML string formatted for Telegram.
    """
    if not snapshots:
        return "<b>📊 Weekly Performance Digest</b>\n\nNo data available this week."

    # Compute week totals
    all_posts = []
    for snap in snapshots:
        all_posts.extend(snap.get("posts", []))

    if not all_posts:
        return "<b>📊 Weekly Performance Digest</b>\n\nNo posts published this week."

    total_posts = len(all_posts)
    total_engagements = sum(
        p.get("likes", 0) + p.get("retweets", 0) + p.get("replies", 0)
        + p.get("quotes", 0) + p.get("upvotes", 0) + p.get("comments", 0)
        for p in all_posts
    )
    rates = [p.get("engagement_rate", 0) for p in all_posts if p.get("engagement_rate", 0) > 0]
    avg_rate = round(sum(rates) / len(rates), 2) if rates else 0.0

    # Platform breakdown
    x_posts = [p for p in all_posts if p.get("platform") == "x"]
    reddit_posts = [p for p in all_posts if p.get("platform") == "reddit"]

    x_eng = sum(p.get("likes", 0) + p.get("retweets", 0) + p.get("replies", 0) + p.get("quotes", 0) for p in x_posts)
    reddit_eng = sum(p.get("upvotes", 0) + p.get("comments", 0) for p in reddit_posts)

    x_rates = [p.get("engagement_rate", 0) for p in x_posts if p.get("engagement_rate", 0) > 0]
    reddit_rates = [p.get("engagement_rate", 0) for p in reddit_posts if p.get("engagement_rate", 0) > 0]
    x_avg_rate = round(sum(x_rates) / len(x_rates), 2) if x_rates else 0
    reddit_avg_rate = round(sum(reddit_rates) / len(reddit_rates), 2) if reddit_rates else 0

    # Top 3 posts by engagement rate
    sorted_posts = sorted(all_posts, key=lambda p: p.get("engagement_rate", 0), reverse=True)
    top3 = sorted_posts[:3]

    # Content type breakdown
    by_type: dict = defaultdict(list)
    for p in all_posts:
        by_type[p.get("content_type", "unknown")].append(p.get("engagement_rate", 0))

    # Build the message
    lines = [
        "<b>📊 Weekly Performance Digest</b>",
        f"<i>{len(snapshots)} days · {total_posts} posts · {total_engagements} total engagements</i>\n",
    ]

    # Overall
    lines.append(f"<b>Overall</b>")
    lines.append(f"  ✦ Posts: {total_posts}")
    lines.append(f"  ✦ Engagements: {total_engagements}")
    lines.append(f"  ✦ Avg engagement rate: {avg_rate}%")
    lines.append("")

    # By platform
    lines.append(f"<b>By Platform</b>")
    lines.append(f"  🐦 X:       {len(x_posts)} posts · {x_eng} eng · {x_avg_rate}% avg")
    lines.append(f"  🤖 Reddit:  {len(reddit_posts)} posts · {reddit_eng} eng · {reddit_avg_rate}% avg")
    lines.append("")

    # By content type
    lines.append(f"<b>By Content Type</b>")
    type_labels = {"x_tweet": "🐦 Tweet", "x_thread": "🧵 Thread", "reddit_post": "📝 Reddit Post"}
    for ct, rates_list in sorted(by_type.items(), key=lambda x: sum(x[1]) / len(x[1]) if x[1] else 0, reverse=True):
        ct_avg = round(sum(rates_list) / len(rates_list), 2) if rates_list else 0
        label = type_labels.get(ct, ct)
        stars = _rate_to_stars(ct_avg)
        lines.append(f"  {label}: {len(rates_list)} posts · {ct_avg}% avg {stars}")

    lines.append("")

    # Top 3 posts
    if top3:
        lines.append(f"<b>🏆 Top Performing Posts</b>")
        for i, post in enumerate(top3, 1):
            title = (post.get("title") or "Untitled")[:80]
            url = post.get("post_url", "")
            eng_rate = post.get("engagement_rate", 0)
            platform = post.get("platform", "?")
            lines.append(
                f"  {i}. <a href=\"{url}\">{title}</a>"
            )
            lines.append(f"     {platform} · {eng_rate}% engagement rate")
        lines.append("")

    # Actionable takeaways
    lines.append("<b>💡 Actionable Takeaways</b>")
    takeaways = _generate_takeaways(all_posts, by_type)
    for t in takeaways:
        lines.append(f"  • {t}")

    lines.append("")
    lines.append("<i>— AI Business OS Analytics</i>")
    return "\n".join(lines)


def _generate_takeaways(all_posts: List[dict], by_type: dict) -> List[str]:
    """Generate actionable insights based on the data."""
    takeaways: List[str] = []

    if not all_posts:
        takeaways.append("No posts were published this week. Consider ramping up content output.")
        return takeaways

    # Best content type
    if by_type:
        best_ct = max(by_type, key=lambda k: sum(by_type[k]) / len(by_type[k]) if by_type[k] else 0)
        best_rate = round(sum(by_type[best_ct]) / len(by_type[best_ct]), 2) if by_type[best_ct] else 0
        type_labels = {"x_tweet": "Tweets", "x_thread": "Threads", "reddit_post": "Reddit posts"}
        label = type_labels.get(best_ct, best_ct)
        takeaways.append(f"Content type <b>{label}</b> performs best ({best_rate}% avg engagement). Prioritise this format.")

    # Platform comparison
    x_posts = [p for p in all_posts if p.get("platform") == "x"]
    reddit_posts = [p for p in all_posts if p.get("platform") == "reddit"]

    if x_posts and reddit_posts:
        x_rates = [p.get("engagement_rate", 0) for p in x_posts]
        r_rates = [p.get("engagement_rate", 0) for p in reddit_posts]
        x_avg = sum(x_rates) / len(x_rates) if x_rates else 0
        r_avg = sum(r_rates) / len(r_rates) if r_rates else 0
        if x_avg > r_avg * 1.2:
            takeaways.append(f"X outperforms Reddit by {abs(round((x_avg / r_avg - 1) * 100))}%. Double down on X content.")
        elif r_avg > x_avg * 1.2:
            takeaways.append(f"Reddit outperforms X by {abs(round((r_avg / x_avg - 1) * 100))}%. Invest more in Reddit community posts.")

    # Volume suggestion
    if len(all_posts) < 5:
        takeaways.append(f"Only {len(all_posts)} posts this week. Increasing publishing frequency could improve total reach.")

    # High-engagement outlier detection
    high_eng = [p for p in all_posts if p.get("engagement_rate", 0) > 10]
    if high_eng:
        takeaways.append(f"{len(high_eng)} post(s) achieved exceptional engagement (>10%). Analyse what made them resonate and replicate.")

    if not takeaways:
        takeaways.append("Keep publishing consistently. More data needed for pattern analysis.")

    return takeaways


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience Pipeline
# ═══════════════════════════════════════════════════════════════════════════════


def run_daily_analytics(demo_mode: bool = False) -> dict:
    """
    Run the full daily analytics pipeline.

    1. Load publish history.
    2. Collect engagement metrics.
    3. Save daily snapshot.
    4. Return the summary.

    Args:
        demo_mode: Use demo metrics instead of live API calls.

    Returns:
        Today's summary dict.
    """
    entries = load_publish_history()
    metrics = collect_metrics(entries, demo_mode=demo_mode)
    summary = save_daily_snapshot(metrics)
    logger.info(f"Daily analytics complete: {summary['total_posts']} posts tracked")
    return summary


def build_weekly_digest_report(demo_mode: bool = False) -> str:
    """
    Build the full weekly digest report.

    Collects fresh metrics and generates the digest HTML.

    Args:
        demo_mode: Use demo metrics.

    Returns:
        HTML string for Telegram.
    """
    # First, collect today's data
    run_daily_analytics(demo_mode=demo_mode)

    # Load all snapshots from the past 7 days
    history = load_analytics_history()
    snapshots = history.get("snapshots", [])

    # Filter to last 7 days
    week_ago = time.time() - (7 * 86400)
    recent = [s for s in snapshots if s.get("collected_at", 0) >= week_ago]

    return build_weekly_digest(recent)


if __name__ == "__main__":
    report = build_weekly_digest_report(demo_mode=True)
    print(report)
