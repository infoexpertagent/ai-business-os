#!/usr/bin/env python3
"""
Alert Engine — Detects anomalies, strategic shifts, and high-priority
monitoring alerts from X/Twitter data.

Detection capabilities:
    - Viral velocity: posts gaining unusually high engagement relative to baseline
    - Sentiment shifts: sudden changes in account or topic sentiment
    - Strategic signals: posts containing high-value keywords (funding, launch, pivot)

Dispatches critical alerts to Telegram with direct post links and AI summary points.
"""

import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from apps.monitor.x_monitor import Tweet, compute_sentiment, load_accounts
from apps.shared.logger import app_logger

logger = app_logger.bind(module="monitor.alert_engine")

# ── Constants ─────────────────────────────────────────────────────────────────

STATE_FILE = "data/monitor_state.json"
ALERTS_FILE = "data/monitor_alerts.json"
DEFAULT_ALERT_THRESHOLDS = {
    "viral_engagement_rate": 10.0,
    "sentiment_shift_delta": 0.3,
    "min_strategic_keyword_weight": 1,
    "max_alerts_per_run": 10,
}

# ── Data Models ────────────────────────────────────────────────────────────────


@dataclass
class Alert:
    """A single monitoring alert."""
    alert_type: str            # "viral", "sentiment_shift", "strategic", "anomaly"
    priority: str              # "high", "medium", "low"
    account_handle: str
    tweet_id: str
    tweet_url: str
    tweet_text: str
    headline: str
    detail: str
    score: float = 0.0
    timestamp: float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()


# ── State Persistence ──────────────────────────────────────────────────────────


def load_state() -> dict:
    """Load previous monitoring run state for cross-run comparisons."""
    if not os.path.isfile(STATE_FILE):
        return {"runs": [], "last_seen_tweets": {}, "account_baselines": {}}
    try:
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        logger.warning(f"Corrupt state file {STATE_FILE}, resetting")
        return {"runs": [], "last_seen_tweets": {}, "account_baselines": {}}


def save_state(state: dict):
    """Persist monitoring state for the next run."""
    Path(os.path.dirname(STATE_FILE)).mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    logger.info(f"Monitoring state saved to {STATE_FILE}")


# ── Viral Velocity Detection ────────────────────────────────────────────────────


def detect_viral_velocity(tweets: List[Tweet], threshold: float = 10.0) -> List[Alert]:
    """
    Detect posts with unusually high engagement rate.

    Engagement rate = (likes + retweets*2 + replies*1.5) / followers * 100.
    Flags posts where rate exceeds the threshold.
    """
    alerts: List[Alert] = []
    for tw in tweets:
        if tw.followers_count <= 0:
            continue
        engagement_rate = (
            (tw.like_count + tw.retweet_count * 2 + tw.reply_count * 1.5)
            / max(tw.followers_count, 1)
            * 100
        )
        if engagement_rate >= threshold:
            alerts.append(Alert(
                alert_type="viral",
                priority="high" if engagement_rate >= threshold * 2 else "medium",
                account_handle=tw.account_handle,
                tweet_id=tw.id,
                tweet_url=tw.url,
                tweet_text=tw.text,
                headline=f"🔥 Viral post by @{tw.account_handle}",
                detail=(
                    f"Engagement rate: {engagement_rate:.1f}% "
                    f"(❤️ {tw.like_count} / 🔁 {tw.retweet_count} / "
                    f"💬 {tw.reply_count}) on {tw.followers_count:,} followers"
                ),
                score=round(engagement_rate, 1),
            ))
    logger.info(f"Viral velocity: {len(alerts)} alerts from {len(tweets)} tweets (threshold={threshold}%)")
    return alerts


# ── Strategic Signal Detection ──────────────────────────────────────────────────


def _load_strategic_keywords(cfg: dict) -> Dict[str, List[str]]:
    """Extract keyword watchlist from config, grouped by category."""
    watchlist = cfg.get("keyword_watchlist", {})
    return {
        "strategic": [k.lower() for k in watchlist.get("strategic", [])],
        "product": [k.lower() for k in watchlist.get("product", [])],
        "sentiment": [k.lower() for k in watchlist.get("sentiment", [])],
    }


def detect_strategic_signals(
    tweets: List[Tweet],
    cfg: dict,
    min_weight: int = 1,
) -> List[Alert]:
    """
    Detect posts containing high-value strategic keywords.

    Categories:
        - strategic: funding, acquisition, partnership, restructuring
        - product: launch, release, announce
        - sentiment: concern, risk, milestone

    Alerts are prioritised by how many strategic keywords match.
    """
    keywords = _load_strategic_keywords(cfg)
    alerts: List[Alert] = []

    priority_map = {
        "strategic": 3,
        "product": 2,
        "sentiment": 1,
    }

    for tw in tweets:
        lower_text = tw.text.lower()
        matched: Dict[str, List[str]] = defaultdict(list)

        for category, kws in keywords.items():
            for kw in kws:
                if kw in lower_text:
                    matched[category].append(kw)

        if not matched:
            continue

        # Weight by category importance
        weight = sum(priority_map.get(cat, 1) * len(kws) for cat, kws in matched.items())

        if weight >= min_weight:
            # Determine priority
            if matched.get("strategic"):
                priority = "high"
                prefix = "🚨"
            elif matched.get("product"):
                priority = "medium"
                prefix = "📦"
            else:
                priority = "low"
                prefix = "👁️"

            detail_parts = []
            for cat, kws in matched.items():
                detail_parts.append(f"{cat}: {', '.join(kws)}")
            detail_str = " | ".join(detail_parts)

            alerts.append(Alert(
                alert_type="strategic",
                priority=priority,
                account_handle=tw.account_handle,
                tweet_id=tw.id,
                tweet_url=tw.url,
                tweet_text=tw.text,
                headline=f"{prefix} Strategic signal from @{tw.account_handle}",
                detail=f"Matched keywords — {detail_str}",
                score=float(weight),
            ))

    logger.info(f"Strategic signals: {len(alerts)} alerts from {len(tweets)} tweets")
    return alerts


# ── Sentiment Shift Detection ───────────────────────────────────────────────────


def detect_sentiment_shifts(
    tweets: List[Tweet],
    state: dict,
    delta_threshold: float = 0.3,
) -> List[Alert]:
    """
    Detect significant sentiment changes compared to baseline.

    Groups tweets by account, computes average sentiment, and compares
    against the stored baseline from previous runs.
    """
    alerts: List[Alert] = []
    baselines = state.get("account_baselines", {})

    # Group tweets by account
    account_tweets: Dict[str, List[Tweet]] = defaultdict(list)
    for tw in tweets:
        account_tweets[tw.account_handle].append(tw)

    for handle, tw_list in account_tweets.items():
        if not tw_list:
            continue

        current_avg = sum(t.sentiment for t in tw_list) / len(tw_list)
        prev = baselines.get(handle, {})
        prev_avg = prev.get("avg_sentiment", current_avg)

        delta = current_avg - prev_avg
        if abs(delta) >= delta_threshold:
            direction = "positive" if delta > 0 else "negative"
            priority = "high" if abs(delta) >= delta_threshold * 2 else "medium"
            emoji = "🟢" if delta > 0 else "🔴"

            alerts.append(Alert(
                alert_type="sentiment_shift",
                priority=priority,
                account_handle=handle,
                tweet_id="",
                tweet_url=f"https://x.com/{handle}",
                tweet_text="",
                headline=f"{emoji} Sentiment shift detected for @{handle}",
                detail=(
                    f"Sentiment moved {direction}: {prev_avg:.2f} → {current_avg:.2f} "
                    f"(Δ={delta:+.2f}, threshold={delta_threshold}) "
                    f"across {len(tw_list)} tweets"
                ),
                score=round(abs(delta), 3),
            ))

    logger.info(f"Sentiment shifts: {len(alerts)} alerts from {len(account_tweets)} accounts (threshold={delta_threshold})")
    return alerts


# ── Alert Aggregation and Dedup ─────────────────────────────────────────────────


def deduplicate_alerts(alerts: List[Alert], seen: set) -> List[Alert]:
    """Filter out alerts already seen in previous runs."""
    fresh = []
    for alert in alerts:
        key = f"{alert.alert_type}:{alert.account_handle}:{alert.tweet_id}"
        if key not in seen:
            seen.add(key)
            fresh.append(alert)
    return fresh


# ── Alert Dispatch (Telegram) ───────────────────────────────────────────────────


def format_alert_message(alert: Alert, include_text: bool = True) -> str:
    """
    Format an alert as an HTML message suitable for Telegram.
    """
    lines = [f"<b>{alert.headline}</b>"]

    if include_text and alert.tweet_text:
        # Truncate tweet text for display
        text = alert.tweet_text[:200] + "…" if len(alert.tweet_text) > 200 else alert.tweet_text
        lines.append(f"<i>{text}</i>")

    if alert.tweet_url:
        lines.append(f"🔗 <a href=\"{alert.tweet_url}\">View on X</a>")

    lines.append(f"📊 {alert.detail}")

    priority_emoji = {"high": "🔴 HIGH", "medium": "🟡 MEDIUM", "low": "🔵 LOW"}
    lines.append(f"<b>[{priority_emoji.get(alert.priority, alert.priority)}]</b>")

    return "\n".join(lines)


def build_summary_report(
    alerts: List[Alert],
    total_tweets: int,
    accounts_monitored: int,
) -> str:
    """
    Build a comprehensive monitoring summary for Telegram dispatch.
    """
    lines = [
        "<b>👁️ Founder & Competitor Monitor</b>",
        f"<i>{accounts_monitored} accounts · {total_tweets} tweets analysed</i>\n",
    ]

    if not alerts:
        lines.append("✅ No anomalies detected this cycle.")
        lines.append("\n<i>— AI Business OS Monitor</i>")
        return "\n".join(lines)

    # Group by priority
    high = [a for a in alerts if a.priority == "high"]
    medium = [a for a in alerts if a.priority == "medium"]
    low = [a for a in alerts if a.priority == "low"]

    if high:
        lines.append(f"<b>🔴 High Priority ({len(high)})</b>")
        for a in high[:5]:
            summary = a.tweet_text[:100] + "…" if len(a.tweet_text) > 100 else a.tweet_text
            lines.append(f"• {a.headline}")
            lines.append(f"  {summary}")
            if a.tweet_url:
                lines.append(f"  <a href=\"{a.tweet_url}\">View</a>")
        lines.append("")

    if medium:
        lines.append(f"<b>🟡 Medium Priority ({len(medium)})</b>")
        for a in medium[:5]:
            lines.append(f"• {a.headline}")
            if a.tweet_url:
                lines.append(f"  {a.detail} · <a href=\"{a.tweet_url}\">View</a>")
        lines.append("")

    if low:
        lines.append(f"<b>🔵 Low Priority ({len(low)})</b>")
        for a in low[:3]:
            lines.append(f"• {a.headline} — {a.detail[:80]}")

    lines.append("\n<i>— AI Business OS Monitor</i>")
    return "\n".join(lines)


def format_high_priority_alert(alert: Alert) -> str:
    """Format a high-priority alert for immediate Telegram dispatch."""
    return format_alert_message(alert, include_text=True)


# ── Main Orchestration ─────────────────────────────────────────────────────────


def run_analysis(
    tweets: List[Tweet],
    cfg: dict = None,
) -> Tuple[List[Alert], dict]:
    """
    Run all detection algorithms and return alerts + updated state.

    Args:
        tweets: Tweets from the current monitoring cycle.
        cfg: Monitored accounts config (loaded if None).

    Returns:
        Tuple of (alerts list, updated state dict).
    """
    if cfg is None:
        cfg = load_accounts()

    thresholds = cfg.get("alert_thresholds", DEFAULT_ALERT_THRESHOLDS)
    viral_threshold = float(thresholds.get("viral_engagement_rate", 10.0))
    sentiment_delta = float(thresholds.get("sentiment_shift_delta", 0.3))
    min_strategic_weight = int(thresholds.get("min_strategic_keyword_weight", 1))
    max_alerts = int(thresholds.get("max_alerts_per_run", 10))

    # Load previous state
    state = load_state()
    seen_alerts = set(state.get("seen_alert_keys", []))

    all_alerts: List[Alert] = []

    # 1. Viral velocity
    viral = detect_viral_velocity(tweets, threshold=viral_threshold)
    all_alerts.extend(viral)

    # 2. Strategic signals
    strategic = detect_strategic_signals(tweets, cfg, min_weight=min_strategic_weight)
    all_alerts.extend(strategic)

    # 3. Sentiment shifts
    sentiment = detect_sentiment_shifts(tweets, state, delta_threshold=sentiment_delta)
    all_alerts.extend(sentiment)

    # 4. Deduplicate against seen keys
    all_alerts = deduplicate_alerts(all_alerts, seen_alerts)

    # Sort by priority then score
    priority_order = {"high": 0, "medium": 1, "low": 2}
    all_alerts.sort(key=lambda a: (priority_order.get(a.priority, 99), -a.score))

    # Cap at max alerts
    all_alerts = all_alerts[:max_alerts]

    # Update state
    account_sentiments: Dict[str, List[float]] = defaultdict(list)
    for tw in tweets:
        account_sentiments[tw.account_handle].append(tw.sentiment)

    baselines = state.get("account_baselines", {})
    for handle, sentiments in account_sentiments.items():
        baselines[handle] = {
            "avg_sentiment": round(sum(sentiments) / len(sentiments), 3),
            "num_tweets": len(sentiments),
            "last_updated": time.time(),
        }
    state["account_baselines"] = baselines
    state["seen_alert_keys"] = list(seen_alerts)
    state["runs"] = state.get("runs", []) + [{"timestamp": time.time(), "alerts": len(all_alerts)}]
    # Keep only last 30 runs
    state["runs"] = state["runs"][-30:]

    save_state(state)

    logger.info(
        f"Analysis complete: {len(viral)} viral, {len(strategic)} strategic, "
        f"{len(sentiment)} sentiment shifts → {len(all_alerts)} alerts (after dedup + capping)"
    )
    return all_alerts, state


def persist_alerts(alerts: List[Alert]):
    """Write alerts to a JSON file for downstream consumption."""
    Path(os.path.dirname(ALERTS_FILE)).mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.time(),
        "generated_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_alerts": len(alerts),
        "alerts": [
            {
                "type": a.alert_type,
                "priority": a.priority,
                "account_handle": a.account_handle,
                "tweet_id": a.tweet_id,
                "tweet_url": a.tweet_url,
                "headline": a.headline,
                "detail": a.detail,
                "score": a.score,
            }
            for a in alerts
        ],
    }
    with open(ALERTS_FILE, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info(f"Persisted {len(alerts)} alerts to {ALERTS_FILE}")


def dispatch_immediate_alerts(
    alerts: List[Alert],
    notifier,
) -> Tuple[int, int]:
    """
    Send high-priority alerts immediately to Telegram.

    Args:
        alerts: List of all alerts from the analysis.
        notifier: TelegramNotifier instance.

    Returns:
        Tuple of (sent_count, total_high_priority).
    """
    high_priority = [a for a in alerts if a.priority == "high"]
    if not high_priority:
        logger.info("No high-priority alerts to dispatch")
        return 0, 0

    sent = 0
    for alert in high_priority:
        message = format_high_priority_alert(alert)
        success = notifier.send_message(message)
        if success:
            sent += 1
            logger.info(f"Dispatched high-priority alert: {alert.headline}")
        else:
            logger.warning(f"Failed to dispatch alert: {alert.headline}")

    return sent, len(high_priority)


# ── Historical alert loading ────────────────────────────────────────────────────


def load_alerts(path: str = ALERTS_FILE) -> List[dict]:
    """Load persisted alerts for external use."""
    if not os.path.isfile(path):
        return []
    with open(path, "r") as f:
        data = json.load(f)
    return data.get("alerts", [])


if __name__ == "__main__":
    # Quick self-test with demo data
    import asyncio
    from apps.monitor.x_monitor import parse_accounts, fetch_all_accounts

    cfg = load_accounts()
    accounts = parse_accounts(cfg)
    tweets = asyncio.run(fetch_all_accounts(accounts[:3], limit=5))
    alerts, state = asyncio.run(run_analysis(tweets, cfg))
    print(f"Generated {len(alerts)} alerts:")
    for a in alerts:
        print(f"  [{a.priority}] {a.headline}")
