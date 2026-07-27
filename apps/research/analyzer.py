#!/usr/bin/env python3
"""
Research Analyzer - Scores fetched items for relevancy, viral potential,
and technical authority using LLM endpoints (OpenAI API).

Outputs top-scoring items into a JSON queue file for downstream consumers.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import List, Optional

import yaml
from openai import OpenAI

from apps.research.fetcher import ResearchItem, load_sources
from apps.shared.logger import app_logger

logger = app_logger.bind(module="research.analyzer")

# ── Configuration ─────────────────────────────────────────────────────────────

# Minimum composite score (0.0 – 1.0) for an item to be enqueued
MIN_SCORE_TO_QUEUE = 0.50
# Maximum items to persist per run
MAX_ITEMS_PER_RUN = 2  # Strict top-2 output: only the highest-scoring items survive
# Queue file path
QUEUE_FILE = "data/content_queue.json"

# Composite score weights
RELEVANCE_WEIGHT = 0.40
VIRALITY_WEIGHT = 0.30
AUTHORITY_WEIGHT = 0.30


# ── Scored data model ─────────────────────────────────────────────────────────


class ScoredItem:
    """Wrapper around ResearchItem with added score dimensions and context."""

    __slots__ = (
        "item", "relevance", "virality", "authority", "composite",
        "virality_100", "context_summary",
    )

    def __init__(
        self,
        item: ResearchItem,
        relevance: float = 0.0,
        virality: float = 0.0,
        authority: float = 0.0,
        virality_100: int = 0,
        context_summary: str = "",
    ):
        self.item = item
        self.relevance = relevance
        self.virality = virality
        self.authority = authority
        self.composite = (
            relevance * RELEVANCE_WEIGHT
            + virality * VIRALITY_WEIGHT
            + authority * AUTHORITY_WEIGHT
        )
        self.virality_100 = virality_100    # 0-100 engagement/virality score
        self.context_summary = context_summary  # 2-sentence plain-English summary

    def to_dict(self) -> dict:
        return {
            "source": self.item.source,
            "source_url": self.item.source_url,
            "title": self.item.title,
            "url": self.item.url,
            "summary": self.item.summary[:300] if self.item.summary else "",
            "author": self.item.author,
            "published": self.item.published,
            "score": self.item.score,
            "category": self.item.category,
            "metrics": {
                "relevance": round(self.relevance, 3),
                "virality": round(self.virality, 3),
                "authority": round(self.authority, 3),
                "composite": round(self.composite, 3),
                "virality_100": self.virality_100,
            },
            "context_summary": self.context_summary,
            "fetched_at": self.item.fetched_at,
        }

    def __repr__(self) -> str:
        return (
            f"ScoredItem(title={self.item.title!r}, "
            f"composite={self.composite:.3f})"
        )


# ── Keyword-based fallback scorer ─────────────────────────────────────────────


def _build_keyword_patterns(config: dict) -> dict:
    """Compile keyword triggers into regex patterns, grouped by priority."""
    triggers = config.get("keyword_triggers", {})
    patterns = {}
    for priority, keywords in triggers.items():
        # Escape each keyword and join as alternation (case-insensitive)
        pattern = "|".join(re.escape(kw) for kw in keywords)
        patterns[priority] = re.compile(pattern, re.IGNORECASE)
    return patterns


def _keyword_score(item: ResearchItem, patterns: dict) -> float:
    """Compute a quick keyword-based relevance score (0–1) as a fallback / baseline."""
    text = f"{item.title} {item.summary}"
    score = 0.0
    if patterns.get("high_priority") and patterns["high_priority"].search(text):
        score += 0.5
    if patterns.get("medium_priority") and patterns["medium_priority"].search(text):
        score += 0.3
    if patterns.get("low_priority") and patterns["low_priority"].search(text):
        score += 0.1
    # Also boost by Reddit score if available (normalised)
    if item.score > 0:
        score += min(item.score / 5000, 0.2)
    return min(score, 1.0)


# ── LLM scorer ────────────────────────────────────────────────────────────────


def _build_llm_prompt(item: ResearchItem) -> str:
    """Build the scoring prompt for the LLM — now also returns context summary."""
    return f"""You are a research analyst evaluating content for a business intelligence system.
Score the following item, and write a short context summary.

**Relevancy** — How relevant is this to a tech / AI / startup audience? (0.0 to 1.0)
**Virality Potential** — How likely is this to spread / trend? (0.0 to 1.0)
**Technical Authority** — Does it come from or refer to authoritative sources? (0.0 to 1.0)
**Engagement Score** — Rate 0-100 how engaging/viral this is for our specific audience.
**Context Summary** — EXACTLY 2 sentences max. Sentence 1: What happened. Sentence 2: Why it matters for our growth/audience.

Respond ONLY with valid JSON on one line like:
{{"relevance": 0.85, "virality": 0.60, "authority": 0.90, "virality_100": 72, "context_summary": "OpenAI released GPT-5 with native agentic capabilities. This matters because it will reshape how AI agents are built, opening new opportunities for automation startups."}}

Title: {item.title}
Source: {item.source}
Summary: {item.summary[:400]}
Original Score (upvotes): {item.score}
"""


def _llm_score_item(client: OpenAI, model: str, item: ResearchItem) -> dict:
    """Score a single item via the LLM — returns relevance, virality, authority,
    virality_100 (0-100), and context_summary."""
    prompt = _build_llm_prompt(item)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=250,
        )
        raw = resp.choices[0].message.content.strip()
        # The response should be JSON — try to parse it
        # Remove markdown code fences if present
        if raw.startswith("```"):
            raw = raw.strip("`").strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()
        scores = json.loads(raw)
        return {
            "relevance": float(scores.get("relevance", 0)),
            "virality": float(scores.get("virality", 0)),
            "authority": float(scores.get("authority", 0)),
            "virality_100": int(scores.get("virality_100", 0)),
            "context_summary": str(scores.get("context_summary", "")),
        }
    except Exception as e:
        logger.warning(f"LLM scoring failed for '{item.title[:60]}': {e}")
        return {}


def score_items(
    items: List[ResearchItem],
    config: Optional[dict] = None,
    use_llm: bool = True,
) -> List[ScoredItem]:
    """
    Score a list of ResearchItems using LLM (primary) + keyword fallback.

    Args:
        items: List of items to score.
        config: Research sources config dict (loads if None).
        use_llm: If False, skip LLM and use keyword scoring only.

    Returns:
        List of ScoredItem sorted by composite score descending.
    """
    if config is None:
        config = load_sources()

    # Load scoring weights from config
    scoring = config.get("scoring", {})
    global RELEVANCE_WEIGHT, VIRALITY_WEIGHT, AUTHORITY_WEIGHT
    global MIN_SCORE_TO_QUEUE, MAX_ITEMS_PER_RUN
    RELEVANCE_WEIGHT = float(scoring.get("relevance_weight", RELEVANCE_WEIGHT))
    VIRALITY_WEIGHT = float(scoring.get("virality_weight", VIRALITY_WEIGHT))
    AUTHORITY_WEIGHT = float(scoring.get("authority_weight", AUTHORITY_WEIGHT))
    MIN_SCORE_TO_QUEUE = float(scoring.get("min_score_to_queue", MIN_SCORE_TO_QUEUE))
    MAX_ITEMS_PER_RUN = int(scoring.get("max_items_per_run", MAX_ITEMS_PER_RUN))

    # Build keyword patterns for fallback
    patterns = _build_keyword_patterns(config)

    # Initialise LLM client if available
    client = None
    model = "gpt-4o-mini"
    if use_llm:
        api_key = os.getenv("OPENAI_API_KEY", "")
        if api_key and api_key != "your_openai_api_key_here":
            try:
                client = OpenAI(api_key=api_key)
                logger.info("LLM scorer initialised with OpenAI")
            except Exception as e:
                logger.warning(f"Failed to init OpenAI client: {e}")
        else:
            logger.info("No OPENAI_API_KEY set — falling back to keyword scoring")

    scored: List[ScoredItem] = []
    for i, item in enumerate(items):
        if client:
            scores = _llm_score_item(client, model, item)
            relevance = scores.get("relevance", _keyword_score(item, patterns))
            virality = scores.get("virality", _keyword_score(item, patterns))
            authority = scores.get("authority", _keyword_score(item, patterns))
            virality_100 = scores.get("virality_100", 0)
            context_summary = scores.get("context_summary", "")
        else:
            kw = _keyword_score(item, patterns)
            relevance = kw
            virality = kw * 0.8  # discount virality when no LLM
            authority = kw * 0.9
            virality_100 = int(kw * 100 * 0.8)
            context_summary = ""

        si = ScoredItem(item, relevance, virality, authority,
                        virality_100, context_summary)
        scored.append(si)
        logger.debug(f"Scored [{i + 1}/{len(items)}]: {si}")

    # Sort descending by composite score
    scored.sort(key=lambda s: s.composite, reverse=True)
    logger.info(
        f"Scored {len(scored)} items. "
        f"Top: '{scored[0].item.title[:60]}' ({scored[0].composite:.3f})"
    )
    return scored


# ── Queue persistence ─────────────────────────────────────────────────────────


def save_queue(
    scored_items: List[ScoredItem],
    queue_file: str = QUEUE_FILE,
    max_items: int = MAX_ITEMS_PER_RUN,
    min_score: float = MIN_SCORE_TO_QUEUE,
) -> int:
    """
    Persist top-scoring items to the content queue JSON file.

    Args:
        scored_items: Items sorted by composite (best first).
        queue_file: Path to the queue file.
        max_items: Maximum items to persist.
        min_score: Minimum composite score threshold.

    Returns:
        Number of items written.
    """
    # Ensure data directory exists
    Path(os.path.dirname(queue_file)).mkdir(parents=True, exist_ok=True)

    # Filter and limit
    qualified = [si for si in scored_items if si.composite >= min_score][:max_items]

    # Deduplicate by URL
    seen_urls = set()
    unique = []
    for si in qualified:
        if si.item.url not in seen_urls:
            seen_urls.add(si.item.url)
            unique.append(si)

    payload = {
        "generated_at": time.time(),
        "generated_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_fetched": len(scored_items),
        "total_enqueued": len(unique),
        "items": [si.to_dict() for si in unique],
    }

    with open(queue_file, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(
        f"Saved {len(unique)} items to queue file {queue_file} "
        f"(filtered from {len(qualified)} qualified / {len(scored_items)} total)"
    )
    return len(unique)


def load_queue(queue_file: str = QUEUE_FILE) -> List[dict]:
    """Load the current content queue for downstream consumption."""
    if not os.path.isfile(queue_file):
        logger.info(f"Queue file {queue_file} not found — returning empty list")
        return []
    with open(queue_file, "r") as f:
        data = json.load(f)
    items = data.get("items", [])
    logger.info(f"Loaded {len(items)} items from queue file {queue_file}")
    return items


# ── Convenience pipeline ──────────────────────────────────────────────────────


async def run_pipeline(
    config_path: str = "config/research_sources.yaml",
    queue_file: str = QUEUE_FILE,
    use_llm: bool = True,
    daily_mode: bool = False,
) -> int:
    """
    Full research pipeline: fetch → score → save to queue.

    When ``daily_mode`` is True:
        - Enforces 24-hour freshness filter on fetched items.
        - Validates all source URLs are authentic (no placeholders).
        - Filters items to only configured allowed categories.

    Args:
        config_path: Path to YAML config.
        queue_file: Path to output queue JSON.
        use_llm: Whether to use LLM scoring.
        daily_mode: Enable strict daily pipeline filtering.

    Returns:
        Number of items enqueued.
    """
    from apps.research.fetcher import fetch_all

    cfg = load_sources(config_path)
    items = await fetch_all(cfg, daily_mode=daily_mode)

    # Category enforcement for daily mode
    if daily_mode:
        allowed = set(cfg.get("allowed_categories", []))
        if allowed:
            before = len(items)
            items = [it for it in items if it.category in allowed]
            filtered = before - len(items)
            if filtered:
                logger.info(f"Filtered out {filtered} item(s) not in allowed categories")

    scored = score_items(items, config=cfg, use_llm=use_llm)
    count = save_queue(scored, queue_file=queue_file)
    return count


if __name__ == "__main__":
    import asyncio
    count = asyncio.run(run_pipeline())
    print(f"Enqueued {count} items.")
