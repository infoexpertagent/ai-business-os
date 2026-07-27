#!/usr/bin/env python3
"""
Content Generator — Takes research items from the content queue and generates
platform-optimised content using LLM-powered prompt templates.

Supported formats:
    - x_tweet: Single tweet (≤280 chars) for X/Twitter
    - x_thread: Multi-tweet thread (3-6 tweets) for X/Twitter
    - reddit_post: Value-first Reddit post with Markdown formatting

Pipeline:
    load_queue() → select_template() → fill_prompt() → llm_generate() → ContentDraft[]
"""

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openai import OpenAI

from apps.shared.logger import app_logger

logger = app_logger.bind(module="content.generator")

# ── Constants ─────────────────────────────────────────────────────────────────

PROMPTS_DIR = "prompts"
DEFAULT_MODEL = "gpt-4o-mini"

# Banned AI clichés — post-generation filter to strip/reject output containing these.
# Each entry is a regex pattern targeting the cliché phrase with surrounding word
# boundaries so standalone legitimate words are not affected.
BANNED_PHRASE_PATTERNS = [
    r"\bgame[- ]changer\b",
    r"\bdelve\b",                     # catches "delve", "delves", "delved" (was only "delve into")
    r"\bunleash(?:ing)?\b",
    r"\ba?\s*testament\s+to\b",
    r"\blandscape\b",                 # catches standalone "landscape" (was only "the landscape of")
    r"\bin\s+today['’]s\s+(?:digital\s+)?world\b",
    r"\brevolutioniz(?:e|ing)\b",
    r"\brevolutionary\b",
    r"\bcutting[- ]edge\b",
    r"\btransformative\b",
    r"\btransformation\b",
    r"\bthe\s+future\s+of\b",
]
_BANNED_RE = re.compile("|".join(BANNED_PHRASE_PATTERNS), re.IGNORECASE)

# ═══════════════════════════════════════════════════════════════════════════════
# Data Models
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class ContentDraft:
    """A single piece of generated content ready for the content calendar."""
    id: str
    content_type: str          # "x_tweet" | "x_thread" | "reddit_post"
    target_platform: str       # "x" | "reddit"
    source_item_title: str
    source_item_url: str
    source_item_summary: str
    source_item_category: str
    post_body: str             # The generated content
    metadata: dict = field(default_factory=dict)
    generated_at: float = 0.0

    def __post_init__(self):
        if not self.generated_at:
            self.generated_at = time.time()
        if not self.metadata:
            self.metadata = {
                "char_count": len(self.post_body),
                "word_count": len(self.post_body.split()),
            }

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content_type": self.content_type,
            "target_platform": self.target_platform,
            "source_item_title": self.source_item_title,
            "source_item_url": self.source_item_url,
            "source_item_summary": self.source_item_summary[:200],
            "source_item_category": self.source_item_category,
            "post_body": self.post_body,
            "metadata": self.metadata,
            "generated_at": self.generated_at,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Prompt Template Loader
# ═══════════════════════════════════════════════════════════════════════════════


CONTENT_TYPE_MAP = {
    "x_tweet": ("x", "prompts/x_tweet.txt"),
    "x_thread": ("x", "prompts/x_thread.txt"),
    "reddit_post": ("reddit", "prompts/reddit_post.txt"),
}


def load_prompt_template(content_type: str) -> str:
    """Load a prompt template file from the prompts directory."""
    if content_type not in CONTENT_TYPE_MAP:
        raise ValueError(f"Unknown content type: {content_type}. Valid: {list(CONTENT_TYPE_MAP.keys())}")

    _, path = CONTENT_TYPE_MAP[content_type]
    try:
        with open(path, "r") as f:
            template = f.read()
        logger.debug(f"Loaded prompt template '{content_type}' from {path}")
        return template
    except FileNotFoundError:
        logger.error(f"Prompt template not found: {path}")
        raise


def fill_template(template: str, variables: dict) -> str:
    """Fill a prompt template with variable substitutions."""
    filled = template
    for key, value in variables.items():
        placeholder = "{{" + key + "}}"
        if placeholder in filled:
            filled = filled.replace(placeholder, str(value).strip())
    return filled


def select_content_type(item: dict) -> str:
    """
    Select the best content type for a research item based on category and content.

    - Items with long summaries → reddit_post (more room for analysis)
    - Items with high relevance → x_thread (deep-dive worthy)
    - Items with high virality → x_tweet (quick, shareable)
    - Default → x_tweet
    """
    category = item.get("category", "general")
    metrics = item.get("metrics", {})
    relevance = metrics.get("relevance", 0)
    virality = metrics.get("virality", 0)
    summary = item.get("summary", "")
    title = item.get("title", "")

    # Long, substantive content → reddit
    if len(summary) > 200 and relevance > 0.6:
        return "reddit_post"

    # High relevance + good summary → thread
    if relevance > 0.7 and len(summary) > 100:
        return "x_thread"

    # High virality → single tweet
    if virality > 0.6:
        return "x_tweet"

    # Category-based defaults
    if category in ("business", "ai"):
        return "x_thread"

    # Default
    return "x_tweet"


def _strip_banned_phrases(text: str) -> str:
    """
    Post-generation filter: remove or flag banned AI clichés from generated text.

    Replaces each banned phrase occurrence with an empty string.
    Returns the cleaned text. Logs a warning for each detection so prompt
    quality can be tracked over time.
    """
    original = text
    cleaned = _BANNED_RE.sub("", text)
    # Clean up double spaces left by removal
    cleaned = re.sub(r"  +", " ", cleaned).strip()

    if cleaned != original:
        for pattern in BANNED_PHRASE_PATTERNS:
            if re.search(pattern, original, re.IGNORECASE):
                logger.warning(f"Banned phrase detected in generated content: /{pattern}/")
    return cleaned


def generate_draft_id(item: dict, content_type: str) -> str:
    """Generate a deterministic unique ID for a content draft."""
    raw = f"{item.get('url', item.get('title', ''))}:{content_type}:{time.time()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ═══════════════════════════════════════════════════════════════════════════════
# LLM Generation
# ═══════════════════════════════════════════════════════════════════════════════


def _init_openai_client() -> Tuple[Optional[OpenAI], str]:
    """Initialise OpenAI client if credentials are available."""
    api_key = os.getenv("OPENAI_API_KEY", "")
    if api_key and api_key != "your_openai_api_key_here":
        try:
            client = OpenAI(api_key=api_key)
            logger.info("OpenAI client initialised for content generation")
            return client, DEFAULT_MODEL
        except Exception as e:
            logger.warning(f"Failed to init OpenAI client: {e}")
    logger.info("No OPENAI_API_KEY — content generation will use template mode")
    return None, DEFAULT_MODEL


def _generate_with_llm(client: OpenAI, model: str, prompt: str) -> Optional[str]:
    """Generate content by calling the LLM."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a thoughtful startup founder sharing practical insights. Write like a real person — short sentences, natural rhythm, no marketing fluff. Focus on what actually works, not theory. Never use AI clichés like 'delve', 'game-changer', 'unleash', 'landscape', 'testament', or 'in today's world'. Return ONLY the post body — no explanations, no meta-commentary."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=1000,
        )
        content = resp.choices[0].message.content.strip()
        logger.debug(f"LLM generated {len(content)} chars")
        return content
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        return None


def _generate_template_fallback(item: dict, content_type: str) -> str:
    """Generate a basic content template without LLM (for testing / no-API-key mode)."""
    title = item.get("title", "Untitled")
    summary = item.get("summary", "")
    url = item.get("url", "")

    if content_type == "x_tweet":
        tweet = f"{title[:200]}"
        if len(tweet) > 260:
            tweet = tweet[:257] + "..."
        return tweet

    elif content_type == "x_thread":
        lines = [
            f"1/ {title}",
            "",
            f"2/ {summary[:200]}",
            "",
            f"3/ Key insight: This matters for the AI/startup ecosystem.",
            "",
            f"4/ What do you think? Full story: {url}",
        ]
        return "\n".join(lines)

    elif content_type == "reddit_post":
        body = (
            f"**{title}**\n\n"
            f"{summary[:500]}\n\n"
            f"What are your thoughts on this development? "
            f"Does it change anything for how you're approaching your work?\n\n"
        )
        if url:
            body += f"Source: {url}"
        return body

    return title


# ═══════════════════════════════════════════════════════════════════════════════
# Batch Generation
# ═══════════════════════════════════════════════════════════════════════════════


def generate_content(
    item: dict,
    content_type: Optional[str] = None,
    client: Optional[OpenAI] = None,
    model: str = DEFAULT_MODEL,
) -> Optional[ContentDraft]:
    """
    Generate a content draft from a single research queue item.

    Args:
        item: A research item dict from the content queue.
        content_type: Target type (auto-selected if None).
        client: Optional pre-initialised OpenAI client.
        model: LLM model name.

    Returns:
        ContentDraft or None if generation failed.
    """
    if content_type is None:
        content_type = select_content_type(item)

    if content_type not in CONTENT_TYPE_MAP:
        logger.warning(f"Unknown content type '{content_type}', skipping")
        return None

    platform, _ = CONTENT_TYPE_MAP[content_type]

    # Load and fill the prompt template
    try:
        template = load_prompt_template(content_type)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Cannot load template for '{content_type}': {e}")
        return None

    variables = {
        "title": item.get("title", ""),
        "summary": item.get("summary", ""),
        "category": item.get("category", "general"),
        "url": item.get("url", ""),
    }
    prompt = fill_template(template, variables)

    # Generate
    post_body = None
    if client is not None:
        post_body = _generate_with_llm(client, model, prompt)

    if not post_body:
        post_body = _generate_template_fallback(item, content_type)

    # Post-generation filter: strip banned AI clichés
    cleaned_body = _strip_banned_phrases(post_body)
    if cleaned_body != post_body:
        logger.info(
            f"Banned phrases stripped from generated content "
            f"(removed {len(post_body) - len(cleaned_body)} chars)"
        )
    post_body = cleaned_body

    draft_id = generate_draft_id(item, content_type)

    return ContentDraft(
        id=draft_id,
        content_type=content_type,
        target_platform=platform,
        source_item_title=item.get("title", ""),
        source_item_url=item.get("url", ""),
        source_item_summary=item.get("summary", ""),
        source_item_category=item.get("category", "general"),
        post_body=post_body,
        metadata={
            "char_count": len(post_body),
            "word_count": len(post_body.split()),
            "thread_tweet_count": post_body.count("\n\n") + 1 if content_type == "x_thread" else 1,
            "hashtags": re.findall(r"#\w+", post_body),
        },
    )


def get_existing_source_urls() -> set:
    """
    Load all existing source_item_url values from content_calendar.json and content_drafts.json.

    This is used to prevent duplicate content generation for the same source URL.
    """
    existing_urls: set = set()

    # Check content calendar (canonical record store)
    try:
        from apps.content.queue_manager import CALENDAR_FILE
        if os.path.isfile(CALENDAR_FILE):
            with open(CALENDAR_FILE, "r") as f:
                data = json.load(f)
            for record in data.get("records", []):
                url = record.get("source_item_url", "")
                if url:
                    existing_urls.add(url)
    except Exception as e:
        logger.warning(f"Failed to load calendar source URLs: {e}")

    # Check content drafts (ephemeral draft store)
    try:
        if os.path.isfile(DRAFTS_FILE):
            with open(DRAFTS_FILE, "r") as f:
                data = json.load(f)
            for draft in data.get("drafts", []):
                url = draft.get("source_item_url", "")
                if url:
                    existing_urls.add(url)
    except Exception as e:
        logger.warning(f"Failed to load drafts source URLs: {e}")

    if existing_urls:
        logger.info(f"Loaded {len(existing_urls)} existing source URLs for dedup check")
    return existing_urls


def generate_batch(
    items: List[dict],
    content_types: Optional[List[str]] = None,
    max_drafts: int = 15,
    skip_existing_source_urls: bool = True,
) -> List[ContentDraft]:
    """
    Generate content drafts from multiple research items.

    Args:
        items: Research item dicts from the content queue.
        content_types: Allowed content types (None = all).
        max_drafts: Maximum total drafts to generate.
        skip_existing_source_urls: If True, skip items whose source URL already
            exists in the content calendar or drafts store (prevents duplicates).

    Returns:
        List of ContentDraft objects.
    """
    client, model = _init_openai_client()

    if content_types is None:
        content_types = list(CONTENT_TYPE_MAP.keys())

    # Pre-load existing source URLs to avoid generating duplicates
    existing_urls = get_existing_source_urls() if skip_existing_source_urls else set()
    # Also deduplicate within the same batch so two identical URLs in one run
    # don't both generate content
    batch_seen_urls: set = set()

    drafts: List[ContentDraft] = []
    for item in items:
        item_url = item.get("url", "")

        # Skip if source_item_url already exists in the content store
        if skip_existing_source_urls and item_url and item_url in existing_urls:
            logger.info(
                f"Skipping '{item.get('title', '')[:50]}...' — "
                f"source_item_url '{item_url}' already exists in content store"
            )
            continue

        # Skip if we've already processed this URL within this batch
        if skip_existing_source_urls and item_url and item_url in batch_seen_urls:
            logger.info(
                f"Skipping '{item.get('title', '')[:50]}...' — "
                f"duplicate source_item_url within this batch"
            )
            continue

        # Select the best content type for each item
        ct = select_content_type(item)
        if ct not in content_types:
            continue

        draft = generate_content(item, content_type=ct, client=client, model=model)
        if draft:
            drafts.append(draft)
            batch_seen_urls.add(item_url)
            existing_urls.add(item_url)  # also prevent duplicates across items in the same batch
            logger.info(f"Generated {ct} from '{item.get('title', '')[:50]}...'")

        if len(drafts) >= max_drafts:
            break

    logger.info(f"Generated {len(drafts)} content drafts (from {len(items)} items)")
    return drafts


# ═══════════════════════════════════════════════════════════════════════════════
# Persistence
# ═══════════════════════════════════════════════════════════════════════════════


DRAFTS_FILE = "data/content_drafts.json"


def save_drafts(drafts: List[ContentDraft], path: str = DRAFTS_FILE) -> int:
    """Persist generated drafts to a JSON file."""
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.time(),
        "generated_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_drafts": len(drafts),
        "drafts": [d.to_dict() for d in drafts],
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(drafts)} drafts to {path}")
    return len(drafts)


def load_drafts(path: str = DRAFTS_FILE) -> List[dict]:
    """Load previously generated drafts."""
    if not os.path.isfile(path):
        return []
    with open(path, "r") as f:
        data = json.load(f)
    return data.get("drafts", [])


# ═══════════════════════════════════════════════════════════════════════════════
# CLI / Standalone
# ═══════════════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    import sys
    # Load research queue
    queue_path = sys.argv[1] if len(sys.argv) > 1 else "data/content_queue.json"
    with open(queue_path) as f:
        queue = json.load(f)
    items = queue.get("items", [])
    print(f"Loaded {len(items)} items from {queue_path}")

    drafts = generate_batch(items, max_drafts=5)
    save_drafts(drafts)

    for d in drafts:
        print(f"\n{'='*60}")
        print(f"[{d.content_type}] → {d.target_platform}")
        print(f"Source: {d.source_item_title[:60]}")
        print(f"{'='*60}")
        print(d.post_body[:300])
