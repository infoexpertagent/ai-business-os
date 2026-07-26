import os
import json
import time
from playwright.sync_api import sync_playwright
from apps.shared.logger import app_logger

logger = app_logger.bind(module="reddit_browser_publisher")

def publish_to_reddit(subreddit: str, title: str, content: str) -> bool:
    """
    Publishes a post to Reddit using Playwright headless browser automation.
    Requires REDDIT_COOKIES_JSON environment variable.
    """
    cookies_json_str = os.getenv("REDDIT_COOKIES_JSON")
    if not cookies_json_str:
        logger.error("REDDIT_COOKIES_JSON secret is missing from environment variables.")
        return False

    try:
        cookies = json.loads(cookies_json_str)
    except Exception as e:
        logger.error(f"Failed to parse REDDIT_COOKIES_JSON: {str(e)}")
        return False

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        context.add_cookies(cookies)
        page = context.new_page()

        try:
            logger.info(f"Navigating to r/{subreddit} submission page...")
            page.goto(f"[https://www.reddit.com/r/](https://www.reddit.com/r/){subreddit}/submit", wait_until="networkidle")

            # Input Title
            title_selector = "textarea[placeholder='Title']"
            page.wait_for_selector(title_selector, timeout=15000)
            page.fill(title_selector, title)

            # Input Body
            body_selector = "div[role='textbox']"
            page.fill(body_selector, content)

            time.sleep(2)  # Human-like delay

            # Submit Post
            post_button = "button:has-text('Post')"
            page.click(post_button)

            page.wait_for_navigation(timeout=15000)
            logger.info(f"Post successfully published to r/{subreddit} via Playwright.")
            browser.close()
            return True

        except Exception as e:
            logger.error(f"Playwright submission failed for r/{subreddit}: {str(e)}")
            browser.close()
            return False