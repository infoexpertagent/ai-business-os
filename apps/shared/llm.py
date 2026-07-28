import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Explicitly load environment variables from project root
env_path = Path(__file__).resolve().parent.parent.parent / '.env'
load_dotenv(dotenv_path=env_path)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s:%(funcName)s:%(lineno)d - %(message)s"
)

class LLMClient:
    def __init__(self):
        self.providers = [
            # Tier 1: Nara Route (Attempts if key exists, instant skip on connection drop)
            {
                "name": "Nara Route",
                "base_url": os.getenv("NARAROUTE_BASE_URL", "https://api.nararoute.com/v1"),
                "api_key": os.getenv("NARAROUTE_API_KEY"),
                "models": ["deepseek-v4-flash", "gpt-5.6-luna-promo"]
            },
            # Tier 2: OpenRouter Fast Free Tier (Verified Active Models First)
            {
                "name": "OpenRouter",
                "base_url": "https://openrouter.ai/api/v1",
                "api_key": os.getenv("OPENROUTER_API_KEY"),
                "models": [
                    "openai/gpt-oss-20b:free",
                    "openrouter/free",
                    "nvidia/nemotron-3-super-120b-a12b:free",
                    "google/gemma-4-26b-a4b-it:free"
                ]
            },
            # Tier 3: Official Google Gemini
            {
                "name": "Google Gemini",
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                "api_key": os.getenv("GEMINI_API_KEY"),
                "models": ["gemini-2.0-flash", "gemini-1.5-flash"]
            },
            # Tier 4: NVIDIA NIM Direct
            {
                "name": "NVIDIA NIM",
                "base_url": "https://integrate.api.nvidia.com/v1",
                "api_key": os.getenv("NVIDIA_API_KEY"),
                "models": ["meta/llama-3.3-70b-instruct"]
            }
        ]

    def generate(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 1000) -> str:
        last_error = None

        for provider in self.providers:
            api_key = provider["api_key"]
            if not api_key:
                continue

            # max_retries=0 ensures ZERO delay during model fallback
            client = OpenAI(
                base_url=provider["base_url"],
                api_key=api_key,
                timeout=5.0,
                max_retries=0
            )

            for model in provider["models"]:
                try:
                    logger.info(f"Attempting inference via {provider['name']} using model [{model}]...")
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens
                    )
                    return response.choices[0].message.content
                except Exception as e:
                    last_error = str(e)
                    logger.warning(f"Model [{model}] on {provider['name']} failed: {last_error} — skipping instantly")

        logger.error("All LLM providers and model tiers failed execution.")
        raise RuntimeError(f"All LLM endpoints down. Last Error: {last_error}")

llm_client = LLMClient()
