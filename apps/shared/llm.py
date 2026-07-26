import os
import time
from typing import List, Dict, Any
from openai import OpenAI
from apps.shared.logger import app_logger

logger = app_logger.bind(module="llm_router")


class ResilientLLM:
    """
    Multi-provider, multi-model resilient LLM client.
    Cascades through top reasoning models per provider before falling over to the next gateway.
    """

    def __init__(self):
        self.providers = []

        # 1. Primary Gateway: Nara Route (Configured with high-performing reasoning & speed models)
        if os.getenv("NARAROUTE_API_KEY"):
            self.providers.append({
                "name": "Nara Route",
                "client": OpenAI(
                    api_key=os.getenv("NARAROUTE_API_KEY"),
                    base_url="https://router.bynara.id/v1",
                    timeout=10.0
                ),
                "models": [
                    os.getenv("NARAROUTE_MODEL", "deepseek-v4-pro"),
                    "claude-sonnet-5",
                    "qwen3.7-max",
                    "gpt-5.6-luna-promo",
                    "deepseek-v4-flash",
                    "nemotron-3-ultra"
                ]
            })

        # 2. Secondary Gateway: OpenRouter (Configured with powerful free models)
        if os.getenv("OPENROUTER_API_KEY"):
            self.providers.append({
                "name": "OpenRouter",
                "client": OpenAI(
                    api_key=os.getenv("OPENROUTER_API_KEY"),
                    base_url="https://openrouter.ai/api/v1",
                    timeout=12.0
                ),
                "models": [
                    os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free"),
                    "nvidia/nemotron-3-ultra-550b-a55b:free",
                    "google/gemma-4-26b-a4b-it:free",
                    "nvidia/nemotron-3-super-120b-a12b:free",
                    "openrouter/free"
                ]
            })

        # 3. Safety Net: Official OpenAI
        if os.getenv("OPENAI_API_KEY"):
            self.providers.append({
                "name": "Official OpenAI",
                "client": OpenAI(
                    api_key=os.getenv("OPENAI_API_KEY"),
                    timeout=15.0
                ),
                "models": ["gpt-4o-mini", "gpt-4o"]
            })

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7
    ) -> str:
        """
        Attempt inference across all providers and models in priority order.
        Returns the first successful response.
        """
        if not self.providers:
            raise RuntimeError("No API keys found in Environment Variables.")

        last_error = None

        for provider in self.providers:
            p_name = provider["name"]
            client = provider["client"]

            for model_name in provider["models"]:
                try:
                    logger.info(
                        f"Attempting inference via {p_name} using model [{model_name}]..."
                    )
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=temperature
                    )

                    content = response.choices[0].message.content
                    if content:
                        logger.info(
                            f"Successfully generated response via {p_name} [{model_name}]"
                        )
                        return content

                except Exception as e:
                    logger.warning(
                        f"Model [{model_name}] on {p_name} failed: {str(e)}. "
                        f"Attempting next model..."
                    )
                    last_error = e
                    time.sleep(0.3)

        logger.error("All LLM providers and model tiers failed execution.")
        raise RuntimeError(
            f"All LLM endpoints down. Last Error: {last_error}"
        )


llm_client = ResilientLLM()
