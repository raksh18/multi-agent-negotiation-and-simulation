"""Application startup wiring for the configurable LLM provider."""

import logging
import os

from dotenv import load_dotenv

from app.integrations.agents import configure_agents
from app.integrations.llm_agent import OpenAICompatibleNegotiationAgent

logger = logging.getLogger(__name__)


def configure_llm_agents() -> None:
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "disabled").strip().lower()
    if provider in {"", "none", "disabled"}:
        configure_agents(None, None)
        logger.warning("LLM agents are disabled; AI negotiations will require manual provider configuration")
        return
    if provider != "openai-compatible":
        raise RuntimeError("LLM_PROVIDER must be 'openai-compatible' or 'disabled'")
    agent = OpenAICompatibleNegotiationAgent()
    configure_agents(reasoning_agent=agent, evaluation_agent=agent)
    logger.info("Configured OpenAI-compatible LLM provider: model=%s base_url=%s", agent.model, agent.base_url)
