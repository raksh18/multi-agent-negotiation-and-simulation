"""Configuration helpers for the existing Gemini-backed Job Offer agents."""

import os


def job_offer_model() -> str:
    """Return the LangChain model name from the dedicated Job Offer setting."""
    configured = os.getenv("LLM_MODEL_JOB_OFFER", "gemini/gemini-3.5-flash-lite").strip()
    if not configured:
        raise ValueError("LLM_MODEL_JOB_OFFER must not be empty")
    if not configured.lower().startswith("gemini/"):
        raise ValueError("LLM_MODEL_JOB_OFFER must use the Gemini provider")
    return configured.removeprefix("gemini/")
