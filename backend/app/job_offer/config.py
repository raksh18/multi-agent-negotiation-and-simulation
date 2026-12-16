"""Configuration helpers for the existing Gemini-backed Job Offer agents."""

import asyncio
import os
from typing import Any, Callable

from langchain_google_genai import ChatGoogleGenerativeAI

from app.job_offer.structured_output import (
    PRIVACY_RETRY_FEEDBACK,
    PrivateStrategyDisclosureError,
)
from app.services.llm import (
    _is_transient,
    configured_max_attempts,
    configured_timeout_seconds,
)
from app.services.structured_output import bounded_validation_feedback


def job_offer_model() -> str:
    """Return the LangChain model name from the dedicated Job Offer setting."""
    configured = os.getenv("LLM_MODEL_JOB_OFFER", "gemini/gemini-3.5-flash-lite").strip()
    if not configured:
        raise ValueError("LLM_MODEL_JOB_OFFER must not be empty")
    if not configured.lower().startswith("gemini/"):
        raise ValueError("LLM_MODEL_JOB_OFFER must use the Gemini provider")
    return configured.removeprefix("gemini/")


def job_offer_fallback_model() -> str | None:
    configured = os.getenv("LLM_MODEL_JOB_OFFER_FALLBACK", "").strip()
    if not configured:
        return None
    if not configured.lower().startswith("gemini/"):
        raise ValueError("LLM_MODEL_JOB_OFFER_FALLBACK must use the Gemini provider")
    return configured.removeprefix("gemini/")


def create_job_offer_models(api_key: str) -> list[Any]:
    model_names = [job_offer_model()]
    fallback = job_offer_fallback_model()
    if fallback:
        model_names.append(fallback)
    return [
        ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0.2,
            timeout=configured_timeout_seconds(),
            max_retries=1,
        )
        for model in dict.fromkeys(model_names)
    ]


async def invoke_job_offer_model(
    models: list[Any],
    prompt: str,
    *,
    attempts: int | None = None,
) -> Any:
    if not models:
        raise ValueError("At least one Job Offer model must be configured")

    if attempts is None:
        attempts = configured_max_attempts()
    elif not 1 <= attempts <= 5:
        raise ValueError("Job Offer model attempts must be from 1 to 5")
    timeout = configured_timeout_seconds()
    last_error: BaseException | None = None

    for attempt in range(attempts):
        model = models[attempt % len(models)]
        try:
            return await asyncio.wait_for(model.ainvoke(prompt), timeout=timeout)
        except Exception as exc:
            if not _is_transient(exc):
                raise
            last_error = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(min(2 ** (attempt + 1), 10))

    raise RuntimeError(
        "All configured Job Offer AI models are unavailable. Please try again later."
    ) from last_error


async def invoke_validated_job_offer_response(
    models: list[Any],
    prompt: str,
    agent_name: str,
    validate: Callable[[Any], dict[str, Any]],
) -> dict[str, Any]:
    attempts = configured_max_attempts()
    if not models:
        raise ValueError("At least one Job Offer model must be configured")

    timeout = configured_timeout_seconds()
    last_error: BaseException | None = None
    for attempt in range(attempts):
        model = models[attempt % len(models)]
        try:
            response = await asyncio.wait_for(model.ainvoke(prompt), timeout=timeout)
        except ValueError as exc:
            last_error = exc
            raise
        except Exception as exc:
            if not _is_transient(exc):
                raise
            last_error = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(min(2 ** (attempt + 1), 10))
            continue

        try:
            return validate(response.content)
        except ValueError as exc:
            last_error = exc
            if attempt + 1 < attempts:
                feedback = (
                    PRIVACY_RETRY_FEEDBACK
                    if isinstance(exc, PrivateStrategyDisclosureError)
                    else bounded_validation_feedback(exc)
                )
                prompt = (
                    f"{prompt}\n\nThe previous {agent_name} response was invalid.\n"
                    f"{feedback}"
                )

    if isinstance(last_error, ValueError):
        raise last_error
    if last_error is not None:
        raise RuntimeError(
            f"All configured Job Offer AI models are unavailable. Please try again later."
        ) from last_error
    raise RuntimeError(f"{agent_name} did not produce a response")
