
from __future__ import annotations

import asyncio
import logging
import math
import os
import random
from dataclasses import dataclass
from functools import lru_cache
from collections.abc import Callable, Sequence
from typing import TypeVar

import instructor
import litellm
from instructor import Mode
from pydantic import BaseModel
from app.services.structured_output import (
    _instructor_last_exception,
    bounded_validation_feedback,
    is_schema_validation_error,
)

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Automatically discard unsupported optional parameters.
litellm.drop_params = True

@lru_cache(maxsize=2)
def _client_for_mode(mode: Mode):
    """Use Instructor wrappers over the same shared LiteLLM completion function."""
    return instructor.from_litellm(litellm.acompletion, mode=mode)


# Keep the established mode for Gemini and other OpenAI-compatible providers.
_client = _client_for_mode(Mode.TOOLS)

_TRANSIENT = tuple(
    getattr(litellm, name)
    for name in (
        "ServiceUnavailableError",
        "RateLimitError",
        "InternalServerError",
        "Timeout",
        "APIConnectionError",
    )
    if hasattr(litellm, name)
)
_TRANSIENT_NAMES = {
    "DeadlineExceeded",
    "InternalServerError",
    "ResourceExhausted",
    "ServiceUnavailable",
    "TooManyRequests",
}


def configured_max_attempts() -> int:
    try:
        attempts = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
    except ValueError as exc:
        raise RuntimeError("LLM_MAX_ATTEMPTS must be an integer from 1 to 5") from exc
    if not 1 <= attempts <= 5:
        raise RuntimeError("LLM_MAX_ATTEMPTS must be an integer from 1 to 5")
    return attempts


@dataclass
class LLMAttemptBudget:
    limit: int
    remaining: int

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if (
            isinstance(self.limit, bool)
            or not isinstance(self.limit, int)
            or self.limit < 0
            or isinstance(self.remaining, bool)
            or not isinstance(self.remaining, int)
            or not 0 <= self.remaining <= self.limit
        ):
            raise ValueError("attempt budget remaining must be between zero and its limit")

    @classmethod
    def from_config(cls, maximum: int | None = None) -> "LLMAttemptBudget":
        limit = configured_max_attempts()
        if maximum is not None:
            if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0:
                raise ValueError("maximum attempts must be a non-negative integer")
            limit = min(limit, maximum)
        return cls(limit=limit, remaining=limit)


def configured_timeout_seconds() -> float:
    try:
        timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    except ValueError as exc:
        raise RuntimeError(
            "LLM_TIMEOUT_SECONDS must be a number greater than 0 and at most 300"
        ) from exc
    if not 0 < timeout <= 300 or not math.isfinite(timeout):
        raise RuntimeError(
            "LLM_TIMEOUT_SECONDS must be a number greater than 0 and at most 300"
        )
    return timeout


def default_model() -> str:
    # Legacy callers may still use LLM_MODEL. Vendor Pricing remains the
    # backward-compatible fallback, while scenario agents pass explicit models.
    model = os.getenv("LLM_MODEL") or os.getenv("LLM_MODEL_VENDOR")
    if not model:
        raise RuntimeError(
            "LLM_MODEL or LLM_MODEL_VENDOR is not set. Configure a model in your .env."
        )
    return model


def _models(
    primary: str | None,
    fallback_models: Sequence[str] | str | None = None,
) -> list[str]:
    first = primary or default_model()

    if fallback_models is None:
        fallback_value = os.getenv("LLM_FALLBACK_MODELS", "")
        fallbacks = [m.strip() for m in fallback_value.split(",") if m.strip()]
    elif isinstance(fallback_models, str):
        fallbacks = [m.strip() for m in fallback_models.split(",") if m.strip()]
    else:
        fallbacks = [m.strip() for m in fallback_models if m.strip()]

    return list(dict.fromkeys([first, *fallbacks]))


def _mode_for_model(model: str) -> Mode:
    # Ollama's chat-compatible endpoint supports JSON output, but tool-call
    # support depends on the model and can return no tool call at all.
    return Mode.JSON if model.lower().startswith("ollama_chat/") else Mode.TOOLS


def _is_transient(exc: BaseException | None) -> bool:
    seen: set[int] = set()
    pending = [exc]

    while pending:
        current = pending.pop()

        if current is None or id(current) in seen:
            continue

        seen.add(id(current))

        if _TRANSIENT and isinstance(current, _TRANSIENT):
            return True
        if isinstance(current, (TimeoutError, ConnectionError)):
            return True

        # Check HTTP status as an additional safeguard.
        status = getattr(current, "status_code", getattr(current, "code", None))
        if status in (429, 500, 502, 503, 504):
            return True
        if type(current).__name__ in _TRANSIENT_NAMES:
            return True

        pending.extend([
            current.__cause__,
            current.__context__,
        ])

        # Inspect the latest underlying failure in supported Instructor wrappers.
        underlying = _instructor_last_exception(current)
        if underlying is not None:
            pending.append(underlying)

    return False


async def structured_call(
    response_model: type[T],
    system: str,
    user: str,
    model: str | None = None,
    temperature: float = 0.3,
    fallback_models: Sequence[str] | str | None = None,
    attempt_budget: LLMAttemptBudget | None = None,
    post_validate: Callable[[T], None] | None = None,
) -> T:

    attempt_budget = attempt_budget or LLMAttemptBudget.from_config()
    attempt_budget._validate()
    available_attempts = attempt_budget.remaining
    if available_attempts <= 0:
        raise RuntimeError("LLM provider attempt budget is exhausted.")
    timeout = configured_timeout_seconds()

    last: BaseException | None = None
    last_schema_error: BaseException | None = None
    terminal_error: BaseException | None = None
    terminal_kind: str | None = None
    model_names = _models(model, fallback_models)
    feedback_message: str | None = None
    for model_index, name in enumerate(model_names):
        if attempt_budget.remaining <= 0:
            break

        for model_attempt in range(1, available_attempts + 1):
            if attempt_budget.remaining <= 0:
                break
            attempt_budget.remaining -= 1
            attempt_number = attempt_budget.limit - attempt_budget.remaining

            try:
                kwargs = {
                    "model": name,
                    "response_model": response_model,
                    "max_retries": 0,
                    "num_retries": 0,
                    "fallbacks": [],
                    "timeout": timeout,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                }
                if feedback_message is not None:
                    kwargs["messages"].append({
                        "role": "user",
                        "content": feedback_message,
                    })

                # Gemini 3.6+ does not accept custom sampling params.
                # drop_params=True also protects against other
                # unsupported optional parameters.
                if not (
                    name.lower().startswith("gemini/")
                    and any(
                        version in name.lower()
                        for version in ("3.6", "3.7", "3.8", "3.9", "4.")
                    )
                ):
                    kwargs["temperature"] = temperature

                client = _client if _mode_for_model(name) is Mode.TOOLS else _client_for_mode(Mode.JSON)
                response = await client.chat.completions.create(
                    **kwargs
                )
                if post_validate is not None:
                    post_validate(response)
                return response

            except Exception as exc:

                if is_schema_validation_error(exc):
                    last = exc
                    last_schema_error = exc
                    terminal_error = exc
                    terminal_kind = "schema"
                    log.warning(
                        "Structured output validation failed with model %s "
                        "(attempt %d/%d): error_category=%s",
                        name,
                        attempt_number,
                        attempt_budget.limit,
                        type(exc).__name__,
                    )
                    feedback_message = bounded_validation_feedback(exc)
                    if model_attempt < available_attempts:
                        if model_index + 1 < len(model_names):
                            break
                        continue
                    break

                if not _is_transient(exc):
                    log.error(
                        "Non-transient error with model %s error_category=%s",
                        name,
                        type(exc).__name__,
                    )
                    terminal_error = exc
                    terminal_kind = "provider"
                    raise

                last = exc
                terminal_error = exc
                terminal_kind = "provider"

                log.warning(
                    "Model %s unavailable (attempt %d/%d) error_category=%s",
                    name,
                    attempt_number,
                    attempt_budget.limit,
                    type(exc).__name__,
                )

                if model_attempt < available_attempts:
                    if model_index + 1 < len(model_names):
                        break
                    delay = min(2 ** model_attempt, 10)
                    await asyncio.sleep(
                        delay + random.uniform(0, 0.5)
                    )

        if model_index + 1 < len(model_names) and attempt_budget.remaining > 0:
            log.warning("Switching to next fallback model.")

    if terminal_kind == "provider" and last_schema_error is not None:
        raise terminal_error

    if terminal_kind == "schema" and terminal_error is not None:
        raise terminal_error

    raise RuntimeError(
        "All configured AI models are unavailable. "
        "Please try again later."
    ) from last
