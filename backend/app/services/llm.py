
from __future__ import annotations

import asyncio
import logging
import os
import random
from typing import TypeVar

import instructor
import litellm
from pydantic import BaseModel

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Automatically discard unsupported optional parameters.
litellm.drop_params = True

_client = instructor.from_litellm(litellm.acompletion)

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


def default_model() -> str:
    model = os.getenv("LLM_MODEL")
    if not model:
        raise RuntimeError(
            "LLM_MODEL is not set. Configure it in your .env."
        )
    return model


def _models(primary: str | None) -> list[str]:
    first = primary or default_model()

    fallbacks = [
        m.strip()
        for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",")
        if m.strip()
    ]

    return list(dict.fromkeys([first, *fallbacks]))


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

        # Check HTTP status as an additional safeguard.
        status = getattr(current, "status_code", None)
        if status in (429, 500, 502, 503, 504):
            return True

        pending.extend([
            current.__cause__,
            current.__context__,
        ])

        # Instructor v2 wrapper
        last_attempt = getattr(current, "last_attempt", None)

        if last_attempt is not None:
            try:
                pending.append(last_attempt.exception())
            except Exception:
                pass

    return False


async def structured_call(
    response_model: type[T],
    system: str,
    user: str,
    model: str | None = None,
    temperature: float = 0.3,
) -> T:

    attempts = max(
        1, int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
    )

    last: BaseException | None = None

    for name in _models(model):

        for attempt in range(1, attempts + 1):

            try:
                kwargs = {
                    "model": name,
                    "response_model": response_model,
                    "max_retries": 1,
                    "num_retries": 0,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                }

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

                return await _client.chat.completions.create(
                    **kwargs
                )

            except Exception as exc:

                if not _is_transient(exc):
                    log.exception(
                        "Non-transient error with model %s", name
                    )
                    raise

                last = exc

                log.warning(
                    "Model %s unavailable (attempt %d/%d): %s",
                    name,
                    attempt,
                    attempts,
                    exc,
                )

                if attempt < attempts:
                    delay = min(2 ** attempt, 10)
                    await asyncio.sleep(
                        delay + random.uniform(0, 0.5)
                    )

        log.warning("Switching to next fallback model.")

    raise RuntimeError(
        "All configured AI models are unavailable. "
        "Please try again later."
    ) from last
