"""Shared helpers for bounded structured-output recovery."""

from __future__ import annotations

from collections.abc import Sequence
import json

from pydantic import ValidationError


class PrivateStrategyDisclosureError(ValueError):
    """A public response appears to disclose a private negotiation limit."""


def _instructor_last_exception(exc: BaseException) -> BaseException | None:
    failed_attempts = getattr(exc, "failed_attempts", None)
    if isinstance(failed_attempts, Sequence) and not isinstance(
        failed_attempts,
        (str, bytes),
    ) and failed_attempts:
        attempt = failed_attempts[-1]
        underlying = getattr(attempt, "exception", None)
        try:
            underlying = underlying() if callable(underlying) else underlying
        except Exception:
            return None
        return underlying if isinstance(underlying, BaseException) else None

    last_attempt = getattr(exc, "last_attempt", None)
    if last_attempt is None:
        return None
    try:
        underlying = getattr(last_attempt, "exception", None)
        underlying = underlying() if callable(underlying) else underlying
    except Exception:
        return None
    return underlying if isinstance(underlying, BaseException) else None


def is_schema_validation_error(exc: BaseException) -> bool:
    if isinstance(exc, PrivateStrategyDisclosureError):
        return True
    if isinstance(exc, (ValidationError, json.JSONDecodeError)):
        return True
    status = getattr(exc, "status_code", getattr(exc, "code", None))
    if status in (401, 403):
        return False

    name = type(exc).__name__.lower()
    schema_names = {
        "jsondecodeerror",
        "pydanticvalidationerror",
        "responsevalidationerror",
        "incompleteoutputexception",
        "structuredoutputerror",
    }
    if name in schema_names:
        return True

    if name == "instructorretryexception":
        underlying = _instructor_last_exception(exc)
        return underlying is not None and underlying is not exc and (
            is_schema_validation_error(underlying)
        )

    last_attempt = getattr(exc, "last_attempt", None)
    if last_attempt is not None:
        underlying = _instructor_last_exception(exc)
        return underlying is not None and underlying is not exc and (
            is_schema_validation_error(underlying)
        )

    return False


def validation_feedback(exc: BaseException) -> str:
    if isinstance(exc, PrivateStrategyDisclosureError):
        return (
            "The public response includes confidential pricing information. "
            "Rewrite it without disclosing private constraints."
        )
    if isinstance(exc, ValidationError):
        error_types = sorted({
            str(error.get("type", "invalid"))
            for error in exc.errors()
        })
        details = ", ".join(error_types[:20]) or "invalid"
        if len(error_types) > 20:
            details += ", additional validation errors omitted"
        return (
            "Structured output validation failed. "
            f"Correct the response fields with these validation types: {details}."
        )
    if isinstance(exc, json.JSONDecodeError):
        return "Structured output was not valid JSON."
    return "Structured output did not match the required schema."


def bounded_validation_feedback(exc: BaseException) -> str:
    feedback = (
        "VALIDATION FEEDBACK:\n"
        f"{validation_feedback(exc)}\n"
        "Correct the response. Preserve the exact response fields and constraints."
    )
    return feedback
