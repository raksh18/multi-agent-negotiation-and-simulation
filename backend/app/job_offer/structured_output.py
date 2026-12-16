"""Strict parsing and validation helpers for Job Offer model responses."""

import json
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any


JOB_OFFER_FIELDS = {
    "base_salary",
    "bonus_percent",
    "joining_bonus",
    "remote_days",
    "vacation_days",
}

JOB_OFFER_PRIVATE_PARAMETER_NAMES = {
    "candidate": (
        "candidate_minimum_compensation",
        "candidate_min_salary",
        "candidate_minimum_salary",
        "minimum_base_salary",
        "base_salary_min",
    ),
    "employer": (
        "employer_maximum_compensation",
        "employer_max_salary",
        "employer_maximum_salary",
        "maximum_approved_salary",
        "maximum_base_salary",
        "base_salary_max",
    ),
}

JOB_OFFER_PRIVATE_PARAMETER_KEYS = tuple(
    dict.fromkeys(
        name
        for names in JOB_OFFER_PRIVATE_PARAMETER_NAMES.values()
        for name in names
    )
)

PRIVACY_RETRY_FEEDBACK = (
    "The public message contains confidential strategy information. "
    "Rewrite it without disclosing private constraints."
)

_NUMBER_TOKEN = re.compile(
    r"(?<![\w.])(?:[$€£₹]\s*)?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\w|\.\d)"
)
_DISCLOSURE_CUE = re.compile(
    r"\b(?:minimum|maximum|min|max|floor|ceiling|bottom\s+line|reservation|"
    r"threshold|limit|cap|budget|at\s+least|at\s+most|no\s+less\s+than|"
    r"no\s+more\s+than|less\s+than|more\s+than|below|above)\b",
    re.IGNORECASE,
)
_PRIVATE_REFERENCE_CUE = re.compile(
    r"\b(?:my|our|private|confidential|actual|true|candidate(?:'s)?|"
    r"employer(?:'s)?)\b",
    re.IGNORECASE,
)
_COMPENSATION_CUE = re.compile(
    r"\b(?:salary|base\s+salary|compensation|pay|package|INR|USD|EUR|GBP|"
    r"CAD|AUD)\b",
    re.IGNORECASE,
)
_CURRENCY_SYMBOLS = "$€£₹"


class PrivateStrategyDisclosureError(ValueError):
    """A public Job Offer message appears to disclose a private reservation."""


def _decimal_number(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def _message_number(match: re.Match[str]) -> Decimal | None:
    token = match.group().strip()
    token = token.lstrip(_CURRENCY_SYMBOLS).strip().replace(",", "")
    try:
        number = Decimal(token)
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _has_private_limit_disclosure(text: str) -> bool:
    return bool(
        _PRIVATE_REFERENCE_CUE.search(text)
        and _DISCLOSURE_CUE.search(text)
    )


def job_offer_private_values(
    context: dict[str, Any],
    agent_id: str,
) -> tuple[int | float, ...]:
    """Collect only this participant's private salary values from context."""
    field = {
        "candidate": "candidate_minimum_salary",
        "employer": "employer_maximum_salary",
    }.get(agent_id)
    if field is None:
        return ()

    values: list[int | float] = []
    parameters = context.get("parameters")
    if isinstance(parameters, dict):
        for name in JOB_OFFER_PRIVATE_PARAMETER_NAMES[agent_id]:
            value = parameters.get(name)
            if _decimal_number(value) is not None:
                values.append(value)

    participants = [context.get("agent")]
    agents = context.get("agents")
    if isinstance(agents, list):
        participants.extend(agents)
    for participant in participants:
        if not isinstance(participant, dict) or participant.get("id") != agent_id:
            continue
        strategy = participant.get("strategy")
        strategy = strategy.get("job_offer") if isinstance(strategy, dict) else None
        value = strategy.get(field) if isinstance(strategy, dict) else None
        if _decimal_number(value) is not None:
            values.append(value)

    strategy = context.get("strategy")
    strategy = strategy.get("job_offer") if isinstance(strategy, dict) else None
    value = strategy.get(field) if isinstance(strategy, dict) else None
    if _decimal_number(value) is not None:
        values.append(value)

    return tuple(dict.fromkeys(values))


def validate_public_text_privacy(
    text: str,
    private_values: tuple[int | float | None, ...] | list[int | float | None],
    *,
    public_offers: tuple[Any, ...] | list[Any] = (),
) -> None:
    """Reject clear public-text references to an active private salary value."""
    confidential = {
        number
        for value in private_values
        if (number := _decimal_number(value)) is not None
    }
    if not confidential:
        return

    public_values = {
        number
        for offer in public_offers
        if isinstance(offer, dict)
        for field in ("base_salary", "joining_bonus")
        for value in (offer.get(field),)
        if (number := _decimal_number(value)) is not None
    }

    for match in _NUMBER_TOKEN.finditer(text):
        number = _message_number(match)
        if number not in confidential:
            continue

        start = max(0, match.start() - 48)
        end = min(len(text), match.end() + 48)
        nearby_text = text[start:end]
        is_public_term = number in public_values
        explicit_private_limit = _has_private_limit_disclosure(nearby_text)
        mentions_compensation = bool(
            _COMPENSATION_CUE.search(nearby_text)
            or any(symbol in match.group() for symbol in _CURRENCY_SYMBOLS)
        )
        mentions_limit = bool(_DISCLOSURE_CUE.search(nearby_text))

        if explicit_private_limit or (
            not is_public_term and (mentions_compensation or mentions_limit)
        ):
            raise PrivateStrategyDisclosureError(
                "The public message contains confidential strategy information."
            )


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON number: {value}")


def _reject_duplicate_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def parse_json_object(content: Any, agent_name: str) -> dict[str, Any]:
    """Parse a JSON object or a single, explicitly fenced JSON object."""
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
            else:
                raise ValueError(
                    f"{agent_name} returned an unsupported response shape."
                )
        content = "".join(chunks)

    if not isinstance(content, str):
        raise ValueError(f"{agent_name} response content must be text.")

    text = content.strip()
    if text.startswith("```"):
        match = re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match is None:
            raise ValueError(f"{agent_name} returned invalid JSON formatting.")
        text = match.group(1).strip()

    try:
        result = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_fields,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, ValueError):
        raise ValueError(f"{agent_name} returned invalid JSON.") from None

    if not isinstance(result, dict):
        raise ValueError(f"{agent_name} response must be a JSON object.")

    return result


def validate_job_offer(
    offer: Any,
    label: str = "Job Offer",
    require_complete: bool = True,
) -> dict[str, Any]:
    """Validate finite Job Offer terms without coercing model values."""
    if not isinstance(offer, dict):
        raise ValueError(f"{label} must be an object.")

    missing = JOB_OFFER_FIELDS - set(offer)
    extra = set(offer) - JOB_OFFER_FIELDS
    if missing and require_complete:
        raise ValueError(
            f"{label} is missing fields: {', '.join(sorted(missing))}."
        )
    if extra:
        raise ValueError(
            f"{label} has unsupported fields: {', '.join(sorted(extra))}."
        )

    for field, value in offer.items():
        try:
            finite = math.isfinite(value)
        except (OverflowError, TypeError):
            finite = False
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite:
            raise ValueError(f"{label} field '{field}' must be a finite number.")
        if value < 0:
            raise ValueError(f"{label} field '{field}' cannot be negative.")

    if "base_salary" in offer and offer["base_salary"] <= 0:
        raise ValueError(f"{label} base_salary must be greater than zero.")
    if "bonus_percent" in offer and offer["bonus_percent"] > 100:
        raise ValueError(f"{label} bonus_percent cannot exceed 100.")
    if "remote_days" in offer and offer["remote_days"] > 7:
        raise ValueError(f"{label} remote_days cannot exceed 7.")
    for field in ("remote_days", "vacation_days"):
        value = offer.get(field)
        if value is not None and value % 1:
            raise ValueError(f"{label} field '{field}' must be a whole number.")

    return offer
