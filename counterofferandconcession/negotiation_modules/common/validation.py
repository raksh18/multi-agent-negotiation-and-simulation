"""Reusable input validation and numeric/categorical helpers."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from negotiation_modules.common.models import (
    Direction,
    IssueConfig,
    IssueValue,
    NegotiationHistory,
    Offer,
)


class ValidationError(ValueError):
    """Raised when negotiation inputs fail structural or domain validation."""


def is_numeric(value: object) -> bool:
    """Return True if ``value`` is a finite int/float (excluding bool)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def round_to_step(value: float, min_step: Optional[float]) -> float:
    """Round ``value`` to the nearest ``min_step`` if specified."""
    if min_step is None:
        return value
    steps = round(value / min_step)
    rounded = steps * min_step
    # Clean floating-point representation noise (e.g. 0.30000000000000004)
    return round(rounded, 10)


def value_index(issue: IssueConfig, value: IssueValue) -> int:
    """Return the index of ``value`` in ``issue.allowed_values``."""
    assert issue.allowed_values is not None
    try:
        return list(issue.allowed_values).index(value)
    except ValueError as exc:
        raise ValidationError(
            f"Issue '{issue.name}': value {value!r} is not in allowed_values "
            f"{list(issue.allowed_values)!r}."
        ) from exc


def to_numeric_position(issue: IssueConfig, value: IssueValue) -> float:
    """Convert a numeric or categorical issue value into a numeric position."""
    if issue.is_categorical:
        return float(value_index(issue, value))
    if not is_numeric(value):
        raise ValidationError(
            f"Issue '{issue.name}': expected numeric value, got {value!r}."
        )
    return float(value)


def from_numeric_position(issue: IssueConfig, position: float) -> IssueValue:
    """Convert a numeric position back to an ``IssueValue``."""
    if issue.is_categorical:
        assert issue.allowed_values is not None
        idx = int(round(position))
        idx = max(0, min(len(issue.allowed_values) - 1, idx))
        return issue.allowed_values[idx]
    if issue.min_step is not None:
        rounded = round_to_step(position, issue.min_step)
        if isinstance(issue.target, int) and isinstance(issue.reservation, int) and float(issue.min_step).is_integer():
            return int(round(rounded))
        return rounded
    return position


def is_within_reservation(issue: IssueConfig, value: IssueValue) -> bool:
    """Return True if ``value`` is at or better than ``issue.reservation``."""
    pos = to_numeric_position(issue, value)
    res_pos = to_numeric_position(issue, issue.reservation)  # type: ignore[arg-type]
    if issue.direction == Direction.HIGHER_IS_BETTER:
        return pos >= res_pos - 1e-9
    return pos <= res_pos + 1e-9


def validate_issue_config(issue: IssueConfig, *, allow_missing_bounds: bool = False) -> None:
    """Validate a single ``IssueConfig``."""
    if not isinstance(issue, IssueConfig):
        raise ValidationError(f"Expected IssueConfig, got {type(issue).__name__}.")
    if not isinstance(issue.name, str) or not issue.name.strip():
        raise ValidationError("IssueConfig.name must be a non-empty string.")
    if not isinstance(issue.direction, Direction):
        raise ValidationError(
            f"Issue '{issue.name}': direction must be a Direction enum, got {issue.direction!r}."
        )
    if issue.weight is not None:
        if not is_numeric(issue.weight) or float(issue.weight) < 0:
            raise ValidationError(
                f"Issue '{issue.name}': weight must be non-negative numeric, got {issue.weight!r}."
            )
    if issue.min_step is not None:
        if issue.is_categorical:
            raise ValidationError(
                f"Issue '{issue.name}': min_step cannot be combined with allowed_values."
            )
        if not is_numeric(issue.min_step) or float(issue.min_step) <= 0:
            raise ValidationError(
                f"Issue '{issue.name}': min_step must be > 0, got {issue.min_step!r}."
            )
    if issue.allowed_values is not None:
        if not isinstance(issue.allowed_values, (tuple, list)) or len(issue.allowed_values) < 2:
            raise ValidationError(
                f"Issue '{issue.name}': allowed_values must contain at least 2 distinct values."
            )
        if len(set(issue.allowed_values)) != len(issue.allowed_values):
            raise ValidationError(
                f"Issue '{issue.name}': allowed_values must not contain duplicates."
            )

    if issue.target is None or issue.reservation is None:
        if allow_missing_bounds:
            return
        missing = [
            field_name
            for field_name, val in (("target", issue.target), ("reservation", issue.reservation))
            if val is None
        ]
        raise ValidationError(
            f"Issue '{issue.name}': missing required {', '.join(missing)}."
        )

    if issue.is_categorical:
        target_pos = float(value_index(issue, issue.target))
        res_pos = float(value_index(issue, issue.reservation))
    else:
        if not is_numeric(issue.target) or not is_numeric(issue.reservation):
            raise ValidationError(
                f"Issue '{issue.name}': target and reservation must be numeric for numeric issues "
                f"(got target={issue.target!r}, reservation={issue.reservation!r})."
            )
        target_pos = float(issue.target)
        res_pos = float(issue.reservation)

    if issue.direction == Direction.HIGHER_IS_BETTER and target_pos < res_pos:
        raise ValidationError(
            f"Issue '{issue.name}': for HIGHER_IS_BETTER, target ({issue.target!r}) "
            f"must be >= reservation ({issue.reservation!r})."
        )
    if issue.direction == Direction.LOWER_IS_BETTER and target_pos > res_pos:
        raise ValidationError(
            f"Issue '{issue.name}': for LOWER_IS_BETTER, target ({issue.target!r}) "
            f"must be <= reservation ({issue.reservation!r})."
        )


def validate_issues(
    issues: Sequence[IssueConfig],
    *,
    allow_missing_bounds: bool = False,
) -> Dict[str, IssueConfig]:
    """Validate a sequence of ``IssueConfig`` objects and return a name->config map."""
    if not issues:
        raise ValidationError("At least one IssueConfig must be provided.")
    issue_map: Dict[str, IssueConfig] = {}
    for issue in issues:
        validate_issue_config(issue, allow_missing_bounds=allow_missing_bounds)
        if issue.name in issue_map:
            raise ValidationError(f"Duplicate issue name: '{issue.name}'.")
        issue_map[issue.name] = issue
    return issue_map


def validate_offer(
    offer: Offer,
    issue_map: Dict[str, IssueConfig],
    *,
    require_all_issues: bool = True,
) -> None:
    """Validate an ``Offer`` against known ``IssueConfig`` definitions."""
    if not isinstance(offer, Offer):
        raise ValidationError(f"Expected Offer, got {type(offer).__name__}.")
    if not isinstance(offer.proposer, str) or not offer.proposer.strip():
        raise ValidationError("Offer.proposer must be a non-empty string.")
    if isinstance(offer.round_number, bool) or not isinstance(offer.round_number, int) or offer.round_number < 0:
        raise ValidationError(
            f"Offer.round_number must be a non-negative integer, got {offer.round_number!r}."
        )
    if not isinstance(offer.values, dict) or not offer.values:
        raise ValidationError("Offer.values must be a non-empty mapping of issue_name -> value.")

    unknown = [name for name in offer.values if name not in issue_map]
    if unknown:
        raise ValidationError(f"Offer contains unknown issue(s): {', '.join(sorted(unknown))}.")

    if require_all_issues:
        missing = [name for name in issue_map if name not in offer.values]
        if missing:
            raise ValidationError(f"Offer is missing issue(s): {', '.join(sorted(missing))}.")

    for name, val in offer.values.items():
        issue = issue_map[name]
        if issue.is_categorical:
            value_index(issue, val)
        elif not is_numeric(val):
            raise ValidationError(
                f"Offer issue '{name}': expected numeric value, got {val!r}."
            )


def validate_history(
    history: Optional[NegotiationHistory],
    issue_map: Dict[str, IssueConfig],
) -> NegotiationHistory:
    """Validate a ``NegotiationHistory`` (or return an empty one if None)."""
    if history is None:
        return NegotiationHistory()
    if not isinstance(history, NegotiationHistory):
        raise ValidationError(
            f"Expected NegotiationHistory, got {type(history).__name__}."
        )
    for offer in history.offers:
        validate_offer(offer, issue_map, require_all_issues=False)
    return history


def normalize_weights(issues: Iterable[IssueConfig]) -> Tuple[Dict[str, float], bool]:
    """Compute normalized issue weights summing to 1.0.

    Returns:
        (weights_dict, used_explicit_weights)
        If all issues have ``weight is None``, equal weights are assigned and
        ``used_explicit_weights`` is False.
    """
    issue_list = list(issues)
    explicit = [i.weight for i in issue_list if i.weight is not None]
    if not explicit:
        equal = 1.0 / len(issue_list)
        return ({i.name: equal for i in issue_list}, False)

    raw = {i.name: float(i.weight) if i.weight is not None else 0.0 for i in issue_list}
    total = sum(raw.values())
    if total <= 0:
        equal = 1.0 / len(issue_list)
        return ({i.name: equal for i in issue_list}, False)
    return ({name: w / total for name, w in raw.items()}, True)
