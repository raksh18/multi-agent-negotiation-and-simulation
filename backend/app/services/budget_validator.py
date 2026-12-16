"""Deterministic budget validation. Never ask an LLM to check arithmetic."""
from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP, localcontext

from app.schemas.budget import BudgetAllocation, CategoryRule, ValidationResult

TOTAL_TOLERANCE = 0.01  # one cent


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _amount_cents(value: int | float) -> int:
    decimal_value = Decimal(str(value))
    with localcontext() as context:
        context.prec = max(
            28,
            len(decimal_value.as_tuple().digits) + abs(decimal_value.adjusted()) + 5,
        )
        return int(
            (decimal_value * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        )


def validate_offer(offer: dict[str, float], total_budget: float,
                   rules: list[CategoryRule] | None = None) -> ValidationResult:
    errors: list[str] = []
    finite_amounts = []
    for name, amount in offer.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            errors.append("Category names must be non-empty and have no surrounding whitespace.")
        if not _is_finite_number(amount):
            errors.append(f"'{name}' must be a finite number.")
            continue
        finite_amounts.append(amount)

    raw_total = sum(finite_amounts)
    if not _is_finite_number(raw_total):
        errors.append("Allocation total must be finite.")
        total = 0.0
    else:
        total = round(raw_total, 2)

    budget_is_finite = _is_finite_number(total_budget)
    if not budget_is_finite:
        errors.append("Total budget must be a finite number.")
        diff = 0.0
    else:
        raw_diff = total_budget - total
        if not math.isfinite(raw_diff):
            errors.append("Budget difference must be finite.")
            diff = 0.0
        else:
            diff = round(raw_diff, 2)

    for name, amount in offer.items():
        if not _is_finite_number(amount):
            continue
        if amount < 0:
            errors.append(f"'{name}' is negative ({amount}).")

    if rules:
        by_name = {r.name: r for r in rules}
        offered = set(offer)
        for k in offer:
            if k not in by_name:
                errors.append(f"'{k}' is not an allowed category.")
        for r in rules:
            if r.name not in offered:
                errors.append(f"Category '{r.name}' is missing.")
        for k, amount in offer.items():
            if not _is_finite_number(amount):
                continue
            r = by_name.get(k)
            if not r:
                continue
            amount_cents = _amount_cents(amount)
            minimum_cents = _amount_cents(r.min_amount)
            maximum_cents = (
                _amount_cents(r.max_amount)
                if r.max_amount is not None
                else None
            )
            if amount_cents < minimum_cents:
                errors.append(f"'{k}' is {amount}, below its minimum of {r.min_amount}.")
            if maximum_cents is not None and amount_cents > maximum_cents:
                errors.append(f"'{k}' is {amount}, above its maximum of {r.max_amount}.")

    if budget_is_finite and abs(diff) > TOTAL_TOLERANCE:
        verb = "under" if diff > 0 else "over"
        errors.append(f"Allocations total {total}, which is {abs(diff)} {verb} the budget of {total_budget}.")

    return ValidationResult(valid=not errors, errors=errors, total_allocated=total, difference=diff)


def allocation_to_offer(allocation: BudgetAllocation) -> tuple[dict[str, float], list[str]]:
    """Converts to {category: amount}; also reports duplicate categories."""
    offer: dict[str, float] = {}
    dupes: list[str] = []
    for a in allocation.allocations:
        if a.category in offer:
            dupes.append(a.category)
        offer[a.category] = round(offer.get(a.category, 0) + a.amount, 2)
    return offer, dupes


def fix_rounding_drift(offer: dict[str, float], total_budget: float, max_drift: float = 1.0) -> dict[str, float]:
    """Absorbs tiny rounding differences (< max_drift) into the largest category.
    Larger gaps are real errors and are left for the agent to fix."""
    if (
        not _is_finite_number(total_budget)
        or not _is_finite_number(max_drift)
        or any(
            not _is_finite_number(amount)
            for amount in offer.values()
        )
    ):
        return offer

    try:
        raw_diff = total_budget - sum(offer.values())
    except (OverflowError, TypeError):
        return offer
    if not _is_finite_number(raw_diff):
        return offer
    diff = round(raw_diff, 2)
    if diff == 0 or abs(diff) >= max_drift or not offer:
        return offer
    fixed = dict(offer)
    largest = max(fixed, key=lambda k: fixed[k])
    fixed[largest] = round(fixed[largest] + diff, 2)
    return fixed
