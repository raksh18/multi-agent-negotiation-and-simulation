"""Deterministic budget validation. Never ask an LLM to check arithmetic."""
from __future__ import annotations

from app.schemas.budget import BudgetAllocation, CategoryRule, ValidationResult

TOLERANCE = 0.01  # one cent


def validate_offer(offer: dict[str, float], total_budget: float,
                   rules: list[CategoryRule] | None = None) -> ValidationResult:
    errors: list[str] = []
    total = round(sum(offer.values()), 2)
    diff = round(total_budget - total, 2)

    for name, amount in offer.items():
        if amount < 0:
            errors.append(f"'{name}' is negative ({amount}).")

    if rules:
        by_name = {r.name.lower(): r for r in rules}
        offered = {k.lower() for k in offer}
        for k in offer:
            if k.lower() not in by_name:
                errors.append(f"'{k}' is not an allowed category.")
        for r in rules:
            if r.name.lower() not in offered:
                errors.append(f"Category '{r.name}' is missing.")
        for k, amount in offer.items():
            r = by_name.get(k.lower())
            if not r:
                continue
            if amount < r.min_amount - TOLERANCE:
                errors.append(f"'{k}' is {amount}, below its minimum of {r.min_amount}.")
            if r.max_amount is not None and amount > r.max_amount + TOLERANCE:
                errors.append(f"'{k}' is {amount}, above its maximum of {r.max_amount}.")

    if abs(diff) > TOLERANCE:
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
    diff = round(total_budget - sum(offer.values()), 2)
    if diff == 0 or abs(diff) >= max_drift or not offer:
        return offer
    fixed = dict(offer)
    largest = max(fixed, key=lambda k: fixed[k])
    fixed[largest] = round(fixed[largest] + diff, 2)
    return fixed
