"""Standalone allocation: requirements + total budget -> validated allocation with reasoning."""
from __future__ import annotations

from app.schemas.budget import BudgetAllocation, BudgetAllocationResponse, BudgetRequest, ValidationResult
from app.services.budget_validator import allocation_to_offer, fix_rounding_drift, validate_offer
from app.services.llm import structured_call

SYSTEM = """You are a project budget planning agent. Split a fixed total budget across cost categories.
Rules:
- Base every amount on the project requirements; do not invent requirements.
- Each category needs a short, specific reasoning tied to the requirements.
- Amounts must add up EXACTLY to the total budget. Use whole numbers where possible.
- Respect each category's minimum and maximum if given.
- If no categories are given, define 3 to 8 categories that fit the requirements.
- List any assumptions you had to make."""


def _prompt(req: BudgetRequest, errors: list[str] | None) -> str:
    lines = [f"Total budget: {req.total_budget}", f"Project requirements:\n{req.project_requirements}"]
    if req.categories:
        lines.append("Allowed categories (use exactly these names):")
        for c in req.categories:
            hi = f", max {c.max_amount}" if c.max_amount is not None else ""
            lines.append(f"- {c.name}: min {c.min_amount}{hi}")
    if errors:
        lines.append("\nYour previous answer was rejected by validation. Fix ALL of these:")
        lines += [f"- {e}" for e in errors]
    return "\n".join(lines)


class BudgetAllocationService:
    def __init__(self, model: str | None = None, max_attempts: int = 3):
        self.model = model
        self.max_attempts = max_attempts

    async def allocate(self, req: BudgetRequest) -> BudgetAllocationResponse:
        errors: list[str] | None = None
        allocation: BudgetAllocation | None = None
        offer: dict[str, float] = {}
        result: ValidationResult | None = None

        for attempt in range(1, self.max_attempts + 1):
            allocation = await structured_call(BudgetAllocation, SYSTEM, _prompt(req, errors), model=self.model)
            offer, dupes = allocation_to_offer(allocation)
            offer = fix_rounding_drift(offer, req.total_budget)
            result = validate_offer(offer, req.total_budget, req.categories)
            if dupes:
                result.errors.append(f"Duplicate categories: {', '.join(dupes)}.")
                result.valid = False
            if result.valid:
                break
            errors = result.errors

        assert allocation is not None and result is not None
        pct = {k: round(v / req.total_budget * 100, 2) for k, v in offer.items()}
        return BudgetAllocationResponse(allocation=allocation, validation=result, attempts=attempt,
                                        offer=offer, percent_of_total=pct)
