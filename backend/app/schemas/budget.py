"""Schemas for the Project Budget Allocation module."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class CategoryRule(BaseModel):
    """A budget category and its optional spending limits."""
    name: str = Field(min_length=1)
    min_amount: float = Field(default=0, ge=0)
    max_amount: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _max_not_below_min(self) -> "CategoryRule":
        if self.max_amount is not None and self.max_amount < self.min_amount:
            raise ValueError(f"{self.name}: max_amount is below min_amount")
        return self


class BudgetRequest(BaseModel):
    total_budget: float = Field(gt=0)
    project_requirements: str = Field(min_length=10)
    # If omitted, the agent derives categories from the requirements.
    categories: list[CategoryRule] | None = None


class CategoryAllocation(BaseModel):
    category: str
    amount: float = Field(ge=0)
    reasoning: str


class BudgetAllocation(BaseModel):
    """Structured output the LLM must return."""
    allocations: list[CategoryAllocation] = Field(min_length=1)
    summary: str
    assumptions: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    valid: bool
    errors: list[str]
    total_allocated: float
    difference: float  # total_budget - total_allocated


class BudgetAllocationResponse(BaseModel):
    allocation: BudgetAllocation
    validation: ValidationResult
    attempts: int
    offer: dict[str, float]               # category -> amount; same shape the Arena uses for offers
    percent_of_total: dict[str, float]


class ValidateRequest(BaseModel):
    total_budget: float = Field(gt=0)
    offer: dict[str, float]
    categories: list[CategoryRule] | None = None


# ---- Negotiation turn schemas (match the frontend `Turn` type in src/types.ts)
Action = Literal["offer", "counter", "accept", "reject"]


class AgentTurn(BaseModel):
    action: Action
    message: str = Field(min_length=1)
    reasoning: str
    stance: str                           # e.g. firm / flexible / conceding / accepting / rejecting
    offer: dict[str, float] | None = None


class HistoryItem(BaseModel):
    round: int
    agent_id: str
    agent_name: str
    action: Action
    message: str
    offer: dict[str, float] | None = None


BudgetOfferValue = float | str


class OfferFieldChange(BaseModel):
    previous: BudgetOfferValue | None
    current: BudgetOfferValue | None


class BudgetOfferProgress(BaseModel):
    offer_count: int = Field(ge=0)
    invalid_offer_count: int = Field(ge=0)
    latest_offer: dict[str, BudgetOfferValue] | None = None
    latest_offer_owner_id: str | None = None
    latest_offer_owner: str | None = None
    previous_offer: dict[str, BudgetOfferValue] | None = None
    previous_offer_owner_id: str | None = None
    previous_offer_owner: str | None = None
    changed_fields: dict[str, OfferFieldChange] = Field(default_factory=dict)
    unchanged_fields: list[str] = Field(default_factory=list)
    repeated_offer: bool = False
    progress_status: Literal["no_offers", "first_offer", "changed", "repeated"]


class BudgetContext(BaseModel):
    total_budget: float = Field(gt=0)
    project_requirements: str
    categories: list[CategoryRule] = Field(default_factory=list)  # empty = free-form first offer
    round: int
    max_rounds: int
    history: list[HistoryItem] = Field(default_factory=list)
    last_offer: dict[str, float] | None = None
    offer_progress: BudgetOfferProgress | None = None


class OfferEvaluation(BaseModel):
    """How one agent judges an offer against its own goals and constraints."""
    decision: Literal["accept", "reject", "counter"]
    reasoning: str
    satisfaction: int = Field(ge=0, le=100)  # how well the offer meets this agent's goals
