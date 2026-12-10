"""Schemas for the Project Budget Allocation module."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def _reject_boolean_amount(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid monetary amounts")
    return value


def _reject_non_numeric_amount(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Monetary amounts must be numeric")
    return value


def _validate_category_name(value: Any) -> Any:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("Category names must be non-empty and have no surrounding whitespace")
    return value


CategoryName = Annotated[str, BeforeValidator(_validate_category_name)]
BudgetAmount = Annotated[float, BeforeValidator(_reject_boolean_amount)]
BudgetOfferValue = Annotated[float | str, BeforeValidator(_reject_boolean_amount)]
BudgetOffer = dict[CategoryName, BudgetAmount]
StrictBudgetAmount = Annotated[float, BeforeValidator(_reject_non_numeric_amount)]
StrictBudgetOffer = dict[CategoryName, StrictBudgetAmount]


class CategoryRule(BaseModel):
    """A budget category and its optional spending limits."""
    model_config = ConfigDict(allow_inf_nan=False)

    name: CategoryName = Field(min_length=1)
    min_amount: BudgetAmount = Field(default=0, ge=0)
    max_amount: BudgetAmount | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _max_not_below_min(self) -> "CategoryRule":
        if self.max_amount is not None and self.max_amount < self.min_amount:
            raise ValueError(f"{self.name}: max_amount is below min_amount")
        return self


class BudgetRequest(BaseModel):
    total_budget: BudgetAmount = Field(gt=0)
    project_requirements: str = Field(min_length=10)
    # If omitted, the agent derives categories from the requirements.
    categories: list[CategoryRule] | None = None


class CategoryAllocation(BaseModel):
    category: CategoryName
    amount: BudgetAmount = Field(ge=0)
    reasoning: str


class BudgetAllocation(BaseModel):
    """Structured output the LLM must return."""
    allocations: list[CategoryAllocation] = Field(min_length=1)
    summary: str
    assumptions: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    valid: bool
    errors: list[str]
    total_allocated: BudgetAmount
    difference: BudgetAmount  # total_budget - total_allocated


class BudgetAllocationResponse(BaseModel):
    allocation: BudgetAllocation
    validation: ValidationResult
    attempts: int
    offer: BudgetOffer                    # category -> amount; same shape the Arena uses for offers
    percent_of_total: dict[str, BudgetAmount]


class ValidateRequest(BaseModel):
    total_budget: BudgetAmount = Field(gt=0)
    offer: BudgetOffer
    categories: list[CategoryRule] | None = None


# ---- Negotiation turn schemas (match the frontend `Turn` type in src/types.ts)
Action = Literal["offer", "counter", "accept", "reject"]


class AgentTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    action: Action
    message: str = Field(min_length=1)
    reasoning: str
    stance: str                           # e.g. firm / flexible / conceding / accepting / rejecting
    offer: StrictBudgetOffer | None = None


class HistoryItem(BaseModel):
    round: int
    agent_id: str
    agent_name: str
    action: Action
    message: str
    offer: BudgetOffer | None = None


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
    total_budget: BudgetAmount = Field(gt=0)
    project_requirements: str
    categories: list[CategoryRule] = Field(default_factory=list)  # empty = free-form first offer
    round: int
    max_rounds: int
    history: list[HistoryItem] = Field(default_factory=list)
    last_offer: BudgetOffer | None = None
    offer_progress: BudgetOfferProgress | None = None


class OfferEvaluation(BaseModel):
    """How one agent judges an offer against its own goals and constraints."""
    decision: Literal["accept", "reject", "counter"]
    reasoning: str
    satisfaction: int = Field(ge=0, le=100)  # how well the offer meets this agent's goals
