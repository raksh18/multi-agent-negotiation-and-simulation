import math

import pytest
from pydantic import ValidationError

from app.schemas.budget import (
    AgentTurn,
    BudgetAllocation,
    BudgetAllocationResponse,
    BudgetContext,
    BudgetOfferProgress,
    BudgetRequest,
    CategoryAllocation,
    CategoryRule,
    HistoryItem,
    ValidateRequest,
    ValidationResult,
)
from app.services.budget_validator import fix_rounding_drift, validate_offer

RULES = [CategoryRule(name="dev", min_amount=100, max_amount=600), CategoryRule(name="ops", min_amount=50)]


def test_valid_offer():
    assert validate_offer({"dev": 500, "ops": 500}, 1000, RULES).valid


def test_sum_mismatch():
    r = validate_offer({"dev": 500, "ops": 400}, 1000, RULES)
    assert not r.valid and r.difference == 100


def test_max_exceeded_and_unknown_and_missing():
    r = validate_offer({"dev": 700, "misc": 300}, 1000, RULES)
    assert not r.valid
    assert any("above its maximum" in e for e in r.errors)
    assert any("not an allowed category" in e for e in r.errors)
    assert any("'ops' is missing" in e or "Category 'ops' is missing" in e for e in r.errors)


def test_negative_amount():
    assert not validate_offer({"dev": -10, "ops": 1010}, 1000, RULES).valid


def test_no_rules_only_checks_sum():
    assert validate_offer({"a": 400, "b": 600}, 1000).valid


def test_rounding_drift_fixed_but_real_gap_not():
    assert round(sum(fix_rounding_drift({"a": 333.33, "b": 333.33, "c": 333.33}, 1000).values()), 2) == 1000
    assert fix_rounding_drift({"a": 400, "b": 400}, 1000) == {"a": 400, "b": 400}


def test_non_finite_allocations_are_invalid_and_do_not_escape_validation():
    for amount in (float("nan"), float("inf"), float("-inf")):
        result = validate_offer({"a": amount}, 1000)
        offer = {"a": amount}
        assert not result.valid
        assert any("must be a finite number" in error for error in result.errors)
        assert math.isfinite(result.total_allocated)
        assert math.isfinite(result.difference)
        assert fix_rounding_drift(offer, 1000) is offer


def test_non_finite_budget_and_rounding_drift_are_not_reported_as_valid():
    result = validate_offer({"a": 100}, float("inf"))
    assert not result.valid
    assert any("Total budget must be a finite number" in error for error in result.errors)
    offer = {"a": 100}
    assert fix_rounding_drift(offer, float("nan")) is offer


@pytest.mark.parametrize("amount", [True, False])
def test_boolean_values_are_rejected_by_budget_monetary_schemas(amount):
    schema_inputs = [
        lambda: BudgetRequest(
            total_budget=amount,
            project_requirements="Fund the project",
        ),
        lambda: CategoryRule(name="development", min_amount=amount),
        lambda: CategoryAllocation(
            category="development",
            amount=amount,
            reasoning="Project work",
        ),
        lambda: ValidateRequest(total_budget=100, offer={"development": amount}),
        lambda: AgentTurn(
            action="offer",
            message="Proposal",
            reasoning="Fits the budget",
            stance="firm",
            offer={"development": amount},
        ),
        lambda: HistoryItem(
            round=1,
            agent_id="manager",
            agent_name="Manager",
            action="offer",
            message="Proposal",
            offer={"development": amount},
        ),
        lambda: BudgetContext(
            total_budget=100,
            project_requirements="Fund the project",
            round=1,
            max_rounds=3,
            last_offer={"development": amount},
        ),
        lambda: BudgetOfferProgress(
            offer_count=1,
            invalid_offer_count=0,
            latest_offer={"development": amount},
            progress_status="first_offer",
        ),
        lambda: BudgetAllocationResponse(
            allocation=BudgetAllocation(
                allocations=[
                    CategoryAllocation(
                        category="development",
                        amount=100,
                        reasoning="Project work",
                    )
                ],
                summary="Allocation",
            ),
            validation=ValidationResult(
                valid=True,
                errors=[],
                total_allocated=100,
                difference=0,
            ),
            attempts=1,
            offer={"development": amount},
            percent_of_total={"development": 100},
        ),
    ]

    for build_schema in schema_inputs:
        with pytest.raises(ValidationError):
            build_schema()


@pytest.mark.parametrize("amount", [25, 25.5, "25.5"])
def test_budget_schemas_preserve_valid_numeric_amount_formats(amount):
    request = ValidateRequest(
        total_budget=amount,
        offer={"development": amount},
    )

    assert request.total_budget == float(amount)
    assert request.offer["development"] == float(amount)


@pytest.mark.parametrize("amount", [float("nan"), float("inf"), float("-inf")])
def test_budget_schemas_keep_rejecting_non_finite_offer_values(amount):
    with pytest.raises(ValidationError):
        AgentTurn(
            action="offer",
            message="Proposal",
            reasoning="Fits the budget",
            stance="firm",
            offer={"development": amount},
        )
    assert not validate_offer({"development": amount}, 100).valid
