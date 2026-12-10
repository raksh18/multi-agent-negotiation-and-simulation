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


def test_category_rules_match_exact_names_and_reject_case_variant_duplicates():
    rule = [CategoryRule(name="dev", min_amount=0, max_amount=100)]

    case_variant = validate_offer({"Dev": 100}, 100, rule)
    mixed_case_duplicate = validate_offer({"dev": 50, "Dev": 50}, 100, rule)

    assert not case_variant.valid
    assert any("not an allowed category" in error for error in case_variant.errors)
    assert any("Category 'dev' is missing" in error for error in case_variant.errors)
    assert not mixed_case_duplicate.valid
    assert any(
        "not an allowed category" in error
        for error in mixed_case_duplicate.errors
    )


@pytest.mark.parametrize("category", ["", " ", "\t\n", " dev "])
def test_blank_or_surrounding_whitespace_category_names_are_invalid(category):
    result = validate_offer({category: 100}, 100)

    assert not result.valid
    assert any("Category names must be non-empty" in error for error in result.errors)


@pytest.mark.parametrize("category", ["", " ", "\t\n", " dev "])
def test_budget_schemas_reject_blank_or_padded_category_names(category):
    with pytest.raises(ValidationError):
        CategoryRule(name=category)
    with pytest.raises(ValidationError):
        CategoryAllocation(
            category=category,
            amount=100,
            reasoning="Project work",
        )
    with pytest.raises(ValidationError):
        ValidateRequest(total_budget=100, offer={category: 100})
    with pytest.raises(ValidationError):
        AgentTurn(
            action="offer",
            message="Proposal",
            reasoning="Fits the budget",
            stance="firm",
            offer={category: 100},
        )


@pytest.mark.parametrize(
    ("offer", "expected_valid"),
    [
        ({"dev": 10, "ops": 90}, True),
        ({"dev": 20, "ops": 80}, True),
        ({"dev": 9.99, "ops": 90.01}, False),
        ({"dev": 20.01, "ops": 79.99}, False),
    ],
)
def test_category_bounds_are_enforced_to_the_cent(offer, expected_valid):
    rules = [
        CategoryRule(name="dev", min_amount=10, max_amount=20),
        CategoryRule(name="ops", min_amount=0),
    ]

    result = validate_offer(offer, 100, rules)

    assert result.valid is expected_valid
    assert round(result.total_allocated, 2) == 100


@pytest.mark.parametrize(
    ("dev_amount", "expected_valid"),
    [
        (9.994, False),
        (9.995, True),
        (20.004, True),
        (20.005, False),
    ],
)
def test_category_boundary_values_are_normalized_to_cents(dev_amount, expected_valid):
    result = validate_offer(
        {"dev": dev_amount, "ops": 100 - dev_amount},
        100,
        [
            CategoryRule(name="dev", min_amount=10, max_amount=20),
            CategoryRule(name="ops", min_amount=0),
        ],
    )

    assert result.valid is expected_valid
    assert round(result.total_allocated, 2) == 100


@pytest.mark.parametrize("field", ["min_amount", "max_amount"])
@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "positive-infinity", "negative-infinity"],
)
def test_category_rules_reject_non_finite_bounds(field, value):
    with pytest.raises(ValidationError):
        CategoryRule(name="dev", **{field: value})


@pytest.mark.parametrize("amount", [10.01, 20.01])
def test_finite_decimal_category_boundaries_round_half_up_to_cents(amount):
    result = validate_offer(
        {"dev": amount, "ops": 100 - amount},
        100,
        [
            CategoryRule(name="dev", min_amount=10.005, max_amount=20.005),
            CategoryRule(name="ops", min_amount=0),
        ],
    )

    assert result.valid
    assert round(result.total_allocated, 2) == 100


def test_total_budget_keeps_its_separate_one_cent_rounding_tolerance():
    assert validate_offer({"single": 99.99}, 100).valid
    assert validate_offer({"single": 100.01}, 100).valid

    below = validate_offer({"single": 99.98}, 100)
    assert not below.valid
    assert below.difference == 0.02

    above = validate_offer({"single": 100.02}, 100)
    assert not above.valid
    assert above.difference == -0.02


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


def test_agent_turn_rejects_numeric_string_output():
    with pytest.raises(ValidationError, match="Monetary amounts must be numeric"):
        AgentTurn(
            action="offer",
            message="Proposal",
            reasoning="Fits the budget",
            stance="firm",
            offer={"development": "100"},
        )


def test_invalid_category_amount_is_reported_without_comparison_error():
    result = validate_offer({"dev": "100", "ops": 900}, 1000, RULES)
    assert not result.valid
    assert any("'dev' must be a finite number" in error for error in result.errors)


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
