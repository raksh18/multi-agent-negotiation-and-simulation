import pytest

from app.services.strategy_service import (
    bounded_counteroffer,
    bounded_counteroffer_decision,
    compare_offer,
    repeated_offer,
    validate_budget_configuration,
    validate_strategy_offer,
)
from app.schemas.strategy import (
    JobOfferStrategy,
    VendorPricingStrategy,
    ProjectBudgetStrategy,
    BudgetCategoryLimit,
)


def job_state(**parameters):
    return {
        "scenario_id": "job-offer",
        "parameters": parameters,
        "agents": [
            {"id": "employer", "constraints": ["Maximum approved salary 150000"]},
            {"id": "candidate", "constraints": ["Minimum salary 90000"]},
        ],
        "offer_fields": [],
        "history": [],
        "current_offer": None,
        "current_offer_agent_id": None,
    }


def vendor_state(**parameters):
    return {
        "scenario_id": "vendor-pricing",
        "parameters": {"quantity": 10, **parameters},
        "agents": [
            {"id": "buyer", "constraints": ["Maximum acceptable unit price 120"]},
            {"id": "vendor-1", "constraints": ["Minimum unit price 80"]},
        ],
        "offer_fields": [],
        "history": [],
        "current_offer": None,
        "current_offer_agent_id": None,
    }


def complete_job_offer(base_salary=100000):
    return {
        "base_salary": base_salary,
        "bonus_percent": 10,
        "joining_bonus": 1000,
        "remote_days": 2,
        "vacation_days": 20,
    }


def complete_vendor_offer(unit_price=100):
    return {
        "unit_price": unit_price,
        "quantity": 10,
        "delivery_days": 10,
        "payment_terms_days": 30,
        "warranty_months": 12,
    }


def test_job_offer_candidate_and_employer_reservation_boundaries():
    state = job_state(candidate_minimum_salary=90000)
    validate_strategy_offer(state, "counter", complete_job_offer(95000), "candidate")
    with pytest.raises(ValueError, match="candidate minimum") as error:
        validate_strategy_offer(state, "counter", complete_job_offer(80000), "candidate")
    assert "90000" not in str(error.value)

    state = job_state(employer_max_salary=150000)
    validate_strategy_offer(state, "counter", complete_job_offer(140000), "employer")
    with pytest.raises(ValueError, match="employer maximum") as error:
        validate_strategy_offer(state, "counter", complete_job_offer(160000), "employer")
    assert "150000" not in str(error.value)


def test_missing_job_offer_reservations_do_not_create_fabricated_limits():
    state = job_state()
    state["agents"] = [
        {"id": "employer", "constraints": []},
        {"id": "candidate", "constraints": []},
    ]
    validate_strategy_offer(state, "counter", complete_job_offer(50000), "candidate")
    validate_strategy_offer(state, "counter", complete_job_offer(500000), "employer")


def test_agent_strategy_fields_do_not_shadow_global_job_reservation():
    state = job_state()
    state["strategy"] = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 100000,
        }
    }
    state["agents"][1]["strategy"] = {
        "job_offer": {
            "enabled": True,
            "salary_step": 5000,
        }
    }

    with pytest.raises(ValueError, match="candidate minimum"):
        validate_strategy_offer(
            state,
            "offer",
            complete_job_offer(90000),
            "candidate",
        )


def test_vendor_price_reservation_boundaries():
    state = vendor_state(buyer_max_unit_price=120)
    validate_strategy_offer(state, "counter", complete_vendor_offer(110), "buyer")
    with pytest.raises(ValueError, match="buyer maximum"):
        validate_strategy_offer(state, "counter", complete_vendor_offer(130), "buyer")

    state = vendor_state(vendor_min_unit_price=80)
    validate_strategy_offer(state, "counter", complete_vendor_offer(90), "vendor-1")
    with pytest.raises(ValueError, match="vendor minimum"):
        validate_strategy_offer(state, "counter", complete_vendor_offer(70), "vendor-1")


def test_agent_strategy_fields_do_not_shadow_global_vendor_reservation():
    state = vendor_state()
    state["strategy"] = {
        "vendor_pricing": {
            "enabled": True,
            "buyer_maximum_unit_price": 120,
        }
    }
    state["agents"][0]["strategy"] = {
        "vendor_pricing": {
            "enabled": True,
            "unit_price_step": 5,
        }
    }

    with pytest.raises(ValueError, match="buyer maximum"):
        validate_strategy_offer(
            state,
            "offer",
            complete_vendor_offer(130),
            "buyer",
        )


def test_missing_vendor_reservations_leave_schema_strategy_operable():
    state = vendor_state()
    state["agents"] = [
        {"id": "buyer", "constraints": []},
        {"id": "vendor-1", "constraints": []},
    ]
    validate_strategy_offer(state, "counter", complete_vendor_offer(500), "buyer")
    validate_strategy_offer(state, "counter", complete_vendor_offer(1), "vendor-1")


@pytest.mark.parametrize(
    ("state_factory", "agent_id", "agent_index", "scenario_key", "setting", "offer", "message"),
    [
        (
            job_state,
            "candidate",
            1,
            "job_offer",
            {"enabled": True, "candidate_minimum_salary": 100000},
            complete_job_offer(90000),
            "candidate minimum",
        ),
        (
            vendor_state,
            "buyer",
            0,
            "vendor_pricing",
            {"enabled": True, "buyer_maximum_unit_price": 120},
            complete_vendor_offer(130),
            "buyer maximum",
        ),
    ],
)
def test_acceptance_uses_the_receiving_agents_strategy(
    state_factory, agent_id, agent_index, scenario_key, setting, offer, message
):
    state = state_factory()
    state["agents"][agent_index]["strategy"] = {scenario_key: setting}
    state["current_offer"] = offer
    state["current_offer_agent_id"] = (
        "employer" if agent_id == "candidate" else "vendor-1"
    )

    with pytest.raises(ValueError, match=message):
        validate_strategy_offer(state, "accept", None, agent_id)


def test_project_budget_category_and_total_constraints():
    state = {
        "scenario_id": "project-budget",
        "parameters": {
            "total_budget": 100,
            "category_limits": {
                "engineering": {"min": 40, "max": 60},
                "operations": {"min": 20, "max": 50},
            },
        },
        "offer_fields": [
            {"key": "engineering", "type": "number"},
            {"key": "operations", "type": "number"},
        ],
        "agents": [{"id": "project-manager"}, {"id": "finance-lead"}],
        "history": [],
        "current_offer": None,
        "current_offer_agent_id": None,
    }
    validate_strategy_offer(
        state,
        "counter",
        {"engineering": 51, "operations": 49},
        "project-manager",
    )
    with pytest.raises(ValueError, match="below its minimum|above its maximum"):
        validate_strategy_offer(
            state,
            "counter",
            {"engineering": 30, "operations": 70},
            "project-manager",
        )


def test_repeated_offer_and_offer_comparison_helpers():
    state = {
        "history": [
            {"action": "offer", "offer": {"unit_price": 100}},
            {"action": "counteroffer", "offer": {"unit_price": 100}},
        ]
    }
    assert repeated_offer(state, {"unit_price": 100})
    assert compare_offer(
        {"unit_price": 100, "quantity": 10},
        {"unit_price": 100, "quantity": 10},
    )["repeated"] is True
    assert compare_offer(
        {"unit_price": 100},
        {"unit_price": 90},
    )["changed_fields"] == ["unit_price"]


def test_bounded_budget_counteroffer_preserves_total_and_limits():
    state = {
        "scenario_id": "project-budget",
        "parameters": {
            "total_budget": 100,
            "category_limits": {
                "engineering": {"min": 40, "max": 60},
                "operations": {"min": 20, "max": 50},
            },
        },
        "offer_fields": [
            {"key": "engineering", "type": "number"},
            {"key": "operations", "type": "number"},
        ],
        "history": [
            {"action": "offer", "offer": {"engineering": 60, "operations": 40}},
        ],
    }
    result = bounded_counteroffer(
        state,
        "project-manager",
        {"engineering": 51, "operations": 49},
    )
    assert sum(result.values()) == 100
    validate_strategy_offer(
        state,
        "counter",
        result,
        "project-manager",
    )


@pytest.mark.parametrize(
    ("scenario_id", "action", "offer", "agent_id"),
    [
        (
            "job-offer",
            "accept",
            complete_job_offer(100000),
            "employer",
        ),
        (
            "vendor-pricing",
            "accept",
            complete_vendor_offer(100),
            "buyer",
        ),
    ],
)
def test_accept_rejects_own_current_offer(scenario_id, action, offer, agent_id):
    state = job_state() if scenario_id == "job-offer" else vendor_state()
    state["current_offer"] = offer
    state["current_offer_agent_id"] = agent_id
    with pytest.raises(ValueError, match="cannot accept its own offer"):
        validate_strategy_offer(state, action, offer, agent_id)


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (JobOfferStrategy, {"salary_step": -1}),
        (JobOfferStrategy, {"candidate_minimum_salary": 120000, "employer_maximum_salary": 100000}),
        (VendorPricingStrategy, {"unit_price_step": -1}),
        (VendorPricingStrategy, {"vendor_minimum_unit_price": 150, "buyer_maximum_unit_price": 100}),
    ],
)
def test_invalid_strategy_configuration_is_rejected(model, payload):
    with pytest.raises(Exception):
        model.model_validate(payload)


def test_project_budget_strategy_accepts_zero_allocation_step_rate():
    assert ProjectBudgetStrategy.model_validate(
        {"allocation_step_rate": 0}
    ).allocation_step_rate == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    ("model", "field"),
    [
        (JobOfferStrategy, "candidate_minimum_salary"),
        (JobOfferStrategy, "employer_maximum_salary"),
        (JobOfferStrategy, "salary_step"),
        (JobOfferStrategy, "bonus_step"),
        (JobOfferStrategy, "joining_bonus_step"),
        (VendorPricingStrategy, "buyer_maximum_unit_price"),
        (VendorPricingStrategy, "vendor_minimum_unit_price"),
        (VendorPricingStrategy, "unit_price_step"),
        (ProjectBudgetStrategy, "allocation_step_rate"),
    ],
)
def test_non_finite_strategy_fields_are_rejected(model, field, value):
    with pytest.raises(Exception):
        model.model_validate({field: value})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["min", "max"])
def test_non_finite_nested_budget_category_limits_are_rejected(field, value):
    with pytest.raises(Exception):
        BudgetCategoryLimit.model_validate({field: value})


def test_bounded_decision_applies_job_offer_concession_in_production_helper():
    state = job_state(candidate_minimum_salary=80000)
    state["strategy"] = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 80000,
            "salary_step": 5000,
        }
    }
    state["history"] = [
        {"action": "offer", "offer": complete_job_offer(90000)},
    ]
    result = bounded_counteroffer_decision(
        state,
        "candidate",
        {
            "action": "counter",
            "offer": complete_job_offer(100000),
        },
    )
    assert result["offer"]["base_salary"] == 95000


def test_bounded_decision_rejects_counteroffer_that_would_reveal_reservation():
    state = job_state(candidate_minimum_salary=95000)
    state["strategy"] = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 95000,
            "salary_step": 5000,
        }
    }
    state["history"] = [
        {"action": "offer", "offer": complete_job_offer(90000)},
    ]

    with pytest.raises(ValueError, match="disclose"):
        bounded_counteroffer_decision(
            state,
            "candidate",
            {"action": "counter", "offer": complete_job_offer(100000)},
        )


def test_bounded_decision_applies_vendor_unit_price_concession():
    state = vendor_state(vendor_minimum_unit_price=80)
    state["strategy"] = {
        "vendor_pricing": {
            "enabled": True,
            "vendor_minimum_unit_price": 80,
            "unit_price_step": 5,
        }
    }
    state["history"] = [
        {"action": "offer", "offer": complete_vendor_offer(110)},
    ]
    result = bounded_counteroffer_decision(
        state,
        "vendor-1",
        {
            "action": "counter",
            "offer": complete_vendor_offer(100),
        },
    )
    assert result["offer"]["unit_price"] == 105


def test_bounded_decision_rejects_invalid_private_reservation_instead_of_clamping():
    state = vendor_state(vendor_minimum_unit_price=80)
    state["strategy"] = {
        "vendor_pricing": {
            "enabled": True,
            "vendor_minimum_unit_price": 80,
            "unit_price_step": 5,
        }
    }
    state["history"] = [
        {"action": "offer", "offer": complete_vendor_offer(110)},
    ]

    with pytest.raises(ValueError, match="vendor minimum"):
        bounded_counteroffer_decision(
            state,
            "vendor-1",
            {"action": "counter", "offer": complete_vendor_offer(70)},
        )


def test_vendor_concession_rejects_step_that_would_reveal_reservation():
    state = vendor_state(vendor_minimum_unit_price=100)
    state["strategy"] = {
        "vendor_pricing": {
            "enabled": True,
            "vendor_minimum_unit_price": 100,
            "unit_price_step": 5,
        }
    }
    state["history"] = [
        {"action": "offer", "offer": complete_vendor_offer(95)},
    ]

    with pytest.raises(ValueError, match="disclose"):
        bounded_counteroffer_decision(
            state,
            "vendor-1",
            {"action": "counter", "offer": complete_vendor_offer(110)},
        )


def test_repeated_offer_is_rejected_when_strategy_requests_reject():
    state = job_state()
    state["strategy"] = {
        "job_offer": {
            "enabled": True,
            "repeated_offer_outcome": "reject",
        }
    }
    repeated = complete_job_offer(100000)
    state["history"] = [
        {"action": "offer", "offer": repeated},
        {"action": "counteroffer", "offer": repeated},
    ]
    result = bounded_counteroffer_decision(
        state,
        "candidate",
        {"action": "counter", "offer": repeated},
    )
    assert result["action"] == "reject"
    assert result["offer"] is None


def test_bounded_decision_applies_project_budget_allocation_step():
    state = {
        "scenario_id": "project-budget",
        "parameters": {"total_budget": 100},
        "offer_fields": [
            {"key": "engineering", "type": "number"},
            {"key": "operations", "type": "number"},
        ],
        "agents": [{"id": "project-manager"}],
        "history": [
            {"action": "offer", "offer": {"engineering": 60, "operations": 40}},
        ],
        "strategy": {
            "project_budget": {
                "enabled": True,
                "allocation_step_rate": 0.5,
                "category_limits": {
                    "engineering": {"min": 10, "max": 90},
                    "operations": {"min": 10, "max": 90},
                },
            }
        },
    }
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {
            "action": "counter",
            "offer": {"engineering": 40, "operations": 60},
        },
    )
    assert sum(result["offer"].values()) == 100
    validate_strategy_offer(
        state,
        "counter",
        result["offer"],
        "project-manager",
    )


def test_project_budget_confirmed_reproduction_moves_proposed_toward_previous():
    state = {
        "scenario_id": "project-budget",
        "parameters": {"total_budget": 100},
        "offer_fields": [
            {"key": "engineering", "type": "number"},
            {"key": "operations", "type": "number"},
        ],
        "agents": [{"id": "project-manager"}],
        "history": [
            {"action": "offer", "offer": {"engineering": 60, "operations": 40}},
        ],
        "strategy": {
            "project_budget": {
                "enabled": True,
                "allocation_step_rate": 0.5,
                "category_limits": {
                    "engineering": {"min": 40, "max": 60},
                    "operations": {"min": 20, "max": 60},
                },
            }
        },
    }
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {
            "action": "counter",
            "offer": {"engineering": 40, "operations": 60},
        },
    )
    assert result["offer"] == {"engineering": 50, "operations": 50}
    validate_strategy_offer(
        state,
        "counter",
        result["offer"],
        "project-manager",
    )
    assert sum(result["offer"].values()) == 100


def test_project_budget_different_rate_and_category_limits():
    state = {
        "scenario_id": "project-budget",
        "parameters": {"total_budget": 100},
        "offer_fields": [
            {"key": "engineering", "type": "number"},
            {"key": "operations", "type": "number"},
        ],
        "agents": [{"id": "project-manager"}],
        "history": [
            {"action": "offer", "offer": {"engineering": 70, "operations": 30}},
        ],
        "strategy": {
            "project_budget": {
                "enabled": True,
                "allocation_step_rate": 0.25,
                "category_limits": {
                    "engineering": {"min": 50, "max": 65},
                    "operations": {"min": 35, "max": 50},
                },
            }
        },
    }
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {
            "action": "counter",
            "offer": {"engineering": 50, "operations": 50},
        },
    )
    assert result["offer"] == {"engineering": 53.75, "operations": 46.25}
    validate_strategy_offer(state, "counter", result["offer"], "project-manager")


@pytest.mark.parametrize(
    "history",
    [
        [],
        [{"action": "offer", "offer": None}],
        [{"action": "offer", "offer": {"engineering": "invalid", "operations": 40}}],
    ],
)
def test_project_budget_missing_or_invalid_previous_offer_preserves_proposed(history):
    state = {
        "scenario_id": "project-budget",
        "parameters": {"total_budget": 100},
        "offer_fields": [
            {"key": "engineering", "type": "number"},
            {"key": "operations", "type": "number"},
        ],
        "agents": [{"id": "project-manager"}],
        "history": history,
        "strategy": {
            "project_budget": {
                "enabled": True,
                "allocation_step_rate": 0.5,
                "category_limits": {
                    "engineering": {"min": 40, "max": 60},
                    "operations": {"min": 20, "max": 60},
                },
            }
        },
    }
    proposed = {"engineering": 50, "operations": 50}
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {"action": "counter", "offer": proposed},
    )
    assert result["offer"] == proposed
    validate_strategy_offer(state, "counter", result["offer"], "project-manager")


def test_project_budget_disabled_strategy_preserves_proposed_offer():
    state = {
        "scenario_id": "project-budget",
        "parameters": {"total_budget": 100},
        "offer_fields": [
            {"key": "engineering", "type": "number"},
            {"key": "operations", "type": "number"},
        ],
        "agents": [{"id": "project-manager"}],
        "history": [
            {"action": "offer", "offer": {"engineering": 60, "operations": 40}},
        ],
        "strategy": {
            "project_budget": {
                "enabled": False,
                "allocation_step_rate": 0.5,
            }
        },
    }
    proposed = {"engineering": 40, "operations": 60}
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {"action": "counter", "offer": proposed},
    )
    assert result["offer"] == proposed
    validate_strategy_offer(state, "counter", result["offer"], "project-manager")


def _bounded_budget_state(
    categories,
    total_budget,
    category_limits,
    previous=None,
    *,
    rate=0.5,
):
    return {
        "scenario_id": "project-budget",
        "parameters": {"total_budget": total_budget},
        "offer_fields": [{"key": name, "type": "number"} for name in categories],
        "agents": [{"id": "project-manager"}],
        "history": (
            [{"action": "offer", "offer": previous}]
            if previous is not None
            else []
        ),
        "strategy": {
            "project_budget": {
                "enabled": True,
                "allocation_step_rate": rate,
                "category_limits": category_limits,
            }
        },
    }


def _assert_valid_budget_offer(state, offer):
    validate_strategy_offer(state, "counter", offer, "project-manager")
    assert sum(offer.values()) == state["parameters"]["total_budget"]


def test_project_budget_three_category_midpoint_is_bounded_and_balanced():
    state = _bounded_budget_state(
        ["engineering", "design", "operations"],
        100,
        {
            "engineering": {"min": 0, "max": 70},
            "design": {"min": 0, "max": 70},
            "operations": {"min": 0, "max": 70},
        },
        {"engineering": 60, "design": 30, "operations": 10},
    )
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {
            "action": "counter",
            "offer": {"engineering": 40, "design": 40, "operations": 20},
        },
    )["offer"]
    assert result == {"engineering": 50, "design": 35, "operations": 15}
    _assert_valid_budget_offer(state, result)


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (0, {"engineering": 40, "operations": 60}),
        (1, {"engineering": 60, "operations": 40}),
    ],
)
def test_project_budget_zero_and_full_concession_rates(rate, expected):
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        {
            "engineering": {"min": 0, "max": 100},
            "operations": {"min": 0, "max": 100},
        },
        {"engineering": 60, "operations": 40},
        rate=rate,
    )
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {"action": "counter", "offer": {"engineering": 40, "operations": 60}},
    )["offer"]
    assert result == expected
    _assert_valid_budget_offer(state, result)


@pytest.mark.parametrize(
    ("limits", "proposed"),
    [
        (
            {"engineering": {"min": 0, "max": 40}, "operations": {"min": 20, "max": 80}},
            {"engineering": 70, "operations": 30},
        ),
        (
            {"engineering": {"min": 30, "max": 80}, "operations": {"min": 0, "max": 80}},
            {"engineering": 20, "operations": 80},
        ),
    ],
)
def test_project_budget_rejects_proposals_outside_private_category_bounds(
    limits,
    proposed,
):
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        limits,
    )
    with pytest.raises(ValueError, match="configured category constraint"):
        bounded_counteroffer_decision(
            state,
            "project-manager",
            {"action": "counter", "offer": proposed},
        )


def test_project_budget_rebalance_rejects_exact_private_boundary_output():
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        {
            "engineering": {"min": 0, "max": 60},
            "operations": {"min": 0, "max": 80},
        },
        {"engineering": 59, "operations": 41},
        rate=0,
    )

    with pytest.raises(ValueError, match="disclose"):
        bounded_counteroffer_decision(
            state,
            "project-manager",
            {
                "action": "counter",
                "offer": {"engineering": 59, "operations": 30},
            },
        )


def test_project_budget_clamps_previous_allocation_before_conceding():
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        {
            "engineering": {"min": 0, "max": 60},
            "operations": {"min": 40, "max": 100},
        },
        {"engineering": 80, "operations": 20},
    )
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {"action": "counter", "offer": {"engineering": 40, "operations": 60}},
    )["offer"]
    assert result == {"engineering": 50, "operations": 50}
    _assert_valid_budget_offer(state, result)


@pytest.mark.parametrize(
    "previous",
    [
        {"engineering": 60},
        {"engineering": float("inf"), "operations": 40},
    ],
)
def test_project_budget_incomplete_or_non_finite_previous_is_not_used(previous):
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        {
            "engineering": {"min": 0, "max": 100},
            "operations": {"min": 0, "max": 100},
        },
        previous,
    )
    proposed = {"engineering": 40, "operations": 60}
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {"action": "counter", "offer": proposed},
    )["offer"]
    assert result == proposed
    _assert_valid_budget_offer(state, result)


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        (
            {"engineering": {"min": 60, "max": 80}, "operations": {"min": 50, "max": 80}},
            "minimums exceed",
        ),
        (
            {"engineering": {"min": 0, "max": 40}, "operations": {"min": 0, "max": 50}},
            "maximums cannot cover",
        ),
    ],
)
def test_project_budget_infeasible_category_limits_are_rejected(limits, message):
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        limits,
    )
    with pytest.raises(ValueError, match=message):
        validate_budget_configuration(state)


def test_project_budget_parameter_and_strategy_limits_intersect():
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        {
            "engineering": {"min": 10, "max": 80},
            "operations": {"min": 10, "max": 90},
        },
    )
    state["parameters"]["category_limits"] = {
        "engineering": {"min": 20, "max": 70},
    }
    state["strategy"]["project_budget"]["category_limits"]["engineering"] = {
        "min": 30,
        "max": 60,
    }
    with pytest.raises(ValueError, match="above its maximum"):
        validate_strategy_offer(
            state,
            "counter",
            {"engineering": 70, "operations": 30},
            "project-manager",
        )


def test_project_budget_rounding_preserves_total_and_limits():
    state = _bounded_budget_state(
        ["engineering", "design", "operations"],
        100,
        {
            "engineering": {"min": 0, "max": 100},
            "design": {"min": 0, "max": 100},
            "operations": {"min": 0, "max": 100},
        },
        {"engineering": 33.34, "design": 33.33, "operations": 33.33},
        rate=0.333,
    )
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {
            "action": "counter",
            "offer": {"engineering": 33.33, "design": 33.33, "operations": 33.34},
        },
    )["offer"]
    assert round(sum(result.values()), 2) == 100
    _assert_valid_budget_offer(state, result)


def test_project_budget_rebalances_an_off_total_proposal():
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        {
            "engineering": {"min": 0, "max": 80},
            "operations": {"min": 0, "max": 80},
        },
    )
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {"action": "offer", "offer": {"engineering": 80, "operations": 80}},
    )["offer"]
    assert result == {"engineering": 50, "operations": 50}
    _assert_valid_budget_offer(state, result)


def test_project_budget_identical_previous_and_proposed_stays_unchanged():
    offer = {"engineering": 60, "operations": 40}
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        {
            "engineering": {"min": 0, "max": 100},
            "operations": {"min": 0, "max": 100},
        },
        offer,
    )
    result = bounded_counteroffer_decision(
        state,
        "project-manager",
        {"action": "counter", "offer": offer},
    )["offer"]
    assert result == offer
    _assert_valid_budget_offer(state, result)


def test_project_budget_unknown_limit_category_is_rejected():
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        {"unknown": {"min": 0, "max": 100}},
    )
    with pytest.raises(ValueError, match="does not match an allocation field"):
        validate_budget_configuration(state)


def test_project_budget_minimum_above_maximum_is_rejected_before_start():
    state = _bounded_budget_state(
        ["engineering", "operations"],
        100,
        {
            "engineering": {"min": 60, "max": 50},
            "operations": {"min": 0, "max": 100},
        },
    )
    with pytest.raises(ValueError, match="conflicting limits"):
        validate_budget_configuration(state)
