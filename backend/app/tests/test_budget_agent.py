import asyncio

import pytest

from app.orchestrator.budget_agent import AgentTurnError, BudgetAgent
from app.schemas.budget import (
    AgentTurn,
    BudgetContext,
    BudgetOfferProgress,
    CategoryRule,
    OfferEvaluation,
)


def make_agent(agent_id="finance", name="Finance Lead", role="Budget holder"):
    return BudgetAgent(
        agent_id=agent_id,
        name=name,
        role=role,
        goals=["fund essential work", "protect contingency"],
        constraints=["stay within the total"],
        personality="risk-averse",
        model="gemini/project-budget-test",
        fallback_models=["gemini/project-budget-fallback"],
    )


def make_context(offer=None):
    return BudgetContext(
        total_budget=100,
        project_requirements="Build and launch a reliable web application.",
        categories=[
            CategoryRule(name="development", min_amount=20, max_amount=80),
            CategoryRule(name="operations", min_amount=20, max_amount=80),
        ],
        round=2,
        max_rounds=5,
        last_offer=offer if offer is not None else {"development": 50, "operations": 50},
    )


def test_valid_allocation_is_evaluated_with_configured_budget_model(monkeypatch):
    import app.orchestrator.budget_agent as budget_agent_module

    calls = []

    async def fake_structured_call(response_model, system, user, model=None, temperature=0.3, fallback_models=None):
        calls.append((model, fallback_models))
        return response_model(decision="counter", satisfaction=62, reasoning="Protect a larger reserve.")

    monkeypatch.setattr(budget_agent_module, "structured_call", fake_structured_call)
    result = asyncio.run(make_agent().evaluate(make_context()))
    assert result.decision == "counter"
    assert calls == [("gemini/project-budget-test", ["gemini/project-budget-fallback"])]


@pytest.mark.parametrize("offer", [
    {"development": 50, "operations": 40},
    {"development": 10, "operations": 90},
])
def test_invalid_or_constraint_violating_allocations_are_rejected_without_llm(offer, monkeypatch):
    import app.orchestrator.budget_agent as budget_agent_module

    async def unexpected_call(*args, **kwargs):
        raise AssertionError("invalid allocations must not reach the evaluator")

    monkeypatch.setattr(budget_agent_module, "structured_call", unexpected_call)
    result = asyncio.run(make_agent().evaluate(make_context(offer)))
    assert result.decision == "reject"
    assert result.satisfaction == 0
    assert "Invalid offer" in result.reasoning


def test_provider_failure_does_not_manufacture_acceptance(monkeypatch):
    import app.orchestrator.budget_agent as budget_agent_module

    async def provider_failure(*args, **kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(budget_agent_module, "structured_call", provider_failure)
    with pytest.raises(AgentTurnError, match="could not evaluate"):
        asyncio.run(make_agent().evaluate(make_context()))


@pytest.mark.parametrize("operation", ["turn", "evaluation"])
def test_private_provider_exception_details_are_not_logged_or_returned(
    monkeypatch,
    caplog,
    operation,
):
    import app.orchestrator.budget_agent as budget_agent_module

    secret = "PRIVATE_CATEGORY_LIMIT=73129"

    async def provider_failure(*args, **kwargs):
        raise RuntimeError(f"rejected model input contained {secret}")

    monkeypatch.setattr(budget_agent_module, "structured_call", provider_failure)
    agent = make_agent()
    agent.max_attempts = 1

    with pytest.raises(AgentTurnError) as raised:
        if operation == "turn":
            asyncio.run(agent.take_turn(make_context()))
        else:
            asyncio.run(agent.evaluate(make_context()))

    assert secret not in caplog.text
    assert secret not in str(raised.value)
    assert "error_category=RuntimeError" in caplog.text
    assert "scenario=project-budget" in caplog.text


def test_non_transient_turn_failure_is_not_retried_by_outer_validation_loop(
    monkeypatch,
):
    import app.orchestrator.budget_agent as budget_agent_module

    calls = 0

    async def authentication_failure(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise PermissionError("provider credentials rejected")

    monkeypatch.setattr(
        budget_agent_module,
        "structured_call",
        authentication_failure,
    )
    agent = make_agent()
    agent.max_attempts = 3

    with pytest.raises(AgentTurnError, match="could not generate"):
        asyncio.run(agent.take_turn(make_context()))

    assert calls == 1


def test_missing_project_budget_model_is_reported():
    agent = make_agent()
    agent.model = None
    with pytest.raises(AgentTurnError, match="LLM_MODEL_PROJECT_BUDGET is not set"):
        asyncio.run(agent.evaluate(make_context()))


def test_prompt_explains_offer_progress_without_inventing_concessions():
    context = make_context()
    context.offer_progress = BudgetOfferProgress(
        offer_count=2,
        invalid_offer_count=0,
        previous_offer={"development": 40, "operations": 30, "reserve": 30},
        previous_offer_owner_id="project-manager",
        previous_offer_owner="Project Manager",
        latest_offer={"development": 50, "operations": 20, "reserve": 30},
        latest_offer_owner_id="finance",
        latest_offer_owner="Finance Lead",
        changed_fields={
            "development": {"previous": 40, "current": 50},
            "operations": {"previous": 30, "current": 20},
        },
        unchanged_fields=["reserve"],
        repeated_offer=False,
        progress_status="changed",
    )

    prompt = make_agent()._user(context, None)

    assert "no prior offer" not in prompt.lower()
    assert "Project Manager" in prompt
    assert "Finance Lead" in prompt
    assert "CHANGED FIELDS" in prompt
    assert "UNCHANGED FIELDS: ['reserve']" in prompt
    assert "REPEATED EARLIER PROPOSAL: False" in prompt
    assert "PROGRESS STATUS: changed" in prompt
    assert "not automatically a concession" in prompt
    assert "only when REPEATED EARLIER PROPOSAL is True" in prompt


def test_prompt_marks_first_offer_when_no_previous_offer_exists():
    context = make_context()
    context.offer_progress = BudgetOfferProgress(
        offer_count=1,
        invalid_offer_count=0,
        latest_offer={"development": 50, "operations": 50},
        latest_offer_owner_id="project-manager",
        latest_offer_owner="Project Manager",
        progress_status="first_offer",
    )

    prompt = make_agent()._user(context, None)

    assert "PREVIOUS OFFER: none (this is the first valid offer)" in prompt
    assert "PROGRESS STATUS: first_offer" in prompt


def test_prompt_does_not_call_empty_history_a_first_offer():
    context = make_context()
    context.offer_progress = BudgetOfferProgress(
        offer_count=0,
        invalid_offer_count=0,
        progress_status="no_offers",
    )

    prompt = make_agent()._user(context, None)

    assert "PREVIOUS OFFER: none (no valid offer found in the supplied history)" in prompt
    assert "PROGRESS STATUS: no_offers" in prompt
    assert "this is the first valid offer" not in prompt


def test_prompt_reports_repeated_offer_only_from_analyzer_flag():
    context = make_context()
    context.offer_progress = BudgetOfferProgress(
        offer_count=3,
        invalid_offer_count=0,
        previous_offer={"development": 60, "operations": 40},
        previous_offer_owner_id="finance",
        previous_offer_owner="Finance Lead",
        latest_offer={"development": 50, "operations": 50},
        latest_offer_owner_id="project-manager",
        latest_offer_owner="Project Manager",
        repeated_offer=True,
        progress_status="repeated",
    )

    prompt = make_agent()._user(context, None)

    assert "REPEATED EARLIER PROPOSAL: True" in prompt
    assert "PROGRESS STATUS: repeated" in prompt
    system = make_agent()._system()
    assert (
        "If the analyzer reports a repeated offer, do not repeat it without a "
        "context-supported reason" in system
    )


@pytest.mark.parametrize(
    ("agent_id", "name", "role", "role_instruction", "other_instruction"),
    [
        (
            "project-manager",
            "Project Manager",
            "Project owner",
            "balance competing department needs",
            "evaluate whether requests are justified",
        ),
        (
            "finance-lead",
            "Finance Lead",
            "Budget holder",
            "evaluate whether requests are justified",
            "balance competing department needs",
        ),
        (
            "department-head",
            "Department Head",
            "Largest cost stakeholder",
            "Justify the department's requirements",
            "Protect the total budget, evaluate whether requests are justified",
        ),
    ],
)
def test_system_prompt_uses_active_role_specific_guidance(
    agent_id, name, role, role_instruction, other_instruction
):
    prompt = make_agent(agent_id=agent_id, name=name, role=role)._system()

    assert role_instruction in prompt
    assert other_instruction not in prompt
    assert "Your goals: fund essential work; protect contingency" in prompt
    assert "Your constraints: stay within the total" in prompt


def test_prompt_does_not_invent_missing_category_limits():
    context = make_context()
    context.categories = [CategoryRule(name="development")]
    agent = make_agent()

    system = agent._system()
    user = agent._user(context, None)
    categories = user.split("AVAILABLE CATEGORIES:\n", 1)[1].split("\n\n", 1)[0]

    assert "- development: minimum 0" in categories
    assert "maximum" not in categories
    assert "Do not invent category minimums or maximums" in system
    assert "If a useful numerical limit is missing" in system
    assert (
        "Do not claim a category-limit violation unless that limit is explicitly "
        "provided"
    ) in system


def test_reasoning_generation_receives_offer_progress(monkeypatch):
    import app.orchestrator.budget_agent as budget_agent_module

    context = make_context()
    context.offer_progress = BudgetOfferProgress(
        offer_count=2,
        invalid_offer_count=0,
        previous_offer={"development": 40, "operations": 60},
        previous_offer_owner_id="project-manager",
        previous_offer_owner="Project Manager",
        latest_offer={"development": 50, "operations": 50},
        latest_offer_owner_id="finance",
        latest_offer_owner="Finance Lead",
        changed_fields={
            "development": {"previous": 40, "current": 50},
            "operations": {"previous": 60, "current": 50},
        },
        progress_status="changed",
    )
    captured = {}

    async def fake_structured_call(response_model, system, user, **kwargs):
        captured["system"] = system
        captured["user"] = user
        return AgentTurn(
            action="offer",
            message="Here is a balanced allocation.",
            reasoning="The allocation reflects the stated requirements.",
            stance="flexible",
            offer={"development": 50, "operations": 50},
        )

    monkeypatch.setattr(budget_agent_module, "structured_call", fake_structured_call)
    result = asyncio.run(make_agent().take_turn(context))

    assert result.action == "offer"
    assert "ACTIVE AGENT: Finance Lead (ID: finance" in captured["user"]
    assert "PREVIOUS OFFER:" in captured["user"]
    assert "LATEST OFFER:" in captured["user"]
    assert "CHANGED FIELDS:" in captured["user"]
    assert "UNCHANGED FIELDS:" in captured["user"]
    assert "not automatically a concession" in captured["user"]


def test_evaluation_prompt_uses_same_role_and_progress_guidance(monkeypatch):
    import app.orchestrator.budget_agent as budget_agent_module

    context = make_context()
    context.offer_progress = BudgetOfferProgress(
        offer_count=2,
        invalid_offer_count=0,
        previous_offer={"development": 50, "operations": 50},
        previous_offer_owner_id="project-manager",
        previous_offer_owner="Project Manager",
        latest_offer={"development": 60, "operations": 40},
        latest_offer_owner_id="finance",
        latest_offer_owner="Finance Lead",
        changed_fields={
            "development": {"previous": 50, "current": 60},
            "operations": {"previous": 50, "current": 40},
        },
        progress_status="changed",
    )
    captured = {}

    async def fake_structured_call(response_model, system, user, **kwargs):
        captured["system"] = system
        captured["user"] = user
        return OfferEvaluation(
            decision="counter",
            satisfaction=65,
            reasoning="The category shift needs justification.",
        )

    monkeypatch.setattr(budget_agent_module, "structured_call", fake_structured_call)
    result = asyncio.run(make_agent().evaluate(context))

    assert result.decision == "counter"
    assert "evaluate whether requests are justified" in captured["system"]
    assert "Do not invent category minimums or maximums" in captured["system"]
    assert "changed and unchanged categories" in captured["system"]
    assert "repeated flag is true" in captured["system"]
    assert "LATEST OFFER:" in captured["user"]
    assert "CHANGED FIELDS:" in captured["user"]
    assert "UNCHANGED FIELDS:" in captured["user"]


@pytest.mark.parametrize(
    ("satisfaction", "expected_decision"),
    [(39, "counter"), (40, "accept")],
)
def test_existing_acceptance_threshold_is_unchanged(
    monkeypatch, satisfaction, expected_decision
):
    import app.orchestrator.budget_agent as budget_agent_module

    async def fake_structured_call(*args, **kwargs):
        return OfferEvaluation(
            decision="accept",
            satisfaction=satisfaction,
            reasoning="The proposal meets the current requirements.",
        )

    monkeypatch.setattr(budget_agent_module, "structured_call", fake_structured_call)
    result = asyncio.run(make_agent().evaluate(make_context()))

    assert result.decision == expected_decision


def test_existing_required_action_validation_is_unchanged():
    agent = make_agent()
    turn = AgentTurn(
        action="counter",
        message="Please revise the allocation.",
        reasoning="The allocation does not meet the stated goals.",
        stance="firm",
        offer={"development": 50, "operations": 50},
    )

    _, errors = agent._check(turn, make_context(), required_action="accept")

    assert errors == ["Action must be 'accept', not 'counter'."]


@pytest.mark.parametrize("amount", [float("nan"), float("inf"), float("-inf")])
def test_agent_turn_rejects_non_finite_allocation_values(amount):
    with pytest.raises(ValueError):
        AgentTurn(
            action="offer",
            message="Here is an allocation.",
            reasoning="It fits the requirements.",
            stance="flexible",
            offer={"development": amount},
        )


def test_agent_turn_rejects_unexpected_response_fields():
    with pytest.raises(ValueError):
        AgentTurn.model_validate({
            "action": "offer",
            "message": "Here is an allocation.",
            "reasoning": "It fits the requirements.",
            "stance": "flexible",
            "offer": {"development": 100},
            "unexpected": "field",
        })
