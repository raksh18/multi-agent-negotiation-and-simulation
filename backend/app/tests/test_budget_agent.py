import asyncio

import pytest

from app.orchestrator.budget_agent import AgentTurnError, BudgetAgent
from app.schemas.budget import (
    BudgetContext,
    BudgetOfferProgress,
    CategoryRule,
    OfferEvaluation,
)


def make_agent():
    return BudgetAgent(
        agent_id="finance",
        name="Finance Lead",
        role="Budget holder",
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

    assert "PREVIOUS OFFER: none (no prior offer; this is the first offer)" in prompt
    assert "PROGRESS STATUS: first_offer" in prompt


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
