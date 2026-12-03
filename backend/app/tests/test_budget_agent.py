import asyncio

import pytest

from app.orchestrator.budget_agent import AgentTurnError, BudgetAgent
from app.schemas.budget import BudgetContext, CategoryRule, OfferEvaluation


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
