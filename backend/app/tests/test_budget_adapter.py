"""Adapter tests. The scenario service is faked so these tests do not depend on scenario data."""
from copy import deepcopy

import pytest

from app.integrations import budget_adapter
from app.integrations.budget_adapter import context_to_budget, is_budget_scenario, required_action_of
from app.orchestrator.history_manager import HistoryManager
from app.orchestrator.budget_agent import BudgetAgent
from app.schemas.budget import AgentTurn, OfferEvaluation

SCENARIO = {"id": "project-budget", "offer_fields": [{"key": "dev"}, {"key": "ops"}]}

CTX = {
    "scenario_id": "project-budget",
    "parameters": {"total_budget": 1000, "project_requirements": "Build and launch a small web app."},
    "agent": {"id": "finance", "name": "Finance Lead", "role": "Budget holder",
              "goals": ["Stay in budget"], "constraints": [], "personality": "risk-averse"},
    "current_round": 2, "max_rounds": 8,
    "history": [{"round": 1, "agent_id": "pm", "agent_name": "PM", "action": "offer",
                 "message": "Opening", "offer": {"dev": 700, "ops": 300}}],
    "current_offer": {"dev": 700, "ops": 300},
}


@pytest.fixture(autouse=True)
def fake_scenario(monkeypatch):
    monkeypatch.setattr(budget_adapter, "get_scenario_by_id", lambda sid: SCENARIO)


def test_maps_context():
    bctx, agent = context_to_budget(CTX)
    assert bctx.total_budget == 1000
    assert [c.name for c in bctx.categories] == ["dev", "ops"]
    assert bctx.last_offer == {"dev": 700.0, "ops": 300.0}
    assert bctx.round == 2 and bctx.max_rounds == 8
    assert bctx.history[0].agent_name == "PM"
    assert agent.name == "Finance Lead" and agent.personality == "risk-averse"


def test_budget_debug_logs_safe_metadata_without_private_context(monkeypatch, caplog):
    sentinel = "PRIVATE_CATEGORY_LIMIT_SENTINEL_734921"
    context = {
        **CTX,
        "negotiation_id": "budget-session-123",
        "strategy": {
            "project_budget": {
                "category_limits": {"dev": {"min": sentinel, "max": 800}},
            }
        },
    }
    monkeypatch.setenv("BUDGET_DEBUG_CONTEXT", "1")
    caplog.set_level("INFO", logger="app.integrations.budget_adapter")

    budget_adapter._debug(context)

    assert "event=project_budget_context_debug" in caplog.text
    assert "scenario_id=project-budget" in caplog.text
    assert "agent_id=finance" in caplog.text
    assert "negotiation_id=budget-session-123" in caplog.text
    assert sentinel not in caplog.text


def test_budget_context_receives_effective_limits_for_active_agent_only():
    active_agent = {
        **CTX["agent"],
        "strategy": {
            "project_budget": {
                "enabled": True,
                "category_limits": {"dev": {"min": 300, "max": 800}},
            }
        },
    }
    context = {
        **CTX,
        "agent": active_agent,
        "agents": [
            {
                "id": "project-manager",
                "strategy": {
                    "project_budget": {
                        "enabled": True,
                        "category_limits": {"dev": {"min": 400, "max": 700}},
                    }
                },
            }
        ],
        "offer_fields": [
            {"key": "dev", "type": "number"},
            {"key": "ops", "type": "number"},
        ],
        "parameters": {
            **CTX["parameters"],
            "category_limits": {"dev": {"min": 100, "max": 950}},
        },
        "strategy": {
            "project_budget": {
                "category_limits": {"dev": {"min": 200, "max": 900}},
            }
        },
    }

    budget_context, agent = context_to_budget(context)
    dev = next(category for category in budget_context.categories if category.name == "dev")
    prompt = agent._user(budget_context, None)

    assert (dev.min_amount, dev.max_amount) == (300, 800)
    assert "dev: minimum 300.0, maximum 800.0" in prompt
    assert "maximum 700.0" not in prompt


def test_budget_context_does_not_coerce_numeric_strings_in_offers():
    context = {
        **CTX,
        "current_offer": {"dev": "700", "ops": 300},
        "history": [
            {
                **CTX["history"][0],
                "offer": {"dev": "700", "ops": 300},
            }
        ],
    }

    budget_context, _ = context_to_budget(context)

    assert budget_context.last_offer is None
    assert budget_context.history[0].offer is None


def test_maps_orchestrator_history_and_counteroffer_without_mutating_context():
    history = []
    manager = HistoryManager()
    manager.add_event(
        {"current_round": 2, "history": history},
        agent="Project Manager",
        agent_id="pm",
        action="offer",
        offer={"dev": 700, "ops": 300},
        message="Initial offer",
        reasoning="private reasoning must not reach the prompt",
    )
    manager.add_event(
        {"current_round": 3, "history": history},
        agent="Finance Lead",
        agent_id="finance",
        action="counteroffer",
        offer={"dev": 650, "ops": 350},
        message="Counteroffer",
        reasoning="another private rationale",
    )
    context = {**CTX, "history": history}
    original_history = deepcopy(context["history"])

    budget_context, agent = context_to_budget(context)

    assert [
        (item.agent_id, item.agent_name, item.round, item.action, item.message)
        for item in budget_context.history
    ] == [
        ("pm", "Project Manager", 2, "offer", "Initial offer"),
        ("finance", "Finance Lead", 3, "counter", "Counteroffer"),
    ]
    assert budget_context.history[1].offer == {"dev": 650, "ops": 350}
    assert budget_context.offer_progress.offer_count == 2
    assert budget_context.offer_progress.latest_offer == {"dev": 650, "ops": 350}
    assert budget_context.offer_progress.latest_offer_owner_id == "finance"
    assert budget_context.offer_progress.previous_offer_owner == "Project Manager"
    assert {
        field: change.model_dump()
        for field, change in budget_context.offer_progress.changed_fields.items()
    } == {
        "dev": {"previous": 700, "current": 650},
        "ops": {"previous": 300, "current": 350},
    }
    assert budget_context.offer_progress.progress_status == "changed"
    prompt = agent._user(budget_context, None)
    assert "private reasoning" not in prompt
    assert "private rationale" not in prompt
    assert context["history"] == original_history


def test_maps_agent_name_fallback_for_older_history_rows():
    budget_context, _ = context_to_budget(CTX)
    assert budget_context.history[0].agent_name == "PM"


def test_budget_model_and_fallback_are_scenario_specific(monkeypatch):
    monkeypatch.setenv("LLM_MODEL_PROJECT_BUDGET", "gemini/gemini-3.8-flash")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_PROJECT_BUDGET", "gemini/gemini-3.5-flash-lite")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "ollama_chat/unrelated")
    _, agent = context_to_budget(CTX)
    assert agent.model == "gemini/gemini-3.8-flash"
    assert agent.fallback_models == ["gemini/gemini-3.5-flash-lite"]


def test_missing_total_budget_is_a_clear_error():
    with pytest.raises(ValueError, match="total_budget"):
        context_to_budget({**CTX, "parameters": {"project_requirements": "Build something useful."}})


def test_boolean_total_budget_is_rejected():
    with pytest.raises(ValueError):
        context_to_budget({**CTX, "parameters": {"total_budget": True, "project_requirements": "x"}})


def test_missing_requirements_is_a_clear_error():
    with pytest.raises(ValueError, match="project_requirements"):
        context_to_budget({**CTX, "parameters": {"total_budget": 1000}})


def test_unknown_scenario_raises(monkeypatch):
    monkeypatch.setattr(budget_adapter, "get_scenario_by_id", lambda sid: None)
    with pytest.raises(ValueError):
        context_to_budget(CTX)


def test_scenario_without_offer_fields_raises(monkeypatch):
    monkeypatch.setattr(budget_adapter, "get_scenario_by_id", lambda sid: {"offer_fields": []})
    with pytest.raises(ValueError):
        context_to_budget(CTX)


def test_malformed_history_rows_are_skipped():
    bad = {"round": 1, "agent_id": "x", "agent_name": "X", "action": "not-an-action", "message": "?"}
    bctx, _ = context_to_budget({**CTX, "history": [bad, CTX["history"][0]]})
    assert len(bctx.history) == 1
    assert bctx.offer_progress.offer_count == 1


def test_missing_or_non_iterable_history_has_empty_offer_progress():
    missing, _ = context_to_budget({**CTX, "history": None})
    malformed, _ = context_to_budget({**CTX, "history": 42})

    assert missing.offer_progress.progress_status == "no_offers"
    assert malformed.offer_progress.progress_status == "no_offers"


def test_reasoning_and_evaluation_receive_the_same_offer_progress(monkeypatch):
    history = []
    manager = HistoryManager()
    manager.add_event(
        {"current_round": 1, "history": history},
        agent="Project Manager",
        agent_id="pm",
        action="offer",
        offer={"dev": 700, "ops": 300},
        message="Initial offer",
    )
    manager.add_event(
        {"current_round": 2, "history": history},
        agent="Finance Lead",
        agent_id="finance",
        action="counteroffer",
        offer={"dev": 650, "ops": 350},
        message="Counteroffer",
    )
    context = {
        **CTX,
        "history": history,
        "current_offer": {"dev": 650, "ops": 350},
    }
    received = []

    async def take_turn(self, budget_context, required_action=None):
        received.append(budget_context.offer_progress.model_dump())
        return AgentTurn(
            action="offer",
            message="Updated proposal",
            reasoning="Keep allocations balanced.",
            stance="flexible",
            offer={"dev": 600, "ops": 400},
        )

    async def evaluate(self, budget_context):
        received.append(budget_context.offer_progress.model_dump())
        return OfferEvaluation(
            decision="counter",
            reasoning="The allocation needs adjustment.",
            satisfaction=60,
        )

    monkeypatch.setattr(BudgetAgent, "take_turn", take_turn)
    monkeypatch.setattr(BudgetAgent, "evaluate", evaluate)

    import asyncio

    asyncio.run(budget_adapter.generate_turn_async(context))
    asyncio.run(budget_adapter.evaluate_offer_async(context))

    assert received[0] == received[1]
    assert received[0]["latest_offer_owner_id"] == "finance"
    assert received[0]["progress_status"] == "changed"


def test_required_action_mapping():
    assert required_action_of({"offer_evaluation": {"decision": "counteroffer"}}) == "counter"
    assert required_action_of({"evaluation": {"decision": "accept"}}) == "accept"
    assert required_action_of({}) is None


def test_scenario_detection():
    assert is_budget_scenario(CTX) and not is_budget_scenario({"scenario_id": "job-offer"})
