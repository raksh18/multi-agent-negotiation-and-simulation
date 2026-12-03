"""Adapter tests. The scenario service is faked so these tests do not depend on scenario data."""
import pytest

from app.integrations import budget_adapter
from app.integrations.budget_adapter import context_to_budget, is_budget_scenario, required_action_of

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
    assert agent.name == "Finance Lead" and agent.personality == "risk-averse"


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


def test_required_action_mapping():
    assert required_action_of({"offer_evaluation": {"decision": "counteroffer"}}) == "counter"
    assert required_action_of({"evaluation": {"decision": "accept"}}) == "accept"
    assert required_action_of({}) is None


def test_scenario_detection():
    assert is_budget_scenario(CTX) and not is_budget_scenario({"scenario_id": "job-offer"})
