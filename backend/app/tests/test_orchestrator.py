import pytest

from app.orchestrator.agent import AgentTurnError, OrchestratorAgent


def test_orchestrator_records_action_and_rejects_duplicate_client_id():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "test", "practice",
        [{"id": "human", "name": "Human", "type": "human"}, {"id": "ai", "name": "AI"}],
        offer_fields=[{"key": "amount", "type": "number"}],
        processed_client_actions=[],
    )
    sid = state["negotiation_id"]
    result = orchestrator.record_action(
        sid, agent_id="human", action="offer", offer={"amount": 2}, client_action_id="unique-1"
    )
    assert result["event"]["client_action_id"] == "unique-1"
    with pytest.raises(AgentTurnError, match="Duplicate"):
        orchestrator.record_action(
            sid, agent_id="ai", action="offer", offer={"amount": 3}, client_action_id="unique-1"
        )
    assert len(orchestrator.get_history(sid)) == 1


def test_orchestrator_requires_complete_offer_and_preserves_round_limit():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "test", "sim", [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
        max_rounds=1, offer_fields=[{"key": "amount", "type": "number"}, {"key": "units", "type": "number"}],
    )
    sid = state["negotiation_id"]
    with pytest.raises(AgentTurnError, match="Missing offer fields"):
        orchestrator.record_action(sid, agent_id="a", action="offer", offer={"amount": 1})
    orchestrator.record_action(sid, agent_id="a", action="offer", offer={"amount": 1, "units": 2})
    result = orchestrator.record_action(sid, agent_id="b", action="counter", offer={"amount": 2, "units": 2})
    assert result["state"]["status"] == "deadlock"
