from datetime import datetime

from app.orchestrator.history_manager import HistoryManager


def test_add_event_records_utc_history_and_action_identity():
    manager = HistoryManager()
    state = {"current_round": 2, "history": []}
    event = manager.add_event(
        state,
        agent="Buyer",
        agent_id="buyer",
        action="offer",
        offer={"amount": 10},
        message="Proposal",
        client_action_id="action-1",
    )
    assert event is state["history"][0]
    assert event["client_action_id"] == "action-1"
    assert datetime.fromisoformat(event["timestamp"]).utcoffset().total_seconds() == 0


def test_recent_history_limits_and_clear():
    manager = HistoryManager()
    state = {"current_round": 1, "history": []}
    for index in range(4):
        state["current_round"] = index + 1
        manager.add_event(state, agent="A", agent_id="a", action="offer", message=str(index))
    assert [event["message"] for event in manager.get_recent_history(state, 2)] == ["2", "3"]
    assert manager.get_recent_history(state, 0) == []
    assert manager.clear_history(state) == []
