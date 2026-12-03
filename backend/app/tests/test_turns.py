from app.orchestrator.turn_manager import TurnManager


def test_turn_manager_cycles_agents_and_advances_round():
    manager = TurnManager()
    state = {"status": "active", "agents": [
        {"id": "human", "type": "human"}, {"id": "ai", "type": "ai"},
    ], "current_turn": 0, "current_round": 1, "max_rounds": 2}
    assert manager.get_current_agent(state)["id"] == "human"
    assert manager.is_human_turn(state)
    manager.advance_turn(state)
    assert manager.get_current_agent(state)["id"] == "ai"
    manager.advance_turn(state)
    assert state["current_round"] == 2 and state["current_turn"] == 0


def test_turn_manager_ends_after_last_allowed_turn():
    manager = TurnManager()
    state = {"status": "active", "agents": [{"id": "a"}, {"id": "b"}],
             "current_turn": 1, "current_round": 1, "max_rounds": 1}
    manager.advance_turn(state)
    assert state["status"] == "deadlock"
    assert manager.get_current_agent(state) is None
