from app.orchestrator.state_manager import StateManager


def test_create_negotiation_assigns_identity_and_process_local_state():
    manager = StateManager()
    state = manager.create_negotiation(
        "test-scenario",
        "sim",
        [{"id": "buyer", "name": "Buyer"}, {"id": "vendor", "name": "Vendor"}],
        max_rounds=4,
        scenario_id="test-scenario",
    )
    assert state["negotiation_id"]
    assert manager.get_negotiation(state["negotiation_id"]) is state
    assert state["status"] == "active"
    assert state["current_round"] == 1
    assert state["current_turn"] == 0


def test_snapshot_isolated_and_mutation_lock_is_session_specific():
    manager = StateManager()
    state = manager.create_negotiation("test", "sim", [{"id": "a"}, {"id": "b"}])
    snapshot = manager.snapshot(state["negotiation_id"])
    snapshot["agents"][0]["name"] = "Changed copy"
    assert manager.get_negotiation(state["negotiation_id"])["agents"][0].get("name") is None
    with manager.mutation_lock(state["negotiation_id"]):
        manager.get_negotiation(state["negotiation_id"])["current_round"] = 2
    assert manager.snapshot(state["negotiation_id"])["current_round"] == 2
