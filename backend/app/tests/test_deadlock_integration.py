"""Runs the real OrchestratorAgent: deadlock detection must work through record_action."""
from app.orchestrator.agent import OrchestratorAgent

AGENTS = [{"id": "buyer", "name": "Buyer"}, {"id": "vendor", "name": "Vendor"}]


def start(max_rounds=10):
    orchestrator = OrchestratorAgent()
    return orchestrator, orchestrator.start_negotiation("test", "simulation", AGENTS, max_rounds=max_rounds)["negotiation_id"]


def play(orchestrator, negotiation_id, rounds):
    result = None
    for buyer, vendor in rounds:
        orchestrator.record_action(negotiation_id, agent_id="buyer", action="offer", offer={"price": buyer})
        result = orchestrator.record_action(negotiation_id, agent_id="vendor", action="counter", offer={"price": vendor})
        if result["state"]["status"] != "active":
            break
    return result


def test_stalled_negotiation_gets_mediation_then_ends_before_the_round_limit():
    orchestrator, nid = start(max_rounds=10)
    result = play(orchestrator, nid, [(90, 110), (95, 105)] + [(95, 105)] * 5)
    state = result["state"]
    assert state["status"] == "deadlock" and "Deadlock" in state["termination_reason"]
    assert state["current_round"] < state["max_rounds"]                 # ended early, not by the round limit
    assert [n["stage"] for n in state["deadlock"]["notices"]] == ["warning", "deadlock"]
    assert state["deadlock"]["notices"][1]["suggested_offer"] == {"price": 100.0}


def test_converging_negotiation_is_not_interrupted_and_can_be_accepted():
    orchestrator, nid = start()
    play(orchestrator, nid, [(90, 110), (95, 105), (99, 101)])
    result = orchestrator.record_action(nid, agent_id="buyer", action="accept")
    assert result["state"]["status"] == "agreement"
    assert result["state"].get("deadlock", {}).get("notices", []) == []


def test_round_limit_behaviour_is_unchanged():
    orchestrator, nid = start(max_rounds=2)
    state = play(orchestrator, nid, [(90, 110), (90, 110)])["state"]
    assert state["status"] == "deadlock" and state["termination_reason"] == "Maximum rounds reached without agreement"