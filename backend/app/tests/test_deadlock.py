"""Detector tests. They mimic the orchestrator: events are appended with the real shape
(round, agent_id, action 'offer'/'counteroffer', offer, timestamp) and the manager is called once per closed round."""
from app.orchestrator.deadlock import (
    DeadlockConfig, DeadlockManager, compromise_offer, deadlock_context, relative_distance)

CFG = DeadlockConfig(stall_rounds=3, min_closure_pct=5.0, mediation_grace_rounds=2, max_mediations=1)

class Sim:
    def __init__(self, max_rounds=10, config=CFG, agents=("buyer", "vendor"), **state):
        self.manager = DeadlockManager(config)
        self.state = {"status": "active", "max_rounds": max_rounds, "current_round": 1, "history": [], **state}
        self.agents, self.clock = agents, 0

    def close_round(self, *offers):
        """offers: one dict per agent, in agent order. Returns the notices produced."""
        rnd = self.state["current_round"]
        event = None
        for index, (agent, offer) in enumerate(zip(self.agents, offers)):
            self.clock += 1
            event = {"round": rnd, "agent_id": agent, "action": "offer" if index == 0 else "counteroffer",
                     "offer": offer, "timestamp": f"t{self.clock}"}
            self.state["history"].append(event)
        self.state["current_round"] += 1
        return self.manager.on_round_closed(self.state, rnd, event)

    def prices(self, buyer, vendor):
        return self.close_round({"price": buyer}, {"price": vendor})


def stages(notices):
    return [n["stage"] for n in notices]


def test_converging_negotiation_has_no_notices():
    sim = Sim()
    out = [sim.prices(b, v) for b, v in [(90, 110), (94, 106), (97, 103), (99, 101)]]
    assert out == [[], [], [], []] and sim.state["status"] == "active"


def test_counteroffer_actions_are_read():
    sim = Sim()
    sim.prices(90, 110)
    assert sim.state["history"][1]["action"] == "counteroffer"
    sim.prices(95, 105)
    assert sim.state["deadlock"]["gap_pct"] is not None


def test_warning_then_mediation_with_midpoint():
    sim = Sim()
    notices = [sim.prices(b, v) for b, v in [(90, 110), (95, 105), (95, 105), (95, 105), (95, 105)]]
    assert stages(notices[3]) == ["warning"] and stages(notices[4]) == ["deadlock"]
    assert notices[4][0]["suggested_offer"] == {"price": 100.0}
    assert sim.state["status"] == "active"


def test_notice_carries_the_triggering_event_timestamp():
    sim = Sim()
    for b, v in [(90, 110), (95, 105), (95, 105)]:
        sim.prices(b, v)
    n = sim.prices(95, 105)[0]
    assert n["event_timestamp"] == sim.state["history"][-1]["timestamp"]


def test_each_stage_is_announced_once():
    sim = Sim()
    for b, v in [(90, 110), (95, 105), (95, 105), (95, 105), (95, 105)]:
        sim.prices(b, v)
    assert sim.prices(95, 105) == []        # still waiting for the agents: no repeat notice


def test_moving_apart_is_not_progress():
    sim = Sim()
    out = [sim.prices(b, v) for b, v in [(90, 110), (85, 115), (80, 120), (75, 125), (70, 130)]]
    assert stages(out[2]) == ["warning"] and stages(out[3]) == ["deadlock"]


def test_nearly_agreed_offers_never_deadlock():
    sim = Sim()
    assert all(sim.prices(99.8, 100) == [] for _ in range(6))


def test_progress_after_mediation_resolves():
    sim = Sim()
    for b, v in [(90, 110), (95, 105), (95, 105), (95, 105), (95, 105)]:
        sim.prices(b, v)
    out = sim.prices(98, 102)
    assert stages(out) == ["resolved"] and sim.state["deadlock"]["mediation_round"] is None
    assert sim.state["status"] == "active"


def test_ignoring_the_mediator_ends_the_negotiation():
    sim = Sim()
    for b, v in [(90, 110), (95, 105), (95, 105), (95, 105), (95, 105)]:
        sim.prices(b, v)
    assert sim.prices(95, 105) == [] and sim.state["status"] == "active"
    assert sim.prices(95, 105) == []        # the ending is announced by the websocket's terminal events
    assert sim.state["status"] == "deadlock"
    assert "mediator's suggestion was not taken up" in sim.state["termination_reason"]


def test_second_stall_after_mediation_ends_without_another_attempt():
    sim = Sim(max_rounds=20)
    for b, v in [(90, 110), (95, 105), (95, 105), (95, 105), (95, 105), (98, 102), (98, 102), (98, 102), (98, 102)]:
        sim.prices(b, v)
    assert sim.state["status"] == "deadlock" and "no mediation attempts remain" in sim.state["termination_reason"]


def test_stall_limit_scales_for_short_negotiations():
    assert CFG.stall_limit(10) == 3 and CFG.stall_limit(6) == 3 and CFG.stall_limit(4) == 2 and CFG.stall_limit(2) == 2


def test_disabled_and_per_session_override():
    off = Sim(config=DeadlockConfig(enabled=False))
    for b, v in [(90, 110)] + [(95, 105)] * 6:
        assert off.prices(b, v) == []
    fast = Sim(deadlock_config={"stall_rounds": 2, "mediation_grace_rounds": 1}, max_rounds=10)
    out = [fast.prices(b, v) for b, v in [(90, 110), (95, 105), (95, 105), (95, 105)]]
    assert any("deadlock" in stages(n) for n in out)


def test_finished_negotiation_is_left_alone():
    sim = Sim()
    sim.state["status"] = "agreement"
    assert sim.prices(90, 110) == [] and "deadlock" not in sim.state


def test_text_terms_and_decisions_are_ignored():
    sim = Sim()
    sim.state["history"] += [
        {"round": 1, "agent_id": "buyer", "action": "offer", "offer": {"note": "hello"}, "timestamp": "x"},
        {"round": 1, "agent_id": "vendor", "action": "accept", "offer": None, "timestamp": "y"}, "junk", None]
    assert sim.manager.on_round_closed(sim.state, 1) == []


def test_three_agents_budget_split_suggestion_keeps_the_total():
    sim = Sim(agents=("pm", "fin", "dept"))
    out = [sim.close_round({"dev": 600, "ops": 400}, {"dev": 400, "ops": 600}, {"dev": 700, "ops": 300})
           for _ in range(4)]
    assert stages(out[3]) == ["deadlock"] and sum(out[3][0]["suggested_offer"].values()) == 1000


def test_agent_context_only_while_warning_or_mediating():
    sim = Sim()
    assert deadlock_context(sim.state) is None
    for b, v in [(90, 110), (95, 105), (95, 105), (95, 105), (95, 105)]:
        sim.prices(b, v)
    ctx = deadlock_context(sim.state)
    assert ctx["stage"] == "deadlock" and ctx["mediator_suggestion"] == {"price": 100.0}
    sim.prices(98, 102)
    assert deadlock_context(sim.state) is None


def test_helpers():
    assert relative_distance({"p": 90}, {"p": 100}) == 10.0
    assert relative_distance({"a": 1}, {"b": 1}) is None
    assert compromise_offer({"x": {"p": 90}}) is None