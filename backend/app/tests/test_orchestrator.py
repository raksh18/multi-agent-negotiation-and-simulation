from concurrent.futures import ThreadPoolExecutor
from threading import Event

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
    assert state["action_revision"] == 0
    result = orchestrator.record_action(
        sid, agent_id="human", action="offer", offer={"amount": 2}, client_action_id="unique-1"
    )
    assert result["state"]["action_revision"] == 1
    assert result["event"]["client_action_id"] == "unique-1"
    with pytest.raises(AgentTurnError, match="Duplicate"):
        orchestrator.record_action(
            sid, agent_id="ai", action="offer", offer={"amount": 3}, client_action_id="unique-1"
        )
    assert len(orchestrator.get_history(sid)) == 1
    assert orchestrator.get_negotiation(sid)["action_revision"] == 1


def test_orchestrator_requires_complete_offer_and_preserves_round_limit():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "test", "sim", [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
        max_rounds=1, offer_fields=[{"key": "amount", "type": "number"}, {"key": "units", "type": "number"}],
    )
    sid = state["negotiation_id"]
    with pytest.raises(AgentTurnError, match="Missing offer fields"):
        orchestrator.record_action(sid, agent_id="a", action="offer", offer={"amount": 1})
    assert orchestrator.get_negotiation(sid)["action_revision"] == 0
    orchestrator.record_action(sid, agent_id="a", action="offer", offer={"amount": 1, "units": 2})
    result = orchestrator.record_action(sid, agent_id="b", action="counter", offer={"amount": 2, "units": 2})
    assert result["state"]["status"] == "deadlock"
    assert orchestrator.get_negotiation(sid)["action_revision"] == 2


def test_job_offer_accept_is_rejected_below_configured_candidate_reservation():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "Job Offer",
        "simulation",
        [
            {"id": "employer", "name": "Employer"},
            {"id": "candidate", "name": "Candidate"},
        ],
        scenario_id="job-offer",
        parameters={"candidate_minimum_salary": 100000},
    )
    sid = state["negotiation_id"]
    offer = {
        "base_salary": 90000,
        "bonus_percent": 10,
        "joining_bonus": 1000,
        "remote_days": 2,
        "vacation_days": 20,
    }
    orchestrator.record_action(sid, agent_id="employer", action="offer", offer=offer)
    with pytest.raises(AgentTurnError, match="candidate minimum"):
        orchestrator.record_action(sid, agent_id="candidate", action="accept")
    assert orchestrator.get_negotiation(sid)["status"] == "active"
    assert orchestrator.get_negotiation(sid)["action_revision"] == 1


def test_rejected_acceptance_does_not_mutate_uninitialized_action_state():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "Job Offer",
        "practice",
        [
            {"id": "employer", "name": "Employer", "type": "ai"},
            {"id": "candidate", "name": "Candidate", "type": "human"},
        ],
        scenario_id="job-offer",
        parameters={"candidate_minimum_salary": 100000},
    )
    sid = state["negotiation_id"]
    state["current_turn"] = 1
    state["current_offer"] = {
        "base_salary": 90000,
        "bonus_percent": 10,
        "joining_bonus": 1000,
        "remote_days": 2,
        "vacation_days": 20,
    }
    state["current_offer_agent_id"] = "employer"
    before = orchestrator.get_negotiation(sid)
    assert "processed_client_actions" not in before

    with pytest.raises(AgentTurnError, match="candidate minimum"):
        orchestrator.record_action(sid, agent_id="candidate", action="accept")

    assert orchestrator.get_negotiation(sid) == before


@pytest.mark.parametrize(
    ("scenario_id", "strategy", "initial_offer", "counter_offer", "accepting_agent", "message"),
    [
        (
            "job-offer",
            {"job_offer": {"enabled": True, "candidate_minimum_salary": 100000}},
            {"base_salary": 90000, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
            None,
            "candidate",
            "candidate minimum",
        ),
        (
            "job-offer",
            {"job_offer": {"enabled": True, "employer_maximum_salary": 110000}},
            {"base_salary": 90000, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
            {"base_salary": 120000, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
            "employer",
            "employer maximum",
        ),
        (
            "vendor-pricing",
            {"vendor_pricing": {"enabled": True, "vendor_minimum_unit_price": 80}},
            {"unit_price": 70, "quantity": 10, "delivery_days": 10, "payment_terms_days": 30, "warranty_months": 12},
            None,
            "vendor-1",
            "vendor minimum",
        ),
        (
            "vendor-pricing",
            {"vendor_pricing": {"enabled": True, "buyer_maximum_unit_price": 120}},
            {"unit_price": 100, "quantity": 10, "delivery_days": 10, "payment_terms_days": 30, "warranty_months": 12},
            {"unit_price": 130, "quantity": 10, "delivery_days": 10, "payment_terms_days": 30, "warranty_months": 12},
            "buyer",
            "buyer maximum",
        ),
    ],
)
def test_strategy_reservations_reject_acceptance_in_direct_orchestrator(
    scenario_id,
    strategy,
    initial_offer,
    counter_offer,
    accepting_agent,
    message,
):
    orchestrator = OrchestratorAgent()
    if scenario_id == "job-offer":
        agents = [
            {"id": "employer", "name": "Employer"},
            {"id": "candidate", "name": "Candidate"},
        ]
        parameters = {}
    else:
        agents = [
            {"id": "buyer", "name": "Buyer"},
            {"id": "vendor-1", "name": "Vendor"},
        ]
        parameters = {"quantity": 10}
    state = orchestrator.start_negotiation(
        scenario_id,
        "simulation",
        agents,
        scenario_id=scenario_id,
        parameters=parameters,
        offer_fields=(
            [
                {"key": "unit_price", "type": "number"},
                {"key": "quantity", "type": "number"},
                {"key": "delivery_days", "type": "number"},
                {"key": "payment_terms_days", "type": "number"},
                {"key": "warranty_months", "type": "number"},
            ]
            if scenario_id == "vendor-pricing"
            else None
        ),
        strategy=strategy,
    )
    sid = state["negotiation_id"]
    first_agent = "employer" if scenario_id == "job-offer" else "buyer"
    orchestrator.record_action(
        sid,
        agent_id=first_agent,
        action="offer",
        offer=initial_offer,
    )
    if counter_offer is not None:
        second_agent = "candidate" if scenario_id == "job-offer" else "vendor-1"
        orchestrator.record_action(
            sid,
            agent_id=second_agent,
            action="counter",
            offer=counter_offer,
        )

    before = orchestrator.get_negotiation(sid)
    with pytest.raises(AgentTurnError, match=message):
        orchestrator.record_action(
            sid,
            agent_id=accepting_agent,
            action="accept",
        )
    after = orchestrator.get_negotiation(sid)
    assert after["status"] == "active"
    assert after["action_revision"] == before["action_revision"]
    assert after["history"] == before["history"]


def test_job_offer_counteroffer_applies_configured_compensation_step():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "Job Offer",
        "simulation",
        [{"id": "employer", "name": "Employer"}, {"id": "candidate", "name": "Candidate"}],
        scenario_id="job-offer",
        strategy={
            "job_offer": {
                "enabled": True,
                "candidate_minimum_salary": 80000,
                "salary_step": 5000,
            }
        },
    )
    sid = state["negotiation_id"]
    complete = {
        "base_salary": 90000,
        "bonus_percent": 10,
        "joining_bonus": 1000,
        "remote_days": 2,
        "vacation_days": 20,
    }
    orchestrator.record_action(sid, agent_id="employer", action="offer", offer=complete)
    result = orchestrator.record_action(
        sid,
        agent_id="candidate",
        action="counter",
        offer={**complete, "base_salary": 100000},
    )
    assert result["event"]["offer"]["base_salary"] == 95000


def test_vendor_counteroffer_applies_configured_unit_price_step():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "Vendor Pricing",
        "simulation",
        [{"id": "buyer", "name": "Buyer"}, {"id": "vendor-1", "name": "Vendor"}],
        scenario_id="vendor-pricing",
        parameters={"quantity": 10},
        offer_fields=[
            {"key": "unit_price", "type": "number"},
            {"key": "quantity", "type": "number"},
            {"key": "delivery_days", "type": "number"},
            {"key": "payment_terms_days", "type": "number"},
            {"key": "warranty_months", "type": "number"},
        ],
        strategy={
            "vendor_pricing": {
                "enabled": True,
                "vendor_minimum_unit_price": 80,
                "buyer_maximum_unit_price": 120,
                "unit_price_step": 5,
            }
        },
    )
    sid = state["negotiation_id"]
    complete = {
        "unit_price": 110,
        "quantity": 10,
        "delivery_days": 10,
        "payment_terms_days": 30,
        "warranty_months": 12,
    }
    orchestrator.record_action(sid, agent_id="buyer", action="offer", offer=complete)
    result = orchestrator.record_action(
        sid,
        agent_id="vendor-1",
        action="counter",
        offer={**complete, "unit_price": 100},
    )
    assert result["event"]["offer"]["unit_price"] == 105


def test_budget_counteroffer_preserves_total_and_category_limits():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "Project Budget",
        "simulation",
        [{"id": "project-manager", "name": "Project Manager"}, {"id": "finance-lead", "name": "Finance"}],
        scenario_id="project-budget",
        parameters={"total_budget": 100},
        offer_fields=[
            {"key": "engineering", "type": "number"},
            {"key": "operations", "type": "number"},
        ],
        strategy={
            "project_budget": {
                "enabled": True,
                "allocation_step_rate": 0.5,
                "category_limits": {
                    "engineering": {"min": 40, "max": 70},
                    "operations": {"min": 20, "max": 70},
                },
            }
        },
    )
    sid = state["negotiation_id"]
    orchestrator.record_action(
        sid,
        agent_id="project-manager",
        action="offer",
        offer={"engineering": 60, "operations": 40},
    )
    result = orchestrator.record_action(
        sid,
        agent_id="finance-lead",
        action="counter",
        offer={"engineering": 40, "operations": 60},
    )
    assert sum(result["event"]["offer"].values()) == 100
    assert result["event"]["offer"]["engineering"] == 50
    assert result["event"]["offer"]["operations"] == 50


def test_project_budget_rejects_direct_orchestrator_action_outside_private_limit():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "Project Budget",
        "simulation",
        [{"id": "project-manager", "name": "Project Manager"}, {"id": "finance-lead", "name": "Finance"}],
        scenario_id="project-budget",
        parameters={"total_budget": 100},
        offer_fields=[
            {"key": "engineering", "type": "number"},
            {"key": "operations", "type": "number"},
        ],
        strategy={
            "project_budget": {
                "enabled": True,
                "category_limits": {
                    "engineering": {"min": 0, "max": 60},
                    "operations": {"min": 0, "max": 100},
                },
            }
        },
    )

    before = orchestrator.get_negotiation(state["negotiation_id"])
    with pytest.raises(ValueError):
        orchestrator.record_action(
            state["negotiation_id"],
            agent_id="project-manager",
            action="offer",
            offer={"engineering": 70, "operations": 30},
        )
    after = orchestrator.get_negotiation(state["negotiation_id"])
    assert after["history"] == before["history"]
    assert after["current_offer"] == before["current_offer"]
    assert after["status"] == before["status"]
    assert after["current_turn"] == before["current_turn"]
    assert after["action_revision"] == before["action_revision"]


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        (
            {
                "engineering": {"min": 60, "max": 80},
                "operations": {"min": 50, "max": 80},
            },
            "minimums exceed",
        ),
        (
            {
                "engineering": {"min": 0, "max": 40},
                "operations": {"min": 0, "max": 50},
            },
            "maximums cannot cover",
        ),
    ],
)
def test_project_budget_impossible_limits_fail_before_session_creation(limits, message):
    orchestrator = OrchestratorAgent()
    with pytest.raises(ValueError, match=message):
        orchestrator.start_negotiation(
            "Project Budget",
            "simulation",
            [{"id": "project-manager", "name": "Project Manager"}, {"id": "finance-lead", "name": "Finance"}],
            scenario_id="project-budget",
            parameters={"total_budget": 100},
            offer_fields=[
                {"key": "engineering", "type": "number"},
                {"key": "operations", "type": "number"},
            ],
            strategy={"project_budget": {"category_limits": limits}},
        )
    assert orchestrator.state_manager.negotiations == {}


def test_record_ai_action_commits_action_and_evaluation_together():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "test",
        "simulation",
        [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
    )
    sid = state["negotiation_id"]
    evaluation = {
        "agents": {"a": {"satisfaction": 75, "concessions_made": 1}},
        "concession_timeline": [],
    }

    result = orchestrator.record_ai_action(
        sid,
        agent_id="a",
        action="offer",
        offer={"price": 100},
        evaluation=evaluation,
        expected_action_revision=state["action_revision"],
    )

    assert result["event"]["action"] == "offer"
    assert len(result["state"]["history"]) == 1
    assert result["state"]["evaluation"] == evaluation
    assert result["state"]["action_revision"] == 1
    assert orchestrator.get_negotiation(sid)["evaluation"] == evaluation


def test_record_ai_action_without_evaluation_preserves_action_behavior():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "test",
        "simulation",
        [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
    )
    sid = state["negotiation_id"]

    result = orchestrator.record_ai_action(
        sid,
        agent_id="a",
        action="offer",
        offer={"price": 100},
        expected_action_revision=state["action_revision"],
    )

    assert result["event"]["action"] == "offer"
    assert result["state"].get("evaluation") is None
    assert len(orchestrator.get_history(sid)) == 1
    assert orchestrator.get_current_turn(sid)["id"] == "b"
    assert result["state"]["action_revision"] == 1


def test_record_ai_action_rejects_invalid_metrics_before_mutation():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "test",
        "simulation",
        [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
    )
    sid = state["negotiation_id"]
    before = orchestrator.get_negotiation(sid)

    with pytest.raises(ValueError, match="Evaluation metrics"):
        orchestrator.record_ai_action(
            sid,
            agent_id="a",
            action="offer",
            offer={"price": 100},
            evaluation=[],
            expected_action_revision=state["action_revision"],
        )

    assert orchestrator.get_negotiation(sid) == before


def test_record_ai_action_rolls_back_commit_failure_and_allows_retry(monkeypatch):
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "test",
        "simulation",
        [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
    )
    sid = state["negotiation_id"]
    before = orchestrator.get_negotiation(sid)
    evaluation = {
        "agents": {"a": {"satisfaction": 75, "concessions_made": 1}},
        "concession_timeline": [],
    }

    def fail_add_event(**kwargs):
        raise RuntimeError("simulated history commit failure")

    monkeypatch.setattr(orchestrator.history_manager, "add_event", fail_add_event)
    with pytest.raises(RuntimeError, match="simulated history commit failure"):
        orchestrator.record_ai_action(
            sid,
            agent_id="a",
            action="offer",
            offer={"price": 100},
            evaluation=evaluation,
            expected_action_revision=state["action_revision"],
        )

    assert orchestrator.get_negotiation(sid) == before
    monkeypatch.undo()

    result = orchestrator.record_ai_action(
        sid,
        agent_id="a",
        action="offer",
        offer={"price": 100},
        evaluation=evaluation,
        expected_action_revision=state["action_revision"],
    )

    assert result["state"]["evaluation"] == evaluation
    assert len(orchestrator.get_history(sid)) == 1
    assert orchestrator.get_current_turn(sid)["id"] == "b"
    assert orchestrator.get_negotiation(sid)["action_revision"] == 1


def test_ai_action_and_rest_action_are_serialized_with_evaluation():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation(
        "test",
        "simulation",
        [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
    )
    sid = state["negotiation_id"]
    evaluation = {
        "agents": {"a": {"satisfaction": 75, "concessions_made": 1}},
        "concession_timeline": [],
    }
    rest_started = Event()
    rest_future = []

    with ThreadPoolExecutor(max_workers=2) as executor:
        original_record = orchestrator._record_action_locked

        def start_rest_after_ai_action(state, **kwargs):
            result = original_record(state, **kwargs)
            if kwargs.get("agent_id") == "a":
                def rest_action():
                    rest_started.set()
                    return orchestrator.record_action(
                        sid,
                        agent_id="b",
                        action="accept",
                    )

                rest_future.append(executor.submit(rest_action))
                assert rest_started.wait(timeout=2)
            elif kwargs.get("agent_id") == "b":
                assert state["evaluation"] == evaluation
            return result

        orchestrator._record_action_locked = start_rest_after_ai_action
        ai_future = executor.submit(
            orchestrator.record_ai_action,
            sid,
            agent_id="a",
            action="offer",
            offer={"price": 100},
            evaluation=evaluation,
            expected_action_revision=state["action_revision"],
        )

        ai_future.result(timeout=5)
        assert rest_future[0].result(timeout=5)["event"]["action"] == "accept"

    final_state = orchestrator.get_negotiation(sid)
    assert [event["action"] for event in final_state["history"]] == [
        "offer",
        "accept",
    ]
    assert final_state["evaluation"] == evaluation
    assert final_state["status"] == "agreement"
    assert final_state["action_revision"] == 2
