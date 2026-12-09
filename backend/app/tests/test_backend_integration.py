import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.integrations.agents import configure_agents
from app.orchestrator.agent import AgentTurnError, OrchestratorAgent
from app.routers.websocket import _session_drivers, _validate_ai_turn
from app.services import negotiation_service
from main import app


@pytest.fixture(autouse=True)
def reset_runtime():
    negotiation_service.orchestrator = OrchestratorAgent()
    from app.routers import websocket
    websocket.orchestrator = negotiation_service.orchestrator
    _session_drivers.clear()
    configure_agents()
    yield
    configure_agents()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def start_body(mode="simulation", user_agent_id=None, max_rounds=3):
    return {
        "scenario_id": "vendor-pricing",
        "mode": mode,
        "user_agent_id": user_agent_id,
        "max_rounds": max_rounds,
        "parameters": {"product": "laptops", "quantity": 10},
        "agents": [
            {"id": "buyer", "name": "Buyer", "goals": ["Price"], "personality": "collaborative"},
            {"id": "vendor", "name": "Vendor", "goals": ["Margin"], "personality": "aggressive"},
        ],
    }


TEST_VENDOR_OFFER = {
    "unit_price": 100,
    "quantity": 10,
    "delivery_days": 10,
    "payment_terms_days": 30,
    "warranty_months": 12,
}


def create_session(client, **updates):
    body = start_body(**updates)
    response = client.post("/api/negotiations", json=body)
    assert response.status_code == 200, response.text
    return response.json()["session_id"]


def scenario_start_body(client, scenario_id, mode="simulation", user_agent_id=None):
    scenario = client.get(f"/api/scenarios/{scenario_id}").json()
    parameters = {
        definition["key"]: (
            500000 if definition["type"] == "number" else "Test context"
        )
        for definition in scenario["parameters"]
        if definition["required"]
    }
    return {
        "scenario_id": scenario_id,
        "mode": mode,
        "user_agent_id": user_agent_id,
        "max_rounds": scenario["default_max_rounds"],
        "parameters": parameters,
        "agents": [
            {
                "id": agent["id"],
                "name": agent["name"],
                "goals": agent["goals"],
                "personality": agent["personality"],
            }
            for agent in scenario["agents"]
        ],
    }


def valid_vendor_turn(action, offer, message):
    return {
        "action": action,
        "offer": offer,
        "message": message,
        "reasoning": "The action follows the negotiation context.",
        "stance": "neutral",
    }


def test_scenario_routes_and_missing_scenario(client):
    scenarios = client.get("/api/scenarios")
    assert scenarios.status_code == 200
    assert {scenario["id"] for scenario in scenarios.json()} == {"vendor-pricing", "job-offer", "project-budget"}
    assert client.get("/api/scenarios/vendor-pricing").json()["agents"][0]["id"] == "buyer"
    assert client.get("/api/scenarios/missing").status_code == 404
    budget_check = client.post("/api/budget/validate", json={
        "total_budget": 100,
        "offer": {"development": 60, "operations": 40},
    })
    assert budget_check.status_code == 200
    assert budget_check.json()["valid"] is True


@pytest.mark.parametrize("amount", [True, False])
def test_budget_validate_endpoint_rejects_boolean_amounts(client, amount):
    response = client.post("/api/budget/validate", json={
        "total_budget": 1,
        "offer": {"development": amount},
    })

    assert response.status_code == 422


def test_budget_validate_endpoint_accepts_integer_and_float_amounts(client):
    response = client.post("/api/budget/validate", json={
        "total_budget": 10.5,
        "offer": {"development": 5, "operations": 5.5},
    })

    assert response.status_code == 200
    assert response.json()["valid"] is True
    assert response.json()["total_allocated"] == 10.5


def test_create_session_roundtrips_frontend_session_and_transcript(client):
    session_id = create_session(client)
    session = client.get(f"/api/negotiations/{session_id}")
    assert session.status_code == 200
    assert session.json()["session_id"] == session_id
    assert session.json()["mode"] == "simulation"
    assert [agent["id"] for agent in session.json()["agents"]] == ["buyer", "vendor"]
    assert client.get(f"/api/negotiations/{session_id}/transcript").json() == []


@pytest.mark.parametrize("scenario_id", ["vendor-pricing", "job-offer", "project-budget"])
def test_all_scenarios_accept_their_declared_required_parameters(client, scenario_id):
    scenario = client.get(f"/api/scenarios/{scenario_id}").json()
    parameters = {}
    for definition in scenario["parameters"]:
        if definition["required"]:
            parameters[definition["key"]] = 500000 if definition["type"] == "number" else "Test context"
    agents = [
        {"id": agent["id"], "name": agent["name"], "goals": agent["goals"], "personality": agent["personality"]}
        for agent in scenario["agents"]
    ]
    response = client.post("/api/negotiations", json={
        "scenario_id": scenario_id, "mode": "simulation", "user_agent_id": None,
        "max_rounds": scenario["default_max_rounds"], "parameters": parameters, "agents": agents,
    })
    assert response.status_code == 200, response.text


def test_job_offer_creation_keeps_employer_first_for_normal_request(client):
    body = scenario_start_body(client, "job-offer")
    response = client.post("/api/negotiations", json=body)

    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]
    state = negotiation_service.orchestrator.get_negotiation(session_id)

    assert [agent["id"] for agent in state["agents"]] == ["employer", "candidate"]
    assert negotiation_service.orchestrator.get_current_turn(session_id)["id"] == "employer"


def test_job_offer_creation_canonicalizes_candidate_first_and_preserves_profiles(client):
    base_agents = {
        agent["id"]: agent
        for agent in client.get("/api/scenarios/job-offer").json()["agents"]
    }
    body = scenario_start_body(
        client,
        "job-offer",
        mode="practice",
        user_agent_id="candidate",
    )
    candidate = next(agent for agent in body["agents"] if agent["id"] == "candidate")
    candidate.update({
        "name": "Custom Candidate",
        "goals": ["Prioritize the supplied candidate goal"],
        "personality": "aggressive",
    })
    body["agents"].reverse()

    response = client.post("/api/negotiations", json=body)

    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]
    state = negotiation_service.orchestrator.get_negotiation(session_id)
    employer, stored_candidate = state["agents"]

    assert [agent["id"] for agent in state["agents"]] == ["employer", "candidate"]
    assert negotiation_service.orchestrator.get_current_turn(session_id)["id"] == "employer"
    assert employer["name"] == base_agents["employer"]["name"]
    assert employer["role"] == "Employer"
    assert employer["goals"] == base_agents["employer"]["goals"]
    assert employer["constraints"] == base_agents["employer"]["constraints"]
    assert employer["personality"] == base_agents["employer"]["personality"]
    assert stored_candidate["name"] == "Custom Candidate"
    assert stored_candidate["role"] == "Job candidate"
    assert stored_candidate["goals"] == ["Prioritize the supplied candidate goal"]
    assert stored_candidate["constraints"] == base_agents["candidate"]["constraints"]
    assert stored_candidate["personality"] == "aggressive"
    assert stored_candidate["type"] == "human"
    assert stored_candidate["is_human"] is True
    assert state["user_agent_id"] == "candidate"


@pytest.mark.parametrize("scenario_id", ["vendor-pricing", "project-budget"])
def test_other_scenarios_preserve_submitted_agent_order(client, scenario_id):
    body = scenario_start_body(client, scenario_id)
    body["agents"].reverse()
    requested_order = [agent["id"] for agent in body["agents"]]

    response = client.post("/api/negotiations", json=body)

    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]
    state = negotiation_service.orchestrator.get_negotiation(session_id)

    assert [agent["id"] for agent in state["agents"]] == requested_order
    assert negotiation_service.orchestrator.get_current_turn(session_id)["id"] == requested_order[0]


@pytest.mark.parametrize("body,detail", [
    (start_body(mode="practice"), "user_agent_id"),
    (start_body(mode="practice", user_agent_id="nobody"), "user_agent_id"),
    ({**start_body(), "parameters": {}}, "required scenario parameters"),
    ({**start_body(), "agents": [start_body()["agents"][0], start_body()["agents"][0]]}, "unique"),
])
def test_create_session_validates_practice_scenario_parameters_and_agent_ids(client, body, detail):
    response = client.post("/api/negotiations", json=body)
    assert response.status_code == (422 if detail == "unique" else 400)
    assert detail in str(response.json()["detail"])


def test_practice_mode_marks_selected_human_and_validates_offer(client):
    session_id = create_session(client, mode="practice", user_agent_id="buyer")
    session = client.get(f"/api/negotiations/{session_id}").json()
    assert session["user_agent_id"] == "buyer"
    assert negotiation_service.orchestrator.get_current_turn(session_id)["id"] == "buyer"
    with pytest.raises(AgentTurnError, match="Unknown offer fields"):
        negotiation_service.orchestrator.record_action(session_id, agent_id="buyer", action="offer", offer={"wrong": 2})


def test_wrong_agent_and_accept_without_offer_are_rejected():
    orchestrator = OrchestratorAgent()
    state = orchestrator.start_negotiation("test", "sim", [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}])
    session_id = state["negotiation_id"]
    with pytest.raises(AgentTurnError, match="not this agent's turn"):
        orchestrator.record_action(session_id, agent_id="b", action="offer", offer={"x": 1})
    with pytest.raises(AgentTurnError, match="no offer"):
        orchestrator.record_action(session_id, agent_id="a", action="accept")


def test_offer_counter_accept_agreement_report_and_transcript(client):
    session_id = create_session(client)
    offer = TEST_VENDOR_OFFER.copy()
    first = client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": "buyer", "action": "offer", "offer": offer, "message": "Initial proposal"
    })
    assert first.status_code == 200
    counter = client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": "vendor", "action": "counter", "offer": {**TEST_VENDOR_OFFER, "unit_price": 110}, "message": "Counter"
    })
    assert counter.status_code == 200
    accepted = client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": "buyer", "action": "accept", "message": "Agreed"
    })
    assert accepted.status_code == 200
    transcript = client.get(f"/api/negotiations/{session_id}/transcript").json()
    assert [turn["action"] for turn in transcript] == ["offer", "counter", "accept"]
    assert transcript[0]["agent_id"] == "buyer"
    assert client.get(f"/api/negotiations/{session_id}/report").json()["terms"] == {**TEST_VENDOR_OFFER, "unit_price": 110}
    assert client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": "vendor", "action": "offer", "offer": {**TEST_VENDOR_OFFER, "unit_price": 90}
    }).status_code == 400


def test_rejection_and_round_limit_are_distinct_non_agreement_outcomes(client):
    rejected_id = create_session(client)
    client.post(f"/api/negotiations/{rejected_id}/turn", json={
        "agent_id": "buyer", "action": "offer", "offer": TEST_VENDOR_OFFER.copy()
    })
    reject = client.post(f"/api/negotiations/{rejected_id}/turn", json={
        "agent_id": "vendor", "action": "reject", "message": "No"
    })
    assert reject.status_code == 200
    assert reject.json()["state"]["status"] == "rejected"
    rejected_report = client.get(f"/api/negotiations/{rejected_id}/report").json()
    assert rejected_report["status"] == "breakdown"
    assert rejected_report["terms"] == {}

    deadlock_id = create_session(client, max_rounds=1)
    for agent_id in ("buyer", "vendor"):
        response = client.post(f"/api/negotiations/{deadlock_id}/turn", json={
            "agent_id": agent_id, "action": "offer", "offer": TEST_VENDOR_OFFER.copy()
        })
        assert response.status_code == 200
    deadlock_report = client.get(f"/api/negotiations/{deadlock_id}/report").json()
    assert deadlock_report["status"] == "deadlock"
    assert deadlock_report["terms"] == {}


def test_invalid_ids_and_active_report_status(client):
    assert client.get("/api/negotiations/missing").status_code == 404
    assert client.get("/api/negotiations/missing/transcript").status_code == 404
    assert client.get("/api/negotiations/missing/report").status_code == 404
    session_id = create_session(client)
    assert client.get(f"/api/negotiations/{session_id}/report").status_code == 409


def test_concurrent_actions_cannot_advance_same_turn_twice():
    orchestrator = negotiation_service.orchestrator
    state = orchestrator.start_negotiation("test", "sim", [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}])
    session_id = state["negotiation_id"]

    def act():
        try:
            orchestrator.record_action(session_id, agent_id="a", action="offer", offer={"amount": 1})
            return "accepted"
        except AgentTurnError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: act(), range(2)))
    assert sorted(results) == ["accepted", "rejected"]
    assert len(orchestrator.get_history(session_id)) == 1


def test_websocket_practice_human_turn_and_disconnect_recovery(client):
    session_id = create_session(client, mode="practice", user_agent_id="buyer")
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {"type": "awaiting_human", "agent_id": "buyer"}
        socket.send_json({
            "type": "human_turn", "client_action_id": "human-1", "action": "offer",
            "message": "Offer", "offer": TEST_VENDOR_OFFER.copy(),
        })
        turn = socket.receive_json()
        assert turn["type"] == "turn"
        assert turn["turn"]["client_action_id"] == "human-1"
        assert socket.receive_json()["type"] == "metrics"
        error = socket.receive_json()
        assert error["type"] == "error"
        assert "not configured" in error["message"]
    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert len(state["history"]) == 1
    assert state["status"] == "active"


def test_websocket_disconnect_preserves_state_and_reconnect_replays_history(client):
    session_id = create_session(client, mode="practice", user_agent_id="buyer")
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        socket.receive_json()  # metrics
        assert socket.receive_json()["type"] == "awaiting_human"
        socket.send_json({
            "type": "human_turn", "client_action_id": "reconnect-1", "action": "offer",
            "message": "Saved before disconnect", "offer": {**TEST_VENDOR_OFFER, "unit_price": 125},
        })
        socket.receive_json()  # turn
        socket.receive_json()  # metrics
        socket.close()

    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert state["status"] == "active"
    assert len(state["history"]) == 1
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        replayed = socket.receive_json()
        assert replayed["type"] == "turn"  # replay persisted event
        assert replayed["turn"]["client_action_id"] == "reconnect-1"
        assert socket.receive_json()["type"] == "metrics"
        error = socket.receive_json()
        assert error["type"] == "error"  # missing reasoning provider remains explicit


def test_websocket_recoverable_human_validation_allows_corrected_retry(client):
    session_id = create_session(client, mode="practice", user_agent_id="buyer")
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json()["type"] == "awaiting_human"
        socket.send_json({
            "type": "human_turn", "action": "offer",
            "message": "Missing the required client action ID", "offer": TEST_VENDOR_OFFER.copy(),
        })
        error = socket.receive_json()
        assert error["type"] == "error"
        assert error["recoverable"] is True
        assert error["agent_id"] == "buyer"
        socket.send_json({
            "type": "human_turn", "client_action_id": "corrected-action-1", "action": "offer",
            "message": "Corrected offer", "offer": TEST_VENDOR_OFFER.copy(),
        })
        turn = socket.receive_json()
        assert turn["type"] == "turn"
        assert turn["turn"]["client_action_id"] == "corrected-action-1"
        assert socket.receive_json()["type"] == "metrics"


def test_only_one_websocket_controls_a_session_at_a_time(client):
    session_id = create_session(client, mode="practice", user_agent_id="buyer")
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as first:
        first.send_json({"type": "start"})
        first.receive_json()  # metrics
        assert first.receive_json()["type"] == "awaiting_human"
        with client.websocket_connect(f"/ws/negotiations/{session_id}") as second:
            second.send_json({"type": "start"})
            event = second.receive_json()
            assert event["type"] == "error"
            assert "already controlling" in event["message"]


def test_websocket_simulation_uses_injected_reasoning_agent(client):
    class StubReasoner:
        async def generate_turn(self, context):
            if context["agent"]["id"] == "buyer":
                return valid_vendor_turn(
                    "offer",
                    TEST_VENDOR_OFFER.copy(),
                    "Test proposal",
                )
            return valid_vendor_turn("accept", None, "Test acceptance")

    class StubEvaluator:
        async def evaluate_offer(self, context):
            return {"decision": "accept", "reasoning": "The terms are suitable."}

    configure_agents(reasoning_agent=StubReasoner(), evaluation_agent=StubEvaluator())
    session_id = create_session(client)
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        events = []
        while True:
            event = socket.receive_json()
            events.append(event["type"])
            if event["type"] == "finished":
                assert event["status"] == "agreement"
                break
    assert events == ["metrics", "thinking", "turn", "metrics", "thinking", "turn", "metrics", "finished"]
    assert len(negotiation_service.orchestrator.get_history(session_id)) == 2


def test_ai_turn_waits_for_evaluator_instead_of_inventing_decision(client):
    class StubReasoner:
        async def generate_turn(self, context):
            return valid_vendor_turn(
                "offer",
                TEST_VENDOR_OFFER.copy(),
                "Test proposal",
            )

    configure_agents(reasoning_agent=StubReasoner())
    session_id = create_session(client)
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        while True:
            event = socket.receive_json()
            if event["type"] == "error":
                assert "Offer Evaluation Agent is not configured" in event["message"]
                break
    assert len(negotiation_service.orchestrator.get_history(session_id)) == 1
    assert negotiation_service.orchestrator.get_negotiation(session_id)["status"] == "active"


def test_evaluator_data_is_used_without_fabricating_report_metrics(client):
    class StubReasoner:
        async def generate_turn(self, context):
            if context["agent"]["id"] == "vendor":
                return valid_vendor_turn("accept", None, "Test acceptance")
            return valid_vendor_turn(
                "offer",
                TEST_VENDOR_OFFER.copy(),
                "Test proposal",
            )

    class StubEvaluator:
        async def evaluate_offer(self, context):
            assert context["current_offer"] == TEST_VENDOR_OFFER
            return {
                "decision": "accept",
                "reasoning": "The terms are suitable.",
                "message": "The offer is accepted.",
                "stance": "positive",
                "offer": None,
                "agents": {
                    "buyer": {"satisfaction": 80, "concessions_made": 1, "notes": "Evaluator result"},
                    "vendor": {"satisfaction": None, "concessions_made": None, "notes": None},
                },
                "concession_timeline": [{
                    "round": 1, "agent_id": "buyer", "value": 100, "label": "Unit price"
                }],
            }

    configure_agents(reasoning_agent=StubReasoner(), evaluation_agent=StubEvaluator())
    session_id = create_session(client)
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        while True:
            event = socket.receive_json()
            if event["type"] == "finished":
                assert event["status"] == "agreement"
                break
            if event["type"] == "error":
                pytest.fail(event["message"])
    report = negotiation_service.get_frontend_report(session_id)
    assert report["agents"][0]["satisfaction"] == 80
    assert report["agents"][1]["satisfaction"] is None
    assert report["concession_timeline"][0]["label"] == "Unit price"


@pytest.mark.parametrize(
    "response",
    [
        {"action": "offer", "offer": TEST_VENDOR_OFFER, "message": "Proposal"},
        {
            "action": "accept",
            "offer": None,
            "message": "Accepted",
            "reasoning": "The offer satisfies the goals.",
            "stance": "positive",
            "extra": True,
        },
        {
            "action": "accept",
            "offer": None,
            "message": 3,
            "reasoning": "The offer satisfies the goals.",
            "stance": "positive",
        },
        {
            "action": "accept",
            "offer": TEST_VENDOR_OFFER,
            "message": "Accepted",
            "reasoning": "The offer satisfies the goals.",
            "stance": "positive",
        },
    ],
)
def test_common_ai_turn_boundary_rejects_malformed_response(response):
    with pytest.raises(ValueError):
        _validate_ai_turn(response)


def test_common_ai_turn_boundary_normalizes_counteroffer_alias():
    response = _validate_ai_turn(valid_vendor_turn(
        "counteroffer",
        TEST_VENDOR_OFFER.copy(),
        "A revised proposal.",
    ))
    assert response["action"] == "counter"


def test_failed_reasoning_action_does_not_commit_evaluation_metrics(client):
    class StubReasoner:
        async def generate_turn(self, context):
            if context["agent"]["id"] == "buyer":
                return valid_vendor_turn(
                    "offer",
                    TEST_VENDOR_OFFER.copy(),
                    "Test proposal",
                )
            return valid_vendor_turn("reject", None, "Rejecting for this test.")

    class StubEvaluator:
        async def evaluate_offer(self, context):
            return {
                "decision": "accept",
                "reasoning": "The terms are suitable.",
                "message": "The offer is accepted.",
                "stance": "positive",
                "offer": None,
                "agents": {
                    "buyer": {
                        "satisfaction": 80,
                        "concessions_made": 1,
                        "notes": None,
                    },
                    "vendor": {
                        "satisfaction": None,
                        "concessions_made": None,
                        "notes": None,
                    },
                },
                "concession_timeline": [],
            }

    configure_agents(reasoning_agent=StubReasoner(), evaluation_agent=StubEvaluator())
    session_id = create_session(client)
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        while True:
            event = socket.receive_json()
            if event["type"] == "error":
                assert "conflicts with Offer Evaluation Agent decision" in event["message"]
                break

    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert len(state["history"]) == 1
    assert state["evaluation"] is None


def test_websocket_invalid_session_and_start_event(client):
    with client.websocket_connect("/ws/negotiations/missing") as socket:
        assert socket.receive_json() == {"type": "error", "message": "Negotiation not found"}

    session_id = create_session(client)
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_text(json.dumps({"type": "something_else"}))
        assert socket.receive_json()["type"] == "error"
