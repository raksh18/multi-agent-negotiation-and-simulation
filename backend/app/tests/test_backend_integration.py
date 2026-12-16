import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.integrations.agents import configure_agents
from app.orchestrator.agent import AgentTurnError, OrchestratorAgent
from app.routers.websocket import _run_ai_turn, _session_drivers, _validate_ai_turn
from app.services import negotiation_service
from main import app


@pytest.fixture(autouse=True)
def reset_runtime():
    negotiation_service.orchestrator = OrchestratorAgent()
    from app.routers import websocket
    websocket.orchestrator = negotiation_service.orchestrator
    _session_drivers.clear()
    from app.routers import websocket
    websocket._session_driver_waiters.clear()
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


def legacy_project_budget_start(parameters, *, project_strategy=None):
    agents = [
        {"id": "project-manager", "name": "Project Manager"},
        {"id": "finance-lead", "name": "Finance Lead"},
    ]
    if project_strategy is not None:
        agents[0]["strategy"] = {"project_budget": project_strategy}
    return {
        "scenario": "project-budget",
        "mode": "sim",
        "parameters": parameters,
        "agents": agents,
    }


def test_legacy_project_budget_start_rejects_infeasible_agent_strategy(client):
    response = client.post(
        "/api/negotiations/start",
        json=legacy_project_budget_start(
            {"total_budget": 100},
            project_strategy={
                "enabled": True,
                "category_limits": {
                    "engineering": {"min": 60},
                    "design": {"min": 50},
                },
            },
        ),
    )

    assert response.status_code == 400
    assert "minimums exceed" in response.json()["detail"]


def test_legacy_project_budget_start_passes_scenario_metadata(client):
    response = client.post(
        "/api/negotiations/start",
        json=legacy_project_budget_start({"total_budget": 100}),
    )

    assert response.status_code == 200
    state = response.json()
    assert state["scenario_id"] == "project-budget"
    assert state["parameters"]["total_budget"] == 100
    assert {field["key"] for field in state["offer_fields"]} == {
        "engineering",
        "design",
        "marketing",
        "operations",
        "contingency",
    }


TEST_VENDOR_OFFER = {
    "unit_price": 100,
    "quantity": 10,
    "delivery_days": 10,
    "payment_terms_days": 30,
    "warranty_months": 12,
}

PRIVATE_PROPOSAL_CASES = [
    (
        "job-offer",
        "candidate",
        {"job_offer": {"enabled": True, "candidate_minimum_salary": 123456.75}},
        {"base_salary": 120000, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
        123456.75,
    ),
    (
        "job-offer",
        "employer",
        {"job_offer": {"enabled": True, "employer_maximum_salary": 123456.75}},
        {"base_salary": 130000, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
        123456.75,
    ),
    (
        "vendor-pricing",
        "vendor",
        {"vendor_pricing": {"enabled": True, "vendor_minimum_unit_price": 123.45}},
        {**TEST_VENDOR_OFFER, "unit_price": 100},
        123.45,
    ),
    (
        "vendor-pricing",
        "buyer",
        {"vendor_pricing": {"enabled": True, "buyer_maximum_unit_price": 123.45}},
        {**TEST_VENDOR_OFFER, "unit_price": 130},
        123.45,
    ),
    (
        "project-budget",
        "project-manager",
        {"project_budget": {"enabled": True, "category_limits": {"engineering": {"min": 123456.75}}}},
        {
            "engineering": 100000,
            "design": 100000,
            "marketing": 100000,
            "operations": 100000,
            "contingency": 100000,
        },
        123456.75,
    ),
]

PRIVATE_BOUNDARY_PROPOSAL_CASES = [
    (
        "job-offer",
        "candidate",
        {"job_offer": {"enabled": True, "candidate_minimum_salary": 123456.75}},
        {"base_salary": 123456.75, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
        123456.75,
    ),
    (
        "job-offer",
        "employer",
        {"job_offer": {"enabled": True, "employer_maximum_salary": 123456.75}},
        {"base_salary": 123456.75, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
        123456.75,
    ),
    (
        "vendor-pricing",
        "vendor",
        {"vendor_pricing": {"enabled": True, "vendor_minimum_unit_price": 123.45}},
        {**TEST_VENDOR_OFFER, "unit_price": 123.45},
        123.45,
    ),
    (
        "vendor-pricing",
        "buyer",
        {"vendor_pricing": {"enabled": True, "buyer_maximum_unit_price": 123.45}},
        {**TEST_VENDOR_OFFER, "unit_price": 123.45},
        123.45,
    ),
    (
        "project-budget",
        "project-manager",
        {"project_budget": {"enabled": True, "category_limits": {"engineering": {"min": 123456.75}}}},
        {
            "engineering": 123456.75,
            "design": 100000,
            "marketing": 100000,
            "operations": 100000,
            "contingency": 76543.25,
        },
        123456.75,
    ),
]


def create_session(client, **updates):
    body = start_body(**updates)
    response = client.post("/api/negotiations", json=body)
    assert response.status_code == 200, response.text
    return response.json()["session_id"]


def observe_websocket_events(monkeypatch):
    from app.routers import websocket as websocket_module

    events = []
    original_send = websocket_module._send

    async def capture_send(websocket, message):
        sent = await original_send(websocket, message)
        if sent:
            events.append(message.copy())
        return sent

    monkeypatch.setattr(websocket_module, "_send", capture_send)
    return events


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


def start_private_proposal_session(
    client,
    scenario_id,
    agent_id,
    strategy,
    mode,
):
    body = scenario_start_body(
        client,
        scenario_id,
        mode=mode,
        user_agent_id=agent_id if mode == "practice" else None,
    )
    if scenario_id == "vendor-pricing":
        body["parameters"]["quantity"] = 10
    body["strategy"] = strategy
    response = client.post("/api/negotiations", json=body)
    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]
    orchestrator = negotiation_service.orchestrator
    state = orchestrator.state_manager.get_negotiation(session_id)
    target_index = next(
        index for index, agent in enumerate(state["agents"])
        if agent["id"] == agent_id
    )
    if target_index:
        if scenario_id == "job-offer":
            seed_offer = {
                "base_salary": 130000,
                "bonus_percent": 10,
                "joining_bonus": 1000,
                "remote_days": 2,
                "vacation_days": 20,
            }
        elif scenario_id == "vendor-pricing":
            seed_offer = TEST_VENDOR_OFFER.copy()
        else:
            seed_offer = {
                field["key"]: 100000
                for field in state["offer_fields"]
            }
        orchestrator.record_action(
            session_id,
            agent_id=state["agents"][0]["id"],
            action="offer",
            offer=seed_offer,
            message="Prior valid proposal",
        )
    return session_id, orchestrator.get_negotiation(session_id)


def assert_private_rejection_did_not_mutate(client, session_id, before, private_value):
    orchestrator = negotiation_service.orchestrator
    after = orchestrator.get_negotiation(session_id)
    for key in (
        "history",
        "current_offer",
        "current_offer_agent_id",
        "status",
        "current_turn",
        "action_revision",
        "processed_client_actions",
    ):
        assert after.get(key) == before.get(key)

    for response in (
        client.get(f"/api/negotiations/{session_id}"),
        client.get(f"/api/negotiations/{session_id}/transcript"),
        client.get(f"/api/negotiations/{session_id}/history"),
    ):
        assert response.status_code == 200
        assert str(private_value) not in response.text

    report = client.get(f"/api/negotiations/{session_id}/report")
    assert report.status_code == 409
    assert str(private_value) not in report.text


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


def test_rest_actions_validate_job_offer_and_project_budget_terms(client):
    job_session = client.post(
        "/api/negotiations",
        json=scenario_start_body(client, "job-offer"),
    ).json()["session_id"]
    invalid_job_offer = {
        "base_salary": 100000,
        "bonus_percent": 10,
        "joining_bonus": 10000,
        "remote_days": 2.5,
        "vacation_days": 20,
    }
    response = client.post(
        f"/api/negotiations/{job_session}/turn",
        json={"agent_id": "employer", "action": "offer", "offer": invalid_job_offer},
    )
    assert response.status_code == 400
    assert "whole number" in str(response.json()["detail"])
    assert negotiation_service.orchestrator.get_history(job_session) == []

    valid_job_offer = {**invalid_job_offer, "remote_days": 2}
    response = client.post(
        f"/api/negotiations/{job_session}/turn",
        json={"agent_id": "employer", "action": "offer", "offer": valid_job_offer},
    )
    assert response.status_code == 200
    response = client.post(
        f"/api/negotiations/{job_session}/turn",
        json={"agent_id": "candidate", "action": "accept"},
    )
    assert response.status_code == 200
    assert response.json()["state"]["agreed_terms"] == valid_job_offer

    budget_body = scenario_start_body(client, "project-budget")
    budget_session = client.post(
        "/api/negotiations",
        json=budget_body,
    ).json()["session_id"]
    invalid_budget_offer = {
        "engineering": 100000,
        "design": 100000,
        "marketing": 100000,
        "operations": 100000,
        "contingency": 99999,
    }
    response = client.post(
        f"/api/negotiations/{budget_session}/turn",
        json={"agent_id": "project-manager", "action": "offer", "offer": invalid_budget_offer},
    )
    assert response.status_code == 400
    assert "total" in str(response.json()["detail"]).lower()
    assert negotiation_service.orchestrator.get_history(budget_session) == []


@pytest.mark.parametrize(
    (
        "scenario_id",
        "strategy",
        "initial_offer",
        "counter_offer",
        "accepting_agent",
        "private_value",
    ),
    [
        (
            "job-offer",
            {"job_offer": {"enabled": True, "candidate_minimum_salary": 100000}},
            {"base_salary": 90000, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
            None,
            "candidate",
            100000,
        ),
        (
            "vendor-pricing",
            {
                "vendor_pricing": {
                    "enabled": True,
                    "buyer_maximum_unit_price": 129.987654321,
                }
            },
            TEST_VENDOR_OFFER.copy(),
            {**TEST_VENDOR_OFFER, "unit_price": 130},
            "buyer",
            129.987654321,
        ),
    ],
)
def test_rest_accept_rejects_strategy_reservation_violation(
    client,
    caplog,
    scenario_id,
    strategy,
    initial_offer,
    counter_offer,
    accepting_agent,
    private_value,
):
    body = scenario_start_body(client, scenario_id)
    if scenario_id == "vendor-pricing":
        body["parameters"]["quantity"] = 10
    body["strategy"] = strategy
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]
    first_agent = "employer" if scenario_id == "job-offer" else "buyer"
    first = client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": first_agent, "action": "offer", "offer": initial_offer,
    })
    assert first.status_code == 200
    if counter_offer is not None:
        second_agent = "candidate" if scenario_id == "job-offer" else "vendor"
        second = client.post(f"/api/negotiations/{session_id}/turn", json={
            "agent_id": second_agent, "action": "counter", "offer": counter_offer,
        })
        assert second.status_code == 200

    before = negotiation_service.orchestrator.get_negotiation(session_id)
    rejected = client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": accepting_agent, "action": "accept",
    })
    assert rejected.status_code == 400
    assert str(private_value) not in str(rejected.json()["detail"])
    assert "event=private_strategy_action_rejected" in caplog.text
    assert str(private_value) not in caplog.text
    after = negotiation_service.orchestrator.get_negotiation(session_id)
    assert after["status"] == "active"
    assert after["current_offer"] == before["current_offer"]
    assert after["action_revision"] == before["action_revision"]
    assert after["history"] == before["history"]


def test_rest_project_budget_error_hides_private_category_bounds(client, caplog):
    private_minimum = 123456
    body = scenario_start_body(client, "project-budget")
    body["strategy"] = {
        "project_budget": {
            "enabled": True,
            "category_limits": {"engineering": {"min": private_minimum}},
        }
    }
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]
    orchestrator = negotiation_service.orchestrator
    state = orchestrator.state_manager.get_negotiation(session_id)
    invalid_offer = {
        "engineering": 100000,
        "design": 100000,
        "marketing": 100000,
        "operations": 100000,
        "contingency": 100000,
    }
    with orchestrator.state_manager.mutation_lock(session_id):
        state["current_offer"] = invalid_offer
        state["current_offer_agent_id"] = "finance-lead"
        state["action_revision"] = 4
    before = negotiation_service.orchestrator.get_negotiation(session_id)

    response = client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": "project-manager",
        "action": "accept",
    })

    assert response.status_code == 400
    assert str(private_minimum) not in str(response.json()["detail"])
    assert "event=private_strategy_action_rejected" in caplog.text
    assert str(private_minimum) not in caplog.text
    after = negotiation_service.orchestrator.get_negotiation(session_id)
    assert after["status"] == before["status"] == "active"
    assert after["current_offer"] == before["current_offer"]
    assert after["action_revision"] == before["action_revision"]
    assert after["history"] == before["history"]


@pytest.mark.parametrize(
    (
        "scenario_id",
        "strategy",
        "initial_offer",
        "counter_offer",
        "human_agent",
        "private_value",
    ),
    [
        (
            "job-offer",
            {"job_offer": {"enabled": True, "employer_maximum_salary": 110000}},
            {"base_salary": 90000, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
            {"base_salary": 120000, "bonus_percent": 10, "joining_bonus": 1000, "remote_days": 2, "vacation_days": 20},
            "employer",
            110000,
        ),
        (
            "vendor-pricing",
            {"vendor_pricing": {"enabled": True, "vendor_minimum_unit_price": 80}},
            {**TEST_VENDOR_OFFER, "unit_price": 70},
            None,
            "vendor",
            80,
        ),
    ],
)
def test_websocket_human_accept_rejects_strategy_reservation_violation(
    client,
    caplog,
    scenario_id,
    strategy,
    initial_offer,
    counter_offer,
    human_agent,
    private_value,
):
    body = scenario_start_body(
        client,
        scenario_id,
        mode="practice",
        user_agent_id=human_agent,
    )
    if scenario_id == "vendor-pricing":
        body["parameters"]["quantity"] = 10
    body["strategy"] = strategy
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]
    first_agent = "employer" if scenario_id == "job-offer" else "buyer"
    first = client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": first_agent, "action": "offer", "offer": initial_offer,
    })
    assert first.status_code == 200
    if counter_offer is not None:
        second_agent = "candidate" if scenario_id == "job-offer" else "vendor"
        second = client.post(f"/api/negotiations/{session_id}/turn", json={
            "agent_id": second_agent, "action": "counter", "offer": counter_offer,
        })
        assert second.status_code == 200

    before = negotiation_service.orchestrator.get_negotiation(session_id)
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        for _ in before["history"]:
            assert socket.receive_json()["type"] == "turn"
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": human_agent,
        }
        socket.send_json({
            "type": "human_turn",
            "client_action_id": "invalid-accept",
            "action": "accept",
            "message": "Accept",
            "offer": None,
        })
        error = socket.receive_json()
        assert error["type"] == "error"
        assert error["recoverable"] is True
        assert str(private_value) not in error["message"]
        assert "event=private_strategy_action_rejected" in caplog.text
        assert str(private_value) not in caplog.text.replace(session_id, "")

    after = negotiation_service.orchestrator.get_negotiation(session_id)
    assert after["status"] == "active"
    assert after["current_offer"] == before["current_offer"]
    assert after["action_revision"] == before["action_revision"]
    assert after["history"] == before["history"]


def test_websocket_human_error_hides_private_project_budget_bounds(client, caplog):
    private_minimum = 123456
    body = scenario_start_body(
        client,
        "project-budget",
        mode="practice",
        user_agent_id="project-manager",
    )
    body["strategy"] = {
        "project_budget": {
            "enabled": True,
            "category_limits": {"engineering": {"min": private_minimum}},
        }
    }
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]
    orchestrator = negotiation_service.orchestrator
    state = orchestrator.state_manager.get_negotiation(session_id)
    invalid_offer = {
        "engineering": 100000,
        "design": 100000,
        "marketing": 100000,
        "operations": 100000,
        "contingency": 100000,
    }
    with orchestrator.state_manager.mutation_lock(session_id):
        state["current_offer"] = invalid_offer
        state["current_offer_agent_id"] = "finance-lead"
        state["action_revision"] = 4
    before = negotiation_service.orchestrator.get_negotiation(session_id)

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": "project-manager",
        }
        socket.send_json({
            "type": "human_turn",
            "client_action_id": "private-budget-bound",
            "action": "accept",
            "offer": None,
        })
        error = socket.receive_json()
        assert error["type"] == "error"
        assert error["recoverable"] is True
        assert str(private_minimum) not in error["message"]
        assert "event=private_strategy_action_rejected" in caplog.text
        assert str(private_minimum) not in caplog.text

    after = negotiation_service.orchestrator.get_negotiation(session_id)
    assert after["status"] == before["status"] == "active"
    assert after["current_offer"] == before["current_offer"]
    assert after["action_revision"] == before["action_revision"]
    assert after["history"] == before["history"]


def test_private_strategy_text_and_parameters_are_redacted_from_public_views(client):
    private_value = 246810
    body = scenario_start_body(
        client,
        "job-offer",
        mode="practice",
        user_agent_id="employer",
    )
    body["strategy"] = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": private_value,
        }
    }
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]
    orchestrator = negotiation_service.orchestrator
    state = orchestrator.state_manager.get_negotiation(session_id)
    with orchestrator.state_manager.mutation_lock(session_id):
        state["parameters"]["candidate_minimum_salary"] = private_value
        state["history"] = [{
            "round": 1,
            "agent_id": "candidate",
            "action": "offer",
            "offer": None,
            "message": f"My minimum salary is {private_value}.",
            "reasoning": f"Do not go below {private_value}.",
            "stance": "firm",
            "timestamp": "2025-01-01T00:00:00+00:00",
        }]

    session_response = client.get(f"/api/negotiations/{session_id}")
    assert session_response.status_code == 200
    assert str(private_value) not in session_response.text
    assert "candidate_minimum_salary" not in session_response.text

    transcript_response = client.get(
        f"/api/negotiations/{session_id}/transcript"
    )
    assert transcript_response.status_code == 200
    assert str(private_value) not in transcript_response.text
    assert transcript_response.json()[0]["message"] == (
        "Private negotiation details are withheld."
    )
    assert transcript_response.json()[0]["reasoning"] is None

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        replayed = socket.receive_json()
        assert replayed["type"] == "turn"
        assert str(private_value) not in str(replayed)
        assert replayed["turn"]["message"] == (
            "Private negotiation details are withheld."
        )
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json()["type"] == "awaiting_human"

    accepted_offer = {
        "base_salary": 100000,
        "bonus_percent": 10,
        "joining_bonus": 1000,
        "remote_days": 2,
        "vacation_days": 20,
    }
    action_response = client.post(
        f"/api/negotiations/{session_id}/turn",
        json={
            "agent_id": "employer",
            "action": "offer",
            "offer": accepted_offer,
            "message": f"Private salary target {private_value}.",
        },
    )
    assert action_response.status_code == 200, action_response.text
    assert str(private_value) not in action_response.text
    assert action_response.json()["event"]["message"] == (
        "Private negotiation details are withheld."
    )

    with orchestrator.state_manager.mutation_lock(session_id):
        state["status"] = "agreement"
        state["agreed_terms"] = accepted_offer
        state["evaluation"] = {
            "agents": {
                "candidate": {
                    "satisfaction": 0.8,
                    "concessions_made": 1,
                    "notes": f"Candidate minimum was {private_value}.",
                }
            },
            "concession_timeline": [],
        }
    report_response = client.get(
        f"/api/negotiations/{session_id}/report"
    )
    assert report_response.status_code == 200, report_response.text
    assert str(private_value) not in report_response.text
    assert report_response.json()["agents"][0]["notes"] is None


@pytest.mark.parametrize(
    (
        "scenario_id",
        "accepting_agent",
        "strategy",
        "invalid_value",
        "valid_value",
        "offer_field",
        "private_value",
    ),
    [
        (
            "job-offer",
            "candidate",
            {"job_offer": {"enabled": True, "candidate_minimum_salary": 100000}},
            95000,
            100000,
            "base_salary",
            100000,
        ),
        (
            "job-offer",
            "employer",
            {"job_offer": {"enabled": True, "employer_maximum_salary": 100000}},
            105000,
            100000,
            "base_salary",
            100000,
        ),
        (
            "vendor-pricing",
            "buyer",
            {"vendor_pricing": {"enabled": True, "buyer_maximum_unit_price": 120}},
            125,
            120,
            "unit_price",
            120,
        ),
        (
            "vendor-pricing",
            "vendor",
            {"vendor_pricing": {"enabled": True, "vendor_minimum_unit_price": 80}},
            75,
            80,
            "unit_price",
            80,
        ),
        (
            "project-budget",
            "project-manager",
            {
                "project_budget": {
                    "enabled": True,
                    "category_limits": {"engineering": {"min": 120000}},
                }
            },
            110000,
            120000,
            "engineering",
            120000,
        ),
    ],
)
def test_ai_websocket_acceptance_enforces_accepting_agents_reservation(
    client,
    caplog,
    monkeypatch,
    scenario_id,
    accepting_agent,
    strategy,
    invalid_value,
    valid_value,
    offer_field,
    private_value,
):
    class StubEvaluator:
        async def evaluate_offer(self, context):
            return {"decision": "accept", "reasoning": "The offer is acceptable."}

    class StubReasoner:
        async def generate_turn(self, context):
            return {
                "action": "accept",
                "offer": None,
                "message": "Accept the current offer.",
                "reasoning": "The current offer satisfies my requirements.",
                "stance": "positive",
            }

    from app.routers import websocket as websocket_module

    monkeypatch.setattr(
        websocket_module,
        "_get_ai_agents",
        lambda state: (StubReasoner(), StubEvaluator()),
    )

    def run_acceptance(value, should_accept):
        body = scenario_start_body(client, scenario_id)
        body["strategy"] = strategy
        session_id = client.post("/api/negotiations", json=body).json()["session_id"]
        orchestrator = negotiation_service.orchestrator
        state = orchestrator.state_manager.get_negotiation(session_id)
        accepting_index = next(
            index
            for index, agent in enumerate(state["agents"])
            if agent["id"] == accepting_agent
        )
        owner_id = next(
            agent["id"]
            for agent in state["agents"]
            if agent["id"] != accepting_agent
        )
        if scenario_id == "job-offer":
            offer = {
                "base_salary": 100000,
                "bonus_percent": 10,
                "joining_bonus": 1000,
                "remote_days": 2,
                "vacation_days": 20,
            }
        elif scenario_id == "vendor-pricing":
            offer = {
                "unit_price": 100,
                "quantity": body["parameters"]["quantity"],
                "delivery_days": 10,
                "payment_terms_days": 30,
                "warranty_months": 12,
            }
        else:
            offer = {
                "engineering": value,
                "design": 100000,
                "marketing": 100000,
                "operations": 100000,
                "contingency": 500000 - value - 300000,
            }
        offer[offer_field] = value
        with orchestrator.state_manager.mutation_lock(session_id):
            state["current_turn"] = accepting_index
            state["current_offer"] = offer.copy()
            state["current_offer_agent_id"] = owner_id
            state["action_revision"] = 4
        history_before = list(state["history"])

        terminal_event = None
        with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
            socket.send_json({"type": "start"})
            while terminal_event is None:
                event = socket.receive_json()
                if event["type"] in {"error", "finished"}:
                    terminal_event = event

        after = orchestrator.get_negotiation(session_id)
        if should_accept:
            assert terminal_event == {"type": "finished", "status": "agreement"}
            assert after["status"] == "agreement"
            assert after["action_revision"] == 5
            assert [event["action"] for event in after["history"]] == ["accept"]
        else:
            assert terminal_event["type"] == "error"
            assert str(private_value) not in terminal_event["message"]
            assert "event=private_strategy_action_rejected" in caplog.text
            assert str(private_value) not in caplog.text.replace(session_id, "")
            assert after["status"] == "active"
            assert after["action_revision"] == 4
            assert after["history"] == history_before

    run_acceptance(invalid_value, should_accept=False)
    run_acceptance(valid_value, should_accept=True)


def test_websocket_human_offer_uses_scenario_validation(client):
    body = scenario_start_body(
        client,
        "job-offer",
        mode="practice",
        user_agent_id="employer",
    )
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": "employer",
        }
        socket.send_json({
            "type": "human_turn",
            "client_action_id": "invalid-job-offer",
            "action": "offer",
            "offer": {
                "base_salary": 100000,
                "bonus_percent": 10,
                "joining_bonus": 10000,
                "remote_days": 2.5,
                "vacation_days": 20,
            },
        })
        error = socket.receive_json()
        assert error["type"] == "error"
        assert error["recoverable"] is True
        assert "whole number" in error["message"]

    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert state["history"] == []
    assert state["action_revision"] == 0


def test_rest_project_budget_action_rejects_private_limit_violation(client, caplog):
    body = scenario_start_body(client, "project-budget")
    body["strategy"] = {
        "project_budget": {
            "enabled": True,
            "category_limits": {
                "engineering": {"min": 0, "max": 200000},
            },
        }
    }
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]
    proposed = {
        "engineering": 250000,
        "design": 100000,
        "marketing": 50000,
        "operations": 50000,
        "contingency": 50000,
    }

    response = client.post(
        f"/api/negotiations/{session_id}/turn",
        json={"agent_id": "project-manager", "action": "offer", "offer": proposed},
    )

    assert response.status_code == 400
    assert "200000" not in response.text
    assert "event=private_strategy_action_rejected" in caplog.text
    assert "200000" not in caplog.text
    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert state["history"] == []
    assert state["current_offer"] is None
    assert state["status"] == "active"
    assert state["current_turn"] == 0
    assert state["action_revision"] == 0


def test_websocket_ai_project_budget_rejects_private_limit_violation(client, caplog):
    body = scenario_start_body(
        client,
        "project-budget",
        mode="practice",
        user_agent_id="finance-lead",
    )
    body["strategy"] = {
        "project_budget": {
            "enabled": True,
            "category_limits": {
                "engineering": {"min": 0, "max": 200000},
            },
        }
    }

    class StubReasoner:
        async def generate_turn(self, context):
            return {
                "action": "offer",
                "offer": {
                    "engineering": 250000,
                    "design": 100000,
                    "marketing": 50000,
                    "operations": 50000,
                    "contingency": 50000,
                },
                "message": "Allocate the approved total",
                "reasoning": "Keep the allocation within approved category limits",
                "stance": "neutral",
            }

    configure_agents(reasoning_agent=StubReasoner())
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        events = []
        while not events or events[-1]["type"] != "error":
            events.append(socket.receive_json())
    assert "200000" not in str(events)
    assert "event=private_strategy_action_rejected" in caplog.text
    assert "200000" not in caplog.text
    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert state["history"] == []
    assert state["current_offer"] is None
    assert state["status"] == "active"
    assert state["action_revision"] == 0


def test_websocket_human_project_budget_rejects_private_limit_violation(client, caplog):
    body = scenario_start_body(
        client,
        "project-budget",
        mode="practice",
        user_agent_id="project-manager",
    )
    body["strategy"] = {
        "project_budget": {
            "enabled": True,
            "category_limits": {
                "engineering": {"min": 0, "max": 200000},
            },
        }
    }
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": "project-manager",
        }
        socket.send_json({
            "type": "human_turn",
            "client_action_id": "bounded-budget-human-offer",
            "action": "offer",
            "offer": {
                "engineering": 250000,
                "design": 100000,
                "marketing": 50000,
                "operations": 50000,
                "contingency": 50000,
            },
        })
        error = socket.receive_json()
        assert error["type"] == "error"
        assert error["recoverable"] is True
        assert "200000" not in error["message"]
    assert "event=private_strategy_action_rejected" in caplog.text
    assert "200000" not in caplog.text
    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert state["history"] == []
    assert state["current_offer"] is None
    assert state["status"] == "active"
    assert state["current_turn"] == 0
    assert state["action_revision"] == 0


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


def test_websocket_replay_delivers_action_committed_during_initial_replay(
    client, monkeypatch
):
    session_id = create_session(client, mode="practice", user_agent_id="buyer")
    first = client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": "buyer",
        "action": "offer",
        "offer": TEST_VENDOR_OFFER.copy(),
        "message": "Initial offer",
    })
    assert first.status_code == 200

    from app.routers import websocket as websocket_module

    replay_paused = Event()
    resume_replay = Event()
    pause_once = {"used": False}
    original_send = websocket_module._send

    async def pause_during_replay(websocket, message):
        if message["type"] == "turn" and not pause_once["used"]:
            pause_once["used"] = True
            replay_paused.set()
            resumed = await asyncio.to_thread(resume_replay.wait, 5)
            assert resumed, "The test did not resume initial transcript replay"
        return await original_send(websocket, message)

    monkeypatch.setattr(websocket_module, "_send", pause_during_replay)
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        assert replay_paused.wait(timeout=5)

        concurrent = client.post(f"/api/negotiations/{session_id}/turn", json={
            "agent_id": "vendor",
            "action": "counter",
            "offer": {**TEST_VENDOR_OFFER, "unit_price": 110},
            "message": "Concurrent counteroffer",
        })
        assert concurrent.status_code == 200
        resume_replay.set()

        events = [socket.receive_json() for _ in range(4)]
        assert [event["type"] for event in events] == [
            "turn",
            "turn",
            "metrics",
            "awaiting_human",
        ]
        assert [event["turn"]["action"] for event in events[:2]] == [
            "offer",
            "counter",
        ]
        assert [event["turn"]["message"] for event in events[:2]] == [
            "Initial offer",
            "Concurrent counteroffer",
        ]
        assert events[3] == {
            "type": "awaiting_human",
            "agent_id": "buyer",
        }

    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert [event["action"] for event in state["history"]] == ["offer", "counteroffer"]
    assert state["current_turn"] == 0
    assert len(state["history"]) == 2
    resume_replay.set()


def test_websocket_replay_reconciles_action_at_history_iteration_boundary(client):
    from copy import deepcopy

    session_id = create_session(client, mode="practice", user_agent_id="buyer")
    first = client.post(f"/api/negotiations/{session_id}/turn", json={
        "agent_id": "buyer",
        "action": "offer",
        "offer": TEST_VENDOR_OFFER.copy(),
        "message": "Initial offer",
    })
    assert first.status_code == 200

    orchestrator = negotiation_service.orchestrator
    boundary_committed = Event()

    def commit_at_iteration_end():
        if boundary_committed.is_set():
            return
        with ThreadPoolExecutor(max_workers=1) as executor:
            result = executor.submit(
                orchestrator.record_action,
                session_id,
                agent_id="vendor",
                action="counter",
                offer={**TEST_VENDOR_OFFER, "unit_price": 110},
                message="Boundary counteroffer",
            ).result(timeout=5)
        assert result["event"]["message"] == "Boundary counteroffer"
        boundary_committed.set()

    class BoundaryHistory(list):
        def __init__(self, values=(), on_exhausted=None):
            super().__init__(values)
            self.on_exhausted = on_exhausted

        def __iter__(self):
            iterator = list.__iter__(self)
            while True:
                try:
                    event = next(iterator)
                except StopIteration:
                    callback = self.on_exhausted
                    self.on_exhausted = None
                    if callback is not None:
                        callback()
                    return
                yield event

        def __deepcopy__(self, memo):
            clone = type(self).__new__(type(self))
            memo[id(self)] = clone
            list.extend(
                clone,
                [deepcopy(event, memo) for event in list.copy(self)],
            )
            clone.on_exhausted = self.on_exhausted
            return clone

    state = orchestrator.state_manager.get_negotiation(session_id)
    with orchestrator.state_manager.mutation_lock(session_id):
        state["history"] = BoundaryHistory(
            list.copy(state["history"]),
            on_exhausted=commit_at_iteration_end,
        )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        events = []
        while True:
            event = socket.receive_json()
            events.append(event)
            if event["type"] == "awaiting_human":
                break
            assert event["type"] != "error"

    turns = [event["turn"] for event in events if event["type"] == "turn"]
    assert [turn["message"] for turn in turns] == [
        "Initial offer",
        "Boundary counteroffer",
    ]
    assert len({turn["message"] for turn in turns}) == len(turns)
    assert [turn["action"] for turn in turns] == ["offer", "counter"]

    state = orchestrator.get_negotiation(session_id)
    assert [event["message"] for event in state["history"]] == [
        "Initial offer",
        "Boundary counteroffer",
    ]
    assert state["action_revision"] == 2
    assert boundary_committed.is_set()

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        replayed_turns = []
        while len(replayed_turns) < 2:
            event = socket.receive_json()
            if event["type"] == "turn":
                replayed_turns.append(event["turn"])
        assert [turn["message"] for turn in replayed_turns] == [
            "Initial offer",
            "Boundary counteroffer",
        ]
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": "buyer",
        }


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
    assert negotiation_service.orchestrator.get_negotiation(session_id)["evaluation"] is None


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
    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert len(state["history"]) == 2
    assert state["evaluation"]["agents"]["buyer"]["satisfaction"] == 80


def test_invalid_report_metrics_do_not_commit_turn_and_can_retry_after_reconnect(client):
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
        def __init__(self):
            self.calls = 0

        async def evaluate_offer(self, context):
            self.calls += 1
            if self.calls == 1:
                return {
                    "decision": "accept",
                    "agents": [],
                    "concession_timeline": [],
                }
            return {
                "decision": "accept",
                "agents": {
                    "buyer": {
                        "satisfaction": 78,
                        "concessions_made": 1,
                        "notes": "Validated report metric",
                    },
                },
                "concession_timeline": [],
            }

    evaluator = StubEvaluator()
    configure_agents(
        reasoning_agent=StubReasoner(),
        evaluation_agent=evaluator,
    )
    session_id = create_session(client)

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        first_events = []
        while True:
            event = socket.receive_json()
            first_events.append(event)
            if event["type"] == "error":
                assert "invalid report metrics" in event["message"]
                break

    first_turns = [event for event in first_events if event["type"] == "turn"]
    assert len(first_turns) == 1
    failed_state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert len(failed_state["history"]) == 1
    assert failed_state["evaluation"] is None
    assert negotiation_service.orchestrator.get_current_turn(session_id)["id"] == "vendor"

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        retry_events = []
        while True:
            event = socket.receive_json()
            retry_events.append(event)
            if event["type"] == "finished":
                assert event["status"] == "agreement"
                break
            if event["type"] == "error":
                pytest.fail(event["message"])

    assert len([event for event in retry_events if event["type"] == "turn"]) == 2
    final_state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert [event["action"] for event in final_state["history"]] == [
        "offer",
        "accept",
    ]
    assert final_state["evaluation"]["agents"]["buyer"]["satisfaction"] == 78
    assert evaluator.calls == 2


def test_websocket_atomic_commit_failure_returns_error_and_can_retry(
    client,
    monkeypatch,
):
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
            return {
                "decision": "accept",
                "agents": {
                    "buyer": {
                        "satisfaction": 78,
                        "concessions_made": 1,
                        "notes": "Validated report metric",
                    },
                },
                "concession_timeline": [],
            }

    configure_agents(
        reasoning_agent=StubReasoner(),
        evaluation_agent=StubEvaluator(),
    )
    session_id = create_session(client)
    history_manager = negotiation_service.orchestrator.history_manager
    original_add_event = history_manager.add_event
    fail_vendor_once = True

    def fail_vendor_commit(**kwargs):
        nonlocal fail_vendor_once
        if kwargs.get("agent_id") == "vendor" and fail_vendor_once:
            fail_vendor_once = False
            raise RuntimeError("simulated atomic commit failure")
        return original_add_event(**kwargs)

    monkeypatch.setattr(history_manager, "add_event", fail_vendor_commit)
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        first_events = []
        while True:
            event = socket.receive_json()
            first_events.append(event)
            if event["type"] == "error":
                assert "simulated atomic commit failure" in event["message"]
                break

    assert len([event for event in first_events if event["type"] == "turn"]) == 1
    failed_state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert len(failed_state["history"]) == 1
    assert failed_state["evaluation"] is None
    assert negotiation_service.orchestrator.get_current_turn(session_id)["id"] == "vendor"

    monkeypatch.setattr(history_manager, "add_event", original_add_event)
    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        retry_events = []
        while True:
            event = socket.receive_json()
            retry_events.append(event)
            if event["type"] == "finished":
                assert event["status"] == "agreement"
                break
            if event["type"] == "error":
                pytest.fail(event["message"])

    assert len([event for event in retry_events if event["type"] == "turn"]) == 2
    final_state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert [event["action"] for event in final_state["history"]] == [
        "offer",
        "accept",
    ]
    assert final_state["evaluation"]["agents"]["buyer"]["satisfaction"] == 78


def test_run_ai_turn_applies_configured_job_offer_compensation_concession(client):
    body = scenario_start_body(client, "job-offer")
    body["strategy"] = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 80000,
            "salary_step": 5000,
        }
    }
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]
    orchestrator = negotiation_service.orchestrator
    orchestrator.record_action(
        session_id,
        agent_id="employer",
        action="offer",
        offer={
            "base_salary": 90000,
            "bonus_percent": 10,
            "joining_bonus": 1000,
            "remote_days": 2,
            "vacation_days": 20,
        },
    )
    state = orchestrator.get_negotiation(session_id)
    candidate = orchestrator.get_current_turn(session_id)
    revision = state["action_revision"]

    class StubEvaluator:
        async def evaluate_offer(self, context):
            return {"decision": "counter", "reasoning": "Revise compensation"}

    class StubReasoner:
        async def generate_turn(self, context):
            return {
                "action": "counter",
                "offer": {
                    "base_salary": 100000,
                    "bonus_percent": 10,
                    "joining_bonus": 1000,
                    "remote_days": 2,
                    "vacation_days": 20,
                },
                "message": "Counteroffer",
                "reasoning": "Move toward candidate goals",
                "stance": "firm",
            }

    result = asyncio.run(
        _run_ai_turn(
            session_id,
            candidate,
            state,
            expected_action_revision=revision,
            agents=(StubReasoner(), StubEvaluator()),
        )
    )
    assert result["event"]["offer"]["base_salary"] == 95000
    assert result["state"]["history"][-1]["offer"]["base_salary"] == 95000


def test_job_offer_repeated_ai_counter_is_committed_as_strategy_rejection(
    client,
    monkeypatch,
):
    body = scenario_start_body(client, "job-offer")
    repeated_offer = {
        "base_salary": 100000,
        "bonus_percent": 10,
        "joining_bonus": 1000,
        "remote_days": 2,
        "vacation_days": 20,
    }
    body["strategy"] = {
        "job_offer": {
            "enabled": True,
            "repeated_offer_outcome": "reject",
        }
    }
    session_id = client.post("/api/negotiations", json=body).json()["session_id"]
    orchestrator = negotiation_service.orchestrator

    with orchestrator.state_manager.mutation_lock(session_id):
        state = orchestrator.get_negotiation(session_id)
        state["current_turn"] = 1
        state["current_offer"] = repeated_offer.copy()
        state["current_offer_agent_id"] = "employer"
        state["action_revision"] = 2
        state["history"] = [
            {
                "round": 1,
                "agent": "Hiring Manager",
                "agent_id": "employer",
                "action": "offer",
                "offer": repeated_offer.copy(),
                "message": "Repeated employer offer",
                "reasoning": None,
                "stance": "firm",
                "timestamp": "2026-12-10T00:00:00Z",
            },
            {
                "round": 1,
                "agent": "Candidate",
                "agent_id": "candidate",
                "action": "counteroffer",
                "offer": repeated_offer.copy(),
                "message": "Repeated candidate counter",
                "reasoning": None,
                "stance": "firm",
                "timestamp": "2026-12-10T00:00:01Z",
            },
        ]

    class StubEvaluator:
        async def evaluate_offer(self, context):
            return {
                "decision": "counter",
                "reasoning": "Evaluator would counter",
            }

    class StubReasoner:
        async def generate_turn(self, context):
            return {
                "action": "counter",
                "offer": repeated_offer.copy(),
                "message": "Repeated candidate counter",
                "reasoning": "Maintain repeated terms",
                "stance": "firm",
            }

    from app.routers import websocket
    monkeypatch.setattr(
        websocket,
        "_get_job_offer_agents",
        lambda: (StubReasoner(), StubEvaluator()),
    )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        events = []
        while True:
            event = socket.receive_json()
            events.append(event)
            if event["type"] == "finished":
                break

    reject_events = [
        event for event in events
        if event["type"] == "turn"
        and event["turn"]["action"] == "reject"
    ]
    assert len(reject_events) == 1
    assert reject_events[0]["turn"]["offer"] is None
    assert events[-1] == {
        "type": "finished",
        "status": "breakdown",
    }

    final_state = orchestrator.get_negotiation(session_id)
    assert final_state["status"] == "rejected"
    assert final_state["history"][-1]["action"] == "reject"
    assert final_state["history"][-1]["offer"] is None


def test_stale_ai_response_retries_from_latest_rest_turn_snapshot(client, monkeypatch):
    provider_started = Event()
    resume_provider = Event()
    websocket_events = observe_websocket_events(monkeypatch)
    existing_evaluation = {
        "agents": {
            "buyer": {
                "satisfaction": 25,
                "concessions_made": 0,
                "notes": "Existing metrics",
            },
        },
        "concession_timeline": [],
    }

    class StubReasoner:
        def __init__(self):
            self.calls = 0

        async def generate_turn(self, context):
            self.calls += 1
            assert context["agent"]["id"] == "buyer"
            if self.calls == 1:
                assert context["current_offer"]["unit_price"] == 105
                provider_started.set()
                resumed = await asyncio.to_thread(resume_provider.wait, 10)
                if not resumed:
                    raise TimeoutError("Test did not resume the AI provider")
                return valid_vendor_turn("reject", None, "Stale AI rejection")
            assert self.calls == 2
            assert context["current_offer"]["unit_price"] == 115
            return valid_vendor_turn("reject", None, "Fresh AI rejection")

    class StubEvaluator:
        def __init__(self):
            self.calls = 0

        async def evaluate_offer(self, context):
            self.calls += 1
            if self.calls == 1:
                assert context["current_offer"]["unit_price"] == 105
                satisfaction = 99
            else:
                assert self.calls == 2
                assert context["current_offer"]["unit_price"] == 115
                satisfaction = 88
            return {
                "decision": "reject",
                "agents": {
                    "buyer": {
                        "satisfaction": satisfaction,
                        "concessions_made": 2,
                        "notes": f"Evaluation {self.calls}",
                    },
                    "vendor": {
                        "satisfaction": 50,
                        "concessions_made": 1,
                        "notes": None,
                    },
                },
                "concession_timeline": [],
            }

    reasoner = StubReasoner()
    evaluator = StubEvaluator()
    configure_agents(
        reasoning_agent=reasoner,
        evaluation_agent=evaluator,
    )
    session_id = create_session(client, max_rounds=5)
    orchestrator = negotiation_service.orchestrator
    orchestrator.record_action(
        session_id,
        agent_id="buyer",
        action="offer",
        offer=TEST_VENDOR_OFFER.copy(),
    )
    orchestrator.record_ai_action(
        session_id,
        agent_id="vendor",
        action="counter",
        offer={**TEST_VENDOR_OFFER, "unit_price": 105},
        evaluation=existing_evaluation,
        expected_action_revision=1,
    )
    assert orchestrator.get_negotiation(session_id)["action_revision"] == 2

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        while True:
            event = socket.receive_json()
            if event["type"] == "error":
                pytest.fail(event["message"])
            if event["type"] == "thinking":
                assert event["agent_id"] == "buyer"
                break

        event_marker = len(websocket_events)
        assert provider_started.wait(timeout=5)
        buyer_response = client.post(
            f"/api/negotiations/{session_id}/turn",
            json={
                "agent_id": "buyer",
                "action": "counter",
                "offer": {**TEST_VENDOR_OFFER, "unit_price": 112},
                "message": "REST action while AI is pending",
            },
        )
        assert buyer_response.status_code == 200, buyer_response.text

        vendor_response = client.post(
            f"/api/negotiations/{session_id}/turn",
            json={
                "agent_id": "vendor",
                "action": "counter",
                "offer": {**TEST_VENDOR_OFFER, "unit_price": 115},
                "message": "Second REST action",
            },
        )
        assert vendor_response.status_code == 200, vendor_response.text

        after_rest = orchestrator.get_negotiation(session_id)
        assert after_rest["action_revision"] == 4
        assert after_rest["current_offer"]["unit_price"] == 115
        assert orchestrator.get_current_turn(session_id)["id"] == "buyer"

        resume_provider.set()
        while True:
            event = socket.receive_json()
            if event["type"] == "finished":
                assert event["status"] == "breakdown"
                break

    response_events = websocket_events[event_marker:]
    assert [event["type"] for event in response_events] == [
        "thinking",
        "turn",
        "metrics",
        "finished",
    ]
    assert response_events[-1]["status"] == "breakdown"
    assert len([event for event in response_events if event["type"] == "turn"]) == 1
    final_state = orchestrator.get_negotiation(session_id)
    assert [event["message"] for event in final_state["history"][-1:]] == [
        "Fresh AI rejection",
    ]
    assert all(
        event["message"] != "Stale AI rejection"
        for event in final_state["history"]
    )
    assert len(final_state["history"]) == 5
    assert final_state["current_offer"] == after_rest["current_offer"]
    assert final_state["current_offer_agent_id"] == after_rest["current_offer_agent_id"]
    assert final_state["status"] == "rejected"
    assert final_state["evaluation"]["agents"]["buyer"]["satisfaction"] == 88
    assert final_state["evaluation"] != existing_evaluation
    assert final_state["action_revision"] == 5
    assert reasoner.calls == evaluator.calls == 2
    assert sum(event["type"] == "finished" for event in websocket_events) == 1


def test_stale_ai_retry_exhaustion_recovers_from_fresh_reconnect(
    client,
    monkeypatch,
):
    provider_started = [Event(), Event()]
    resume_provider = [Event(), Event()]
    existing_evaluation = {
        "agents": {
            "buyer": {
                "satisfaction": 25,
                "concessions_made": 0,
                "notes": "Existing metrics",
            },
        },
        "concession_timeline": [],
    }

    class StubReasoner:
        def __init__(self):
            self.calls = 0

        async def generate_turn(self, context):
            call = self.calls
            self.calls += 1
            agent_id = context["agent"]["id"]
            if call < 2:
                assert agent_id == "buyer"
                provider_started[call].set()
                resumed = await asyncio.to_thread(resume_provider[call].wait, 10)
                if not resumed:
                    raise TimeoutError("Test did not resume the AI provider")
                return valid_vendor_turn(
                    "counter",
                    {**TEST_VENDOR_OFFER, "unit_price": 120 + call},
                    f"Stale AI counter {call}",
                )
            if agent_id == "buyer":
                assert context["current_offer"]["unit_price"] == 117
                return valid_vendor_turn(
                    "counter",
                    {**TEST_VENDOR_OFFER, "unit_price": 118},
                    "Fresh AI counter after reconnect",
                )
            assert agent_id == "vendor"
            assert context["current_offer"]["unit_price"] == 118
            return valid_vendor_turn("accept", None, "Fresh AI acceptance")

    class StubEvaluator:
        async def evaluate_offer(self, context):
            decision = (
                "counter"
                if context["agent"]["id"] == "buyer"
                else "accept"
            )
            return {
                "decision": decision,
                "agents": {
                    "buyer": {
                        "satisfaction": 78,
                        "concessions_made": 2,
                        "notes": "Fresh evaluation",
                    },
                    "vendor": {
                        "satisfaction": 82,
                        "concessions_made": 1,
                        "notes": "Fresh evaluation",
                    },
                },
                "concession_timeline": [],
            }

    reasoner = StubReasoner()
    configure_agents(
        reasoning_agent=reasoner,
        evaluation_agent=StubEvaluator(),
    )
    websocket_events = observe_websocket_events(monkeypatch)
    session_id = create_session(client, max_rounds=8)
    orchestrator = negotiation_service.orchestrator
    orchestrator.record_action(
        session_id,
        agent_id="buyer",
        action="offer",
        offer=TEST_VENDOR_OFFER.copy(),
    )
    orchestrator.record_ai_action(
        session_id,
        agent_id="vendor",
        action="counter",
        offer={**TEST_VENDOR_OFFER, "unit_price": 105},
        evaluation=existing_evaluation,
        expected_action_revision=1,
    )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        while socket.receive_json()["type"] != "thinking":
            pass

        event_marker = len(websocket_events)
        assert provider_started[0].wait(timeout=5)

        for cycle, buyer_price, vendor_price in (
            (0, 112, 115),
            (1, 116, 117),
        ):
            buyer_response = client.post(
                f"/api/negotiations/{session_id}/turn",
                json={
                    "agent_id": "buyer",
                    "action": "counter",
                    "offer": {**TEST_VENDOR_OFFER, "unit_price": buyer_price},
                    "message": f"REST buyer action {cycle}",
                },
            )
            assert buyer_response.status_code == 200, buyer_response.text
            vendor_response = client.post(
                f"/api/negotiations/{session_id}/turn",
                json={
                    "agent_id": "vendor",
                    "action": "counter",
                    "offer": {**TEST_VENDOR_OFFER, "unit_price": vendor_price},
                    "message": f"REST vendor action {cycle}",
                },
            )
            assert vendor_response.status_code == 200, vendor_response.text

            resume_provider[cycle].set()
            if cycle == 0:
                assert socket.receive_json()["type"] == "thinking"
                assert provider_started[1].wait(timeout=5)

        while True:
            event = socket.receive_json()
            if event["type"] == "error":
                assert "stale" in event["message"].lower()
                assert event["recoverable"] is True
                break

    response_events = websocket_events[event_marker:]
    assert [event["type"] for event in response_events] == [
        "thinking",
        "error",
    ]
    assert reasoner.calls == 2
    assert not any(event["type"] == "turn" for event in response_events)
    after_exhaustion = orchestrator.get_negotiation(session_id)
    assert after_exhaustion["status"] == "active"
    assert after_exhaustion["action_revision"] == 6
    assert len(after_exhaustion["history"]) == 6
    assert after_exhaustion["current_offer"]["unit_price"] == 117
    assert after_exhaustion["evaluation"] == existing_evaluation
    assert all(
        not entry["message"].startswith("Stale AI counter")
        for entry in after_exhaustion["history"]
    )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        replay_events = []
        while True:
            event = socket.receive_json()
            replay_events.append(event)
            if event["type"] == "thinking":
                assert event["agent_id"] == "buyer"
                break

        resumed_events = []
        while True:
            event = socket.receive_json()
            resumed_events.append(event)
            if event["type"] == "finished":
                assert event["status"] == "agreement"
                break
            if event["type"] == "error":
                pytest.fail(event["message"])

    assert len([event for event in replay_events if event["type"] == "turn"]) == 6
    assert [event["type"] for event in resumed_events] == [
        "turn",
        "metrics",
        "thinking",
        "turn",
        "metrics",
        "finished",
    ]
    assert resumed_events[0]["turn"]["message"] == (
        "Fresh AI counter after reconnect"
    )
    assert resumed_events[3]["turn"]["message"] == "Fresh AI acceptance"
    final_state = orchestrator.get_negotiation(session_id)
    assert final_state["status"] == "agreement"
    assert final_state["action_revision"] == 8
    assert len(final_state["history"]) == 8
    assert final_state["current_offer"]["unit_price"] == 118
    assert final_state["evaluation"]["agents"]["vendor"]["satisfaction"] == 82
    assert all(
        not entry["message"].startswith("Stale AI counter")
        for entry in final_state["history"]
    )
    assert reasoner.calls == 4


def test_stale_ai_response_emits_terminal_event_after_rest_accept(
    client,
    monkeypatch,
):
    provider_started = Event()
    resume_provider = Event()
    websocket_events = observe_websocket_events(monkeypatch)
    existing_evaluation = {
        "agents": {
            "buyer": {
                "satisfaction": 25,
                "concessions_made": 0,
                "notes": "Existing metrics",
            },
        },
        "concession_timeline": [],
    }

    class StubReasoner:
        async def generate_turn(self, context):
            assert context["agent"]["id"] == "buyer"
            provider_started.set()
            resumed = await asyncio.to_thread(resume_provider.wait, 10)
            if not resumed:
                raise TimeoutError("Test did not resume the AI provider")
            return valid_vendor_turn(
                "counter",
                {**TEST_VENDOR_OFFER, "unit_price": 120},
                "Stale AI counteroffer",
            )

    class StubEvaluator:
        async def evaluate_offer(self, context):
            return {
                "decision": "counter",
                "agents": {
                    "buyer": {
                        "satisfaction": 99,
                        "concessions_made": 2,
                        "notes": "Stale evaluation",
                    },
                    "vendor": {
                        "satisfaction": 50,
                        "concessions_made": 1,
                        "notes": None,
                    },
                },
                "concession_timeline": [],
            }

    configure_agents(
        reasoning_agent=StubReasoner(),
        evaluation_agent=StubEvaluator(),
    )
    session_id = create_session(client, max_rounds=5)
    orchestrator = negotiation_service.orchestrator
    orchestrator.record_action(
        session_id,
        agent_id="buyer",
        action="offer",
        offer=TEST_VENDOR_OFFER.copy(),
    )
    orchestrator.record_ai_action(
        session_id,
        agent_id="vendor",
        action="counter",
        offer={**TEST_VENDOR_OFFER, "unit_price": 105},
        evaluation=existing_evaluation,
        expected_action_revision=1,
    )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        while True:
            event = socket.receive_json()
            if event["type"] == "error":
                pytest.fail(event["message"])
            if event["type"] == "thinking":
                assert event["agent_id"] == "buyer"
                break

        assert provider_started.wait(timeout=5)
        response = client.post(
            f"/api/negotiations/{session_id}/turn",
            json={
                "agent_id": "buyer",
                "action": "accept",
                "offer": None,
                "message": "Accept the vendor's offer",
            },
        )
        assert response.status_code == 200, response.text

        terminal_state = orchestrator.get_negotiation(session_id)
        assert terminal_state["status"] == "agreement"
        assert terminal_state["action_revision"] == 3
        assert terminal_state["evaluation"] == existing_evaluation

        resume_provider.set()
        response_events = []
        while True:
            event = socket.receive_json()
            response_events.append(event)
            if event["type"] == "finished":
                break

    assert [event["type"] for event in response_events] == [
        "error",
        "finished",
    ]
    assert "stale" in response_events[0]["message"].lower()
    assert response_events[1]["status"] == "agreement"

    final_state = orchestrator.get_negotiation(session_id)
    assert final_state["history"] == terminal_state["history"]
    assert final_state["current_offer"] == terminal_state["current_offer"]
    assert final_state["status"] == "agreement"
    assert final_state["evaluation"] == existing_evaluation
    assert final_state["action_revision"] == 3
    assert not any(event["type"] == "turn" for event in response_events)
    assert sum(event["type"] == "finished" for event in websocket_events) == 1


@pytest.mark.parametrize(
    ("rest_action", "max_rounds", "expected_status", "terminal_types"),
    [
        ("reject", 5, "rejected", ["finished"]),
        ("counter", 2, "deadlock", ["deadlock", "finished"]),
    ],
)
def test_stale_ai_response_emits_rest_rejection_and_deadlock_events(
    client,
    monkeypatch,
    rest_action,
    max_rounds,
    expected_status,
    terminal_types,
):
    provider_started = Event()
    resume_provider = Event()
    websocket_events = observe_websocket_events(monkeypatch)

    class StubReasoner:
        async def generate_turn(self, context):
            assert context["agent"]["id"] == "buyer"
            provider_started.set()
            resumed = await asyncio.to_thread(resume_provider.wait, 10)
            if not resumed:
                raise TimeoutError("Test did not resume the AI provider")
            if rest_action == "reject":
                return valid_vendor_turn("reject", None, "Stale rejection")
            return valid_vendor_turn(
                "counter",
                {**TEST_VENDOR_OFFER, "unit_price": 120},
                "Stale counteroffer",
            )

    class StubEvaluator:
        async def evaluate_offer(self, context):
            return {
                "decision": "reject" if rest_action == "reject" else "counter",
                "agents": {
                    "buyer": {
                        "satisfaction": 99,
                        "concessions_made": 2,
                        "notes": "Stale evaluation",
                    },
                },
                "concession_timeline": [],
            }

    configure_agents(
        reasoning_agent=StubReasoner(),
        evaluation_agent=StubEvaluator(),
    )
    session_id = create_session(client, max_rounds=max_rounds)
    orchestrator = negotiation_service.orchestrator
    orchestrator.record_action(
        session_id,
        agent_id="buyer",
        action="offer",
        offer=TEST_VENDOR_OFFER.copy(),
    )
    orchestrator.record_ai_action(
        session_id,
        agent_id="vendor",
        action="counter",
        offer={**TEST_VENDOR_OFFER, "unit_price": 105},
        expected_action_revision=1,
    )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        while True:
            event = socket.receive_json()
            if event["type"] == "error":
                pytest.fail(event["message"])
            if event["type"] == "thinking":
                break

        assert provider_started.wait(timeout=5)
        if rest_action == "reject":
            response = client.post(
                f"/api/negotiations/{session_id}/turn",
                json={
                    "agent_id": "buyer",
                    "action": "reject",
                    "offer": None,
                    "message": "Reject the offer",
                },
            )
        else:
            first_response = client.post(
                f"/api/negotiations/{session_id}/turn",
                json={
                    "agent_id": "buyer",
                    "action": "counter",
                    "offer": {**TEST_VENDOR_OFFER, "unit_price": 108},
                    "message": "Buyer counteroffer",
                },
            )
            assert first_response.status_code == 200, first_response.text
            response = client.post(
                f"/api/negotiations/{session_id}/turn",
                json={
                    "agent_id": "vendor",
                    "action": "counter",
                    "offer": {**TEST_VENDOR_OFFER, "unit_price": 110},
                    "message": "Final counteroffer",
                },
            )
        assert response.status_code == 200, response.text

        terminal_state = orchestrator.get_negotiation(session_id)
        assert terminal_state["status"] == expected_status
        assert terminal_state["evaluation"] is None

        resume_provider.set()
        response_events = []
        while True:
            event = socket.receive_json()
            response_events.append(event)
            if event["type"] == "finished":
                break

    assert [event["type"] for event in response_events] == [
        "error",
        *terminal_types,
    ]
    assert "stale" in response_events[0]["message"].lower()
    if expected_status == "deadlock":
        assert response_events[1]["message"] == (
            "Maximum rounds reached without agreement"
        )
    assert response_events[-1]["status"] == (
        "deadlock" if expected_status == "deadlock" else "breakdown"
    )
    assert sum(event["type"] == "deadlock" for event in websocket_events) == (
        1 if expected_status == "deadlock" else 0
    )
    assert sum(event["type"] == "finished" for event in websocket_events) == 1

    final_state = orchestrator.get_negotiation(session_id)
    assert final_state["history"] == terminal_state["history"]
    assert final_state["status"] == expected_status
    assert final_state["evaluation"] is None
    assert final_state["action_revision"] == terminal_state["action_revision"]
    assert not any(event["type"] == "turn" for event in response_events)


def test_rest_terminal_action_notifies_websocket_waiting_for_human(client, monkeypatch):
    websocket_events = observe_websocket_events(monkeypatch)
    session_id = create_session(
        client,
        mode="practice",
        user_agent_id="buyer",
        max_rounds=5,
    )
    orchestrator = negotiation_service.orchestrator

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": "buyer",
        }

        response = client.post(
            f"/api/negotiations/{session_id}/turn",
            json={
                "agent_id": "buyer",
                "action": "reject",
                "offer": None,
                "message": "End negotiation through REST",
            },
        )
        assert response.status_code == 200, response.text
        finished_event = socket.receive_json()
        assert finished_event == {
            "type": "finished",
            "status": "breakdown",
        }

    final_state = orchestrator.get_negotiation(session_id)
    assert final_state["status"] == "rejected"
    assert final_state["action_revision"] == 1
    assert [event["message"] for event in final_state["history"]] == [
        "End negotiation through REST",
    ]
    assert [event["type"] for event in websocket_events].count("finished") == 1
    assert not any(event["type"] == "turn" for event in websocket_events)


def test_rest_turn_change_rejects_stale_human_input(client, monkeypatch):
    websocket_events = observe_websocket_events(monkeypatch)
    session_id = create_session(
        client,
        mode="practice",
        user_agent_id="buyer",
        max_rounds=5,
    )
    orchestrator = negotiation_service.orchestrator

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": "buyer",
        }

        response = client.post(
            f"/api/negotiations/{session_id}/turn",
            json={
                "agent_id": "buyer",
                "action": "counter",
                "offer": {**TEST_VENDOR_OFFER, "unit_price": 105},
                "message": "REST action changed turn ownership",
            },
        )
        assert response.status_code == 200, response.text

        try:
            socket.send_json(
                {
                    "type": "human_turn",
                    "client_action_id": "stale-human-action",
                    "action": "reject",
                    "offer": None,
                    "message": "Must not be applied to the vendor",
                }
            )
        except (RuntimeError, WebSocketDisconnect):
            pass

        stale_event = socket.receive_json()
        assert stale_event["type"] == "error"
        assert stale_event["recoverable"] is True
        assert stale_event["agent_id"] == "buyer"

    final_state = orchestrator.get_negotiation(session_id)
    assert final_state["status"] == "active"
    assert final_state["action_revision"] == 1
    assert len(final_state["history"]) == 1
    assert final_state["history"][0]["message"] == (
        "REST action changed turn ownership"
    )
    assert "stale-human-action" not in final_state["processed_client_actions"]
    assert [event["type"] for event in websocket_events].count("error") == 1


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


@pytest.mark.parametrize(
    ("scenario_id", "agent_id", "strategy", "offer", "private_value"),
    PRIVATE_PROPOSAL_CASES + PRIVATE_BOUNDARY_PROPOSAL_CASES,
)
def test_rest_rejects_private_reservation_proposals_without_publishing_them(
    client,
    caplog,
    scenario_id,
    agent_id,
    strategy,
    offer,
    private_value,
):
    session_id, before = start_private_proposal_session(
        client,
        scenario_id,
        agent_id,
        strategy,
        "practice",
    )

    response = client.post(
        f"/api/negotiations/{session_id}/turn",
        json={"agent_id": agent_id, "action": "offer", "offer": offer},
    )

    assert response.status_code == 400
    assert str(private_value) not in response.text
    assert "configured negotiation constraint" in response.text
    assert "event=private_strategy_action_rejected" in caplog.text
    assert str(private_value) not in caplog.text
    assert_private_rejection_did_not_mutate(
        client,
        session_id,
        before,
        private_value,
    )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        replayed = [
            socket.receive_json()
            for _ in range(len(before["history"]))
        ]
        assert all(event["type"] == "turn" for event in replayed)
        assert socket.receive_json()["type"] == "metrics"
        awaiting = socket.receive_json()
        assert awaiting == {"type": "awaiting_human", "agent_id": agent_id}
        assert str(private_value) not in str([*replayed, awaiting])


@pytest.mark.parametrize(
    ("scenario_id", "agent_id", "strategy", "offer", "private_value"),
    PRIVATE_PROPOSAL_CASES + PRIVATE_BOUNDARY_PROPOSAL_CASES,
)
def test_human_websocket_rejects_private_reservation_proposals_without_publishing_them(
    client,
    caplog,
    scenario_id,
    agent_id,
    strategy,
    offer,
    private_value,
):
    session_id, before = start_private_proposal_session(
        client,
        scenario_id,
        agent_id,
        strategy,
        "practice",
    )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        replayed = [
            socket.receive_json()
            for _ in range(len(before["history"]))
        ]
        assert all(event["type"] == "turn" for event in replayed)
        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": agent_id,
        }
        socket.send_json({
            "type": "human_turn",
            "client_action_id": "private-bound-rejection",
            "action": "offer",
            "offer": offer,
        })
        error = socket.receive_json()
        assert error["type"] == "error"
        assert error["recoverable"] is True
        assert str(private_value) not in error["message"]

    assert "event=private_strategy_action_rejected" in caplog.text
    assert str(private_value) not in caplog.text
    assert_private_rejection_did_not_mutate(
        client,
        session_id,
        before,
        private_value,
    )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        replayed = [
            socket.receive_json()
            for _ in range(len(before["history"]))
        ]
        assert all(event["type"] == "turn" for event in replayed)
        assert socket.receive_json()["type"] == "metrics"
        awaiting = socket.receive_json()
        assert awaiting == {"type": "awaiting_human", "agent_id": agent_id}
        assert str(private_value) not in str([*replayed, awaiting])


@pytest.mark.parametrize(
    ("scenario_id", "agent_id", "strategy", "offer", "private_value"),
    PRIVATE_PROPOSAL_CASES + PRIVATE_BOUNDARY_PROPOSAL_CASES,
)
def test_ai_websocket_rejects_private_reservation_proposals_without_publishing_them(
    client,
    caplog,
    monkeypatch,
    scenario_id,
    agent_id,
    strategy,
    offer,
    private_value,
):
    class StubReasoner:
        async def generate_turn(self, context):
            return valid_vendor_turn(
                "offer",
                offer,
                "Propose the generated terms.",
            )

    class StubEvaluator:
        async def evaluate_offer(self, context):
            return {"decision": "counter", "reasoning": "Revise the proposal."}

    from app.routers import websocket as websocket_module

    monkeypatch.setattr(
        websocket_module,
        "_get_ai_agents",
        lambda state: (StubReasoner(), StubEvaluator()),
    )
    session_id, before = start_private_proposal_session(
        client,
        scenario_id,
        agent_id,
        strategy,
        "simulation",
    )

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        events = []
        while not events or events[-1]["type"] != "error":
            events.append(socket.receive_json())

    assert str(private_value) not in str(events)
    assert "event=private_strategy_action_rejected" in caplog.text
    assert str(private_value) not in caplog.text
    assert_private_rejection_did_not_mutate(
        client,
        session_id,
        before,
        private_value,
    )


def test_rest_wrapped_private_validation_error_is_redacted_from_response_and_logs(
    client,
    caplog,
    monkeypatch,
):
    from app.routers import negotiation as negotiation_router
    from app.services.strategy_service import PrivateStrategyValidationError

    session_id = create_session(client)
    secret = "WRAPPED_PRIVATE_LIMIT_987654"

    def raise_wrapped_private_error(*args, **kwargs):
        try:
            raise PrivateStrategyValidationError(f"private threshold {secret}")
        except PrivateStrategyValidationError as cause:
            raise RuntimeError("wrapped action validation failure") from cause

    monkeypatch.setattr(
        negotiation_router,
        "submit_action",
        raise_wrapped_private_error,
    )
    response = client.post(
        f"/api/negotiations/{session_id}/turn",
        json={"agent_id": "buyer", "action": "offer", "offer": TEST_VENDOR_OFFER},
    )

    assert response.status_code == 400
    assert secret not in response.text
    assert secret not in caplog.text
    assert "event=private_strategy_action_rejected" in caplog.text


def test_ai_websocket_wrapped_private_validation_error_is_redacted_from_logs(
    client,
    caplog,
    monkeypatch,
):
    from app.routers import websocket as websocket_module
    from app.services.strategy_service import PrivateStrategyValidationError

    class StubReasoner:
        async def generate_turn(self, context):
            return valid_vendor_turn("reject", None, "No action.")

    class StubEvaluator:
        async def evaluate_offer(self, context):
            return {"decision": "reject", "reasoning": "No offer."}

    def raise_wrapped_private_error(*args, **kwargs):
        try:
            raise PrivateStrategyValidationError(
                "private threshold WRAPPED_AI_PRIVATE_LIMIT_246810"
            )
        except PrivateStrategyValidationError as cause:
            raise RuntimeError("wrapped AI validation failure") from cause

    monkeypatch.setattr(
        websocket_module,
        "_get_ai_agents",
        lambda state: (StubReasoner(), StubEvaluator()),
    )
    monkeypatch.setattr(
        websocket_module,
        "_run_ai_turn",
        raise_wrapped_private_error,
    )
    session_id = create_session(client)

    with client.websocket_connect(f"/ws/negotiations/{session_id}") as socket:
        socket.send_json({"type": "start"})
        events = []
        while not events or events[-1]["type"] != "error":
            events.append(socket.receive_json())

    assert "WRAPPED_AI_PRIVATE_LIMIT_246810" not in str(events)
    assert "WRAPPED_AI_PRIVATE_LIMIT_246810" not in caplog.text
    assert "event=private_strategy_action_rejected" in caplog.text
    state = negotiation_service.orchestrator.get_negotiation(session_id)
    assert state["history"] == []
    assert state["action_revision"] == 0


def test_rest_unexpected_private_action_error_logs_only_safe_metadata(
    client,
    caplog,
    monkeypatch,
):
    from app.routers import negotiation as negotiation_router

    secret = "REST_PRIVATE_EXCEPTION_SENTINEL_593817"
    strategy = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 123456,
        }
    }
    session_id, before = start_private_proposal_session(
        client,
        "job-offer",
        "candidate",
        strategy,
        "practice",
    )

    def fail_action(*args, **kwargs):
        raise RuntimeError(secret)

    monkeypatch.setattr(negotiation_router, "submit_action", fail_action)
    response = client.post(
        f"/api/negotiations/{session_id}/turn",
        json={
            "agent_id": "candidate",
            "action": "offer",
            "offer": {
                "base_salary": 130000,
                "bonus_percent": 10,
                "joining_bonus": 1000,
                "remote_days": 2,
                "vacation_days": 20,
            },
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"
    assert secret not in response.text
    assert secret not in caplog.text
    assert "event=rest_negotiation_action_failed" in caplog.text
    assert f"negotiation_id={session_id}" in caplog.text
    assert "scenario_id=job-offer" in caplog.text
    assert "agent_id=candidate" in caplog.text
    assert "error_category=RuntimeError" in caplog.text
    after = negotiation_service.orchestrator.get_negotiation(session_id)
    assert after["history"] == before["history"]
    assert after["action_revision"] == before["action_revision"]


def test_human_websocket_unexpected_private_error_logs_only_safe_metadata(
    client,
    caplog,
    monkeypatch,
):
    from app.routers import websocket as websocket_module

    secret = "HUMAN_PRIVATE_EXCEPTION_SENTINEL_684205"
    strategy = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 123456,
        }
    }
    session_id, before = start_private_proposal_session(
        client,
        "job-offer",
        "candidate",
        strategy,
        "practice",
    )
    before_history = list(before["history"])
    before_revision = before["action_revision"]

    def fail_action(*args, **kwargs):
        raise RuntimeError(secret)

    monkeypatch.setattr(
        websocket_module.orchestrator,
        "record_action",
        fail_action,
    )
    with client.websocket_connect(
        f"/ws/negotiations/{session_id}"
    ) as socket:
        socket.send_json({"type": "start"})
        for _ in range(len(before_history)):
            socket.receive_json()
        socket.receive_json()
        awaiting = socket.receive_json()
        assert awaiting == {
            "type": "awaiting_human",
            "agent_id": "candidate",
        }
        socket.send_json({
            "type": "human_turn",
            "client_action_id": "private-unexpected-failure",
            "action": "offer",
            "offer": {
                "base_salary": 130000,
                "bonus_percent": 10,
                "joining_bonus": 1000,
                "remote_days": 2,
                "vacation_days": 20,
            },
        })
        error = socket.receive_json()

    assert error["type"] == "error"
    assert error["message"] == "Negotiation stream failed"
    assert secret not in error["message"]
    assert secret not in caplog.text
    assert "event=websocket_unexpected_failure" in caplog.text
    assert f"negotiation_id={session_id}" in caplog.text
    assert "scenario_id=job-offer" in caplog.text
    assert "agent_id=candidate" in caplog.text
    assert "error_category=RuntimeError" in caplog.text
    after = negotiation_service.orchestrator.get_negotiation(session_id)
    assert after["history"] == before_history
    assert after["action_revision"] == before_revision


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
def test_ai_websocket_unexpected_private_error_logs_only_safe_metadata(
    client,
    caplog,
    monkeypatch,
    error_type,
):
    from app.routers import websocket as websocket_module

    secret = "AI_PRIVATE_EXCEPTION_SENTINEL_795316"
    strategy = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 123456,
        }
    }
    session_id, before = start_private_proposal_session(
        client,
        "job-offer",
        "candidate",
        strategy,
        "simulation",
    )
    before_history = list(before["history"])
    before_revision = before["action_revision"]

    def fail_ai_turn(*args, **kwargs):
        raise error_type(secret)

    monkeypatch.setattr(
        websocket_module,
        "_get_ai_agents",
        lambda state: (object(), object()),
    )
    monkeypatch.setattr(
        websocket_module,
        "_run_ai_turn",
        fail_ai_turn,
    )
    with client.websocket_connect(
        f"/ws/negotiations/{session_id}"
    ) as socket:
        socket.send_json({"type": "start"})
        events = []
        while not events or events[-1]["type"] != "error":
            events.append(socket.receive_json())

    error = events[-1]
    assert error["message"] == "AI turn failed. See server logs for details."
    assert secret not in str(events)
    assert secret not in caplog.text
    assert "event=websocket_ai_turn_failed" in caplog.text
    assert f"negotiation_id={session_id}" in caplog.text
    assert "scenario_id=job-offer" in caplog.text
    assert "agent_id=candidate" in caplog.text
    assert f"error_category={error_type.__name__}" in caplog.text
    after = negotiation_service.orchestrator.get_negotiation(session_id)
    assert after["history"] == before_history
    assert after["action_revision"] == before_revision


@pytest.mark.parametrize(
    ("operation", "handler", "event"),
    [
        ("start", "start_negotiation", "negotiation_start_failed"),
        ("create", "start_frontend_negotiation", "negotiation_create_failed"),
        ("transcript", "get_frontend_transcript", "negotiation_transcript_failed"),
        ("report", "get_frontend_report", "negotiation_report_failed"),
        ("history", "get_frontend_transcript", "negotiation_history_failed"),
        ("current-turn", "get_frontend_current_turn", "negotiation_current_turn_failed"),
        ("state", "get_frontend_session", "negotiation_state_failed"),
    ],
)
def test_unexpected_rest_failures_log_only_safe_metadata(
    client,
    caplog,
    monkeypatch,
    operation,
    handler,
    event,
):
    from app.routers import negotiation as negotiation_router

    secret = f"REST_PRIVATE_FAILURE_SENTINEL_{operation.upper()}_482917"

    def fail(*args, **kwargs):
        raise RuntimeError(secret)

    private_strategy = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 123456.75,
        }
    }
    session_id = None
    if operation in {"transcript", "report", "history", "current-turn", "state"}:
        body = scenario_start_body(client, "job-offer")
        body["strategy"] = private_strategy
        session_id = client.post("/api/negotiations", json=body).json()["session_id"]
        path = f"/api/negotiations/{session_id}"
        if operation in {"transcript", "history", "report", "current-turn"}:
            path = f"{path}/{operation}"
        monkeypatch.setattr(negotiation_router, handler, fail)
        caplog.clear()
        response = client.get(path)
    elif operation == "start":
        monkeypatch.setattr(negotiation_router, handler, fail)
        caplog.clear()
        response = client.post(
            "/api/negotiations/start",
            json={
                "scenario": "job-offer",
                "mode": "sim",
                "agents": [
                    {"id": "employer", "name": "Employer"},
                    {"id": "candidate", "name": "Candidate"},
                ],
                "strategy": private_strategy,
            },
        )
    else:
        body = scenario_start_body(client, "job-offer")
        body["strategy"] = private_strategy
        monkeypatch.setattr(negotiation_router, handler, fail)
        caplog.clear()
        response = client.post("/api/negotiations", json=body)

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"
    assert secret not in response.text
    assert secret not in caplog.text
    assert f"event={event}" in caplog.text
    assert "error_category=RuntimeError" in caplog.text
    if session_id:
        assert f"negotiation_id={session_id}" in caplog.text
    else:
        assert "negotiation_id=unknown" in caplog.text
