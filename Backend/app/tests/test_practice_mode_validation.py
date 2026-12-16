import pytest
from fastapi.testclient import TestClient

from app.integrations.agents import configure_agents
from app.orchestrator.agent import OrchestratorAgent
from app.routers.websocket import _session_drivers
from app.services import negotiation_service
from main import app
from app.integrations.agents import configure_agents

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


@pytest.mark.parametrize(
    "scenario_id",
    ["vendor-pricing", "job-offer", "project-budget"],
)
def test_practice_mode_session_creation_for_all_scenarios(client, scenario_id):
    scenario = client.get(f"/api/scenarios/{scenario_id}").json()

    parameters = {}
    for definition in scenario["parameters"]:
        if definition["required"]:
            parameters[definition["key"]] = (
                500000 if definition["type"] == "number" else "Test context"
            )

    agents = [
        {
            "id": agent["id"],
            "name": agent["name"],
            "goals": agent["goals"],
            "personality": agent["personality"],
        }
        for agent in scenario["agents"]
    ]

    human_agent_id = agents[0]["id"]

    response = client.post(
        "/api/negotiations",
        json={
            "scenario_id": scenario_id,
            "mode": "practice",
            "user_agent_id": human_agent_id,
            "max_rounds": scenario["default_max_rounds"],
            "parameters": parameters,
            "agents": agents,
        },
    )

    assert response.status_code == 200, response.text

    session_id = response.json()["session_id"]
    session = client.get(f"/api/negotiations/{session_id}").json()

    assert session["mode"] == "practice"
    assert session["user_agent_id"] == human_agent_id
    assert (
        negotiation_service.orchestrator.get_current_turn(session_id)["id"]
        == human_agent_id
    )

    from app.integrations.agents import configure_agents


VENDOR_OFFER = {
    "unit_price": 100,
    "quantity": 10,
    "delivery_days": 10,
    "payment_terms_days": 30,
    "warranty_months": 12,
}


def test_practice_mode_human_to_ai_to_human_cycle(client):
    evaluator_contexts = []
    reasoning_contexts = []

    class StubEvaluator:
        async def evaluate_offer(self, context):
            evaluator_contexts.append(context)
            return {"decision": "counter"}

    class StubReasoner:
        async def generate_turn(self, context):
            reasoning_contexts.append(context)
            return {
                "action": "counter",
                "offer": {**VENDOR_OFFER, "unit_price": 110},
                "message": "Vendor counteroffer",
            }

    configure_agents(
        reasoning_agent=StubReasoner(),
        evaluation_agent=StubEvaluator(),
    )

    response = client.post(
        "/api/negotiations",
        json={
            "scenario_id": "vendor-pricing",
            "mode": "practice",
            "user_agent_id": "buyer",
            "max_rounds": 3,
            "parameters": {
                "product": "laptops",
                "quantity": 10,
            },
            "agents": [
                {
                    "id": "buyer",
                    "name": "Buyer",
                    "goals": ["Price"],
                    "personality": "collaborative",
                },
                {
                    "id": "vendor",
                    "name": "Vendor",
                    "goals": ["Margin"],
                    "personality": "aggressive",
                },
            ],
        },
    )

    assert response.status_code == 200, response.text
    session_id = response.json()["session_id"]

    with client.websocket_connect(
        f"/ws/negotiations/{session_id}"
    ) as socket:
        socket.send_json({"type": "start"})

        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": "buyer",
        }

        socket.send_json({
            "type": "human_turn",
            "client_action_id": "practice-human-1",
            "action": "offer",
            "message": "Initial buyer offer",
            "offer": VENDOR_OFFER.copy(),
        })

        human_turn = socket.receive_json()
        assert human_turn["type"] == "turn"
        assert human_turn["turn"]["client_action_id"] == "practice-human-1"

        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "thinking",
            "agent_id": "vendor",
        }

        ai_turn = socket.receive_json()
        assert ai_turn["type"] == "turn"
        assert ai_turn["turn"]["agent_id"] == "vendor"
        assert ai_turn["turn"]["action"] == "counter"

        assert socket.receive_json()["type"] == "metrics"
        assert socket.receive_json() == {
            "type": "awaiting_human",
            "agent_id": "buyer",
        }

    assert len(evaluator_contexts) == 1
    assert len(reasoning_contexts) == 1

    evaluator_context = evaluator_contexts[0]
    reasoning_context = reasoning_contexts[0]

    assert evaluator_context["mode"] == "practice"
    assert evaluator_context["agent"]["id"] == "vendor"
    assert evaluator_context["current_offer"] == VENDOR_OFFER
    assert evaluator_context["current_offer_agent_id"] == "buyer"

    assert reasoning_context["mode"] == "practice"
    assert reasoning_context["agent"]["id"] == "vendor"
    assert reasoning_context["current_offer"] == VENDOR_OFFER
    assert reasoning_context["current_offer_agent_id"] == "buyer"
    assert reasoning_context["evaluation"]["decision"] == "counter"

    state = negotiation_service.orchestrator.get_negotiation(session_id)

    assert len(state["history"]) == 2
    assert state["history"][-1]["agent_id"] == "vendor"
    assert state["history"][-1]["action"] == "counteroffer"
    assert negotiation_service.orchestrator.get_current_turn(session_id)["id"] == "buyer"