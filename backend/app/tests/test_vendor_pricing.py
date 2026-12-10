import asyncio
import json
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from app.integrations.agents import configure_agents, get_evaluation_agent, get_reasoning_agent
from app.integrations.configure import configure_llm_agents
from app.integrations.dispatcher import ScenarioEvaluationDispatcher, ScenarioReasoningDispatcher
from app.integrations.llm_agent import (
    VendorPricingEvaluationResponse,
    VendorPricingNegotiationAgent,
    VendorPricingReasoningResponse,
)
from app.integrations.vendor_pricing_adapter import VendorPricingAgentAdapter
from app.orchestrator.agent import OrchestratorAgent
from app.orchestrator.history_manager import HistoryManager
from app.routers import websocket
from app.schemas.vendor_pricing import (
    VendorPricingContext,
    VendorPricingOfferProgress,
    VendorPricingStartRequest,
    validate_vendor_pricing_offer,
)
from app.services import negotiation_service, vendor_pricing_service
from main import app


@pytest.fixture(autouse=True)
def reset_vendor_runtime():
    negotiation_service.orchestrator = OrchestratorAgent()
    websocket.orchestrator = negotiation_service.orchestrator
    vendor_pricing_service._pricing_sessions.clear()
    configure_agents()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def start_body(**overrides):
    body = {
        "number_of_vendors": 2,
        "product": "Business laptops",
        "quantity": 50,
        "context": "Delivery within one month",
        "currency": "INR",
        "max_rounds": 3,
    }
    body.update(overrides)
    return body


def valid_offer(quantity=50, unit_price=100):
    return {
        "unit_price": unit_price,
        "quantity": quantity,
        "delivery_days": 10,
        "payment_terms_days": 30,
        "warranty_months": 12,
    }


def private_vendor_context(agent_id, reservation=None):
    strategy = {"enabled": True}
    if reservation is not None:
        field = (
            "buyer_maximum_unit_price"
            if agent_id == "buyer"
            else "vendor_minimum_unit_price"
        )
        strategy[field] = reservation
    raw_context = {
        "scenario_id": "vendor-pricing",
        "agent": {
            "id": agent_id,
            "strategy": {"vendor_pricing": strategy},
        },
        "offer_fields": [{"key": key, "type": "number"} for key in valid_offer()],
        "parameters": {"quantity": 50},
        "current_offer": valid_offer(unit_price=110),
        "history": [],
    }
    return VendorPricingAgentAdapter(
        VendorPricingNegotiationAgent()
    )._context(raw_context)


def valid_agent_turn(action, offer, message):
    return {
        "action": action,
        "offer": offer,
        "message": message,
        "reasoning": "The terms reflect the negotiation context.",
        "stance": "neutral",
    }


def test_vendor_request_validation_and_normalization():
    request = VendorPricingStartRequest.model_validate(start_body(currency="inr", product="  Laptop  "))
    assert request.currency == "INR"
    assert request.product == "Laptop"
    with pytest.raises(ValueError):
        VendorPricingStartRequest.model_validate(start_body(number_of_vendors=0))
    with pytest.raises(ValueError):
        VendorPricingStartRequest.model_validate(start_body(product="   "))
    with pytest.raises(ValueError):
        VendorPricingStartRequest.model_validate(start_body(vendor_names=["Same", " same "]))
    with pytest.raises(ValueError):
        VendorPricingStartRequest.model_validate(start_body(currency="US1"))


@pytest.mark.parametrize("offer", [
    {**valid_offer(), "extra": 1},
    {**valid_offer(), "unit_price": 0},
    {**valid_offer(), "unit_price": -1},
    {**valid_offer(), "quantity": 49},
    {**valid_offer(), "quantity": 50.5},
    {**valid_offer(), "delivery_days": -1},
    {**valid_offer(), "warranty_months": True},
    {**valid_offer(), "unit_price": 10**400},
    {key: value for key, value in valid_offer().items() if key != "payment_terms_days"},
])
def test_vendor_offer_validation_rejects_invalid_terms(offer):
    with pytest.raises(ValueError):
        validate_vendor_pricing_offer(offer, requested_quantity=50)


def test_start_creates_independent_orchestrator_children(client):
    response = client.post("/api/vendor-pricing/start", json=start_body())
    assert response.status_code == 201, response.text
    parent = response.json()
    assert len(parent["vendors"]) == 2
    assert len({vendor["session_id"] for vendor in parent["vendors"]}) == 2
    assert all("strategy" not in vendor for vendor in parent["vendors"])
    states = [
        negotiation_service.orchestrator.get_negotiation(vendor["session_id"])
        for vendor in parent["vendors"]
    ]
    assert all(state["scenario_id"] == "vendor-pricing" for state in states)
    assert all(state["parameters"]["quantity"] == 50 for state in states)
    stored = negotiation_service.orchestrator.state_manager.negotiations
    first_state = stored[parent["vendors"][0]["session_id"]]
    second_state = stored[parent["vendors"][1]["session_id"]]
    assert first_state["history"] is not second_state["history"]
    first_state["history"].append({"message": "local mutation"})
    assert second_state["history"] == []
    public_child = client.get(f"/api/negotiations/{parent['vendors'][0]['session_id']}").json()
    assert all("goals" not in agent and "constraints" not in agent for agent in public_child["agents"])
    assert all("personality" not in agent for agent in public_child["agents"])
    assert "vendor_strategy" not in public_child
    assert client.get(f"/api/negotiations/{parent['vendors'][0]['session_id']}/internal").status_code == 404


def test_private_vendor_reasoning_is_hidden_from_public_transcript_and_history(client):
    parent = client.post("/api/vendor-pricing/start", json=start_body(number_of_vendors=1)).json()
    child_id = parent["vendors"][0]["session_id"]
    negotiation_service.orchestrator.record_action(
        child_id,
        agent_id="buyer",
        action="offer",
        offer=valid_offer(),
        reasoning="secret vendor goals and internal strategy",
        client_action_id="private-action-1",
    )
    for path in ("transcript", "history"):
        turns = client.get(f"/api/negotiations/{child_id}/{path}").json()
        assert turns[0]["reasoning"] is None
        assert turns[0]["client_action_id"] == "private-action-1"
        assert "secret" not in str(turns)


def test_private_vendor_public_http_and_websocket_paths_filter_internal_data(client, monkeypatch):
    secret = "CONFIDENTIAL_VENDOR_CONTEXT_SENTINEL"
    parent = client.post("/api/vendor-pricing/start", json=start_body(number_of_vendors=1)).json()
    child_id = parent["vendors"][0]["session_id"]
    raw_state = negotiation_service.orchestrator.state_manager.get_negotiation(child_id)
    raw_state["agents"][1]["goals"].append(secret)
    raw_state["agents"][1]["constraints"].append(secret)
    raw_state["agents"][1]["vendor_strategy"] = secret
    raw_state["agents"][1]["private_context"] = {"reservation": secret}
    raw_state["vendor_strategy"] = {"reservation": secret}
    raw_state["strategy"] = {
        "vendor_pricing": {
            "enabled": True,
            "buyer_maximum_unit_price": 120,
            "vendor_minimum_unit_price": 80,
        }
    }
    raw_state["private_context"] = {"diagnostic": secret}

    created = client.post(f"/api/negotiations/{child_id}/turn", json={
        "agent_id": "buyer", "action": "offer", "offer": valid_offer(),
        "message": "public proposal",
    })
    assert created.status_code == 200
    raw_state["history"][-1]["reasoning"] = secret
    assert secret not in created.text

    for response in (
        client.get(f"/api/vendor-pricing/{parent['pricing_session_id']}"),
        client.get(f"/api/negotiations/{child_id}"),
        client.get(f"/api/negotiations/{child_id}/transcript"),
        client.get(f"/api/negotiations/{child_id}/history"),
        client.get(f"/api/negotiations/{child_id}/current-turn"),
    ):
        assert response.status_code == 200
        assert secret not in response.text
        assert "buyer_maximum_unit_price" not in response.text
        assert "vendor_minimum_unit_price" not in response.text

    class FailingEvaluator:
        async def evaluate_offer(self, context):
            assert "vendor_strategy" not in context
            assert "private_context" not in context
            assert "buyer_maximum_unit_price" not in str(context)
            assert context["strategy"]["vendor_pricing"]["vendor_minimum_unit_price"] == 80
            raise ValueError(secret)

    class UnusedReasoner:
        async def generate_turn(self, context):
            raise AssertionError("evaluation should fail first")

    monkeypatch.setattr(
        websocket,
        "_get_ai_agents",
        lambda state: (
            UnusedReasoner(),
            VendorPricingAgentAdapter(FailingEvaluator()),
        ),
    )
    with client.websocket_connect(f"/ws/negotiations/{child_id}") as socket:
        socket.send_json({"type": "start"})
        replay = socket.receive_json()
        metrics = socket.receive_json()
        thinking = socket.receive_json()
        error = socket.receive_json()
        assert replay["type"] == "turn" and replay["turn"]["reasoning"] is None
        assert metrics["type"] == "metrics"
        assert metrics["metrics"]["satisfaction"] == {}
        assert thinking["type"] == "thinking"
        assert error["type"] == "error"
        assert secret not in str([replay, metrics, thinking, error])
        assert "buyer_maximum_unit_price" not in str([replay, metrics, thinking, error])
        assert "vendor_minimum_unit_price" not in str([replay, metrics, thinking, error])
        assert "See server logs" in error["message"]

    negotiation_service.orchestrator.record_action(
        child_id, agent_id="vendor-1", action="accept", offer=None,
        reasoning=secret,
    )
    report = client.get(f"/api/negotiations/{child_id}/report")
    assert report.status_code == 200
    assert secret not in report.text


def test_private_vendor_report_omits_evaluator_notes_and_timeline(client):
    parent = client.post("/api/vendor-pricing/start", json=start_body(number_of_vendors=1)).json()
    child_id = parent["vendors"][0]["session_id"]
    state = negotiation_service.orchestrator.state_manager.get_negotiation(child_id)
    state["status"] = "agreement"
    state["evaluation"] = {
        "agents": {
            "buyer": {"satisfaction": 80, "concessions_made": 1, "notes": "private buyer goals"},
            "vendor-1": {"satisfaction": 70, "concessions_made": 1, "notes": "private vendor constraint"},
        },
        "concession_timeline": [{"round": 1, "agent_id": "vendor-1", "value": 5, "label": "private strategy"}],
    }
    state["agreed_terms"] = valid_offer()
    report = client.get(f"/api/negotiations/{child_id}/report").json()
    assert report["agents"][0]["notes"] is None
    assert all(agent["satisfaction"] is None for agent in report["agents"])
    assert all(agent["concessions_made"] is None for agent in report["agents"])
    assert report["concession_timeline"] == []
    assert "private" not in str(report)


def test_offer_validation_runs_at_rest_action_boundary(client):
    parent = client.post("/api/vendor-pricing/start", json=start_body(number_of_vendors=1)).json()
    child_id = parent["vendors"][0]["session_id"]
    response = client.post(f"/api/negotiations/{child_id}/turn", json={
        "agent_id": "buyer", "action": "offer", "offer": valid_offer(quantity=49),
    })
    assert response.status_code == 400
    assert "matching the requested quantity" in response.json()["detail"]
    assert negotiation_service.orchestrator.get_history(child_id) == []


def test_vendor_action_response_keeps_shape_without_returning_private_state(client):
    request = start_body(number_of_vendors=1)
    request["strategy"] = {
        "enabled": True,
        "buyer_maximum_unit_price": 120,
        "vendor_minimum_unit_price": 80,
        "unit_price_step": 5,
    }
    parent = client.post("/api/vendor-pricing/start", json=request).json()
    child_id = parent["vendors"][0]["session_id"]
    response = client.post(f"/api/negotiations/{child_id}/turn", json={
        "agent_id": "buyer", "action": "offer", "offer": valid_offer(unit_price=110),
    })
    assert response.status_code == 200
    counter = client.post(f"/api/negotiations/{child_id}/turn", json={
        "agent_id": "vendor-1", "action": "counter", "offer": valid_offer(unit_price=85),
    })
    assert counter.status_code == 200
    assert counter.json()["event"]["offer"]["unit_price"] == 105
    assert "strategy" not in counter.json()["state"]
    assert "buyer_maximum_unit_price" not in counter.text
    assert "vendor_minimum_unit_price" not in counter.text
    body = counter.json()
    assert body["state"]["status"] == "active"
    assert all("goals" not in agent and "constraints" not in agent for agent in body["state"]["agents"])
    assert "vendor_strategy" not in body["state"]
    assert body["event"]["reasoning"] is None
    assert body["state"]["history"][0]["reasoning"] is None
    internal_state = negotiation_service.orchestrator.get_negotiation(child_id)
    assert internal_state["strategy"]["vendor_pricing"]["vendor_minimum_unit_price"] == 80
    assert internal_state["vendor_strategy"] is not None


@pytest.mark.parametrize("visibility", ["public", "private"])
def test_public_state_never_exposes_internal_vendor_strategy(visibility):
    state = {
        "negotiation_visibility": visibility,
        "strategy": {
            "vendor_pricing": {
                "buyer_maximum_unit_price": 120,
                "vendor_minimum_unit_price": 80,
            }
        },
        "vendor_strategy": {"reservation": "LEGACY_VENDOR_STRATEGY_SENTINEL"},
        "private_context": {"reservation": "PRIVATE_CONTEXT_SENTINEL"},
        "agents": [],
        "history": [],
    }

    projected = negotiation_service._public_state(state)

    assert "strategy" not in projected
    assert "vendor_strategy" not in projected
    assert "private_context" not in projected
    assert "buyer_maximum_unit_price" not in str(projected)
    assert "vendor_minimum_unit_price" not in str(projected)
    assert "SENTINEL" not in str(projected)


def test_public_vendor_rest_and_action_responses_hide_legacy_internal_fields(client):
    scenario = client.get("/api/scenarios/vendor-pricing").json()
    parameters = {
        definition["key"]: (
            50 if definition["key"] == "quantity"
            else 500000 if definition["type"] == "number"
            else "Public vendor test"
        )
        for definition in scenario["parameters"]
        if definition["required"]
    }
    body = {
        "scenario_id": "vendor-pricing",
        "mode": "simulation",
        "user_agent_id": None,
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
        "strategy": {
            "vendor_pricing": {
                "enabled": True,
                "buyer_maximum_unit_price": 120,
                "vendor_minimum_unit_price": 80,
            }
        },
    }
    created = client.post("/api/negotiations", json=body)
    assert created.status_code == 200, created.text
    child_id = created.json()["session_id"]
    state = negotiation_service.orchestrator.state_manager.get_negotiation(child_id)
    state["vendor_strategy"] = {
        "reservation": "PUBLIC_LEGACY_VENDOR_STRATEGY_SENTINEL",
    }
    state["private_context"] = {
        "reservation": "PUBLIC_PRIVATE_CONTEXT_SENTINEL",
    }

    session_response = client.get(f"/api/negotiations/{child_id}")
    assert session_response.status_code == 200
    assert "PUBLIC_LEGACY_" not in session_response.text
    assert "PUBLIC_PRIVATE_CONTEXT_SENTINEL" not in session_response.text

    action_response = client.post(f"/api/negotiations/{child_id}/turn", json={
        "agent_id": "buyer",
        "action": "offer",
        "offer": valid_offer(quantity=parameters["quantity"]),
    })
    assert action_response.status_code == 200, action_response.text
    assert "PUBLIC_LEGACY_" not in action_response.text
    assert "PUBLIC_PRIVATE_CONTEXT_SENTINEL" not in action_response.text
    assert "buyer_maximum_unit_price" not in action_response.text
    assert "vendor_minimum_unit_price" not in action_response.text
    assert state["strategy"]["vendor_pricing"]["buyer_maximum_unit_price"] == 120

    hidden_reasoning = "PUBLIC_PRIVATE_RESERVATION_REASONING_SENTINEL"
    hidden_evaluator_note = "PUBLIC_PRIVATE_RESERVATION_NOTE_SENTINEL"
    state["history"][-1]["reasoning"] = hidden_reasoning
    state["status"] = "agreement"
    state["agreed_terms"] = valid_offer(quantity=parameters["quantity"])
    state["evaluation"] = {
        "agents": {
            "buyer": {
                "satisfaction": 80,
                "concessions_made": 1,
                "notes": hidden_evaluator_note,
            },
            "vendor": {
                "satisfaction": 75,
                "concessions_made": 1,
                "notes": hidden_evaluator_note,
            },
        },
        "concession_timeline": [
            {"label": hidden_evaluator_note, "value": 20},
        ],
    }

    transcript = client.get(f"/api/negotiations/{child_id}/transcript")
    assert transcript.status_code == 200
    assert hidden_reasoning not in transcript.text

    report = client.get(f"/api/negotiations/{child_id}/report")
    assert report.status_code == 200
    assert hidden_evaluator_note not in report.text
    assert report.json()["concession_timeline"] == []
    assert all(agent["notes"] is None for agent in report.json()["agents"])

    with client.websocket_connect(f"/ws/negotiations/{child_id}") as socket:
        socket.send_json({"type": "start"})
        messages = []
        while True:
            message = socket.receive_json()
            messages.append(message)
            if message["type"] == "finished":
                break
    assert messages[0]["type"] == "turn"
    assert messages[0]["turn"]["reasoning"] is None
    assert hidden_reasoning not in str(messages)
    assert hidden_evaluator_note not in str(messages)
    assert "buyer_maximum_unit_price" not in str(messages)
    assert "vendor_minimum_unit_price" not in str(messages)


def test_parent_distinguishes_agreement_rejection_and_deadlock_quotes(client):
    created = client.post("/api/vendor-pricing/start", json=start_body()).json()
    accepted, rejected = created["vendors"]

    for vendor in (accepted, rejected):
        first = client.post(f"/api/negotiations/{vendor['session_id']}/turn", json={
            "agent_id": "buyer", "action": "offer", "offer": valid_offer(),
        })
        assert first.status_code == 200

    client.post(f"/api/negotiations/{accepted['session_id']}/turn", json={
        "agent_id": "vendor-1", "action": "counter", "offer": valid_offer(unit_price=110),
    })
    client.post(f"/api/negotiations/{accepted['session_id']}/turn", json={
        "agent_id": "buyer", "action": "accept",
    })
    client.post(f"/api/negotiations/{rejected['session_id']}/turn", json={
        "agent_id": "vendor-2", "action": "reject",
    })

    refreshed = client.get(f"/api/vendor-pricing/{created['pricing_session_id']}").json()
    accepted_result, rejected_result = refreshed["vendors"]
    assert accepted_result["status"] == "agreement"
    assert accepted_result["final_quote"] == valid_offer(unit_price=110)
    assert rejected_result["status"] == "rejected"
    assert rejected_result["final_quote"] is None
    assert rejected_result["latest_quote"] is None

    deadlock_parent = client.post("/api/vendor-pricing/start", json=start_body(number_of_vendors=1, max_rounds=1)).json()
    deadlocked = deadlock_parent["vendors"][0]
    for agent_id, price in (("buyer", 100), ("vendor-1", 105)):
        result = client.post(f"/api/negotiations/{deadlocked['session_id']}/turn", json={
            "agent_id": agent_id, "action": "offer" if agent_id == "buyer" else "counter",
            "offer": valid_offer(unit_price=price),
        })
        assert result.status_code == 200
    deadlocked_result = client.get(f"/api/vendor-pricing/{deadlock_parent['pricing_session_id']}").json()["vendors"][0]
    assert deadlocked_result["status"] == "deadlock"
    assert deadlocked_result["final_quote"] is None
    assert deadlocked_result["latest_quote"] == valid_offer(unit_price=105)


def test_partial_child_creation_failure_retires_created_children(monkeypatch):
    original = negotiation_service.orchestrator.start_negotiation
    created = []

    def fail_second(*args, **kwargs):
        if created:
            raise RuntimeError("simulated child creation failure")
        state = original(*args, **kwargs)
        created.append(state)
        return state

    monkeypatch.setattr(negotiation_service.orchestrator, "start_negotiation", fail_second)
    request = VendorPricingStartRequest.model_validate(start_body())
    with pytest.raises(RuntimeError, match="simulated"):
        vendor_pricing_service.start_vendor_pricing(request)
    assert created[0]["status"] == "rejected"
    assert created[0]["termination_reason"] == "Parent Vendor Pricing session creation failed"
    assert vendor_pricing_service._pricing_sessions == {}


def test_adapter_filters_other_agents_private_context():
    class StubAgent:
        async def generate_turn(self, context):
            return context

        async def evaluate_offer(self, context):
            return context

    adapter = VendorPricingAgentAdapter(StubAgent())
    context = {
        "scenario_id": "vendor-pricing",
        "agent": {"id": "vendor-1", "constraints": ["own constraint"]},
        "agents": [
            {"id": "buyer", "name": "Buyer", "goals": ["private buyer goal"]},
            {"id": "vendor-1", "name": "Vendor", "constraints": ["private vendor constraint"]},
        ],
        "history": [{
            "round": 1,
            "agent": "Buyer",
            "agent_id": "buyer",
            "action": "offer",
            "offer": {"unit_price": 100, "quantity": 10},
            "message": "Here is our proposal",
            "reasoning": "private buyer reasoning",
            "stance": "neutral",
            "timestamp": "2026-12-09T00:00:00Z",
            "client_action_id": "action-1",
        }],
        "evaluation": {"decision": "counter"},
    }
    routed = asyncio.run(adapter.generate_turn(context))
    assert routed["agent"]["constraints"] == ["own constraint"]
    assert all("goals" not in agent and "constraints" not in agent for agent in routed["agents"])
    assert routed["offer_evaluation"] == {"decision": "counter"}
    assert routed["history"] == [{
        "round": 1,
        "agent": "Buyer",
        "agent_id": "buyer",
        "action": "offer",
        "offer": {"unit_price": 100, "quantity": 10},
        "message": "Here is our proposal",
        "stance": "neutral",
        "timestamp": "2026-12-09T00:00:00Z",
        "client_action_id": "action-1",
    }]
    assert context["history"][0]["reasoning"] == "private buyer reasoning"


@pytest.mark.parametrize(
    ("agent_id", "allowed_field", "forbidden_field", "method"),
    [
        ("buyer", "buyer_maximum_unit_price", "vendor_minimum_unit_price", "generate_turn"),
        ("vendor-1", "vendor_minimum_unit_price", "buyer_maximum_unit_price", "generate_turn"),
        ("buyer", "buyer_maximum_unit_price", "vendor_minimum_unit_price", "evaluate_offer"),
        ("vendor-1", "vendor_minimum_unit_price", "buyer_maximum_unit_price", "evaluate_offer"),
    ],
)
def test_adapter_exposes_only_active_role_reservation_to_model(
    agent_id, allowed_field, forbidden_field, method
):
    class StubAgent:
        async def generate_turn(self, context):
            return context

        async def evaluate_offer(self, context):
            return context

    context = {
        "scenario_id": "vendor-pricing",
        "agent": {
            "id": agent_id,
            "vendor_strategy": "LEGACY_ACTIVE_VENDOR_STRATEGY",
            "private_context": {
                "reservation": "LEGACY_ACTIVE_PRIVATE_RESERVATION",
            },
        },
        "agents": [
            {"id": "buyer", "strategy": {"vendor_pricing": {
                "enabled": True,
                "buyer_maximum_unit_price": 120,
                "vendor_minimum_unit_price": 80,
            }}},
            {"id": "vendor-1"},
        ],
        "strategy": {"vendor_pricing": {
            "enabled": True,
            "buyer_maximum_unit_price": 120,
            "vendor_minimum_unit_price": 80,
            "unit_price_step": 5,
        }},
        "vendor_strategy": {
            "reservation": "LEGACY_ROOT_VENDOR_STRATEGY",
        },
        "private_context": {
            "reservation": "LEGACY_ROOT_PRIVATE_RESERVATION",
        },
        "history": [],
    }

    result = asyncio.run(getattr(VendorPricingAgentAdapter(StubAgent()), method)(context))
    exposed_strategy = result.get("strategy", {}).get("vendor_pricing", {})
    assert exposed_strategy[allowed_field] in {80, 120}
    assert forbidden_field not in exposed_strategy
    assert forbidden_field not in str(result)
    assert "strategy" not in result["agent"]
    assert "vendor_strategy" not in result
    assert "private_context" not in result
    assert "LEGACY_" not in str(result)


@pytest.mark.parametrize(
    ("agent_id", "field", "agent_limit", "global_limit", "expected"),
    [
        ("buyer", "buyer_maximum_unit_price", 120, 100, 100),
        ("vendor-1", "vendor_minimum_unit_price", 80, 100, 100),
    ],
)
def test_adapter_uses_effective_private_reservation_from_agent_and_global_strategy(
    agent_id, field, agent_limit, global_limit, expected
):
    context = {
        "scenario_id": "vendor-pricing",
        "agent": {
            "id": agent_id,
            "strategy": {
                "vendor_pricing": {"enabled": True, field: agent_limit},
            },
        },
        "agents": [{"id": "buyer"}, {"id": "vendor-1"}],
        "strategy": {
            "vendor_pricing": {
                "enabled": True,
                "buyer_maximum_unit_price": (
                    global_limit if agent_id == "buyer" else 120
                ),
                "vendor_minimum_unit_price": (
                    80 if agent_id == "buyer" else global_limit
                ),
            },
        },
        "history": [],
    }

    projected = VendorPricingAgentAdapter(VendorPricingNegotiationAgent())._context(context)
    strategy = projected["strategy"]["vendor_pricing"]

    assert strategy[field] == expected
    assert (
        "vendor_minimum_unit_price"
        if field == "buyer_maximum_unit_price"
        else "buyer_maximum_unit_price"
    ) not in strategy


def test_adapter_derives_public_offer_progress_for_reasoning_and_evaluation():
    class StubAgent:
        def __init__(self):
            self.contexts = []

        async def generate_turn(self, context):
            self.contexts.append(context)
            return context

        async def evaluate_offer(self, context):
            self.contexts.append(context)
            return context

    history = []
    manager = HistoryManager()
    manager.add_event(
        {"current_round": 1, "history": history},
        agent="Procurement Manager",
        agent_id="buyer",
        action="offer",
        offer={
            "unit_price": 100,
            "quantity": 50,
            "delivery_days": 10,
            "payment_terms_days": 30,
            "warranty_months": 12,
        },
        message="Initial proposal",
        reasoning="PRIVATE_BUYER_REASONING",
    )
    manager.add_event(
        {"current_round": 2, "history": history},
        agent="Vendor",
        agent_id="vendor-1",
        action="counteroffer",
        offer={
            "unit_price": 95,
            "quantity": 50,
            "delivery_days": 12,
            "payment_terms_days": 30,
            "warranty_months": 12,
        },
        message="Counterproposal",
        reasoning="PRIVATE_VENDOR_REASONING",
    )
    context = {
        "agent": {
            "id": "vendor-1",
            "private_context": "ACTIVE_AGENT_PRIVATE_CONTEXT",
        },
        "agents": [
            {"id": "buyer", "name": "Buyer", "goals": ["PRIVATE_BUYER_GOAL"]},
            {"id": "vendor-1", "name": "Vendor", "goals": ["own goal"]},
        ],
        "history": history,
        "offer_fields": [{"key": key} for key in valid_offer()],
    }
    original = deepcopy(context)
    agent = StubAgent()
    adapter = VendorPricingAgentAdapter(agent)

    routed = asyncio.run(adapter.generate_turn(context))
    evaluated = asyncio.run(adapter.evaluate_offer(context))

    progress = routed["offer_progress"]
    typed_context = VendorPricingContext.model_validate(routed)
    assert isinstance(typed_context.offer_progress, VendorPricingOfferProgress)
    assert progress["offer_count"] == 2
    assert progress["invalid_offer_count"] == 0
    assert progress["previous_offer_owner_id"] == "buyer"
    assert progress["previous_offer_owner"] == "Procurement Manager"
    assert progress["latest_offer_owner_id"] == "vendor-1"
    assert progress["latest_offer_owner"] == "Vendor"
    assert progress["changed_fields"] == {
        "unit_price": {"previous": 100, "current": 95},
        "delivery_days": {"previous": 10, "current": 12},
    }
    assert progress["unchanged_fields"] == [
        "payment_terms_days",
        "quantity",
        "warranty_months",
    ]
    assert progress["repeated_offer"] is False
    assert progress["progress_status"] == "changed"
    assert evaluated["offer_progress"] == progress
    assert "reasoning" not in routed["history"][0]
    assert "reasoning" not in routed["history"][1]
    assert "PRIVATE_BUYER_REASONING" not in str(routed["offer_progress"])
    assert "PRIVATE_VENDOR_REASONING" not in str(routed["offer_progress"])
    assert "PRIVATE_BUYER_GOAL" not in str(routed["agents"])
    assert "PRIVATE_VENDOR_REASONING" not in str(agent.contexts)
    assert agent.contexts[0]["offer_progress"] == agent.contexts[1]["offer_progress"]
    assert context == original


def test_adapter_marks_first_and_repeated_vendor_proposals():
    adapter = VendorPricingAgentAdapter(VendorPricingNegotiationAgent())
    first = adapter._context({
        "agent": {"id": "vendor-1"},
        "history": [{
            "action": "offer",
            "agent": "Vendor",
            "agent_id": "vendor-1",
            "offer": valid_offer(),
        }],
    })
    repeated = adapter._context({
        "agent": {"id": "vendor-1"},
        "history": [
            {
                "action": "offer",
                "agent": "Vendor",
                "agent_id": "vendor-1",
                "offer": valid_offer(),
            },
            {
                "action": "counteroffer",
                "agent": "Buyer",
                "agent_id": "buyer",
                "offer": {**valid_offer(), "unit_price": 110},
            },
            {
                "action": "counteroffer",
                "agent": "Vendor",
                "agent_id": "vendor-1",
                "offer": {**valid_offer(), "unit_price": 100},
            },
        ],
    })

    assert first["offer_progress"]["progress_status"] == "first_offer"
    assert first["offer_progress"]["previous_offer"] is None
    assert first["offer_progress"]["latest_offer_owner_id"] == "vendor-1"
    assert repeated["offer_progress"]["repeated_offer"] is True
    assert repeated["offer_progress"]["progress_status"] == "repeated"
    assert repeated["offer_progress"]["previous_offer_owner_id"] == "buyer"
    assert repeated["offer_progress"]["latest_offer_owner_id"] == "vendor-1"


@pytest.mark.parametrize(
    "history",
    [None, 42, "not a history", [None, {"action": "offer", "offer": []}]],
)
def test_adapter_handles_missing_or_malformed_history(history):
    adapter = VendorPricingAgentAdapter(VendorPricingNegotiationAgent())
    context = {"agent": {"id": "vendor-1"}, "history": history}

    routed = adapter._context(context)

    assert routed["history"] == (history if isinstance(history, list) else [])
    assert routed["offer_progress"]["offer_count"] == 0
    assert routed["offer_progress"]["progress_status"] == "no_offers"
    if isinstance(history, list) and history:
        assert routed["offer_progress"]["invalid_offer_count"] == 1
    assert context["history"] == history


def test_vendor_reasoning_and_evaluation_prompts_use_derived_offer_progress(monkeypatch):
    import app.integrations.llm_agent as llm_agent

    monkeypatch.setenv("LLM_MODEL_VENDOR", "ollama_chat/qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_VENDOR", "")
    calls = []

    async def fake_structured_call(
        response_model,
        system,
        user,
        model=None,
        temperature=0.3,
        fallback_models=None,
        post_validate=None,
    ):
        calls.append((response_model, system, user, model, fallback_models))
        if response_model is VendorPricingEvaluationResponse:
            return response_model.model_validate({
                "decision": "accept",
                "reasoning": "Terms satisfy the requirements.",
                "message": "Accepted.",
                "stance": "positive",
                "offer": None,
            })
        return response_model.model_validate({
            "action": "accept",
            "offer": None,
            "message": "Accepted.",
            "reasoning": "Terms satisfy the requirements.",
            "stance": "positive",
        })

    monkeypatch.setattr(llm_agent, "structured_call", fake_structured_call)
    context = VendorPricingAgentAdapter(VendorPricingNegotiationAgent())._context({
        "agent": {"id": "vendor-1"},
        "offer_fields": [{"key": key} for key in valid_offer()],
        "current_agent_id": "vendor-1",
        "history": [
            {
                "action": "offer",
                "agent": "Vendor",
                "agent_id": "vendor-1",
                "offer": valid_offer(),
            },
            {
                "action": "counteroffer",
                "agent": "Buyer",
                "agent_id": "buyer",
                "offer": {**valid_offer(), "unit_price": 110},
            },
        ],
    })
    agent = VendorPricingNegotiationAgent()

    asyncio.run(agent.generate_turn(context))
    asyncio.run(agent.evaluate_offer(context))

    assert [call[0] for call in calls] == [
        VendorPricingReasoningResponse,
        VendorPricingEvaluationResponse,
    ]
    for _, system, user, model, fallbacks in calls:
        assert model == "ollama_chat/qwen2.5:3b-instruct"
        assert fallbacks == []
        assert '"offer_progress"' in user
        assert '"progress_status": "changed"' in user
        assert '"previous_offer_owner": "Vendor"' in user
        assert '"latest_offer_owner": "Buyer"' in user
        assert "Compare the latest proposal with the previous proposal" in system
        assert "Do not claim a concession merely because a numeric field increased or decreased" in system
        assert "Do not claim a proposal is repeated unless repeated_offer is true" in system
        assert "Use only the supplied public negotiation history and derived progress facts" in system
        assert "Do not invent prices, costs, margins, budgets, or commercial constraints" in system


@pytest.mark.parametrize(
    ("agent_profile", "role_heading", "opposite_heading", "role_specific_fact"),
    [
        (
            {
                "id": "buyer",
                "name": "Procurement Manager",
                "role": "Buyer",
                "goals": ["BUYER_ACTIVE_GOAL"],
                "constraints": ["BUYER_ACTIVE_CONSTRAINT"],
            },
            "BUYER-SPECIFIC REASONING",
            "VENDOR-SPECIFIC REASONING",
            "total purchase cost",
        ),
        (
            {
                "id": "vendor-1",
                "name": "Vendor Sales Lead",
                "role": "Independent Vendor",
                "goals": ["VENDOR_ACTIVE_GOAL"],
                "constraints": ["VENDOR_ACTIVE_CONSTRAINT"],
            },
            "VENDOR-SPECIFIC REASONING",
            "BUYER-SPECIFIC REASONING",
            "commercial value",
        ),
        (
            {
                "id": "vendor-1",
                "name": "Buyer Procurement Solutions",
                "role": "Independent Vendor",
                "goals": ["VENDOR_CUSTOM_NAME_GOAL"],
                "constraints": ["VENDOR_CUSTOM_NAME_CONSTRAINT"],
            },
            "VENDOR-SPECIFIC REASONING",
            "BUYER-SPECIFIC REASONING",
            "commercial value",
        ),
    ],
)
def test_active_role_guidance_is_specific_consistent_and_private(
    monkeypatch,
    agent_profile,
    role_heading,
    opposite_heading,
    role_specific_fact,
):
    import app.integrations.llm_agent as llm_agent

    monkeypatch.setenv("LLM_MODEL_VENDOR", "ollama_chat/qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_VENDOR", "")
    raw_context = {
        "agent": agent_profile,
        "agents": [
            {
                "id": "buyer",
                "name": "Procurement Manager",
                "goals": ["PRIVATE_BUYER_PROFILE"],
                "constraints": ["PRIVATE_BUYER_CONSTRAINT"],
            },
            {
                "id": "vendor-1",
                "name": "Vendor Sales Lead",
                "goals": ["PRIVATE_VENDOR_PROFILE"],
                "constraints": ["PRIVATE_VENDOR_CONSTRAINT"],
                "vendor_strategy": "PRIVATE_VENDOR_STRATEGY",
            },
        ],
        "parameters": {"quantity": 50},
        "offer_fields": [{"key": key} for key in valid_offer()],
        "current_offer": {**valid_offer(), "unit_price": 95, "delivery_days": 12},
        "current_offer_agent_id": "vendor-1",
        "history": [
            {
                "round": 1,
                "agent": "Procurement Manager",
                "agent_id": "buyer",
                "action": "offer",
                "offer": valid_offer(),
                "message": "Initial terms",
                "reasoning": "PRIVATE_BUYER_REASONING",
            },
            {
                "round": 2,
                "agent": "Vendor Sales Lead",
                "agent_id": "vendor-1",
                "action": "counteroffer",
                "offer": {**valid_offer(), "unit_price": 95, "delivery_days": 12},
                "message": "Revised terms",
                "reasoning": "PRIVATE_VENDOR_REASONING",
            },
        ],
    }
    original_context = deepcopy(raw_context)
    context = VendorPricingAgentAdapter(VendorPricingNegotiationAgent())._context(
        raw_context
    )
    calls = []

    async def fake_structured_call(
        response_model,
        system,
        user,
        model=None,
        temperature=0.3,
        fallback_models=None,
        post_validate=None,
    ):
        calls.append((response_model, system, user))
        if response_model is VendorPricingEvaluationResponse:
            return response_model.model_validate({
                "decision": "accept",
                "reasoning": "The supplied terms meet the stated requirements.",
                "message": "Accepted.",
                "stance": "positive",
                "offer": None,
            })
        return response_model.model_validate({
            "action": "accept",
            "offer": None,
            "message": "Accepted.",
            "reasoning": "The supplied terms meet the stated requirements.",
            "stance": "positive",
        })

    monkeypatch.setattr(llm_agent, "structured_call", fake_structured_call)
    agent = VendorPricingNegotiationAgent()

    asyncio.run(agent.generate_turn(context))
    asyncio.run(agent.evaluate_offer(context))

    assert [call[0] for call in calls] == [
        VendorPricingReasoningResponse,
        VendorPricingEvaluationResponse,
    ]
    for _, system, user in calls:
        normalized_system = " ".join(system.split())
        assert role_heading in normalized_system
        assert opposite_heading not in normalized_system
        assert role_specific_fact in normalized_system
        assert "delivery, payment terms, and warranty" in normalized_system
        assert "Never invent a buyer budget, vendor production cost" in normalized_system
        assert "Acknowledge when an important numerical constraint was not provided" in normalized_system
        assert "Do not claim that an offer violates a numerical limit" in normalized_system
        assert "context.current_agent_id" in normalized_system
        assert "changed and unchanged fields" in normalized_system
        assert (
            "Do not claim a proposal is repeated unless repeated_offer is true"
            in normalized_system
        )
        assert "context-supported reason" in normalized_system
        assert (
            "Do not accept solely because the negotiation is near its final round"
            in normalized_system
        )
        assert f'"current_agent_id": "{agent_profile["id"]}"' in user
        assert agent_profile["goals"][0] in user
        assert agent_profile["constraints"][0] in user
        assert '"previous_offer_owner_id": "buyer"' in user
        assert '"latest_offer_owner_id": "vendor-1"' in user
        assert "PRIVATE_BUYER_PROFILE" not in user
        assert "PRIVATE_VENDOR_PROFILE" not in user
        assert "PRIVATE_VENDOR_STRATEGY" not in user
        assert "PRIVATE_BUYER_REASONING" not in user
        assert "PRIVATE_VENDOR_REASONING" not in user
        if role_heading == "BUYER-SPECIFIC REASONING":
            assert "unit_price" in normalized_system
            assert "multiplied by requested quantity" in normalized_system
        else:
            assert "unit price, quantity, delivery commitment" in normalized_system
            assert "unit_price multiplied by requested quantity" not in normalized_system
            assert "Do not calculate or infer a buyer's total purchase cost" in normalized_system
    assert raw_context == original_context


def test_repeated_offer_prompt_requires_a_supported_reason(monkeypatch):
    import app.integrations.llm_agent as llm_agent

    monkeypatch.setenv("LLM_MODEL_VENDOR", "ollama_chat/qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_VENDOR", "")
    context = VendorPricingAgentAdapter(VendorPricingNegotiationAgent())._context({
        "agent": {
            "id": "vendor-1",
            "name": "Vendor Sales Lead",
            "role": "Independent Vendor",
            "goals": ["Maintain viable commercial terms"],
            "constraints": ["Honor supplied commitments"],
        },
        "parameters": {"quantity": 50},
        "offer_fields": [{"key": key} for key in valid_offer()],
        "history": [
            {
                "agent": "Vendor",
                "agent_id": "vendor-1",
                "action": "offer",
                "offer": valid_offer(),
            },
            {
                "agent": "Buyer",
                "agent_id": "buyer",
                "action": "counteroffer",
                "offer": {**valid_offer(), "unit_price": 110},
            },
            {
                "agent": "Vendor",
                "agent_id": "vendor-1",
                "action": "counteroffer",
                "offer": valid_offer(),
            },
        ],
    })
    captured = {}

    async def fake_structured_call(
        response_model,
        system,
        user,
        model=None,
        temperature=0.3,
        fallback_models=None,
        post_validate=None,
    ):
        captured["system"] = system
        captured["user"] = user
        return response_model.model_validate({
            "action": "counter",
            "offer": valid_offer(),
            "message": "Please consider these terms.",
            "reasoning": "The terms remain commercially suitable.",
            "stance": "firm",
        })

    monkeypatch.setattr(llm_agent, "structured_call", fake_structured_call)

    asyncio.run(VendorPricingNegotiationAgent().generate_turn(context))

    assert context["offer_progress"]["repeated_offer"] is True
    assert '"repeated_offer": true' in captured["user"]
    assert "Do not claim a proposal is repeated unless repeated_offer is true" in captured["system"]
    assert "explain a context-supported reason for maintaining those terms" in captured["system"]


def test_incomplete_scalar_offer_remains_in_analyzer_but_is_not_treated_as_complete(
    monkeypatch,
):
    profile = {
        "id": "buyer",
        "name": "Procurement Manager",
        "role": "Buyer",
        "goals": ["Compare supplied purchasing terms"],
        "constraints": [],
    }
    incomplete_offer = {"unit_price": 100}
    context = VendorPricingAgentAdapter(VendorPricingNegotiationAgent())._context({
        "agent": profile,
        "parameters": {"quantity": 50},
        "offer_fields": [{"key": key} for key in valid_offer()],
        "current_offer": incomplete_offer,
        "history": [{
            "action": "offer",
            "agent": "Procurement Manager",
            "agent_id": "buyer",
            "offer": incomplete_offer,
            "message": "Initial terms",
        }],
    })

    assert context["offer_progress"]["offer_count"] == 1
    assert context["offer_progress"]["invalid_offer_count"] == 0
    assert context["offer_progress"]["latest_offer"] == incomplete_offer

    system = VendorPricingNegotiationAgent()._prompt_guidance(
        context, list(valid_offer())
    )

    normalized_system = " ".join(system.split())
    assert "does not guarantee a complete Vendor Pricing offer" in normalized_system
    assert (
        "verify that each relevant offer contains all configured Vendor Pricing fields"
        in normalized_system
    )
    assert "Do not infer missing offer fields" in normalized_system
    assert "Treat incomplete information as insufficient for that comparison" in normalized_system
    assert (
        "Never calculate total purchase cost from missing, incomplete, or unusable"
        in normalized_system
    )
    assert "unit_price" in context["offer_progress"]["latest_offer"]
    assert "quantity" not in context["offer_progress"]["latest_offer"]
    assert "5000" not in json.dumps(context)


@pytest.mark.parametrize(
    ("parameters", "offer", "case"),
    [
        ({"quantity": 50}, valid_offer(quantity=40), "mismatched"),
        ({}, valid_offer(), "missing-quantity"),
        (
            {"quantity": 50},
            {key: value for key, value in valid_offer().items() if key != "unit_price"},
            "missing-unit-price",
        ),
    ],
)
def test_buyer_total_cost_prompt_requires_matching_complete_quantity_and_price(
    parameters, offer, case
):
    context = VendorPricingAgentAdapter(VendorPricingNegotiationAgent())._context({
        "agent": {"id": "buyer", "name": "Procurement Manager", "role": "Buyer"},
        "parameters": parameters,
        "offer_fields": [{"key": key} for key in valid_offer()],
        "current_offer": offer,
        "history": [{
            "action": "offer",
            "agent": "Vendor",
            "agent_id": "vendor-1",
            "offer": offer,
        }],
    })
    system = VendorPricingNegotiationAgent()._prompt_guidance(
        context, list(valid_offer())
    )
    normalized_system = " ".join(system.split())
    serialized_context = json.dumps(context)

    assert "offer quantity matches the requested quantity" in normalized_system
    assert (
        "has usable numeric unit_price and offer quantity values"
        in normalized_system
    )
    assert (
        "Never calculate total purchase cost from missing, incomplete, or unusable"
        in normalized_system
    )
    assert '"offer_progress"' in serialized_context
    if case == "mismatched":
        assert offer["quantity"] == 40
        assert parameters["quantity"] == 50
    elif case == "missing-quantity":
        assert '"parameters": {}' in serialized_context
    else:
        assert case == "missing-unit-price"
        assert "unit_price" not in offer
        assert "unit_price" not in context["offer_progress"]["latest_offer"]


def test_llm_agent_validates_mocked_reasoning_and_evaluation_outputs(monkeypatch):
    import app.integrations.llm_agent as llm_agent

    monkeypatch.setenv("LLM_MODEL_VENDOR", "ollama_chat/qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_VENDOR", "")
    agent = VendorPricingNegotiationAgent()
    fields = [
        {"key": key, "type": "number"}
        for key in ("unit_price", "quantity", "delivery_days", "payment_terms_days", "warranty_months")
    ]
    response = valid_offer()

    calls = []
    async def fake_structured_call(response_model, system, user, model=None, temperature=0.3, fallback_models=None, post_validate=None):
        calls.append((response_model, system, user, model, temperature))
        if response_model is VendorPricingEvaluationResponse:
            return response_model.model_validate({
                "decision": "counteroffer", "reasoning": "Need adjusted terms",
                "message": "Please revise", "stance": "firm", "offer": response,
            })
        return response_model.model_validate({
            "action": "offer", "offer": response, "message": "Proposal",
            "reasoning": "Initial terms", "stance": "neutral",
        })

    monkeypatch.setattr(llm_agent, "structured_call", fake_structured_call)
    context = {
        "offer_fields": fields,
        "offer_evaluation": {"decision": "offer"},
        "parameters": {"quantity": 50},
    }
    turn = asyncio.run(agent.generate_turn(context))
    evaluation = asyncio.run(agent.evaluate_offer(context))
    assert turn["action"] == "offer"
    assert turn["offer"] == response
    assert evaluation["decision"] == "counter"
    assert [call[0] for call in calls] == [VendorPricingReasoningResponse, VendorPricingEvaluationResponse]


@pytest.mark.parametrize(
    ("agent_id", "reservation", "message"),
    [
        ("buyer", 120, "My maximum price is 120."),
        ("buyer", 120000, "My max unit price is € 120,000.00."),
        ("vendor-1", 80, "Our minimum price is £80.00."),
        ("vendor-1", 80000, "Our minimum unit price is ₹ 80,000."),
    ],
)
def test_agent_rejects_private_reservation_disclosure(
    agent_id,
    reservation,
    message,
):
    from app.integrations.llm_agent import _validate_private_response
    from app.services.structured_output import PrivateStrategyDisclosureError

    context = private_vendor_context(agent_id, reservation)
    response = VendorPricingReasoningResponse.model_validate({
        "action": "offer",
        "offer": valid_offer(unit_price=110),
        "message": message,
        "reasoning": "The offer is suitable.",
        "stance": "neutral",
    })

    with pytest.raises(PrivateStrategyDisclosureError):
        _validate_private_response(response, context)


def test_agent_allows_public_price_and_unrelated_numbers():
    from app.integrations.llm_agent import _validate_private_response

    context = private_vendor_context("buyer", 120)
    public_offer = valid_offer(unit_price=120)
    public_response = VendorPricingReasoningResponse.model_validate({
        "action": "offer",
        "offer": public_offer,
        "message": "Our unit price is $120, with delivery in 30 days.",
        "reasoning": "The public offer terms are supported.",
        "stance": "neutral",
    })
    unrelated_number_response = VendorPricingReasoningResponse.model_validate({
        "action": "offer",
        "offer": valid_offer(unit_price=110),
        "message": "Delivery will take 120 days.",
        "reasoning": "The timeline is unrelated to price.",
        "stance": "neutral",
    })

    _validate_private_response(public_response, context)
    _validate_private_response(unrelated_number_response, context)

    context_without_limit = private_vendor_context("buyer")
    _validate_private_response(public_response, context_without_limit)


@pytest.mark.parametrize("corrected", [True, False])
def test_vendor_private_disclosure_uses_bounded_retry(
    monkeypatch,
    caplog,
    corrected,
):
    from app.services import llm
    from app.services.structured_output import PrivateStrategyDisclosureError

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("LLM_MODEL_VENDOR", "ollama_chat/qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_VENDOR", "")
    responses = [
        {
            "action": "offer",
            "offer": valid_offer(unit_price=110),
            "message": "My maximum price is $120.",
            "reasoning": "The proposed terms are appropriate.",
            "stance": "neutral",
        },
        {
            "action": "offer",
            "offer": valid_offer(unit_price=110),
            "message": (
                "We can offer a unit price of $110."
                if corrected
                else "Our maximum price is $120."
            ),
            "reasoning": "The terms are suitable.",
            "stance": "neutral",
        },
    ]
    calls = []

    class FakeCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            payload = responses[len(calls) - 1]
            return kwargs["response_model"].model_validate(payload)

    class FakeClient:
        def __init__(self):
            self.chat = self
            self.completions = FakeCompletions()

    client = FakeClient()
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)

    agent = VendorPricingNegotiationAgent()
    if corrected:
        result = asyncio.run(
            agent.generate_turn(private_vendor_context("buyer", 120))
        )
        assert result["message"] == "We can offer a unit price of $110."
    else:
        with pytest.raises(PrivateStrategyDisclosureError) as raised:
            asyncio.run(
                agent.generate_turn(private_vendor_context("buyer", 120))
            )
        assert "120" not in str(raised.value)

    assert len(calls) == 2
    feedback = calls[1]["messages"][-1]["content"]
    assert "confidential pricing information" in feedback
    assert "120" not in feedback
    assert "120" not in caplog.text


@pytest.mark.parametrize(
    ("response_model", "method", "payload"),
    [
        (
            VendorPricingReasoningResponse,
            "generate_turn",
            {
                "action": "offer",
                "offer": valid_offer(quantity=49),
                "message": "Proposal",
                "reasoning": "Initial terms",
                "stance": "neutral",
            },
        ),
        (
            VendorPricingEvaluationResponse,
            "evaluate_offer",
            {
                "decision": "counter",
                "offer": valid_offer(quantity=49),
                "message": "Please revise",
                "reasoning": "The terms need adjustment.",
                "stance": "firm",
            },
        ),
    ],
)
def test_agent_rejects_counteroffers_with_mismatched_requested_quantity(
    monkeypatch, response_model, method, payload
):
    import app.integrations.llm_agent as llm_agent

    monkeypatch.setenv("LLM_MODEL_VENDOR", "ollama_chat/qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_VENDOR", "")
    agent = VendorPricingNegotiationAgent()

    async def fake_structured_call(*args, **kwargs):
        return response_model.model_validate(payload)

    monkeypatch.setattr(llm_agent, "structured_call", fake_structured_call)
    context = {
        "parameters": {"quantity": 50},
        "offer_fields": [{"key": key} for key in valid_offer()],
    }

    with pytest.raises(ValueError, match="matching the requested quantity"):
        asyncio.run(getattr(agent, method)(context))


@pytest.mark.parametrize("payload", [
    {"action": "unknown", "offer": None, "message": "x", "reasoning": "y", "stance": "neutral"},
    {"action": "reject", "offer": None, "message": "x", "reasoning": "y", "stance": "invalid"},
    {"action": "accept", "offer": None, "message": 3, "reasoning": "y", "stance": "neutral"},
])
def test_reasoning_response_model_rejects_invalid_enums_and_text(payload):
    with pytest.raises(ValueError):
        VendorPricingReasoningResponse.model_validate(payload)


def test_reasoning_response_rejects_negotiation_context_as_response():
    context = {
        "offer_fields": [{"key": "unit_price"}],
        "evaluation": {"decision": "counter"},
        "scenario_id": "vendor-pricing",
        "history": [],
        "product": "Business laptops",
        "quantity": 50,
        "currency": "INR",
        "current_offer": None,
        "offer_evaluation": None,
        "current_agent_id": "vendor-1",
        "agent_id": "vendor-1",
        "context": "Delivery within one month",
        "current_round": 1,
        "max_rounds": 3,
        "current_offer_agent_id": None,
    }
    with pytest.raises(ValueError):
        VendorPricingReasoningResponse.model_validate(context)


def test_generate_turn_labels_context_and_parses_structured_response(monkeypatch):
    import app.integrations.llm_agent as llm_agent

    keys = ["unit_price", "quantity", "delivery_days", "payment_terms_days", "warranty_months"]
    context = {
        "offer_fields": [{"key": key} for key in keys],
        "product": "Business laptops",
        "parameters": {"quantity": 1},
    }
    expected = {
        "action": "offer",
        "offer": {key: 1 for key in keys},
        "message": "Here is our proposal.",
        "reasoning": "Initial proposal.",
        "stance": "neutral",
    }

    async def fake_structured_call(response_model, system, user, model=None, temperature=0.3, fallback_models=None, post_validate=None):
        assert "INPUT / OUTPUT SEPARATION" in system
        assert "NEGOTIATION CONTEXT INPUT (data only; do not return this object)" in user
        assert '"product": "Business laptops"' in user
        assert model == "ollama_chat/qwen2.5:3b-instruct"
        assert fallback_models == []
        return response_model.model_validate(expected)

    monkeypatch.setenv("LLM_MODEL_VENDOR", "ollama_chat/qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_VENDOR", "")
    monkeypatch.setattr(llm_agent, "structured_call", fake_structured_call)
    result = asyncio.run(VendorPricingNegotiationAgent().generate_turn(context))
    assert result == expected


def test_counteroffer_alias_and_evaluation_model_validation():
    reasoning = VendorPricingReasoningResponse.model_validate({
        "action": "counteroffer", "offer": valid_offer(), "message": "Counter",
        "reasoning": "Need adjustment", "stance": "firm",
    })
    evaluation = VendorPricingEvaluationResponse.model_validate({
        "decision": "counteroffer", "offer": valid_offer(), "message": "Counter",
        "reasoning": "Need adjustment", "stance": "firm",
    })
    assert reasoning.action == "counter"
    assert evaluation.decision == "counter"
    with pytest.raises(ValueError):
        VendorPricingEvaluationResponse.model_validate({
            "decision": "invalid", "offer": None, "message": "No",
            "reasoning": "Bad", "stance": "neutral",
        })


@pytest.mark.parametrize("offer,required", [
    ({**valid_offer(), "extra": 1}, True),
    ({key: value for key, value in valid_offer().items() if key != "quantity"}, True),
    ({**valid_offer(), "unit_price": True}, True),
    (valid_offer(), False),
])
def test_agent_rejects_invalid_offer_completeness_and_boolean_values(offer, required):
    agent = VendorPricingNegotiationAgent()
    keys = list(valid_offer())
    with pytest.raises(RuntimeError):
        agent._validate_offer(offer, keys, required)


def test_shared_llm_missing_model_is_reported_clearly(monkeypatch):
    import app.integrations.llm_agent as llm_agent

    async def missing_model(*args, **kwargs):
        raise RuntimeError("LLM_MODEL_VENDOR is not set. Configure it in your .env.")

    monkeypatch.delenv("LLM_MODEL_VENDOR", raising=False)
    monkeypatch.setattr(llm_agent, "structured_call", missing_model)
    context = {"offer_fields": [{"key": "unit_price"}]}
    with pytest.raises(llm_agent.LLMConfigurationError, match="LLM_MODEL_VENDOR is not set"):
        asyncio.run(VendorPricingNegotiationAgent().generate_turn(context))


def test_shared_llm_fallback_configuration_remains_the_single_provider_path(monkeypatch):
    from app.services.llm import _models

    monkeypatch.setenv("LLM_FALLBACK_MODELS", "backup/one, backup/two")
    assert _models("explicit/primary") == ["explicit/primary", "backup/one", "backup/two"]


def test_registration_keeps_budget_dispatch_and_adds_vendor_dispatch(monkeypatch):
    from app.integrations.budget_adapter import BUDGET_SCENARIO_IDS
    from app.integrations.setup import register_agents

    monkeypatch.setenv("DISABLE_AGENT_REGISTRATION", "0")
    register_agents()
    reasoning = get_reasoning_agent()
    evaluation = get_evaluation_agent()
    assert isinstance(reasoning, ScenarioReasoningDispatcher)
    assert isinstance(evaluation, ScenarioEvaluationDispatcher)
    assert "vendor-pricing" in reasoning._agents
    assert "vendor-pricing" in evaluation._agents
    assert BUDGET_SCENARIO_IDS.issubset(reasoning._agents)
    assert BUDGET_SCENARIO_IDS.issubset(evaluation._agents)


def test_dispatcher_websocket_uses_vendor_agents_and_keeps_job_offer_override(client, monkeypatch):
    class StubVendorAgent:
        async def generate_turn(self, context):
            if context["agent"]["id"] == "buyer":
                return valid_agent_turn(
                    "offer",
                    valid_offer(),
                    "Initial proposal",
                )
            return valid_agent_turn("accept", None, "Accepted")

        async def evaluate_offer(self, context):
            return {"decision": "accept", "reasoning": "Terms meet the evaluator's criteria"}

    agent = StubVendorAgent()
    reasoning = ScenarioReasoningDispatcher()
    evaluation = ScenarioEvaluationDispatcher()
    reasoning.register(["vendor-pricing"], agent)
    evaluation.register(["vendor-pricing"], agent)
    configure_agents(reasoning, evaluation)

    parent = client.post("/api/vendor-pricing/start", json=start_body(number_of_vendors=1)).json()
    child_id = parent["vendors"][0]["session_id"]
    with client.websocket_connect(f"/ws/negotiations/{child_id}") as socket:
        socket.send_json({"type": "start"})
        while socket.receive_json()["type"] != "finished":
            pass
    assert negotiation_service.orchestrator.get_negotiation(child_id)["status"] == "agreement"

    marker = (object(), object())
    monkeypatch.setattr(websocket, "_get_job_offer_agents", lambda: marker)
    assert websocket._get_ai_agents({"scenario_id": "job-offer"}) == marker


def test_vendor_websocket_rejects_reasoner_action_inconsistent_with_evaluator(client):
    class StubVendorAgent:
        async def generate_turn(self, context):
            if context["agent"]["id"] == "buyer":
                return valid_agent_turn(
                    "offer",
                    valid_offer(),
                    "Initial proposal",
                )
            return valid_agent_turn("accept", None, "Accepted")

        async def evaluate_offer(self, context):
            return {"decision": "counter", "reasoning": "Needs adjustment"}

    agent = StubVendorAgent()
    reasoning = ScenarioReasoningDispatcher()
    evaluation = ScenarioEvaluationDispatcher()
    reasoning.register(["vendor-pricing"], agent)
    evaluation.register(["vendor-pricing"], agent)
    configure_agents(reasoning, evaluation)
    parent = client.post("/api/vendor-pricing/start", json=start_body(number_of_vendors=1)).json()
    child_id = parent["vendors"][0]["session_id"]
    with client.websocket_connect(f"/ws/negotiations/{child_id}") as socket:
        socket.send_json({"type": "start"})
        while True:
            event = socket.receive_json()
            if event["type"] == "error":
                assert "conflicts with" in event["message"]
                break
    history = negotiation_service.orchestrator.get_history(child_id)
    assert len(history) == 1
    assert history[0]["agent_id"] == "buyer"


def test_missing_model_fails_before_recording_a_turn(client, monkeypatch):
    from app.integrations.configure import configure_llm_agents
    from app.integrations.vendor_pricing_adapter import VendorPricingAgentAdapter
    monkeypatch.delenv("LLM_MODEL_VENDOR", raising=False)
    adapter = VendorPricingAgentAdapter(configure_llm_agents())
    reasoning = ScenarioReasoningDispatcher()
    evaluation = ScenarioEvaluationDispatcher()
    reasoning.register(["vendor-pricing"], adapter)
    evaluation.register(["vendor-pricing"], adapter)
    configure_agents(reasoning, evaluation)
    parent = client.post("/api/vendor-pricing/start", json=start_body(number_of_vendors=1)).json()
    child_id = parent["vendors"][0]["session_id"]
    with client.websocket_connect(f"/ws/negotiations/{child_id}") as socket:
        socket.send_json({"type": "start"})
        events = []
        while True:
            event = socket.receive_json()
            events.append(event)
            if event["type"] == "error":
                assert "LLM_MODEL_VENDOR is not set" in event["message"]
                break
    assert negotiation_service.orchestrator.get_history(child_id) == []


def test_vendor_fallback_list_is_isolated_from_global_and_budget(monkeypatch):
    from app.services.llm import _models

    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini/global")
    assert _models(
        "ollama_chat/qwen2.5:3b-instruct",
        fallback_models=[],
    ) == ["ollama_chat/qwen2.5:3b-instruct"]
    assert _models(
        "gemini/project-budget",
        fallback_models=["gemini/budget-fallback"],
    ) == ["gemini/project-budget", "gemini/budget-fallback"]


def test_ollama_model_selects_instructor_json_mode():
    from instructor import Mode
    from app.services.llm import _mode_for_model

    assert _mode_for_model("ollama_chat/qwen2.5:3b-instruct") is Mode.JSON
    assert _mode_for_model("gemini/gemini-3.8-flash") is Mode.TOOLS
