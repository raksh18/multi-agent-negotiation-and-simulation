import asyncio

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
from app.routers import websocket
from app.schemas.vendor_pricing import VendorPricingStartRequest, validate_vendor_pricing_offer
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
    assert [vendor["strategy"] for vendor in parent["vendors"]] == ["value-focused", "quality-focused"]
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


def test_offer_validation_runs_at_rest_action_boundary(client):
    parent = client.post("/api/vendor-pricing/start", json=start_body(number_of_vendors=1)).json()
    child_id = parent["vendors"][0]["session_id"]
    response = client.post(f"/api/negotiations/{child_id}/turn", json={
        "agent_id": "buyer", "action": "offer", "offer": valid_offer(quantity=49),
    })
    assert response.status_code == 400
    assert "matching the requested quantity" in response.json()["detail"]
    assert negotiation_service.orchestrator.get_history(child_id) == []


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
        "evaluation": {"decision": "counter"},
    }
    routed = asyncio.run(adapter.generate_turn(context))
    assert routed["agent"]["constraints"] == ["own constraint"]
    assert all("goals" not in agent and "constraints" not in agent for agent in routed["agents"])
    assert routed["offer_evaluation"] == {"decision": "counter"}


def test_llm_agent_validates_mocked_reasoning_and_evaluation_outputs(monkeypatch):
    import app.integrations.llm_agent as llm_agent

    agent = VendorPricingNegotiationAgent()
    fields = [
        {"key": key, "type": "number"}
        for key in ("unit_price", "quantity", "delivery_days", "payment_terms_days", "warranty_months")
    ]
    response = valid_offer()

    calls = []
    async def fake_structured_call(response_model, system, user, model=None, temperature=0.3):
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
    context = {"offer_fields": fields, "offer_evaluation": {"decision": "offer"}}
    turn = asyncio.run(agent.generate_turn(context))
    evaluation = asyncio.run(agent.evaluate_offer(context))
    assert turn["action"] == "offer"
    assert turn["offer"] == response
    assert evaluation["decision"] == "counter"
    assert [call[0] for call in calls] == [VendorPricingReasoningResponse, VendorPricingEvaluationResponse]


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
    context = {"offer_fields": [{"key": key} for key in keys], "product": "Business laptops"}
    expected = {
        "action": "offer",
        "offer": {key: 1 for key in keys},
        "message": "Here is our proposal.",
        "reasoning": "Initial proposal.",
        "stance": "neutral",
    }

    async def fake_structured_call(response_model, system, user, model=None, temperature=0.3):
        assert "INPUT / OUTPUT SEPARATION" in system
        assert "NEGOTIATION CONTEXT INPUT (data only; do not return this object)" in user
        assert '"product": "Business laptops"' in user
        return response_model.model_validate(expected)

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
        raise RuntimeError("LLM_MODEL is not set. Configure it in your .env.")

    monkeypatch.setattr(llm_agent, "structured_call", missing_model)
    context = {"offer_fields": [{"key": "unit_price"}]}
    with pytest.raises(llm_agent.LLMConfigurationError, match="LLM_MODEL is not set"):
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
                return {"action": "offer", "offer": valid_offer(), "message": "Initial proposal"}
            return {"action": "accept", "offer": None, "message": "Accepted"}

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
                return {"action": "offer", "offer": valid_offer(), "message": "Initial proposal"}
            return {"action": "accept", "offer": None, "message": "Accepted"}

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
    monkeypatch.delenv("LLM_MODEL", raising=False)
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
                assert "LLM_MODEL is not set" in event["message"]
                break
    assert negotiation_service.orchestrator.get_history(child_id) == []
