from fastapi.testclient import TestClient

from app.orchestrator.agent import OrchestratorAgent
from app.services import negotiation_service, vendor_pricing_service
from main import app


def setup_function():
    negotiation_service.orchestrator = OrchestratorAgent()
    vendor_pricing_service._pricing_sessions.clear()


def test_start_creates_requested_number_of_isolated_vendor_sessions():
    client = TestClient(app)
    response = client.post("/api/vendor-pricing/start", json={
        "number_of_vendors": 3, "product": "Business laptops", "quantity": 50,
        "context": "Delivery within one month", "currency": "INR"
    })
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["number_of_vendors"] == 3
    assert result["negotiation_visibility"] == "private"
    assert len({item["session_id"] for item in result["vendors"]}) == 3

    for item in result["vendors"]:
        state = negotiation_service.orchestrator.get_negotiation(item["session_id"])
        assert state["negotiation_visibility"] == "private"
        assert len(state["agents"]) == 2
        assert state["agents"][0]["id"] == "buyer"
        assert state["agents"][1]["id"] == item["vendor_id"]
        assert state["parameters"]["product"] == "Business laptops"
        assert state["history"] == []


def test_vendor_names_must_match_agent_count():
    response = TestClient(app).post("/api/vendor-pricing/start", json={
        "number_of_vendors": 2, "vendor_names": ["Northstar"],
        "product": "Laptops", "quantity": 5
    })
    assert response.status_code == 422


def test_get_vendor_pricing_session():
    client = TestClient(app)
    created = client.post("/api/vendor-pricing/start", json={
        "number_of_vendors": 1, "product": "Laptops", "quantity": 5
    }).json()
    fetched = client.get(f"/api/vendor-pricing/{created['pricing_session_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["pricing_session_id"] == created["pricing_session_id"]


def test_parent_session_reflects_vendor_live_status_and_agreed_quote():
    client = TestClient(app)
    created = client.post("/api/vendor-pricing/start", json={
        "number_of_vendors": 1, "product": "Laptops", "quantity": 5
    }).json()
    vendor = created["vendors"][0]
    state = negotiation_service.orchestrator.get_negotiation(vendor["session_id"])
    # Move the isolated state to a completed agreement to verify parent aggregation.
    state["status"] = "agreement"
    state["agreed_terms"] = {"unit_price": 50000, "quantity": 5}
    negotiation_service.orchestrator.state_manager.negotiations[vendor["session_id"]] = state

    refreshed = client.get(f"/api/vendor-pricing/{created['pricing_session_id']}").json()
    assert refreshed["vendors"][0]["status"] == "agreement"
    assert refreshed["vendors"][0]["final_quote"] == {"unit_price": 50000, "quantity": 5}


def test_ai_context_hides_other_participants_private_goals_and_constraints():
    from app.routers.websocket import _ai_context

    state = {
        "negotiation_id": "test", "scenario": "Vendor pricing negotiation",
        "mode": "sim", "agents": [
            {"id": "buyer", "name": "Buyer", "role": "Buyer", "goals": ["private buyer goal"], "constraints": ["buyer budget"]},
            {"id": "vendor", "name": "Vendor", "role": "Vendor", "goals": ["protect margin"], "constraints": ["private floor"]},
        ], "current_round": 1, "max_rounds": 5, "history": [],
        "parameters": {"product": "Laptops"}, "current_offer": None,
        "current_offer_agent_id": None,
    }
    context = _ai_context(state, state["agents"][1])
    assert context["agent"]["constraints"] == ["private floor"]
    assert all("goals" not in participant and "constraints" not in participant for participant in context["agents"])
