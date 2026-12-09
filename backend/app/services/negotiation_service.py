from copy import deepcopy
import math
from typing import Any

from app.orchestrator.agent import OrchestratorAgent
from app.schemas.negotiation import AgentActionRequest
from app.schemas.vendor_pricing import validate_vendor_pricing_offer
from app.services.scenario_service import get_scenario_by_id


orchestrator = OrchestratorAgent()


def start_negotiation(data):
    state = orchestrator.start_negotiation(
        scenario=data.scenario,
        mode=data.mode,
        agents=[agent.model_dump(exclude_none=True) for agent in data.agents],
        max_rounds=data.max_rounds,
    )
    return _public_state(state)


def start_frontend_negotiation(data):
    scenario = get_scenario_by_id(data.scenario_id)
    if scenario is None:
        raise ValueError("Scenario not found")
    if len(data.agents) != len(scenario["agents"]):
        raise ValueError("The request must include every scenario agent exactly once")

    base_by_id = {agent["id"]: agent for agent in scenario["agents"]}
    overrides = [agent.model_dump() for agent in data.agents]
    override_ids = [agent["id"] for agent in overrides]
    if len(override_ids) != len(set(override_ids)) or set(override_ids) != set(base_by_id):
        raise ValueError("Agent IDs must match the selected scenario exactly")
    if len({agent["name"].strip().casefold() for agent in overrides}) != len(overrides):
        raise ValueError("Agent names must be unique")

    if data.scenario_id == "job-offer":
        overrides_by_id = {agent["id"]: agent for agent in overrides}
        overrides = [overrides_by_id[agent["id"]] for agent in scenario["agents"]]

    required = {item["key"] for item in scenario["parameters"] if item["required"]}
    missing = sorted(key for key in required if key not in data.parameters or str(data.parameters[key]).strip() == "")
    if missing:
        raise ValueError(f"Missing required scenario parameters: {', '.join(missing)}")
    allowed = {item["key"] for item in scenario["parameters"]}
    unexpected = sorted(set(data.parameters) - allowed)
    if unexpected:
        raise ValueError(f"Unknown scenario parameters: {', '.join(unexpected)}")
    for parameter in scenario["parameters"]:
        value = data.parameters.get(parameter["key"])
        if parameter["type"] == "number" and value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Scenario parameter '{parameter['key']}' must be a number")
        elif value is not None and not isinstance(value, str):
            raise ValueError(f"Scenario parameter '{parameter['key']}' must be text")

    if data.mode == "practice":
        if data.user_agent_id not in base_by_id:
            raise ValueError("Practice mode requires a valid user_agent_id")
    elif data.user_agent_id is not None:
        raise ValueError("user_agent_id must be null in simulation mode")

    agents = []
    for override in overrides:
        base = base_by_id[override["id"]]
        human = data.mode == "practice" and override["id"] == data.user_agent_id
        agents.append({
            **deepcopy(base),
            **override,
            "type": "human" if human else "ai",
            "is_human": human,
        })

    state = orchestrator.start_negotiation(
        scenario=scenario["name"],
        mode="sim" if data.mode == "simulation" else "practice",
        agents=agents,
        max_rounds=data.max_rounds,
        scenario_id=data.scenario_id,
        scenario_name=scenario["name"],
        user_agent_id=data.user_agent_id,
        parameters=deepcopy(data.parameters),
        offer_fields=deepcopy(scenario["offer_fields"]),
        evaluation=None,
        processed_client_actions=[],
    )
    return {"session_id": state["negotiation_id"]}


def get_frontend_session(negotiation_id: str):
    state = orchestrator.get_negotiation(negotiation_id)
    public_agent_fields = ("id", "name", "role", "type", "is_human")
    if state.get("negotiation_visibility") != "private":
        public_agent_fields = (*public_agent_fields, "personality")
    return {
        "session_id": state["negotiation_id"],
        "scenario_id": state["scenario_id"],
        "scenario_name": state["scenario_name"],
        "mode": "simulation" if state["mode"] == "sim" else "practice",
        "user_agent_id": state.get("user_agent_id"),
        "max_rounds": state["max_rounds"],
        "status": state["status"],
        "current_round": state["current_round"],
        "parameters": deepcopy(state.get("parameters", {})),
        "pricing_session_id": state.get("pricing_session_id"),
        "vendor_id": state.get("vendor_id"),
        "vendor_name": state.get("vendor_name"),
        "negotiation_visibility": state.get("negotiation_visibility"),
        "agents": [
            {key: agent.get(key) for key in public_agent_fields}
            for agent in state["agents"]
        ],
        "offer_fields": state["offer_fields"],
    }


def _turn_from_event(
    event: dict[str, Any],
    agent_by_id: dict[str, dict],
    *,
    include_reasoning: bool = True,
):
    agent = agent_by_id.get(event["agent_id"], {})
    action = "counter" if event["action"] == "counteroffer" else event["action"]
    return {
        "round": event["round"],
        "agent_id": event["agent_id"],
        "agent_name": agent.get("name", event.get("agent", "Unknown agent")),
        "action": action,
        "message": event.get("message", ""),
        "reasoning": event.get("reasoning") if include_reasoning else None,
        "stance": event.get("stance") or "unknown",
        "offer": event.get("offer"),
        "timestamp": event["timestamp"],
        **({"client_action_id": event["client_action_id"]} if event.get("client_action_id") else {}),
    }


def get_frontend_transcript(negotiation_id: str):
    state = orchestrator.get_negotiation(negotiation_id)
    agent_by_id = {agent["id"]: agent for agent in state["agents"]}
    include_reasoning = state.get("negotiation_visibility") != "private"
    return [
        _turn_from_event(event, agent_by_id, include_reasoning=include_reasoning)
        for event in state["history"]
    ]


def get_frontend_current_turn(negotiation_id: str):
    current = orchestrator.get_current_turn(negotiation_id)
    if current is None:
        return None
    return {
        key: current[key]
        for key in ("id", "name", "role", "type", "is_human")
        if key in current
    }


def _public_state(state: dict[str, Any]) -> dict[str, Any]:
    """Keep the legacy action response shape while filtering private agent data."""
    public = deepcopy(state)
    private = state.get("negotiation_visibility") == "private"
    fields = ("id", "name", "role", "type", "is_human")
    if not private:
        fields = (*fields, "personality")
    public["agents"] = [
        {key: agent[key] for key in fields if key in agent}
        for agent in state.get("agents", [])
    ]
    if private:
        public.pop("vendor_strategy", None)
        public.pop("private_context", None)
        for event in public.get("history", []):
            event["reasoning"] = None
        evaluation = public.get("evaluation")
        if isinstance(evaluation, dict):
            public["evaluation"] = {
                "agents": {
                    agent_id: {
                        "satisfaction": None,
                        "concessions_made": None,
                    }
                    for agent_id, result in evaluation.get("agents", {}).items()
                    if isinstance(result, dict)
                },
                "concession_timeline": [],
            }
    return public


def get_frontend_report(negotiation_id: str):
    state = orchestrator.get_negotiation(negotiation_id)
    status = state["status"]
    if status == "active":
        raise ValueError("Report is available after negotiation ends")
    frontend_status = "agreement" if status == "agreement" else "deadlock" if status == "deadlock" else "breakdown"
    evaluation = state.get("evaluation")
    evaluated_agents = evaluation.get("agents", {}) if isinstance(evaluation, dict) else {}
    results = []
    for agent in state["agents"]:
        result = evaluated_agents.get(agent["id"], {})
        results.append({
            "agent_id": agent["id"],
            "name": agent["name"],
            "satisfaction": (
                None
                if state.get("negotiation_visibility") == "private"
                else result.get("satisfaction")
            ),
            "concessions_made": (
                None
                if state.get("negotiation_visibility") == "private"
                else result.get("concessions_made")
            ),
            "notes": (
                None
                if state.get("negotiation_visibility") == "private"
                else result.get("notes")
            ),
        })

    accepted_terms = state.get("agreed_terms")
    terms = deepcopy(accepted_terms) if status == "agreement" and isinstance(accepted_terms, dict) else {}
    if status == "agreement":
        summary = (
            "The negotiation ended with an accepted offer."
            if terms else "The negotiation ended with an accepted offer; structured terms were not available."
        )
    elif status == "deadlock":
        summary = state.get("termination_reason", "The negotiation reached its round limit without agreement.")
    else:
        summary = state.get("termination_reason", "The negotiation ended without agreement.")

    # Concession measurements require the teammate evaluator's scenario-specific semantics.
    timeline = evaluation.get("concession_timeline", []) if isinstance(evaluation, dict) else []
    if state.get("negotiation_visibility") == "private":
        timeline = []
    return {
        "session_id": state["negotiation_id"],
        "scenario_name": state["scenario_name"],
        "mode": "simulation" if state["mode"] == "sim" else "practice",
        "status": frontend_status,
        "rounds_elapsed": max(0, min(state["current_round"], state["max_rounds"])),
        "terms": terms,
        "summary": summary,
        "agents": results,
        "concession_timeline": deepcopy(timeline),
    }


def submit_action(negotiation_id: str, data: AgentActionRequest):
    state = orchestrator.get_negotiation(negotiation_id)
    if (
        state.get("scenario_id") == "vendor-pricing"
        and data.action in {"offer", "counter", "counteroffer"}
    ):
        validate_vendor_pricing_offer(data.offer, state.get("parameters", {}).get("quantity"))
    result = orchestrator.record_action(
        negotiation_id=negotiation_id,
        agent_id=data.agent_id,
        agent=data.agent,
        action=data.action,
        offer=data.offer,
        message=data.message,
    )
    result["state"] = _public_state(result["state"])
    if state.get("negotiation_visibility") == "private":
        result["event"]["reasoning"] = None
    return result


def get_negotiation(negotiation_id):
    return orchestrator.get_negotiation(negotiation_id)


def get_negotiation_history(negotiation_id):
    return orchestrator.get_history(negotiation_id)


def get_current_turn(negotiation_id):
    return orchestrator.get_current_turn(negotiation_id)
