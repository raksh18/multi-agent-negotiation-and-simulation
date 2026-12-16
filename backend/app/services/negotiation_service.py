from copy import deepcopy
import math
from typing import Any

from app.orchestrator.agent import OrchestratorAgent
from app.schemas.budget import CategoryRule
from app.schemas.negotiation import AgentActionRequest
from app.schemas.vendor_pricing import validate_vendor_pricing_offer
from app.job_offer.structured_output import (
    JOB_OFFER_PRIVATE_PARAMETER_KEYS,
    validate_job_offer,
)
from app.services.budget_validator import validate_offer as validate_budget_offer
from app.services.scenario_service import get_scenario_by_id
from app.services.strategy_service import (
    PrivateStrategyValidationError,
    validate_strategy_offer,
)


orchestrator = OrchestratorAgent()

_PRIVATE_NEGOTIATION_MESSAGE = "Private negotiation details are withheld."
_PRIVATE_STRATEGY_PARAMETER_NAMES = {
    "job-offer": JOB_OFFER_PRIVATE_PARAMETER_KEYS,
    "vendor-pricing": (
        "vendor_minimum_price",
        "vendor_min_unit_price",
        "minimum_unit_price",
        "cost_basis",
        "buyer_maximum_price",
        "buyer_max_unit_price",
        "maximum_acceptable_price",
    ),
    "project-budget": ("category_limits",),
}


def is_private_strategy_validation_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    pending = [exc]
    while pending:
        current = pending.pop()
        if current is None:
            continue
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, PrivateStrategyValidationError):
            return True
        pending.extend((current.__cause__, current.__context__))
    return False


def public_action_error_message(exc: Exception) -> str:
    if is_private_strategy_validation_error(exc):
        return "Action rejected because it violates a configured negotiation constraint."
    return str(exc)


def get_negotiation_scenario_id(negotiation_id: str) -> str:
    state = orchestrator.get_negotiation(negotiation_id)
    return state.get("scenario_id") or "unknown"


def _has_private_strategy_data(state: dict[str, Any]) -> bool:
    if state.get("strategy") is not None:
        return True
    if any(
        isinstance(agent, dict) and agent.get("strategy") is not None
        for agent in state.get("agents", [])
    ):
        return True
    parameters = state.get("parameters")
    if not isinstance(parameters, dict):
        return False
    private_parameter_names = _PRIVATE_STRATEGY_PARAMETER_NAMES.get(
        state.get("scenario_id"),
        (),
    )
    return any(parameters.get(name) is not None for name in private_parameter_names)


def _public_parameters(state: dict[str, Any]) -> dict[str, Any]:
    parameters = deepcopy(state.get("parameters", {}))
    if not isinstance(parameters, dict):
        return {}
    for name in _PRIVATE_STRATEGY_PARAMETER_NAMES.get(state.get("scenario_id"), ()):
        parameters.pop(name, None)
    return parameters


def start_negotiation(data):
    scenario = get_scenario_by_id(data.scenario)
    metadata = {}
    if scenario is not None:
        metadata = {
            "scenario_id": scenario["id"],
            "parameters": deepcopy(data.parameters),
            "offer_fields": deepcopy(scenario["offer_fields"]),
        }
    state = orchestrator.start_negotiation(
        scenario=data.scenario,
        mode=data.mode,
        agents=[agent.model_dump(exclude_none=True) for agent in data.agents],
        max_rounds=data.max_rounds,
        strategy=data.strategy.model_dump(exclude_none=True) if data.strategy is not None else None,
        **metadata,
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
        strategy=data.strategy.model_dump(exclude_none=True) if data.strategy is not None else None,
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
        "parameters": _public_parameters(state),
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
        "message": (
            event.get("message", "")
            if include_reasoning
            else _PRIVATE_NEGOTIATION_MESSAGE
        ),
        "reasoning": event.get("reasoning") if include_reasoning else None,
        "stance": event.get("stance") or "unknown",
        "offer": event.get("offer"),
        "timestamp": event["timestamp"],
        **({"client_action_id": event["client_action_id"]} if event.get("client_action_id") else {}),
    }


def get_frontend_transcript(negotiation_id: str):
    state = orchestrator.get_negotiation(negotiation_id)
    agent_by_id = {agent["id"]: agent for agent in state["agents"]}
    include_reasoning = _include_reasoning(state)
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


def _has_private_vendor_data(state: dict[str, Any]) -> bool:
    if state.get("scenario_id") != "vendor-pricing":
        return False
    if any(
        state.get(key) is not None
        for key in ("strategy", "vendor_strategy", "private_context")
    ):
        return True
    return any(
        isinstance(agent, dict)
        and any(
            agent.get(key) is not None
            for key in ("strategy", "vendor_strategy", "private_context")
        )
        for agent in state.get("agents", [])
    )


def has_private_negotiation_context(negotiation_id: str) -> bool:
    state = orchestrator.get_negotiation(negotiation_id)
    return (
        state.get("negotiation_visibility") == "private"
        or _has_private_vendor_data(state)
        or _has_private_strategy_data(state)
    )


def _include_reasoning(state: dict[str, Any]) -> bool:
    return (
        state.get("negotiation_visibility") != "private"
        and not _has_private_vendor_data(state)
        and not _has_private_strategy_data(state)
    )


def _public_state(state: dict[str, Any]) -> dict[str, Any]:
    """Keep the legacy action response shape while filtering private agent data."""
    public = deepcopy(state)
    private = state.get("negotiation_visibility") == "private"
    hide_vendor_data = private or _has_private_vendor_data(state)
    hide_strategy_data = _has_private_strategy_data(state)
    fields = ("id", "name", "role", "type", "is_human")
    if not private:
        fields = (*fields, "personality")
    public["agents"] = [
        {key: agent[key] for key in fields if key in agent}
        for agent in state.get("agents", [])
    ]
    public.pop("strategy", None)
    public.pop("vendor_strategy", None)
    public.pop("private_context", None)
    if "parameters" in public:
        public["parameters"] = _public_parameters(state)
    if hide_vendor_data or hide_strategy_data:
        for event in public.get("history", []):
            event["message"] = _PRIVATE_NEGOTIATION_MESSAGE
            event["reasoning"] = None
    if hide_vendor_data:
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
    elif hide_strategy_data:
        evaluation = public.get("evaluation")
        evaluated_agents = evaluation.get("agents") if isinstance(evaluation, dict) else None
        if isinstance(evaluated_agents, dict):
            for result in evaluated_agents.values():
                if isinstance(result, dict):
                    result["notes"] = None
    return public


def get_frontend_report(negotiation_id: str):
    state = orchestrator.get_negotiation(negotiation_id)
    status = state["status"]
    if status == "active":
        raise ValueError("Report is available after negotiation ends")
    frontend_status = "agreement" if status == "agreement" else "deadlock" if status == "deadlock" else "breakdown"
    hide_vendor_data = (
        state.get("negotiation_visibility") == "private"
        or _has_private_vendor_data(state)
    )
    hide_strategy_data = _has_private_strategy_data(state)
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
                if hide_vendor_data
                else result.get("satisfaction")
            ),
            "concessions_made": (
                None
                if hide_vendor_data
                else result.get("concessions_made")
            ),
            "notes": (
                None
                if hide_vendor_data or hide_strategy_data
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
    if hide_vendor_data:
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
    validate_scenario_action_offer(
        state,
        data.action,
        data.offer,
        defer_project_budget_validation=state.get("scenario_id") == "project-budget",
    )
    result = orchestrator.record_action(
        negotiation_id=negotiation_id,
        agent_id=data.agent_id,
        agent=data.agent,
        action=data.action,
        offer=data.offer,
        message=data.message,
    )
    result["state"] = _public_state(result["state"])
    if not _include_reasoning(state):
        result["event"]["message"] = _PRIVATE_NEGOTIATION_MESSAGE
        result["event"]["reasoning"] = None
    return result


def validate_scenario_action_offer(
    state: dict[str, Any],
    action: str,
    offer: Any,
    *,
    defer_project_budget_validation: bool = False,
) -> None:
    """Apply scenario invariants to proposed and accepted terms."""
    scenario_id = state.get("scenario_id")
    if action in {"offer", "counter", "counteroffer"}:
        terms = offer
    elif action == "accept":
        terms = state.get("current_offer")
        if terms is None:
            return
    else:
        return

    if scenario_id == "vendor-pricing":
        validate_vendor_pricing_offer(
            terms,
            state.get("parameters", {}).get("quantity"),
        )
    elif scenario_id == "job-offer":
        validate_job_offer(terms, "Job Offer")
    elif scenario_id == "project-budget" and not defer_project_budget_validation:
        if not isinstance(terms, dict):
            raise ValueError("Project Budget offer must be an object.")
        raw_fields = state.get("offer_fields")
        if not isinstance(raw_fields, list) or not raw_fields:
            raise ValueError("Project Budget category configuration is missing.")
        if any(not isinstance(field, dict) or not field.get("key") for field in raw_fields):
            raise ValueError("Project Budget category configuration is invalid.")
        rules = [CategoryRule(name=field["key"]) for field in raw_fields]
        parameters = state.get("parameters")
        total_budget = (
            parameters.get("total_budget")
            if isinstance(parameters, dict)
            else None
        )
        validation = validate_budget_offer(terms, total_budget, rules)
        if not validation.valid:
            raise ValueError(
                "Invalid Project Budget offer: " + " ".join(validation.errors)
            )

    agent_id = state.get("current_turn")
    agents = state.get("agents", [])
    if isinstance(agent_id, int) and 0 <= agent_id < len(agents):
        agent_id = agents[agent_id].get("id")
    if isinstance(agent_id, str) and not defer_project_budget_validation:
        validate_strategy_offer(state, action, offer, agent_id)


def get_negotiation(negotiation_id):
    return orchestrator.get_negotiation(negotiation_id)


def get_negotiation_history(negotiation_id):
    return orchestrator.get_history(negotiation_id)


def get_current_turn(negotiation_id):
    return orchestrator.get_current_turn(negotiation_id)
