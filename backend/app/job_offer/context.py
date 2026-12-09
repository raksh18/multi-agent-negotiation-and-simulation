"""Safe, model-specific projections of Job Offer negotiation context."""

from copy import deepcopy
from typing import Any


_PUBLIC_AGENT_FIELDS = ("id", "name", "role", "type", "is_human")
_PUBLIC_HISTORY_FIELDS = (
    "round",
    "agent",
    "agent_id",
    "action",
    "offer",
    "message",
    "stance",
    "timestamp",
    "client_action_id",
)


def _public_agents(agents: Any) -> list[dict[str, Any]]:
    if not isinstance(agents, list):
        return []
    return [
        {
            key: deepcopy(participant[key])
            for key in _PUBLIC_AGENT_FIELDS
            if key in participant
        }
        for participant in agents
        if isinstance(participant, dict)
    ]


def _public_history(history: Any) -> list[dict[str, Any]]:
    if not isinstance(history, list):
        return []
    return [
        {
            key: deepcopy(event[key])
            for key in _PUBLIC_HISTORY_FIELDS
            if key in event
        }
        for event in history
        if isinstance(event, dict)
    ]


def _evaluator_profile(agent: Any) -> dict[str, Any]:
    if not isinstance(agent, dict):
        return {}
    return {
        key: deepcopy(agent[key])
        for key in ("id", "name", "role", "goals", "constraints")
        if key in agent
    }


def _evaluation_summary(evaluation: Any) -> Any:
    if not isinstance(evaluation, dict):
        return deepcopy(evaluation)
    return (
        {"decision": deepcopy(evaluation["decision"])}
        if "decision" in evaluation
        else {}
    )


def _project(
    context: dict[str, Any],
    fields: tuple[str, ...],
) -> dict[str, Any]:
    source = deepcopy(context)
    return {key: source[key] for key in fields if key in source}


def reasoning_context(context: dict[str, Any]) -> dict[str, Any]:
    """Keep the active agent's profile while excluding other private profiles."""
    safe = _project(
        context,
        (
            "negotiation_id",
            "scenario_id",
            "scenario",
            "parameters",
            "mode",
            "agent",
            "agents",
            "current_round",
            "max_rounds",
            "current_offer",
            "current_offer_agent_id",
            "history",
            "offer_fields",
            "evaluation",
            "offer_evaluation",
        ),
    )
    safe["agents"] = _public_agents(safe.get("agents"))
    safe["history"] = _public_history(safe.get("history"))
    for key in ("evaluation", "offer_evaluation"):
        if key in safe:
            safe[key] = _evaluation_summary(safe[key])
    return safe


def evaluation_context(context: dict[str, Any]) -> dict[str, Any]:
    """Provide only offer-evaluation inputs and public participant/history data."""
    safe = _project(
        context,
        (
            "scenario",
            "scenario_id",
            "parameters",
            "agent",
            "agents",
            "current_round",
            "max_rounds",
            "current_offer",
            "current_offer_agent_id",
            "history",
        ),
    )
    safe["agent"] = _evaluator_profile(safe.get("agent"))
    safe["agents"] = _public_agents(safe.get("agents"))
    safe["history"] = _public_history(safe.get("history"))
    return safe
