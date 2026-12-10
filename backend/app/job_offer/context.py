"""Safe, model-specific projections of Job Offer negotiation context."""

from copy import deepcopy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.job_offer.structured_output import JOB_OFFER_PRIVATE_PARAMETER_KEYS
from app.services.strategy_service import job_offer_reservation_limit
from app.services.offer_progress import analyze_offer_progress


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

JobOfferValue = int | float | str


class JobOfferOfferFieldChange(BaseModel):
    previous: JobOfferValue | None = None
    current: JobOfferValue | None = None


class JobOfferOfferProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offer_count: int = Field(ge=0)
    invalid_offer_count: int = Field(ge=0)
    latest_offer: dict[str, JobOfferValue] | None = None
    latest_offer_owner_id: str | None = None
    latest_offer_owner: str | None = None
    previous_offer: dict[str, JobOfferValue] | None = None
    previous_offer_owner_id: str | None = None
    previous_offer_owner: str | None = None
    changed_fields: dict[str, JobOfferOfferFieldChange] = Field(default_factory=dict)
    unchanged_fields: list[str] = Field(default_factory=list)
    repeated_offer: bool = False
    progress_status: Literal["no_offers", "first_offer", "changed", "repeated"]


class JobOfferContext(BaseModel):
    """Typed progress field with the existing scenario context passed through."""

    model_config = ConfigDict(extra="allow")

    offer_progress: JobOfferOfferProgress | None = None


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


def _authorized_strategy(
    agent: Any,
    state: dict[str, Any],
) -> dict[str, Any] | None:
    if not isinstance(agent, dict):
        return None

    agent_id = agent.get("id")
    field = {
        "candidate": "candidate_minimum_salary",
        "employer": "employer_maximum_salary",
    }.get(agent_id)
    if field is None:
        return None

    reservation_state = dict(state)
    participants = state.get("agents")
    participants = list(participants) if isinstance(participants, list) else []
    matching_agent = next(
        (
            index
            for index, participant in enumerate(participants)
            if isinstance(participant, dict)
            and participant.get("id") == agent_id
        ),
        None,
    )
    if matching_agent is None:
        participants.append(agent)
    else:
        participants[matching_agent] = agent
    reservation_state["agents"] = participants

    limit = job_offer_reservation_limit(reservation_state, agent_id)
    if limit is None:
        return None

    return {"job_offer": {"enabled": True, field: deepcopy(limit)}}


def _public_parameters(parameters: Any) -> dict[str, Any]:
    if not isinstance(parameters, dict):
        return {}
    safe = deepcopy(parameters)
    for name in JOB_OFFER_PRIVATE_PARAMETER_KEYS:
        safe.pop(name, None)
    return safe


def _evaluator_profile(
    agent: Any,
    state: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(agent, dict):
        return {}
    profile = {
        key: deepcopy(agent[key])
        for key in ("id", "name", "role", "goals", "constraints", "personality")
        if key in agent
    }
    strategy = _authorized_strategy(agent, state)
    if strategy is not None:
        profile["strategy"] = strategy
    return profile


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


def _with_offer_progress(context: dict[str, Any]) -> dict[str, Any]:
    context["offer_progress"] = analyze_offer_progress(context.get("history"))
    return JobOfferContext.model_validate(context).model_dump()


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
    if isinstance(safe.get("agent"), dict):
        active_agent = deepcopy(safe["agent"])
        strategy = _authorized_strategy(active_agent, context)
        active_agent.pop("strategy", None)
        if strategy is not None:
            active_agent["strategy"] = strategy
        safe["agent"] = active_agent
    safe["parameters"] = _public_parameters(safe.get("parameters"))
    safe["agents"] = _public_agents(safe.get("agents"))
    safe["history"] = _public_history(safe.get("history"))
    for key in ("evaluation", "offer_evaluation"):
        if key in safe:
            safe[key] = _evaluation_summary(safe[key])
    return _with_offer_progress(safe)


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
    safe["agent"] = _evaluator_profile(safe.get("agent"), context)
    safe["parameters"] = _public_parameters(safe.get("parameters"))
    safe["agents"] = _public_agents(safe.get("agents"))
    safe["history"] = _public_history(safe.get("history"))
    return _with_offer_progress(safe)
