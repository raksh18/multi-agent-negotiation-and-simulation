import asyncio
import inspect
import logging
import math
from threading import RLock
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.integrations.agents import (
    get_evaluation_agent,
    get_reasoning_agent,
)
from app.integrations.llm_agent import LLMConfigurationError
from app.orchestrator.agent import (
    AgentTurnError,
    NegotiationNotFoundError,
    StaleAgentTurnError,
)
from app.orchestrator.deadlock import deadlock_context
from app.schemas.negotiation import (
    ClientStartEvent,
    HumanTurnEvent,
)
from app.services.negotiation_service import (
    _has_private_strategy_data,
    _has_private_vendor_data,
    _include_reasoning,
    is_private_strategy_validation_error,
    public_action_error_message,
    _turn_from_event,
    orchestrator,
    validate_scenario_action_offer,
)
from app.services.strategy_service import bounded_counteroffer_decision


router = APIRouter(
    prefix="/ws/negotiations",
    tags=["Negotiations"],
)

logger = logging.getLogger(__name__)

_session_drivers: dict[str, asyncio.Lock] = {}
_session_driver_waiters: dict[str, int] = {}
_session_drivers_registry_lock = RLock()
_MAX_STALE_AI_RETRIES = 1


def _log_private_strategy_rejection(
    negotiation_id: str,
    scenario_id: str | None,
    agent_id: str | None = None,
) -> None:
    logger.warning(
        "event=private_strategy_action_rejected negotiation_id=%s "
        "scenario_id=%s agent_id=%s "
        "error_category=PrivateStrategyValidationError",
        negotiation_id,
        scenario_id or "unknown",
        agent_id or "unknown",
    )


def _has_private_ai_context(state: dict[str, Any]) -> bool:
    return (
        state.get("negotiation_visibility") == "private"
        or _has_private_vendor_data(state)
        or _has_private_strategy_data(state)
    )


def _log_unexpected_websocket_failure(
    event: str,
    negotiation_id: str,
    state: dict[str, Any] | None,
    current: dict[str, Any] | None,
    exc: Exception,
) -> None:
    logger.error(
        "event=%s negotiation_id=%s scenario_id=%s agent_id=%s "
        "error_category=%s",
        event,
        negotiation_id,
        state.get("scenario_id") or "unknown" if isinstance(state, dict) else "unknown",
        current.get("id") or "unknown" if isinstance(current, dict) else "unknown",
        type(exc).__name__,
    )


@lru_cache(maxsize=1)
def _get_job_offer_agents():
    from app.job_offer.agent_adapter import JobOfferReasoningAdapter
    from app.job_offer.evaluation_agent import JobOfferEvaluationAgent

    return JobOfferReasoningAdapter(), JobOfferEvaluationAgent()


def _get_ai_agents(state: dict):
    if state.get("scenario_id") == "job-offer":
        return _get_job_offer_agents()
    return get_reasoning_agent(), get_evaluation_agent()


def _driver_lock(negotiation_id: str) -> asyncio.Lock:
    with _session_drivers_registry_lock:
        lock = _session_drivers.setdefault(
            negotiation_id,
            asyncio.Lock(),
        )
        _session_driver_waiters[negotiation_id] = (
            _session_driver_waiters.get(negotiation_id, 0) + 1
        )
        return lock


def _release_driver_lock(negotiation_id: str) -> None:
    with _session_drivers_registry_lock:
        waiters = _session_driver_waiters.get(negotiation_id, 0)
        if waiters <= 1:
            _session_driver_waiters.pop(negotiation_id, None)
            lock = _session_drivers.get(negotiation_id)
            if lock is not None and not lock.locked():
                _session_drivers.pop(negotiation_id, None)
        else:
            _session_driver_waiters[negotiation_id] = waiters - 1


def _frontend_status(status: str) -> str:
    if status == "agreement":
        return "agreement"

    if status == "deadlock":
        return "deadlock"

    return "breakdown"


def _metrics(state: dict) -> dict[str, Any]:
    evaluation = state.get("evaluation") or {}

    evaluated = (
        evaluation.get("agents", {})
        if isinstance(evaluation, dict)
        else {}
    )

    satisfaction = {
        agent_id: result["satisfaction"]
        for agent_id, result in evaluated.items()
        if isinstance(result, dict)
        and not isinstance(result.get("satisfaction"), bool)
        and isinstance(result.get("satisfaction"), (int, float))
    }
    if (
        state.get("negotiation_visibility") == "private"
        or _has_private_vendor_data(state)
    ):
        satisfaction = {}

    stances = {}

    for event in state.get("history", []):
        if event.get("stance"):
            stances[event["agent_id"]] = event["stance"]

    return {
        "round": min(
            state["current_round"],
            state["max_rounds"],
        ),
        "max_rounds": state["max_rounds"],
        "stances": stances,
        "satisfaction": satisfaction,
    }


async def _send(
    websocket: WebSocket,
    message: dict[str, Any],
) -> bool:
    try:
        await websocket.send_json(message)
        return True

    except (
        WebSocketDisconnect,
        RuntimeError,
    ):
        return False


async def _receive_human_input_or_state_change(
    websocket: WebSocket,
    change_event: asyncio.Event,
) -> tuple[str | None, bool]:
    receive_task = asyncio.create_task(websocket.receive_text())
    change_task = asyncio.create_task(change_event.wait())
    tasks = (receive_task, change_task)
    try:
        done, _ = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if change_task in done:
            if not receive_task.done():
                receive_task.cancel()
            await asyncio.gather(receive_task, return_exceptions=True)
            return None, True

        change_task.cancel()
        await asyncio.gather(change_task, return_exceptions=True)
        return receive_task.result(), False
    except asyncio.CancelledError as exc:
        for task in tasks:
            if not task.done():
                task.cancel()
        raise WebSocketDisconnect(code=1000) from exc
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        current_task = asyncio.current_task()
        if current_task is None or current_task.cancelling() == 0:
            await asyncio.gather(*tasks, return_exceptions=True)


def _ai_error_message(exc: Exception, state: dict) -> str:
    if (
        state.get("negotiation_visibility") != "private"
        and not _has_private_vendor_data(state)
        and not _has_private_strategy_data(state)
        and not is_private_strategy_validation_error(exc)
    ):
        return f"AI turn failed: {exc}"
    # Configuration failures have fixed, actionable messages and do not include
    # model prompts. Other provider/validation exceptions may echo private input.
    if isinstance(exc, LLMConfigurationError) or str(exc) == (
        "Reasoning Agent action conflicts with Offer Evaluation Agent decision"
    ):
        return f"AI turn failed: {exc}"
    if is_private_strategy_validation_error(exc):
        return "AI turn failed because the proposed action violates a configured negotiation constraint."
    return "AI turn failed. See server logs for details."


def _ai_context(
    state: dict,
    agent: dict,
    evaluation: dict | None = None,
) -> dict[str, Any]:

    return {
        "negotiation_id": state["negotiation_id"],
        "scenario_id": state.get("scenario_id"),
        "scenario": state["scenario"],
        "parameters": state.get("parameters", {}),
        "mode": (
            "simulation"
            if state["mode"] == "sim"
            else "practice"
        ),
        "agent": agent,
        "agents": state["agents"],
        "current_round": state["current_round"],
        "max_rounds": state["max_rounds"],
        "current_offer": state.get("current_offer"),
        "current_offer_agent_id": state.get(
            "current_offer_agent_id"
        ),
        "history": state.get("history", []),
        "offer_fields": state.get("offer_fields", []),
        "strategy": state.get("strategy"),
        "evaluation": evaluation,
        "offer_evaluation": evaluation,
        "deadlock": deadlock_context(state),
    }


async def _call_provider(method, context):
    result = method(context)

    if inspect.isawaitable(result):
        return await result

    return result


def _validate_ai_turn(result: Any) -> dict[str, Any]:

    if not isinstance(result, dict):
        raise ValueError(
            "Reasoning agent must return an object"
        )

    required_fields = {
        "action",
        "offer",
        "message",
        "reasoning",
        "stance",
    }
    missing = required_fields - set(result)
    extra = set(result) - required_fields
    if missing:
        raise ValueError(
            "Reasoning agent response is missing fields: "
            f"{', '.join(sorted(missing))}"
        )
    if extra:
        raise ValueError(
            "Reasoning agent response has unsupported fields: "
            f"{', '.join(sorted(extra))}"
        )

    action = result.get("action")

    if not isinstance(action, str) or action not in {
        "offer",
        "counter",
        "counteroffer",
        "accept",
        "reject",
    }:
        raise ValueError(
            "Reasoning agent returned an unsupported action"
        )

    offer = result.get("offer")

    if action in {
        "offer",
        "counter",
        "counteroffer",
    } and not isinstance(offer, dict):
        raise ValueError(
            "Reasoning agent must return an offer object"
        )

    if offer is not None and not isinstance(offer, dict):
        raise ValueError(
            "Reasoning agent offer must be an object"
        )

    if action in {"accept", "reject"} and offer is not None:
        raise ValueError(
            "Reasoning agent offer must be null for accept/reject actions"
        )

    for field in ("message", "reasoning", "stance"):
        if not isinstance(result[field], str):
            raise ValueError(
                f"Reasoning agent {field} must be a string"
            )
    if not result["message"].strip():
        raise ValueError("Reasoning agent message must not be empty")

    return {
        "action": (
            "counter"
            if action == "counteroffer"
            else action
        ),
        "offer": offer,
        "message": result["message"],
        "reasoning": result["reasoning"],
        "stance": result["stance"],
    }


def _validated_report_evaluation(
    result: Any,
    agent_ids: set[str],
) -> dict[str, Any] | None:

    if not isinstance(result, dict):
        raise ValueError(
            "Offer Evaluation Agent report metrics must be an object"
        )

    if "agents" not in result and "concession_timeline" not in result:
        return None

    raw_agents = result.get("agents")
    raw_timeline = result.get("concession_timeline")

    if not isinstance(raw_agents, dict) or not isinstance(raw_timeline, list):
        raise ValueError(
            "Offer Evaluation Agent returned invalid report metrics"
        )

    agents = {}

    for agent_id, item in raw_agents.items():

        if not isinstance(agent_id, str) or agent_id not in agent_ids:
            raise ValueError(
                "Offer Evaluation Agent returned metrics for an unknown agent"
            )

        if not isinstance(item, dict):
            raise ValueError(
                "Offer Evaluation Agent returned invalid agent metrics"
            )

        satisfaction = item.get("satisfaction")
        concessions = item.get("concessions_made")

        if satisfaction is not None:
            if (
                isinstance(satisfaction, bool)
                or not isinstance(satisfaction, (int, float))
                or not math.isfinite(satisfaction)
                or not 0 <= satisfaction <= 100
            ):
                raise ValueError(
                    "Offer Evaluation Agent returned invalid satisfaction metrics"
                )

        if concessions is not None:
            if (
                isinstance(concessions, bool)
                or not isinstance(concessions, int)
                or concessions < 0
            ):
                raise ValueError(
                    "Offer Evaluation Agent returned invalid concession metrics"
                )

        agents[agent_id] = {
            "satisfaction": satisfaction,
            "concessions_made": concessions,
            "notes": (
                item.get("notes")
                if isinstance(item.get("notes"), str)
                else None
            ),
        }

    timeline = []

    for point in raw_timeline:

        if not isinstance(point, dict):
            raise ValueError(
                "Offer Evaluation Agent returned an invalid concession timeline"
            )

        if (
            not isinstance(point.get("agent_id"), str)
            or point["agent_id"] not in agent_ids
        ):
            raise ValueError(
                "Offer Evaluation Agent returned a timeline for an unknown agent"
            )

        value = point.get("value")
        round_number = point.get("round")

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                "Offer Evaluation Agent returned an invalid timeline value"
            )

        if (
            isinstance(round_number, bool)
            or not isinstance(round_number, int)
            or round_number < 1
        ):
            raise ValueError(
                "Offer Evaluation Agent returned an invalid timeline round"
            )

        timeline.append({
            "round": round_number,
            "agent_id": point["agent_id"],
            "value": value,
            "label": (
                point.get("label")
                if isinstance(point.get("label"), str)
                else None
            ),
        })

    return {
        "agents": agents,
        "concession_timeline": timeline,
    }


async def _emit_turn_and_metrics(
    websocket: WebSocket,
    result: dict,
):

    event = result["event"]
    latest_state = result["state"]

    agent_by_id = {
        agent["id"]: agent
        for agent in latest_state["agents"]
    }

    if not await _send(
        websocket,
        {
            "type": "turn",
            "turn": _turn_from_event(
                event,
                agent_by_id,
                include_reasoning=_include_reasoning(latest_state),
            ),
        },
    ):
        return False

    if not await _send(
        websocket,
        {
            "type": "metrics",
            "metrics": _metrics(latest_state),
        },
    ):
        return False

    for notice in latest_state.get("deadlock", {}).get("notices", []):
        if notice.get("event_timestamp") == event["timestamp"]:
            payload = {k: v for k, v in notice.items() if k != "event_timestamp"}
            if not await _send(websocket, payload):
                return False

    return True


async def _terminal_events(
    websocket: WebSocket,
    state: dict,
):

    if state["status"] == "active":
        return

    if state["status"] == "deadlock":

        await _send(
            websocket,
            {
                "type": "deadlock",
                "message": state.get(
                    "termination_reason",
                    "Maximum rounds reached without agreement.",
                ),
            },
        )

    await _send(
        websocket,
        {
            "type": "finished",
            "status": _frontend_status(
                state["status"]
            ),
        },
    )


async def _run_ai_turn(
    negotiation_id: str,
    current: dict,
    state: dict,
    expected_action_revision: int,
    agents: tuple | None = None,
):

    reasoning_agent, evaluator = agents or _get_ai_agents(state)

    if reasoning_agent is None:
        raise RuntimeError(
            "LLM Reasoning Agent is not configured."
        )

    evaluation_context = None
    report_evaluation = None

    if (
        state.get("current_offer") is not None
        and state.get("current_offer_agent_id")
        != current["id"]
    ):

        if evaluator is None:
            raise RuntimeError(
                "Offer Evaluation Agent is not configured."
            )

        evaluation_context = await _call_provider(
            evaluator.evaluate_offer,
            _ai_context(state, current),
        )

        if not isinstance(evaluation_context, dict):
            raise ValueError(
                "Offer Evaluation Agent must return an object"
            )

        decision = evaluation_context.get("decision")

        if not isinstance(decision, str) or decision not in {
            "accept",
            "reject",
            "counter",
            "counteroffer",
        }:
            raise ValueError(
                "Offer Evaluation Agent returned an invalid decision"
            )

        report_evaluation = _validated_report_evaluation(
            evaluation_context,
            {
                agent["id"]
                for agent in state["agents"]
            },
        )

    raw_turn = await _call_provider(
        reasoning_agent.generate_turn,
        _ai_context(
            state,
            current,
            evaluation_context,
        ),
    )

    ai_turn = _validate_ai_turn(raw_turn)

    validate_scenario_action_offer(
        state,
        ai_turn["action"],
        ai_turn["offer"],
        defer_project_budget_validation=state.get("scenario_id") == "project-budget",
    )

    ai_turn = bounded_counteroffer_decision(
        state,
        current["id"],
        ai_turn,
    )
    validate_scenario_action_offer(
        state,
        ai_turn["action"],
        ai_turn["offer"],
    )

    if evaluation_context is not None:

        decision = evaluation_context["decision"]

        if decision == "counteroffer":
            decision = "counter"

        strategy_generated_rejection = (
            raw_turn.get("action") not in (None, "reject")
            and ai_turn["action"] == "reject"
        )

        if not strategy_generated_rejection and ai_turn["action"] != decision:
            raise ValueError(
                "Reasoning Agent action conflicts with "
                "Offer Evaluation Agent decision"
            )

    return orchestrator.record_ai_action(
        negotiation_id=negotiation_id,
        agent_id=current["id"],
        action=ai_turn["action"],
        offer=ai_turn["offer"],
        message=ai_turn["message"],
        reasoning=ai_turn["reasoning"],
        stance=ai_turn["stance"],
        evaluation=report_evaluation,
        expected_action_revision=expected_action_revision,
    )


@router.websocket("/{negotiation_id}")
async def negotiation_socket(
    websocket: WebSocket,
    negotiation_id: str,
):
    change_event = None
    driver_lock_acquired = False
    state: dict[str, Any] | None = None
    current: dict[str, Any] | None = None

    try:
        initial_state = orchestrator.get_negotiation(
            negotiation_id
        )

    except NegotiationNotFoundError:

        await websocket.accept()

        await _send(
            websocket,
            {
                "type": "error",
                "message": "Negotiation not found",
            },
        )

        await websocket.close(code=4404)
        return

    await websocket.accept()

    try:

        raw_start = await websocket.receive_text()

        try:
            ClientStartEvent.model_validate_json(raw_start)

        except ValidationError as exc:

            await _send(
                websocket,
                {
                    "type": "error",
                    "message": (
                        "Invalid start event: "
                        f"{exc.errors()[0]['msg']}"
                    ),
                    "recoverable": False,
                },
            )

            await websocket.close(code=4400)
            return

        driver_lock = _driver_lock(negotiation_id)

        if driver_lock.locked():

            await _send(
                websocket,
                {
                    "type": "error",
                    "message": (
                        "A live connection is already "
                        "controlling this negotiation."
                    ),
                },
            )

            await websocket.close(code=4409)
            _release_driver_lock(negotiation_id)
            return

        driver_lock_acquired = True
        async with driver_lock:

            change_event = orchestrator.state_manager.subscribe_to_changes(
                negotiation_id
            )
            state = orchestrator.state_manager.snapshot(
                negotiation_id
            )
            if state is None:
                await _send(
                    websocket,
                    {
                        "type": "error",
                        "message": "Negotiation not found",
                        "recoverable": False,
                    },
                )
                return

            initial_history = tuple(state.get("history", []))
            replayed_history_count = len(initial_history)

            agent_by_id = {
                agent["id"]: agent
                for agent in state["agents"]
            }

            # Replay existing transcript.
            for event in initial_history:

                if not await _send(
                    websocket,
                    {
                        "type": "turn",
                        "turn": _turn_from_event(
                            event,
                            agent_by_id,
                            include_reasoning=_include_reasoning(state),
                        ),
                    },
                ):
                    return

            initial_metrics_pending = True
            initial_replay_sync = True
            stale_ai_retries = 0

            while True:

                context = orchestrator.state_manager.snapshot_with_current_agent(
                    negotiation_id,
                    change_event,
                )
                if context is None:
                    await _send(
                        websocket,
                        {
                            "type": "error",
                            "message": "Negotiation not found",
                            "recoverable": False,
                        },
                    )
                    return
                state, current, action_revision = context

                if initial_replay_sync:
                    history = state.get("history", [])
                    new_history = history[replayed_history_count:]
                    for event in new_history:
                        if not await _send(
                            websocket,
                            {
                                "type": "turn",
                                "turn": _turn_from_event(
                                    event,
                                    agent_by_id,
                                    include_reasoning=_include_reasoning(state),
                                ),
                            },
                        ):
                            return
                    initial_replay_sync = False
                    if initial_metrics_pending or new_history:
                        if not await _send(
                            websocket,
                            {
                                "type": "metrics",
                                "metrics": _metrics(state),
                            },
                        ):
                            return
                    initial_metrics_pending = False

                if state["status"] != "active":
                    await _terminal_events(
                        websocket,
                        state,
                    )
                    return

                if current is None:
                    latest_state = orchestrator.get_negotiation(
                        negotiation_id
                    )
                    if latest_state["status"] != "active":
                        await _terminal_events(
                            websocket,
                            latest_state,
                        )
                    else:
                        await _send(
                            websocket,
                            {
                                "type": "error",
                                "message": "Negotiation has no current participant",
                                "recoverable": False,
                            },
                        )
                    return

                # -------------------------
                # HUMAN TURN
                # -------------------------

                if current["type"] == "human":

                    if not await _send(
                        websocket,
                        {
                            "type": "awaiting_human",
                            "agent_id": current["id"],
                        },
                    ):
                        return

                    while True:

                        raw, state_changed = (
                            await _receive_human_input_or_state_change(
                                websocket,
                                change_event,
                            )
                        )

                        latest_context = (
                            orchestrator.state_manager.snapshot_with_current_agent(
                                negotiation_id,
                                change_event,
                            )
                        )
                        if latest_context is None:
                            await _send(
                                websocket,
                                {
                                    "type": "error",
                                    "message": "Negotiation not found",
                                    "recoverable": False,
                                },
                            )
                            return

                        latest_state, latest_current, latest_revision = (
                            latest_context
                        )
                        if latest_state["status"] != "active":
                            await _terminal_events(
                                websocket,
                                latest_state,
                            )
                            return

                        if state_changed:
                            if (
                                latest_revision != action_revision
                                or latest_current is None
                                or latest_current["id"] != current["id"]
                            ):
                                if not await _send(
                                    websocket,
                                    {
                                        "type": "error",
                                        "message": (
                                            "Negotiation changed while "
                                            "waiting for human input"
                                        ),
                                        "recoverable": True,
                                        "agent_id": current["id"],
                                    },
                                ):
                                    return
                                return
                            continue

                        if (
                            latest_revision != action_revision
                            or latest_current is None
                            or latest_current["id"] != current["id"]
                        ):
                            if not await _send(
                                websocket,
                                {
                                    "type": "error",
                                    "message": (
                                        "Human input is stale because the "
                                        "negotiation changed"
                                    ),
                                    "recoverable": True,
                                    "agent_id": current["id"],
                                },
                            ):
                                return
                            return

                        state, current, action_revision = latest_context

                        try:
                            human_event = (
                                HumanTurnEvent.model_validate_json(
                                    raw
                                )
                            )

                        except ValidationError as exc:

                            if not await _send(
                                websocket,
                                {
                                    "type": "error",
                                    "message": (
                                        "Invalid human turn: "
                                        f"{exc.errors()[0]['msg']}"
                                    ),
                                    "recoverable": True,
                                    "agent_id": current["id"],
                                },
                            ):
                                return

                            continue

                        try:

                            validate_scenario_action_offer(
                                state,
                                human_event.action,
                                human_event.offer,
                                defer_project_budget_validation=(
                                    state.get("scenario_id") == "project-budget"
                                ),
                            )
                            result = orchestrator.record_action(
                                negotiation_id=negotiation_id,
                                agent_id=current["id"],
                                action=human_event.action,
                                offer=human_event.offer,
                                message=human_event.message,
                                client_action_id=(
                                    human_event.client_action_id
                                ),
                                expected_action_revision=action_revision,
                            )

                            break

                        except StaleAgentTurnError:
                            latest_context = (
                                orchestrator.state_manager.snapshot_with_current_agent(
                                    negotiation_id,
                                    change_event,
                                )
                            )
                            if latest_context is None:
                                await _send(
                                    websocket,
                                    {
                                        "type": "error",
                                        "message": "Negotiation not found",
                                        "recoverable": False,
                                    },
                                )
                                return
                            latest_state, _, _ = latest_context
                            if latest_state["status"] != "active":
                                await _terminal_events(
                                    websocket,
                                    latest_state,
                                )
                                return
                            if not await _send(
                                websocket,
                                {
                                    "type": "error",
                                    "message": (
                                        "Human input is stale because the "
                                        "negotiation changed"
                                    ),
                                    "recoverable": True,
                                    "agent_id": current["id"],
                                },
                            ):
                                return
                            return

                        except Exception as exc:
                            if not isinstance(exc, (AgentTurnError, ValueError)) and not (
                                is_private_strategy_validation_error(exc)
                            ):
                                raise
                            if is_private_strategy_validation_error(exc):
                                _log_private_strategy_rejection(
                                    negotiation_id,
                                    state.get("scenario_id"),
                                    current["id"],
                                )
                            elif _has_private_ai_context(state):
                                _log_unexpected_websocket_failure(
                                    "websocket_human_action_failed",
                                    negotiation_id,
                                    state,
                                    current,
                                    exc,
                                )
                            latest_context = (
                                orchestrator.state_manager.snapshot_with_current_agent(
                                    negotiation_id,
                                    change_event,
                                )
                            )
                            if latest_context is None:
                                await _send(
                                    websocket,
                                    {
                                        "type": "error",
                                        "message": "Negotiation not found",
                                        "recoverable": False,
                                    },
                                )
                                return
                            latest_state, latest_current, latest_revision = (
                                latest_context
                            )
                            if latest_state["status"] != "active":
                                await _terminal_events(
                                    websocket,
                                    latest_state,
                                )
                                return
                            if (
                                latest_revision != action_revision
                                or latest_current is None
                                or latest_current["id"] != current["id"]
                            ):
                                if not await _send(
                                    websocket,
                                    {
                                        "type": "error",
                                        "message": (
                                            "Human input is stale because the "
                                            "negotiation changed"
                                        ),
                                        "recoverable": True,
                                        "agent_id": current["id"],
                                    },
                                ):
                                    return
                                return

                            if not await _send(
                                websocket,
                                {
                                    "type": "error",
                                    "message": public_action_error_message(exc),
                                    "recoverable": True,
                                    "agent_id": current["id"],
                                },
                            ):
                                return

                    if not await _emit_turn_and_metrics(
                        websocket,
                        result,
                    ):
                        return
                    stale_ai_retries = 0

                # -------------------------
                # AI TURN
                # -------------------------

                else:

                    try:
                        ai_agents = _get_ai_agents(state)
                        if ai_agents[0] is None:
                            raise RuntimeError(
                                "LLM Reasoning Agent is not configured."
                            )
                        if (
                            state.get("current_offer") is not None
                            and state.get("current_offer_agent_id")
                            != current["id"]
                            and ai_agents[1] is None
                        ):
                            raise RuntimeError(
                                "Offer Evaluation Agent is not configured."
                            )
                    except Exception as exc:
                        await _send(
                            websocket,
                            {
                                "type": "error",
                                "message": _ai_error_message(exc, state),
                                "recoverable": False,
                            },
                        )
                        return

                    if not await _send(
                        websocket,
                        {
                            "type": "thinking",
                            "agent_id": current["id"],
                        },
                    ):
                        return

                    try:

                        result = await _run_ai_turn(
                            negotiation_id,
                            current,
                            state,
                            expected_action_revision=action_revision,
                            agents=ai_agents,
                        )

                    except StaleAgentTurnError as exc:
                        latest_context = (
                            orchestrator.state_manager.snapshot_with_current_agent(
                                negotiation_id,
                                change_event,
                            )
                        )
                        if latest_context is None:
                            await _send(
                                websocket,
                                {
                                    "type": "error",
                                    "message": _ai_error_message(exc, state),
                                    "recoverable": False,
                                },
                            )
                            return

                        latest_state, _, _ = latest_context
                        if latest_state["status"] != "active":
                            await _send(
                                websocket,
                                {
                                    "type": "error",
                                    "message": _ai_error_message(exc, state),
                                    "recoverable": False,
                                },
                            )
                            await _terminal_events(
                                websocket,
                                latest_state,
                            )
                            return

                        stale_ai_retries += 1
                        if stale_ai_retries <= _MAX_STALE_AI_RETRIES:
                            continue

                        await _send(
                            websocket,
                            {
                                "type": "error",
                                "message": _ai_error_message(exc, state),
                                "recoverable": True,
                            },
                        )
                        return

                    except Exception as exc:

                        if is_private_strategy_validation_error(exc):
                            _log_private_strategy_rejection(
                                negotiation_id,
                                state.get("scenario_id"),
                                current["id"],
                            )
                        elif _has_private_ai_context(state):
                            _log_unexpected_websocket_failure(
                                "websocket_ai_turn_failed",
                                negotiation_id,
                                state,
                                current,
                                exc,
                            )
                        else:
                            _log_unexpected_websocket_failure(
                                "websocket_ai_turn_failed",
                                negotiation_id,
                                state,
                                current,
                                exc,
                            )

                        await _send(
                            websocket,
                            {
                                "type": "error",
                                "message": _ai_error_message(exc, state),
                                "recoverable": False,
                            },
                        )

                        latest_state = orchestrator.get_negotiation(
                            negotiation_id
                        )
                        if latest_state["status"] != "active":
                            await _terminal_events(
                                websocket,
                                latest_state,
                            )

                        return

                    if not await _emit_turn_and_metrics(
                        websocket,
                        result,
                    ):
                        return
                    stale_ai_retries = 0

                # Refresh state after every turn.
                state = orchestrator.get_negotiation(
                    negotiation_id
                )

                if state["status"] != "active":

                    await _terminal_events(
                        websocket,
                        state,
                    )

                    return

    except WebSocketDisconnect:

        logger.info(
            "WebSocket disconnected for negotiation %s",
            negotiation_id,
        )

    except Exception as exc:
        if is_private_strategy_validation_error(exc):
            _log_private_strategy_rejection(
                negotiation_id,
                state.get("scenario_id") if isinstance(state, dict) else None,
                current.get("id") if isinstance(current, dict) else None,
            )
            error_message = public_action_error_message(exc)
        else:
            _log_unexpected_websocket_failure(
                "websocket_unexpected_failure",
                negotiation_id,
                state,
                current,
                exc,
            )
            error_message = "Negotiation stream failed"

        await _send(
            websocket,
            {
                "type": "error",
                "message": error_message,
                "recoverable": False,
            },
        )

    finally:
        if change_event is not None:
            orchestrator.state_manager.unsubscribe_from_changes(
                negotiation_id,
                change_event,
            )
        if driver_lock_acquired:
            _release_driver_lock(negotiation_id)

        # Do not change negotiation status here.
        # History and state remain available for transcript replay.
        pass
