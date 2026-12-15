import asyncio
import inspect
import logging
import math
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
)
from app.orchestrator.deadlock import deadlock_context
from app.schemas.negotiation import (
    ClientStartEvent,
    HumanTurnEvent,
)
from app.schemas.vendor_pricing import validate_vendor_pricing_offer
from app.services.negotiation_service import (
    _turn_from_event,
    orchestrator,
)


router = APIRouter(
    prefix="/ws/negotiations",
    tags=["Negotiations"],
)

logger = logging.getLogger(__name__)

_session_drivers: dict[str, asyncio.Lock] = {}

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
    return _session_drivers.setdefault(
        negotiation_id,
        asyncio.Lock(),
    )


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
    if state.get("negotiation_visibility") == "private":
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


def _ai_error_message(exc: Exception, state: dict) -> str:
    if state.get("negotiation_visibility") != "private":
        return f"AI turn failed: {exc}"
    # Configuration failures have fixed, actionable messages and do not include
    # model prompts. Other provider/validation exceptions may echo private input.
    if isinstance(exc, LLMConfigurationError) or str(exc) == (
        "Reasoning Agent action conflicts with Offer Evaluation Agent decision"
    ):
        return f"AI turn failed: {exc}"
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

    action = result.get("action")

    if action not in {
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

    return {
        "action": (
            "counter"
            if action == "counteroffer"
            else action
        ),
        "offer": offer,
        "message": str(result.get("message", "")),
        "reasoning": (
            result.get("reasoning")
            if isinstance(result.get("reasoning"), str)
            else None
        ),
        "stance": (
            result.get("stance")
            if isinstance(result.get("stance"), str)
            else None
        ),
    }


def _validated_report_evaluation(
    result: Any,
    agent_ids: set[str],
) -> dict[str, Any] | None:

    if not isinstance(result, dict):
        return None

    raw_agents = result.get("agents")
    raw_timeline = result.get("concession_timeline")

    if not isinstance(raw_agents, dict):
        return None

    if not isinstance(raw_timeline, list):
        return None

    agents = {}

    for agent_id, item in raw_agents.items():

        if agent_id not in agent_ids:
            return None

        if not isinstance(item, dict):
            return None

        satisfaction = item.get("satisfaction")
        concessions = item.get("concessions_made")

        if satisfaction is not None:
            if (
                isinstance(satisfaction, bool)
                or not isinstance(satisfaction, (int, float))
                or not math.isfinite(satisfaction)
                or not 0 <= satisfaction <= 100
            ):
                return None

        if concessions is not None:
            if (
                isinstance(concessions, bool)
                or not isinstance(concessions, int)
                or concessions < 0
            ):
                return None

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
            return None

        if point.get("agent_id") not in agent_ids:
            return None

        value = point.get("value")
        round_number = point.get("round")

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            return None

        if (
            isinstance(round_number, bool)
            or not isinstance(round_number, int)
            or round_number < 1
        ):
            return None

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
                include_reasoning=latest_state.get("negotiation_visibility") != "private",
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
    agents: tuple | None = None,
):

    reasoning_agent, evaluator = agents or _get_ai_agents(state)

    if reasoning_agent is None:
        raise RuntimeError(
            "LLM Reasoning Agent is not configured."
        )

    evaluation_context = None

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

        if decision not in {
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

        if report_evaluation is not None:
            orchestrator.store_evaluation(
                negotiation_id,
                report_evaluation,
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

    if (
        state.get("scenario_id") == "vendor-pricing"
        and ai_turn["action"] in {"offer", "counter"}
    ):
        validate_vendor_pricing_offer(
            ai_turn["offer"],
            state.get("parameters", {}).get("quantity"),
        )

    if evaluation_context is not None:

        decision = evaluation_context["decision"]

        if decision == "counteroffer":
            decision = "counter"

        if ai_turn["action"] != decision:
            raise ValueError(
                "Reasoning Agent action conflicts with "
                "Offer Evaluation Agent decision"
            )

    return orchestrator.record_action(
        negotiation_id=negotiation_id,
        agent_id=current["id"],
        action=ai_turn["action"],
        offer=ai_turn["offer"],
        message=ai_turn["message"],
        reasoning=ai_turn["reasoning"],
        stance=ai_turn["stance"],
    )


@router.websocket("/{negotiation_id}")
async def negotiation_socket(
    websocket: WebSocket,
    negotiation_id: str,
):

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
            return

        async with driver_lock:

            state = orchestrator.get_negotiation(
                negotiation_id
            )

            agent_by_id = {
                agent["id"]: agent
                for agent in state["agents"]
            }

            # Replay existing transcript.
            for event in state.get("history", []):

                if not await _send(
                    websocket,
                    {
                        "type": "turn",
                        "turn": _turn_from_event(
                            event,
                            agent_by_id,
                            include_reasoning=state.get("negotiation_visibility") != "private",
                        ),
                    },
                ):
                    return

            if not await _send(
                websocket,
                {
                    "type": "metrics",
                    "metrics": _metrics(state),
                },
            ):
                return

            # IMPORTANT:
            # If negotiation already ended, replay final status
            # and close normally. Do not restart AI turns.
            if state["status"] != "active":

                await _terminal_events(
                    websocket,
                    state,
                )

                return

            while True:

                state = orchestrator.get_negotiation(
                    negotiation_id
                )

                if state["status"] != "active":
                    await _terminal_events(
                        websocket,
                        state,
                    )
                    return

                current = orchestrator.get_current_turn(
                    negotiation_id
                )

                if current is None:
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

                        raw = await websocket.receive_text()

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

                            if (
                                state.get("scenario_id") == "vendor-pricing"
                                and human_event.action in {"offer", "counter", "counteroffer"}
                            ):
                                validate_vendor_pricing_offer(
                                    human_event.offer,
                                    state.get("parameters", {}).get("quantity"),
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
                            )

                            break

                        except (AgentTurnError, ValueError) as exc:

                            if not await _send(
                                websocket,
                                {
                                    "type": "error",
                                    "message": str(exc),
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
                            agents=ai_agents,
                        )

                    except Exception as exc:

                        logger.exception(
                            "AI turn failed for negotiation %s",
                            negotiation_id,
                        )

                        await _send(
                            websocket,
                            {
                                "type": "error",
                                "message": _ai_error_message(exc, state),
                                "recoverable": False,
                            },
                        )

                        return

                    if not await _emit_turn_and_metrics(
                        websocket,
                        result,
                    ):
                        return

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

    except Exception:

        logger.exception(
            "Unexpected WebSocket failure for negotiation %s",
            negotiation_id,
        )

        await _send(
            websocket,
            {
                "type": "error",
                "message": "Negotiation stream failed",
                "recoverable": False,
            },
        )

    finally:

        # Do not change negotiation status here.
        # History and state remain available for transcript replay.
        pass
