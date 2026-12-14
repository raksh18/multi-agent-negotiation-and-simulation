import logging

from fastapi import APIRouter, HTTPException

from app.orchestrator.agent import AgentTurnError, NegotiationNotFoundError
from app.schemas.negotiation import (
    AgentActionRequest,
    FrontendNegotiationStartRequest,
    NegotiationReport,
    NegotiationStartRequest,
)
from app.services.negotiation_service import (
    get_frontend_report,
    get_frontend_current_turn,
    get_frontend_session,
    get_frontend_transcript,
    has_private_negotiation_context,
    get_negotiation_scenario_id,
    is_private_strategy_validation_error,
    public_action_error_message,
    start_frontend_negotiation,
    start_negotiation,
    submit_action,
)

router = APIRouter(prefix="/api/negotiations", tags=["Negotiations"])
logger = logging.getLogger(__name__)


def _log_unexpected_negotiation_error(
    event: str,
    exc: Exception,
    negotiation_id: str = "unknown",
) -> None:
    logger.error(
        "event=%s negotiation_id=%s error_category=%s",
        event,
        negotiation_id,
        type(exc).__name__,
    )


@router.post("/start")
def start(data: NegotiationStartRequest):
    try:
        return start_negotiation(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _log_unexpected_negotiation_error(
            "negotiation_start_failed",
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc


@router.post("")
def create_frontend_negotiation(data: FrontendNegotiationStartRequest):
    try:
        return start_frontend_negotiation(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _log_unexpected_negotiation_error(
            "negotiation_create_failed",
            exc,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc


@router.post("/{negotiation_id}/turn")
def submit_turn(negotiation_id: str, data: AgentActionRequest):
    try:
        return submit_action(negotiation_id, data)
    except NegotiationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Negotiation not found") from exc
    except (AgentTurnError, ValueError) as exc:
        private_context = has_private_negotiation_context(negotiation_id)
        if is_private_strategy_validation_error(exc):
            logger.warning(
                "event=private_strategy_action_rejected negotiation_id=%s "
                "scenario_id=%s agent_id=%s error_category=PrivateStrategyValidationError",
                negotiation_id,
                get_negotiation_scenario_id(negotiation_id),
                data.agent_id or data.agent or "unknown",
            )
        elif private_context:
            logger.error(
                "event=rest_negotiation_action_failed negotiation_id=%s "
                "scenario_id=%s agent_id=%s error_category=%s",
                negotiation_id,
                get_negotiation_scenario_id(negotiation_id),
                data.agent_id or data.agent or "unknown",
                type(exc).__name__,
            )
        raise HTTPException(
            status_code=400,
            detail=public_action_error_message(exc),
        ) from exc
    except Exception as exc:
        if is_private_strategy_validation_error(exc):
            logger.warning(
                "event=private_strategy_action_rejected negotiation_id=%s "
                "scenario_id=%s agent_id=%s error_category=PrivateStrategyValidationError",
                negotiation_id,
                get_negotiation_scenario_id(negotiation_id),
                data.agent_id or data.agent or "unknown",
            )
            raise HTTPException(
                status_code=400,
                detail=public_action_error_message(exc),
            ) from exc
        logger.error(
            "event=rest_negotiation_action_failed negotiation_id=%s "
            "scenario_id=%s agent_id=%s error_category=%s",
            negotiation_id,
            get_negotiation_scenario_id(negotiation_id),
            data.agent_id or data.agent or "unknown",
            type(exc).__name__,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc


@router.get("/{negotiation_id}/transcript")
def get_transcript(negotiation_id: str):
    try:
        return get_frontend_transcript(negotiation_id)
    except NegotiationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Negotiation not found") from exc
    except Exception as exc:
        _log_unexpected_negotiation_error(
            "negotiation_transcript_failed",
            exc,
            negotiation_id,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc


@router.get("/{negotiation_id}/report", response_model=NegotiationReport)
def get_report(negotiation_id: str):
    try:
        return get_frontend_report(negotiation_id)
    except NegotiationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Negotiation not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        _log_unexpected_negotiation_error(
            "negotiation_report_failed",
            exc,
            negotiation_id,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc


@router.get("/{negotiation_id}/history")
def get_history(negotiation_id: str):
    try:
        return get_frontend_transcript(negotiation_id)
    except NegotiationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Negotiation not found") from exc
    except Exception as exc:
        _log_unexpected_negotiation_error(
            "negotiation_history_failed",
            exc,
            negotiation_id,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc


@router.get("/{negotiation_id}/current-turn")
def current_turn(negotiation_id: str):
    try:
        return {"current_agent": get_frontend_current_turn(negotiation_id)}
    except NegotiationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Negotiation not found") from exc
    except Exception as exc:
        _log_unexpected_negotiation_error(
            "negotiation_current_turn_failed",
            exc,
            negotiation_id,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc


@router.get("/{negotiation_id}")
def get_state(negotiation_id: str):
    try:
        return get_frontend_session(negotiation_id)
    except NegotiationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Negotiation not found") from exc
    except Exception as exc:
        _log_unexpected_negotiation_error(
            "negotiation_state_failed",
            exc,
            negotiation_id,
        )
        raise HTTPException(status_code=500, detail="Internal server error") from exc
