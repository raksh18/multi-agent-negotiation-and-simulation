"""Actual AI API token usage and cost tracker.

Records only real usage and cost data returned by AI provider responses.
Never fabricates, estimates, or hardcodes token counts or costs.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Iterator
from uuid import uuid4

import litellm


@dataclass(frozen=True)
class TokenTrackingContext:
    session_id: str | None = None
    scenario_id: str | None = None
    scenario_name: str | None = None
    agent_id: str | None = None
    agent_name: str | None = None
    call_type: str | None = None
    round_number: int | None = None


_tracking_ctx: ContextVar[TokenTrackingContext] = ContextVar(
    "token_tracking_context",
    default=TokenTrackingContext(),
)


@contextmanager
def token_tracking_context(
    *,
    session_id: str | None = None,
    scenario_id: str | None = None,
    scenario_name: str | None = None,
    agent_id: str | None = None,
    agent_name: str | None = None,
    call_type: str | None = None,
    round_number: int | None = None,
) -> Iterator[None]:
    """Bind session/agent metadata to the current async/thread context."""
    current = _tracking_ctx.get()
    updated = TokenTrackingContext(
        session_id=session_id if session_id is not None else current.session_id,
        scenario_id=scenario_id if scenario_id is not None else current.scenario_id,
        scenario_name=scenario_name if scenario_name is not None else current.scenario_name,
        agent_id=agent_id if agent_id is not None else current.agent_id,
        agent_name=agent_name if agent_name is not None else current.agent_name,
        call_type=call_type if call_type is not None else current.call_type,
        round_number=round_number if round_number is not None else current.round_number,
    )
    token = _tracking_ctx.set(updated)
    try:
        yield
    finally:
        _tracking_ctx.reset(token)


@dataclass(frozen=True)
class TokenUsageEvent:
    id: str
    timestamp: str
    session_id: str
    scenario_id: str | None
    scenario_name: str | None
    agent_id: str
    agent_name: str
    call_type: str
    round_number: int | None
    model: str
    usage_available: bool
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cost_available: bool
    actual_cost_usd: float | None
    unavailable_reason: str | None = None


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)) and value >= 0:
        return float(value)
    return None


def _extract_usage_fields(usage: Any) -> tuple[int | None, int | None, int | None]:
    if usage is None:
        return None, None, None
    if isinstance(usage, dict):
        inp = _to_int(usage.get("prompt_tokens") if usage.get("prompt_tokens") is not None else usage.get("input_tokens"))
        out = _to_int(usage.get("completion_tokens") if usage.get("completion_tokens") is not None else usage.get("output_tokens"))
        tot = _to_int(usage.get("total_tokens"))
    else:
        raw_inp = getattr(usage, "prompt_tokens", None)
        if raw_inp is None:
            raw_inp = getattr(usage, "input_tokens", None)
        raw_out = getattr(usage, "completion_tokens", None)
        if raw_out is None:
            raw_out = getattr(usage, "output_tokens", None)
        inp = _to_int(raw_inp)
        out = _to_int(raw_out)
        tot = _to_int(getattr(usage, "total_tokens", None))

    if tot is None and inp is not None and out is not None:
        tot = inp + out
    return inp, out, tot


def _extract_litellm_cost(raw_completion: Any) -> float | None:
    if raw_completion is None:
        return None
    hidden = getattr(raw_completion, "_hidden_params", None)
    if isinstance(hidden, dict):
        cost = _to_float(hidden.get("response_cost"))
        if cost is not None:
            return cost
    try:
        cost = litellm.completion_cost(completion_response=raw_completion)
        return _to_float(cost)
    except Exception:
        return None


class TokenTrackerService:
    """In-memory store of actual AI API token usage events."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._events: list[TokenUsageEvent] = []

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def record_litellm_completion(
        self,
        *,
        model: str,
        raw_completion: Any,
    ) -> TokenUsageEvent:
        usage_obj = getattr(raw_completion, "usage", None) if raw_completion is not None else None
        inp, out, tot = _extract_usage_fields(usage_obj)
        usage_available = inp is not None or out is not None or tot is not None
        actual_cost = _extract_litellm_cost(raw_completion)
        cost_available = actual_cost is not None

        reasons: list[str] = []
        if not usage_available:
            reasons.append("Provider response did not include token usage metadata.")
        if not cost_available:
            reasons.append("Actual API cost data is unavailable for this model/provider.")

        resolved_model = getattr(raw_completion, "model", None) or model
        return self._append_event(
            model=str(resolved_model),
            usage_available=usage_available,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=tot,
            cost_available=cost_available,
            actual_cost_usd=actual_cost,
            unavailable_reason=" ".join(reasons) if reasons else None,
        )

    def record_langchain_response(
        self,
        *,
        model: str,
        response: Any,
    ) -> TokenUsageEvent:
        usage_meta = getattr(response, "usage_metadata", None)
        if usage_meta is None:
            resp_meta = getattr(response, "response_metadata", None)
            if isinstance(resp_meta, dict):
                usage_meta = resp_meta.get("token_usage") or resp_meta.get("usage_metadata")

        inp, out, tot = _extract_usage_fields(usage_meta)
        usage_available = inp is not None or out is not None or tot is not None

        actual_cost: float | None = None
        if usage_available and inp is not None and out is not None:
            try:
                prompt_cost, completion_cost = litellm.cost_per_token(
                    model=model,
                    prompt_tokens=inp,
                    completion_tokens=out,
                )
                actual_cost = _to_float(prompt_cost + completion_cost)
            except Exception:
                actual_cost = None

        cost_available = actual_cost is not None
        reasons: list[str] = []
        if not usage_available:
            reasons.append("Provider response did not include token usage metadata.")
        if not cost_available:
            reasons.append("Actual API cost data is unavailable for this model/provider.")

        return self._append_event(
            model=model,
            usage_available=usage_available,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=tot,
            cost_available=cost_available,
            actual_cost_usd=actual_cost,
            unavailable_reason=" ".join(reasons) if reasons else None,
        )

    def _append_event(
        self,
        *,
        model: str,
        usage_available: bool,
        input_tokens: int | None,
        output_tokens: int | None,
        total_tokens: int | None,
        cost_available: bool,
        actual_cost_usd: float | None,
        unavailable_reason: str | None,
    ) -> TokenUsageEvent:
        ctx = _tracking_ctx.get()
        event = TokenUsageEvent(
            id=str(uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            session_id=ctx.session_id or "unassigned",
            scenario_id=ctx.scenario_id,
            scenario_name=ctx.scenario_name,
            agent_id=ctx.agent_id or "system",
            agent_name=ctx.agent_name or ctx.agent_id or "System",
            call_type=ctx.call_type or "llm",
            round_number=ctx.round_number,
            model=model,
            usage_available=usage_available,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_available=cost_available,
            actual_cost_usd=actual_cost_usd,
            unavailable_reason=unavailable_reason,
        )
        with self._lock:
            self._events.append(event)
        return event

    def get_dashboard(self, session_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            events = [
                event for event in self._events
                if session_id is None or event.session_id == session_id
            ]

        return {
            "has_data": len(events) > 0,
            "summary": self._summarize_events(events),
            "by_agent": self._aggregate_by_agent(events),
            "sessions": self._aggregate_by_session(events),
            "events": [asdict(event) for event in reversed(events[-200:])],
        }

    def _summarize_events(self, events: list[TokenUsageEvent]) -> dict[str, Any]:
        total_calls = len(events)
        calls_with_usage = sum(1 for e in events if e.usage_available)
        calls_with_cost = sum(1 for e in events if e.cost_available)

        input_vals = [e.input_tokens for e in events if e.input_tokens is not None]
        output_vals = [e.output_tokens for e in events if e.output_tokens is not None]
        total_vals = [e.total_tokens for e in events if e.total_tokens is not None]
        cost_vals = [e.actual_cost_usd for e in events if e.actual_cost_usd is not None]

        return {
            "total_calls": total_calls,
            "calls_with_usage": calls_with_usage,
            "calls_without_usage": total_calls - calls_with_usage,
            "usage_available": calls_with_usage > 0,
            "usage_complete": total_calls > 0 and calls_with_usage == total_calls,
            "input_tokens": sum(input_vals) if input_vals else None,
            "output_tokens": sum(output_vals) if output_vals else None,
            "total_tokens": sum(total_vals) if total_vals else None,
            "calls_with_cost": calls_with_cost,
            "cost_available": calls_with_cost > 0,
            "cost_complete": total_calls > 0 and calls_with_cost == total_calls,
            "actual_cost_usd": round(sum(cost_vals), 8) if cost_vals else None,
            "total_sessions": len({e.session_id for e in events}),
            "total_agents": len({e.agent_id for e in events}),
        }

    def _aggregate_by_agent(self, events: list[TokenUsageEvent]) -> list[dict[str, Any]]:
        grouped: dict[str, list[TokenUsageEvent]] = {}
        for event in events:
            grouped.setdefault(event.agent_id, []).append(event)

        rows: list[dict[str, Any]] = []
        for agent_id, items in grouped.items():
            summary = self._summarize_events(items)
            rows.append({
                "agent_id": agent_id,
                "agent_name": items[-1].agent_name,
                "models": sorted({item.model for item in items}),
                **summary,
            })
        rows.sort(key=lambda r: (r["total_tokens"] if r["total_tokens"] is not None else -1), reverse=True)
        return rows

    def _aggregate_by_session(self, events: list[TokenUsageEvent]) -> list[dict[str, Any]]:
        grouped: dict[str, list[TokenUsageEvent]] = {}
        for event in events:
            grouped.setdefault(event.session_id, []).append(event)

        rows: list[dict[str, Any]] = []
        for sid, items in grouped.items():
            summary = self._summarize_events(items)
            scenario_id = next((i.scenario_id for i in items if i.scenario_id), None)
            scenario_name = next((i.scenario_name for i in items if i.scenario_name), None)
            rows.append({
                "session_id": sid,
                "scenario_id": scenario_id,
                "scenario_name": scenario_name,
                "started_at": items[0].timestamp,
                "last_activity_at": items[-1].timestamp,
                "models": sorted({item.model for item in items}),
                "agents": self._aggregate_by_agent(items),
                **summary,
            })
        rows.sort(key=lambda r: r["last_activity_at"], reverse=True)
        return rows


token_tracker = TokenTrackerService()