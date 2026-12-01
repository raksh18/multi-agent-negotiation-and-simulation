"""configure_agents() holds ONE reasoning agent and ONE evaluation agent for the whole app.
These dispatchers fill those slots and route each call to the agent registered for the
context's scenario, so budget / vendor / job-offer agents can live side by side."""
from __future__ import annotations

from typing import Any, Iterable


def scenario_id_of(context: dict[str, Any]) -> str:
    for key in ("scenario_id", "scenario"):
        value = context.get(key)
        if isinstance(value, dict):
            value = value.get("id")
        if value:
            return str(value).lower()
    return ""


class _Dispatcher:
    _method = ""

    def __init__(self) -> None:
        self._agents: dict[str, Any] = {}

    def register(self, scenario_ids: Iterable[str], agent: Any) -> None:
        for sid in scenario_ids:
            self._agents[sid.lower()] = agent

    async def _route(self, context: dict[str, Any]) -> dict[str, Any]:
        sid = scenario_id_of(context)
        agent = self._agents.get(sid)
        if agent is None:  # explicit error, never a made-up answer
            raise RuntimeError(f"No agent is registered for scenario '{sid or 'unknown'}'.")
        return await getattr(agent, self._method)(context)


class ScenarioReasoningDispatcher(_Dispatcher):
    _method = "generate_turn"

    async def generate_turn(self, context: dict[str, Any]) -> dict[str, Any]:
        return await self._route(context)


class ScenarioEvaluationDispatcher(_Dispatcher):
    _method = "evaluate_offer"

    async def evaluate_offer(self, context: dict[str, Any]) -> dict[str, Any]:
        return await self._route(context)
