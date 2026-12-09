
"""Scenario adapter that protects other participants' private profile data."""

from copy import deepcopy
from typing import Any

from app.integrations.llm_agent import (
    VendorPricingNegotiationAgent,
)


class VendorPricingAgentAdapter:
    def __init__(
        self,
        agent: VendorPricingNegotiationAgent,
    ) -> None:
        self.agent = agent

    def _context(self, context: dict[str, Any]) -> dict[str, Any]:
        safe = deepcopy(context)
        current_id = (safe.get("agent") or {}).get("id")

        safe["agents"] = [
            {
                key: participant.get(key)
                for key in ("id", "name", "role", "type", "is_human")
            }
            for participant in safe.get("agents", [])
        ]

        safe["history"] = [
            {key: value for key, value in event.items() if key != "reasoning"}
            if isinstance(event, dict)
            else event
            for event in safe.get("history", [])
        ]

        # Keep both aliases consumed by current adapters and the PR prompt.
        if "offer_evaluation" not in safe:
            safe["offer_evaluation"] = safe.get("evaluation")

        if "evaluation" not in safe:
            safe["evaluation"] = safe.get("offer_evaluation")

        safe["current_agent_id"] = current_id

        return safe

    async def generate_turn(
        self,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        safe_context = self._context(context)
        return await self.agent.generate_turn(safe_context)

    async def evaluate_offer(
        self,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        safe_context = self._context(context)
        return await self.agent.evaluate_offer(safe_context)
