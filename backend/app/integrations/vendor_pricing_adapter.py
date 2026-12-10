
"""Scenario adapter that protects other participants' private profile data."""

import math
from copy import deepcopy
from typing import Any

from app.integrations.llm_agent import (
    VendorPricingNegotiationAgent,
)
from app.schemas.vendor_pricing import VendorPricingContext
from app.services.offer_progress import analyze_offer_progress


class VendorPricingAgentAdapter:
    def __init__(
        self,
        agent: VendorPricingNegotiationAgent,
    ) -> None:
        self.agent = agent

    def _context(self, context: dict[str, Any]) -> dict[str, Any]:
        safe = deepcopy(context)
        current_id = (safe.get("agent") or {}).get("id")
        current_agent = safe.get("agent")
        agent_strategy = (
            current_agent.get("strategy")
            if isinstance(current_agent, dict)
            else None
        )
        if isinstance(current_agent, dict):
            current_agent.pop("strategy", None)
            current_agent.pop("vendor_strategy", None)
            current_agent.pop("private_context", None)

        safe["agents"] = [
            {
                key: participant.get(key)
                for key in ("id", "name", "role", "type", "is_human")
            }
            for participant in safe.get("agents", [])
        ]

        strategy_configs = []
        for strategy in (agent_strategy, safe.get("strategy")):
            strategy_config = (
                strategy.get("vendor_pricing")
                if isinstance(strategy, dict)
                else None
            )
            if isinstance(strategy_config, dict):
                strategy_configs.append(strategy_config)
        safe.pop("strategy", None)
        safe.pop("vendor_strategy", None)
        safe.pop("private_context", None)
        if strategy_configs:
            strategy_config = strategy_configs[0]
            if current_id == "buyer":
                allowed_strategy_fields = {
                    "enabled",
                    "buyer_maximum_unit_price",
                    "unit_price_step",
                    "repeated_offer_outcome",
                }
            elif isinstance(current_id, str) and current_id.startswith("vendor"):
                allowed_strategy_fields = {
                    "enabled",
                    "vendor_minimum_unit_price",
                    "unit_price_step",
                    "repeated_offer_outcome",
                }
            else:
                allowed_strategy_fields = set()
            authorized_strategy = {
                key: value
                for key, value in strategy_config.items()
                if key in allowed_strategy_fields
            }
            if current_id == "buyer":
                reservation_field = "buyer_maximum_unit_price"
            elif isinstance(current_id, str) and current_id.startswith("vendor"):
                reservation_field = "vendor_minimum_unit_price"
            else:
                reservation_field = None

            if reservation_field is not None:
                limits = []
                for config in strategy_configs:
                    value = config.get(reservation_field)
                    if not config.get("enabled") or isinstance(value, bool):
                        continue
                    if not isinstance(value, (int, float)):
                        continue
                    try:
                        if math.isfinite(value):
                            limits.append(value)
                    except OverflowError:
                        continue
                if limits:
                    authorized_strategy["enabled"] = True
                    authorized_strategy[reservation_field] = (
                        min(limits)
                        if reservation_field == "buyer_maximum_unit_price"
                        else max(limits)
                    )

            if authorized_strategy:
                safe["strategy"] = {"vendor_pricing": authorized_strategy}

        raw_history = safe.get("history", [])
        history = list(raw_history) if isinstance(raw_history, (list, tuple)) else []
        safe["history"] = [
            {key: value for key, value in event.items() if key != "reasoning"}
            if isinstance(event, dict)
            else event
            for event in history
        ]
        safe["offer_progress"] = analyze_offer_progress(safe["history"])

        # Keep both aliases consumed by current adapters and the PR prompt.
        if "offer_evaluation" not in safe:
            safe["offer_evaluation"] = safe.get("evaluation")

        if "evaluation" not in safe:
            safe["evaluation"] = safe.get("offer_evaluation")

        safe["current_agent_id"] = current_id

        return VendorPricingContext.model_validate(safe).model_dump()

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
