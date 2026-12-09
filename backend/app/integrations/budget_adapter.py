
"""Adapter connecting Project Budget Allocation to the shared AI agent contract."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.orchestrator.budget_agent import BudgetAgent
from app.schemas.budget import (
    BudgetContext,
    BudgetOfferProgress,
    CategoryRule,
    HistoryItem,
)
from app.services.offer_progress import analyze_offer_progress
from app.services.scenario_service import get_scenario_by_id

logger = logging.getLogger(__name__)


BUDGET_SCENARIO_IDS = {
    "project-budget",
    "project_budget",
    "project-budget-allocation",
}


def _get(d: Any, *keys: str, default: Any = None) -> Any:
    if not isinstance(d, dict):
        return default

    for key in keys:
        if d.get(key) is not None:
            return d[key]

    return default


def _numbers(offer: Any) -> dict[str, float] | None:

    if isinstance(offer, dict) and isinstance(offer.get("offer"), dict):
        offer = offer["offer"]

    if not isinstance(offer, dict) or not offer:
        return None

    try:
        result = {}

        for key, value in offer.items():
            if isinstance(value, bool):
                return None

            number = float(value)

            if not __import__("math").isfinite(number):
                return None

            result[str(key)] = number

        return result

    except (ValueError, TypeError):
        return None


def is_budget_scenario(context: dict) -> bool:
    scenario_id = str(
        _get(context, "scenario_id", default="")
    ).lower()

    return scenario_id in BUDGET_SCENARIO_IDS


def context_to_budget(
    context: dict,
) -> tuple[BudgetContext, BudgetAgent]:

    scenario_id = _get(context, "scenario_id", default="")

    scenario_data = (
        get_scenario_by_id(scenario_id)
        if scenario_id
        else None
    )

    if not scenario_data:
        raise ValueError(
            f"Could not load budget scenario: {scenario_id}"
        )

    params = _get(
        context,
        "parameters",
        "scenario_parameters",
        default={},
    ) or {}

    total = _get(params, "total_budget")
    requirements = _get(params, "project_requirements")

    if isinstance(total, bool) or not isinstance(total, (int, float)):
        raise ValueError("Missing or invalid total_budget parameter")

    if not requirements:
        raise ValueError("Missing project_requirements parameter")

    def as_list(value):
        if isinstance(value, str):
            return [value]

        return list(value or [])

    agent_data = _get(
        context,
        "agent",
        "current_agent",
        "active_agent",
        default={},
    ) or {}

    agent = BudgetAgent(
        agent_id=str(
            _get(agent_data, "id", "agent_id", default="agent")
        ),
        name=str(
            _get(agent_data, "name", default="Agent")
        ),
        role=str(
            _get(agent_data, "role", default="Stakeholder")
        ),
        goals=as_list(
            _get(agent_data, "goals", default=[])
        ),
        constraints=as_list(
            _get(agent_data, "constraints", default=[])
        ),
        personality=str(
            _get(agent_data, "personality", default="collaborative")
        ),
        model=os.getenv("LLM_MODEL_PROJECT_BUDGET"),
        fallback_models=[
            name.strip()
            for name in os.getenv("LLM_FALLBACK_MODELS_PROJECT_BUDGET", "").split(",")
            if name.strip()
        ],
    )

    last_offer = _numbers(
        _get(
            context,
            "current_offer",
            "pending_offer",
            "last_offer",
        )
    )

    fields = scenario_data.get("offer_fields", [])

    if not fields:
        raise ValueError("Budget scenario has no configured offer fields")

    categories = []

    for field in fields:
        if isinstance(field, dict):
            name = field.get("key") or field.get("name")
        else:
            name = str(field)

        if name:
            categories.append(
                CategoryRule(name=str(name))
            )

    if not categories:
        raise ValueError("Could not determine budget categories")

    raw_history = _get(
        context,
        "history",
        "turns",
        default=[],
    ) or []
    try:
        history_events = list(raw_history)
    except TypeError:
        logger.warning("Ignoring malformed budget history")
        history_events = []

    offer_progress = BudgetOfferProgress.model_validate(
        analyze_offer_progress(history_events)
    )
    history: list[HistoryItem] = []

    for item in history_events:

        try:
            if not isinstance(item, dict):
                raise ValueError("History item must be an object")

            action = _get(item, "action")
            if action == "counteroffer":
                action = "counter"

            history.append(
                HistoryItem(
                    round=int(item["round"]),
                    agent_id=item["agent_id"],
                    agent_name=_get(item, "agent", "agent_name"),
                    action=action,
                    message=item["message"],
                    offer=_numbers(_get(item, "offer")),
                )
            )

        except (KeyError, ValueError, TypeError):
            logger.warning("Skipping malformed budget history item")

    budget_context = BudgetContext(
        total_budget=float(total),
        project_requirements=str(requirements),
        categories=categories,
        round=int(
            _get(context, "current_round", "round", default=1)
        ),
        max_rounds=int(_get(context, "max_rounds", default=10)),
        history=history,
        last_offer=last_offer,
        offer_progress=offer_progress,
    )

    return budget_context, agent


def required_action_of(context: dict) -> str | None:

    evaluation = _get(
        context,
        "offer_evaluation",
        "evaluation",
        "evaluation_context",
        default={},
    ) or {}

    decision = _get(evaluation, "decision", default=None)

    if decision is None:
        decision = context.get("decision")

    if decision == "counteroffer":
        decision = "counter"

    if decision in {"accept", "reject", "counter"}:
        return decision

    return None


async def generate_turn_async(context: dict) -> dict:

    budget_context, agent = context_to_budget(context)

    turn = await agent.take_turn(
        budget_context,
        required_action=required_action_of(context),
    )

    result = turn.model_dump()

    if result["action"] in ("accept", "reject"):
        result["offer"] = None

    return result


async def evaluate_offer_async(context: dict) -> dict:

    budget_context, agent = context_to_budget(context)

    evaluation = await agent.evaluate(budget_context)

    return {
        "decision": evaluation.decision,
        "reasoning": evaluation.reasoning,
        "satisfaction": evaluation.satisfaction,
    }


def _run(coro):

    try:
        asyncio.get_running_loop()

    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def generate_turn(context: dict) -> dict:
    return _run(generate_turn_async(context))


def evaluate_offer(context: dict) -> dict:
    return _run(evaluate_offer_async(context))


def _debug(context: dict) -> None:

    if os.getenv("BUDGET_DEBUG_CONTEXT") == "1":
        print(
            "\n========== BUDGET AGENT CONTEXT ==========",
            flush=True,
        )

        print(
            json.dumps(context, indent=2, default=str),
            flush=True,
        )

        print(
            "==========================================\n",
            flush=True,
        )


class BudgetReasoningAgent:

    async def generate_turn(self, context: dict) -> dict:
        _debug(context)
        return await generate_turn_async(context)


class BudgetEvaluationAgent:

    async def evaluate_offer(self, context: dict) -> dict:
        _debug(context)
        return await evaluate_offer_async(context)
