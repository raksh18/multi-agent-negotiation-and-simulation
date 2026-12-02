"""Registers all scenario agents with the orchestrator. Call register_agents() once at app startup."""
import os

from app.integrations.agents import configure_agents
from app.integrations.budget_adapter import BUDGET_SCENARIO_IDS, BudgetEvaluationAgent, BudgetReasoningAgent
from app.integrations.configure import configure_llm_agents
from app.integrations.dispatcher import ScenarioEvaluationDispatcher, ScenarioReasoningDispatcher
from app.integrations.vendor_pricing_adapter import VendorPricingAgentAdapter


def register_agents() -> None:
    if os.getenv("DISABLE_AGENT_REGISTRATION") == "1":
        return  # the test suite sets this so each test controls agent configuration itself

    reasoning = ScenarioReasoningDispatcher()
    evaluation = ScenarioEvaluationDispatcher()

    reasoning.register(BUDGET_SCENARIO_IDS, BudgetReasoningAgent())
    evaluation.register(BUDGET_SCENARIO_IDS, BudgetEvaluationAgent())
    vendor_pricing_agent = VendorPricingAgentAdapter(configure_llm_agents())
    reasoning.register(["vendor-pricing"], vendor_pricing_agent)
    evaluation.register(["vendor-pricing"], vendor_pricing_agent)

    configure_agents(reasoning_agent=reasoning, evaluation_agent=evaluation)
