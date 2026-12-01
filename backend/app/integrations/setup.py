"""Registers all scenario agents with the orchestrator. Call register_agents() once at app startup."""
import os

from app.integrations.agents import configure_agents
from app.integrations.budget_adapter import BUDGET_SCENARIO_IDS, BudgetEvaluationAgent, BudgetReasoningAgent
from app.integrations.dispatcher import ScenarioEvaluationDispatcher, ScenarioReasoningDispatcher


def register_agents() -> None:
    if os.getenv("DISABLE_AGENT_REGISTRATION") == "1":
        return  # the test suite sets this so each test controls agent configuration itself

    reasoning = ScenarioReasoningDispatcher()
    evaluation = ScenarioEvaluationDispatcher()

    reasoning.register(BUDGET_SCENARIO_IDS, BudgetReasoningAgent())
    evaluation.register(BUDGET_SCENARIO_IDS, BudgetEvaluationAgent())
    # Teammates: register the vendor-pricing and job-offer agents here the same way, e.g.
    #   reasoning.register(["vendor-pricing"], VendorReasoningAgent())

    configure_agents(reasoning_agent=reasoning, evaluation_agent=evaluation)