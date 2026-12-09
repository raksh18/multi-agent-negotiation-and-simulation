import asyncio
import copy

import pytest

from app.job_offer.agent_adapter import JobOfferReasoningAdapter
from app.job_offer.context import evaluation_context, reasoning_context
from app.job_offer.evaluation_agent import JobOfferEvaluationAgent


def make_context(active_agent_id="employer"):
    agents = {
        "employer": {
            "id": "employer",
            "name": "Hiring Manager",
            "role": "Employer",
            "goals": ["employer private goal"],
            "constraints": ["employer private constraint"],
            "personality": "employer private personality",
            "private_context": {"secret": "employer secret"},
            "type": "ai",
            "is_human": False,
        },
        "candidate": {
            "id": "candidate",
            "name": "Candidate",
            "role": "Job candidate",
            "goals": ["candidate private goal"],
            "constraints": ["candidate private constraint"],
            "personality": "candidate private personality",
            "private_context": {"secret": "candidate secret"},
            "type": "ai",
            "is_human": False,
        },
    }
    history = [{
        "round": 2,
        "agent": "Hiring Manager",
        "agent_id": "employer",
        "action": "offer",
        "offer": {"base_salary": 100000, "vacation_days": 20},
        "message": "Here is our offer",
        "reasoning": "private reasoning from the previous turn",
        "stance": "collaborative",
        "timestamp": "2026-12-09T00:00:00Z",
        "client_action_id": "public-action-id",
    }]
    return {
        "negotiation_id": "private-session-id",
        "scenario_id": "job-offer",
        "scenario": "Job offer negotiation",
        "parameters": {"role": "Engineer"},
        "mode": "simulation",
        "agent": copy.deepcopy(agents[active_agent_id]),
        "agents": list(agents.values()),
        "current_round": 2,
        "max_rounds": 8,
        "current_offer": {"base_salary": 100000, "vacation_days": 20},
        "current_offer_agent_id": "employer",
        "history": history,
        "offer_fields": [{"key": "base_salary"}],
        "evaluation": {"decision": "counter", "reasoning": "evaluator rationale"},
        "offer_evaluation": {
            "decision": "counter",
            "reasoning": "evaluator rationale",
            "private_context": "must not pass",
        },
        "unexpected_private_field": "must not pass",
    }


@pytest.mark.parametrize(
    ("agent_id", "own_secret", "other_secret"),
    [
        ("employer", "employer private goal", "candidate private goal"),
        ("candidate", "candidate private goal", "employer private goal"),
    ],
)
def test_reasoning_projection_keeps_only_active_agent_private_profile(
    agent_id, own_secret, other_secret
):
    context = make_context(agent_id)
    original = copy.deepcopy(context)
    safe = reasoning_context(context)

    assert own_secret in safe["agent"]["goals"]
    own_participant = next(item for item in context["agents"] if item["id"] == agent_id)
    assert safe["agent"]["constraints"] == own_participant["constraints"]
    assert safe["agent"]["personality"] == own_participant["personality"]
    assert safe["agent"]["private_context"] == own_participant["private_context"]
    assert other_secret not in str(safe)
    other_participant = next(item for item in context["agents"] if item["id"] != agent_id)
    for field in ("goals", "constraints", "personality", "private_context"):
        assert str(other_participant[field]) not in str(safe)
    assert "private_context" not in str(safe["agents"])
    assert safe["agents"] == [
        {
            key: participant[key]
            for key in ("id", "name", "role", "type", "is_human")
        }
        for participant in context["agents"]
    ]
    assert "reasoning" not in safe["history"][0]
    assert safe["history"][0]["offer"] == context["history"][0]["offer"]
    assert safe["history"][0]["message"] == context["history"][0]["message"]
    assert safe["history"][0]["action"] == "offer"
    assert safe["history"][0]["timestamp"] == context["history"][0]["timestamp"]
    assert safe["history"][0]["client_action_id"] == "public-action-id"
    assert safe["offer_evaluation"] == {"decision": "counter"}
    assert "unexpected_private_field" not in safe
    assert context == original


@pytest.mark.parametrize("agent_id", ["employer", "candidate"])
def test_reasoning_adapter_routes_the_projected_context(agent_id):
    class StubAgent:
        def __init__(self):
            self.received = None

        async def generate_turn(self, context):
            self.received = context
            return {"action": "reject", "offer": None}

    adapter = JobOfferReasoningAdapter.__new__(JobOfferReasoningAdapter)
    adapter.hr_agent = StubAgent()
    adapter.candidate_agent = StubAgent()
    context = make_context(agent_id)
    original = copy.deepcopy(context)

    result = asyncio.run(adapter.generate_turn(context))

    target = adapter.hr_agent if agent_id == "employer" else adapter.candidate_agent
    assert result == {"action": "reject", "offer": None}
    assert target.received == reasoning_context(context)
    assert context == original


def test_evaluator_receives_minimal_context_without_private_profiles_or_reasoning():
    context = make_context("candidate")
    original = copy.deepcopy(context)
    safe = evaluation_context(context)

    assert safe["agent"]["goals"] == ["candidate private goal"]
    assert safe["agent"]["constraints"] == ["candidate private constraint"]
    assert safe["agent"]["id"] == "candidate"
    assert safe["agent"]["name"] == "Candidate"
    assert safe["agent"]["role"] == "Job candidate"
    assert "personality" not in safe["agent"]
    assert "private_context" not in safe["agent"]
    assert "employer private goal" not in str(safe)
    assert "private_context" not in str(safe)
    assert "reasoning" not in safe["history"][0]
    assert safe["history"][0]["offer"] == context["history"][0]["offer"]
    assert safe["history"][0]["message"] == context["history"][0]["message"]
    assert safe["agents"] == [
        {key: participant[key] for key in ("id", "name", "role", "type", "is_human")}
        for participant in context["agents"]
    ]
    assert "mode" not in safe
    assert "offer_fields" not in safe
    assert "negotiation_id" not in safe
    assert context == original


def test_evaluation_agent_builds_prompt_from_safe_projection():
    class Response:
        content = '{"decision": "accept", "reasoning": "The offer is suitable."}'

    class StubLLM:
        prompt = None

        async def ainvoke(self, prompt):
            self.prompt = prompt
            return Response()

    context = make_context("candidate")
    original = copy.deepcopy(context)
    evaluator = JobOfferEvaluationAgent.__new__(JobOfferEvaluationAgent)
    evaluator.llm = StubLLM()

    result = asyncio.run(evaluator.evaluate_offer(context))

    assert result["decision"] == "accept"
    assert "candidate private goal" in evaluator.llm.prompt
    assert "candidate private constraint" in evaluator.llm.prompt
    assert "employer private goal" not in evaluator.llm.prompt
    assert "candidate private personality" not in evaluator.llm.prompt
    assert "candidate secret" not in evaluator.llm.prompt
    assert "private reasoning from the previous turn" not in evaluator.llm.prompt
    assert "Here is our offer" in evaluator.llm.prompt
    assert "public-action-id" in evaluator.llm.prompt
    assert context == original
