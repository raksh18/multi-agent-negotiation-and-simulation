import asyncio
import copy
import json

import pytest

from app.job_offer.agent_adapter import JobOfferReasoningAdapter
from app.job_offer.candidate_agent import CandidateAgent
from app.job_offer.context import (
    JobOfferOfferProgress,
    evaluation_context,
    reasoning_context,
)
from app.job_offer.evaluation_agent import JobOfferEvaluationAgent
from app.job_offer.hr_agent import HRAgent
from app.orchestrator.history_manager import HistoryManager


def make_offer(
    *,
    base_salary=100000,
    bonus_percent=10,
    joining_bonus=25000,
    remote_days=2,
    vacation_days=20,
):
    return {
        "base_salary": base_salary,
        "bonus_percent": bonus_percent,
        "joining_bonus": joining_bonus,
        "remote_days": remote_days,
        "vacation_days": vacation_days,
    }


def add_offer_event(history, *, round_number, agent, agent_id, action, offer):
    return HistoryManager().add_event(
        {"current_round": round_number, "history": history},
        agent=agent,
        agent_id=agent_id,
        action=action,
        offer=offer,
        message=f"Public {action}",
        reasoning=f"PRIVATE_REASONING_{agent_id}",
        stance="collaborative",
    )


def make_progress_history():
    history = []
    add_offer_event(
        history,
        round_number=1,
        agent="Hiring Manager",
        agent_id="employer",
        action="offer",
        offer=make_offer(),
    )
    add_offer_event(
        history,
        round_number=2,
        agent="Candidate",
        agent_id="candidate",
        action="counteroffer",
        offer=make_offer(
            base_salary=110000,
            bonus_percent=15,
            remote_days=4,
            vacation_days=25,
        ),
    )
    return history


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


def test_job_offer_first_proposal_is_typed_and_shared_by_both_projections():
    context = make_context()
    original = copy.deepcopy(context)

    reasoning = reasoning_context(context)["offer_progress"]
    evaluation = evaluation_context(context)["offer_progress"]

    assert JobOfferOfferProgress.model_validate(reasoning).progress_status == "first_offer"
    assert reasoning["previous_offer"] is None
    assert reasoning["latest_offer_owner_id"] == "employer"
    assert reasoning["latest_offer"] == context["history"][0]["offer"]
    assert evaluation == reasoning
    assert context == original


def test_job_offer_progress_tracks_changed_and_unchanged_terms_and_owners():
    context = make_context("candidate")
    context["history"] = make_progress_history()
    original = copy.deepcopy(context)

    reasoning = reasoning_context(context)["offer_progress"]
    evaluation = evaluation_context(context)["offer_progress"]

    assert reasoning["previous_offer_owner_id"] == "employer"
    assert reasoning["previous_offer_owner"] == "Hiring Manager"
    assert reasoning["latest_offer_owner_id"] == "candidate"
    assert reasoning["latest_offer_owner"] == "Candidate"
    assert reasoning["changed_fields"] == {
        "base_salary": {"previous": 100000, "current": 110000},
        "bonus_percent": {"previous": 10, "current": 15},
        "remote_days": {"previous": 2, "current": 4},
        "vacation_days": {"previous": 20, "current": 25},
    }
    assert reasoning["unchanged_fields"] == ["joining_bonus"]
    assert reasoning["progress_status"] == "changed"
    assert reasoning["repeated_offer"] is False
    assert evaluation == reasoning
    assert "reasoning" not in str(reasoning)
    assert "PRIVATE_REASONING" not in str(reasoning)
    assert context == original


def test_job_offer_progress_marks_repeated_earlier_proposal_with_latest_owners():
    context = make_context("employer")
    history = make_progress_history()
    add_offer_event(
        history,
        round_number=3,
        agent="Hiring Manager",
        agent_id="employer",
        action="counteroffer",
        offer=make_offer(),
    )
    context["history"] = history

    progress = reasoning_context(context)["offer_progress"]

    assert progress["previous_offer_owner_id"] == "candidate"
    assert progress["latest_offer_owner_id"] == "employer"
    assert progress["repeated_offer"] is True
    assert progress["progress_status"] == "repeated"


@pytest.mark.parametrize(
    ("history", "invalid_offer_count", "offer_count"),
    [
        (None, 0, 0),
        (42, 0, 0),
        ("not history", 0, 0),
        ([None, {"action": "counteroffer", "offer": []}], 1, 0),
    ],
)
def test_job_offer_projections_handle_missing_or_malformed_history(
    history, invalid_offer_count, offer_count
):
    context = make_context()
    context["history"] = history
    original = copy.deepcopy(context)

    reasoning = reasoning_context(context)
    evaluation = evaluation_context(context)

    for safe in (reasoning, evaluation):
        assert safe["offer_progress"]["offer_count"] == offer_count
        assert safe["offer_progress"]["invalid_offer_count"] == invalid_offer_count
        assert safe["offer_progress"]["progress_status"] == "no_offers"
    assert reasoning["offer_progress"] == evaluation["offer_progress"]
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


@pytest.mark.parametrize(
    ("agent_id", "agent_type", "own_goal", "other_goal"),
    [
        ("employer", HRAgent, "employer private goal", "candidate private goal"),
        ("candidate", CandidateAgent, "candidate private goal", "employer private goal"),
    ],
)
def test_hr_and_candidate_prompts_receive_progress_without_other_private_data(
    agent_id, agent_type, own_goal, other_goal
):
    class Response:
        content = json.dumps({
            "action": "counter",
            "offer": make_offer(base_salary=105000, bonus_percent=12),
            "message": "Here is a revised proposal.",
            "reasoning": "The terms can be adjusted.",
            "stance": "collaborative",
        })

    class StubLLM:
        prompt = None

        async def ainvoke(self, prompt):
            self.prompt = prompt
            return Response()

    context = make_context(agent_id)
    history = make_progress_history()
    if agent_id == "candidate":
        add_offer_event(
            history,
            round_number=3,
            agent="Hiring Manager",
            agent_id="employer",
            action="counteroffer",
            offer=make_offer(
                base_salary=105000,
                bonus_percent=12,
                remote_days=3,
                vacation_days=22,
            ),
        )
    context["history"] = history
    context["current_offer"] = history[-1]["offer"]
    context["current_offer_agent_id"] = history[-1]["agent_id"]
    context["offer_evaluation"] = {
        "decision": "counter",
        "reasoning": "private evaluator reasoning",
    }
    original = copy.deepcopy(context)
    target_agent = agent_type.__new__(agent_type)
    target_agent.llm = StubLLM()
    adapter = JobOfferReasoningAdapter.__new__(JobOfferReasoningAdapter)
    adapter.hr_agent = target_agent if agent_id == "employer" else None
    adapter.candidate_agent = target_agent if agent_id == "candidate" else None

    result = asyncio.run(adapter.generate_turn(context))
    prompt = target_agent.llm.prompt

    assert result["action"] == "counter"
    expected_previous_owner = "employer" if agent_id == "employer" else "candidate"
    expected_latest_owner = "candidate" if agent_id == "employer" else "employer"
    assert f'"previous_offer_owner_id": "{expected_previous_owner}"' in prompt
    assert f'"latest_offer_owner_id": "{expected_latest_owner}"' in prompt
    assert '"progress_status": "changed"' in prompt
    assert '"remote_days": {' in prompt
    assert '"vacation_days": {' in prompt
    assert "Do not treat every numerical increase or decrease as a concession." in prompt
    assert "Do not claim a repeated proposal unless repeated_offer is true." in prompt
    assert "If previous_offer is null, identify this as the first-offer situation." in prompt
    assert "Do not invent salary ranges, competing offers, company budgets, market rates" in prompt
    assert own_goal in prompt
    assert other_goal not in prompt
    assert "PRIVATE_REASONING" not in prompt
    assert "private evaluator reasoning" not in prompt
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
    history = make_progress_history()
    history[0]["message"] = "Here is our offer"
    history[0]["client_action_id"] = "public-action-id"
    add_offer_event(
        history,
        round_number=3,
        agent="Hiring Manager",
        agent_id="employer",
        action="counteroffer",
        offer=make_offer(
            base_salary=105000,
            bonus_percent=12,
            remote_days=3,
            vacation_days=22,
        ),
    )
    context["history"] = history
    context["current_offer"] = history[-1]["offer"]
    context["current_offer_agent_id"] = "employer"
    original = copy.deepcopy(context)
    reasoning_progress = reasoning_context(context)["offer_progress"]
    evaluation_progress = evaluation_context(context)["offer_progress"]
    evaluator = JobOfferEvaluationAgent.__new__(JobOfferEvaluationAgent)
    evaluator.llm = StubLLM()

    result = asyncio.run(evaluator.evaluate_offer(context))

    assert result["decision"] == "accept"
    assert evaluation_progress == reasoning_progress
    assert '"previous_offer_owner_id": "candidate"' in evaluator.llm.prompt
    assert '"latest_offer_owner_id": "employer"' in evaluator.llm.prompt
    assert '"progress_status": "changed"' in evaluator.llm.prompt
    assert '"remote_days": {' in evaluator.llm.prompt
    assert '"vacation_days": {' in evaluator.llm.prompt
    assert "candidate private goal" in evaluator.llm.prompt
    assert "candidate private constraint" in evaluator.llm.prompt
    assert "employer private goal" not in evaluator.llm.prompt
    assert "candidate private personality" not in evaluator.llm.prompt
    assert "candidate secret" not in evaluator.llm.prompt
    assert "private reasoning from the previous turn" not in evaluator.llm.prompt
    assert "PRIVATE_REASONING" not in evaluator.llm.prompt
    assert '"latest_offer_owner_id": "employer"' in evaluator.llm.prompt
    assert "Do not treat every numerical increase or decrease as a concession." in evaluator.llm.prompt
    assert "Do not claim a repeated proposal unless repeated_offer is true." in evaluator.llm.prompt
    assert "If previous_offer is null, identify this as the first-offer situation." in evaluator.llm.prompt
    assert "Here is our offer" in evaluator.llm.prompt
    assert "public-action-id" in evaluator.llm.prompt
    assert context == original
