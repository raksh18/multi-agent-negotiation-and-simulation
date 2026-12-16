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
from app.job_offer.structured_output import (
    PRIVACY_RETRY_FEEDBACK,
    PrivateStrategyDisclosureError,
    parse_json_object,
    validate_public_text_privacy,
)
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


@pytest.mark.parametrize(
    ("agent_id", "field", "agent_limit", "global_limit", "expected", "other_field"),
    [
        ("candidate", "candidate_minimum_salary", 110000, 120000, 120000, "employer_maximum_salary"),
        ("employer", "employer_maximum_salary", 180000, 160000, 160000, "candidate_minimum_salary"),
    ],
)
def test_reasoning_and_evaluation_use_effective_active_agent_reservation(
    agent_id, field, agent_limit, global_limit, expected, other_field
):
    context = make_context(agent_id)
    active_agent = next(item for item in context["agents"] if item["id"] == agent_id)
    active_agent["strategy"] = {
        "job_offer": {"enabled": True, field: agent_limit},
    }
    context["agent"] = copy.deepcopy(active_agent)
    context["strategy"] = {
        "job_offer": {
            "enabled": True,
            field: global_limit,
            other_field: 200000,
        },
    }

    for projection in (reasoning_context(context), evaluation_context(context)):
        strategy = projection["agent"]["strategy"]["job_offer"]
        assert strategy[field] == expected
        assert other_field not in strategy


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


class PromptCaptureLLM:
    def __init__(self, result):
        self.prompt = None
        self.result = result

    async def ainvoke(self, prompt):
        self.prompt = prompt
        return type("Response", (), {"content": json.dumps(self.result)})()


def capture_reasoning_prompt(agent_id, context, result):
    agent_type = HRAgent if agent_id == "employer" else CandidateAgent
    target_agent = agent_type.__new__(agent_type)
    target_agent.llm = PromptCaptureLLM(result)

    adapter = JobOfferReasoningAdapter.__new__(JobOfferReasoningAdapter)
    adapter.hr_agent = target_agent if agent_id == "employer" else None
    adapter.candidate_agent = target_agent if agent_id == "candidate" else None

    asyncio.run(adapter.generate_turn(context))
    return target_agent.llm.prompt


def capture_evaluation_prompt(context, result):
    evaluator = JobOfferEvaluationAgent.__new__(JobOfferEvaluationAgent)
    evaluator.llm = PromptCaptureLLM(result)
    asyncio.run(evaluator.evaluate_offer(context))
    return evaluator.llm.prompt


def test_job_offer_parser_accepts_json_and_json_fenced_output():
    assert parse_json_object('{"decision":"accept"}', "test") == {
        "decision": "accept"
    }
    assert parse_json_object(
        '```json\n{"decision":"accept"}\n```',
        "test",
    ) == {"decision": "accept"}


def test_job_offer_parser_rejects_duplicate_json_fields():
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_json_object(
            '{"decision":"reject","decision":"accept"}',
            "Evaluation Agent",
        )


@pytest.mark.parametrize("agent_id", ["employer", "candidate", "evaluation"])
def test_malformed_provider_output_does_not_echo_raw_content(agent_id):
    raw_content = "not-json PRIVATE_RAW_MODEL_RESPONSE"

    class RawLLM:
        async def ainvoke(self, prompt):
            return type("Response", (), {"content": raw_content})()

    context = make_context(
        "candidate" if agent_id == "evaluation" else agent_id
    )
    if agent_id == "evaluation":
        agent = JobOfferEvaluationAgent.__new__(JobOfferEvaluationAgent)
        agent.llm = RawLLM()
        call = lambda: asyncio.run(agent.evaluate_offer(context))
    else:
        agent_type = HRAgent if agent_id == "employer" else CandidateAgent
        reasoning_agent = agent_type.__new__(agent_type)
        reasoning_agent.llm = RawLLM()
        adapter = JobOfferReasoningAdapter.__new__(JobOfferReasoningAdapter)
        adapter.hr_agent = reasoning_agent if agent_id == "employer" else None
        adapter.candidate_agent = reasoning_agent if agent_id == "candidate" else None
        call = lambda: asyncio.run(adapter.generate_turn(context))

    with pytest.raises(ValueError) as error:
        call()
    assert "PRIVATE_RAW_MODEL_RESPONSE" not in str(error.value)


@pytest.mark.parametrize("agent_type", [HRAgent, CandidateAgent])
def test_job_offer_reasoning_rejects_incomplete_or_extra_response_contract(agent_type):
    agent = agent_type.__new__(agent_type)
    valid_response = {
        "action": "counter",
        "offer": make_offer(),
        "message": "Here is a counteroffer.",
        "reasoning": "The terms need revision.",
        "stance": "collaborative",
    }
    assert set(agent.validate_response(valid_response)) == set(valid_response)

    with pytest.raises(ValueError, match="missing fields"):
        agent.validate_response({key: value for key, value in valid_response.items() if key != "reasoning"})

    with pytest.raises(ValueError, match="unsupported fields"):
        agent.validate_response({**valid_response, "unexpected": True})

    with pytest.raises(ValueError, match="missing fields"):
        agent.validate_response({
            **valid_response,
            "offer": {"base_salary": 100000},
        })

    with pytest.raises(ValueError, match="null for accept/reject"):
        agent.validate_response({
            **valid_response,
            "action": "accept",
        }, current_offer=make_offer())


@pytest.mark.parametrize("agent_type", [HRAgent, CandidateAgent])
def test_job_offer_reasoning_rejects_non_finite_offer_values(agent_type):
    agent = agent_type.__new__(agent_type)
    offer = make_offer(base_salary=float("nan"))
    response = {
        "action": "counter",
        "offer": offer,
        "message": "Here is a counteroffer.",
        "reasoning": "The terms need revision.",
        "stance": "collaborative",
    }
    with pytest.raises(ValueError, match="finite number"):
        agent.validate_response(response)


def test_job_offer_evaluator_requires_decision_and_reasoning_only():
    evaluator = JobOfferEvaluationAgent.__new__(JobOfferEvaluationAgent)
    assert evaluator.validate_result({
        "decision": "counteroffer",
        "reasoning": "The offer needs revision.",
    }) == {
        "decision": "counter",
        "reasoning": "The offer needs revision.",
    }

    with pytest.raises(ValueError, match="missing fields"):
        evaluator.validate_result({"decision": "accept"})
    with pytest.raises(ValueError, match="unsupported fields"):
        evaluator.validate_result({
            "decision": "accept",
            "reasoning": "The offer is suitable.",
            "offer": make_offer(),
        })
    with pytest.raises(ValueError, match="reasoning must be a string"):
        evaluator.validate_result({
            "decision": "accept",
            "reasoning": 1,
        })


def test_job_offer_evaluator_cannot_accept_an_incomplete_offer(monkeypatch):
    class Response:
        content = '{"decision":"accept","reasoning":"Looks good."}'

    class StubLLM:
        calls = 0

        async def ainvoke(self, prompt):
            self.calls += 1
            return Response()

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    context = make_context("candidate")
    evaluator = JobOfferEvaluationAgent.__new__(JobOfferEvaluationAgent)
    evaluator.llm = StubLLM()

    with pytest.raises(ValueError, match="missing fields"):
        asyncio.run(evaluator.evaluate_offer(context))
    assert evaluator.llm.calls == 2


def test_job_offer_evaluator_retries_malformed_output_with_validation_feedback(monkeypatch):
    class Response:
        def __init__(self, content):
            self.content = content

    class StubLLM:
        prompts = []
        responses = iter([
            Response("not JSON"),
            Response('{"decision":"counter","reasoning":"More terms are needed."}'),
        ])

        async def ainvoke(self, prompt):
            self.prompts.append(prompt)
            return next(self.responses)

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    context = make_context("candidate")
    evaluator = JobOfferEvaluationAgent.__new__(JobOfferEvaluationAgent)
    evaluator.llm = StubLLM()

    result = asyncio.run(evaluator.evaluate_offer(context))

    assert result["decision"] == "counter"
    assert len(evaluator.llm.prompts) == 2
    assert "previous Evaluation Agent response was invalid" in evaluator.llm.prompts[1]


@pytest.mark.parametrize(
    ("field", "value"),
    [("remote_days", 2.5), ("vacation_days", 20.5), ("base_salary", 10**400)],
)
def test_job_offer_numeric_and_day_constraints_are_validated(field, value):
    offer = make_offer(**{field: value})
    expected_error = "whole number" if field != "base_salary" else "finite number"
    with pytest.raises(ValueError, match=expected_error):
        from app.job_offer.structured_output import validate_job_offer

        validate_job_offer(offer)


@pytest.mark.parametrize(
    ("agent_id", "agent_type", "own_goal", "own_constraint", "other_goal"),
    [
        (
            "employer",
            HRAgent,
            "employer private goal",
            "employer private constraint",
            "candidate private goal",
        ),
        (
            "candidate",
            CandidateAgent,
            "candidate private goal",
            "candidate private constraint",
            "employer private goal",
        ),
    ],
)
def test_hr_and_candidate_prompts_receive_progress_without_other_private_data(
    agent_id, agent_type, own_goal, own_constraint, other_goal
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
    context["strategy"] = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 987654,
            "employer_maximum_salary": 1234567,
        }
    }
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
    assert "Your supplied active agent profile is authoritative for your goals and" in prompt
    assert "constraints." in prompt
    assert "Evaluate each of the five fields in relation to your supplied goals" in prompt
    assert "Before treating the current, previous, or latest offer as a complete Job Offer" in prompt
    assert "non-empty scalar dictionary" in prompt
    assert "does not certify a complete offer" in prompt
    assert "Do not treat every numerical increase or decrease as a concession." in prompt
    assert "Do not claim a repeated proposal unless repeated_offer is true." in prompt
    assert "Before maintaining or repeating your own prior terms, explain why doing so" in prompt
    assert '"no_offers" means it counted no' in prompt
    assert '"first_offer" means it counted one offer' in prompt
    assert "A null previous_offer alone" in prompt
    assert "Do not invent missing terms, numerical limits, or negotiation history." in prompt
    if agent_id == "employer":
        assert "Never invent a salary budget, salary band, maximum" in prompt
        assert "action: one of offer, counter, accept, reject" in prompt
        assert "Do not suggest equity or any offer field outside this list." in prompt
    else:
        assert "Do not invent a competing-offer amount, deadline," in prompt
        assert "action: one of counter, accept, reject" in prompt
        assert "Do not introduce equity or any offer field outside this list." in prompt
    assert "base_salary" in prompt
    assert "bonus_percent" in prompt
    assert "joining_bonus" in prompt
    assert "remote_days" in prompt
    assert "vacation_days" in prompt
    if agent_id == "employer":
        assert '"employer_maximum_salary": 1234567' in prompt
        assert "candidate_minimum_salary" not in prompt
        assert "hard maximum" in prompt
    else:
        assert '"candidate_minimum_salary": 987654' in prompt
        assert "employer_maximum_salary" not in prompt
        assert "hard minimum" in prompt
    assert "850000" not in prompt
    assert "950000" not in prompt
    assert "40000" not in prompt
    assert "50000" not in prompt
    assert own_goal in prompt
    assert own_constraint in prompt
    assert other_goal not in prompt
    assert "PRIVATE_REASONING" not in prompt
    assert "private evaluator reasoning" not in prompt
    assert context == original


def test_candidate_prompt_uses_only_supported_actions_without_waiting():
    context = make_context("candidate")
    prompt = capture_reasoning_prompt(
        "candidate",
        context,
        {
            "action": "counter",
            "offer": make_offer(),
            "message": "Here is a counteroffer.",
            "reasoning": "The terms need adjustment.",
            "stance": "collaborative",
        },
    )

    assert "action: one of counter, accept, reject" in prompt
    assert "wait" not in prompt.lower()
    assert "Do not fabricate an offer when none was supplied." in prompt

    candidate = CandidateAgent.__new__(CandidateAgent)
    with pytest.raises(ValueError, match="Invalid Candidate Agent action"):
        candidate.validate_response({"action": "wait", "offer": None})


@pytest.mark.parametrize("agent_id", ["employer", "candidate"])
def test_reasoning_prompts_distinguish_no_offers_from_first_offer(agent_id):
    context = make_context(agent_id)
    context["history"] = []
    context["current_offer"] = None
    context["current_offer_agent_id"] = None
    context["offer_evaluation"] = None

    if agent_id == "employer":
        result = {
            "action": "offer",
            "offer": make_offer(),
            "message": "Here is an initial offer.",
            "reasoning": "This starts the negotiation.",
            "stance": "collaborative",
        }
    else:
        result = {
            "action": "reject",
            "offer": None,
            "message": "No offer is available to assess.",
            "reasoning": "No offer has been supplied.",
            "stance": "collaborative",
        }

    prompt = capture_reasoning_prompt(agent_id, context, result)

    assert '"progress_status": "no_offers"' in prompt
    assert '"no_offers" means it counted no' in prompt
    assert '"first_offer" means it counted one offer' in prompt
    assert "A null previous_offer alone" in prompt
    assert "does not distinguish" in prompt
    assert "If previous_offer is null, identify this as the first-offer situation." not in prompt


@pytest.mark.parametrize("agent_id", ["employer", "candidate"])
def test_reasoning_prompts_use_first_offer_progress_status(agent_id):
    context = make_context(agent_id)
    if agent_id == "employer":
        context["history"] = [{
            "round": 1,
            "agent": "Candidate",
            "agent_id": "candidate",
            "action": "offer",
            "offer": {"base_salary": 100000, "vacation_days": 20},
            "message": "Here is my offer.",
        }]
        context["current_offer_agent_id"] = "candidate"

    prompt = capture_reasoning_prompt(
        agent_id,
        context,
        {
            "action": "counter",
            "offer": make_offer(),
            "message": "Here is a counteroffer.",
            "reasoning": "The terms need discussion.",
            "stance": "collaborative",
        },
    )

    assert '"progress_status": "first_offer"' in prompt
    assert '"first_offer" means it counted one offer' in prompt
    assert "A null previous_offer alone" in prompt
    assert "does not distinguish" in prompt


def test_evaluator_prompt_uses_no_offers_status_without_assuming_first_offer():
    context = make_context("candidate")
    context["history"] = []
    context["current_offer"] = make_offer()
    context["current_offer_agent_id"] = "employer"

    prompt = capture_evaluation_prompt(
        context,
        {"decision": "counter", "reasoning": "The terms need review."},
    )

    assert '"progress_status": "no_offers"' in prompt
    assert '"no_offers" means it counted no' in prompt
    assert '"first_offer" means it counted one offer' in prompt
    assert "A null previous_offer alone" in prompt
    assert "does not distinguish" in prompt
    assert "If previous_offer is null, identify this as the first-offer situation." not in prompt


@pytest.mark.parametrize("agent_id", ["employer", "candidate"])
def test_reasoning_prompt_does_not_treat_partial_scalar_offer_as_complete(agent_id):
    context = make_context(agent_id)
    progress = reasoning_context(context)["offer_progress"]
    prompt = capture_reasoning_prompt(
        agent_id,
        context,
        {
            "action": "counter",
            "offer": make_offer(),
            "message": "Here is a complete counteroffer.",
            "reasoning": "The available information supports this counter.",
            "stance": "collaborative",
        },
    )

    assert progress["offer_count"] == 1
    assert progress["latest_offer"] == {
        "base_salary": 100000,
        "vacation_days": 20,
    }
    assert "non-empty scalar dictionary" in prompt
    assert "does not certify a complete offer" in prompt
    assert "Compare an individual field only when usable values are present in both" in prompt
    assert "Do not infer missing terms." in prompt
    assert '"base_salary": 100000' in prompt
    assert '"vacation_days": 20' in prompt


def test_evaluator_prompt_does_not_treat_partial_scalar_offer_as_complete():
    context = make_context("candidate")
    progress = evaluation_context(context)["offer_progress"]
    prompt = capture_evaluation_prompt(
        context,
        {"decision": "counter", "reasoning": "More complete terms are needed."},
    )

    assert progress["offer_count"] == 1
    assert progress["latest_offer"] == {
        "base_salary": 100000,
        "vacation_days": 20,
    }
    assert "non-empty scalar dictionary missing some" in prompt
    assert "analyzer inclusion does not make it a complete Job Offer" in prompt
    assert "Compare an individual field only when usable values are present in both" in prompt
    assert "Do not infer missing terms." in prompt
    assert '"base_salary": 100000' in prompt
    assert '"vacation_days": 20' in prompt


@pytest.mark.parametrize("agent_id", ["employer", "candidate", "evaluation"])
def test_repeated_offer_prompt_requires_context_supported_reason(agent_id):
    if agent_id == "evaluation":
        context = make_context("candidate")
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
        context["current_offer"] = history[-1]["offer"]
        context["current_offer_agent_id"] = "employer"
        progress = evaluation_context(context)["offer_progress"]
        prompt = capture_evaluation_prompt(
            context,
            {"decision": "counter", "reasoning": "The repeated terms need review."},
        )
    else:
        context = make_context(agent_id)
        history = make_progress_history()
        if agent_id == "employer":
            repeated_offer = make_offer()
            repeated_agent = "Hiring Manager"
            repeated_agent_id = "employer"
        else:
            repeated_offer = make_offer(
                base_salary=110000,
                bonus_percent=15,
                remote_days=4,
                vacation_days=25,
            )
            repeated_agent = "Candidate"
            repeated_agent_id = "candidate"
        add_offer_event(
            history,
            round_number=3,
            agent=repeated_agent,
            agent_id=repeated_agent_id,
            action="counteroffer",
            offer=repeated_offer,
        )
        context["history"] = history
        context["current_offer"] = repeated_offer
        context["current_offer_agent_id"] = repeated_agent_id
        progress = reasoning_context(context)["offer_progress"]
        prompt = capture_reasoning_prompt(
            agent_id,
            context,
            {
                "action": "counter",
                "offer": make_offer(),
                "message": "Here is my counteroffer.",
                "reasoning": "The terms reflect my goals.",
                "stance": "collaborative",
            },
        )

    assert progress["repeated_offer"] is True
    assert progress["progress_status"] == "repeated"
    assert '"repeated_offer": true' in prompt
    assert '"progress_status": "repeated"' in prompt
    assert (
        "Before maintaining or repeating your own prior terms, explain why doing so"
        in prompt
        or "Before recommending that the receiving agent maintain or repeat its own"
        in prompt
    )
    assert (
        "supports your supplied goals and constraints." in prompt
        or "supported by its goals and constraints." in prompt
    )


def test_evaluator_receives_minimal_context_without_private_profiles_or_reasoning():
    context = make_context("candidate")
    original = copy.deepcopy(context)
    safe = evaluation_context(context)

    assert safe["agent"]["goals"] == ["candidate private goal"]
    assert safe["agent"]["constraints"] == ["candidate private constraint"]
    assert safe["agent"]["personality"] == "candidate private personality"
    assert safe["agent"]["id"] == "candidate"
    assert safe["agent"]["name"] == "Candidate"
    assert safe["agent"]["role"] == "Job candidate"
    assert "employer private personality" not in str(safe)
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


def test_evaluator_reasoning_and_history_reasoning_are_not_projected():
    private_value = "EVALUATOR_PRIVATE_MINIMUM_987654"
    context = make_context("candidate")
    context["offer_evaluation"] = {
        "decision": "counter",
        "reasoning": f"The candidate's private minimum is {private_value}.",
    }
    context["history"][0]["reasoning"] = (
        f"Internal assessment mentions {private_value}."
    )

    for projection in (reasoning_context(context), evaluation_context(context)):
        if "offer_evaluation" in projection:
            assert projection["offer_evaluation"] == {"decision": "counter"}
        assert "reasoning" not in projection["history"][0]
        assert private_value not in str(projection)


@pytest.mark.parametrize(
    ("agent_id", "own_field", "other_field", "own_value", "other_value"),
    [
        ("candidate", "candidate_minimum_salary", "employer_maximum_salary", 90000, 180000),
        ("employer", "employer_maximum_salary", "candidate_minimum_salary", 140000, 70000),
    ],
)
def test_job_offer_projections_include_only_active_reservation(
    agent_id, own_field, other_field, own_value, other_value
):
    context = make_context(agent_id)
    context["strategy"] = {
        "job_offer": {
            "enabled": True,
            own_field: own_value,
            other_field: other_value,
        }
    }
    original = copy.deepcopy(context)

    reasoning = reasoning_context(context)
    evaluation = evaluation_context(context)

    expected = {"job_offer": {"enabled": True, own_field: own_value}}
    assert reasoning["agent"]["strategy"] == expected
    assert evaluation["agent"]["strategy"] == expected
    assert other_field not in str(reasoning)
    assert other_field not in str(evaluation)
    assert context == original


def test_job_offer_per_agent_strategy_overrides_root_without_exposing_other_bound():
    context = make_context("candidate")
    context["strategy"] = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 90000,
            "employer_maximum_salary": 180000,
        }
    }
    context["agent"]["strategy"] = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 100000,
            "employer_maximum_salary": 160000,
        }
    }

    safe = evaluation_context(context)

    assert safe["agent"]["strategy"] == {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 100000,
        }
    }
    assert "employer_maximum_salary" not in str(safe)
    assert "160000" not in str(safe)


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
    context["strategy"] = {
        "job_offer": {
            "enabled": True,
            "candidate_minimum_salary": 100000,
            "employer_maximum_salary": 200000,
        }
    }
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
    assert "candidate private personality" in evaluator.llm.prompt
    assert '"candidate_minimum_salary": 100000' in evaluator.llm.prompt
    assert "200000" not in evaluator.llm.prompt
    assert "treat that reservation as a hard bound" in evaluator.llm.prompt
    assert "candidate secret" not in evaluator.llm.prompt
    assert "private reasoning from the previous turn" not in evaluator.llm.prompt
    assert "PRIVATE_REASONING" not in evaluator.llm.prompt
    assert '"latest_offer_owner_id": "employer"' in evaluator.llm.prompt
    assert "Treat the supplied receiving-agent profile as authoritative" in evaluator.llm.prompt
    assert "Do not invent salary limits, budgets, maximum bonuses" in evaluator.llm.prompt
    assert "Explicitly assess base_salary, bonus_percent, joining_bonus, remote_days," in evaluator.llm.prompt
    assert "and vacation_days against the receiving agent's supplied goals and" in evaluator.llm.prompt
    assert "decision: one of accept, reject, counter" in evaluator.llm.prompt
    assert "non-empty scalar dictionary" in evaluator.llm.prompt
    assert "missing some" in evaluator.llm.prompt
    assert "analyzer inclusion does not make it a complete Job Offer" in evaluator.llm.prompt
    assert "Before recommending that the receiving agent maintain or repeat its own" in evaluator.llm.prompt
    assert "Do not claim a repeated proposal unless repeated_offer is true." in evaluator.llm.prompt
    assert "Do not treat every numerical increase or decrease as a concession." in evaluator.llm.prompt
    assert '"no_offers" means it counted no' in evaluator.llm.prompt
    assert '"first_offer" means it counted one offer' in evaluator.llm.prompt
    assert "A null previous_offer alone" in evaluator.llm.prompt
    assert "does not distinguish" in evaluator.llm.prompt
    assert "employer private personality" not in evaluator.llm.prompt
    assert "Here is our offer" in evaluator.llm.prompt
    assert "public-action-id" in evaluator.llm.prompt
    for field in (
        "base_salary",
        "bonus_percent",
        "joining_bonus",
        "remote_days",
        "vacation_days",
    ):
        assert field in evaluator.llm.prompt
    assert context == original


@pytest.mark.parametrize(
    "message",
    [
        "My minimum salary is 200000.",
        "My minimum salary is 200,000.",
        "My minimum salary is 200000.0.",
        "My reservation is $200,000.00.",
        "Our salary cap is INR 200,000.",
    ],
)
def test_job_offer_privacy_validator_rejects_formatted_private_values(message):
    with pytest.raises(PrivateStrategyDisclosureError) as error:
        validate_public_text_privacy(message, [200000])

    assert str(error.value) == (
        "The public message contains confidential strategy information."
    )
    assert "200000" not in str(error.value)


def test_job_offer_privacy_validator_allows_public_terms_and_unrelated_numbers():
    validate_public_text_privacy(
        "I appreciate the current salary of $200,000.",
        [200000],
        public_offers=[make_offer(base_salary=200000)],
    )
    validate_public_text_privacy(
        "I have 200000 shares in a public fund.",
        [200000],
    )


def test_job_offer_privacy_validator_ignores_missing_optional_values():
    validate_public_text_privacy(
        "My minimum salary is 200000.",
        [None, float("nan"), float("inf")],
    )


@pytest.mark.parametrize(
    "formatted_salary",
    [
        "€200,000",
        "£200,000.00",
        "₹200,000",
        "$200,000",
        "€ 200,000.00",
        "£ 200,000.00",
        "₹ 200,000.00",
        "$ 200,000.00",
    ],
)
def test_job_offer_privacy_validator_extracts_currency_prefixed_values(
    formatted_salary,
):
    with pytest.raises(PrivateStrategyDisclosureError):
        validate_public_text_privacy(
            f"My minimum salary is {formatted_salary}.",
            [200000],
        )


@pytest.mark.parametrize(
    "formatted_salary",
    [
        "€200,000",
        "£200,000.00",
        "₹200,000",
        "$200,000",
        "€ 200,000.00",
        "£ 200,000.00",
        "₹ 200,000.00",
        "$ 200,000.00",
    ],
)
def test_job_offer_privacy_validator_allows_public_currency_salary_offers(
    formatted_salary,
):
    validate_public_text_privacy(
        f"We can offer {formatted_salary} base salary.",
        [200000],
        public_offers=[make_offer(base_salary=200000)],
    )


@pytest.mark.parametrize(
    ("agent_id", "private_key", "private_value", "other_key", "other_value"),
    [
        ("candidate", "candidate_min_salary", 987654, "employer_max_salary", 1789012),
        ("employer", "employer_max_salary", 1789012, "candidate_min_salary", 987654),
    ],
)
def test_job_offer_private_parameter_aliases_are_removed_from_prompts(
    agent_id, private_key, private_value, other_key, other_value
):
    from app.services.negotiation_service import (
        _include_reasoning,
        _public_parameters,
    )

    context = make_context(agent_id)
    context["parameters"].update({
        private_key: private_value,
        other_key: other_value,
    })

    for projection in (reasoning_context(context), evaluation_context(context)):
        assert projection["parameters"] == {"role": "Engineer"}
        strategy = projection["agent"]["strategy"]["job_offer"]
        expected_field = (
            "candidate_minimum_salary"
            if agent_id == "candidate"
            else "employer_maximum_salary"
        )
        unexpected_field = (
            "employer_maximum_salary"
            if agent_id == "candidate"
            else "candidate_minimum_salary"
        )
        assert strategy[expected_field] == private_value
        assert unexpected_field not in strategy
        assert str(other_value) not in str(projection)
    assert _public_parameters(context) == {"role": "Engineer"}
    assert not _include_reasoning(context)


@pytest.mark.parametrize(
    ("agent_id", "private_key", "private_value", "private_field", "private_text"),
    [
        (
            "candidate",
            "candidate_minimum_salary",
            987654,
            "message",
            "My minimum salary is 987,654.",
        ),
        (
            "employer",
            "employer_maximum_salary",
            1789012,
            "message",
            "Our confidential salary cap is $1,789,012.00.",
        ),
        (
            "candidate",
            "candidate_minimum_salary",
            987654,
            "stance",
            "My minimum salary is 987,654.",
        ),
    ],
)
def test_job_offer_privacy_violation_retries_and_accepts_corrected_message(
    monkeypatch, agent_id, private_key, private_value, private_field, private_text
):
    class Response:
        def __init__(self, content):
            self.content = json.dumps(content)

    class StubLLM:
        def __init__(self):
            self.prompts = []
            rejected_response = {
                "action": "counter",
                "offer": make_offer(base_salary=110000),
                "message": "I would like to discuss the complete package.",
                "reasoning": "Revise the package.",
                "stance": "collaborative",
            }
            rejected_response[private_field] = private_text
            self.responses = iter([
                rejected_response,
                {
                    "action": "counter",
                    "offer": make_offer(base_salary=110000),
                    "message": "I would like to discuss the complete package.",
                    "reasoning": "The package has room to improve.",
                    "stance": "collaborative",
                },
            ])

        async def ainvoke(self, prompt):
            self.prompts.append(prompt)
            return Response(next(self.responses))

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    context = make_context(agent_id)
    context["parameters"][private_key] = private_value
    target_agent_type = HRAgent if agent_id == "employer" else CandidateAgent
    target_agent = target_agent_type.__new__(target_agent_type)
    target_agent.llm = StubLLM()
    adapter = JobOfferReasoningAdapter.__new__(JobOfferReasoningAdapter)
    adapter.hr_agent = target_agent if agent_id == "employer" else None
    adapter.candidate_agent = target_agent if agent_id == "candidate" else None

    result = asyncio.run(adapter.generate_turn(context))

    assert result["action"] == "counter"
    assert len(target_agent.llm.prompts) == 2
    assert PRIVACY_RETRY_FEEDBACK in target_agent.llm.prompts[1]
    assert str(private_value) not in PRIVACY_RETRY_FEEDBACK


def test_candidate_privacy_retry_exhaustion_does_not_accept_offer(monkeypatch):
    class Response:
        content = json.dumps({
            "action": "accept",
            "offer": None,
            "message": "My minimum salary is 987,654.",
            "reasoning": "The offer is acceptable.",
            "stance": "collaborative",
        })

    class StubLLM:
        calls = 0

        async def ainvoke(self, prompt):
            self.calls += 1
            return Response()

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    context = make_context("candidate")
    context["current_offer"] = make_offer()
    context["parameters"]["candidate_minimum_salary"] = 987654
    candidate = CandidateAgent.__new__(CandidateAgent)
    candidate.llm = StubLLM()
    adapter = JobOfferReasoningAdapter.__new__(JobOfferReasoningAdapter)
    adapter.hr_agent = None
    adapter.candidate_agent = candidate

    with pytest.raises(PrivateStrategyDisclosureError):
        asyncio.run(adapter.generate_turn(context))

    assert candidate.llm.calls == 2
