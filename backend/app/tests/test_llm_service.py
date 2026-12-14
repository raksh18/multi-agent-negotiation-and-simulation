import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from app.services import llm
from app.orchestrator.budget_agent import AgentTurnError, BudgetAgent
from app.schemas.budget import (
    AgentTurn,
    BudgetContext,
    BudgetRequest,
    CategoryRule,
)
from app.services.budget_allocation_service import BudgetAllocationService


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


class FakeCompletions:
    def __init__(self, failures=0):
        self.calls = []
        self.failures_remaining = failures

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.failures_remaining:
            self.failures_remaining -= 1
            raise ConnectionError("provider temporarily unavailable")
        return kwargs["response_model"].model_validate({"answer": "parsed"})


class FakeClient:
    def __init__(self, completions):
        self.chat = self
        self.completions = completions


class ScriptedCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return kwargs["response_model"].model_validate(response)


def install_scripted_provider(monkeypatch, responses):
    completions = ScriptedCompletions(responses)
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)

    async def no_sleep(delay):
        return None

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    return completions


def make_budget_agent(max_attempts=5):
    return BudgetAgent(
        agent_id="finance",
        name="Finance Lead",
        role="Budget holder",
        goals=["protect the total budget"],
        constraints=[],
        personality="risk-averse",
        model="gemini/project-budget-primary",
        max_attempts=max_attempts,
        fallback_models=["gemini/project-budget-fallback"],
    )


def make_budget_context():
    return BudgetContext(
        total_budget=100,
        project_requirements="Build a reliable web application.",
        categories=[
            CategoryRule(name="development", min_amount=20, max_amount=80),
            CategoryRule(name="operations", min_amount=20, max_amount=80),
        ],
        round=1,
        max_rounds=3,
    )


def valid_agent_turn():
    return {
        "action": "reject",
        "message": "The proposal needs revision.",
        "reasoning": "It does not meet the stated requirements.",
        "stance": "firm",
        "offer": None,
    }


def test_ollama_uses_json_mode_and_returns_validated_model(monkeypatch):
    from instructor import Mode

    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    completions = FakeCompletions()
    requested_modes = []
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: requested_modes.append(mode) or FakeClient(completions))
    result = asyncio.run(llm.structured_call(
        Answer, "system", "input context", model="ollama_chat/qwen2.5:3b-instruct", fallback_models=[]
    ))
    assert result == Answer(answer="parsed")
    assert requested_modes == [Mode.JSON]
    assert completions.calls[0]["response_model"] is Answer
    assert completions.calls[0]["timeout"] == 60


def test_transient_failure_uses_only_explicit_scenario_fallbacks(monkeypatch):
    from instructor import Mode

    completions = FakeCompletions(failures=1)
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setattr(llm, "_is_transient", lambda exc: isinstance(exc, ConnectionError))
    async def no_sleep(delay):
        return None

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(llm.random, "uniform", lambda a, b: 0)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini/global-fallback")

    result = asyncio.run(llm.structured_call(
        Answer,
        "system",
        "input",
        model="ollama_chat/qwen2.5:3b-instruct",
        fallback_models=["gemini/project-budget-fallback"],
    ))
    assert result.answer == "parsed"
    assert [call["model"] for call in completions.calls] == [
        "ollama_chat/qwen2.5:3b-instruct",
        "gemini/project-budget-fallback",
    ]
    assert all(call["timeout"] == 12.5 for call in completions.calls)
    assert all(call["fallbacks"] == [] for call in completions.calls)
    assert Mode.JSON in [llm._mode_for_model(call["model"]) for call in completions.calls]


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("LLM_MAX_ATTEMPTS", "0", "LLM_MAX_ATTEMPTS"),
        ("LLM_MAX_ATTEMPTS", "6", "LLM_MAX_ATTEMPTS"),
        ("LLM_MAX_ATTEMPTS", "invalid", "LLM_MAX_ATTEMPTS"),
        ("LLM_TIMEOUT_SECONDS", "0", "LLM_TIMEOUT_SECONDS"),
        ("LLM_TIMEOUT_SECONDS", "NaN", "LLM_TIMEOUT_SECONDS"),
        ("LLM_TIMEOUT_SECONDS", "301", "LLM_TIMEOUT_SECONDS"),
    ],
)
def test_invalid_retry_and_timeout_settings_fail_before_provider_call(
    monkeypatch, name, value, message
):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=message):
        asyncio.run(llm.structured_call(Answer, "system", "input", model="test/model"))


@pytest.mark.parametrize(
    ("failure", "expected_calls"),
    [
        ("empty response", 1),
        ("invalid JSON", 3),
        ("response missing required fields", 3),
    ],
)
def test_non_transient_and_schema_response_failures(monkeypatch, failure, expected_calls):
    class InvalidClient:
        chat = None
        completions = None

        def __init__(self):
            self.chat = self
            self.completions = self
            self.calls = 0

        async def create(self, **kwargs):
            self.calls += 1
            if failure == "invalid JSON":
                raise json.JSONDecodeError("Invalid JSON", "{", 0)
            if failure == "response missing required fields":
                Answer.model_validate({})
            raise ValueError(failure)

    client = InvalidClient()
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    with pytest.raises(Exception):
        asyncio.run(llm.structured_call(
            Answer, "system", "input", model="ollama_chat/qwen2.5:3b-instruct",
            fallback_models=["gemini/should-not-run"],
        ))
    assert client.calls == expected_calls


@pytest.mark.parametrize("payload", [{}, {"answer": None}, {"answer": "x", "extra": 1}])
def test_response_model_rejects_empty_missing_and_extra_fields(payload):
    with pytest.raises(ValueError):
        Answer.model_validate(payload)


def test_structured_output_first_invalid_second_valid(monkeypatch):
    class RecoveryCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                try:
                    Answer.model_validate({})
                except ValidationError as exc:
                    raise exc
            return Answer(answer="recovered")

    completions = RecoveryCompletions()
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")

    result = asyncio.run(llm.structured_call(
        Answer,
        "system",
        "input",
        model="ollama_chat/qwen",
        fallback_models=[],
    ))

    assert result.answer == "recovered"
    assert len(completions.calls) == 2
    assert "VALIDATION FEEDBACK" in completions.calls[1]["messages"][2]["content"]


def test_structured_output_all_attempts_invalid(monkeypatch):
    class InvalidCompletions:
        async def create(self, **kwargs):
            Answer.model_validate({})

    client = FakeClient(InvalidCompletions())
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")

    with pytest.raises(ValidationError):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "input",
            model="ollama_chat/qwen",
            fallback_models=[],
        ))


def test_structured_validation_logs_do_not_include_rejected_input(monkeypatch, caplog):
    class NumericAnswer(BaseModel):
        count: int

    private_value = "PRIVATE_THRESHOLD_187654"

    class InvalidCompletions:
        async def create(self, **kwargs):
            NumericAnswer.model_validate({"count": private_value})

    client = FakeClient(InvalidCompletions())
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "1")

    with pytest.raises(ValidationError):
        asyncio.run(llm.structured_call(
            NumericAnswer,
            "system",
            "input",
            model="ollama_chat/qwen",
            fallback_models=[],
        ))

    assert private_value not in caplog.text
    assert "error_category=ValidationError" in caplog.text


@pytest.mark.parametrize(
    ("provider_error", "transient"),
    [
        (ValueError("PRIVATE_THRESHOLD_187654"), False),
        (ConnectionError("PRIVATE_THRESHOLD_187654"), True),
    ],
)
def test_provider_failure_logs_do_not_include_exception_text(
    monkeypatch,
    caplog,
    provider_error,
    transient,
):
    class FailedCompletions:
        async def create(self, **kwargs):
            raise provider_error

    client = FakeClient(FailedCompletions())
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setattr(llm, "_is_transient", lambda exc: transient)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "1")

    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "input",
            model="ollama_chat/qwen",
            fallback_models=[],
        ))

    assert "PRIVATE_THRESHOLD_187654" not in caplog.text
    assert f"error_category={type(provider_error).__name__}" in caplog.text


def test_structured_output_timeout_is_not_treated_as_validation(monkeypatch):
    class TimeoutCompletions:
        async def create(self, **kwargs):
            raise TimeoutError("provider timed out")

    client = FakeClient(TimeoutCompletions())
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setattr(llm, "_is_transient", lambda exc: isinstance(exc, TimeoutError))
    async def no_sleep(delay):
        return None
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")

    with pytest.raises(RuntimeError, match="All configured AI models"):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "input",
            model="ollama_chat/qwen",
            fallback_models=[],
        ))


def test_structured_output_fallback_exhaustion(monkeypatch):
    class ExhaustedCompletions:
        async def create(self, **kwargs):
            Answer.model_validate({})

    client = FakeClient(ExhaustedCompletions())
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")

    with pytest.raises(ValidationError):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "input",
            model="ollama_chat/qwen-primary",
            fallback_models=["ollama_chat/qwen-fallback"],
        ))


def test_primary_validation_feedback_is_sent_to_fallback(monkeypatch):
    class FeedbackCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                try:
                    Answer.model_validate({})
                except ValidationError as exc:
                    raise exc
            return Answer(answer="fallback recovered")

    completions = FeedbackCompletions()
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")

    result = asyncio.run(llm.structured_call(
        Answer,
        "system",
        "original request",
        model="ollama_chat/primary",
        fallback_models=["ollama_chat/fallback"],
    ))

    assert result.answer == "fallback recovered"
    assert len(completions.calls) == 2
    assert completions.calls[0]["model"] == "ollama_chat/primary"
    assert completions.calls[1]["model"] == "ollama_chat/fallback"
    fallback_user = completions.calls[1]["messages"][1]["content"]
    feedback = completions.calls[1]["messages"][2]["content"]
    assert "original request" in fallback_user
    assert "VALIDATION FEEDBACK" in feedback
    assert "missing" in feedback


def test_primary_schema_failure_followed_by_fallback_network_failure(monkeypatch):
    class NetworkCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                Answer.model_validate({})
            raise ConnectionError("fallback network unavailable")

    completions = NetworkCompletions()
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setattr(llm, "_is_transient", lambda exc: isinstance(exc, ConnectionError))
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")

    with pytest.raises(ConnectionError, match="fallback network unavailable"):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "original request",
            model="ollama_chat/primary",
            fallback_models=["ollama_chat/fallback"],
        ))
    assert [call["model"] for call in completions.calls] == [
        "ollama_chat/primary",
        "ollama_chat/fallback",
    ]


def test_primary_schema_failure_followed_by_fallback_authentication_failure(monkeypatch):
    class AuthenticationCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                Answer.model_validate({})
            exc = PermissionError("invalid API key")
            exc.status_code = 401
            raise exc

    completions = AuthenticationCompletions()
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")

    with pytest.raises(PermissionError, match="invalid API key"):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "original request",
            model="ollama_chat/primary",
            fallback_models=["ollama_chat/fallback"],
        ))


def test_attempt_budget_is_shared_across_primary_and_fallback(monkeypatch):
    class ExhaustedCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            raise ValueError("Missing required field: answer")

    completions = ExhaustedCompletions()
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")

    with pytest.raises(ValueError, match="Missing required field"):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "input",
            model="ollama_chat/primary",
            fallback_models=["ollama_chat/fallback"],
        ))
    assert len(completions.calls) <= 3
    assert all(call["max_retries"] == 0 for call in completions.calls)


def test_provider_error_text_is_not_schema_classified_or_retried(monkeypatch):
    secret = "PRIVATE_PROVIDER_RESPONSE_746219"

    class ProviderFailure:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            raise RuntimeError(f"Upstream invalid JSON response: {secret}")

    completions = ProviderFailure()
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")

    with pytest.raises(RuntimeError, match="Upstream invalid JSON"):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "input",
            model="ollama_chat/primary",
            fallback_models=["ollama_chat/fallback"],
        ))

    assert len(completions.calls) == 1
    assert secret not in completions.calls[0]["messages"][1]["content"]


def test_validation_feedback_omits_raw_validation_messages(monkeypatch):
    secret = "PRIVATE_VALIDATION_CONTENT_391827"
    private_context = "PRIVATE_NEGOTIATION_CONTEXT_584103"

    class CheckedAnswer(BaseModel):
        answer: str

        @field_validator("answer")
        @classmethod
        def reject_value(cls, value):
            if value == secret:
                raise ValueError(f"Rejected content: {value}")
            return value

    class FeedbackCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                return CheckedAnswer.model_validate({"answer": secret})
            return CheckedAnswer(answer="valid")

    completions = FeedbackCompletions()
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")

    result = asyncio.run(llm.structured_call(
        CheckedAnswer,
        "system",
        private_context,
        model="ollama_chat/primary",
        fallback_models=[],
    ))

    assert result.answer == "valid"
    messages = completions.calls[1]["messages"]
    assert private_context in messages[1]["content"]
    feedback = messages[2]["content"]
    assert "VALIDATION FEEDBACK" in feedback
    assert secret not in feedback
    assert private_context not in feedback
    assert "Rejected content" not in feedback


def test_shared_attempt_logs_use_global_attempt_numbers(monkeypatch, caplog):
    class InvalidCompletions:
        async def create(self, **kwargs):
            Answer.model_validate({})

    client = FakeClient(InvalidCompletions())
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")

    with pytest.raises(ValidationError):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "input",
            model="ollama_chat/primary",
            fallback_models=["ollama_chat/fallback"],
        ))

    assert "(attempt 1/2)" in caplog.text
    assert "(attempt 2/2)" in caplog.text


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (json.JSONDecodeError("Malformed JSON", "{", 1), True),
        (ValueError("Missing required field: answer"), False),
        (ValueError("Invalid enum value"), False),
        (ValueError("Invalid numeric value"), False),
        (ValueError("tool_call response shape is invalid"), False),
        (RuntimeError("provider returned an invalid response format"), False),
        (TimeoutError("provider timed out"), False),
        (ConnectionError("network unavailable"), False),
        (PermissionError("invalid API key"), False),
    ],
)
def test_schema_errors_are_classified_separately(error, expected):
    from app.services.structured_output import is_schema_validation_error

    assert is_schema_validation_error(error) is expected


def test_pydantic_validation_error_is_schema_classified():
    from app.services.structured_output import is_schema_validation_error

    with pytest.raises(ValidationError) as error:
        Answer.model_validate({})

    assert is_schema_validation_error(error.value)


def test_wrapped_provider_error_is_not_schema_classified():
    from app.services.structured_output import is_schema_validation_error

    try:
        raise json.JSONDecodeError("Invalid JSON", "{", 0)
    except json.JSONDecodeError as cause:
        try:
            raise RuntimeError("provider failed while parsing its response") from cause
        except RuntimeError as error:
            assert not is_schema_validation_error(error)


def test_instructor_retry_exception_classifies_underlying_schema_error():
    from instructor.core import InstructorRetryException

    from app.services.structured_output import is_schema_validation_error

    with pytest.raises(ValidationError) as schema_error:
        Answer.model_validate({})
    retry_error = InstructorRetryException(
        "retry exhausted",
        n_attempts=1,
        total_usage=None,
    )
    retry_error.last_attempt = SimpleNamespace(
        exception=lambda: schema_error.value,
    )

    assert is_schema_validation_error(retry_error)


def test_instructor_retry_exception_does_not_classify_provider_error():
    from instructor.core import InstructorRetryException

    from app.services.structured_output import is_schema_validation_error

    provider_error = ConnectionError("provider unavailable")
    retry_error = InstructorRetryException(
        "retry exhausted",
        n_attempts=1,
        total_usage=None,
    )
    retry_error.last_attempt = SimpleNamespace(
        exception=lambda: provider_error,
    )

    assert not is_schema_validation_error(retry_error)


def test_installed_instructor_failed_attempt_classifies_schema_error_without_echo():
    from instructor.core import FailedAttempt, InstructorRetryException

    from app.services.structured_output import (
        bounded_validation_feedback,
        is_schema_validation_error,
    )

    secret = "PRIVATE_VALIDATION_SENTINEL_654321"
    with pytest.raises(ValidationError) as schema_error:
        Answer.model_validate({"answer": {"private": secret}})
    retry_error = InstructorRetryException(
        "retry exhausted",
        n_attempts=1,
        total_usage=None,
        failed_attempts=[
            FailedAttempt(
                attempt_number=1,
                exception=schema_error.value,
            )
        ],
    )

    assert is_schema_validation_error(retry_error)
    assert secret not in bounded_validation_feedback(retry_error)


@pytest.mark.parametrize(
    ("underlying", "expected_transient"),
    [
        (ConnectionError("network unavailable"), True),
        (RuntimeError("unauthorized"), False),
        (RuntimeError("rate limited"), True),
    ],
)
def test_installed_instructor_failed_attempt_preserves_provider_classification(
    underlying, expected_transient
):
    from instructor.core import FailedAttempt, InstructorRetryException

    from app.services.structured_output import is_schema_validation_error

    if str(underlying) == "unauthorized":
        underlying.status_code = 401
    elif str(underlying) == "rate limited":
        underlying.status_code = 429
    retry_error = InstructorRetryException(
        "retry exhausted",
        n_attempts=1,
        total_usage=None,
        failed_attempts=[
            FailedAttempt(
                attempt_number=1,
                exception=underlying,
            )
        ],
    )

    assert not is_schema_validation_error(retry_error)
    assert llm._is_transient(retry_error) is expected_transient


def test_attempt_budget_rejects_remaining_count_above_limit():
    with pytest.raises(ValueError, match="between zero and its limit"):
        llm.LLMAttemptBudget(limit=1, remaining=2)


def test_structured_call_rejects_mutated_attempt_budget_before_provider_call(monkeypatch):
    completions = FakeCompletions()
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)

    budget = llm.LLMAttemptBudget(limit=1, remaining=1)
    budget.remaining = 2
    with pytest.raises(ValueError, match="between zero and its limit"):
        asyncio.run(llm.structured_call(
            Answer,
            "system",
            "input",
            model="ollama_chat/qwen",
            fallback_models=["ollama_chat/fallback"],
            attempt_budget=budget,
        ))

    assert completions.calls == []


def test_legacy_model_and_fallback_remain_available_only_to_legacy_callers(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "legacy/provider-model")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "legacy/fallback")
    assert llm._models(None) == ["legacy/provider-model", "legacy/fallback"]


@pytest.mark.parametrize("maximum", [1, 3])
def test_budget_agent_schema_retries_share_configured_attempt_budget(
    monkeypatch, maximum
):
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", str(maximum))
    completions = install_scripted_provider(monkeypatch, [{}] * maximum)

    with pytest.raises(AgentTurnError):
        asyncio.run(make_budget_agent().take_turn(make_budget_context()))

    assert len(completions.calls) == maximum
    assert all(call["max_retries"] == 0 for call in completions.calls)


@pytest.mark.parametrize("maximum", [1, 3])
def test_budget_agent_outer_validation_retries_share_configured_attempt_budget(
    monkeypatch, maximum
):
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", str(maximum))
    invalid_turn = {
        **valid_agent_turn(),
        "action": "offer",
        "offer": None,
    }
    completions = install_scripted_provider(
        monkeypatch,
        [invalid_turn] * maximum,
    )

    with pytest.raises(AgentTurnError):
        asyncio.run(make_budget_agent().take_turn(make_budget_context()))

    assert len(completions.calls) == maximum


def test_budget_agent_primary_failure_uses_fallback_within_shared_budget(monkeypatch):
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")
    monkeypatch.setattr(
        llm,
        "_is_transient",
        lambda exc: isinstance(exc, ConnectionError),
    )
    completions = install_scripted_provider(
        monkeypatch,
        [ConnectionError("primary unavailable"), valid_agent_turn()],
    )

    result = asyncio.run(make_budget_agent().take_turn(make_budget_context()))

    assert result.action == "reject"
    assert [call["model"] for call in completions.calls] == [
        "gemini/project-budget-primary",
        "gemini/project-budget-fallback",
    ]


def test_budget_agent_retries_invalid_structured_output_with_shared_budget(monkeypatch):
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")
    completions = install_scripted_provider(
        monkeypatch,
        [{}, valid_agent_turn()],
    )

    result = asyncio.run(make_budget_agent().take_turn(make_budget_context()))

    assert result.action == "reject"
    assert len(completions.calls) == 2


@pytest.mark.parametrize("maximum", [1, 3])
def test_budget_allocation_outer_retries_share_provider_attempt_budget(
    monkeypatch, maximum
):
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", str(maximum))
    invalid_allocation = {
        "allocations": [
            {"category": "development", "amount": 10, "reasoning": "Initial share."},
            {"category": "operations", "amount": 10, "reasoning": "Initial share."},
        ],
        "summary": "Initial allocation.",
        "assumptions": [],
    }
    completions = install_scripted_provider(
        monkeypatch,
        [invalid_allocation] * maximum,
    )
    service = BudgetAllocationService(
        model="gemini/project-budget-primary",
        max_attempts=5,
    )
    request = BudgetRequest(
        total_budget=100,
        project_requirements="Build a reliable web application.",
        categories=[
            CategoryRule(name="development"),
            CategoryRule(name="operations"),
        ],
    )

    result = asyncio.run(service.allocate(request))

    assert len(completions.calls) == maximum
    assert result.attempts == maximum
    assert result.validation.valid is False


def test_budget_allocation_attempts_count_fallback_provider_invocations(monkeypatch):
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")
    monkeypatch.setenv(
        "LLM_FALLBACK_MODELS_PROJECT_BUDGET",
        "gemini/project-budget-fallback",
    )
    monkeypatch.setattr(
        llm,
        "_is_transient",
        lambda exc: isinstance(exc, ConnectionError),
    )
    completions = install_scripted_provider(
        monkeypatch,
        [
            ConnectionError("primary unavailable"),
            {
                "allocations": [
                    {
                        "category": "development",
                        "amount": 60,
                        "reasoning": "Implementation work.",
                    },
                    {
                        "category": "operations",
                        "amount": 40,
                        "reasoning": "Operational support.",
                    },
                ],
                "summary": "Balanced allocation.",
                "assumptions": [],
            },
        ],
    )
    service = BudgetAllocationService(
        model="gemini/project-budget-primary",
        max_attempts=3,
    )
    request = BudgetRequest(
        total_budget=100,
        project_requirements="Build a reliable web application.",
        categories=[
            CategoryRule(name="development"),
            CategoryRule(name="operations"),
        ],
    )

    result = asyncio.run(service.allocate(request))

    assert len(completions.calls) == 2
    assert result.attempts == 2
    assert result.validation.valid is True


def test_structured_call_disables_implicit_litellm_fallbacks(monkeypatch):
    monkeypatch.setattr(
        llm.litellm,
        "model_fallbacks",
        [{"model": "gemini/unbudgeted-global-fallback"}],
        raising=False,
    )
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(
        llm,
        "_is_transient",
        lambda exc: isinstance(exc, ConnectionError),
    )
    completions = install_scripted_provider(
        monkeypatch,
        [ConnectionError("primary unavailable"), {"answer": "app fallback"}],
    )

    result = asyncio.run(llm.structured_call(
        Answer,
        "system",
        "input",
        model="gemini/primary",
        fallback_models=["gemini/app-managed-fallback"],
    ))

    assert result.answer == "app fallback"
    assert [call["model"] for call in completions.calls] == [
        "gemini/primary",
        "gemini/app-managed-fallback",
    ]
    assert all(call["fallbacks"] == [] for call in completions.calls)
    assert all(call["num_retries"] == 0 for call in completions.calls)
    assert all(call["max_retries"] == 0 for call in completions.calls)


def test_litellm_empty_per_call_fallbacks_suppress_global_fallbacks(monkeypatch):
    from litellm.litellm_core_utils.fallback_utils import resolve_fallbacks

    monkeypatch.setattr(
        llm.litellm,
        "model_fallbacks",
        [{"model": "gemini/global-fallback"}],
        raising=False,
    )

    assert resolve_fallbacks({"fallbacks": []}) is None


def test_installed_instructor_does_not_retry_invalid_structured_output_when_disabled():
    import instructor

    calls = []

    async def mock_completion(**kwargs):
        calls.append(kwargs)
        return llm.litellm.ModelResponse(
            choices=[{
                "message": {"content": "{}", "role": "assistant"},
                "finish_reason": "stop",
                "index": 0,
            }]
        )

    async def invoke():
        client = instructor.from_litellm(
            mock_completion,
            mode=instructor.Mode.JSON,
        )
        await client.chat.completions.create(
            response_model=Answer,
            max_retries=0,
            num_retries=0,
            fallbacks=[],
            model="test/mock",
            messages=[{"role": "user", "content": "test"}],
        )

    with pytest.raises(Exception):
        asyncio.run(invoke())

    assert len(calls) == 1


@pytest.mark.parametrize("maximum", [0, -1, True, 1.5])
def test_budget_allocation_rejects_nonpositive_or_invalid_attempt_limits(maximum):
    with pytest.raises(ValueError, match="max_attempts must be a positive integer"):
        BudgetAllocationService(max_attempts=maximum)
