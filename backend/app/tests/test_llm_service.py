import asyncio

import pytest
from pydantic import BaseModel, ConfigDict

from app.services import llm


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


def test_ollama_uses_json_mode_and_returns_validated_model(monkeypatch):
    from instructor import Mode

    completions = FakeCompletions()
    requested_modes = []
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: requested_modes.append(mode) or FakeClient(completions))
    result = asyncio.run(llm.structured_call(
        Answer, "system", "input context", model="ollama_chat/qwen2.5:3b-instruct", fallback_models=[]
    ))
    assert result == Answer(answer="parsed")
    assert requested_modes == [Mode.JSON]
    assert completions.calls[0]["response_model"] is Answer


def test_transient_failure_uses_only_explicit_scenario_fallbacks(monkeypatch):
    from instructor import Mode

    completions = FakeCompletions(failures=2)
    client = FakeClient(completions)
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    monkeypatch.setattr(llm, "_is_transient", lambda exc: isinstance(exc, ConnectionError))
    async def no_sleep(delay):
        return None

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(llm.random, "uniform", lambda a, b: 0)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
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
        "ollama_chat/qwen2.5:3b-instruct",
        "gemini/project-budget-fallback",
    ]
    assert Mode.JSON in [llm._mode_for_model(call["model"]) for call in completions.calls]


@pytest.mark.parametrize("failure", ["empty response", "invalid JSON", "response missing required fields"])
def test_non_transient_response_failures_do_not_fallback(monkeypatch, failure):
    class InvalidClient:
        chat = None
        completions = None

        def __init__(self):
            self.chat = self
            self.completions = self
            self.calls = 0

        async def create(self, **kwargs):
            self.calls += 1
            raise ValueError(failure)

    client = InvalidClient()
    monkeypatch.setattr(llm, "_client_for_mode", lambda mode: client)
    with pytest.raises(ValueError, match=failure):
        asyncio.run(llm.structured_call(
            Answer, "system", "input", model="ollama_chat/qwen2.5:3b-instruct",
            fallback_models=["gemini/should-not-run"],
        ))
    assert client.calls == 1


@pytest.mark.parametrize("payload", [{}, {"answer": None}, {"answer": "x", "extra": 1}])
def test_response_model_rejects_empty_missing_and_extra_fields(payload):
    with pytest.raises(ValueError):
        Answer.model_validate(payload)


def test_legacy_model_and_fallback_remain_available_only_to_legacy_callers(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "legacy/provider-model")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "legacy/fallback")
    assert llm._models(None) == ["legacy/provider-model", "legacy/fallback"]
