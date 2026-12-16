import os


def test_job_offer_agents_use_dedicated_configured_gemini_model(monkeypatch):
    from app.job_offer import config, candidate_agent, evaluation_agent, hr_agent

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL_JOB_OFFER", "gemini/gemini-job-test")
    monkeypatch.setenv("LLM_MODEL_JOB_OFFER_FALLBACK", "")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12")
    selected = []

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            selected.append((kwargs["model"], kwargs["timeout"], kwargs["max_retries"]))

    monkeypatch.setattr(config, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)
    hr_agent.HRAgent()
    candidate_agent.CandidateAgent()
    evaluation_agent.JobOfferEvaluationAgent()
    assert selected == [("gemini-job-test", 12, 1)] * 3


def test_google_genai_retry_policy_uses_one_request_for_zero_or_one_attempts():
    from google.genai._api_client import retry_args
    from google.genai.types import HttpRetryOptions

    for attempts in (0, 1):
        policy = retry_args(HttpRetryOptions(attempts=attempts))
        assert policy["stop"].max_attempt_number == 1


def test_job_offer_fallback_is_optional_and_gemini_only(monkeypatch):
    import pytest
    from app.job_offer.config import job_offer_fallback_model

    monkeypatch.setenv("LLM_MODEL_JOB_OFFER_FALLBACK", "gemini/gemini-fallback")
    assert job_offer_fallback_model() == "gemini-fallback"
    monkeypatch.setenv("LLM_MODEL_JOB_OFFER_FALLBACK", "ollama_chat/qwen")
    with pytest.raises(ValueError, match="must use the Gemini provider"):
        job_offer_fallback_model()


def test_job_offer_provider_failures_retry_and_use_configured_fallback(monkeypatch):
    import asyncio
    from app.job_offer import config

    class Model:
        def __init__(self, response=None, error=None):
            self.response = response
            self.error = error
            self.calls = 0

        async def ainvoke(self, prompt):
            self.calls += 1
            if self.error:
                raise self.error
            return self.response

    async def no_wait(delay):
        return None

    monkeypatch.setattr(config.asyncio, "sleep", no_wait)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "5")
    primary = Model(error=ConnectionError("temporary outage"))
    fallback = Model(response={"content": "valid response"})

    result = asyncio.run(config.invoke_job_offer_model([primary, fallback], "prompt"))

    assert result == {"content": "valid response"}
    assert primary.calls == 1
    assert fallback.calls == 1


def test_job_offer_invalid_primary_output_uses_fallback_with_feedback(monkeypatch):
    import asyncio
    from app.job_offer.config import invoke_validated_job_offer_response

    class Model:
        def __init__(self, content):
            self.content = content
            self.calls = 0
            self.prompts = []

        async def ainvoke(self, prompt):
            self.calls += 1
            self.prompts.append(prompt)
            return type("Response", (), {"content": self.content})()

    def validate(content):
        if content != "valid":
            raise ValueError(f"invalid response: PRIVATE_OUTPUT_{content}")
        return {"result": content}

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    primary = Model("malformed primary")
    fallback = Model("valid")
    result = asyncio.run(invoke_validated_job_offer_response(
        [primary, fallback],
        "original prompt",
        "Candidate Agent",
        validate,
    ))

    assert result == {"result": "valid"}
    assert primary.calls == fallback.calls == 1
    assert "original prompt" in fallback.prompts[0]
    assert "VALIDATION FEEDBACK" in fallback.prompts[0]
    assert "PRIVATE_OUTPUT_malformed primary" not in fallback.prompts[0]


def test_job_offer_provider_failure_uses_fallback_with_shared_attempt_budget(monkeypatch):
    import asyncio
    from app.job_offer.config import invoke_validated_job_offer_response

    class Model:
        def __init__(self, response=None, error=None):
            self.response = response
            self.error = error
            self.calls = 0

        async def ainvoke(self, prompt):
            self.calls += 1
            if self.error:
                raise self.error
            return self.response

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    primary = Model(error=ConnectionError("primary unavailable"))
    fallback = Model(response=type("Response", (), {"content": "valid"})())

    def validate(content):
        if content != "valid":
            raise ValueError(f"invalid response: {content}")
        return {"content": content}

    result = asyncio.run(invoke_validated_job_offer_response(
        [primary, fallback],
        "prompt",
        "Evaluation Agent",
        validate,
    ))

    assert result == {"content": "valid"}
    assert primary.calls == fallback.calls == 1
    assert primary.calls + fallback.calls <= 2


def test_job_offer_all_invalid_outputs_preserve_last_schema_error_and_budget(monkeypatch):
    import asyncio
    import pytest
    from app.job_offer.config import invoke_validated_job_offer_response

    class Model:
        def __init__(self, content):
            self.content = content
            self.calls = 0
            self.prompts = []

        async def ainvoke(self, prompt):
            self.calls += 1
            self.prompts.append(prompt)
            return type("Response", (), {"content": self.content})()

    def validate(content):
        raise ValueError(f"invalid schema: PRIVATE_OUTPUT_{content}")

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")
    primary = Model("primary invalid")
    fallback = Model("fallback invalid")
    with pytest.raises(ValueError, match="primary invalid"):
        asyncio.run(invoke_validated_job_offer_response(
            [primary, fallback],
            "original prompt",
            "HR Agent",
            validate,
        ))

    assert primary.calls == 2
    assert fallback.calls == 1
    assert primary.calls + fallback.calls == 3
    assert "VALIDATION FEEDBACK" in primary.prompts[1]
    assert "The previous HR Agent response was invalid" in primary.prompts[1]
    assert "PRIVATE_OUTPUT_primary invalid" not in primary.prompts[1]
    assert "PRIVATE_OUTPUT_fallback invalid" not in primary.prompts[1]


def test_job_offer_final_provider_failure_is_not_masked_by_schema_error(monkeypatch):
    import asyncio
    import pytest
    from app.job_offer.config import invoke_validated_job_offer_response

    class Model:
        def __init__(self, content=None, error=None):
            self.content = content
            self.error = error
            self.calls = 0

        async def ainvoke(self, prompt):
            self.calls += 1
            if self.error:
                raise self.error
            return type("Response", (), {"content": self.content})()

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    primary = Model(content="invalid primary")
    fallback = Model(error=ConnectionError("fallback network unavailable"))

    def validate(content):
        raise ValueError(f"invalid schema: {content}")

    with pytest.raises(RuntimeError, match="All configured Job Offer AI models") as exc:
        asyncio.run(invoke_validated_job_offer_response(
            [primary, fallback],
            "prompt",
            "HR Agent",
            validate,
        ))

    assert isinstance(exc.value.__cause__, ConnectionError)
    assert str(exc.value.__cause__) == "fallback network unavailable"
    assert primary.calls == fallback.calls == 1


def test_job_offer_authentication_failure_is_not_retried_or_fallbacked(monkeypatch):
    import asyncio
    import pytest
    from app.job_offer.config import invoke_validated_job_offer_response

    class Model:
        def __init__(self, error=None, content=None):
            self.error = error
            self.content = content
            self.calls = 0

        async def ainvoke(self, prompt):
            self.calls += 1
            if self.error:
                raise self.error
            return type("Response", (), {"content": self.content})()

    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")
    primary = Model(error=PermissionError("invalid API key"))
    fallback = Model(content="valid")
    with pytest.raises(PermissionError, match="invalid API key"):
        asyncio.run(invoke_validated_job_offer_response(
            [primary, fallback],
            "prompt",
            "Candidate Agent",
            lambda content: {"content": content},
        ))
    assert primary.calls == 1
    assert fallback.calls == 0


def test_job_offer_non_transient_provider_error_is_not_retried_or_fallbacked(monkeypatch):
    import asyncio
    import pytest
    from app.job_offer.config import invoke_job_offer_model

    class Model:
        calls = 0

        async def ainvoke(self, prompt):
            self.calls += 1
            raise ValueError("invalid request")

    primary = Model()
    fallback = Model()
    with pytest.raises(ValueError, match="invalid request"):
        asyncio.run(invoke_job_offer_model([primary, fallback], "prompt"))
    assert primary.calls == 1
    assert fallback.calls == 0


def test_job_offer_model_has_backward_compatible_gemini_default(monkeypatch):
    from app.job_offer.config import job_offer_model

    monkeypatch.delenv("LLM_MODEL_JOB_OFFER", raising=False)
    assert job_offer_model() == "gemini-3.5-flash-lite"


def test_job_offer_rejects_non_gemini_provider(monkeypatch):
    from app.job_offer.config import job_offer_model

    monkeypatch.setenv("LLM_MODEL_JOB_OFFER", "ollama_chat/qwen2.5:3b-instruct")
    import pytest
    with pytest.raises(ValueError, match="must use the Gemini provider"):
        job_offer_model()


def test_budget_does_not_fall_back_to_vendor_or_legacy_model(monkeypatch):
    import asyncio
    import pytest
    from app.orchestrator.budget_agent import AgentTurnError, BudgetAgent
    from app.schemas.budget import BudgetContext, CategoryRule

    monkeypatch.delenv("LLM_MODEL_PROJECT_BUDGET", raising=False)
    monkeypatch.setenv("LLM_MODEL_VENDOR", "ollama_chat/qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_MODEL", "legacy/model")
    agent = BudgetAgent("finance", "Finance", "Stakeholder", [], [], "collaborative")
    context = BudgetContext(
        total_budget=10,
        project_requirements="Ship the project",
        categories=[CategoryRule(name="build")],
        round=1,
        max_rounds=3,
    )
    with pytest.raises(AgentTurnError, match="LLM_MODEL_PROJECT_BUDGET is not set"):
        asyncio.run(agent.take_turn(context))


def test_vendor_model_and_fallback_must_remain_ollama(monkeypatch):
    import asyncio
    import pytest
    from app.integrations.llm_agent import LLMConfigurationError, VendorPricingNegotiationAgent

    monkeypatch.setenv("LLM_MODEL_VENDOR", "gemini/other-scenario")
    with pytest.raises(LLMConfigurationError, match="must use the Ollama chat provider"):
        asyncio.run(VendorPricingNegotiationAgent().generate_turn({"offer_fields": [{"key": "price"}]}))
    monkeypatch.setenv("LLM_MODEL_VENDOR", "ollama_chat/qwen2.5:3b-instruct")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_VENDOR", "gemini/project-budget")
    with pytest.raises(LLMConfigurationError, match="only Ollama chat models"):
        asyncio.run(VendorPricingNegotiationAgent().generate_turn({"offer_fields": [{"key": "price"}]}))


def test_missing_vendor_model_does_not_fall_back_to_budget_or_legacy(monkeypatch):
    import asyncio
    import pytest
    from app.integrations.llm_agent import LLMConfigurationError, VendorPricingNegotiationAgent

    monkeypatch.delenv("LLM_MODEL_VENDOR", raising=False)
    monkeypatch.setenv("LLM_MODEL_PROJECT_BUDGET", "gemini/project-budget")
    monkeypatch.setenv("LLM_MODEL", "legacy/model")
    with pytest.raises(LLMConfigurationError, match="LLM_MODEL_VENDOR is not set"):
        asyncio.run(VendorPricingNegotiationAgent().generate_turn({"offer_fields": [{"key": "price"}]}))


def test_budget_fallback_must_remain_gemini(monkeypatch):
    import asyncio
    import pytest
    from app.orchestrator.budget_agent import AgentTurnError, BudgetAgent
    from app.schemas.budget import BudgetContext, CategoryRule

    monkeypatch.setenv("LLM_MODEL_PROJECT_BUDGET", "gemini/project-budget")
    monkeypatch.setenv("LLM_FALLBACK_MODELS_PROJECT_BUDGET", "ollama_chat/qwen2.5:3b-instruct")
    agent = BudgetAgent("finance", "Finance", "Stakeholder", [], [], "collaborative")
    context = BudgetContext(
        total_budget=10,
        project_requirements="Ship the project",
        categories=[CategoryRule(name="build")],
        round=1,
        max_rounds=3,
    )
    with pytest.raises(AgentTurnError, match="only Gemini models"):
        asyncio.run(agent.take_turn(context))
