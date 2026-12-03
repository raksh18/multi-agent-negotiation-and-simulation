import os


def test_job_offer_agents_use_dedicated_configured_gemini_model(monkeypatch):
    from app.job_offer import candidate_agent, evaluation_agent, hr_agent

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL_JOB_OFFER", "gemini/gemini-job-test")
    selected = []

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            selected.append(kwargs["model"])

    monkeypatch.setattr(hr_agent, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)
    monkeypatch.setattr(candidate_agent, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)
    monkeypatch.setattr(evaluation_agent, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)
    hr_agent.HRAgent()
    candidate_agent.CandidateAgent()
    evaluation_agent.JobOfferEvaluationAgent()
    assert selected == ["gemini-job-test"] * 3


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
