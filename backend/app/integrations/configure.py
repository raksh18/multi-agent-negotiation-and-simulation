"""Build the Vendor Pricing adapter using the shared LiteLLM service."""

import os

from app.integrations.llm_agent import VendorPricingNegotiationAgent


def configure_llm_agents() -> VendorPricingNegotiationAgent:
    """Build Vendor Pricing with its isolated primary and fallback list."""
    fallbacks = [
        model.strip()
        for model in os.getenv("LLM_FALLBACK_MODELS_VENDOR", "").split(",")
        if model.strip()
    ]
    return VendorPricingNegotiationAgent(
        model=os.getenv("LLM_MODEL_VENDOR"),
        fallback_models=fallbacks,
    )
