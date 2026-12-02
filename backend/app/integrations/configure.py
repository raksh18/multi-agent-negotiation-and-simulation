"""Build the Vendor Pricing adapter using the shared LiteLLM service."""

from app.integrations.llm_agent import VendorPricingNegotiationAgent


def configure_llm_agents() -> VendorPricingNegotiationAgent:
    """Return a stateless agent; provider/model configuration belongs to services.llm."""
    return VendorPricingNegotiationAgent()
