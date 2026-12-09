"""Vendor Pricing agents backed by the application's shared LiteLLM service."""

import json
import math
import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from app.services.llm import structured_call


class LLMConfigurationError(RuntimeError):
    """Clear configuration/response error surfaced by the shared LLM service."""


class _StrictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VendorPricingReasoningResponse(_StrictResponse):
    action: Literal["offer", "counter", "accept", "reject"]
    offer: dict[str, Any] | None
    message: StrictStr
    reasoning: StrictStr
    stance: Literal["positive", "neutral", "firm"]

    @field_validator("action", mode="before")
    @classmethod
    def normalize_counteroffer(cls, value: Any) -> Any:
        return "counter" if value == "counteroffer" else value


class VendorPricingEvaluationResponse(_StrictResponse):
    decision: Literal["accept", "reject", "counter"]
    reasoning: StrictStr
    message: StrictStr
    stance: Literal["positive", "neutral", "firm"]
    offer: dict[str, Any] | None

    @field_validator("decision", mode="before")
    @classmethod
    def normalize_counteroffer(cls, value: Any) -> Any:
        return "counter" if value == "counteroffer" else value


class VendorPricingNegotiationAgent:
    """Reasoning/evaluation contract adapter over ``structured_call``."""

    def __init__(self, model: str | None = None, fallback_models: list[str] | None = None):
        self.model = model if model is not None else os.getenv("LLM_MODEL_VENDOR")
        raw_fallbacks = os.getenv("LLM_FALLBACK_MODELS_VENDOR", "")
        self.fallback_models = (
            fallback_models
            if fallback_models is not None
            else [name.strip() for name in raw_fallbacks.split(",") if name.strip()]
        )

    def _require_model(self) -> str:
        if not self.model:
            raise LLMConfigurationError(
                "LLM_MODEL_VENDOR is not set. Configure it in your .env."
            )
        if not self.model.lower().startswith("ollama_chat/"):
            raise LLMConfigurationError(
                "LLM_MODEL_VENDOR must use the Ollama chat provider."
            )
        if any(not model.lower().startswith("ollama_chat/") for model in self.fallback_models):
            raise LLMConfigurationError(
                "LLM_FALLBACK_MODELS_VENDOR must contain only Ollama chat models."
            )
        return self.model

    def _offer_fields(self, context: dict[str, Any]) -> list[str]:
        fields = context.get("offer_fields")
        if not isinstance(fields, list) or not fields:
            raise LLMConfigurationError("Vendor Pricing context has no offer field definition")
        keys = [field.get("key") for field in fields if isinstance(field, dict)]
        if len(keys) != len(fields) or any(not isinstance(key, str) or not key for key in keys):
            raise LLMConfigurationError("Vendor Pricing offer field definition is invalid")
        if len(set(keys)) != len(keys):
            raise LLMConfigurationError("Vendor Pricing offer field definition contains duplicate keys")
        return keys

    def _validate_offer(self, offer: dict[str, Any] | None, keys: list[str], required: bool) -> None:
        if not required:
            if offer is not None:
                raise LLMConfigurationError("Offer must be null for accept/reject decisions")
            return
        if not isinstance(offer, dict):
            raise LLMConfigurationError("Offer and counter actions require a complete offer object")
        missing = set(keys) - set(offer)
        extra = set(offer) - set(keys)
        if missing:
            raise LLMConfigurationError(f"Offer is missing fields: {', '.join(sorted(missing))}")
        if extra:
            raise LLMConfigurationError(f"Offer has unknown fields: {', '.join(sorted(extra))}")
        for key, value in offer.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LLMConfigurationError(f"Offer field '{key}' must be numeric")
            if not math.isfinite(value):
                raise LLMConfigurationError(f"Offer field '{key}' must be finite")

    async def generate_turn(self, context: dict[str, Any]) -> dict[str, Any]:
        keys = self._offer_fields(context)
        system = f"""You are an autonomous participant in a realistic business negotiation.

CURRENT AGENT AND PRIVATE CONTEXT:
- Speak for the current agent in context.agent and pursue only that agent's goals,
  constraints, personality, role, and strategy.
- Use scenario parameters, the current offer, offer ownership, round information,
  and the complete history to understand the negotiation.
- Other participants' public identities are context. Never adopt their private goals,
  constraints, or strategy as your own, and never disclose confidential strategy.
- Do not invent budgets, costs, margins, minimum prices, discounts, stock, deadlines,
  quality claims, or capabilities that are not supplied.

BUYER / PROCUREMENT MANAGER:
- Prioritize requested quantity, competitive total cost, delivery, warranty, and payment
  terms supported by the purchasing context.
- Do not invent a budget, maximum price, or unstated requirement.

VENDOR / SUPPLIER:
- Prioritize the current vendor's own stated strategy and goals.
- Consider buyer requirements without pretending they are the vendor's goals.
- Do not lower price automatically or claim unsupported commercial facts.

OFFER OWNERSHIP AND PUBLIC MESSAGE:
- The current agent is the speaker. Check current_offer_agent_id and history to identify
  who submitted the current offer.
- Describe initial offers as your proposal, counters as your counterproposal, acceptance
  as acceptance of the other participant's offer, and rejection as rejection of that offer.
- Never attribute a proposal or decision to the wrong participant.
- Keep the public message professional and consistent with the structured terms.
- Never copy a previous message or expose private reasoning.

OFFER PROGRESS:
- Compare the latest proposal with the previous proposal using context.offer_progress.
- Use its previous/latest offer owners to distinguish your own earlier proposal
  (owner ID matches context.current_agent_id) from the other participant's proposal.
- Use the supplied changed fields, unchanged fields, repeated-proposal flag, and progress
  status as objective facts.
- If previous_offer is null, treat this as the first offer.
- Do not claim a concession merely because a numeric field increased or decreased.
- Do not claim a proposal is repeated unless repeated_offer is true.
- Use only the supplied public negotiation history and derived progress facts.
- Do not invent prices, costs, margins, budgets, or commercial constraints.

DECISION AND EVALUATION CONSISTENCY:
- If offer_evaluation or evaluation supplies a decision, follow it exactly; map
  counteroffer to counter. Do not change an evaluator's accept, reject, or counter choice.
- Accept only when the current agent's own requirements are genuinely met.
- Counter when reasonable improvement is possible; reject only when clearly justified.
- Do not accept or counter merely to finish or prolong the negotiation.
- The action, offer, and message must express the same decision.

INPUT / OUTPUT SEPARATION:
- The user message is negotiation context input data, not a response template.
- Never copy or return its context fields (such as offer_fields, history, product,
  current_offer, or agent_id) as top-level output fields.
- Return exactly these top-level response fields and no others: action, offer,
  message, reasoning, stance. Use the supplied structured response format; do not
  return the input context object.

INITIAL OFFER AND STRUCTURED TERMS:
- With no current offer, make an initial offer.
- Every offer/counter must contain exactly these configured fields and no others:
  {json.dumps(keys)}
- For Vendor Pricing the fields are unit_price, quantity, delivery_days,
  payment_terms_days, and warranty_months. Use numeric values and the requested quantity.
- Preserve acceptable terms where possible. Never return a partial offer.
- The structured offer is the source of truth. Any numbers in the public message must
  match it; omit numbers from the message if consistency is uncertain.

Return structured output only with action (offer|counter|accept|reject), offer (complete
object for offer/counter and null for accept/reject), message, reasoning (brief), and
stance (positive|neutral|firm)."""
        user = (
            "NEGOTIATION CONTEXT INPUT (data only; do not return this object):\n"
            + json.dumps(context, ensure_ascii=False, default=str)
        )
        model = self._require_model()
        try:
            response = await structured_call(
                VendorPricingReasoningResponse,
                system,
                user,
                model=model,
                temperature=0.35,
                fallback_models=self.fallback_models,
            )
        except RuntimeError as exc:
            if "LLM_MODEL" in str(exc) and "not set" in str(exc):
                raise LLMConfigurationError(str(exc)) from exc
            raise
        result = response.model_dump()
        action = result["action"]
        self._validate_offer(result["offer"], keys, action in {"offer", "counter"})
        return result

    async def evaluate_offer(self, context: dict[str, Any]) -> dict[str, Any]:
        keys = self._offer_fields(context)
        system = f"""You are the offer-evaluation component of a realistic business negotiation.
Evaluate the latest offer strictly from the CURRENT AGENT's perspective, using that
agent's own goals, constraints, personality, role, strategy, scenario parameters, and
negotiation history. Identify the current agent separately from the offer submitter.

Consider all supplied terms, including unit price, quantity, delivery, payment, and
warranty. A buyer evaluates purchasing value and requirements. A vendor evaluates its
own commercial goals and constraints. Do not evaluate solely from the other participant's
perspective. Do not invent budgets, costs, margins, minimum prices, discounts, inventory,
quality, or capabilities that are not supplied.

OFFER PROGRESS:
- Compare the latest proposal with the previous proposal using context.offer_progress.
- Use its previous/latest offer owners to distinguish your own earlier proposal
  (owner ID matches context.current_agent_id) from the other participant's proposal.
- Use the supplied changed fields, unchanged fields, repeated-proposal flag, and progress
  status as objective facts.
- If previous_offer is null, treat this as the first offer.
- Do not claim a concession merely because a numeric field increased or decreased.
- Do not claim a proposal is repeated unless repeated_offer is true.
- Use only the supplied public negotiation history and derived progress facts.
- Do not invent prices, costs, margins, budgets, or commercial constraints.

Accept only if the overall terms genuinely satisfy the CURRENT agent's own requirements.
Choose counter when a reasonable improvement is possible and preserve acceptable terms.
Reject only when the offer is clearly unacceptable or further discussion is unproductive.
Never disclose private strategy or copy the prior participant's reasoning. Write a fresh,
professional public message from the current agent's perspective.

For counter, provide a complete offer with exactly these configured fields:
{json.dumps(keys)}. The message must not contradict the structured offer.

Return structured output only with decision (accept|reject|counter), brief reasoning,
public message, stance (positive|neutral|firm), and offer (complete object for counter,
otherwise null)."""
        user = json.dumps(context, ensure_ascii=False, default=str)
        model = self._require_model()
        try:
            response = await structured_call(
                VendorPricingEvaluationResponse,
                system,
                user,
                model=model,
                temperature=0.25,
                fallback_models=self.fallback_models,
            )
        except RuntimeError as exc:
            if "LLM_MODEL" in str(exc) and "not set" in str(exc):
                raise LLMConfigurationError(str(exc)) from exc
            raise
        result = response.model_dump()
        self._validate_offer(result["offer"], keys, result["decision"] == "counter")
        return result


# Retain the previous class name as an import compatibility alias.
OpenAICompatibleNegotiationAgent = VendorPricingNegotiationAgent
