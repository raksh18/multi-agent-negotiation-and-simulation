"""Vendor Pricing agents backed by the application's shared LiteLLM service."""

import json
import math
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from app.schemas.vendor_pricing import validate_vendor_pricing_offer
from app.services.llm import structured_call
from app.services.structured_output import PrivateStrategyDisclosureError


_NUMBER_TOKEN = re.compile(
    r"(?<![\w.])(?:[$€£₹]\s*)?\d[\d,]*(?:\.\d+)?(?!\w|\.\d)"
)
_PRIVATE_REFERENCE = re.compile(
    r"\b(?:my|our|private|confidential|buyer(?:'s)?|vendor(?:'s)?)\b",
    re.IGNORECASE,
)
_LIMIT_CUE = re.compile(
    r"\b(?:maximum|max|minimum|min|reservation|limit|cap|ceiling|floor|"
    r"threshold|budget|at\s+most|at\s+least|no\s+more\s+than|no\s+less\s+than)\b",
    re.IGNORECASE,
)
_PRICE_CUE = re.compile(
    r"\b(?:price|unit[\s_-]+price|pricing|cost|rate|USD|INR|EUR|GBP|CAD|AUD)\b",
    re.IGNORECASE,
)
_CURRENCY_SYMBOLS = "$€£₹"


def _finite_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def _unit_prices(value: Any) -> set[Decimal]:
    prices: set[Decimal] = set()
    if isinstance(value, dict):
        price = _finite_decimal(value.get("unit_price"))
        if price is not None:
            prices.add(price)
    return prices


def _has_private_price_disclosure(
    text: str,
    reservation: Decimal,
    public_prices: set[Decimal],
) -> bool:
    for match in _NUMBER_TOKEN.finditer(text):
        token = match.group(0)
        amount = _finite_decimal(
            token.lstrip(_CURRENCY_SYMBOLS).replace(",", "").strip()
        )
        if amount != reservation:
            continue
        nearby = text[max(0, match.start() - 64):match.end() + 64]
        explicit_limit = (
            _PRIVATE_REFERENCE.search(nearby) is not None
            and _LIMIT_CUE.search(nearby) is not None
        )
        has_currency = any(symbol in token for symbol in _CURRENCY_SYMBOLS)
        mentions_price = has_currency or _PRICE_CUE.search(nearby) is not None
        if explicit_limit or (
            mentions_price and reservation not in public_prices
        ):
            return True
    return False


def _private_reservation(context: dict[str, Any]) -> Decimal | None:
    agent_id = context.get("current_agent_id")
    if agent_id == "buyer":
        field = "buyer_maximum_unit_price"
    elif isinstance(agent_id, str) and agent_id.startswith("vendor"):
        field = "vendor_minimum_unit_price"
    else:
        return None
    strategy = context.get("strategy")
    pricing_strategy = (
        strategy.get("vendor_pricing")
        if isinstance(strategy, dict)
        else None
    )
    if not isinstance(pricing_strategy, dict) or not pricing_strategy.get("enabled"):
        return None
    return _finite_decimal(pricing_strategy.get(field))


def _validate_private_response(
    response: BaseModel,
    context: dict[str, Any],
) -> None:
    reservation = _private_reservation(context)
    if reservation is None:
        return

    data = response.model_dump()
    public_prices = _unit_prices(context.get("current_offer"))
    public_prices.update(_unit_prices(data.get("offer")))
    history = context.get("history")
    if isinstance(history, list):
        for event in history:
            if isinstance(event, dict):
                public_prices.update(_unit_prices(event.get("offer")))

    for field in ("message", "reasoning", "stance"):
        text = data.get(field)
        if isinstance(text, str) and _has_private_price_disclosure(
            text,
            reservation,
            public_prices,
        ):
            raise PrivateStrategyDisclosureError()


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
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise LLMConfigurationError(f"Offer field '{key}' must be finite")

    def _validate_requested_quantity(
        self,
        offer: dict[str, Any] | None,
        context: dict[str, Any],
    ) -> None:
        parameters = context.get("parameters")
        requested_quantity = (
            parameters.get("quantity")
            if isinstance(parameters, dict)
            else None
        )
        try:
            validate_vendor_pricing_offer(offer, requested_quantity)
        except ValueError as exc:
            raise ValueError(f"Invalid Vendor Pricing offer: {exc}") from exc

    def _prompt_guidance(self, context: dict[str, Any], keys: list[str]) -> str:
        active_agent = context.get("agent")
        if not isinstance(active_agent, dict):
            active_agent = {}

        active_agent_id = context.get("current_agent_id") or active_agent.get("id") or ""
        normalized_agent_id = str(active_agent_id).strip().casefold()
        normalized_role = " ".join(str(active_agent.get("role") or "").split()).casefold()
        active_agent_name = str(active_agent.get("name") or "").casefold()

        if normalized_agent_id == "buyer":
            role = "buyer"
        elif normalized_agent_id.startswith("vendor"):
            role = "vendor"
        elif normalized_role in {"buyer", "procurement manager"}:
            role = "buyer"
        elif normalized_role in {"vendor", "independent vendor", "supplier"}:
            role = "vendor"
        elif "buyer" in active_agent_name or "procurement" in active_agent_name:
            role = "buyer"
        elif "vendor" in active_agent_name or "supplier" in active_agent_name:
            role = "vendor"
        else:
            role = None

        if role == "buyer":
            role_guidance = """BUYER-SPECIFIC REASONING:
- Evaluate whether the unit price is favourable using only the supplied purchasing context.
- Consider delivery time, payment terms, and warranty together with price and quantity.
  Better terms in one field do not automatically make a worse price acceptable.
- Protect the active buyer's stated goals and constraints; do not substitute the vendor's
  goals for the buyer's."""
        elif role == "vendor":
            role_guidance = """VENDOR-SPECIFIC REASONING:
- Evaluate the commercial value of unit price, quantity, delivery commitment, payment
  terms, and warranty together against the active vendor's stated goals and constraints.
- Protect the vendor's supplied interests without assuming costs, margins, minimum
  selling prices, capacity limits, or financial policies that are not stated.
- Consider buyer requirements as negotiation context, not as the vendor's own goals."""
        else:
            role_guidance = """ROLE-SPECIFIC REASONING:
- Follow the active participant's supplied role, goals, and constraints. Do not assume
  that the active participant is the buyer or vendor when its identity is unavailable."""

        if role == "buyer":
            total_cost_guidance = """BUYER TOTAL-COST COMPARISON:
- Before calculating total purchase cost, verify that the relevant offer is complete and
  has usable numeric unit_price and offer quantity values, and that an explicit numeric
  requested quantity is available.
- Calculate total purchase cost as unit_price multiplied by requested quantity only when
  the offer quantity matches the requested quantity. Otherwise do not calculate it.
- Never calculate total purchase cost from missing, incomplete, or unusable unit_price,
  offer quantity, or requested quantity information.
- Do not infer missing prices or quantities; acknowledge when the data is insufficient."""
        else:
            total_cost_guidance = """BUYER TOTAL-COST LIMIT:
- Do not calculate or infer a buyer's total purchase cost from missing or incomplete
  unit_price, offer quantity, or requested quantity information. Acknowledge when the data
  is insufficient."""

        return f"""{role_guidance}

{total_cost_guidance}

FACTUAL AND CONSTRAINT GROUNDING:
- Use only information supplied in the active agent profile, scenario parameters, offer,
  and public negotiation history.
- Distinguish explicit numerical constraints from qualitative preferences and missing
  information. Acknowledge when an important numerical constraint was not provided.
- Never invent a buyer budget, vendor production cost, minimum selling price, profit
  margin, discount, or financial policy.
- Do not claim that an offer violates a numerical limit unless that limit is explicitly
  available in the supplied context.

OFFER COMPARISON AND PROGRESS:
- Compare the latest proposal with the previous proposal using context.offer_progress,
  which describes offers accepted by the analyzer's generic scalar checks. Its inclusion
  does not guarantee a complete Vendor Pricing offer.
- Before comparing individual terms, verify that each relevant offer contains all
  configured Vendor Pricing fields {json.dumps(keys)} and that values needed for the
  comparison are present and usable.
- Compare a field only when it is present and usable in both offers. Do not infer missing
  offer fields. Treat incomplete information as insufficient for that comparison and
  acknowledge the limitation.
- Use only the analyzer's derived facts for previous/latest offers, changed and unchanged
  fields, repeat status, and progress status. Do not use invalid, incomplete, or missing
  offer data as if it were complete.
- Match previous/latest offer owner IDs against context.current_agent_id to distinguish
  the active agent's own proposal from the other participant's proposal.
- If previous_offer is null, use progress_status to distinguish first_offer from no_offers.
  Do not invent an offer or negotiation history.
- Explain why each material changed field matters to the active agent and why important
  unchanged terms remain acceptable or need to change.
- Use only the supplied public negotiation history and derived progress facts.

CONCESSIONS AND TRADE-OFFS:
- A concession requires a change in actual offer terms; different wording alone is not
  a concession. Do not assume a numeric movement is automatically beneficial.
- Do not claim a concession merely because a numeric field increased or decreased.
- Do not claim a proposal is repeated unless repeated_offer is true. If it is true,
  explain a context-supported reason for maintaining those terms before proposing them
  again.
- Do not invent prices, costs, margins, budgets, or commercial constraints.
- Consider trade-offs across price, delivery, payment terms, and warranty, but do not
  assume improvement in one field automatically compensates for worsening another.
- Avoid concessions that conflict with the active agent's stated goals or constraints.

DECISION CONSISTENCY:
- Evaluate the complete offer from the active agent's perspective, using the same supplied
  profile, offer, and progress facts as the reasoning prompt.
- Do not accept solely because the negotiation is near its final round. Accept, counter,
  or reject based on the actual terms and stated constraints."""

    async def generate_turn(self, context: dict[str, Any]) -> dict[str, Any]:
        keys = self._offer_fields(context)
        prompt_guidance = self._prompt_guidance(context, keys)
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

{prompt_guidance}

OFFER OWNERSHIP AND PUBLIC MESSAGE:
- The current agent is the speaker. Check current_offer_agent_id and history to identify
  who submitted the current offer.
- Describe initial offers as your proposal, counters as your counterproposal, acceptance
  as acceptance of the other participant's offer, and rejection as rejection of that offer.
- Never attribute a proposal or decision to the wrong participant.
- Keep the public message professional and consistent with the structured terms.
- Never copy a previous message or expose private reasoning.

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
                post_validate=lambda response: _validate_private_response(
                    response,
                    context,
                ),
            )
        except RuntimeError as exc:
            if "LLM_MODEL" in str(exc) and "not set" in str(exc):
                raise LLMConfigurationError(str(exc)) from exc
            raise
        result = response.model_dump()
        action = result["action"]
        self._validate_offer(result["offer"], keys, action in {"offer", "counter"})
        if action in {"offer", "counter"}:
            self._validate_requested_quantity(result["offer"], context)
        return result

    async def evaluate_offer(self, context: dict[str, Any]) -> dict[str, Any]:
        keys = self._offer_fields(context)
        prompt_guidance = self._prompt_guidance(context, keys)
        system = f"""You are the offer-evaluation component of a realistic business negotiation.
Evaluate the latest offer strictly from the CURRENT AGENT's perspective, using that
agent's own goals, constraints, personality, role, strategy, scenario parameters, and
negotiation history. Identify the current agent separately from the offer submitter.

{prompt_guidance}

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
                post_validate=lambda response: _validate_private_response(
                    response,
                    context,
                ),
            )
        except RuntimeError as exc:
            if "LLM_MODEL" in str(exc) and "not set" in str(exc):
                raise LLMConfigurationError(str(exc)) from exc
            raise
        result = response.model_dump()
        self._validate_offer(result["offer"], keys, result["decision"] == "counter")
        if result["decision"] == "counter":
            self._validate_requested_quantity(result["offer"], context)
        return result


# Retain the previous class name as an import compatibility alias.
OpenAICompatibleNegotiationAgent = VendorPricingNegotiationAgent
