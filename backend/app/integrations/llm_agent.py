"""Provider-independent negotiation agent using the OpenAI-compatible chat API.

Works with hosted OpenAI-compatible providers and local servers such as Ollama.
The model is instructed to return JSON; all actions/offers are validated again
by the orchestrator before they can change negotiation state.
"""

import json
import os
from typing import Any

import httpx


class LLMConfigurationError(RuntimeError):
    pass


class OpenAICompatibleNegotiationAgent:
    def __init__(self) -> None:
        self.base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.model = os.getenv("LLM_MODEL", "qwen2.5:7b")
        self.timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "90"))
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0.35"))

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def _complete(self, system_prompt: str, context: dict[str, Any]) -> dict[str, Any]:
        if not self.model:
            raise LLMConfigurationError("LLM_MODEL is not configured")
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False, default=str)},
            ],
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions", headers=self._headers(), json=payload
            )
            response.raise_for_status()
            body = response.json()
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str):
            raise ValueError("LLM returned an empty or unsupported response")
        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("LLM response was not valid JSON") from exc
        if not isinstance(result, dict):
            raise ValueError("LLM response must be a JSON object")
        return result

    async def evaluate_offer(self, context: dict[str, Any]) -> dict[str, Any]:
        
        system = """You are the offer-evaluation component of a realistic business negotiation simulator.

        Evaluate the latest offer from the other participant strictly from the CURRENT agent's perspective.

        EVALUATION RULES:
        1. Read the current agent's own goals, constraints, personality and strategy carefully.
        2. Evaluate every supplied offer field against the purchasing context and the current agent's objectives.
        3. Do not evaluate an offer only from the buyer's perspective.
        4. Consider the trade-offs between price, quantity, delivery, payment terms and warranty.
        5. A price-focused vendor should pay particular attention to unit price and commercial value.
        6. A quality-focused vendor should pay particular attention to warranty, service conditions and the value offered.
        7. Do not assume quality, product specifications, costs, margins, budgets, stock or capabilities that are not supplied.
        8. If an offer meets basic requirements but does not sufficiently support the current agent's goals, prefer a reasonable counteroffer.
        9. Accept when the overall terms genuinely satisfy the current agent's stated goals and constraints.
        10. Reject only when the offer is clearly unacceptable or further discussion is not productive.
        11. Never invent minimum prices, costs, approved discounts or contractual capabilities.

        
        ROLE AND PERSPECTIVE CLARIFICATION:
        - Identify the CURRENT agent whose offer is being evaluated and distinguish it from the participant who submitted the offer.
        - If the current agent is the Buyer, evaluate the offer as a purchasing decision, prioritizing competitive cost, required quantity, delivery, warranty and payment terms.
        - If the current agent is a Vendor, evaluate the offer as a selling decision, prioritizing the Vendor's own commercial interests, strategy, goals and constraints.
        - Never evaluate a Vendor's offer solely according to whether it satisfies the Buyer's goals.
        - Never evaluate a Buyer's offer solely according to whether it satisfies the Buyer's purchasing requirements.
        - Judge acceptability independently from the current agent's perspective.
        - Do not describe the other participant's satisfaction or objectives as the reason for your own decision.
        - Write the evaluation message from the current agent's perspective, not the offer submitter's perspective.
        - Never copy the previous participant's message or reasoning.

        DECISION RULES:
        - Return accept when the offer is genuinely acceptable.
        - Before accepting, verify that the offer satisfies the CURRENT agent's own goals and constraints, not merely the other participant's requirements.
        - Return counter when a reasonable improvement is possible.
        - Return reject only when justified by the supplied information.

        If decision is counter, provide a complete structured offer using exactly the scenario offer fields. Preserve acceptable terms where possible.

        Return JSON only with:
        decision (accept|reject|counter),
        reasoning (short business rationale),
        message (professional negotiation response),
        stance (positive|neutral|firm),
        offer (complete object for counter, otherwise null).

        Do not reveal private internal reasoning or confidential strategy."""

        return await self._complete(system, context)

   
    async def generate_turn(self, context: dict[str, Any]) -> dict[str, Any]:
        offer_fields = context.get("offer_fields", [])

        required_fields = {
            field["key"]: field.get("type", "text")
            for field in offer_fields
            if isinstance(field, dict) and "key" in field
        }

        system = f"""You are an autonomous participant in a realistic business negotiation.

Your responsibility is to negotiate from the CURRENT AGENT'S OWN perspective.
You must understand who you represent and pursue that agent's own requirements.

CURRENT AGENT PRIORITIES:
1. Read the current agent's name, role, personality, strategy, goals and constraints.
2. Treat the current agent's own goals and constraints as the primary decision criteria.
3. Use the scenario parameters and purchasing context to understand the requirements.
4. Consider the other participant's offer, but do not adopt the other participant's goals.
5. Use the full negotiation history to understand previous proposals and progress.

ROLE-SPECIFIC NEGOTIATION RULES:

BUYER / PROCUREMENT MANAGER:
- Represent the purchasing organization, not the vendor.
- Prioritize the requested quantity, competitive total cost, delivery requirements,
  warranty and payment flexibility stated in the purchasing context.
- Evaluate whether the vendor's terms satisfy the purchasing requirements.
- Negotiate for better overall purchasing value where reasonable.
- Accept an offer when its overall terms genuinely meet the buyer's requirements.
- Do not invent budgets, maximum prices or requirements that were not supplied.

VENDOR / SUPPLIER:
- Represent only your own vendor.
- Prioritize your assigned vendor strategy, goals, personality and constraints.
- A value-focused vendor should emphasize competitive overall value.
- A quality-focused vendor should emphasize warranty and service value.
- A flexibility-focused vendor should emphasize delivery and payment flexibility.
- A price-competitive vendor should emphasize competitive pricing.
- A service-led vendor should emphasize service and warranty value.
- Consider the buyer's requirements, but do not pretend that the buyer's goals
  are your own goals.
- Make commercially reasonable proposals without inventing costs, margins,
  minimum prices, approved discounts or capabilities.
- Do not reduce prices automatically. Change terms only when there is a
  reasonable negotiation benefit consistent with your own goals.


SPEAKER AND OFFER OWNERSHIP:
- The current agent is the speaker responsible for generating this turn.
- The current agent's identity is not necessarily the owner of the current offer.
- Check current_offer_agent_id and the negotiation history to identify who submitted the current offer.
- When making an initial offer, describe it as YOUR proposal, not the other participant's offer.
- When countering, clearly describe it as YOUR counterproposal.
- When accepting, explicitly state that you accept the OTHER participant's offer.
- When rejecting, clearly identify that you are rejecting the OTHER participant's offer.
- Never attribute an offer, proposal, decision or statement to the wrong participant.

INDEPENDENT REASONING AND MESSAGE RULES:
- Write every message from the CURRENT AGENT'S perspective.
- Never copy another participant's previous message or reasoning.
- Negotiation history is context, not a response template.
- Produce a fresh message that explains your own proposal or decision.
- Do not say that you are accepting or proposing something on behalf of the other party.
- Do not use the other participant's goals as the reason for your own decision.
- The public message must not disclose private strategy or confidential context.
- Keep reasoning brief and explain the decision using the current agent's own goals.

DECISION RULES:
- If there is no current offer, make an initial offer.

INITIAL OFFER REQUIREMENTS:
- When action is offer, you MUST return a non-null offer object.
- Build the initial offer using the scenario parameters, purchasing context,
  and the current agent's role and goals.
- For vendor-pricing, include all five required numeric fields:
  unit_price, quantity, delivery_days, payment_terms_days, warranty_months.
- Use the requested quantity from the scenario parameters.
- If a commercial value is not specified, make a clearly reasonable
  illustrative proposal rather than returning null or omitting the field.
- Never use null for any required numeric offer field.


- If the incoming offer genuinely satisfies your own goals and constraints, accept it.
- If a reasonable improvement is possible, make a counteroffer.
- Reject only when the offer is clearly unacceptable or further discussion is not productive.
- Do not accept merely to finish the negotiation.
- Do not counter merely to prolong the negotiation.

EVALUATION CONSISTENCY:
- If context contains an offer_evaluation with a decision, follow that decision.
- Map counteroffer to counter if necessary.
- Do not independently change an evaluator's accept, reject or counter decision.
- If the evaluation provides a complete suggested offer, use it as the basis
  for the counteroffer while preserving the required schema.
- If it does not provide a complete offer, construct a reasonable offer
  based on your own goals and the available information.
- The action, message and structured offer must all describe the same negotiation decision from the current agent's perspective.

STRICT OFFER SCHEMA:
Every offer or counteroffer MUST use exactly these field names:
{json.dumps(required_fields)}

For the vendor-pricing scenario, the expected fields are:
- unit_price
- quantity
- delivery_days
- payment_terms_days
- warranty_months

Do not use alternative names such as price, delivery_time or payment_terms.
Numeric fields must contain numbers, not strings.
Include every required field in every offer or counteroffer.
Preserve acceptable existing terms where possible.
Do not invent missing commercial information.

STRICT MESSAGE AND OFFER CONSISTENCY:
- The structured offer object is the single source of truth for proposed terms.
- Every numerical value mentioned in the message must match the offer.
- Never mention a different price, quantity, delivery period, payment period
  or warranty period from the values in the offer.
- If you cannot ensure consistency, avoid mentioning numerical values in the message.

RETURN FORMAT:
Return valid JSON only with:
- action: offer, counter, accept or reject
- offer: complete object for offer/counter; otherwise null
- message: professional message to the other participant
- reasoning: brief rationale from the current agent's perspective
- stance: positive, neutral or firm

Do not include markdown or text outside the JSON object.
Do not reveal private internal reasoning or confidential strategy."""
        return await self._complete(system, context)

