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
Evaluate the latest offer from the other participant from the CURRENT agent's perspective.
Use only the supplied agent goals, constraints, parameters and conversation history. Never invent
budgets, costs, inventory, market prices, approvals, or contractual capabilities. If key information
is missing, say so and prefer a reasonable counteroffer over pretending it is known.
Return JSON only with: decision (accept|reject|counter), reasoning (short explanation),
message (professional negotiation response), stance (positive|neutral|firm), and offer (object or null).
Accept only when the offer is consistent with the current agent's stated goals/constraints. Reject
only when the offer is clearly unacceptable or discussion is no longer productive. Otherwise counter.
If decision is counter, include a complete structured offer using the scenario offer fields and
preserve any terms that remain acceptable. Do not disclose private internal reasoning or hidden
strategy; provide concise business rationale only."""
        return await self._complete(system, context)

   
    async def generate_turn(self, context: dict[str, Any]) -> dict[str, Any]:
        offer_fields = context.get("offer_fields", [])

        required_fields = {
            field["key"]: field.get("type", "text")
            for field in offer_fields
            if isinstance(field, dict) and "key" in field
        }

        system = f"""You are an autonomous participant in a business negotiation simulator.

Generate the CURRENT agent's next turn using its persona, goals, constraints,
scenario parameters, current offer and full private negotiation history.

Do not speak for another participant. Never invent facts, approvals, costs,
discounts, stock, delivery capability or market benchmarks.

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
Include all required fields in every offer or counteroffer.
Preserve agreed or acceptable terms where possible.

Return JSON only with:
action (offer|counter|accept|reject),
offer (complete object for offer/counter, otherwise null),
message (professional message to the other participant),
reasoning (brief rationale),
stance (positive|neutral|firm).

If there is no current offer, make an initial offer.
If an incoming offer is acceptable, accept it; otherwise make a reasoned
counteroffer or reject when appropriate.

Do not reveal private internal reasoning or confidential strategy in the message."""

        return await self._complete(system, context)

