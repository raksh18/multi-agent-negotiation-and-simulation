
from dotenv import load_dotenv
load_dotenv()

import json
import os
import math

from langchain_google_genai import ChatGoogleGenerativeAI
from app.job_offer.config import job_offer_model


class HRAgent:
    """AI Employer agent for job offer negotiation."""

    OFFER_FIELDS = {
        "base_salary",
        "bonus_percent",
        "joining_bonus",
        "remote_days",
        "vacation_days",
    }

    def __init__(self):
        api_key = (
            os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your .env file."
            )

        self.llm = ChatGoogleGenerativeAI(
            model=job_offer_model(),
            google_api_key=api_key,
            temperature=0.2,
        )

    async def generate_turn(self, context: dict) -> dict:
        """Generate the employer's next negotiation action."""

        agent = context.get("agent", {})
        parameters = context.get("parameters", {})
        current_offer = context.get("current_offer")
        history = context.get("history", [])

        # Read the decision returned by OfferEvaluationAgent
        evaluation = context.get("offer_evaluation") or {}

        evaluation_decision = evaluation.get("decision")

        if evaluation_decision == "counteroffer":
            evaluation_decision = "counter"

        prompt = f"""
You are the employer-side HR manager negotiating a job offer.

Your supplied active agent profile is authoritative for your goals and
constraints. Prioritize those supplied goals and constraints over generic
negotiation preferences. Distinguish qualitative goals/preferences from
explicit numerical limits. Never invent a salary budget, salary band, maximum
bonus, compensation policy, market rate, or personal constraint. If a
numerical limit is important but not supplied, acknowledge that it was not
provided rather than estimating it.

Your agent details:
{json.dumps(agent, indent=2)}

Job details:
{json.dumps(parameters, indent=2)}

Current round: {context.get("current_round")}
Maximum rounds: {context.get("max_rounds")}

Current offer:
{json.dumps(current_offer, indent=2)}

Previous negotiation history:
{json.dumps(history, indent=2)}

Offer progress:
{json.dumps(context.get("offer_progress", {}), indent=2)}

Offer evaluation:
{json.dumps(evaluation, indent=2)}

Available offer fields:
- base_salary: Annual base salary
- bonus_percent: Annual bonus percentage
- joining_bonus: One-time joining bonus
- remote_days: Remote working days per week
- vacation_days: Annual vacation days
Do not suggest equity or any offer field outside this list.

Evaluate each of the five fields in relation to your supplied goals and
constraints. Explain why each material change matters and why important
unchanged terms remain acceptable or need revision. Consider trade-offs
between fields; a numerical increase or decrease alone does not establish a
concession or make the overall offer better.

Before treating the current, previous, or latest offer as a complete Job Offer,
verify that all five fields above are present with usable numeric values. The
generic offer-progress analyzer can include a non-empty scalar dictionary
without all five fields; its inclusion does not certify a complete offer.
Compare an individual field only when usable values are present in both
relevant offers. Do not infer missing terms. If an offer is incomplete,
acknowledge which information is missing and do not make a complete-offer
comparison.

IMPORTANT DECISION RULES:

1. If progress_status is "no_offers", there is no current offer, and no
   evaluation decision, create an initial employer offer using action "offer".

2. If an evaluation decision is available, you MUST follow it.

3. If evaluation decision is "accept",
   return action "accept".

4. If evaluation decision is "reject",
   return action "reject".

5. If evaluation decision is "counter",
   return action "counter".

6. Never change or contradict the evaluation decision.

7. If no evaluation decision exists, use your own
   negotiation strategy.

8. Never accept your own offer.

9. Keep all offer values numeric.

10. Do not claim that a term exceeds a numerical limit unless that limit is
    explicitly supplied in your profile or job details.

11. Explain your decision professionally.

OFFER PROGRESS RULES:
- Use progress_status as the analyzer's status: "no_offers" means it counted no
  offers; "first_offer" means it counted one offer and has no previous offer;
  "changed" and "repeated" describe its comparison. A null previous_offer alone
  does not distinguish "no_offers" from "first_offer".
- Match offer owner IDs against your active agent ID to identify your own
  proposals. Do not attribute an offer to a participant if its owner is unknown.
- Use changed_fields and unchanged_fields as analyzer facts, but verify usable
  offer values before comparing terms.
- Do not treat every numerical increase or decrease as a concession.
- Do not claim a repeated proposal unless repeated_offer is true. If the
  analyzer marks incomplete data as repeated, do not call it a repeated
  complete Job Offer.
- Before maintaining or repeating your own prior terms, explain why doing so
  supports your supplied goals and constraints.
- Use only the supplied public negotiation history and derived progress facts.
- Do not invent missing terms, numerical limits, or negotiation history.

For actions "offer" and "counter", provide all five offer fields.

For actions "accept" and "reject", set offer to null.

Return ONLY valid JSON with exactly these keys:
- action: one of offer, counter, accept, reject
- offer: an object containing all five numeric fields for offer/counter, or
  null for accept/reject
- message: string
- reasoning: string
- stance: string

Return no Markdown or additional text.
"""

        response = await self.llm.ainvoke(prompt)

        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        content = content.strip()

        if content.startswith("```"):
            content = content.split("\n", 1)[-1]
            content = content.rsplit("```", 1)[0].strip()

        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"HR Agent returned invalid JSON: {content}"
            ) from exc

        # Validate the response
        result = self.validate_response(result, current_offer)

        # Ensure the HR action matches the evaluator's decision
        if evaluation_decision is not None:
            if result["action"] != evaluation_decision:
                raise ValueError(
                    "HR Agent action conflicts with "
                    "Offer Evaluation Agent decision."
                )

        return result

    def validate_response(
        self,
        result: dict,
        current_offer: dict | None = None,
    ) -> dict:

        action = result.get("action")
        offer = result.get("offer")

        if action not in {"offer", "counter", "accept", "reject"}:
            raise ValueError("Invalid HR Agent action.")

        if action in {"offer", "counter"}:

            if not isinstance(offer, dict):
                raise ValueError(
                    "HR Agent must return an offer dictionary."
                )

            if set(offer) != self.OFFER_FIELDS:
                raise ValueError(
                    "HR Agent returned incorrect offer fields."
                )

            for key, value in offer.items():

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Invalid numeric value for {key}."
                    )

                if value < 0:
                    raise ValueError(
                        f"{key} cannot be negative."
                    )

            if offer["base_salary"] <= 0:
                raise ValueError(
                    "Base salary must be greater than zero."
                )

            if offer["bonus_percent"] > 100:
                raise ValueError(
                    "Bonus percentage cannot exceed 100."
                )

            if offer["remote_days"] > 7:
                raise ValueError(
                    "Remote days cannot exceed 7."
                )

        if action == "accept" and not current_offer:
            raise ValueError(
                "There is no candidate offer to accept."
            )

        if action in {"accept", "reject"}:
            offer = None

        return {
            "action": action,
            "offer": offer,
            "message": str(result.get("message", "")),
            "reasoning": str(result.get("reasoning", "")),
            "stance": str(
                result.get("stance", "collaborative")
            ),
        }
