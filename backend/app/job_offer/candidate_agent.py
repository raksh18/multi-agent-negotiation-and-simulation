
from dotenv import load_dotenv
load_dotenv()

import json
import os
import math

from langchain_google_genai import ChatGoogleGenerativeAI
from app.job_offer.config import job_offer_model


class CandidateAgent:
    """AI Candidate agent for job offer negotiation."""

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
        """Generate the candidate's next negotiation action."""

        agent = context.get("agent", {})
        parameters = context.get("parameters", {})
        current_offer = context.get("current_offer")
        history = context.get("history", [])

        evaluation = context.get("offer_evaluation") or {}
        evaluation_decision = evaluation.get("decision")

        if evaluation_decision == "counteroffer":
            evaluation_decision = "counter"

        prompt = f"""
You are an experienced job candidate negotiating an employment offer.

Your goals:
- Obtain fair and competitive compensation.
- Maximize salary and benefits.
- Negotiate reasonable joining bonus.
- Obtain suitable remote working flexibility.
- Secure adequate annual vacation days.
- Reach a mutually beneficial agreement.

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

Your agent details:
{json.dumps(agent, indent=2)}

Available offer fields:
- base_salary: Annual base salary
- bonus_percent: Annual bonus percentage
- joining_bonus: One-time joining bonus
- remote_days: Remote working days per week
- vacation_days: Annual vacation days

Instructions:

1. If there is no previous offer and no evaluation decision,
   do not create an offer. Wait for the employer's initial offer.
2. If an evaluation decision is available, you MUST follow it.
3. If evaluation decision is "accept", return action "accept".
4. If evaluation decision is "reject", return action "reject".
5. If evaluation decision is "counter" or "counteroffer",
   return action "counter".
6. If no evaluation decision exists and the employer has
   made an offer, evaluate it using your negotiation goals.
7. Accept an offer if it meets your expectations.
8. Otherwise, make a reasonable counteroffer.
9. Never accept your own offer.
10. Keep all offer values numeric.
11. Explain your decision professionally.

OFFER PROGRESS RULES:
- Compare the latest proposal with the previous proposal.
- Use previous/latest owner IDs to identify which proposal was made by you
  (owner ID matching your agent ID) and which was made by the other participant.
- Consider changed fields, unchanged fields, repeated_offer, and progress_status
  as supplied objective facts.
- Do not treat every numerical increase or decrease as a concession.
- Do not claim a repeated proposal unless repeated_offer is true.
- If previous_offer is null, identify this as the first-offer situation.
- Use only the supplied public negotiation history and derived progress facts.
- Do not invent salary ranges, competing offers, company budgets, market rates,
  or personal constraints.

For action "counter", provide all five offer fields.

For actions "accept" and "reject", set offer to null.

Return ONLY valid JSON in this exact format:

{{
    "action": "counter",
    "offer": {{
        "base_salary": 950000,
        "bonus_percent": 15,
        "joining_bonus": 50000,
        "remote_days": 3,
        "vacation_days": 25
    }},
    "message": "Your message to the employer",
    "reasoning": "Reason for the decision",
    "stance": "collaborative"
}}

Allowed actions: counter, accept, reject.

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
                f"Candidate Agent returned invalid JSON: {content}"
            ) from exc

        result = self.validate_response(result, current_offer)

        if evaluation_decision is not None:
            if result["action"] != evaluation_decision:
                raise ValueError(
                    "Candidate Agent action conflicts with "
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

        if action not in {"counter", "accept", "reject"}:
            raise ValueError("Invalid Candidate Agent action.")

        if action == "counter":

            if not isinstance(offer, dict):
                raise ValueError(
                    "Candidate Agent must return an offer dictionary."
                )

            if set(offer) != self.OFFER_FIELDS:
                raise ValueError(
                    "Candidate Agent returned incorrect offer fields."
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
                "There is no employer offer to accept."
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
