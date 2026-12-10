
from dotenv import load_dotenv
load_dotenv()

import json
import os

from app.job_offer.config import (
    create_job_offer_models,
    invoke_validated_job_offer_response,
)
from app.job_offer.structured_output import (
    job_offer_private_values,
    parse_json_object,
    validate_job_offer,
    validate_public_text_privacy,
)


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

        self.models = create_job_offer_models(api_key)
        self.llm = self.models[0]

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
You are the Candidate negotiating an employment offer.

Your supplied active agent profile is authoritative for your goals and
constraints. Prioritize those supplied goals and constraints over generic
negotiation preferences. Distinguish qualitative profile information from
explicit numerical details. Do not invent a competing-offer amount, deadline,
salary expectation, personal constraint, or other missing numerical detail.
If an important number was not supplied, acknowledge that it is unavailable.
If your active profile contains an enabled candidate_minimum_salary strategy,
treat it as a hard minimum for any offer you accept. Keep private strategy
values out of your public message.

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
Do not introduce equity or any offer field outside this list.

Evaluate each of the five fields in relation to your supplied goals and
constraints. Explain how each material change affects those goals and why
important unchanged terms remain acceptable or need revision. Explain genuine
trade-offs; do not assume that every numerical increase or decrease benefits
you or constitutes a concession.

Before treating the current, previous, or latest offer as a complete Job Offer,
verify that all five fields above are present with usable numeric values. The
generic offer-progress analyzer can include a non-empty scalar dictionary
without all five fields; its inclusion does not certify a complete offer.
Compare an individual field only when usable values are present in both
relevant offers. Do not infer missing terms. If an offer is incomplete,
acknowledge which information is missing and do not make a complete-offer
comparison.

INSTRUCTIONS:

1. If an evaluation decision is available, you MUST follow it.
2. If evaluation decision is "accept", return action "accept" only when a
   current employer offer exists.
3. If evaluation decision is "reject", return action "reject".
4. If evaluation decision is "counter" or "counteroffer",
   return action "counter".
5. If no evaluation decision exists and the employer has made an offer,
   evaluate it using your supplied goals and constraints.
6. Accept only if the current employer offer is supported by those goals and
   constraints; otherwise choose a justified counter or reject.
7. Never accept your own offer.
8. Keep all counteroffer values numeric and provide all five fields.
9. Do not fabricate an offer when none was supplied. The normal negotiation
   flow presents an employer offer before asking you to respond.
10. Explain your decision professionally.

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

For actions "accept" and "reject", set offer to null.

Return ONLY valid JSON with exactly these keys:
- action: one of counter, accept, reject
- offer: an object containing all five numeric fields for counter, or null
  for accept/reject
- message: string
- reasoning: string
- stance: string

Return no Markdown or additional text.
"""

        def validate_response_content(content):
            result = self.validate_response(
                parse_json_object(content, "Candidate Agent"),
                current_offer,
            )
            private_values = job_offer_private_values(context, "candidate")
            public_offers = [
                offer
                for offer in (current_offer, result["offer"])
                if isinstance(offer, dict)
            ]
            for public_text in (result["message"], result["stance"]):
                validate_public_text_privacy(
                    public_text,
                    private_values,
                    public_offers=public_offers,
                )
            if evaluation_decision is not None and result["action"] != evaluation_decision:
                raise ValueError(
                    "Candidate Agent action conflicts with "
                    "Offer Evaluation Agent decision."
                )
            return result

        return await invoke_validated_job_offer_response(
            getattr(self, "models", [self.llm]),
            prompt,
            "Candidate Agent",
            validate_response_content,
        )

    def validate_response(
        self,
        result: dict,
        current_offer: dict | None = None,
    ) -> dict:

        if not isinstance(result, dict):
            raise ValueError("Candidate Agent response must be an object.")

        action = result.get("action")
        if not isinstance(action, str) or action not in {
            "counter",
            "accept",
            "reject",
        }:
            raise ValueError("Invalid Candidate Agent action.")

        required_fields = {
            "action",
            "offer",
            "message",
            "reasoning",
            "stance",
        }
        missing = required_fields - set(result)
        extra = set(result) - required_fields
        if missing:
            raise ValueError(
                "Candidate Agent response is missing fields: "
                f"{', '.join(sorted(missing))}."
            )
        if extra:
            raise ValueError(
                "Candidate Agent response has unsupported fields: "
                f"{', '.join(sorted(extra))}."
            )

        offer = result.get("offer")

        if action == "counter":
            offer = validate_job_offer(offer, "Candidate offer")
        elif offer is not None:
            raise ValueError(
                "Candidate Agent offer must be null for accept/reject."
            )

        if action == "accept" and not current_offer:
            raise ValueError(
                "There is no employer offer to accept."
            )
        if action == "accept":
            validate_job_offer(current_offer, "Employer offer")

        for field in ("message", "reasoning", "stance"):
            if not isinstance(result[field], str):
                raise ValueError(f"Candidate Agent {field} must be a string.")
        if not result["message"].strip():
            raise ValueError("Candidate Agent message must not be empty.")

        return {
            "action": action,
            "offer": offer,
            "message": result["message"],
            "reasoning": result["reasoning"],
            "stance": result["stance"],
        }
