
import json
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from app.job_offer.config import job_offer_model
from app.job_offer.context import evaluation_context

load_dotenv()


class JobOfferEvaluationAgent:
    """Evaluates a job offer from the receiving agent's perspective."""

    ALLOWED_DECISIONS = {"accept", "reject", "counter"}

    def __init__(self):
        api_key = (
            os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Check your .env file."
            )

        self.llm = ChatGoogleGenerativeAI(
            model=job_offer_model(),
            google_api_key=api_key,
            temperature=0.2,
        )

    async def evaluate_offer(self, context: dict) -> dict:
        """Evaluate the current offer and decide the next action."""

        context = evaluation_context(context)
        agent = context.get("agent", {})
        agent_id = agent.get("id")

        if agent_id not in {"candidate", "employer"}:
            raise ValueError(
                "Evaluation Agent supports candidate and employer only."
            )

        current_offer = context.get("current_offer")

        if not isinstance(current_offer, dict):
            raise ValueError(
                "A valid current offer is required for evaluation."
            )

        offer_agent_id = context.get("current_offer_agent_id")

        if offer_agent_id == agent_id:
            raise ValueError(
                "An agent cannot evaluate its own offer."
            )

        parameters = context.get("parameters", {})
        agents = context.get("agents", [])
        history = context.get("history", [])

        prompt = f"""
You are an independent Job Offer Evaluation Agent.

Your task is to evaluate the offer received by the
currently active negotiating agent.

CURRENT RECEIVING AGENT:
{json.dumps(agent, indent=2)}

Treat the supplied receiving-agent profile as authoritative for that agent's
goals and constraints. Distinguish qualitative goals/preferences from explicit
numerical limits. Do not invent salary limits, budgets, maximum bonuses,
compensation policies, or personal preferences. If an important numerical
constraint was not supplied, acknowledge that it is unavailable.

ALL AGENTS:
{json.dumps(agents, indent=2)}

JOB PARAMETERS:
{json.dumps(parameters, indent=2)}

CURRENT OFFER:
{json.dumps(current_offer, indent=2)}

OFFER MADE BY:
{offer_agent_id}

CURRENT ROUND:
{context.get("current_round")}

MAXIMUM ROUNDS:
{context.get("max_rounds")}

NEGOTIATION HISTORY:
{json.dumps(history, indent=2)}

OFFER PROGRESS:
{json.dumps(context.get("offer_progress", {}), indent=2)}

EVALUATION RULES:

1. Evaluate from the currently active receiving agent's perspective, not the
   offer submitter's perspective.
2. Explicitly assess base_salary, bonus_percent, joining_bonus, remote_days,
   and vacation_days against the receiving agent's supplied goals and
   constraints. Consider their combined trade-offs; no one field alone
   determines whether the complete offer is acceptable.
3. Use only information available in the supplied context. Do not infer missing
   terms, numerical limits, or preferences.
4. Before making a complete-offer comparison, verify that CURRENT OFFER
   contains all five supported fields with usable numeric values. Generic
   offer-progress data may contain a non-empty scalar dictionary missing some
   fields; analyzer inclusion does not make it a complete Job Offer.
5. Compare an individual field only when usable values are present in both
   relevant offers. Do not infer missing terms. If CURRENT OFFER is partial,
   identify missing fields and acknowledge that a complete-offer assessment is
   limited. Do not treat missing fields alone as proof that a constraint was
   violated.
6. Choose "accept" only when the available terms reasonably satisfy the
   receiving agent's supplied goals and constraints.
7. Choose "counter" when the offer is negotiable but needs improvement
   supported by those goals and constraints.
8. Choose "reject" only when available terms support that the offer is
   unacceptable or conflicts with an explicitly supplied important constraint.
9. Consider previous negotiation rounds before deciding. Do not accept merely
   because the negotiation is near its final round.
10. Be fair and explain the decision briefly.

OFFER PROGRESS RULES:
- Use progress_status as the analyzer's status: "no_offers" means it counted no
  offers; "first_offer" means it counted one offer and has no previous offer;
  "changed" and "repeated" describe its comparison. A null previous_offer alone
  does not distinguish "no_offers" from "first_offer".
- Match previous/latest owner IDs against the receiving agent's ID to identify
  which proposals are theirs. Do not attribute an offer if its owner is unknown.
- Use changed_fields and unchanged_fields only as analyzer-derived facts, and
  verify usable values before comparing individual terms.
- Do not treat every numerical increase or decrease as a concession.
- Do not claim a repeated proposal unless repeated_offer is true. If incomplete
  data is marked repeated, do not call it a repeated complete Job Offer.
- Before recommending that the receiving agent maintain or repeat its own
  prior terms, explain why doing so is supported by its goals and constraints.
- Use only the supplied public negotiation history and derived progress facts.
- Do not invent missing terms, numerical limits, or negotiation history.

Return ONLY valid JSON with exactly these keys:
- decision: one of accept, reject, counter
- reasoning: string

Do not return Markdown or additional text.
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
                f"Evaluation Agent returned invalid JSON: {content}"
            ) from exc

        return self.validate_result(result)

    def validate_result(self, result: dict) -> dict:
        """Validate the evaluator's decision."""

        if not isinstance(result, dict):
            raise ValueError(
                "Evaluation Agent must return a dictionary."
            )

        decision = result.get("decision")

        if decision == "counteroffer":
            decision = "counter"

        if decision not in self.ALLOWED_DECISIONS:
            raise ValueError(
                "Invalid evaluation decision. "
                "Expected accept, reject, or counter."
            )

        return {
            "decision": decision,
            "reasoning": str(
                result.get("reasoning", "")
            ),
        }
