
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

1. Evaluate the offer from the receiving agent's perspective.
2. Consider that agent's goals, constraints and personality.
3. Consider the complete offer, not only the base salary.
4. Use only information available in the supplied context.
5. Do not invent salary limits, budgets or personal preferences.
6. Choose "accept" if the offer reasonably satisfies the
   receiving agent's goals and constraints.
7. Choose "counter" if the offer is negotiable but needs
   improvement.
8. Choose "reject" if the offer clearly violates an important
   constraint or is unacceptable.
9. Consider previous negotiation rounds before deciding.
10. Be fair and explain the decision briefly.

OFFER PROGRESS RULES:
- Compare the latest proposal with the previous proposal.
- Use previous/latest owner IDs to identify which proposal was made by the
  receiving agent and which was made by the other participant.
- Consider changed fields, unchanged fields, repeated_offer, and progress_status
  as supplied objective facts.
- Do not treat every numerical increase or decrease as a concession.
- Do not claim a repeated proposal unless repeated_offer is true.
- If previous_offer is null, identify this as the first-offer situation.
- Use only the supplied public negotiation history and derived progress facts.
- Do not invent salary ranges, competing offers, company budgets, market rates,
  or personal constraints.

Return ONLY valid JSON in this exact format:

{{
    "decision": "counter",
    "reasoning": "The offer is reasonable but needs improvement."
}}

Allowed decisions: accept, reject, counter.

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
