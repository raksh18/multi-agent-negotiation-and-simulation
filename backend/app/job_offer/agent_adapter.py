
from app.job_offer.hr_agent import HRAgent
from app.job_offer.candidate_agent import CandidateAgent
from app.job_offer.context import reasoning_context


class JobOfferReasoningAdapter:
    """Routes negotiation turns to the correct job offer agent."""

    def __init__(self):
        self.hr_agent = HRAgent()
        self.candidate_agent = CandidateAgent()

    async def generate_turn(self, context: dict) -> dict:
        safe_context = reasoning_context(context)
        agent = safe_context.get("agent", {})
        agent_id = agent.get("id")

        if agent_id == "employer":
            return await self.hr_agent.generate_turn(safe_context)

        if agent_id == "candidate":
            return await self.candidate_agent.generate_turn(safe_context)

        raise ValueError(
            f"Unsupported job offer agent ID: {agent_id}"
        )
