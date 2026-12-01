
from app.job_offer.hr_agent import HRAgent
from app.job_offer.candidate_agent import CandidateAgent


class JobOfferReasoningAdapter:
    """Routes negotiation turns to the correct job offer agent."""

    def __init__(self):
        self.hr_agent = HRAgent()
        self.candidate_agent = CandidateAgent()

    async def generate_turn(self, context: dict) -> dict:
        agent = context.get("agent", {})
        agent_id = agent.get("id")

        if agent_id == "employer":
            return await self.hr_agent.generate_turn(context)

        if agent_id == "candidate":
            return await self.candidate_agent.generate_turn(context)

        raise ValueError(
            f"Unsupported job offer agent ID: {agent_id}"
        )
