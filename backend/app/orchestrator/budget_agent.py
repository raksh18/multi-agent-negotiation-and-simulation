
"""Negotiating agent for the Project Budget Allocation scenario."""

from __future__ import annotations

import logging
import os

from app.schemas.budget import AgentTurn, BudgetContext, OfferEvaluation
from app.services.budget_validator import fix_rounding_drift, validate_offer
from app.services.llm import structured_call

logger = logging.getLogger(__name__)


PERSONALITY = {
    "aggressive": (
        "Push hard for your goals. Concede in small steps "
        "and only when the other side moves first."
    ),
    "collaborative": (
        "Look for trades that serve everyone. Explain your reasoning "
        "and concede where it unlocks a deal."
    ),
    "risk-averse": (
        "Prefer safe, certain outcomes. Protect contingency "
        "and avoid over-committing any single category."
    ),
}


class AgentTurnError(RuntimeError):
    """The agent could not produce a valid turn."""


class BudgetAgent:

    def __init__(
        self,
        agent_id: str,
        name: str,
        role: str,
        goals: list[str],
        constraints: list[str],
        personality: str,
        model: str | None = None,
        max_attempts: int = 3,
        fallback_models: list[str] | None = None,
    ):
        self.agent_id = agent_id
        self.name = name
        self.role = role
        self.goals = goals
        self.constraints = constraints
        self.personality = personality
        self.model = model if model is not None else os.getenv("LLM_MODEL_PROJECT_BUDGET")
        raw_fallbacks = os.getenv("LLM_FALLBACK_MODELS_PROJECT_BUDGET", "")
        self.fallback_models = (
            fallback_models
            if fallback_models is not None
            else [name.strip() for name in raw_fallbacks.split(",") if name.strip()]
        )
        self.max_attempts = max_attempts

    def _system(self) -> str:
        return (
            f"You are {self.name}, the {self.role}, "
            "in a project budget allocation negotiation.\n"
            f"Your goals: {'; '.join(self.goals)}\n"
            f"Your constraints: {'; '.join(self.constraints) or 'none'}\n"
            f"Personality: {PERSONALITY.get(self.personality, self.personality)}\n\n"
            "Choose exactly ONE action:\n"
            "1. offer: Propose a complete budget allocation.\n"
            "2. counter: Reject the previous offer and propose an alternative.\n"
            "3. accept: Accept the previous offer exactly as it stands.\n"
            "4. reject: Reject without proposing an alternative.\n\n"
            "STRICT REQUIREMENTS:\n"
            "- Every offer must contain every configured category.\n"
            "- Use exact category names.\n"
            "- Every allocation must be numeric.\n"
            "- No additional categories.\n"
            "- All allocations must add up exactly to the total budget.\n"
            "- Accept and reject actions must have an empty offer.\n"
            "- Never accept an invalid offer.\n\n"
            "Return structured output matching the requested schema.\n"
            "Explain your reasoning and address the other party in your message.\n"
            "Use stance: firm, flexible, conceding, accepting, or rejecting."
        )

    def _user(
        self,
        ctx: BudgetContext,
        errors: list[str] | None,
        required_action: str | None = None,
    ) -> str:

        categories = "\n".join(
            f"- {c.name}: minimum {c.min_amount}"
            + (
                f", maximum {c.max_amount}"
                if c.max_amount is not None else ""
            )
            for c in ctx.categories
        )

        history = "\n".join(
            f"[Round {h.round}] {h.agent_name} ({h.action}): "
            f"{h.message}"
            + (f" | Offer: {h.offer}" if h.offer else "")
            for h in ctx.history
        ) or "(No previous messages)"

        progress = ctx.offer_progress
        if progress is None:
            offer_progress = (
                "OFFER PROGRESS:\n"
                "Analysis unavailable. "
                + (
                    "No prior offer exists; this is the first offer."
                    if ctx.last_offer is None
                    else f"Latest offer: {ctx.last_offer}; owner not recorded."
                )
            )
        else:
            previous_offer = (
                f"{progress.previous_offer} "
                f"(owner: {progress.previous_offer_owner or 'not recorded'}; "
                f"ID: {progress.previous_offer_owner_id or 'not recorded'})"
                if progress.previous_offer is not None
                else "none (no prior offer; this is the first offer)"
            )
            latest_offer = (
                f"{progress.latest_offer} "
                f"(owner: {progress.latest_offer_owner or 'not recorded'}; "
                f"ID: {progress.latest_offer_owner_id or 'not recorded'})"
                if progress.latest_offer is not None
                else "none"
            )
            changed_fields = {
                name: change.model_dump()
                for name, change in progress.changed_fields.items()
            }
            offer_progress = "\n".join([
                f"VALID OFFERS ANALYZED: {progress.offer_count}",
                f"INVALID OFFER EVENTS IGNORED: {progress.invalid_offer_count}",
                f"PREVIOUS OFFER: {previous_offer}",
                f"LATEST OFFER: {latest_offer}",
                f"CHANGED FIELDS: {changed_fields or 'none'}",
                f"UNCHANGED FIELDS: {progress.unchanged_fields or 'none'}",
                f"REPEATED EARLIER PROPOSAL: {progress.repeated_offer}",
                f"PROGRESS STATUS: {progress.progress_status}",
                "Use these derived facts when deciding your next action. "
                "A numerical increase or decrease is not automatically a concession. "
                "Claim an offer is repeated only when REPEATED EARLIER PROPOSAL is True.",
            ])
            offer_progress = "OFFER PROGRESS:\n" + offer_progress

        parts = [
            f"TOTAL BUDGET: {ctx.total_budget}",
            f"PROJECT REQUIREMENTS:\n{ctx.project_requirements}",
            f"AVAILABLE CATEGORIES:\n{categories}",
            f"CURRENT ROUND: {ctx.round} of {ctx.max_rounds}",
            f"NEGOTIATION HISTORY:\n{history}",
            f"LAST OFFER:\n{ctx.last_offer}",
            offer_progress,
            (
                "YOUR TASK:\n"
                "Generate a complete budget allocation using exactly "
                "the configured categories. Check the sum before responding."
            ),
        ]

        if not ctx.categories:
            parts.append(
                "Create 3 to 8 sensible categories in your first offer."
            )

        if ctx.round >= ctx.max_rounds - 1:
            parts.append(
                "The negotiation is nearly over. Move toward agreement."
            )

        if required_action:
            parts.append(
                f"MANDATORY ACTION: You MUST choose '{required_action}'."
            )

        if errors:
            parts.append(
                "YOUR PREVIOUS RESPONSE WAS INVALID.\n"
                + "\n".join(f"- {error}" for error in errors)
                + "\nReturn a complete corrected response."
            )

        return "\n\n".join(parts)

    def _check(
        self,
        turn: AgentTurn,
        ctx: BudgetContext,
        required_action: str | None = None,
    ) -> tuple[AgentTurn, list[str]]:

        if required_action and turn.action != required_action:
            return turn, [
                f"Action must be '{required_action}', not '{turn.action}'."
            ]

        if turn.action in ("offer", "counter"):

            if not turn.offer:
                return turn, ["Offer or counter requires a complete allocation."]

            turn.offer = fix_rounding_drift(
                turn.offer,
                ctx.total_budget,
            )

            validation = validate_offer(
                turn.offer,
                ctx.total_budget,
                ctx.categories,
            )

            return turn, validation.errors

        if turn.action == "accept":

            if not ctx.last_offer:
                return turn, ["There is no offer to accept."]

            validation = validate_offer(
                ctx.last_offer,
                ctx.total_budget,
                ctx.categories,
            )

            turn.offer = dict(ctx.last_offer)

            if not validation.valid:
                return turn, [
                    f"Last offer is invalid: {error}"
                    for error in validation.errors
                ]

            return turn, []

        turn.offer = None
        return turn, []

    async def take_turn(
        self,
        ctx: BudgetContext,
        required_action: str | None = None,
    ) -> AgentTurn:

        self._require_project_budget_models()

        errors = None

        for attempt in range(self.max_attempts):
            try:
                turn = await structured_call(
                    AgentTurn,
                    self._system(),
                    self._user(ctx, errors, required_action),
                    model=self.model,
                    fallback_models=self.fallback_models,
                )

                turn, errors = self._check(
                    turn,
                    ctx,
                    required_action,
                )

                if not errors:
                    return turn

            except Exception as exc:
                logger.exception(
                    "Budget turn generation failed for %s, attempt %s",
                    self.name,
                    attempt + 1,
                )
                errors = [f"Structured generation failed: {exc}"]

        raise AgentTurnError(
            f"{self.name} failed to produce a valid turn "
            f"after {self.max_attempts} attempts: {errors}"
        )

    async def evaluate(self, ctx: BudgetContext) -> OfferEvaluation:
        """Evaluate an offer, with a safe fallback for provider failures."""

        if not ctx.last_offer:
            raise ValueError("There is no pending offer to evaluate.")

        self._require_project_budget_models()

        validation = validate_offer(
            ctx.last_offer,
            ctx.total_budget,
            ctx.categories,
        )

        if not validation.valid:
            return OfferEvaluation(
                decision="reject",
                satisfaction=0,
                reasoning="Invalid offer: " + " ".join(validation.errors),
            )

        system = (
            f"You are {self.name}, the {self.role}.\n"
            f"Your goals: {'; '.join(self.goals)}.\n"
            f"Your constraints: {'; '.join(self.constraints) or 'none'}.\n"
            f"Personality: {PERSONALITY.get(self.personality, self.personality)}.\n\n"
            "Evaluate the proposed budget allocation.\n"
            "Choose exactly one decision: accept, counter, or reject.\n"
            "Satisfaction must be between 0 and 100.\n"
            "Explain your decision briefly."
        )

        try:
            result = await structured_call(
                OfferEvaluation,
                system,
                self._user(ctx, None),
                model=self.model,
                temperature=0.1,
                fallback_models=self.fallback_models,
            )

            if result.decision == "accept" and result.satisfaction < 40:
                result.decision = "counter"

            return result

        except Exception as exc:
            logger.exception(
                "LLM offer evaluation failed for %s",
                self.name,
            )
            raise AgentTurnError(
                f"{self.name} could not evaluate the offer; no decision was recorded."
            ) from exc

    def _require_project_budget_models(self) -> None:
        if not self.model:
            raise AgentTurnError(
                "LLM_MODEL_PROJECT_BUDGET is not set. Configure it in your .env."
            )
        if not self.model.lower().startswith("gemini/"):
            raise AgentTurnError(
                "LLM_MODEL_PROJECT_BUDGET must use the Gemini provider."
            )
        invalid = [model for model in self.fallback_models if not model.lower().startswith("gemini/")]
        if invalid:
            raise AgentTurnError(
                "LLM_FALLBACK_MODELS_PROJECT_BUDGET must contain only Gemini models."
            )
