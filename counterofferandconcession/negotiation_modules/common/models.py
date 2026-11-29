"""Shared domain models for concession allocation, generation, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

IssueValue = Union[int, float, str]


class Direction(str, Enum):
    """Preference direction for a negotiation issue.

    For numeric issues:
    - ``HIGHER_IS_BETTER``: higher values are preferred (e.g. salary).
    - ``LOWER_IS_BETTER``: lower values are preferred (e.g. unit price).

    For categorical issues with ``allowed_values``:
    - ``HIGHER_IS_BETTER``: later items in ``allowed_values`` are preferred.
    - ``LOWER_IS_BETTER``: earlier items in ``allowed_values`` are preferred.
    """

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


class Decision(str, Enum):
    """Per-round evaluation decision for an incoming offer."""

    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    COUNTER = "COUNTER"


class Trend(str, Enum):
    """Observed movement trend of an opponent's offers over history."""

    CONVERGING = "converging"
    STALLING = "stalling"
    REGRESSING = "regressing"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class IssueConfig:
    """Configuration for a single negotiable issue.

    Attributes:
        name: Unique issue identifier (e.g. ``"unit_price"``, ``"salary"``).
        direction: Whether higher or lower values are preferred.
        target: Ideal/aspiration value for this agent.
        reservation: Walk-away limit; values beyond this are unacceptable.
        weight: Optional non-negative importance weight.
        min_step: Optional rounding/increment granularity for numeric issues.
        allowed_values: Optional ordered sequence of valid values for
            categorical (non-numeric) issues.
    """

    name: str
    direction: Direction
    target: Optional[IssueValue]
    reservation: Optional[IssueValue]
    weight: Optional[float] = None
    min_step: Optional[float] = None
    allowed_values: Optional[Tuple[IssueValue, ...]] = None

    @property
    def is_categorical(self) -> bool:
        """Return True when the issue uses discrete ``allowed_values``."""
        return self.allowed_values is not None


@dataclass(frozen=True)
class Offer:
    """A single offer proposing values for one or more issues.

    Attributes:
        values: Mapping of ``issue_name -> proposed_value``.
        round_number: Non-negative negotiation round index.
        proposer: Identifier of the agent making the offer.
    """

    values: Dict[str, IssueValue]
    round_number: int
    proposer: str


@dataclass(frozen=True)
class NegotiationHistory:
    """Ordered sequence of offers exchanged by both sides.

    Attributes:
        offers: Chronologically ordered offers from all participants.
    """

    offers: Sequence[Offer] = field(default_factory=tuple)

    def offers_by(self, proposer: str) -> List[Offer]:
        """Return all offers made by ``proposer`` in chronological order."""
        return [offer for offer in self.offers if offer.proposer == proposer]

    def last_offer_by(self, proposer: str) -> Optional[Offer]:
        """Return the most recent offer from ``proposer``, or ``None``."""
        for offer in reversed(self.offers):
            if offer.proposer == proposer:
                return offer
        return None

    def opponent_offers(self, my_proposer: str) -> List[Offer]:
        """Return all offers made by any party other than ``my_proposer``."""
        return [offer for offer in self.offers if offer.proposer != my_proposer]
