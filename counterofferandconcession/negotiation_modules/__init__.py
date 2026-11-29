"""Standalone, deterministic negotiation modules.

Provides three independent, composable modules:
- ``negotiation_modules.concession.allocator``: Concession allocation
- ``negotiation_modules.counteroffer.generator``: Counteroffer generation
- ``negotiation_modules.counteroffer.evaluator``: Counteroffer evaluation
"""

from negotiation_modules.common.models import (
    Decision,
    Direction,
    IssueConfig,
    NegotiationHistory,
    Offer,
    Trend,
)
from negotiation_modules.common.validation import ValidationError

__all__ = [
    "Decision",
    "Direction",
    "IssueConfig",
    "NegotiationHistory",
    "Offer",
    "Trend",
    "ValidationError",
]
