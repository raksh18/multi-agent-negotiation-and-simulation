"""Concession allocation module."""

from negotiation_modules.concession.allocator import (
    ConcessionConfig,
    ConcessionResult,
    IssueConcession,
    allocate_concession,
)

__all__ = [
    "ConcessionConfig",
    "ConcessionResult",
    "IssueConcession",
    "allocate_concession",
]
