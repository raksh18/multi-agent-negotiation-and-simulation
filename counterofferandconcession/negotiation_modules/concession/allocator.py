"""Deterministic multi-issue concession allocator.

Computes per-issue concession amounts from remaining room to reservation,
shrinking over rounds and adapting to opponent reciprocity while enforcing
per-round, cumulative, stall-protection, and reservation-bound guards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

from negotiation_modules.common.models import (
    Direction,
    IssueConfig,
    IssueValue,
    NegotiationHistory,
    Offer,
)
from negotiation_modules.common.validation import (
    ValidationError,
    from_numeric_position,
    is_numeric,
    is_within_reservation,
    normalize_weights,
    to_numeric_position,
    validate_history,
    validate_issues,
    validate_offer,
)


@dataclass(frozen=True)
class ConcessionConfig:
    """Strategy parameters for ``allocate_concession``.

    All tunable constants live here so no magic numbers are scattered in logic.

    Attributes:
        base_rate: Base fraction of remaining room to concede in round 1.
        decay_rate: Controls how quickly concessions shrink over rounds via
            ``base_rate / (1.0 + decay_rate * max(0, round_number - 1))``.
        reciprocity_factor: Boost applied when the opponent conceded toward us
            on their latest turn.
        no_move_reciprocity_scale: Multiplier applied when the opponent made
            zero or negative concession on their latest turn.
        max_per_round_concession_ratio: Maximum fraction of an issue's total
            ``|target - reservation|`` span that may be conceded in one round.
        max_cumulative_concession_ratio: Maximum fraction of an issue's total
            ``|target - reservation|`` span that may be conceded cumulatively
            from ``target`` (capped at ``1.0`` so reservation is never crossed).
        max_stalled_concessions: Number of consecutive concessions allowed on an
            issue while the opponent makes zero progress on that issue.
    """

    base_rate: float = 0.25
    decay_rate: float = 0.20
    reciprocity_factor: float = 0.50
    no_move_reciprocity_scale: float = 0.25
    max_per_round_concession_ratio: float = 0.35
    max_cumulative_concession_ratio: float = 0.95
    max_stalled_concessions: int = 1


@dataclass(frozen=True)
class IssueConcession:
    """Concession allocation result for a single issue."""

    issue_name: str
    current_value: IssueValue
    proposed_value: IssueValue
    concession_amount: float
    remaining_room: float
    gap_to_target: float
    my_previous_concession: float
    opponent_recent_concession: float
    was_capped: bool
    reason: str


@dataclass(frozen=True)
class ConcessionResult:
    """Complete output of ``allocate_concession``."""

    allocations: Dict[str, IssueConcession]
    allocation_rule: str
    round_number: int
    summary: str


def _validate_config(config: ConcessionConfig) -> None:
    if not isinstance(config, ConcessionConfig):
        raise ValidationError(f"Expected ConcessionConfig, got {type(config).__name__}.")
    for name, val, lo, hi in (
        ("base_rate", config.base_rate, 0.0, 1.0),
        ("decay_rate", config.decay_rate, 0.0, 100.0),
        ("reciprocity_factor", config.reciprocity_factor, 0.0, 5.0),
        ("no_move_reciprocity_scale", config.no_move_reciprocity_scale, 0.0, 1.0),
        ("max_per_round_concession_ratio", config.max_per_round_concession_ratio, 0.0, 1.0),
        ("max_cumulative_concession_ratio", config.max_cumulative_concession_ratio, 0.0, 1.0),
    ):
        if not is_numeric(val) or not (lo <= float(val) <= hi):
            raise ValidationError(
                f"ConcessionConfig.{name} must be in [{lo}, {hi}], got {val!r}."
            )
    if isinstance(config.max_stalled_concessions, bool) or not isinstance(
        config.max_stalled_concessions, int
    ) or config.max_stalled_concessions < 0:
        raise ValidationError(
            "ConcessionConfig.max_stalled_concessions must be a non-negative integer."
        )


def _concession_sign(direction: Direction) -> float:
    """Return +1 if conceding increases numeric position, -1 if it decreases it."""
    return -1.0 if direction == Direction.HIGHER_IS_BETTER else 1.0


def _count_my_recent_concessions_without_opponent_move(
    issue: IssueConfig,
    my_offers: Sequence[Offer],
    opp_offers: Sequence[Offer],
) -> tuple[float, float, int]:
    """Compute my previous concession, opponent's latest concession, and stall count."""
    sign = _concession_sign(issue.direction)

    my_prev_total = 0.0
    if len(my_offers) >= 2:
        first_pos = to_numeric_position(issue, my_offers[0].values[issue.name])
        last_pos = to_numeric_position(issue, my_offers[-1].values[issue.name])
        my_prev_total = max(0.0, (last_pos - first_pos) * sign)

    opp_recent = 0.0
    if len(opp_offers) >= 2:
        prev_opp_val = opp_offers[-2].values.get(issue.name)
        curr_opp_val = opp_offers[-1].values.get(issue.name)
        if prev_opp_val is not None and curr_opp_val is not None:
            prev_p = to_numeric_position(issue, prev_opp_val)
            curr_p = to_numeric_position(issue, curr_opp_val)
            # Opponent moving toward us is the opposite of our concession sign
            opp_recent = (curr_p - prev_p) * (-sign)

    # Count how many of my latest moves conceded while opponent stood still
    stalled_moves = 0
    if len(my_offers) >= 2 and len(opp_offers) >= 2:
        if opp_recent <= 1e-9:
            # Walk backward through my offers to see if I already conceded recently
            for idx in range(len(my_offers) - 1, 0, -1):
                p_curr = to_numeric_position(issue, my_offers[idx].values[issue.name])
                p_prev = to_numeric_position(issue, my_offers[idx - 1].values[issue.name])
                if (p_curr - p_prev) * sign > 1e-9:
                    stalled_moves += 1
                else:
                    break

    return my_prev_total, opp_recent, stalled_moves


def allocate_concession(
    issues: Sequence[IssueConfig],
    my_current_offer: Offer,
    opponent_offer: Offer,
    history: Optional[NegotiationHistory] = None,
    config: Optional[ConcessionConfig] = None,
) -> ConcessionResult:
    """Allocate per-issue concessions for the next counteroffer.

    Args:
        issues: Sequence of ``IssueConfig`` definitions with valid bounds.
        my_current_offer: My latest offer (baseline for the next move).
        opponent_offer: Opponent's latest offer.
        history: Ordered negotiation history from both sides.
        config: Strategy configuration; defaults to ``ConcessionConfig()``.

    Returns:
        ``ConcessionResult`` with per-issue proposed values, amounts, and reasons.
    """
    cfg = config if config is not None else ConcessionConfig()
    _validate_config(cfg)

    issue_map = validate_issues(issues, allow_missing_bounds=False)
    validate_offer(my_current_offer, issue_map, require_all_issues=True)
    validate_offer(opponent_offer, issue_map, require_all_issues=True)
    clean_history = validate_history(history, issue_map)

    for name, val in my_current_offer.values.items():
        if not is_within_reservation(issue_map[name], val):
            raise ValidationError(
                f"my_current_offer issue '{name}' ({val!r}) is already beyond reservation "
                f"({issue_map[name].reservation!r})."
            )

    weights, used_explicit_weights = normalize_weights(issues)
    if used_explicit_weights and len(issues) > 1:
        raw_inv = {name: max(0.05, 1.0 - w) for name, w in weights.items()}
        mean_inv = sum(raw_inv.values()) / len(raw_inv)
        issue_multipliers = {name: v / mean_inv for name, v in raw_inv.items()}
        allocation_rule = "inverse_weight (concede more on lower-weight issues)"
    else:
        issue_multipliers = {issue.name: 1.0 for issue in issues}
        allocation_rule = "proportional (equal weights; proportional to remaining room)"

    round_number = max(my_current_offer.round_number, opponent_offer.round_number) + 1
    round_decay = cfg.base_rate / (1.0 + cfg.decay_rate * max(0, round_number - 1))

    my_offers = clean_history.offers_by(my_current_offer.proposer)
    if not my_offers or my_offers[-1] != my_current_offer:
        my_offers = [*my_offers, my_current_offer]

    opp_offers = clean_history.offers_by(opponent_offer.proposer)
    if not opp_offers or opp_offers[-1] != opponent_offer:
        opp_offers = [*opp_offers, opponent_offer]

    allocations: Dict[str, IssueConcession] = {}

    for issue in issues:
        name = issue.name
        sign = _concession_sign(issue.direction)
        curr_val = my_current_offer.values[name]
        opp_val = opponent_offer.values[name]

        curr_pos = to_numeric_position(issue, curr_val)
        opp_pos = to_numeric_position(issue, opp_val)
        target_pos = to_numeric_position(issue, issue.target)  # type: ignore[arg-type]
        res_pos = to_numeric_position(issue, issue.reservation)  # type: ignore[arg-type]

        total_span = abs(res_pos - target_pos)
        gap_to_target = abs(curr_pos - target_pos)
        remaining_room = max(0.0, (res_pos - curr_pos) * sign)

        my_prev_concession, opp_recent_concession, stalled_moves = (
            _count_my_recent_concessions_without_opponent_move(
                issue, my_offers, opp_offers
            )
        )
        effective_prev_concession = max(my_prev_concession, gap_to_target)

        # If opponent already meets or beats our current offer on this issue, hold.
        if (opp_pos - curr_pos) * (-sign) >= -1e-9:
            allocations[name] = IssueConcession(
                issue_name=name,
                current_value=curr_val,
                proposed_value=curr_val,
                concession_amount=0.0,
                remaining_room=remaining_room,
                gap_to_target=gap_to_target,
                my_previous_concession=effective_prev_concession,
                opponent_recent_concession=opp_recent_concession,
                was_capped=False,
                reason="Opponent offer already meets or beats current position; holding.",
            )
            continue

        if remaining_room <= 1e-9 or total_span <= 1e-9:
            allocations[name] = IssueConcession(
                issue_name=name,
                current_value=curr_val,
                proposed_value=curr_val,
                concession_amount=0.0,
                remaining_room=0.0,
                gap_to_target=gap_to_target,
                my_previous_concession=effective_prev_concession,
                opponent_recent_concession=opp_recent_concession,
                was_capped=True,
                reason="At reservation limit; no remaining concession room.",
            )
            continue

        # Guard: avoid conceding repeatedly while opponent stands still on this issue
        if len(opp_offers) >= 2 and stalled_moves >= cfg.max_stalled_concessions and opp_recent_concession <= 1e-9:
            allocations[name] = IssueConcession(
                issue_name=name,
                current_value=curr_val,
                proposed_value=curr_val,
                concession_amount=0.0,
                remaining_room=remaining_room,
                gap_to_target=gap_to_target,
                my_previous_concession=effective_prev_concession,
                opponent_recent_concession=opp_recent_concession,
                was_capped=True,
                reason="Opponent stood still after prior concession; holding position.",
            )
            continue

        # Reciprocity multiplier
        if len(opp_offers) < 2:
            reciprocity_mult = 1.0
        elif opp_recent_concession > 1e-9:
            opp_ratio = min(1.0, opp_recent_concession / total_span)
            reciprocity_mult = 1.0 + cfg.reciprocity_factor * opp_ratio
        else:
            reciprocity_mult = cfg.no_move_reciprocity_scale

        raw_delta = (
            remaining_room
            * round_decay
            * reciprocity_mult
            * issue_multipliers[name]
        )

        # Do not concede past the opponent's current offer
        dist_to_opp = abs(opp_pos - curr_pos)
        delta = min(raw_delta, dist_to_opp)
        was_capped = delta < raw_delta - 1e-9
        cap_reasons = []

        # Per-round cap
        per_round_cap = cfg.max_per_round_concession_ratio * total_span
        if delta > per_round_cap + 1e-9:
            delta = per_round_cap
            was_capped = True
            cap_reasons.append("per-round cap")

        # Cumulative cap from target
        max_cum_from_target = cfg.max_cumulative_concession_ratio * total_span
        allowed_from_target = max(0.0, max_cum_from_target - gap_to_target)
        if delta > allowed_from_target + 1e-9:
            delta = allowed_from_target
            was_capped = True
            cap_reasons.append("cumulative cap")

        # Hard reservation guard
        if delta > remaining_room:
            delta = remaining_room
            was_capped = True
            cap_reasons.append("reservation limit")

        new_pos = curr_pos + sign * delta
        proposed_val = from_numeric_position(issue, new_pos)

        # Ensure rounding/discretization never crosses reservation or moves backward
        if not is_within_reservation(issue, proposed_val):
            proposed_val = issue.reservation  # type: ignore[assignment]
            was_capped = True
            cap_reasons.append("reservation clamp")

        final_pos = to_numeric_position(issue, proposed_val)
        actual_delta = max(0.0, (final_pos - curr_pos) * sign)

        # For categorical or large-min_step issues, if raw delta was positive but
        # rounded to 0, allow a 1-step move when within all caps & reservation.
        if actual_delta <= 1e-9 and delta > 1e-9:
            step = 1.0 if issue.is_categorical else float(issue.min_step or 0.0)
            if step > 0 and step <= per_round_cap + 1e-9 and step <= allowed_from_target + 1e-9 and step <= remaining_room + 1e-9 and step <= dist_to_opp + 1e-9:
                stepped_val = from_numeric_position(issue, curr_pos + sign * step)
                if is_within_reservation(issue, stepped_val):
                    proposed_val = stepped_val
                    final_pos = to_numeric_position(issue, proposed_val)
                    actual_delta = max(0.0, (final_pos - curr_pos) * sign)

        new_remaining = max(0.0, (res_pos - final_pos) * sign)
        if cap_reasons:
            reason = (
                f"Conceded {actual_delta:.4g} (capped by {', '.join(cap_reasons)}); "
                f"remaining room {new_remaining:.4g}."
            )
        elif actual_delta <= 1e-9:
            reason = f"Holding at {curr_val!r}; remaining room {new_remaining:.4g}."
        else:
            reason = (
                f"Conceded {actual_delta:.4g} (decay={round_decay:.3f}, "
                f"reciprocity={reciprocity_mult:.2f}); remaining room {new_remaining:.4g}."
            )

        allocations[name] = IssueConcession(
            issue_name=name,
            current_value=curr_val,
            proposed_value=proposed_val,
            concession_amount=actual_delta,
            remaining_room=new_remaining,
            gap_to_target=gap_to_target,
            my_previous_concession=effective_prev_concession,
            opponent_recent_concession=opp_recent_concession,
            was_capped=was_capped,
            reason=reason,
        )

    total_conceded = sum(a.concession_amount for a in allocations.values())
    summary = (
        f"Round {round_number}: {allocation_rule}; "
        f"total concession={total_conceded:.4g} across {len(allocations)} issue(s)."
    )
    return ConcessionResult(
        allocations=allocations,
        allocation_rule=allocation_rule,
        round_number=round_number,
        summary=summary,
    )
