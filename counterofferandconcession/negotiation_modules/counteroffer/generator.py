"""Deterministic multi-issue counteroffer generator.

Builds a validated counteroffer from a ``ConcessionResult``, analyzes the
opponent's latest offer and historical trend, and prevents repeating an
identical earlier proposal when valid adjustment room remains.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from negotiation_modules.common.models import (
    Direction,
    IssueConfig,
    IssueValue,
    NegotiationHistory,
    Offer,
    Trend,
)
from negotiation_modules.common.validation import (
    ValidationError,
    from_numeric_position,
    is_within_reservation,
    normalize_weights,
    round_to_step,
    to_numeric_position,
    validate_history,
    validate_issues,
    validate_offer,
)
from negotiation_modules.concession.allocator import ConcessionResult


@dataclass(frozen=True)
class OpponentIssueAnalysis:
    """Per-issue comparison of the opponent's latest offer against my bounds."""

    issue_name: str
    opponent_value: IssueValue
    distance_from_target: float
    distance_from_reservation: float
    within_reservation: bool


@dataclass(frozen=True)
class CounterofferResult:
    """Output of ``generate_counteroffer``."""

    offer: Offer
    rationale: str
    is_repeat_adjusted: bool
    holding_firm: bool
    opponent_analysis: Dict[str, OpponentIssueAnalysis]
    opponent_trend: Trend


def _concession_sign(direction: Direction) -> float:
    return -1.0 if direction == Direction.HIGHER_IS_BETTER else 1.0


def _analyze_opponent_offer(
    issues: Sequence[IssueConfig],
    opponent_offer: Offer,
) -> Dict[str, OpponentIssueAnalysis]:
    analysis: Dict[str, OpponentIssueAnalysis] = {}
    for issue in issues:
        opp_val = opponent_offer.values[issue.name]
        opp_pos = to_numeric_position(issue, opp_val)
        target_pos = to_numeric_position(issue, issue.target)  # type: ignore[arg-type]
        res_pos = to_numeric_position(issue, issue.reservation)  # type: ignore[arg-type]

        sign = _concession_sign(issue.direction)
        # Positive distance_from_target means opponent is worse than my target
        dist_target = max(0.0, (opp_pos - target_pos) * sign)
        # Signed distance from reservation: >= 0 means within my reservation
        dist_res = (res_pos - opp_pos) * sign
        analysis[issue.name] = OpponentIssueAnalysis(
            issue_name=issue.name,
            opponent_value=opp_val,
            distance_from_target=dist_target,
            distance_from_reservation=dist_res,
            within_reservation=is_within_reservation(issue, opp_val),
        )
    return analysis


def _compute_opponent_trend(
    issues: Sequence[IssueConfig],
    opp_offers: Sequence[Offer],
) -> Trend:
    if len(opp_offers) < 2:
        return Trend.UNKNOWN

    prev_offer = opp_offers[-2]
    curr_offer = opp_offers[-1]
    weights, _ = normalize_weights(issues)

    net_progress = 0.0
    for issue in issues:
        if issue.name not in prev_offer.values or issue.name not in curr_offer.values:
            continue
        prev_pos = to_numeric_position(issue, prev_offer.values[issue.name])
        curr_pos = to_numeric_position(issue, curr_offer.values[issue.name])
        target_pos = to_numeric_position(issue, issue.target)  # type: ignore[arg-type]
        res_pos = to_numeric_position(issue, issue.reservation)  # type: ignore[arg-type]
        span = max(1e-9, abs(res_pos - target_pos))
        sign = _concession_sign(issue.direction)
        # Moving toward my target = opposite of my concession sign
        delta_toward_me = (curr_pos - prev_pos) * (-sign)
        net_progress += weights[issue.name] * (delta_toward_me / span)

    if net_progress > 1e-4:
        return Trend.CONVERGING
    if net_progress < -1e-4:
        return Trend.REGRESSING
    return Trend.STALLING


def _clamp_and_round(issue: IssueConfig, value: IssueValue) -> IssueValue:
    """Ensure ``value`` is valid, rounded to ``min_step``, and within bounds."""
    pos = to_numeric_position(issue, value)
    target_pos = to_numeric_position(issue, issue.target)  # type: ignore[arg-type]
    res_pos = to_numeric_position(issue, issue.reservation)  # type: ignore[arg-type]

    low, high = min(target_pos, res_pos), max(target_pos, res_pos)
    clamped_pos = max(low, min(high, pos))

    if issue.is_categorical:
        return from_numeric_position(issue, clamped_pos)

    if issue.min_step is not None:
        stepped = round_to_step(clamped_pos, issue.min_step)
        # If rounding crossed reservation, step back inside [low, high]
        if stepped < low - 1e-9:
            stepped = round_to_step(low + issue.min_step, issue.min_step)
        elif stepped > high + 1e-9:
            stepped = round_to_step(high - issue.min_step, issue.min_step)
        stepped = max(low, min(high, stepped))
        return from_numeric_position(issue, stepped)

    return from_numeric_position(issue, clamped_pos)


def _smallest_valid_step(issue: IssueConfig) -> float:
    if issue.is_categorical:
        return 1.0
    if issue.min_step is not None:
        return float(issue.min_step)
    target_pos = to_numeric_position(issue, issue.target)  # type: ignore[arg-type]
    res_pos = to_numeric_position(issue, issue.reservation)  # type: ignore[arg-type]
    span = abs(res_pos - target_pos)
    return max(1e-6, round(span * 0.01, 6))


def generate_counteroffer(
    issues: Sequence[IssueConfig],
    opponent_offer: Offer,
    history: Optional[NegotiationHistory],
    concession_result: ConcessionResult,
    *,
    proposer: str = "agent",
) -> CounterofferResult:
    """Build a validated counteroffer from ``concession_result``.

    Args:
        issues: Sequence of ``IssueConfig`` definitions.
        opponent_offer: Opponent's latest offer.
        history: Ordered negotiation history (may be None or empty).
        concession_result: Output from ``allocate_concession``.
        proposer: Identifier for the generated counteroffer's proposer.

    Returns:
        ``CounterofferResult`` containing the validated ``Offer``, rationale,
        repeat-adjustment / holding-firm flags, and opponent analysis.
    """
    if not isinstance(concession_result, ConcessionResult):
        raise ValidationError(
            f"Expected ConcessionResult, got {type(concession_result).__name__}."
        )
    if not isinstance(proposer, str) or not proposer.strip():
        raise ValidationError("proposer must be a non-empty string.")

    issue_map = validate_issues(issues, allow_missing_bounds=False)
    validate_offer(opponent_offer, issue_map, require_all_issues=True)
    clean_history = validate_history(history, issue_map)

    # Check that concession_result covers all configured issues
    missing_alloc = [i.name for i in issues if i.name not in concession_result.allocations]
    if missing_alloc:
        raise ValidationError(
            f"concession_result is missing allocation(s) for: {', '.join(missing_alloc)}."
        )

    candidate_values: Dict[str, IssueValue] = {}
    for issue in issues:
        raw_val = concession_result.allocations[issue.name].proposed_value
        candidate_values[issue.name] = _clamp_and_round(issue, raw_val)

    # Check if candidate_values repeats an identical earlier proposal by proposer
    my_past_offers = clean_history.offers_by(proposer)
    past_value_sets = [o.values for o in my_past_offers]

    is_repeat_adjusted = False
    holding_firm = False
    repeat_note = ""

    if candidate_values in past_value_sets:
        # Try smallest valid step on the issue with lowest weight & remaining room
        weights, _ = normalize_weights(issues)
        ordered_issues = sorted(issues, key=lambda i: (weights[i.name], i.name))

        adjusted = False
        for issue in ordered_issues:
            sign = _concession_sign(issue.direction)
            curr_pos = to_numeric_position(issue, candidate_values[issue.name])
            opp_pos = to_numeric_position(issue, opponent_offer.values[issue.name])
            res_pos = to_numeric_position(issue, issue.reservation)  # type: ignore[arg-type]

            step = _smallest_valid_step(issue)
            next_pos = curr_pos + sign * step
            # Must not cross reservation or overshoot opponent's offer
            if (res_pos - next_pos) * sign < -1e-9:
                continue
            if (opp_pos - curr_pos) * sign > 1e-9 and (opp_pos - next_pos) * sign < -1e-9:
                continue

            next_val = _clamp_and_round(issue, from_numeric_position(issue, next_pos))
            if next_val != candidate_values[issue.name] and is_within_reservation(issue, next_val):
                trial = dict(candidate_values)
                trial[issue.name] = next_val
                if trial not in past_value_sets:
                    candidate_values = trial
                    adjusted = True
                    is_repeat_adjusted = True
                    repeat_note = (
                        f"Adjusted '{issue.name}' by minimal step to {next_val!r} "
                        f"to avoid repeating an identical earlier offer."
                    )
                    break

        if not adjusted:
            holding_firm = True
            repeat_note = (
                "Holding firm: no valid adjustment available without crossing "
                "reservation or opponent's position."
            )

    opp_offers = clean_history.offers_by(opponent_offer.proposer)
    if not opp_offers or opp_offers[-1] != opponent_offer:
        opp_offers = [*opp_offers, opponent_offer]

    opponent_analysis = _analyze_opponent_offer(issues, opponent_offer)
    opponent_trend = _compute_opponent_trend(issues, opp_offers)

    next_round = max(
        concession_result.round_number,
        opponent_offer.round_number + 1,
    )
    offer = Offer(
        values=candidate_values,
        round_number=next_round,
        proposer=proposer,
    )
    validate_offer(offer, issue_map, require_all_issues=True)

    parts: List[str] = [
        f"Round {next_round} counteroffer ({opponent_trend.value} opponent trend).",
        f"Rule: {concession_result.allocation_rule}.",
    ]
    if repeat_note:
        parts.append(repeat_note)
    else:
        moved = [
            f"{name}={val!r}"
            for name, val in candidate_values.items()
            if concession_result.allocations[name].concession_amount > 0
        ]
        if moved:
            parts.append(f"Conceded on: {', '.join(moved)}.")
        else:
            parts.append("Maintained current position across all issues.")

    return CounterofferResult(
        offer=offer,
        rationale=" ".join(parts),
        is_repeat_adjusted=is_repeat_adjusted,
        holding_firm=holding_firm,
        opponent_analysis=opponent_analysis,
        opponent_trend=opponent_trend,
    )
