"""Deterministic multi-issue counteroffer evaluator.

Validates completeness, checks reservation bounds, scores each issue on
[0.0, 1.0], inspects historical opponent trend, and returns ACCEPT, COUNTER,
or REJECT with a specific human-readable reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from negotiation_modules.common.models import (
    Decision,
    Direction,
    IssueConfig,
    IssueValue,
    NegotiationHistory,
    Offer,
    Trend,
)
from negotiation_modules.common.validation import (
    ValidationError,
    is_numeric,
    is_within_reservation,
    normalize_weights,
    to_numeric_position,
    validate_history,
    validate_issues,
    validate_offer,
)


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration parameters for ``evaluate_offer``.

    Attributes:
        accept_threshold: Minimum weighted score in ``[0.0, 1.0]`` required to
            ``ACCEPT`` an offer when all reservation bounds are satisfied.
        counter_on_reservation_violation: If ``False`` (default), any issue
            worse than its reservation triggers ``REJECT``. If ``True``,
            returns ``COUNTER`` instead of ``REJECT`` (still never ``ACCEPT``).
    """

    accept_threshold: float = 0.75
    counter_on_reservation_violation: bool = False


@dataclass(frozen=True)
class ReservationViolation:
    """Details of a single issue violating its reservation limit."""

    issue_name: str
    offered_value: IssueValue
    reservation_value: IssueValue
    shortfall: float


@dataclass(frozen=True)
class EvaluationResult:
    """Complete output of ``evaluate_offer``."""

    decision: Decision
    overall_score: float
    issue_scores: Dict[str, float]
    violations: List[ReservationViolation] = field(default_factory=list)
    trend: Trend = Trend.UNKNOWN
    reason: str = ""
    is_complete: bool = True
    missing_information: List[str] = field(default_factory=list)
    weighting_rule: str = ""


def _validate_eval_config(config: EvaluationConfig) -> None:
    if not isinstance(config, EvaluationConfig):
        raise ValidationError(
            f"Expected EvaluationConfig, got {type(config).__name__}."
        )
    if not is_numeric(config.accept_threshold) or not (0.0 <= float(config.accept_threshold) <= 1.0):
        raise ValidationError(
            f"EvaluationConfig.accept_threshold must be in [0.0, 1.0], got {config.accept_threshold!r}."
        )
    if not isinstance(config.counter_on_reservation_violation, bool):
        raise ValidationError(
            "EvaluationConfig.counter_on_reservation_violation must be a bool."
        )


def _format_val(val: IssueValue) -> str:
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:,.0f}" if val.is_integer() else f"{val:,.2f}"
    return str(val)


def _score_issue(issue: IssueConfig, value: IssueValue) -> float:
    """Score an issue value on [0.0, 1.0]: 0 at reservation, 1 at target."""
    val_pos = to_numeric_position(issue, value)
    target_pos = to_numeric_position(issue, issue.target)  # type: ignore[arg-type]
    res_pos = to_numeric_position(issue, issue.reservation)  # type: ignore[arg-type]

    if abs(target_pos - res_pos) <= 1e-9:
        if issue.direction == Direction.HIGHER_IS_BETTER:
            return 1.0 if val_pos >= res_pos - 1e-9 else 0.0
        return 1.0 if val_pos <= res_pos + 1e-9 else 0.0

    if issue.direction == Direction.HIGHER_IS_BETTER:
        raw = (val_pos - res_pos) / (target_pos - res_pos)
    else:
        raw = (res_pos - val_pos) / (res_pos - target_pos)

    return max(0.0, min(1.0, raw))


def _compute_trend(
    issues: Sequence[IssueConfig],
    opp_offers: Sequence[Offer],
    weights: Dict[str, float],
) -> Trend:
    if len(opp_offers) < 2:
        return Trend.UNKNOWN

    prev_offer = opp_offers[-2]
    curr_offer = opp_offers[-1]
    net_delta = 0.0

    for issue in issues:
        if issue.name not in prev_offer.values or issue.name not in curr_offer.values:
            continue
        prev_score = _score_issue(issue, prev_offer.values[issue.name])
        curr_score = _score_issue(issue, curr_offer.values[issue.name])
        net_delta += weights[issue.name] * (curr_score - prev_score)

    if net_delta > 1e-4:
        return Trend.CONVERGING
    if net_delta < -1e-4:
        return Trend.REGRESSING
    return Trend.STALLING


def evaluate_offer(
    issues: Sequence[IssueConfig],
    incoming_offer: Offer,
    history: Optional[NegotiationHistory] = None,
    config: Optional[EvaluationConfig] = None,
) -> EvaluationResult:
    """Evaluate an incoming offer and decide ACCEPT, COUNTER, or REJECT.

    Args:
        issues: Sequence of ``IssueConfig`` definitions.
        incoming_offer: The offer received from the opponent.
        history: Ordered negotiation history (optional).
        config: Evaluation parameters; defaults to ``EvaluationConfig()``.

    Returns:
        ``EvaluationResult`` with decision, scores, violations, trend,
        completeness status, and specific explanation.
    """
    cfg = config if config is not None else EvaluationConfig()
    _validate_eval_config(cfg)

    # Step 1: Validate structure while allowing missing target/reservation to be
    # reported as incomplete rather than raising.
    issue_map = validate_issues(issues, allow_missing_bounds=True)
    validate_offer(incoming_offer, issue_map, require_all_issues=False)
    clean_history = validate_history(history, issue_map)

    missing_info: List[str] = []
    for issue in issues:
        if issue.target is None:
            missing_info.append(f"{issue.name}.target")
        if issue.reservation is None:
            missing_info.append(f"{issue.name}.reservation")
        if issue.name not in incoming_offer.values:
            missing_info.append(f"offer.{issue.name}")

    if missing_info:
        return EvaluationResult(
            decision=Decision.REJECT,
            overall_score=0.0,
            issue_scores={},
            violations=[],
            trend=Trend.UNKNOWN,
            reason=f"INCOMPLETE: missing {', '.join(missing_info)}; cannot ACCEPT.",
            is_complete=False,
            missing_information=missing_info,
            weighting_rule="not computed (incomplete input)",
        )

    # Step 2: Check reservation violations
    violations: List[ReservationViolation] = []
    for issue in issues:
        val = incoming_offer.values[issue.name]
        if not is_within_reservation(issue, val):
            val_pos = to_numeric_position(issue, val)
            res_pos = to_numeric_position(issue, issue.reservation)  # type: ignore[arg-type]
            shortfall = abs(res_pos - val_pos)
            violations.append(
                ReservationViolation(
                    issue_name=issue.name,
                    offered_value=val,
                    reservation_value=issue.reservation,  # type: ignore[arg-type]
                    shortfall=shortfall,
                )
            )

    # Step 3: Score each issue on [0, 1] and combine with weights
    weights, used_explicit_weights = normalize_weights(issues)
    weighting_rule = (
        "weighted (explicit weights normalized)"
        if used_explicit_weights
        else "equal (no weights provided)"
    )

    issue_scores: Dict[str, float] = {
        issue.name: _score_issue(issue, incoming_offer.values[issue.name])
        for issue in issues
    }
    overall_score = round(
        sum(weights[name] * score for name, score in issue_scores.items()), 6
    )

    # Step 4: Inspect opponent trend over history
    opp_offers = clean_history.offers_by(incoming_offer.proposer)
    if not opp_offers or opp_offers[-1] != incoming_offer:
        opp_offers = [*opp_offers, incoming_offer]
    trend = _compute_trend(issues, opp_offers, weights)

    # Step 5: Decide
    if violations:
        details = "; ".join(
            f"{v.issue_name} {_format_val(v.offered_value)} is "
            f"{'below' if issue_map[v.issue_name].direction == Direction.HIGHER_IS_BETTER else 'above'} "
            f"reservation {_format_val(v.reservation_value)} (by {_format_val(v.shortfall)})"
            for v in violations
        )
        decision = (
            Decision.COUNTER
            if cfg.counter_on_reservation_violation
            else Decision.REJECT
        )
        return EvaluationResult(
            decision=decision,
            overall_score=overall_score,
            issue_scores=issue_scores,
            violations=violations,
            trend=trend,
            reason=f"{decision.value}: {details}.",
            is_complete=True,
            missing_information=[],
            weighting_rule=weighting_rule,
        )

    if overall_score >= cfg.accept_threshold:
        return EvaluationResult(
            decision=Decision.ACCEPT,
            overall_score=overall_score,
            issue_scores=issue_scores,
            violations=[],
            trend=trend,
            reason=(
                f"ACCEPT: overall score {overall_score:.3f} >= threshold "
                f"{cfg.accept_threshold:.3f} with no reservation violations "
                f"({weighting_rule}; trend={trend.value})."
            ),
            is_complete=True,
            missing_information=[],
            weighting_rule=weighting_rule,
        )

    return EvaluationResult(
        decision=Decision.COUNTER,
        overall_score=overall_score,
        issue_scores=issue_scores,
        violations=[],
        trend=trend,
        reason=(
            f"COUNTER: all issues within reservation, but overall score "
            f"{overall_score:.3f} < threshold {cfg.accept_threshold:.3f} "
            f"({weighting_rule}; trend={trend.value})."
        ),
        is_complete=True,
        missing_information=[],
        weighting_rule=weighting_rule,
    )
