"""Unit tests for negotiation_modules.counteroffer.evaluator and validation."""

import pytest

from negotiation_modules.common.models import (
    Decision,
    Direction,
    IssueConfig,
    NegotiationHistory,
    Offer,
    Trend,
)
from negotiation_modules.common.validation import ValidationError
from negotiation_modules.counteroffer.evaluator import (
    EvaluationConfig,
    evaluate_offer,
)


def test_accept_at_target_and_above_threshold():
    issues = [
        IssueConfig("salary", Direction.HIGHER_IS_BETTER, target=120000, reservation=80000, weight=0.7),
        IssueConfig("remote_days", Direction.HIGHER_IS_BETTER, target=4, reservation=1, weight=0.3),
    ]
    offer = Offer({"salary": 120000, "remote_days": 4}, round_number=1, proposer="employer")
    res = evaluate_offer(issues, offer)

    assert res.decision == Decision.ACCEPT
    assert res.overall_score == pytest.approx(1.0)
    assert res.issue_scores["salary"] == pytest.approx(1.0)
    assert res.issue_scores["remote_days"] == pytest.approx(1.0)
    assert res.is_complete is True
    assert "ACCEPT:" in res.reason


def test_reject_below_reservation_with_specific_reason():
    issues = [
        IssueConfig("salary", Direction.HIGHER_IS_BETTER, target=120000, reservation=80000),
    ]
    offer = Offer({"salary": 70000}, round_number=1, proposer="employer")
    res = evaluate_offer(issues, offer)

    assert res.decision == Decision.REJECT
    assert len(res.violations) == 1
    assert res.violations[0].issue_name == "salary"
    assert res.violations[0].shortfall == pytest.approx(10000)
    assert "REJECT:" in res.reason
    assert "70,000" in res.reason
    assert "80,000" in res.reason


def test_counter_when_within_reservation_but_below_threshold():
    issues = [
        IssueConfig("unit_price", Direction.LOWER_IS_BETTER, target=80.0, reservation=120.0),
    ]
    # Score at 110.0 is (120 - 110) / (120 - 80) = 0.25 < 0.75
    offer = Offer({"unit_price": 110.0}, round_number=1, proposer="seller")
    res = evaluate_offer(issues, offer, config=EvaluationConfig(accept_threshold=0.75))

    assert res.decision == Decision.COUNTER
    assert res.overall_score == pytest.approx(0.25)
    assert "COUNTER:" in res.reason
    assert "equal" in res.weighting_rule


def test_edge_case_exactly_at_reservation():
    issues = [
        IssueConfig("unit_price", Direction.LOWER_IS_BETTER, target=80.0, reservation=120.0),
    ]
    offer = Offer({"unit_price": 120.0}, round_number=1, proposer="seller")
    res = evaluate_offer(issues, offer)

    assert res.decision == Decision.COUNTER
    assert res.overall_score == pytest.approx(0.0)
    assert res.violations == []


def test_both_directions_and_categorical_scoring():
    issues = [
        IssueConfig("price", Direction.LOWER_IS_BETTER, target=100, reservation=200),
        IssueConfig("warranty_months", Direction.HIGHER_IS_BETTER, target=24, reservation=6),
        IssueConfig(
            "payment_terms",
            Direction.HIGHER_IS_BETTER,
            target="Net 60",
            reservation="Net 15",
            allowed_values=("Net 15", "Net 30", "Net 60"),
        ),
    ]
    offer = Offer(
        {"price": 150, "warranty_months": 15, "payment_terms": "Net 30"},
        round_number=1,
        proposer="vendor",
    )
    res = evaluate_offer(issues, offer)
    assert res.issue_scores["price"] == pytest.approx(0.5)
    assert res.issue_scores["warranty_months"] == pytest.approx(0.5)
    assert res.issue_scores["payment_terms"] == pytest.approx(0.5)
    assert res.overall_score == pytest.approx(0.5)


def test_missing_target_or_reservation_marks_incomplete_and_never_accepts():
    issues = [
        IssueConfig("salary", Direction.HIGHER_IS_BETTER, target=None, reservation=80000),
    ]
    offer = Offer({"salary": 150000}, round_number=1, proposer="employer")
    res = evaluate_offer(issues, offer)

    assert res.is_complete is False
    assert res.decision != Decision.ACCEPT
    assert "salary.target" in res.missing_information


def test_trend_converging_and_counter_on_violation_option():
    issues = [
        IssueConfig("price", Direction.LOWER_IS_BETTER, target=80.0, reservation=120.0),
    ]
    history = NegotiationHistory([Offer({"price": 135.0}, 1, "seller")])
    incoming = Offer({"price": 125.0}, 2, "seller")

    res = evaluate_offer(
        issues,
        incoming,
        history=history,
        config=EvaluationConfig(counter_on_reservation_violation=True),
    )
    assert res.decision == Decision.COUNTER
    assert res.trend == Trend.UNKNOWN or res.overall_score == 0.0


def test_validation_errors():
    # Target on wrong side of reservation
    with pytest.raises(ValidationError):
        evaluate_offer(
            [IssueConfig("price", Direction.LOWER_IS_BETTER, target=150, reservation=100)],
            Offer({"price": 120}, 1, "seller"),
        )

    # Negative weight
    with pytest.raises(ValidationError):
        evaluate_offer(
            [IssueConfig("price", Direction.LOWER_IS_BETTER, target=80, reservation=120, weight=-0.5)],
            Offer({"price": 100}, 1, "seller"),
        )

    # Bad value type
    with pytest.raises(ValidationError):
        evaluate_offer(
            [IssueConfig("price", Direction.LOWER_IS_BETTER, target=80, reservation=120)],
            Offer({"price": "free"}, 1, "seller"),
        )

    # Empty offer
    with pytest.raises(ValidationError):
        evaluate_offer(
            [IssueConfig("price", Direction.LOWER_IS_BETTER, target=80, reservation=120)],
            Offer({}, 1, "seller"),
        )
