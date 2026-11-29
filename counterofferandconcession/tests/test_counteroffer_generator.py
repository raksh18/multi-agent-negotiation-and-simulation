"""Unit tests for negotiation_modules.counteroffer.generator."""

import pytest

from negotiation_modules.common.models import (
    Direction,
    IssueConfig,
    NegotiationHistory,
    Offer,
    Trend,
)
from negotiation_modules.common.validation import ValidationError
from negotiation_modules.concession.allocator import (
    ConcessionConfig,
    ConcessionResult,
    IssueConcession,
    allocate_concession,
)
from negotiation_modules.counteroffer.generator import generate_counteroffer


def _vendor_issues():
    return [
        IssueConfig("unit_price", Direction.LOWER_IS_BETTER, target=80.0, reservation=120.0, weight=0.6, min_step=1.0),
        IssueConfig("delivery_days", Direction.LOWER_IS_BETTER, target=5, reservation=20, weight=0.25, min_step=1),
        IssueConfig("payment_terms", Direction.HIGHER_IS_BETTER, target="Net 60", reservation="Net 15", weight=0.15, allowed_values=("Net 15", "Net 30", "Net 45", "Net 60")),
    ]


def _job_issues():
    return [
        IssueConfig("salary", Direction.HIGHER_IS_BETTER, target=120000.0, reservation=90000.0, weight=0.5, min_step=1000.0),
        IssueConfig("start_days", Direction.HIGHER_IS_BETTER, target=30, reservation=10, weight=0.15, min_step=5),
        IssueConfig("remote_days", Direction.HIGHER_IS_BETTER, target=4, reservation=1, weight=0.2, min_step=1),
        IssueConfig("bonus", Direction.HIGHER_IS_BETTER, target=15000.0, reservation=5000.0, weight=0.15, min_step=500.0),
    ]


def _budget_issues():
    return [
        IssueConfig("total_budget", Direction.HIGHER_IS_BETTER, target=250000.0, reservation=180000.0, weight=0.5, min_step=5000.0),
        IssueConfig("timeline_weeks", Direction.HIGHER_IS_BETTER, target=16, reservation=10, weight=0.3, min_step=1),
        IssueConfig("scope_items", Direction.LOWER_IS_BETTER, target=5, reservation=10, weight=0.2, min_step=1),
    ]


def test_generates_valid_offer_for_all_three_scenarios():
    # 1. Vendor pricing
    v_issues = _vendor_issues()
    v_my = Offer({"unit_price": 80.0, "delivery_days": 5, "payment_terms": "Net 60"}, 1, "buyer")
    v_opp = Offer({"unit_price": 115.0, "delivery_days": 18, "payment_terms": "Net 15"}, 1, "vendor")
    v_alloc = allocate_concession(v_issues, v_my, v_opp)
    v_res = generate_counteroffer(v_issues, v_opp, NegotiationHistory([v_my, v_opp]), v_alloc, proposer="buyer")
    assert 80.0 <= v_res.offer.values["unit_price"] <= 120.0
    assert v_res.offer.values["payment_terms"] in ("Net 15", "Net 30", "Net 45", "Net 60")

    # 2. Job offer
    j_issues = _job_issues()
    j_my = Offer({"salary": 120000.0, "start_days": 30, "remote_days": 4, "bonus": 15000.0}, 1, "candidate")
    j_opp = Offer({"salary": 95000.0, "start_days": 15, "remote_days": 2, "bonus": 8000.0}, 1, "employer")
    j_alloc = allocate_concession(j_issues, j_my, j_opp)
    j_res = generate_counteroffer(j_issues, j_opp, NegotiationHistory([j_my, j_opp]), j_alloc, proposer="candidate")
    assert j_res.offer.values["salary"] >= 90000.0
    assert j_res.offer.values["salary"] % 1000.0 == 0

    # 3. Project budget
    b_issues = _budget_issues()
    b_my = Offer({"total_budget": 250000.0, "timeline_weeks": 16, "scope_items": 5}, 1, "team")
    b_opp = Offer({"total_budget": 190000.0, "timeline_weeks": 11, "scope_items": 9}, 1, "sponsor")
    b_alloc = allocate_concession(b_issues, b_my, b_opp)
    b_res = generate_counteroffer(b_issues, b_opp, NegotiationHistory([b_my, b_opp]), b_alloc, proposer="team")
    assert b_res.offer.values["total_budget"] >= 180000.0
    assert b_res.offer.values["total_budget"] % 5000.0 == 0


def test_repeat_offer_is_adjusted_when_room_exists():
    issues = [
        IssueConfig("unit_price", Direction.LOWER_IS_BETTER, target=80.0, reservation=120.0, min_step=1.0),
    ]
    past = Offer({"unit_price": 90.0}, round_number=1, proposer="buyer")
    opp = Offer({"unit_price": 110.0}, round_number=1, proposer="seller")
    history = NegotiationHistory([past, opp])

    # Concession result proposes 90.0 again (same as past offer)
    concession = ConcessionResult(
        allocations={
            "unit_price": IssueConcession(
                issue_name="unit_price",
                current_value=90.0,
                proposed_value=90.0,
                concession_amount=0.0,
                remaining_room=30.0,
                gap_to_target=10.0,
                my_previous_concession=10.0,
                opponent_recent_concession=0.0,
                was_capped=True,
                reason="Held",
            )
        },
        allocation_rule="proportional",
        round_number=2,
        summary="Held",
    )

    res = generate_counteroffer(issues, opp, history, concession, proposer="buyer")
    assert res.is_repeat_adjusted is True
    assert res.holding_firm is False
    assert res.offer.values["unit_price"] == 91.0


def test_holding_firm_when_at_reservation():
    issues = [
        IssueConfig("unit_price", Direction.LOWER_IS_BETTER, target=80.0, reservation=120.0, min_step=1.0),
    ]
    past = Offer({"unit_price": 120.0}, round_number=1, proposer="buyer")
    opp = Offer({"unit_price": 130.0}, round_number=1, proposer="seller")
    history = NegotiationHistory([past, opp])

    concession = allocate_concession(issues, past, opp, history, ConcessionConfig())
    res = generate_counteroffer(issues, opp, history, concession, proposer="buyer")

    assert res.holding_firm is True
    assert res.is_repeat_adjusted is False
    assert res.offer.values["unit_price"] == 120.0
    assert "holding firm" in res.rationale.lower()


def test_unknown_issue_in_opponent_offer_rejected():
    issues = [
        IssueConfig("unit_price", Direction.LOWER_IS_BETTER, target=80.0, reservation=120.0),
    ]
    my_o = Offer({"unit_price": 80.0}, 1, "buyer")
    opp_o = Offer({"unit_price": 100.0}, 1, "seller")
    alloc = allocate_concession(issues, my_o, opp_o)

    bad_opp = Offer({"unit_price": 100.0, "mystery_fee": 10.0}, 1, "seller")
    with pytest.raises(ValidationError):
        generate_counteroffer(issues, bad_opp, None, alloc, proposer="buyer")


def test_opponent_trend_converging_detected():
    issues = [
        IssueConfig("unit_price", Direction.LOWER_IS_BETTER, target=80.0, reservation=120.0),
    ]
    my_1 = Offer({"unit_price": 80.0}, 1, "buyer")
    opp_1 = Offer({"unit_price": 120.0}, 1, "seller")
    opp_2 = Offer({"unit_price": 110.0}, 2, "seller")
    history = NegotiationHistory([my_1, opp_1, opp_2])
    alloc = allocate_concession(issues, my_1, opp_2, history)

    res = generate_counteroffer(issues, opp_2, history, alloc, proposer="buyer")
    assert res.opponent_trend == Trend.CONVERGING
