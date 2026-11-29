"""Unit tests for negotiation_modules.concession.allocator."""

import pytest

from negotiation_modules.common.models import (
    Direction,
    IssueConfig,
    NegotiationHistory,
    Offer,
)
from negotiation_modules.common.validation import ValidationError
from negotiation_modules.concession.allocator import (
    ConcessionConfig,
    allocate_concession,
)


def _price_issue(weight=None, min_step=None) -> IssueConfig:
    return IssueConfig(
        name="unit_price",
        direction=Direction.LOWER_IS_BETTER,
        target=80.0,
        reservation=120.0,
        weight=weight,
        min_step=min_step,
    )


def _salary_issue(weight=None) -> IssueConfig:
    return IssueConfig(
        name="salary",
        direction=Direction.HIGHER_IS_BETTER,
        target=120000.0,
        reservation=90000.0,
        weight=weight,
        min_step=1000.0,
    )


def test_normal_concession_moves_toward_reservation():
    issues = [_price_issue()]
    my_offer = Offer(values={"unit_price": 80.0}, round_number=1, proposer="buyer")
    opp_offer = Offer(values={"unit_price": 115.0}, round_number=1, proposer="seller")

    res = allocate_concession(issues, my_offer, opp_offer)
    alloc = res.allocations["unit_price"]

    assert 80.0 < alloc.proposed_value <= 120.0
    assert alloc.concession_amount > 0
    assert alloc.remaining_room == pytest.approx(120.0 - alloc.proposed_value)
    assert "proportional" in res.allocation_rule


def test_concessions_shrink_over_rounds():
    issues = [_price_issue()]
    opp_offer = Offer(values={"unit_price": 119.0}, round_number=1, proposer="seller")

    early_my = Offer(values={"unit_price": 90.0}, round_number=1, proposer="buyer")
    late_my = Offer(values={"unit_price": 90.0}, round_number=10, proposer="buyer")

    early_res = allocate_concession(issues, early_my, opp_offer)
    late_res = allocate_concession(
        issues,
        late_my,
        Offer(values={"unit_price": 119.0}, round_number=10, proposer="seller"),
    )

    assert (
        early_res.allocations["unit_price"].concession_amount
        > late_res.allocations["unit_price"].concession_amount
    )


def test_per_round_and_cumulative_caps_enforced():
    issues = [_price_issue()]
    cfg = ConcessionConfig(
        base_rate=0.90,
        decay_rate=0.0,
        max_per_round_concession_ratio=0.20,  # max 8.0 per round (span=40)
        max_cumulative_concession_ratio=0.50,  # max 20.0 total from target 80 -> 100
    )

    my_offer_r1 = Offer(values={"unit_price": 80.0}, round_number=1, proposer="buyer")
    opp_offer = Offer(values={"unit_price": 119.0}, round_number=1, proposer="seller")
    res1 = allocate_concession(issues, my_offer_r1, opp_offer, config=cfg)
    assert res1.allocations["unit_price"].concession_amount <= 8.0 + 1e-9
    assert res1.allocations["unit_price"].was_capped is True

    # Near cumulative cap (already at 96.0, cap is 100.0 -> max 4.0 more)
    my_offer_near_cap = Offer(values={"unit_price": 96.0}, round_number=2, proposer="buyer")
    res2 = allocate_concession(issues, my_offer_near_cap, opp_offer, config=cfg)
    assert res2.allocations["unit_price"].proposed_value <= 100.0 + 1e-9
    assert res2.allocations["unit_price"].was_capped is True


def test_never_crosses_reservation():
    issues = [_salary_issue()]
    cfg = ConcessionConfig(
        base_rate=1.0,
        decay_rate=0.0,
        max_per_round_concession_ratio=1.0,
        max_cumulative_concession_ratio=1.0,
    )
    my_offer = Offer(values={"salary": 91000.0}, round_number=1, proposer="candidate")
    opp_offer = Offer(values={"salary": 80000.0}, round_number=1, proposer="employer")

    res = allocate_concession(issues, my_offer, opp_offer, config=cfg)
    assert res.allocations["salary"].proposed_value >= 90000.0


def test_no_repeated_concession_when_opponent_stands_still():
    issues = [_price_issue()]
    history = NegotiationHistory(
        offers=[
            Offer(values={"unit_price": 80.0}, round_number=1, proposer="buyer"),
            Offer(values={"unit_price": 115.0}, round_number=1, proposer="seller"),
            Offer(values={"unit_price": 88.0}, round_number=2, proposer="buyer"),
            Offer(values={"unit_price": 115.0}, round_number=2, proposer="seller"),
        ]
    )
    my_curr = Offer(values={"unit_price": 88.0}, round_number=2, proposer="buyer")
    opp_curr = Offer(values={"unit_price": 115.0}, round_number=2, proposer="seller")

    res = allocate_concession(issues, my_curr, opp_curr, history=history)
    alloc = res.allocations["unit_price"]
    assert alloc.concession_amount == 0.0
    assert alloc.proposed_value == 88.0
    assert "stood still" in alloc.reason.lower()


def test_multi_issue_with_and_without_weights():
    # Without weights -> proportional rule
    issues_unweighted = [
        IssueConfig("price", Direction.LOWER_IS_BETTER, target=100.0, reservation=140.0),
        IssueConfig("delivery_days", Direction.LOWER_IS_BETTER, target=5.0, reservation=25.0),
    ]
    my_u = Offer({"price": 100.0, "delivery_days": 5.0}, round_number=1, proposer="buyer")
    opp_u = Offer({"price": 135.0, "delivery_days": 20.0}, round_number=1, proposer="seller")
    res_u = allocate_concession(issues_unweighted, my_u, opp_u)
    assert "proportional" in res_u.allocation_rule
    # Equal relative concession (both 100% remaining room -> same fraction of room)
    assert res_u.allocations["price"].concession_amount / 40.0 == pytest.approx(
        res_u.allocations["delivery_days"].concession_amount / 20.0
    )

    # With weights -> inverse_weight rule (concede more on lower-weight issue)
    issues_weighted = [
        IssueConfig("price", Direction.LOWER_IS_BETTER, target=100.0, reservation=140.0, weight=0.8),
        IssueConfig("delivery_days", Direction.LOWER_IS_BETTER, target=5.0, reservation=25.0, weight=0.2),
    ]
    res_w = allocate_concession(issues_weighted, my_u, opp_u)
    assert "inverse_weight" in res_w.allocation_rule
    price_frac = res_w.allocations["price"].concession_amount / 40.0
    delivery_frac = res_w.allocations["delivery_days"].concession_amount / 20.0
    assert delivery_frac > price_frac


def test_rejects_current_offer_beyond_reservation():
    issues = [_price_issue()]
    bad_my = Offer(values={"unit_price": 125.0}, round_number=1, proposer="buyer")
    opp = Offer(values={"unit_price": 115.0}, round_number=1, proposer="seller")
    with pytest.raises(ValidationError):
        allocate_concession(issues, bad_my, opp)
