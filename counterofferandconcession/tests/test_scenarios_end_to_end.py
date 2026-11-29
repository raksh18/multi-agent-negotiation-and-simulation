"""End-to-end tests running evaluate -> allocate -> generate across 3 scenarios."""

import pytest

from negotiation_modules.common.models import (
    Decision,
    Direction,
    IssueConfig,
    NegotiationHistory,
    Offer,
)
from negotiation_modules.common.validation import is_within_reservation
from negotiation_modules.concession.allocator import (
    ConcessionConfig,
    allocate_concession,
)
from negotiation_modules.counteroffer.evaluator import (
    EvaluationConfig,
    evaluate_offer,
)
from negotiation_modules.counteroffer.generator import generate_counteroffer


def _run_negotiation(side_a_issues, side_b_issues, max_rounds=10):
    a_offer = Offer(
        values={i.name: i.target for i in side_a_issues},
        round_number=1,
        proposer="side_a",
    )
    b_offer = Offer(
        values={i.name: i.target for i in side_b_issues},
        round_number=1,
        proposer="side_b",
    )
    history = NegotiationHistory([a_offer, b_offer])

    eval_cfg = EvaluationConfig(accept_threshold=0.45, counter_on_reservation_violation=True)
    conc_cfg = ConcessionConfig(base_rate=0.35, decay_rate=0.10)

    for _ in range(max_rounds):
        ev_a = evaluate_offer(side_a_issues, b_offer, history=history, config=eval_cfg)
        if ev_a.decision == Decision.ACCEPT:
            return Decision.ACCEPT, b_offer, history

        alloc_a = allocate_concession(side_a_issues, a_offer, b_offer, history=history, config=conc_cfg)
        gen_a = generate_counteroffer(side_a_issues, b_offer, history=history, concession_result=alloc_a, proposer="side_a")
        a_offer = gen_a.offer
        for issue in side_a_issues:
            assert is_within_reservation(issue, a_offer.values[issue.name])
        history = NegotiationHistory([*history.offers, a_offer])

        ev_b = evaluate_offer(side_b_issues, a_offer, history=history, config=eval_cfg)
        if ev_b.decision == Decision.ACCEPT:
            return Decision.ACCEPT, a_offer, history

        alloc_b = allocate_concession(side_b_issues, b_offer, a_offer, history=history, config=conc_cfg)
        gen_b = generate_counteroffer(side_b_issues, a_offer, history=history, concession_result=alloc_b, proposer="side_b")
        b_offer = gen_b.offer
        for issue in side_b_issues:
            assert is_within_reservation(issue, b_offer.values[issue.name])
        history = NegotiationHistory([*history.offers, b_offer])

    return Decision.COUNTER, a_offer, history


def test_vendor_pricing_end_to_end():
    buyer = [
        IssueConfig("unit_price", Direction.LOWER_IS_BETTER, target=80.0, reservation=130.0, weight=0.60, min_step=1.0),
        IssueConfig("delivery_days", Direction.LOWER_IS_BETTER, target=5, reservation=25, weight=0.25, min_step=1),
        IssueConfig("payment_terms", Direction.HIGHER_IS_BETTER, target="Net 60", reservation="Net 15", weight=0.15, allowed_values=("Net 15", "Net 30", "Net 45", "Net 60")),
    ]
    seller = [
        IssueConfig("unit_price", Direction.HIGHER_IS_BETTER, target=140.0, reservation=95.0, weight=0.60, min_step=1.0),
        IssueConfig("delivery_days", Direction.HIGHER_IS_BETTER, target=25, reservation=7, weight=0.25, min_step=1),
        IssueConfig("payment_terms", Direction.LOWER_IS_BETTER, target="Net 15", reservation="Net 45", weight=0.15, allowed_values=("Net 15", "Net 30", "Net 45", "Net 60")),
    ]
    decision, agreed, history = _run_negotiation(buyer, seller)
    assert decision == Decision.ACCEPT
    assert len(history.offers) > 2
    for issue in buyer:
        assert is_within_reservation(issue, agreed.values[issue.name])
    for issue in seller:
        assert is_within_reservation(issue, agreed.values[issue.name])


def test_job_offer_end_to_end():
    candidate = [
        IssueConfig("salary", Direction.HIGHER_IS_BETTER, target=130000.0, reservation=95000.0, weight=0.50, min_step=1000.0),
        IssueConfig("start_days", Direction.HIGHER_IS_BETTER, target=30, reservation=10, weight=0.15, min_step=5),
        IssueConfig("remote_days", Direction.HIGHER_IS_BETTER, target=4, reservation=1, weight=0.20, min_step=1),
        IssueConfig("bonus", Direction.HIGHER_IS_BETTER, target=15000.0, reservation=5000.0, weight=0.15, min_step=500.0),
    ]
    employer = [
        IssueConfig("salary", Direction.LOWER_IS_BETTER, target=95000.0, reservation=125000.0, weight=0.50, min_step=1000.0),
        IssueConfig("start_days", Direction.LOWER_IS_BETTER, target=10, reservation=30, weight=0.15, min_step=5),
        IssueConfig("remote_days", Direction.LOWER_IS_BETTER, target=1, reservation=4, weight=0.20, min_step=1),
        IssueConfig("bonus", Direction.LOWER_IS_BETTER, target=5000.0, reservation=14000.0, weight=0.15, min_step=500.0),
    ]
    decision, agreed, _ = _run_negotiation(candidate, employer)
    assert decision == Decision.ACCEPT
    for issue in candidate:
        assert is_within_reservation(issue, agreed.values[issue.name])
    for issue in employer:
        assert is_within_reservation(issue, agreed.values[issue.name])


def test_project_budget_end_to_end_and_deterministic():
    team = [
        IssueConfig("total_budget", Direction.HIGHER_IS_BETTER, target=250000.0, reservation=180000.0, weight=0.50, min_step=5000.0),
        IssueConfig("timeline_weeks", Direction.HIGHER_IS_BETTER, target=16, reservation=10, weight=0.30, min_step=1),
        IssueConfig("scope_items", Direction.LOWER_IS_BETTER, target=5, reservation=10, weight=0.20, min_step=1),
    ]
    sponsor = [
        IssueConfig("total_budget", Direction.LOWER_IS_BETTER, target=170000.0, reservation=230000.0, weight=0.50, min_step=5000.0),
        IssueConfig("timeline_weeks", Direction.LOWER_IS_BETTER, target=10, reservation=15, weight=0.30, min_step=1),
        IssueConfig("scope_items", Direction.HIGHER_IS_BETTER, target=10, reservation=6, weight=0.20, min_step=1),
    ]
    res1 = _run_negotiation(team, sponsor)
    res2 = _run_negotiation(team, sponsor)
    assert res1[0] == Decision.ACCEPT
    assert res1[1] == res2[1]
    assert res1[2] == res2[2]
