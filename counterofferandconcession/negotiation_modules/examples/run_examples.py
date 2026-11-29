"""Sample inputs and outputs for all three negotiation scenarios.

Run with:
    python -m negotiation_modules.examples.run_examples
"""

from __future__ import annotations

from typing import List, Tuple

from negotiation_modules.common.models import (
    Decision,
    Direction,
    IssueConfig,
    NegotiationHistory,
    Offer,
)
from negotiation_modules.concession.allocator import (
    ConcessionConfig,
    allocate_concession,
)
from negotiation_modules.counteroffer.evaluator import (
    EvaluationConfig,
    evaluate_offer,
)
from negotiation_modules.counteroffer.generator import generate_counteroffer


def _run_bilateral_loop(
    title: str,
    side_a_name: str,
    side_a_issues: List[IssueConfig],
    side_b_name: str,
    side_b_issues: List[IssueConfig],
    max_rounds: int = 8,
) -> None:
    print("=" * 70)
    print(f"SCENARIO: {title}")
    print("=" * 70)

    a_offer = Offer(
        values={i.name: i.target for i in side_a_issues},  # type: ignore[misc]
        round_number=1,
        proposer=side_a_name,
    )
    b_offer = Offer(
        values={i.name: i.target for i in side_b_issues},  # type: ignore[misc]
        round_number=1,
        proposer=side_b_name,
    )
    history = NegotiationHistory([a_offer, b_offer])

    print(f"Initial {side_a_name} offer: {a_offer.values}")
    print(f"Initial {side_b_name} offer: {b_offer.values}")

    eval_cfg = EvaluationConfig(accept_threshold=0.45, counter_on_reservation_violation=True)
    conc_cfg = ConcessionConfig(base_rate=0.35, decay_rate=0.10)

    for rnd in range(1, max_rounds + 1):
        # Side A evaluates Side B's latest offer
        eval_a = evaluate_offer(side_a_issues, b_offer, history=history, config=eval_cfg)
        print(
            f"\n[Round {rnd}] {side_a_name} evaluates {side_b_name}'s offer -> "
            f"{eval_a.decision.value} (score={eval_a.overall_score:.3f}, trend={eval_a.trend.value})"
        )
        print(f"  Reason: {eval_a.reason}")
        if eval_a.decision == Decision.ACCEPT:
            print(f"  AGREEMENT REACHED on {b_offer.values}!")
            return

        # Side A allocates concession and generates counteroffer
        alloc_a = allocate_concession(side_a_issues, a_offer, b_offer, history=history, config=conc_cfg)
        gen_a = generate_counteroffer(
            side_a_issues, b_offer, history=history, concession_result=alloc_a, proposer=side_a_name
        )
        a_offer = gen_a.offer
        history = NegotiationHistory([*history.offers, a_offer])
        print(f"  {side_a_name} counteroffer: {a_offer.values}")
        print(f"  Rationale: {gen_a.rationale}")

        # Side B evaluates Side A's new offer
        eval_b = evaluate_offer(side_b_issues, a_offer, history=history, config=eval_cfg)
        print(
            f"[Round {rnd}] {side_b_name} evaluates {side_a_name}'s offer -> "
            f"{eval_b.decision.value} (score={eval_b.overall_score:.3f}, trend={eval_b.trend.value})"
        )
        print(f"  Reason: {eval_b.reason}")
        if eval_b.decision == Decision.ACCEPT:
            print(f"  AGREEMENT REACHED on {a_offer.values}!")
            return

        # Side B allocates concession and generates counteroffer
        alloc_b = allocate_concession(side_b_issues, b_offer, a_offer, history=history, config=conc_cfg)
        gen_b = generate_counteroffer(
            side_b_issues, a_offer, history=history, concession_result=alloc_b, proposer=side_b_name
        )
        b_offer = gen_b.offer
        history = NegotiationHistory([*history.offers, b_offer])
        print(f"  {side_b_name} counteroffer: {b_offer.values}")
        print(f"  Rationale: {gen_b.rationale}")

    print(f"\nReached max_rounds={max_rounds} without formal ACCEPT.")


def run_all_examples() -> None:
    # 1. Vendor Pricing
    buyer_vendor_issues = [
        IssueConfig("unit_price", Direction.LOWER_IS_BETTER, target=80.0, reservation=130.0, weight=0.60, min_step=1.0),
        IssueConfig("delivery_days", Direction.LOWER_IS_BETTER, target=5, reservation=25, weight=0.25, min_step=1),
        IssueConfig(
            "payment_terms",
            Direction.HIGHER_IS_BETTER,
            target="Net 60",
            reservation="Net 15",
            weight=0.15,
            allowed_values=("Net 15", "Net 30", "Net 45", "Net 60"),
        ),
    ]
    seller_vendor_issues = [
        IssueConfig("unit_price", Direction.HIGHER_IS_BETTER, target=140.0, reservation=95.0, weight=0.60, min_step=1.0),
        IssueConfig("delivery_days", Direction.HIGHER_IS_BETTER, target=25, reservation=7, weight=0.25, min_step=1),
        IssueConfig(
            "payment_terms",
            Direction.LOWER_IS_BETTER,
            target="Net 15",
            reservation="Net 45",
            weight=0.15,
            allowed_values=("Net 15", "Net 30", "Net 45", "Net 60"),
        ),
    ]
    _run_bilateral_loop(
        "1. Vendor Pricing (Buyer vs Vendor)",
        "buyer",
        buyer_vendor_issues,
        "vendor",
        seller_vendor_issues,
    )

    # 2. Job Offer
    candidate_issues = [
        IssueConfig("salary", Direction.HIGHER_IS_BETTER, target=130000.0, reservation=95000.0, weight=0.50, min_step=1000.0),
        IssueConfig("start_days", Direction.HIGHER_IS_BETTER, target=30, reservation=10, weight=0.15, min_step=5),
        IssueConfig("remote_days", Direction.HIGHER_IS_BETTER, target=4, reservation=1, weight=0.20, min_step=1),
        IssueConfig("bonus", Direction.HIGHER_IS_BETTER, target=15000.0, reservation=5000.0, weight=0.15, min_step=500.0),
    ]
    employer_issues = [
        IssueConfig("salary", Direction.LOWER_IS_BETTER, target=95000.0, reservation=125000.0, weight=0.50, min_step=1000.0),
        IssueConfig("start_days", Direction.LOWER_IS_BETTER, target=10, reservation=30, weight=0.15, min_step=5),
        IssueConfig("remote_days", Direction.LOWER_IS_BETTER, target=1, reservation=4, weight=0.20, min_step=1),
        IssueConfig("bonus", Direction.LOWER_IS_BETTER, target=5000.0, reservation=14000.0, weight=0.15, min_step=500.0),
    ]
    _run_bilateral_loop(
        "2. Job Offer (Candidate vs Employer)",
        "candidate",
        candidate_issues,
        "employer",
        employer_issues,
    )

    # 3. Project Budget
    team_issues = [
        IssueConfig("total_budget", Direction.HIGHER_IS_BETTER, target=250000.0, reservation=180000.0, weight=0.50, min_step=5000.0),
        IssueConfig("timeline_weeks", Direction.HIGHER_IS_BETTER, target=16, reservation=10, weight=0.30, min_step=1),
        IssueConfig("scope_items", Direction.LOWER_IS_BETTER, target=5, reservation=10, weight=0.20, min_step=1),
    ]
    sponsor_issues = [
        IssueConfig("total_budget", Direction.LOWER_IS_BETTER, target=170000.0, reservation=230000.0, weight=0.50, min_step=5000.0),
        IssueConfig("timeline_weeks", Direction.LOWER_IS_BETTER, target=10, reservation=15, weight=0.30, min_step=1),
        IssueConfig("scope_items", Direction.HIGHER_IS_BETTER, target=10, reservation=6, weight=0.20, min_step=1),
    ]
    _run_bilateral_loop(
        "3. Project Budget (Delivery Team vs Sponsor)",
        "delivery_team",
        team_issues,
        "sponsor",
        sponsor_issues,
    )


if __name__ == "__main__":
    run_all_examples()
