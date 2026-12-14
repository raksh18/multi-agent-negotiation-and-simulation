from copy import deepcopy

import pytest

from app.orchestrator.history_manager import HistoryManager
from app.services.offer_progress import analyze_offer_progress


def offer_event(
    offer,
    *,
    action="offer",
    agent="Buyer",
    agent_id="buyer",
    round_number=1,
):
    return HistoryManager().add_event(
        {"current_round": round_number, "history": []},
        agent=agent,
        agent_id=agent_id,
        action=action,
        offer=offer,
        message="Public proposal",
        reasoning="Private rationale",
    )


def test_empty_history_returns_no_offers():
    result = analyze_offer_progress([])

    assert result == {
        "offer_count": 0,
        "invalid_offer_count": 0,
        "latest_offer": None,
        "latest_offer_owner_id": None,
        "latest_offer_owner": None,
        "previous_offer": None,
        "previous_offer_owner_id": None,
        "previous_offer_owner": None,
        "changed_fields": {},
        "unchanged_fields": [],
        "repeated_offer": False,
        "progress_status": "no_offers",
    }


def test_single_offer_is_the_first_offer_with_its_owner():
    result = analyze_offer_progress([
        offer_event({"salary": 100, "remote_days": 2})
    ])

    assert result["offer_count"] == 1
    assert result["latest_offer"] == {"salary": 100, "remote_days": 2}
    assert result["latest_offer_owner_id"] == "buyer"
    assert result["latest_offer_owner"] == "Buyer"
    assert result["previous_offer"] is None
    assert result["progress_status"] == "first_offer"


def test_two_offers_report_changed_and_unchanged_fields():
    result = analyze_offer_progress([
        offer_event({"salary": 100, "bonus": 10}),
        offer_event(
            {"salary": 110, "bonus": 10},
            action="counteroffer",
            agent="Employer",
            agent_id="employer",
            round_number=2,
        ),
    ])

    assert result["offer_count"] == 2
    assert result["previous_offer_owner_id"] == "buyer"
    assert result["previous_offer_owner"] == "Buyer"
    assert result["latest_offer_owner_id"] == "employer"
    assert result["latest_offer_owner"] == "Employer"
    assert result["changed_fields"] == {
        "salary": {"previous": 100, "current": 110}
    }
    assert result["unchanged_fields"] == ["bonus"]
    assert result["repeated_offer"] is False
    assert result["progress_status"] == "changed"


def test_fields_added_and_removed_are_reported_as_changes():
    result = analyze_offer_progress([
        offer_event({"salary": 100, "bonus": 10}),
        offer_event({"salary": 100, "vacation_days": 20}, action="counteroffer"),
    ])

    assert result["changed_fields"] == {
        "bonus": {"previous": 10, "current": None},
        "vacation_days": {"previous": None, "current": 20},
    }
    assert result["unchanged_fields"] == ["salary"]
    assert result["progress_status"] == "changed"


def test_unchanged_offer_is_repeated():
    offer = {"salary": 100, "bonus": 10}
    result = analyze_offer_progress([
        offer_event(offer),
        offer_event(offer, action="counteroffer"),
    ])

    assert result["changed_fields"] == {}
    assert result["unchanged_fields"] == ["bonus", "salary"]
    assert result["repeated_offer"] is True
    assert result["progress_status"] == "repeated"


def test_repeat_detection_ignores_dictionary_key_order():
    result = analyze_offer_progress([
        offer_event({"salary": 100, "bonus": 10}),
        offer_event({"bonus": 10, "salary": 100}, action="counteroffer"),
    ])

    assert result["repeated_offer"] is True
    assert result["progress_status"] == "repeated"


def test_same_offer_from_another_agent_is_still_a_repeat():
    result = analyze_offer_progress([
        offer_event({"salary": 100}, agent="Candidate", agent_id="candidate"),
        offer_event(
            {"salary": 100},
            action="counteroffer",
            agent="Employer",
            agent_id="employer",
        ),
    ])

    assert result["latest_offer_owner_id"] == "employer"
    assert result["repeated_offer"] is True
    assert result["progress_status"] == "repeated"


def test_accept_and_reject_events_are_ignored():
    result = analyze_offer_progress([
        offer_event({"salary": 100}),
        offer_event(None, action="accept", agent="Employer", agent_id="employer"),
        offer_event(None, action="reject", agent="Candidate", agent_id="candidate"),
    ])

    assert result["offer_count"] == 1
    assert result["latest_offer"] == {"salary": 100}
    assert result["progress_status"] == "first_offer"


def test_missing_owner_fields_are_returned_as_none():
    event = offer_event({"salary": 100})
    event.pop("agent")
    event.pop("agent_id")

    result = analyze_offer_progress([event])

    assert result["latest_offer_owner_id"] is None
    assert result["latest_offer_owner"] is None


def test_malformed_events_are_ignored_and_invalid_offers_are_counted():
    result = analyze_offer_progress([
        None,
        "not an event",
        {"action": "offer"},
        {"action": ["offer"], "offer": {}},
        {"action": "counteroffer", "offer": {}},
        {"action": "offer", "offer": {"salary": float("nan")}},
        offer_event({"salary": 100}),
    ])

    assert result["offer_count"] == 1
    assert result["invalid_offer_count"] == 3
    assert result["latest_offer"] == {"salary": 100}
    assert result["progress_status"] == "first_offer"


@pytest.mark.parametrize(
    "offer",
    [
        {},
        None,
        [],
        {"salary": None},
        {"salary": True},
        {"salary": {"amount": 100}},
        {"": 100},
    ],
)
def test_empty_or_invalid_offer_dictionaries_are_not_analyzed(offer):
    result = analyze_offer_progress([offer_event(offer)])

    assert result["offer_count"] == 0
    assert result["invalid_offer_count"] == 1
    assert result["latest_offer"] is None
    assert result["progress_status"] == "no_offers"


def test_analysis_does_not_mutate_history_or_nested_offers():
    history = [
        offer_event({"salary": 100, "benefits": "health"}),
        offer_event(
            {"salary": 110, "benefits": "health"},
            action="counteroffer",
            agent="Employer",
            agent_id="employer",
            round_number=2,
        ),
    ]
    original = deepcopy(history)

    result = analyze_offer_progress(history)
    result["latest_offer"]["salary"] = 999
    result["changed_fields"]["salary"]["current"] = 999

    assert history == original
    assert history[-1]["offer"]["salary"] == 110
