"""Derive objective progress details from public negotiation offers."""

from collections.abc import Iterable
from copy import deepcopy
from math import isfinite
from typing import Any, Literal, TypedDict


ProgressStatus = Literal["no_offers", "first_offer", "changed", "repeated"]


class FieldChange(TypedDict):
    previous: Any
    current: Any


class OfferProgress(TypedDict):
    offer_count: int
    invalid_offer_count: int
    latest_offer: dict[str, Any] | None
    latest_offer_owner_id: str | None
    latest_offer_owner: str | None
    previous_offer: dict[str, Any] | None
    previous_offer_owner_id: str | None
    previous_offer_owner: str | None
    changed_fields: dict[str, FieldChange]
    unchanged_fields: list[str]
    repeated_offer: bool
    progress_status: ProgressStatus


class _OfferRecord(TypedDict):
    offer: dict[str, Any]
    owner_id: str | None
    owner: str | None


def _is_valid_offer(value: Any) -> bool:
    if not isinstance(value, dict) or not value:
        return False

    for key, field_value in value.items():
        if not isinstance(key, str) or not key:
            return False
        if isinstance(field_value, bool):
            return False
        if isinstance(field_value, float) and not isfinite(field_value):
            return False
        if not isinstance(field_value, (str, int, float)):
            return False

    return True


def _owner(event: dict[str, Any], key: str) -> str | None:
    value = event.get(key)
    return value if isinstance(value, str) else None


def analyze_offer_progress(history: Iterable[Any] | None) -> OfferProgress:
    """Compare valid offer events in supplied order without mutating history."""
    offers: list[_OfferRecord] = []
    invalid_offer_count = 0

    try:
        events = iter(history) if history is not None else iter(())
    except TypeError:
        events = iter(())

    for event in events:
        if not isinstance(event, dict):
            continue
        action = event.get("action")
        if not isinstance(action, str) or action not in {"offer", "counteroffer"}:
            continue

        offer = event.get("offer")
        if not _is_valid_offer(offer):
            invalid_offer_count += 1
            continue

        offers.append({
            "offer": offer,
            "owner_id": _owner(event, "agent_id"),
            "owner": _owner(event, "agent"),
        })

    latest = offers[-1] if offers else None
    previous = offers[-2] if len(offers) > 1 else None
    changed_fields: dict[str, FieldChange] = {}
    unchanged_fields: list[str] = []
    repeated_offer = False

    if latest is not None and previous is not None:
        latest_offer = latest["offer"]
        previous_offer = previous["offer"]
        for field in sorted(latest_offer.keys() | previous_offer.keys()):
            previous_value = previous_offer.get(field)
            current_value = latest_offer.get(field)
            if field in latest_offer and field in previous_offer and current_value == previous_value:
                unchanged_fields.append(field)
            else:
                changed_fields[field] = {
                    "previous": deepcopy(previous_value),
                    "current": deepcopy(current_value),
                }
        repeated_offer = any(
            latest_offer == earlier["offer"]
            for earlier in offers[:-1]
        )

    if latest is None:
        progress_status: ProgressStatus = "no_offers"
    elif previous is None:
        progress_status = "first_offer"
    elif repeated_offer:
        progress_status = "repeated"
    else:
        progress_status = "changed"

    return {
        "offer_count": len(offers),
        "invalid_offer_count": invalid_offer_count,
        "latest_offer": deepcopy(latest["offer"]) if latest else None,
        "latest_offer_owner_id": latest["owner_id"] if latest else None,
        "latest_offer_owner": latest["owner"] if latest else None,
        "previous_offer": deepcopy(previous["offer"]) if previous else None,
        "previous_offer_owner_id": previous["owner_id"] if previous else None,
        "previous_offer_owner": previous["owner"] if previous else None,
        "changed_fields": changed_fields,
        "unchanged_fields": unchanged_fields,
        "repeated_offer": repeated_offer,
        "progress_status": progress_status,
    }
