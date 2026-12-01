from copy import deepcopy
from threading import RLock
from uuid import uuid4

from app.services import negotiation_service
from app.services.scenario_service import get_scenario_by_id


_registry_lock = RLock()
_pricing_sessions: dict[str, dict] = {}

def _save_pricing_session(record: dict) -> None:
    import os

    if os.getenv("APP_ENV", "development").lower() == "test":
        return

    from app.database.persistence import save_vendor_pricing_session

    save_vendor_pricing_session(deepcopy(record))

def load_saved_vendor_pricing_sessions() -> None:
    import os

    if os.getenv("APP_ENV", "development").lower() == "test":
        return

    from app.database.persistence import load_vendor_pricing_sessions

    saved_sessions = load_vendor_pricing_sessions()

    with _registry_lock:
        for record in saved_sessions:
            pricing_session_id = record["pricing_session_id"]
            _pricing_sessions[pricing_session_id] = record

    print(f"Restored {len(saved_sessions)} vendor pricing sessions from Supabase.")

VENDOR_PROFILES = [
    {
        "suffix": "Value Supplier", "strategy": "value-focused", "personality": "collaborative",
        "goals": ["Submit a competitive total-cost proposal", "Win the order through clear value and reliable service"],
        "constraints": ["Do not claim discounts or capabilities that are not configured"],
    },
    {
        "suffix": "Premium Supplier", "strategy": "quality-focused", "personality": "risk-averse",
        "goals": ["Emphasize quality, warranty and service reliability", "Offer commercially sustainable pricing"],
        "constraints": ["Clearly disclose any premium-priced terms and service conditions"],
    },
    {
        "suffix": "Agile Supplier", "strategy": "flexibility-focused", "personality": "collaborative",
        "goals": ["Offer flexible delivery and payment options", "Build a long-term customer relationship"],
        "constraints": ["Do not promise delivery or payment terms beyond configured capabilities"],
    },
    {
        "suffix": "Competitive Supplier", "strategy": "price-competitive", "personality": "aggressive",
        "goals": ["Compete strongly on total price", "Protect commercial viability while pursuing the order"],
        "constraints": ["Do not invent cost data, stock levels or approved discounts"],
    },
    {
        "suffix": "Service Partner", "strategy": "service-led", "personality": "risk-averse",
        "goals": ["Differentiate through support and warranty", "Provide transparent commercial terms"],
        "constraints": ["State assumptions where service details are not provided"],
    },
]


def _vendor_definition(index: int, supplied_name: str | None = None) -> dict:
    profile = VENDOR_PROFILES[index % len(VENDOR_PROFILES)]
    name = supplied_name or f"Vendor {index + 1} - {profile['suffix']}"
    return {
        "id": f"vendor-{index + 1}", "name": name, "role": "Independent Vendor",
        "goals": deepcopy(profile["goals"]), "constraints": deepcopy(profile["constraints"]),
        "personality": profile["personality"], "type": "ai", "is_human": False,
        "vendor_strategy": profile["strategy"],
        "private_context": {"strategy": profile["strategy"], "agent_index": index + 1},
    }


def start_vendor_pricing(data) -> dict:
    scenario = get_scenario_by_id("vendor-pricing")
    if scenario is None:
        raise ValueError("The vendor-pricing scenario is not configured")

    pricing_session_id = str(uuid4())
    buyer_template = {
        "id": "buyer", "name": "Procurement Manager", "role": "Buyer",
        "goals": ["Obtain competitive total cost", "Meet the required quantity and delivery expectations", "Compare warranty and payment terms"],
        "constraints": ["Evaluate only terms supported by the submitted purchasing requirements"],
        "personality": "collaborative", "type": "ai", "is_human": False,
    }

    vendor_sessions = []
    for index in range(data.number_of_vendors):
        vendor = _vendor_definition(index, data.vendor_names[index] if data.vendor_names is not None else None)
        # Every vendor receives its own two-party negotiation state and history.
        state = negotiation_service.orchestrator.start_negotiation(
            scenario=scenario["name"], mode="sim",
            agents=[deepcopy(buyer_template), vendor], max_rounds=data.max_rounds,
            scenario_id="vendor-pricing", scenario_name=scenario["name"],
            pricing_session_id=pricing_session_id, vendor_id=vendor["id"],
            vendor_name=vendor["name"], vendor_strategy=vendor["vendor_strategy"],
            parameters={"product": data.product, "quantity": data.quantity, "context": data.context, "currency": data.currency},
            offer_fields=deepcopy(scenario["offer_fields"]), evaluation=None,
            processed_client_actions=[], negotiation_visibility="private",
        )
        vendor_sessions.append({
            "vendor_id": vendor["id"], "vendor_name": vendor["name"],
            "strategy": vendor["vendor_strategy"], "session_id": state["negotiation_id"],
            "status": state["status"],
        })

    record = {
        "pricing_session_id": pricing_session_id, "scenario_id": "vendor-pricing",
        "product": data.product, "quantity": data.quantity, "context": data.context,
        "currency": data.currency, "max_rounds": data.max_rounds,
        "number_of_vendors": data.number_of_vendors, "negotiation_visibility": "private",
        "vendors": vendor_sessions,
    }
    with _registry_lock:
        _pricing_sessions[pricing_session_id] = deepcopy(record)
    _save_pricing_session(record)

    return deepcopy(record)


def get_vendor_pricing_session(pricing_session_id: str) -> dict | None:
    with _registry_lock:
        record = _pricing_sessions.get(pricing_session_id)
        if record is None:
            return None
        snapshot = deepcopy(record)

    # Reflect live private-session status and accepted terms in the parent view.
    for vendor in snapshot["vendors"]:
        try:
            state = negotiation_service.orchestrator.get_negotiation(vendor["session_id"])
        except ValueError:
            continue
        vendor["status"] = state["status"]
        vendor["current_round"] = state["current_round"]
        vendor["max_rounds"] = state["max_rounds"]

        if state["status"] == "agreement":
            vendor["final_quote"] = deepcopy(state.get("agreed_terms"))
        else:
            vendor_offers = [
                event["offer"]
                for event in state.get("history", [])
                if event.get("agent_id") == vendor["vendor_id"]
                and event.get("action") in {"offer", "counteroffer"}
                and isinstance(event.get("offer"), dict)
            ]
            vendor["final_quote"] = (
                deepcopy(vendor_offers[-1]) if vendor_offers else None
            )

    _save_pricing_session(snapshot)
    return snapshot
