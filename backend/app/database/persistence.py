from copy import deepcopy

from app.database.connection import SessionLocal
from app.database.models import NegotiationSession, VendorPricingSession


def save_negotiation(state: dict) -> None:
    with SessionLocal() as db:
        record = db.get(
            NegotiationSession,
            state["negotiation_id"],
        )

        if record is None:
            record = NegotiationSession(
                negotiation_id=state["negotiation_id"],
                scenario=state["scenario"],
                mode=state["mode"],
                status=state["status"],
                current_round=state["current_round"],
                max_rounds=state["max_rounds"],
                session_data=deepcopy(state),
            )
        else:
            record.scenario = state["scenario"]
            record.mode = state["mode"]
            record.status = state["status"]
            record.current_round = state["current_round"]
            record.max_rounds = state["max_rounds"]
            record.session_data = deepcopy(state)

        db.add(record)
        db.commit()


def load_negotiations() -> list[dict]:
    with SessionLocal() as db:
        records = db.query(NegotiationSession).all()
        return [
            deepcopy(record.session_data)
            for record in records
        ]

def save_vendor_pricing_session(state: dict) -> None:
    with SessionLocal() as db:
        record = db.get(
            VendorPricingSession,
            state["pricing_session_id"],
        )

        if record is None:
            record = VendorPricingSession(
                pricing_session_id=state["pricing_session_id"],
                session_data=deepcopy(state),
            )
        else:
            record.session_data = deepcopy(state)

        db.add(record)
        db.commit()


def load_vendor_pricing_sessions() -> list[dict]:
    with SessionLocal() as db:
        records = db.query(VendorPricingSession).all()
        return [
            deepcopy(record.session_data)
            for record in records
        ]