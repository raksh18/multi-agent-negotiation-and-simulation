import logging

from fastapi import APIRouter, HTTPException

from app.schemas.vendor_pricing import VendorPricingStartRequest
from app.services.vendor_pricing_service import get_vendor_pricing_session, start_vendor_pricing

router = APIRouter(prefix="/api/vendor-pricing", tags=["Vendor Pricing"])
logger = logging.getLogger(__name__)


@router.post("/start", status_code=201)
def start(data: VendorPricingStartRequest):
    """Create the requested number of isolated vendor negotiation sessions."""
    try:
        return start_vendor_pricing(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error starting vendor pricing session")
        raise HTTPException(status_code=500, detail="Internal server error") from exc


@router.get("/{pricing_session_id}")
def get_session(pricing_session_id: str):
    session = get_vendor_pricing_session(pricing_session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Vendor pricing session not found")
    return session
