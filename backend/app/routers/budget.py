from fastapi import APIRouter, HTTPException

from app.schemas.budget import BudgetAllocationResponse, BudgetRequest, ValidateRequest, ValidationResult
from app.services.budget_allocation_service import BudgetAllocationService
from app.services.budget_validator import validate_offer

router = APIRouter(prefix="/api/budget", tags=["budget"])
_service = BudgetAllocationService()


@router.post("/allocate", response_model=BudgetAllocationResponse)
async def allocate(req: BudgetRequest):
    """Standalone allocation. Useful for testing the agent without the orchestrator."""
    try:
        resp = await _service.allocate(req)
    except RuntimeError as e:  # e.g. LLM_MODEL not configured
        raise HTTPException(status_code=500, detail=str(e))
    if not resp.validation.valid:
        raise HTTPException(status_code=422, detail={"message": "Could not produce a valid allocation.",
                                                     "errors": resp.validation.errors})
    return resp


@router.post("/validate", response_model=ValidationResult)
async def validate(req: ValidateRequest):
    """Checks any offer (for example one typed by the human in Practice Mode)."""
    return validate_offer(req.offer, req.total_budget, req.categories)
