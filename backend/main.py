from contextlib import asynccontextmanager

from fastapi import FastAPI
from app.integrations.configure import configure_llm_agents
from app.routers.scenarios import router as scenarios_router
from app.routers.negotiation import router as negotiation_router
from app.routers.websocket import router as websocket_router
from app.routers.vendor_pricing import router as vendor_pricing_router
import os
from app.database.connection import initialize_database
from app.services.negotiation_service import orchestrator
from app.services.vendor_pricing_service import load_saved_vendor_pricing_sessions

@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_llm_agents()

    if os.getenv("APP_ENV", "development").lower() != "test":
        initialize_database()
        orchestrator.state_manager.load_saved_negotiations()
        load_saved_vendor_pricing_sessions()

    yield

app = FastAPI(
    lifespan=lifespan,
    title="Multi-Agent Negotiation Simulator",
    description="Backend API for Multi-Agent Negotiation",
    version="1.0.0"
)
# Register negotiation routes
app.include_router(negotiation_router)
app.include_router(scenarios_router)
app.include_router(websocket_router)
app.include_router(vendor_pricing_router)


@app.get("/")
def home():
    return {
        "message": "Multi-Agent Negotiation Simulator Backend Running!"
    }
