
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from app.routers.scenarios import router as scenarios_router
from app.routers.negotiation import router as negotiation_router
from app.routers.websocket import router as websocket_router
from app.routers.vendor_pricing import router as vendor_pricing_router
from app.routers.budget import router as budget_router

from app.integrations.setup import register_agents

app = FastAPI(
    title="Multi-Agent Negotiation Simulator",
    description="Backend API for Multi-Agent Negotiation",
    version="1.0.0"
)


def _cors_origins() -> list[str]:
    configured = os.getenv("FRONTEND_CORS_ORIGINS")
    origins = (
        [origin.strip() for origin in configured.split(",") if origin.strip()]
        if configured is not None
        else ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    if "*" in origins:
        raise RuntimeError("FRONTEND_CORS_ORIGINS must list explicit origins")
    return origins

# CORS configuration: Allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def _register_agents():
    register_agents()

# Register routes
app.include_router(negotiation_router)
app.include_router(scenarios_router)
app.include_router(websocket_router)
app.include_router(vendor_pricing_router)
app.include_router(budget_router)

@app.get("/")
def home():
    return {
        "message": "Multi-Agent Negotiation Simulator Backend Running!"
    }
