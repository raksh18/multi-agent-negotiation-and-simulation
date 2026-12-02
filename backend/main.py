
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers.scenarios import router as scenarios_router
from app.routers.negotiation import router as negotiation_router
from app.routers.websocket import router as websocket_router
from app.routers.vendor_pricing import router as vendor_pricing_router

from dotenv import load_dotenv
load_dotenv()

from app.integrations.setup import register_agents

app = FastAPI(
    title="Multi-Agent Negotiation Simulator",
    description="Backend API for Multi-Agent Negotiation",
    version="1.0.0"
)

# CORS configuration: Allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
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

@app.get("/")
def home():
    return {
        "message": "Multi-Agent Negotiation Simulator Backend Running!"
    }
