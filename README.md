# Multi-Agent Negotiation and Simulation

A React/Vite frontend and FastAPI backend for Project Budget Management, Vendor Pricing Negotiation, Job Offer Negotiation, and Practice Mode. All negotiations use the existing shared Orchestrator, process-local state manager, turn manager, history manager, and scenario dispatchers.

## Requirements

- Python 3.11 or newer (the checked-in backend virtual environment was verified with Python 3.14).
- Node.js and npm compatible with the checked-in `package-lock.json`.
- A Gemini API key for Project Budget and Job Offer.
- Ollama running locally and the Qwen model pulled for Vendor Pricing.

## Backend setup (PowerShell)

From the repository root:

```powershell
cd backend
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
notepad .env
```

Add your Gemini key to the local `.env` as `GEMINI_API_KEY=...`. `.env` is ignored by Git; do not commit credentials. The example leaves the key blank.

Start FastAPI:

```powershell
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The API is at `http://127.0.0.1:8000`; Swagger is at `http://127.0.0.1:8000/docs`.

## Model configuration

The example `backend/.env.example` defines a separate primary and fallback list for each scenario:

| Scenario | Primary | Fallback |
|---|---|---|
| Project Budget | `LLM_MODEL_PROJECT_BUDGET=gemini/gemini-3.8-flash` | `LLM_FALLBACK_MODELS_PROJECT_BUDGET=gemini/gemini-3.5-flash-lite` |
| Vendor Pricing | `LLM_MODEL_VENDOR=ollama_chat/qwen2.5:3b-instruct` | `LLM_FALLBACK_MODELS_VENDOR=` (none) |
| Job Offer | `LLM_MODEL_JOB_OFFER=gemini/gemini-3.5-flash-lite` | No automatic fallback |

Project Budget and Vendor Pricing call the shared `app.services.llm.structured_call()` service. Ollama models use Instructor JSON mode; Gemini and other configured providers retain the shared tool mode. Scenario agents pass their own fallback lists, so Vendor Pricing cannot fall back to Project Budget Gemini models. Legacy generic callers may still use `LLM_MODEL` and `LLM_FALLBACK_MODELS`; the scenario agents do not depend on them.

Job Offer retains its existing LangChain Gemini agents and reads the dedicated `LLM_MODEL_JOB_OFFER`. The `gemini/` prefix is removed for the LangChain model name. Both Job Offer and Gemini-backed Project Budget need `GEMINI_API_KEY` or `GOOGLE_API_KEY` as supported by the relevant provider.

### Ollama for Vendor Pricing

Install Ollama separately, start its service if it is not already running, and pull the configured model:

```powershell
ollama serve
ollama pull qwen2.5:3b-instruct
ollama list
```

LiteLLM defaults to `http://localhost:11434`. Set `OLLAMA_API_BASE` in `.env` only when using a different Ollama host. Vendor Pricing does not require a Gemini key and has no Gemini fallback.

## Frontend setup (PowerShell)

In a second terminal from the repository root:

```powershell
cd frontend-react
npm ci
Copy-Item .env.example .env
npm run dev
```

Open `http://localhost:5173`. Leave `VITE_API_URL` and `VITE_WS_URL` empty in local development: Vite proxies `/api` and `/ws` to `127.0.0.1:8000`. For a deployed backend, set both variables to the API base and WebSocket base. FastAPI CORS defaults to the two local Vite origins and can be changed with a comma-separated `FRONTEND_CORS_ORIGINS` list; wildcard origins are rejected.

## Tests and checks

Backend:

```powershell
cd backend
venv\Scripts\Activate.ps1
python -m pytest -v --tb=short
python -m compileall -q app
python -m py_compile main.py
```

Frontend:

```powershell
cd frontend-react
npm ci
npm run build
```

`npm run build` runs TypeScript checking and the Vite production build. No separate frontend unit-test or lint script is currently configured. Automated LLM tests mock provider calls and do not need Gemini credentials or a running Ollama service.

## API and architecture notes

- The standalone budget allocator and deterministic validator are registered at `/api/budget/allocate` and `/api/budget/validate`.
- Negotiation state and Vendor Pricing parent records are process-local memory. Restarting the backend clears sessions, and multiple workers do not share state.
- The raw `/api/negotiations/{id}/internal` endpoint is disabled because the application has no authentication layer. It must remain unavailable until authenticated access is implemented.
- Public Vendor Pricing session, transcript, history, report, and WebSocket responses omit agent goals, constraints, strategy, private reasoning, evaluator notes and scores, and concession timelines. Private report metrics are shown as `Not evaluated`. The current agent still receives its own private context for negotiation.
- Practice Mode creates a unique `client_action_id` per human submission. The backend deduplicates accepted IDs; the frontend reconnects, replays/deduplicates transcript events, and retries an unacknowledged action with the same ID.
- A null report satisfaction or concession value means it was not evaluated. The UI and PDF show `Not evaluated` instead of a fabricated zero.

## Manual scenario checks

### Project Budget Management

1. Create a simulation and start the negotiation.
2. Confirm logs/provider selection use `LLM_MODEL_PROJECT_BUDGET` and its Project Budget-only fallback list.
3. Review Finance Lead offer evaluation, category constraints, and deterministic sum validation.
4. Exercise agreement, rejection, and round-limit outcomes; inspect nullable report metrics.
5. Open `/api/budget/validate` and verify valid and invalid allocations.

### Vendor Pricing Negotiation

1. Confirm Ollama is running and `qwen2.5:3b-instruct` appears in `ollama list`.
2. Start a multi-vendor session and run each independent child negotiation.
3. Confirm the model is `LLM_MODEL_VENDOR`, the response is parsed through Instructor JSON mode, and no Gemini fallback is attempted.
4. Compare each vendor's transcript and quote; force one child to fail and confirm other children remain independent.
5. Inspect public session, transcript, history, report, and WebSocket replay responses for absent goals, constraints, strategy, and reasoning. Confirm `/internal` returns 404.

### Job Offer Negotiation

1. Set `GEMINI_API_KEY` and `LLM_MODEL_JOB_OFFER`.
2. Start a negotiation and exercise HR initial offer, candidate counteroffer, evaluator decisions, acceptance, and rejection.
3. Confirm startup reports no missing `langchain-google-genai` dependency.

### Practice Mode

1. Start a practice session and submit a complete offer, counteroffer, acceptance, and rejection in separate runs.
2. Try a missing or invalid field; confirm the form remains active, displays the validation error, and allows correction.
3. Disconnect/reload during a negotiation; confirm WebSocket replay restores the transcript without duplicates and pending action IDs are not applied twice.

## Review changes

```powershell
git status --short
git diff --stat
git diff
```
