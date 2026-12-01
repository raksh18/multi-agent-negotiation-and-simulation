# Vendor Pricing Agent — Milestone 2

## What is implemented

- Configurable LLM integration through an OpenAI-compatible Chat Completions API.
- Supports local Ollama OpenAI-compatible endpoint and hosted compatible providers.
- LLM reasoning generates initial offers, counteroffers, accept/reject decisions, negotiation messages, rationale and stance.
- Offer evaluation is a separate method and runs before an AI participant responds to an incoming offer.
- Existing orchestrator validates the selected action and structured offer fields before recording a turn.
- Each vendor continues to use its own two-party negotiation session and private history.
- LLM context includes the current agent's full persona/constraints, while other participants are represented only by public identity fields. This avoids exposing another agent's private goals/constraints.
- Parent vendor-pricing session reflects live status, round count and accepted final terms for each vendor.
- `frontend-react` continues to open each vendor's existing private negotiation in the Negotiation Arena; the legacy `frontend` directory is not used.

## Configure the model provider

From the `backend` directory:

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`:

```env
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=
LLM_MODEL=qwen2.5:7b
LLM_TIMEOUT_SECONDS=90
LLM_TEMPERATURE=0.35
```

For Ollama, make sure Ollama is running and the selected model is available locally. The default example uses the OpenAI-compatible Ollama endpoint. For a hosted provider, change `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` to that provider's values.

`LLM_PROVIDER` defaults to `disabled` if no `.env`/environment setting is supplied, so existing non-LLM tests and manual flows do not unexpectedly attempt a network call. Set it to `openai-compatible` to enable autonomous AI turns.

## Run the application

Backend:

```powershell
python -m uvicorn main:app --reload
```

Frontend (from `frontend-react`):

```powershell
npm install
npm run dev
```

Start a Vendor Pricing scenario, create multiple vendors, then open each vendor's private negotiation. The existing WebSocket Negotiation Arena drives AI turns. Each session is independent; vendors do not receive other vendors' conversation history or quotes.

## API flow

1. `POST /api/vendor-pricing/start` creates a parent pricing session and one isolated negotiation per vendor.
2. `GET /api/vendor-pricing/{pricing_session_id}` returns each vendor's live status and, after agreement, final accepted terms.
3. Open `/ws/negotiations/{vendor_session_id}` using the existing frontend arena. The configured reasoning/evaluation agents generate autonomous turns.
4. `GET /api/negotiations/{vendor_session_id}/report` returns the standard outcome report after the negotiation ends.

## Important limitations

- The LLM uses an OpenAI-compatible endpoint; this is provider-independent at the protocol level, not a bespoke native SDK for every provider.
- No vendor cost basis, minimum acceptable price, inventory, or approved discount is fabricated. Add verified/configured commercial constraints to vendor profiles when available. Until then, the LLM is instructed to avoid claiming such facts.
- Sessions are still stored in process memory by the existing application. Restarting the backend loses them; use persistent storage and authentication before production deployment.
- Model output is untrusted input. The orchestrator validates action names and offer field types, but scenario-specific commercial validation (e.g. configured minimum vendor price) should be added when those constraints are collected.

## Tests

```powershell
python -m pytest -q
```
