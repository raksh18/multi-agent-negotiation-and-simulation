# Vendor Pricing Backend — Phase 1: Dynamic Vendor Agent Creation

## What was added

- `POST /api/vendor-pricing/start`: creates the requested number (1–10) of vendor agents.
- `GET /api/vendor-pricing/{pricing_session_id}`: retrieves the parent pricing-session summary.
- Each vendor gets a separate existing negotiation session containing only the shared buyer participant and that vendor participant.
- Vendor strategy profiles are assigned independently (value-focused, quality-focused, flexibility-focused, price-competitive, service-led; profiles cycle when more than five vendors are requested).
- Optional vendor names can be supplied; otherwise illustrative vendor labels are generated.
- The existing negotiation APIs and scenario definitions remain in place.

## Start request example

```http
POST /api/vendor-pricing/start
Content-Type: application/json
```

```json
{
  "number_of_vendors": 3,
  "product": "Business laptops",
  "quantity": 50,
  "context": "Delivery within one month",
  "currency": "INR",
  "max_rounds": 8,
  "vendor_names": ["Northstar Systems", "Apex Technologies", "BluePeak Supplies"]
}
```

`vendor_names` is optional, but if provided it must contain exactly `number_of_vendors` unique, non-empty names.

## Important current limitations

- This phase creates isolated vendor negotiation sessions; it does not yet run an LLM negotiation or generate price quotes. That is the next implementation phase.
- Vendor labels and strategy profiles are simulation identities, not real supplier data or verified quotes.
- The existing backend stores negotiation state and the new parent-session registry in process memory. Restarting the server loses sessions; multiple workers do not share state.
- Isolation is implemented as separate negotiation state/history. Authentication and authorization are not present in the supplied backend, so session IDs should not be treated as access-controlled secrets in a production deployment.
- The current shared negotiation endpoints can be used with each returned `session_id`; later work should add parent-session-aware access control and vendor-scoped APIs.

## Run

From the `backend` directory:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the new endpoints.

## Tests

```powershell
python -m pytest -q
```

The included suite passed: 31 tests.
