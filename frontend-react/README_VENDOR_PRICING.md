# Vendor Pricing frontend integration (Phase 1)

This frontend is based on the uploaded React + TypeScript + Vite Negotiation Arena project.

## Changes
- Adds a vendor-count selector (1–10) for the `vendor-pricing` scenario.
- Collects the purchasing quantity, including when the backend scenario metadata does not yet expose it.
- Calls `POST /api/vendor-pricing/start`.
- Adds a vendor-session overview at `/vendor-pricing/:pricingSessionId`.
- Provides a link to open each vendor's independent negotiation session in the existing Arena UI.
- Adds TypeScript types for the vendor-pricing API response.

## Run
1. Start the FastAPI backend on `http://localhost:8000`.
2. In this folder run `npm install`.
3. Run `npm run dev`.
4. Open `http://localhost:5173`.

The Vite proxy is configured in `vite.config.ts` to forward `/api` and `/ws` to the backend.

## Important
This UI only creates vendor sessions and links to them. It does not yet display a combined quote comparison or run all vendor sessions concurrently. Those are later phases.
