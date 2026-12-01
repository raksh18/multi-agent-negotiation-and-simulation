
-- ============================================
-- Multi-Agent Negotiation Simulator
-- Shared Supabase PostgreSQL Schema
-- ============================================

-- 1. Common negotiation sessions table
CREATE TABLE IF NOT EXISTS negotiation_sessions (
    negotiation_id VARCHAR(36) PRIMARY KEY,
    scenario VARCHAR(255) NOT NULL,
    mode VARCHAR(50) NOT NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'active',
    current_round INTEGER NOT NULL,
    max_rounds INTEGER NOT NULL,
    session_data JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Vendor pricing parent sessions table
CREATE TABLE IF NOT EXISTS vendor_pricing_sessions (
    pricing_session_id VARCHAR(36) PRIMARY KEY,
    session_data JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
