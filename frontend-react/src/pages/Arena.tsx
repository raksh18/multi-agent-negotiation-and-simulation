
import { useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { api } from '../lib/api';
import { useAsync } from '../hooks/useAsync';
import { useNegotiation } from '../hooks/useNegotiation';
import { ErrorBox, Loading } from '../components/Status';
import TranscriptMessage from '../components/TranscriptMessage';
import MetricsPanel from '../components/MetricsPanel';
import HumanInput from '../components/HumanInput';
import { agentColor } from '../lib/utils';
import type { Session, Turn ,VendorPricingSession } from '../types';

export default function Arena() {
  const { sessionId = '' } = useParams();
  const { data: session, error, loading, retry } = useAsync(
    () => api.getSession(sessionId),
    [sessionId]
  );

  if (loading) return <Loading label="Loading negotiation..." />;
  if (error || !session) {
    return <ErrorBox message={error ?? 'Session not found'} onRetry={retry} />;
  }

  return <ArenaView session={session} />;
}

function ArenaView({ session }: { session: Session }) {
  if (
    session.scenario_id === 'vendor-pricing' &&
    session.negotiation_visibility === 'private'
  ) {
    return <ReadOnlyVendorArena session={session} />;
  }

  return <LiveArena session={session} />;
}

// Vendor Pricing sessions are controlled by Run All Negotiations.
// This component only reads their state and transcript.
function ReadOnlyVendorArena({ session }: { session: Session }) {
  const [currentSession, setCurrentSession] = useState(session);
  const [parentPricingSession, setParentPricingSession] =
    useState<VendorPricingSession | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    let inFlight = false;

    const refresh = async () => {
      if (inFlight) return;
      inFlight = true;

      try {
        const parentPromise = session.pricing_session_id
          ? api
              .getVendorPricingSession(session.pricing_session_id)
              .catch(() => null)
          : Promise.resolve(null);

        const [latestSession, latestTurns, latestParent] =
          await Promise.all([
            api.getSession(session.session_id),
            api.getTranscript(session.session_id),
            parentPromise,
          ]);

        if (!cancelled) {
          setCurrentSession(latestSession);
          setTurns(latestTurns);

          if (latestParent) {
            setParentPricingSession(latestParent);
          }

          setError(null);
        }
      } catch (e) {
        if (!cancelled) {
          setError(
            e instanceof Error
              ? e.message
              : 'Could not refresh negotiation.'
          );
        }
      } finally {
        inFlight = false;
        if (!cancelled) setLoading(false);
      }
    };

    void refresh();

    const timer = window.setInterval(() => {
      void refresh();
    }, 2500);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [session.session_id, session.pricing_session_id]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: 'smooth',
      block: 'end',
    });
  }, [turns.length]);

  const indexOf = (id: string) =>
    Math.max(0, session.agents.findIndex((a) => a.id === id));

  const isActive = currentSession.status === 'active';

  // Count a completed exchange when both agents have contributed
  // at least one message during the same round.
  const agentsByRound = new Map<number, Set<string>>();

  for (const turn of turns) {
    if (!agentsByRound.has(turn.round)) {
      agentsByRound.set(turn.round, new Set<string>());
    }

    agentsByRound.get(turn.round)!.add(turn.agent_id);
  }

  const exchangeCount = Array.from(agentsByRound.values()).filter(
    (agents) => agents.size >= 2
  ).length;

  // Calculate overall procurement status from all vendor sessions.
  const vendors = parentPricingSession?.vendors ?? [];
  const agreementCount = vendors.filter(
    (vendor) => vendor.status === 'agreement'
  ).length;
  const activeVendorCount = vendors.filter(
    (vendor) => vendor.status === 'active'
  ).length;

  let procurementStatus = 'Not available';

  if (vendors.length > 0) {
    if (activeVendorCount > 0) {
      procurementStatus = 'In progress';
    } else if (agreementCount === vendors.length) {
      procurementStatus = 'All vendors reached agreement';
    } else if (agreementCount > 0) {
      procurementStatus = 'Partially successful';
    } else {
      procurementStatus = 'Completed — no agreements';
    }
  }

  const vendorStatus = currentSession.status ?? 'Unknown';

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold">
            {currentSession.vendor_name ??
              session.vendor_name ??
              session.scenario_name}
          </h1>

          <p className="text-sm text-ink-soft">
            Private vendor negotiation · Read-only view
          </p>
        </div>

        {!isActive && (
          <Link
            className="btn-primary"
            to={`/outcome/${session.session_id}`}
          >
            View outcome report
          </Link>
        )}
      </div>

      <div className="mb-6 grid grid-cols-2 gap-3 lg:grid-cols-5">
        <div className="card p-4">
          <p className="text-sm text-ink-soft">Current round</p>
          <p className="mt-1 text-xl font-semibold">
            {currentSession.current_round ?? 0}
            <span className="text-sm font-normal text-ink-soft">
              {' '}/ {currentSession.max_rounds}
            </span>
          </p>
        </div>

        <div className="card p-4">
          <p className="text-sm text-ink-soft">Total messages</p>
          <p className="mt-1 text-xl font-semibold">{turns.length}</p>
        </div>

        <div className="card p-4">
          <p className="text-sm text-ink-soft">Completed exchanges</p>
          <p className="mt-1 text-xl font-semibold">{exchangeCount}</p>
        </div>

        <div className="card p-4">
          <p className="text-sm text-ink-soft">Vendor status</p>
          <p className="mt-1 text-base font-semibold capitalize">
            {vendorStatus}
          </p>
        </div>

        <div className="card col-span-2 p-4 lg:col-span-1">
          <p className="text-sm text-ink-soft">Procurement status</p>
          <p className="mt-1 text-base font-semibold">
            {procurementStatus}
          </p>
          {vendors.length > 0 && (
            <p className="mt-1 text-xs text-ink-soft">
              {agreementCount} of {vendors.length} vendors reached agreement
            </p>
          )}
        </div>
      </div>

      {error && <ErrorBox message={error} />}

      <div className="space-y-4">
        {loading && turns.length === 0 && (
          <Loading label="Loading private negotiation..." />
        )}

        {!loading && turns.length === 0 && isActive && (
          <p className="text-sm text-ink-soft">
            Waiting for the first offer...
          </p>
        )}

        {turns.map((turn, index) => (
          <TranscriptMessage
            key={`${turn.timestamp}-${index}`}
            turn={turn}
            color={agentColor(indexOf(turn.agent_id))}
            isYou={false}
            offerFields={session.offer_fields}
            currency={String(session.parameters.currency ?? 'INR')}
          />
        ))}

        {!isActive && turns.length > 0 && (
          <div className="card p-4 text-sm">
            Negotiation ended: <strong>{vendorStatus}</strong>.
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </div>
  );
}

// Existing live WebSocket behavior for ordinary practice and simulation sessions.
function LiveArena({ session }: { session: Session }) {
  const neg = useNegotiation(session.session_id);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [neg.turns.length, neg.thinkingAgentId, neg.runState]);

  const indexOf = (id: string) =>
    Math.max(0, session.agents.findIndex((a) => a.id === id));

  const thinking = session.agents.find((a) => a.id === neg.thinkingAgentId);
  const yourAgent = session.agents.find(
    (a) => a.id === (neg.awaitingAgentId ?? session.user_agent_id)
  );

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold">{session.scenario_name}</h1>
          <p className="text-sm text-ink-soft">
            {session.mode === 'practice' ? 'Practice mode' : 'Simulation mode'}
          </p>
        </div>

        {neg.runState === 'finished' && (
          <Link className="btn-primary" to={`/outcome/${session.session_id}`}>
            View outcome report
          </Link>
        )}
      </div>

      <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
        <div className="space-y-4">
          {neg.turns.length === 0 && neg.runState !== 'error' && (
            <Loading label="Waiting for the first offer..." />
          )}

          {neg.turns.map((turn, index) => (
            <TranscriptMessage
              key={index}
              turn={turn}
              color={agentColor(indexOf(turn.agent_id))}
              isYou={turn.agent_id === session.user_agent_id}
              offerFields={session.offer_fields}
              currency={String(session.parameters.currency ?? 'INR')}
            />
          ))}

          {thinking && (
            <p className="text-sm italic text-ink-soft" role="status">
              {thinking.name} is thinking...
            </p>
          )}

          {neg.runState === 'error' && (
            <ErrorBox message={neg.error ?? 'Unknown error'} />
          )}

          {neg.runState === 'finished' && (
            <div className="card p-4 text-sm">
              Negotiation ended: <strong>{neg.finalStatus}</strong>.{' '}
              <Link
                className="font-medium text-teal underline"
                to={`/outcome/${session.session_id}`}
              >
                See the full report
              </Link>
            </div>
          )}

          {neg.runState === 'awaiting_human' && yourAgent && (
            <HumanInput
              agentName={yourAgent.name}
              fields={session.offer_fields}
              disabled={false}
              onSubmit={neg.sendHumanTurn}
            />
          )}

          <div ref={bottomRef} />
        </div>

        <MetricsPanel
          agents={session.agents}
          metrics={neg.metrics}
          maxRounds={session.max_rounds}
          turnCount={neg.turns.length}
          thinkingAgentId={neg.thinkingAgentId}
          deadlockMessage={neg.deadlockMessage}
        />
      </div>
    </div>
  );
}
