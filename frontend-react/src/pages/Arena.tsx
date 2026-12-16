
import { useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';

import { api } from '../lib/api';
import { useAsync } from '../hooks/useAsync';
import { useNegotiation } from '../hooks/useNegotiation';
import { ErrorBox, Loading } from '../components/Status';
import TranscriptMessage from '../components/TranscriptMessage';
import MetricsPanel from '../components/MetricsPanel';
import HumanInput from '../components/HumanInput';
import { agentColor } from '../lib/utils';
import type { Session, Turn } from '../types';

export default function Arena() {
  const { sessionId = '' } = useParams();
  const navigate = useNavigate();

  const {
    data: session,
    error,
    loading,
    retry,
  } = useAsync(() => api.getSession(sessionId), [sessionId]);

  const redirected = useRef(false);

  useEffect(() => {
    if (error?.startsWith('404:') && !redirected.current) {
      redirected.current = true;
      navigate('/', { replace: true });
    }
  }, [error, navigate]);

  if (loading) return <Loading label="Loading negotiation…" />;
  if (error?.startsWith('404:') || redirected.current) return null;

  if (error || !session) {
    return (
      <ErrorBox
        message={error ?? 'Session not found'}
        onRetry={retry}
      />
    );
  }

  if (
    session.scenario_id === 'vendor-pricing' &&
    session.negotiation_visibility === 'private'
  ) {
    return <VendorNegotiationView session={session} />;
  }

  return <LiveArena session={session} />;
}

function VendorNegotiationView({ session }: { session: Session }) {
  const navigate = useNavigate();
  const [latest, setLatest] = useState<Session | null>(session);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [error, setError] = useState<string | null>(null);
  const expired = useRef(false);

  useEffect(() => {
    let cancelled = false;
    let busy = false;
    let timer = 0;

    const refresh = async () => {
      if (busy || cancelled || expired.current) return;

      busy = true;

      try {
        const [sessionResult, transcriptResult] = await Promise.allSettled([
          api.getSession(session.session_id),
          api.getTranscript(session.session_id),
        ]);

        const failures = [sessionResult, transcriptResult].filter(
          (result): result is PromiseRejectedResult =>
            result.status === 'rejected',
        );

        const notFound = failures.find((failure) =>
          (failure.reason as Error).message.startsWith('404:'),
        );

        if (notFound) throw notFound.reason;
        if (failures.length > 0) throw failures[0].reason;

        if (
          sessionResult.status !== 'fulfilled' ||
          transcriptResult.status !== 'fulfilled'
        ) {
          return;
        }

        if (!cancelled && !expired.current) {
          setLatest(sessionResult.value);
          setTurns(transcriptResult.value);
          setError(null);
        }
      } catch (e) {
        if (!cancelled && !expired.current) {
          const message = (e as Error).message;

          if (message.startsWith('404:')) {
            expired.current = true;
            window.clearInterval(timer);
            setLatest(null);
            setTurns([]);
            setError(null);
            navigate('/', { replace: true });
          } else {
            setError(message);
          }
        }
      } finally {
        busy = false;
      }
    };

    void refresh();

    timer = window.setInterval(() => {
      if (latest?.status === 'active') void refresh();
    }, 2000);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [session.session_id, latest?.status, navigate]);

  const indexOf = (id: string) =>
    Math.max(0, session.agents.findIndex((agent) => agent.id === id));

  return (
    <div className="space-y-6">
      <header>
        <p className="mb-2 text-xs font-semibold uppercase tracking-[0.18em] text-cyan-400">
          Vendor negotiation workspace
        </p>

        <h1 className="text-3xl font-bold text-white">
          {latest?.vendor_name ??
            latest?.scenario_name ??
            session.vendor_name ??
            session.scenario_name}
        </h1>

        <p className="mt-2 text-sm text-slate-400">
          Read-only negotiation transcript
        </p>
      </header>

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div className="card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Negotiation status
          </p>
          <p className="mt-2 text-xl font-semibold capitalize text-white">
            {latest?.status ?? 'Active'}
          </p>
        </div>

        <div className="card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Messages exchanged
          </p>
          <p className="mt-2 text-3xl font-bold text-white">
            {turns.length}
          </p>
        </div>
      </section>

      {error && <ErrorBox message={error} />}

      <section className="card space-y-4 p-5">
        <h2 className="text-lg font-semibold text-white">
          Vendor negotiation transcript
        </h2>

        {turns.map((turn, index) => (
          <TranscriptMessage
            key={`${turn.timestamp}-${index}`}
            turn={turn}
            color={agentColor(indexOf(turn.agent_id))}
            isYou={false}
            offerFields={session.offer_fields}
            currency={String(session.parameters?.currency ?? 'INR')}
          />
        ))}

        {turns.length === 0 && latest?.status === 'active' && (
          <Loading label="Waiting for the vendor run to start…" />
        )}

        {latest?.status && latest.status !== 'active' && (
          <p className="rounded-xl border border-slate-700 bg-slate-800/60 p-4 text-sm text-slate-300">
            Negotiation ended: {latest.status}.
          </p>
        )}
      </section>
    </div>
  );
}

function LiveArena({ session }: { session: Session }) {
  const neg = useNegotiation(session.session_id);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: 'smooth',
      block: 'end',
    });
  }, [neg.turns.length, neg.thinkingAgentId, neg.runState]);

  const indexOf = (id: string) =>
    Math.max(0, session.agents.findIndex((agent) => agent.id === id));

  const thinking = session.agents.find(
    (agent) => agent.id === neg.thinkingAgentId,
  );

  const yourAgent = session.agents.find(
    (agent) =>
      agent.id === (neg.awaitingAgentId ?? session.user_agent_id),
  );

  const currentRound = neg.metrics?.round ?? 0;
  const maxRounds = neg.metrics?.max_rounds ?? session.max_rounds;

  const progress =
    maxRounds > 0
      ? Math.min(100, (currentRound / maxRounds) * 100)
      : 0;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            <span className="text-xs font-semibold uppercase tracking-[0.18em] text-emerald-400">
              Negotiation workspace
            </span>
          </div>

          <h1 className="text-3xl font-bold text-white">
            {session.scenario_name}
          </h1>

          <p className="mt-1 text-sm text-slate-400">
            {session.mode === 'practice'
              ? 'Practice mode'
              : 'AI vs AI simulation'}
            {' · '}
            Session {session.session_id.slice(0, 8)}
          </p>
        </div>

        {neg.runState === 'finished' && (
          <Link
            className="btn-primary"
            to={`/outcome/${session.session_id}`}
          >
            View outcome report
          </Link>
        )}
      </header>

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="card p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Current round
          </p>

          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-white">
              {currentRound}
            </span>
            <span className="text-sm text-slate-400">
              / {maxRounds}
            </span>
          </div>

          <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-slate-700">
            <div
              className="h-full rounded-full bg-indigo-500 transition-all duration-500"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>

        <div className="card p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Active agents
          </p>
          <p className="mt-2 text-3xl font-bold text-white">
            {session.agents.length}
          </p>
          <p className="mt-2 text-xs text-slate-400">
            Participants in negotiation
          </p>
        </div>

        <div className="card p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Messages exchanged
          </p>
          <p className="mt-2 text-3xl font-bold text-white">
            {neg.turns.length}
          </p>
          <p className="mt-2 text-xs text-slate-400">
            Negotiation activity
          </p>
        </div>
      </section>

      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
        <section className="card min-w-0 overflow-hidden">
          <div className="flex items-center justify-between border-b border-slate-700/70 p-5">
            <div>
              <h2 className="text-lg font-semibold text-white">
                Negotiation transcript
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Live conversation between negotiation agents
              </p>
            </div>

            <span
              className={`rounded-full border px-3 py-1 text-xs font-medium ${
                neg.runState === 'finished'
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-400'
                  : neg.runState === 'error'
                    ? 'border-rose-500/30 bg-rose-500/10 text-rose-400'
                    : 'border-cyan-500/30 bg-cyan-500/10 text-cyan-400'
              }`}
            >
              {neg.runState === 'finished'
                ? 'Completed'
                : neg.runState === 'error'
                  ? 'Error'
                  : 'Live'}
            </span>
          </div>

          <div className="space-y-4 p-5">
            {neg.turns.length === 0 && neg.runState !== 'error' && (
              <Loading label="Waiting for the first offer…" />
            )}

            {neg.turns.map((turn, index) => (
              <TranscriptMessage
                key={
                  turn.client_action_id ??
                  `${turn.timestamp}-${index}`
                }
                turn={turn}
                color={agentColor(indexOf(turn.agent_id))}
                isYou={turn.agent_id === session.user_agent_id}
                offerFields={session.offer_fields}
              />
            ))}

            {thinking && (
              <div
                className="flex items-center gap-3 rounded-xl border border-indigo-500/20 bg-indigo-500/5 p-4"
                role="status"
              >
                <span className="h-2 w-2 animate-pulse rounded-full bg-indigo-400" />
                <p className="text-sm text-indigo-300">
                  {thinking.name} is thinking...
                </p>
              </div>
            )}

            {neg.error && <ErrorBox message={neg.error} />}

            {neg.runState === 'finished' && (
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-4">
                <p className="font-semibold text-emerald-400">
                  Negotiation completed
                </p>

                <p className="mt-1 text-sm text-slate-300">
                  Final status: {neg.finalStatus}
                </p>

                <Link
                  className="mt-3 inline-block text-sm font-medium text-emerald-400 underline"
                  to={`/outcome/${session.session_id}`}
                >
                  View full report
                </Link>
              </div>
            )}

            {neg.runState === 'awaiting_human' && yourAgent && (
              <HumanInput
                key={`${yourAgent.id}-${neg.turns.length}`}
                agentName={yourAgent.name}
                fields={session.offer_fields}
                disabled={neg.humanTurnPending}
                scenarioId={session.scenario_id}
                parameters={session.parameters}
                onSubmit={neg.sendHumanTurn}
              />
            )}

            <div ref={bottomRef} />
          </div>
        </section>

        <div className="min-w-0">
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
    </div>
  );
}
