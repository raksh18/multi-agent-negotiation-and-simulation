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
  const { data: session, error, loading, retry } = useAsync(() => api.getSession(sessionId), [sessionId]);
  const redirected = useRef(false);

  useEffect(() => {
    if (error?.startsWith('404:') && !redirected.current) {
      redirected.current = true;
      navigate('/', { replace: true });
    }
  }, [error, navigate]);

  if (loading) return <Loading label="Loading negotiation…" />;
  if (error?.startsWith('404:') || redirected.current) return null;
  if (error || !session) return <ErrorBox message={error ?? 'Session not found'} onRetry={retry} />;
  if (session.scenario_id === 'vendor-pricing' && session.negotiation_visibility === 'private') {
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
          (result): result is PromiseRejectedResult => result.status === 'rejected',
        );
        const notFound = failures.find((failure) => (failure.reason as Error).message.startsWith('404:'));
        if (notFound) throw notFound.reason;
        if (failures.length > 0) throw failures[0].reason;
        if (sessionResult.status !== 'fulfilled' || transcriptResult.status !== 'fulfilled') return;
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
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [session.session_id, latest?.status, navigate]);

  const indexOf = (id: string) => Math.max(0, session.agents.findIndex((agent) => agent.id === id));
  return (
    <div>
      <header className="mb-4">
        <h1 className="text-2xl font-bold">{latest?.vendor_name ?? latest?.scenario_name ?? session.vendor_name ?? session.scenario_name}</h1>
        <p className="text-sm text-ink-soft">Read-only vendor negotiation · Status: {latest?.status ?? 'active'}</p>
      </header>
      {error && <ErrorBox message={error} />}
      <div className="space-y-4">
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
        {turns.length === 0 && latest?.status === 'active' && <p className="text-sm text-ink-soft">Waiting for the vendor run to start…</p>}
        {latest?.status && latest.status !== 'active' && <p className="card p-4 text-sm">Negotiation ended: {latest.status}.</p>}
      </div>
    </div>
  );
}

function LiveArena({ session }: { session: Session }) {
  const neg = useNegotiation(session.session_id);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }); }, [neg.turns.length, neg.thinkingAgentId, neg.runState]);

  const indexOf = (id: string) => Math.max(0, session.agents.findIndex((a) => a.id === id));
  const thinking = session.agents.find((a) => a.id === neg.thinkingAgentId);
  const yourAgent = session.agents.find((a) => a.id === (neg.awaitingAgentId ?? session.user_agent_id));

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold">{session.scenario_name}</h1>
          <p className="text-sm text-ink-soft">{session.mode === 'practice' ? 'Practice mode' : 'Simulation mode'}</p>
        </div>
        {neg.runState === 'finished' && (
          <Link className="btn-primary" to={`/outcome/${session.session_id}`}>View outcome report</Link>
        )}
      </div>

      <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
        <div className="space-y-4">
          {neg.turns.length === 0 && neg.runState !== 'error' && <Loading label="Waiting for the first offer…" />}
          {neg.turns.map((t, i) => (
            <TranscriptMessage key={i} turn={t} color={agentColor(indexOf(t.agent_id))} isYou={t.agent_id === session.user_agent_id} offerFields={session.offer_fields} />
          ))}

          {thinking && <p className="text-sm italic text-ink-soft" role="status">{thinking.name} is thinking…</p>}
          {neg.error && <ErrorBox message={neg.error} />}

          {neg.runState === 'finished' && (
            <div className="card p-4 text-sm">
              Negotiation ended: <strong>{neg.finalStatus}</strong>.{' '}
              <Link className="font-medium text-teal underline" to={`/outcome/${session.session_id}`}>See the full report</Link>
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

        <MetricsPanel agents={session.agents} metrics={neg.metrics} maxRounds={session.max_rounds}
          turnCount={neg.turns.length} thinkingAgentId={neg.thinkingAgentId} deadlockMessage={neg.deadlockMessage} />
      </div>
    </div>
  );
}
