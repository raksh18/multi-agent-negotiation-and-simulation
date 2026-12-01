import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useAsync } from '../hooks/useAsync';
import { api, wsUrl } from '../lib/api';
import type { VendorPricingSession, VendorPricingVendorSession } from '../types';
import { ErrorBox, Loading } from '../components/Status';

type VendorRunStatus = 'idle' | 'connecting' | 'running' | 'agreement' | 'deadlock' | 'breakdown' | 'error';
type SocketEvent = { type?: string; status?: VendorRunStatus; message?: string };

function statusLabel(status: VendorRunStatus | undefined, backendStatus: string): string {
  if (!status || status === 'idle') return backendStatus;
  if (status === 'connecting') return 'Connecting…';
  if (status === 'running') return 'Negotiating';
  if (status === 'agreement') return 'Agreement reached';
  if (status === 'deadlock') return 'Deadlock';
  if (status === 'breakdown') return 'No agreement';
  return 'Connection error';
}

export default function VendorPricing() {
  const { pricingSessionId = '' } = useParams();
  const { data, error, loading, retry } = useAsync(
    () => api.getVendorPricingSession(pricingSessionId), [pricingSessionId],
  );
  const [session, setSession] = useState<VendorPricingSession | null>(null);
  const [runStatuses, setRunStatuses] = useState<Record<string, VendorRunStatus>>({});
  const [isRunning, setIsRunning] = useState(false);
  const [hasStarted, setHasStarted] = useState(false);
  const socketsRef = useRef<Record<string, WebSocket>>({});
  const completedRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    if (data) setSession(data);
  }, [data]);

  const refreshSession = useCallback(async () => {
    try {
      const latest = await api.getVendorPricingSession(pricingSessionId);
      setSession(latest);
    } catch {
      // Keep the last successful snapshot visible if a refresh temporarily fails.
    }
  }, [pricingSessionId]);

  useEffect(() => {
    if (!isRunning) return;
    const timer = window.setInterval(() => { void refreshSession(); }, 2500);
    return () => window.clearInterval(timer);
  }, [isRunning, refreshSession]);

  useEffect(() => () => {
    Object.values(socketsRef.current).forEach((socket) => socket.close());
    socketsRef.current = {};
  }, []);

  const startAllNegotiations = () => {
    if (!session || hasStarted) return;
    setHasStarted(true);
    setIsRunning(true);
    completedRef.current.clear();
    setRunStatuses(Object.fromEntries(session.vendors.map((vendor) => [vendor.session_id, 'connecting'])));

    const finishVendor = (vendor: VendorPricingVendorSession, status: VendorRunStatus) => {
      if (completedRef.current.has(vendor.session_id)) return;
      completedRef.current.add(vendor.session_id);
      setRunStatuses((current) => ({ ...current, [vendor.session_id]: status }));
      if (completedRef.current.size === session.vendors.length) {
        setIsRunning(false);
        void refreshSession();
      }
    };

    // Each socket targets a different negotiation ID, so vendor histories remain isolated.
    session.vendors.forEach((vendor) => {
      let socket: WebSocket;
      try {
        socket = new WebSocket(wsUrl(vendor.session_id));
      } catch {
        finishVendor(vendor, 'error');
        return;
      }
      socketsRef.current[vendor.session_id] = socket;
      socket.onopen = () => {
        socket.send(JSON.stringify({ type: 'start' }));
        setRunStatuses((current) => ({ ...current, [vendor.session_id]: 'running' }));
      };
      socket.onmessage = (event) => {
        let message: SocketEvent;
        try { message = JSON.parse(event.data) as SocketEvent; } catch { return; }
        if (message.type === 'finished' && message.status) {
          finishVendor(vendor, message.status);
          socket.close();
        } else if (message.type === 'error') {
          finishVendor(vendor, 'error');
          socket.close();
        }
      };
      socket.onerror = () => finishVendor(vendor, 'error');
      socket.onclose = () => {
        if (!completedRef.current.has(vendor.session_id)) finishVendor(vendor, 'error');
      };
    });
  };

  if (loading) return <Loading label="Loading vendor agents…" />;
  if (error || !session) return <ErrorBox message={error ?? 'Pricing session not found'} onRetry={retry} />;

  const completedCount = Object.values(runStatuses).filter((status) =>
    status === 'agreement' || status === 'deadlock' || status === 'breakdown' || status === 'error',
  ).length;
  const vendorsWithQuotes = session.vendors.filter((vendor) => vendor.final_quote);

  return (
    <div className="space-y-6">
      <div>
        <p className="text-sm font-medium text-teal">Independent vendor pricing session</p>
        <h1 className="mt-1 text-3xl font-bold">{session.product}</h1>
        <p className="mt-2 text-sm text-ink-soft">
          Quantity: {session.quantity.toLocaleString()} · Vendors: {session.number_of_vendors} · Private negotiations
        </p>
      </div>
      <div className="rounded-lg border border-line bg-white p-4">
        <h2 className="font-semibold">Independent vendor negotiations</h2>
        <p className="mt-1 text-sm text-ink-soft">
          Each vendor negotiates in a separate private session. Only negotiation progress and final quotations are collected here.
        </p>
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <button className="btn-primary" type="button" onClick={startAllNegotiations} disabled={hasStarted || isRunning}>
            {isRunning ? 'Negotiations running…' : hasStarted ? 'Negotiations launched' : 'Run All Negotiations'}
          </button>
          {hasStarted && (
            <span className="text-sm text-ink-soft">
              {isRunning ? `${completedCount} of ${session.vendors.length} vendors finished` : 'All vendor connections have finished'}
            </span>
          )}
        </div>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        {session.vendors.map((vendor, index) => {
          const runStatus = runStatuses[vendor.session_id];
          return (
            <article key={vendor.vendor_id} className="card p-5">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="text-xs font-medium uppercase tracking-wide text-ink-soft">Vendor {index + 1}</p>
                  <h2 className="mt-1 text-lg font-semibold">{vendor.vendor_name}</h2>
                </div>
                <span className="rounded-full bg-teal-tint px-3 py-1 text-xs font-medium text-teal">{vendor.strategy}</span>
              </div>
              <p className="mt-3 text-sm text-ink-soft">Status: {statusLabel(runStatus, vendor.status)}</p>
              {vendor.current_round !== undefined && (
                <p className="mt-1 text-sm text-ink-soft">Round: {vendor.current_round} / {vendor.max_rounds ?? session.max_rounds}</p>
              )}
              <Link className="btn-ghost mt-4 inline-flex" to={`/arena/${vendor.session_id}`}>
                Open private negotiation
              </Link>
            </article>
          );
        })}
      </div>
      {vendorsWithQuotes.length > 0 && (
        <section className="card p-5">
          <h2 className="text-lg font-semibold">Final quotation comparison</h2>
          <p className="mt-1 text-sm text-ink-soft">Only completed agreements are included in this comparison.</p>
          <div className="mt-4 grid gap-3 md:grid-cols-2">
            {vendorsWithQuotes.map((vendor) => (
              <article key={vendor.vendor_id} className="rounded-lg border border-line p-4">
                <h3 className="font-semibold">{vendor.vendor_name}</h3>
                <dl className="mt-3 space-y-2 text-sm">
                  {Object.entries(vendor.final_quote ?? {}).map(([key, value]) => (
                    <div key={key} className="flex justify-between gap-4">
                      <dt className="text-ink-soft">{key.split('_').join(' ')}</dt>
                      <dd className="text-right font-medium">{String(value)}{key === 'unit_price' ? ` ${session.currency}` : ''}</dd>
                    </div>
                  ))}
                </dl>
              </article>
            ))}
          </div>
        </section>
      )}
      <Link to="/" className="text-sm text-teal underline">Back to scenarios</Link>
    </div>
  );
}
