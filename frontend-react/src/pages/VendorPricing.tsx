import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { ErrorBox, Loading } from '../components/Status';
import { useAsync } from '../hooks/useAsync';
import { api, wsUrl } from '../lib/api';
import type { VendorPricingSession, VendorPricingVendorSession } from '../types';

type RunStatus = 'connecting' | 'running' | 'agreement' | 'deadlock' | 'breakdown' | 'error';

export default function VendorPricing() {
  const { pricingSessionId = '' } = useParams();
  const navigate = useNavigate();
  const { data, error, loading, retry } = useAsync(
    () => api.getVendorPricingSession(pricingSessionId),
    [pricingSessionId],
  );
  const [session, setSession] = useState<VendorPricingSession | null>(null);
  const [runStatuses, setRunStatuses] = useState<Record<string, RunStatus>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [hasStarted, setHasStarted] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const sockets = useRef<Record<string, WebSocket>>({});
  const completed = useRef<Set<string>>(new Set());
  const expired = useRef(false);

  const expireSession = useCallback(() => {
    if (expired.current) return;
    expired.current = true;
    setIsRunning(false);
    setSession(null);
    Object.values(sockets.current).forEach((socket) => socket.close());
    sockets.current = {};
    navigate('/configure/vendor-pricing', { replace: true });
  }, [navigate]);

  useEffect(() => {
    if (error?.startsWith('404:')) expireSession();
  }, [error, expireSession]);

  useEffect(() => {
    if (data && !expired.current) setSession(data);
  }, [data]);

  const refresh = useCallback(async () => {
    if (expired.current) return;
    try {
      const nextSession = await api.getVendorPricingSession(pricingSessionId);
      if (!expired.current) {
        setSession(nextSession);
        setRefreshError(null);
      }
    } catch (e) {
      if (expired.current) return;
      const message = (e as Error).message;
      if (message.startsWith('404:')) {
        expireSession();
      } else {
        setRefreshError(message);
      }
      // Keep the most recent good response visible through a temporary API failure.
    }
  }, [expireSession, pricingSessionId]);

  useEffect(() => {
    if (!isRunning) return;
    const timer = window.setInterval(() => { void refresh(); }, 2000);
    return () => window.clearInterval(timer);
  }, [isRunning, refresh]);

  useEffect(() => () => {
    Object.values(sockets.current).forEach((socket) => socket.close());
  }, []);

  const startAll = () => {
    if (!session || hasStarted || expired.current) return;
    setHasStarted(true);
    setIsRunning(true);
    completed.current.clear();
    setRunStatuses(Object.fromEntries(session.vendors.map((vendor) => [vendor.session_id, 'connecting'])));

    const finish = (vendor: VendorPricingVendorSession, status: RunStatus, message?: string) => {
      if (completed.current.has(vendor.session_id)) return;
      completed.current.add(vendor.session_id);
      if (expired.current) return;
      setRunStatuses((previous) => ({ ...previous, [vendor.session_id]: status }));
      if (message) setErrors((previous) => ({ ...previous, [vendor.session_id]: message }));
      if (completed.current.size === session.vendors.length) {
        setIsRunning(false);
        void refresh();
      }
    };

    session.vendors.forEach((vendor) => {
      let socket: WebSocket;
      try {
        socket = new WebSocket(wsUrl(vendor.session_id));
      } catch {
        finish(vendor, 'error', 'Could not create the negotiation connection.');
        return;
      }
      sockets.current[vendor.session_id] = socket;
      socket.onopen = () => {
        if (expired.current) { socket.close(); return; }
        socket.send(JSON.stringify({ type: 'start' }));
        setRunStatuses((previous) => ({ ...previous, [vendor.session_id]: 'running' }));
      };
      socket.onmessage = (event) => {
        if (expired.current) return;
        let message: { type?: string; status?: RunStatus; message?: string };
        try { message = JSON.parse(event.data) as typeof message; } catch { return; }
        if (message.type === 'finished' && message.status) {
          finish(vendor, message.status);
          socket.close();
        } else if (message.type === 'error') {
          finish(vendor, 'error', message.message ?? 'Negotiation failed.');
          socket.close();
        }
      };
      socket.onerror = () => finish(vendor, 'error', 'Could not connect to this negotiation.');
      socket.onclose = () => {
        if (!completed.current.has(vendor.session_id)) {
          finish(vendor, 'error', 'The negotiation connection closed before completion.');
        }
      };
    });
  };

  if (loading) return <Loading label="Loading vendor negotiations…" />;
  if (error?.startsWith('404:') || expired.current) return null;
  if (error || !session) return <ErrorBox message={error ?? 'Vendor Pricing session not found'} onRetry={retry} />;

  const statusText = (vendor: VendorPricingVendorSession) => {
    const status = runStatuses[vendor.session_id];
    if (status === 'connecting') return 'Connecting';
    if (status === 'running') return 'Negotiating';
    if (status === 'agreement') return 'Agreement reached';
    if (status === 'deadlock') return 'Deadlock';
    if (status === 'breakdown') return 'Ended without agreement';
    if (status === 'error') return 'Connection/provider error';
    return vendor.status === 'active' ? 'Ready' : vendor.status;
  };

  const accepted = session.vendors.filter((vendor) => vendor.final_quote);
  const unaccepted = session.vendors.filter((vendor) => vendor.latest_quote && !vendor.final_quote);

  return (
    <div className="space-y-6">
      <header>
        <p className="text-sm font-medium text-teal">Vendor Pricing session</p>
        <h1 className="mt-1 text-3xl font-bold">{session.product}</h1>
        <p className="mt-2 text-sm text-ink-soft">
          Quantity: {session.quantity.toLocaleString()} · Currency: {session.currency} · Vendors: {session.number_of_vendors}
        </p>
      </header>

      <section className="card p-5">
        <h2 className="font-semibold">Independent vendor negotiations</h2>
        <p className="mt-1 text-sm text-ink-soft">Each vendor has a separate negotiation and history.</p>
        <button className="btn-primary mt-4" type="button" onClick={startAll} disabled={hasStarted || isRunning}>
          {isRunning ? 'Negotiations running…' : hasStarted ? 'Negotiations launched' : 'Run all negotiations'}
        </button>
        {Object.values(runStatuses).some((status) => status === 'error') && (
          <p className="mt-3 text-sm text-brick">One or more negotiations could not complete. Review the vendor cards below.</p>
        )}
      </section>
      {refreshError && <ErrorBox message={refreshError} />}

      <section className="grid gap-4 md:grid-cols-2">
        {session.vendors.map((vendor, index) => (
          <article key={vendor.vendor_id} className="card p-5">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-xs uppercase tracking-wide text-ink-soft">Vendor {index + 1}</p>
                <h2 className="mt-1 text-lg font-semibold">{vendor.vendor_name}</h2>
              </div>
              <span className="rounded-full bg-teal-tint px-3 py-1 text-xs text-teal">Independent vendor</span>
            </div>
            <p className="mt-3 text-sm">Status: {statusText(vendor)}</p>
            <p className="mt-1 text-sm text-ink-soft">Round: {vendor.current_round} / {vendor.max_rounds}</p>
            {errors[vendor.session_id] && <p className="mt-2 text-sm text-brick">{errors[vendor.session_id]}</p>}
            <Link className="btn-ghost mt-4 inline-flex" to={`/arena/${vendor.session_id}`}>Open negotiation transcript</Link>
          </article>
        ))}
      </section>

      {accepted.length > 0 && (
        <section className="card p-5">
          <h2 className="text-lg font-semibold">Accepted quotes</h2>
          <div className="mt-4 grid gap-3 md:grid-cols-2">
            {accepted.map((vendor) => <QuoteCard key={vendor.vendor_id} vendor={vendor} currency={session.currency} accepted />)}
          </div>
        </section>
      )}

      {unaccepted.length > 0 && (
        <section className="card p-5">
          <h2 className="text-lg font-semibold">Latest unaccepted offers</h2>
          <p className="mt-1 text-sm text-ink-soft">These offers are not agreements.</p>
          <div className="mt-4 grid gap-3 md:grid-cols-2">
            {unaccepted.map((vendor) => <QuoteCard key={vendor.vendor_id} vendor={vendor} currency={session.currency} accepted={false} />)}
          </div>
        </section>
      )}

      <Link to="/" className="text-sm text-teal underline">Back to scenarios</Link>
    </div>
  );
}

function QuoteCard({ vendor, currency, accepted }: { vendor: VendorPricingVendorSession; currency: string; accepted: boolean }) {
  const quote = accepted ? vendor.final_quote : vendor.latest_quote;
  if (!quote) return null;
  return (
    <article className="rounded-lg border border-line p-4">
      <h3 className="font-semibold">{vendor.vendor_name}</h3>
      <dl className="mt-3 space-y-2 text-sm">
        {Object.entries(quote).map(([key, value]) => (
          <div key={key} className="flex justify-between gap-4">
            <dt className="text-ink-soft">{key.replace(/_/g, ' ')}</dt>
            <dd className="text-right font-medium">{key === 'unit_price' ? `${currency} ` : ''}{String(value)}</dd>
          </div>
        ))}
      </dl>
    </article>
  );
}
