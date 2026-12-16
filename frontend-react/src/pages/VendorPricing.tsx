
import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  Store,
  Play,
  CheckCircle2,
  Clock3,
  AlertTriangle,
  XCircle,
  ArrowRight,
  ExternalLink,
  Package,
  Users,
  TrendingDown,
  Handshake,
  RefreshCw,
  Activity,
  CircleDollarSign,
  LoaderCircle,
} from 'lucide-react';
import clsx from 'clsx';

import { ErrorBox, Loading } from '../components/Status';
import { useAsync } from '../hooks/useAsync';
import { api, wsUrl } from '../lib/api';
import type {
  VendorPricingSession,
  VendorPricingVendorSession,
} from '../types';

type RunStatus =
  | 'connecting'
  | 'running'
  | 'agreement'
  | 'deadlock'
  | 'breakdown'
  | 'error';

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
    }
  }, [expireSession, pricingSessionId]);

  useEffect(() => {
    if (!isRunning) return;

    const timer = window.setInterval(() => {
      void refresh();
    }, 2000);

    return () => window.clearInterval(timer);
  }, [isRunning, refresh]);

  useEffect(
    () => () => {
      Object.values(sockets.current).forEach((socket) => socket.close());
    },
    [],
  );

  const startAll = () => {
    if (!session || hasStarted || expired.current) return;

    setHasStarted(true);
    setIsRunning(true);
    completed.current.clear();

    setRunStatuses(
      Object.fromEntries(
        session.vendors.map((vendor) => [vendor.session_id, 'connecting']),
      ),
    );

    const finish = (
      vendor: VendorPricingVendorSession,
      status: RunStatus,
      message?: string,
    ) => {
      if (completed.current.has(vendor.session_id)) return;

      completed.current.add(vendor.session_id);

      if (expired.current) return;

      setRunStatuses((previous) => ({
        ...previous,
        [vendor.session_id]: status,
      }));

      if (message) {
        setErrors((previous) => ({
          ...previous,
          [vendor.session_id]: message,
        }));
      }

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
        finish(
          vendor,
          'error',
          'Could not create the negotiation connection.',
        );
        return;
      }

      sockets.current[vendor.session_id] = socket;

      socket.onopen = () => {
        if (expired.current) {
          socket.close();
          return;
        }

        socket.send(JSON.stringify({ type: 'start' }));

        setRunStatuses((previous) => ({
          ...previous,
          [vendor.session_id]: 'running',
        }));
      };

      socket.onmessage = (event) => {
        if (expired.current) return;

        let message: {
          type?: string;
          status?: RunStatus;
          message?: string;
        };

        try {
          message = JSON.parse(event.data) as typeof message;
        } catch {
          return;
        }

        if (message.type === 'finished' && message.status) {
          finish(vendor, message.status);
          socket.close();
        } else if (message.type === 'error') {
          finish(
            vendor,
            'error',
            message.message ?? 'Negotiation failed.',
          );
          socket.close();
        }
      };

      socket.onerror = () => {
        finish(
          vendor,
          'error',
          'Could not connect to this negotiation.',
        );
      };

      socket.onclose = () => {
        if (!completed.current.has(vendor.session_id)) {
          finish(
            vendor,
            'error',
            'The negotiation connection closed before completion.',
          );
        }
      };
    });
  };

  if (loading) {
    return <Loading label="Loading vendor negotiations…" />;
  }

  if (error?.startsWith('404:') || expired.current) {
    return null;
  }

  if (error || !session) {
    return (
      <ErrorBox
        message={error ?? 'Vendor Pricing session not found'}
        onRetry={retry}
      />
    );
  }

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

  const unaccepted = session.vendors.filter(
    (vendor) => vendor.latest_quote && !vendor.final_quote,
  );

  const completedCount = Object.values(runStatuses).filter(
    (status) =>
      status === 'agreement' ||
      status === 'deadlock' ||
      status === 'breakdown' ||
      status === 'error',
  ).length;

  const progress = session.vendors.length
    ? (completedCount / session.vendors.length) * 100
    : 0;

  const errorCount = Object.values(runStatuses).filter(
    (status) => status === 'error',
  ).length;

  return (
    <div className="mx-auto max-w-6xl space-y-7">

      {/* Dashboard heading */}
      <header className="relative overflow-hidden rounded-3xl border border-indigo-400/20 bg-gradient-to-br from-[#1B2B4A] via-[#142039] to-[#101827] p-7 sm:p-9">
        <div className="pointer-events-none absolute -right-16 -top-24 h-64 w-64 rounded-full bg-indigo-500/10 blur-3xl" />

        <div className="relative">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.18em] text-indigo-300">
            <Store className="h-4 w-4" />
            Multi-vendor negotiation
          </div>

          <h1 className="mt-4 text-3xl font-bold text-white sm:text-4xl">
            Vendor Pricing Arena
          </h1>

          <p className="mt-2 max-w-2xl text-sm leading-7 text-slate-300">
            Compare independent vendor negotiations, monitor live progress,
            and review their final pricing offers.
          </p>

          <div className="mt-6 flex flex-wrap gap-3">
            <InfoChip
              icon={<Package className="h-4 w-4 text-indigo-300" />}
              label="Product"
              value={session.product}
            />

            <InfoChip
              icon={<Users className="h-4 w-4 text-cyan-300" />}
              label="Vendors"
              value={String(session.number_of_vendors)}
            />

            <InfoChip
              icon={<CircleDollarSign className="h-4 w-4 text-emerald-300" />}
              label="Currency"
              value={session.currency}
            />
          </div>
        </div>
      </header>

      {/* Overview */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          icon={<Store className="h-5 w-5 text-indigo-400" />}
          label="Total vendors"
          value={session.vendors.length}
        />

        <StatCard
          icon={<Handshake className="h-5 w-5 text-emerald-400" />}
          label="Accepted quotes"
          value={accepted.length}
        />

        <StatCard
          icon={<Clock3 className="h-5 w-5 text-cyan-400" />}
          label="Completed"
          value={completedCount}
        />

        <StatCard
          icon={<AlertTriangle className="h-5 w-5 text-amber-400" />}
          label="Errors"
          value={errorCount}
        />
      </section>

      {/* Run negotiations */}
      <section className="card overflow-hidden">
        <div className="flex flex-col justify-between gap-5 p-5 sm:flex-row sm:items-center sm:p-6">
          <div className="flex items-start gap-3">
            <div className="rounded-xl bg-indigo-500/10 p-3">
              <Activity className="h-6 w-6 text-indigo-400" />
            </div>

            <div>
              <h2 className="font-bold text-white">
                Negotiation control center
              </h2>

              <p className="mt-1 text-sm text-slate-400">
                Launch independent negotiations with all vendors simultaneously.
              </p>
            </div>
          </div>

          <button
            className="btn-primary shrink-0"
            type="button"
            onClick={startAll}
            disabled={hasStarted || isRunning}
          >
            {isRunning ? (
              <>
                <LoaderCircle className="h-4 w-4 animate-spin" />
                Negotiations running...
              </>
            ) : hasStarted ? (
              <>
                <CheckCircle2 className="h-4 w-4" />
                Negotiations launched
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Run all negotiations
              </>
            )}
          </button>
        </div>

        {hasStarted && (
          <div className="border-t border-slate-700/60 px-5 py-4 sm:px-6">
            <div className="flex items-center justify-between gap-3 text-xs">
              <span className="font-medium text-slate-300">
                Overall progress
              </span>

              <span className="tabular-nums text-slate-400">
                {completedCount} / {session.vendors.length} completed
              </span>
            </div>

            <div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all duration-500"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
        )}

        {isRunning && (
          <div className="flex items-center gap-2 border-t border-slate-700/60 bg-indigo-500/5 px-5 py-3 text-xs text-indigo-300 sm:px-6">
            <RefreshCw className="h-3.5 w-3.5 animate-spin" />
            Vendor sessions are running independently. Results refresh automatically.
          </div>
        )}

        {errorCount > 0 && (
          <div className="border-t border-rose-400/10 bg-rose-500/5 px-5 py-3 text-xs text-rose-300 sm:px-6">
            One or more negotiations could not complete. Review the vendor cards below.
          </div>
        )}
      </section>

      {refreshError && <ErrorBox message={refreshError} />}

      {/* Vendor cards */}
      <section className="space-y-4">
        <div className="flex items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold text-white">
              Vendor negotiations
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Each vendor maintains a separate negotiation session and history.
            </p>
          </div>

          <span className="rounded-lg border border-slate-700 bg-slate-800/60 px-3 py-2 text-xs text-slate-300">
            {session.vendors.length} vendors
          </span>
        </div>

        <div className="grid gap-5 md:grid-cols-2">
          {session.vendors.map((vendor, index) => (
            <VendorCard
              key={vendor.vendor_id}
              vendor={vendor}
              index={index}
              status={statusText(vendor)}
              runStatus={runStatuses[vendor.session_id]}
              error={errors[vendor.session_id]}
            />
          ))}
        </div>
      </section>

      {/* Accepted quotes */}
      {accepted.length > 0 && (
        <section className="card overflow-hidden">
          <div className="flex items-center gap-3 border-b border-slate-700/60 p-5">
            <div className="rounded-xl bg-emerald-500/10 p-2.5">
              <CheckCircle2 className="h-5 w-5 text-emerald-400" />
            </div>

            <div>
              <h2 className="font-bold text-white">
                Accepted vendor quotes
              </h2>
              <p className="text-xs text-slate-500">
                Final quotes recorded as accepted agreements.
              </p>
            </div>
          </div>

          <div className="grid gap-4 p-5 md:grid-cols-2">
            {accepted.map((vendor) => (
              <QuoteCard
                key={vendor.vendor_id}
                vendor={vendor}
                currency={session.currency}
                accepted
              />
            ))}
          </div>
        </section>
      )}

      {/* Unaccepted quotes */}
      {unaccepted.length > 0 && (
        <section className="card overflow-hidden">
          <div className="flex items-center gap-3 border-b border-slate-700/60 p-5">
            <div className="rounded-xl bg-amber-500/10 p-2.5">
              <Clock3 className="h-5 w-5 text-amber-400" />
            </div>

            <div>
              <h2 className="font-bold text-white">
                Latest unaccepted offers
              </h2>
              <p className="text-xs text-slate-500">
                These are latest offers, not confirmed agreements.
              </p>
            </div>
          </div>

          <div className="grid gap-4 p-5 md:grid-cols-2">
            {unaccepted.map((vendor) => (
              <QuoteCard
                key={vendor.vendor_id}
                vendor={vendor}
                currency={session.currency}
                accepted={false}
              />
            ))}
          </div>
        </section>
      )}

      {/* Footer navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-700/60 pt-6">
        <Link to="/" className="btn-ghost">
          <ArrowRight className="h-4 w-4 rotate-180" />
          Back to scenarios
        </Link>

        <span className="text-xs text-slate-500">
          Independent vendor negotiation sessions
        </span>
      </div>
    </div>
  );
}

function InfoChip({
  icon,
  label,
  value,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
}) {
  return (
    <div className="flex min-w-0 items-center gap-2 rounded-xl border border-slate-600/50 bg-slate-800/50 px-3 py-2">
      {icon}
      <div className="min-w-0">
        <p className="text-[10px] uppercase tracking-wider text-slate-500">
          {label}
        </p>
        <p className="truncate text-xs font-semibold text-white">
          {value}
        </p>
      </div>
    </div>
  );
}

function StatCard({
  icon,
  label,
  value,
}: {
  icon: React.ReactNode;
  label: string;
  value: number;
}) {
  return (
    <div className="card p-5">
      <div className="flex items-center justify-between">
        <p className="text-xs font-medium text-slate-400">{label}</p>
        {icon}
      </div>

      <p className="mt-3 text-2xl font-bold tabular-nums text-white">
        {value}
      </p>
    </div>
  );
}

function VendorCard({
  vendor,
  index,
  status,
  runStatus,
  error,
}: {
  vendor: VendorPricingVendorSession;
  index: number;
  status: string;
  runStatus?: RunStatus;
  error?: string;
}) {
  const statusStyle =
    runStatus === 'agreement'
      ? 'border-emerald-400/20 bg-emerald-500/10 text-emerald-300'
      : runStatus === 'deadlock' || runStatus === 'breakdown'
        ? 'border-amber-400/20 bg-amber-500/10 text-amber-300'
        : runStatus === 'error'
          ? 'border-rose-400/20 bg-rose-500/10 text-rose-300'
          : runStatus === 'running' || runStatus === 'connecting'
            ? 'border-indigo-400/20 bg-indigo-500/10 text-indigo-300'
            : 'border-slate-600 bg-slate-800 text-slate-300';

  const StatusIcon =
    runStatus === 'agreement'
      ? CheckCircle2
      : runStatus === 'deadlock' || runStatus === 'breakdown'
        ? AlertTriangle
        : runStatus === 'error'
          ? XCircle
          : runStatus === 'running' || runStatus === 'connecting'
            ? LoaderCircle
            : Clock3;

  const progress = vendor.max_rounds > 0
    ? Math.min(100, (vendor.current_round / vendor.max_rounds) * 100)
    : 0;

  return (
    <article className="card overflow-hidden transition-all duration-200 hover:-translate-y-0.5 hover:border-indigo-400/40">
      <div className="h-1" style={{ backgroundColor: `hsl(${index * 55 + 220}, 75%, 65%)` }} />

      <div className="p-5">
        <div className="flex items-start justify-between gap-3">
          <div className="flex min-w-0 items-center gap-3">
            <div
              className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-indigo-500/10"
            >
              <Store className="h-5 w-5 text-indigo-300" />
            </div>

            <div className="min-w-0">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                Vendor {index + 1}
              </p>

              <h3 className="mt-1 truncate font-bold text-white">
                {vendor.vendor_name}
              </h3>
            </div>
          </div>

          <span
            className={clsx(
              'inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-1 text-[10px] font-semibold',
              statusStyle,
            )}
          >
            <StatusIcon
              className={clsx(
                'h-3.5 w-3.5',
                (runStatus === 'running' || runStatus === 'connecting') &&
                  'animate-spin',
              )}
            />
            {status}
          </span>
        </div>

        <div className="mt-5 rounded-xl bg-slate-800/50 p-4">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400">Negotiation round</span>

            <span className="font-semibold tabular-nums text-white">
              {vendor.current_round} / {vendor.max_rounds}
            </span>
          </div>

          <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-slate-700">
            <div
              className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all duration-500"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>

        {error && (
          <div className="mt-4 rounded-lg border border-rose-400/20 bg-rose-500/5 p-3 text-xs leading-5 text-rose-300">
            {error}
          </div>
        )}

        <Link
          className="btn-ghost mt-4 w-full"
          to={`/arena/${vendor.session_id}`}
        >
          Open negotiation transcript
          <ExternalLink className="h-4 w-4" />
        </Link>
      </div>
    </article>
  );
}

function QuoteCard({
  vendor,
  currency,
  accepted,
}: {
  vendor: VendorPricingVendorSession;
  currency: string;
  accepted: boolean;
}) {
  const quote = accepted ? vendor.final_quote : vendor.latest_quote;

  if (!quote) return null;

  return (
    <article
      className={clsx(
        'rounded-2xl border p-5',
        accepted
          ? 'border-emerald-400/20 bg-emerald-500/5'
          : 'border-amber-400/20 bg-amber-500/5',
      )}
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="font-bold text-white">
            {vendor.vendor_name}
          </h3>

          <p className="mt-1 text-xs text-slate-400">
            {accepted ? 'Final accepted quote' : 'Latest pending offer'}
          </p>
        </div>

        {accepted ? (
          <CheckCircle2 className="h-5 w-5 text-emerald-400" />
        ) : (
          <Clock3 className="h-5 w-5 text-amber-400" />
        )}
      </div>

      <dl className="mt-5 space-y-3">
        {Object.entries(quote).map(([key, value]) => (
          <div
            key={key}
            className="flex items-center justify-between gap-4 border-b border-slate-700/50 pb-2 last:border-0 last:pb-0"
          >
            <dt className="text-xs capitalize text-slate-400">
              {key.replace(/_/g, ' ')}
            </dt>

            <dd
              className={clsx(
                'text-right text-sm font-semibold text-white',
                key === 'unit_price' && 'text-base text-emerald-300',
              )}
            >
              {key === 'unit_price' ? `${currency} ` : ''}
              {String(value)}
            </dd>
          </div>
        ))}
      </dl>
    </article>
  );
}
