
import { Link, useParams } from 'react-router-dom';
import {
  Download,
  Trophy,
  AlertTriangle,
  Handshake,
  FileText,
  FileJson,
  FileSpreadsheet,
  Target,
  TrendingDown,
  Clock3,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  XCircle,
} from 'lucide-react';
import clsx from 'clsx';

import { api } from '../lib/api';
import { useAsync } from '../hooks/useAsync';
import { ErrorBox, Loading } from '../components/Status';
import ConcessionChart from '../components/ConcessionChart';
import {
  downloadReportPDF,
  downloadTranscriptCSV,
  downloadTranscriptJSON,
} from '../lib/report';
import { agentColor, formatValue, humanize } from '../lib/utils';

export default function Outcome() {
  const { sessionId = '' } = useParams();

  const { data, error, loading, retry } = useAsync(
    async () => {
      const [report, transcript] = await Promise.all([
        api.getReport(sessionId),
        api.getTranscript(sessionId),
      ]);

      return { report, transcript };
    },
    [sessionId],
  );

  if (loading) {
    return <Loading label="Building negotiation report…" />;
  }

  if (error || !data) {
    return (
      <ErrorBox
        message={error ?? 'Report not found'}
        onRetry={retry}
      />
    );
  }

  const { report, transcript } = data;
  const agreed = report.status === 'agreement';
  const deadlock = report.status === 'deadlock';
  const terms = Object.entries(report.terms);

  const outcomeTitle = agreed
    ? 'Agreement successfully reached'
    : deadlock
      ? 'Negotiation ended in deadlock'
      : 'Negotiation breakdown';

  const OutcomeIcon = agreed
    ? Trophy
    : deadlock
      ? AlertTriangle
      : XCircle;

  const totalConcessions = report.agents.reduce(
    (sum, agent) => sum + (agent.concessions_made ?? 0),
    0,
  );

  const evaluatedAgents = report.agents.filter(
    (agent) => agent.satisfaction != null,
  );

  const averageSatisfaction =
    evaluatedAgents.length > 0
      ? Math.round(
          evaluatedAgents.reduce(
            (sum, agent) => sum + (agent.satisfaction ?? 0),
            0,
          ) / evaluatedAgents.length,
        )
      : null;

  return (
    <div className="mx-auto max-w-6xl space-y-7">

      {/* Page heading */}
      <div>
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.18em] text-indigo-400">
          <Target className="h-4 w-4" />
          Negotiation analytics
        </div>

        <h1 className="mt-3 text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Final outcome
        </h1>

        <p className="mt-2 text-sm text-slate-400">
          Review the negotiation results, agent performance, and final terms.
        </p>
      </div>

      {/* Outcome banner */}
      <section
        className={clsx(
          'relative overflow-hidden rounded-3xl border p-6 sm:p-8',
          agreed
            ? 'border-emerald-400/20 bg-gradient-to-br from-emerald-500/15 via-[#142B35] to-[#101827]'
            : deadlock
              ? 'border-amber-400/20 bg-gradient-to-br from-amber-500/10 via-[#292538] to-[#101827]'
              : 'border-rose-400/20 bg-gradient-to-br from-rose-500/10 via-[#2C2030] to-[#101827]',
        )}
      >
        <div className="pointer-events-none absolute -right-16 -top-20 h-64 w-64 rounded-full bg-indigo-500/10 blur-3xl" />

        <div className="relative">
          <div className="flex flex-wrap items-start justify-between gap-5">
            <div className="flex items-start gap-4">
              <div
                className={clsx(
                  'rounded-2xl p-3',
                  agreed
                    ? 'bg-emerald-500/15 text-emerald-300'
                    : deadlock
                      ? 'bg-amber-500/15 text-amber-300'
                      : 'bg-rose-500/15 text-rose-300',
                )}
              >
                <OutcomeIcon className="h-8 w-8" />
              </div>

              <div>
                <span
                  className={clsx(
                    'inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold',
                    agreed
                      ? 'border-emerald-400/20 bg-emerald-500/10 text-emerald-300'
                      : deadlock
                        ? 'border-amber-400/20 bg-amber-500/10 text-amber-300'
                        : 'border-rose-400/20 bg-rose-500/10 text-rose-300',
                  )}
                >
                  {agreed ? 'SUCCESS' : deadlock ? 'DEADLOCK' : 'UNSUCCESSFUL'}
                </span>

                <h2 className="mt-3 text-2xl font-bold text-white sm:text-3xl">
                  {outcomeTitle}
                </h2>

                <p className="mt-2 text-sm text-slate-300">
                  {report.scenario_name}
                </p>
              </div>
            </div>

            {agreed && (
              <div className="hidden rounded-2xl border border-emerald-400/20 bg-emerald-500/10 p-4 sm:block">
                <Handshake className="h-9 w-9 text-emerald-300" />
              </div>
            )}
          </div>

          <p className="mt-6 max-w-3xl text-sm leading-7 text-slate-300">
            {report.summary}
          </p>

          <div className="mt-6 flex flex-wrap gap-3">
            <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-black/10 px-4 py-3">
              <Clock3 className="h-4 w-4 text-indigo-300" />
              <div>
                <p className="text-[10px] uppercase tracking-wider text-slate-500">
                  Rounds elapsed
                </p>
                <p className="text-sm font-semibold text-white">
                  {report.rounds_elapsed}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-black/10 px-4 py-3">
              <Target className="h-4 w-4 text-cyan-300" />
              <div>
                <p className="text-[10px] uppercase tracking-wider text-slate-500">
                  Agents
                </p>
                <p className="text-sm font-semibold text-white">
                  {report.agents.length}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-black/10 px-4 py-3">
              <TrendingDown className="h-4 w-4 text-violet-300" />
              <div>
                <p className="text-[10px] uppercase tracking-wider text-slate-500">
                  Mode
                </p>
                <p className="text-sm font-semibold capitalize text-white">
                  {report.mode}
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Performance overview */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <div className="card p-5">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium text-slate-400">
              Negotiation outcome
            </p>
            <Handshake className="h-5 w-5 text-emerald-400" />
          </div>

          <p className="mt-3 text-xl font-bold text-white">
            {agreed ? 'Agreement' : deadlock ? 'Deadlock' : 'Breakdown'}
          </p>

          <p className="mt-1 text-xs text-slate-500">
            Final session status
          </p>
        </div>

        <div className="card p-5">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium text-slate-400">
              Total concessions
            </p>
            <TrendingDown className="h-5 w-5 text-violet-400" />
          </div>

          <p className="mt-3 text-2xl font-bold tabular-nums text-white">
            {totalConcessions}
          </p>

          <p className="mt-1 text-xs text-slate-500">
            Across all evaluated agents
          </p>
        </div>

        <div className="card p-5 sm:col-span-2 lg:col-span-1">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium text-slate-400">
              Average satisfaction
            </p>
            <Target className="h-5 w-5 text-cyan-400" />
          </div>

          <p className="mt-3 text-2xl font-bold tabular-nums text-white">
            {averageSatisfaction == null
              ? 'N/A'
              : `${averageSatisfaction}%`}
          </p>

          <p className="mt-1 text-xs text-slate-500">
            Based on available agent evaluations
          </p>
        </div>
      </section>

      {/* Final terms and agent performance */}
      <div className="grid gap-6 lg:grid-cols-2">

        {/* Final terms */}
        <section className="card overflow-hidden">
          <div className="flex items-center gap-3 border-b border-slate-700/60 p-5">
            <div className="rounded-xl bg-emerald-500/10 p-2.5">
              <Handshake className="h-5 w-5 text-emerald-400" />
            </div>

            <div>
              <h2 className="font-bold text-white">
                Final negotiation terms
              </h2>
              <p className="text-xs text-slate-500">
                The recorded final terms of the session.
              </p>
            </div>
          </div>

          <div className="p-5">
            {terms.length === 0 ? (
              <div className="py-8 text-center">
                <AlertTriangle className="mx-auto h-8 w-8 text-amber-400" />
                <p className="mt-3 text-sm font-medium text-slate-300">
                  No terms were agreed.
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  This session did not produce a final agreement.
                </p>
              </div>
            ) : (
              <dl className="divide-y divide-slate-700/60">
                {terms.map(([key, value]) => (
                  <div
                    key={key}
                    className="flex items-center justify-between gap-4 py-4 first:pt-0 last:pb-0"
                  >
                    <dt className="text-sm text-slate-400">
                      {humanize(key)}
                    </dt>

                    <dd className="text-right text-sm font-semibold text-white">
                      {formatValue(value)}
                    </dd>
                  </div>
                ))}
              </dl>
            )}
          </div>
        </section>

        {/* Agent satisfaction */}
        <section className="card overflow-hidden">
          <div className="flex items-center gap-3 border-b border-slate-700/60 p-5">
            <div className="rounded-xl bg-indigo-500/10 p-2.5">
              <Target className="h-5 w-5 text-indigo-400" />
            </div>

            <div>
              <h2 className="font-bold text-white">
                Agent performance
              </h2>
              <p className="text-xs text-slate-500">
                Objective satisfaction and concessions.
              </p>
            </div>
          </div>

          <div className="space-y-6 p-5">
            {report.agents.map((agent, index) => {
              const satisfaction = agent.satisfaction;
              const safeSatisfaction =
                satisfaction == null
                  ? 0
                  : Math.max(0, Math.min(100, satisfaction));

              return (
                <div key={agent.agent_id}>
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      <div
                        className="h-3 w-3 shrink-0 rounded-full"
                        style={{ backgroundColor: agentColor(index) }}
                      />

                      <p className="truncate text-sm font-semibold text-white">
                        {agent.name}
                      </p>
                    </div>

                    <span className="shrink-0 text-sm font-bold tabular-nums text-white">
                      {satisfaction == null
                        ? 'Not evaluated'
                        : `${Math.round(satisfaction)}%`}
                    </span>
                  </div>

                  {satisfaction != null && (
                    <div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full transition-all duration-700"
                        style={{
                          width: `${safeSatisfaction}%`,
                          backgroundColor: agentColor(index),
                        }}
                      />
                    </div>
                  )}

                  <p className="mt-2 text-xs leading-5 text-slate-500">
                    {agent.concessions_made == null
                      ? 'Concessions not evaluated'
                      : `${agent.concessions_made} concessions made`}
                    {agent.notes ? ` · ${agent.notes}` : ''}
                  </p>
                </div>
              );
            })}

            {report.agents.length === 0 && (
              <p className="py-6 text-center text-sm text-slate-500">
                No agent evaluation data available.
              </p>
            )}
          </div>
        </section>
      </div>

      {/* Concession timeline */}
      <section className="card overflow-hidden">
        <div className="flex items-center gap-3 border-b border-slate-700/60 p-5">
          <div className="rounded-xl bg-violet-500/10 p-2.5">
            <TrendingDown className="h-5 w-5 text-violet-400" />
          </div>

          <div>
            <h2 className="font-bold text-white">
              Concession timeline
            </h2>
            <p className="text-xs text-slate-500">
              Visualize how agent positions changed during negotiation.
            </p>
          </div>
        </div>

        <div className="p-5">
          {report.concession_timeline.length > 0 ? (
            <ConcessionChart
              points={report.concession_timeline}
              agents={report.agents}
            />
          ) : (
            <div className="py-10 text-center">
              <TrendingDown className="mx-auto h-8 w-8 text-slate-600" />
              <p className="mt-3 text-sm text-slate-400">
                No concession timeline data available.
              </p>
            </div>
          )}
        </div>
      </section>

      {/* Export reports */}
      <section className="card p-5 sm:p-6">
        <div className="flex flex-col justify-between gap-5 sm:flex-row sm:items-center">
          <div>
            <div className="flex items-center gap-2">
              <FileText className="h-5 w-5 text-indigo-400" />
              <h2 className="font-bold text-white">
                Export negotiation report
              </h2>
            </div>

            <p className="mt-2 text-sm text-slate-400">
              Download your session report and complete negotiation transcript.
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              className="btn-primary"
              onClick={() => downloadReportPDF(report, transcript)}
            >
              <Download className="h-4 w-4" />
              PDF Report
            </button>

            <button
              className="btn-ghost"
              onClick={() => downloadTranscriptCSV(sessionId, transcript)}
            >
              <FileSpreadsheet className="h-4 w-4" />
              CSV
            </button>

            <button
              className="btn-ghost"
              onClick={() => downloadTranscriptJSON(sessionId, transcript)}
            >
              <FileJson className="h-4 w-4" />
              JSON
            </button>
          </div>
        </div>
      </section>

      {/* Navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-700/60 pt-6">
        <Link
          className="btn-ghost"
          to={`/arena/${sessionId}`}
        >
          <ArrowLeft className="h-4 w-4" />
          Back to transcript
        </Link>

        <Link
          className="btn-primary"
          to="/"
        >
          New negotiation
          <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
    </div>
  );
}
