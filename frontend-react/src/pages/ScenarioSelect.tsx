
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Bot,
  Sparkles,
  Users,
  Workflow,
  BriefcaseBusiness,
  Handshake,
  ShoppingCart,
  Zap,
} from 'lucide-react';

import { loadScenarios } from '../lib/api';
import { useAsync } from '../hooks/useAsync';
import { ErrorBox, Loading } from '../components/Status';
import OfflineNotice from '../components/OfflineNotice';

const SCENARIO_ICONS = [
  BriefcaseBusiness,
  Handshake,
  ShoppingCart,
  Workflow,
];

const SCENARIO_COLORS = [
  'from-indigo-500/20 to-blue-500/5 border-indigo-400/20',
  'from-violet-500/20 to-purple-500/5 border-violet-400/20',
  'from-cyan-500/20 to-teal-500/5 border-cyan-400/20',
  'from-amber-500/20 to-orange-500/5 border-amber-400/20',
];

export default function ScenarioSelect() {
  const {
    data: result,
    error,
    loading,
    retry,
  } = useAsync(() => loadScenarios(), []);

  const data = result?.data;

  return (
    <div className="space-y-10">

      {/* Hero section */}
      <section className="relative overflow-hidden rounded-3xl border border-indigo-400/20 bg-gradient-to-br from-[#182746] via-[#111D33] to-[#101827] p-7 sm:p-10 lg:p-12">
        <div className="pointer-events-none absolute -right-20 -top-28 h-80 w-80 rounded-full bg-indigo-500/10 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-28 left-1/3 h-64 w-64 rounded-full bg-cyan-500/10 blur-3xl" />

        <div className="relative z-10 max-w-3xl">
          <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-indigo-400/30 bg-indigo-400/10 px-3 py-1.5">
            <Sparkles className="h-3.5 w-3.5 text-indigo-300" />
            <span className="text-xs font-semibold uppercase tracking-wider text-indigo-200">
              Intelligent negotiation platform
            </span>
          </div>

          <h1 className="text-3xl font-bold leading-tight text-white sm:text-4xl lg:text-5xl">
            Where AI agents
            <span className="block bg-gradient-to-r from-indigo-300 to-cyan-300 bg-clip-text text-transparent">
              negotiate intelligently.
            </span>
          </h1>

          <p className="mt-5 max-w-2xl text-sm leading-7 text-slate-300 sm:text-base">
            Explore multi-agent negotiation simulations, observe strategic
            decisions, and experience how intelligent agents reach agreements
            through structured negotiation.
          </p>

          <div className="mt-8 flex flex-wrap gap-3">
            <a
              href="#scenarios"
              className="btn-primary"
            >
              Explore scenarios
              <ArrowRight className="h-4 w-4" />
            </a>

            <div className="flex items-center gap-2 rounded-lg border border-slate-600/60 bg-slate-800/40 px-4 py-2 text-sm text-slate-300">
              <Bot className="h-4 w-4 text-cyan-400" />
              Multi-agent simulation
            </div>
          </div>
        </div>
      </section>

      {/* Platform highlights */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="card flex items-center gap-4 p-4">
          <div className="rounded-xl bg-indigo-500/10 p-3">
            <Bot className="h-5 w-5 text-indigo-400" />
          </div>
          <div>
            <p className="text-sm font-semibold text-white">
              AI-powered agents
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Intelligent decision-making
            </p>
          </div>
        </div>

        <div className="card flex items-center gap-4 p-4">
          <div className="rounded-xl bg-cyan-500/10 p-3">
            <Users className="h-5 w-5 text-cyan-400" />
          </div>
          <div>
            <p className="text-sm font-semibold text-white">
              Interactive sessions
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Practice or simulate
            </p>
          </div>
        </div>

        <div className="card flex items-center gap-4 p-4">
          <div className="rounded-xl bg-emerald-500/10 p-3">
            <Zap className="h-5 w-5 text-emerald-400" />
          </div>
          <div>
            <p className="text-sm font-semibold text-white">
              Live analytics
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Monitor agent performance
            </p>
          </div>
        </div>
      </section>

      {/* Scenario cards */}
      <section id="scenarios" className="space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.18em] text-indigo-400">
              Choose your experience
            </p>
            <h2 className="mt-2 text-2xl font-bold text-white">
              Negotiation scenarios
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Select a scenario to configure your negotiation workspace.
            </p>
          </div>

          {data && (
            <span className="rounded-full border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-300">
              {data.length} available scenarios
            </span>
          )}
        </div>

        {result?.offline && <OfflineNotice />}

        {loading && <Loading label="Loading scenarios…" />}

        {error && <ErrorBox message={error} onRetry={retry} />}

        {data && data.length === 0 && (
          <div className="card p-8 text-center">
            <Bot className="mx-auto h-9 w-9 text-slate-500" />
            <p className="mt-3 font-medium text-white">
              No scenarios available
            </p>
            <p className="mt-1 text-sm text-slate-400">
              The server has no scenarios yet.
            </p>
          </div>
        )}

        <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
          {data?.map((scenario, index) => {
            const Icon = SCENARIO_ICONS[index % SCENARIO_ICONS.length];
            const color = SCENARIO_COLORS[index % SCENARIO_COLORS.length];

            return (
              <Link
                key={scenario.id}
                to={`/configure/${scenario.id}`}
                className="group relative flex flex-col overflow-hidden rounded-2xl border border-slate-700/70 bg-[#151F32] p-5 transition-all duration-300 hover:-translate-y-1 hover:border-indigo-400/50 hover:shadow-xl hover:shadow-indigo-950/20 sm:p-6"
              >
                <div className={`mb-5 flex h-14 w-14 items-center justify-center rounded-2xl border bg-gradient-to-br ${color}`}>
                  <Icon className="h-7 w-7 text-indigo-300" />
                </div>

                <h3 className="text-lg font-bold text-white transition-colors group-hover:text-indigo-300">
                  {scenario.name}
                </h3>

                <p className="mt-3 flex-1 text-sm leading-6 text-slate-400">
                  {scenario.description}
                </p>

                <div className="mt-5 border-t border-slate-700/70 pt-4">
                  <div className="flex items-center gap-2 text-xs text-slate-400">
                    <Users className="h-3.5 w-3.5" />
                    <span>{scenario.agents.length} participants</span>
                  </div>

                  <p className="mt-2 text-xs leading-5 text-slate-500">
                    {scenario.agents.map((agent) => agent.role).join(' vs ')}
                  </p>
                </div>

                <div className="mt-5 flex items-center justify-between">
                  <span className="text-sm font-semibold text-indigo-300">
                    Configure scenario
                  </span>
                  <span className="flex h-9 w-9 items-center justify-center rounded-full bg-slate-800 text-slate-300 transition-all group-hover:bg-indigo-500 group-hover:text-white">
                    <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
                  </span>
                </div>
              </Link>
            );
          })}
        </div>
      </section>
    </div>
  );
}
