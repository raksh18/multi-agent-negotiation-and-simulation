
import { useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import clsx from 'clsx';
import {
  Bot, Users, BrainCircuit, Target, Settings2,
  Play, Sparkles, ShieldCheck, Zap, Clock3,
  BriefcaseBusiness, CheckCircle2, ArrowRight,
} from 'lucide-react';

import { api, loadScenario } from '../lib/api';
import { useAsync } from '../hooks/useAsync';
import { ErrorBox, Loading } from '../components/Status';
import OfflineNotice from '../components/OfflineNotice';
import { agentColor } from '../lib/utils';
import type { AgentOverride, Mode, Personality, Scenario } from '../types';

const PERSONALITIES: {
  value: Personality;
  label: string;
  hint: string;
}[] = [
  { value: 'aggressive', label: 'Aggressive', hint: 'Pushes hard, concedes slowly' },
  { value: 'collaborative', label: 'Collaborative', hint: 'Looks for win-win trades' },
  { value: 'risk-averse', label: 'Risk-averse', hint: 'Prefers safe, certain deals' },
];

export default function Configure() {
  const { scenarioId = '' } = useParams();

  const {
    data: result,
    error,
    loading,
    retry,
  } = useAsync(() => loadScenario(scenarioId), [scenarioId]);

  const scenario = result?.data;

  if (loading) return <Loading label="Loading scenario…" />;

  if (error || !scenario) {
    return <ErrorBox message={error ?? 'Scenario not found'} onRetry={retry} />;
  }

  return (
    <>
      {result?.offline && <OfflineNotice />}
      <ConfigForm scenario={scenario} />
    </>
  );
}

function ConfigForm({ scenario }: { scenario: Scenario }) {
  const navigate = useNavigate();

  const [mode, setMode] = useState<Mode>('simulation');
  const [userAgentId, setUserAgentId] = useState<string | null>(null);
  const [maxRounds, setMaxRounds] = useState(scenario.default_max_rounds);
  const [numberOfVendors, setNumberOfVendors] = useState(3);
  const [currency, setCurrency] = useState('INR');
  const [params, setParams] = useState<Record<string, string>>({});

  const [agents, setAgents] = useState<AgentOverride[]>(
    scenario.agents.map((a) => ({
      id: a.id,
      name: a.name,
      goals: a.goals,
      personality: a.personality,
    })),
  );

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  useEffect(() => {
    if (mode !== 'practice') return;

    if (!scenario.agents.some((agent) => agent.id === userAgentId)) {
      setUserAgentId(scenario.agents[0]?.id ?? null);
    }
  }, [mode, userAgentId, scenario.agents]);

  const updateAgent = (id: string, patch: Partial<AgentOverride>) => {
    setAgents((prev) =>
      prev.map((a) => (a.id === id ? { ...a, ...patch } : a)),
    );
  };

  const missing = scenario.parameters.filter(
    (p) => p.required && !params[p.key]?.trim(),
  );

  const canStart =
    missing.length === 0 &&
    Number.isSafeInteger(maxRounds) &&
    maxRounds > 0 &&
    !submitting &&
    (mode === 'simulation' || Boolean(userAgentId)) &&
    (scenario.id !== 'vendor-pricing' ||
      mode !== 'simulation' ||
      (Number.isSafeInteger(numberOfVendors) && numberOfVendors >= 1 && numberOfVendors <= 10));

  const start = async () => {
    setSubmitting(true);
    setSubmitError(null);

    try {
      const parameters: Record<string, string | number> = {};

      for (const p of scenario.parameters) {
        const raw = params[p.key]?.trim();

        if (raw) {
          const value = p.type === 'number' ? Number(raw) : raw;

          if (typeof value === 'number' && !Number.isFinite(value)) {
            throw new Error(`Enter a valid number for ${p.label}.`);
          }

          parameters[p.key] = value;
        }
      }

      if (scenario.id === 'vendor-pricing') {
        const quantity = Number(parameters.quantity);

        if (!Number.isSafeInteger(quantity) || quantity <= 0) {
          throw new Error('Enter a valid positive whole-number quantity.');
        }
      }

      if (scenario.id === 'vendor-pricing' && mode === 'simulation') {
        const quantity = Number(parameters.quantity);

        const pricingSession = await api.startVendorPricing({
          number_of_vendors: numberOfVendors,
          product: String(parameters.product ?? ''),
          quantity,
          context: String(parameters.context ?? ''),
          currency: currency.trim().toUpperCase(),
          max_rounds: maxRounds,
        });

        navigate(`/vendor-pricing/${pricingSession.pricing_session_id}`);
        return;
      }

      const { session_id } = await api.createSession({
        scenario_id: scenario.id,
        mode,
        max_rounds: maxRounds,
        parameters,
        agents,
        user_agent_id: mode === 'practice' ? userAgentId : null,
      });

      navigate(`/arena/${session_id}`);
    } catch (e) {
      const msg = (e as Error).message;

      setSubmitError(
        msg.startsWith('500') || msg.includes('Failed to fetch')
          ? 'Could not reach the negotiation server. Start the backend on port 8000 and try again.'
          : msg,
      );

      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-6xl space-y-8">

      {/* Page heading */}
      <header className="relative overflow-hidden rounded-3xl border border-indigo-400/20 bg-gradient-to-br from-[#1B2B4A] via-[#142039] to-[#101827] p-7 sm:p-9">
        <div className="pointer-events-none absolute -right-16 -top-24 h-64 w-64 rounded-full bg-indigo-500/10 blur-3xl" />

        <div className="relative">
          <div className="mb-4 flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.18em] text-indigo-300">
            <Sparkles className="h-4 w-4" />
            Negotiation configuration
          </div>

          <h1 className="text-3xl font-bold text-white sm:text-4xl">
            Configure your negotiation
          </h1>

          <p className="mt-3 max-w-2xl text-sm leading-7 text-slate-300">
            {scenario.description}
          </p>

          <div className="mt-6 flex flex-wrap gap-3">
            <span className="flex items-center gap-2 rounded-lg border border-slate-600/60 bg-slate-800/50 px-3 py-2 text-xs text-slate-300">
              <Users className="h-4 w-4 text-indigo-300" />
              {scenario.agents.length} agents
            </span>

            <span className="flex items-center gap-2 rounded-lg border border-slate-600/60 bg-slate-800/50 px-3 py-2 text-xs text-slate-300">
              <Clock3 className="h-4 w-4 text-cyan-300" />
              Up to {maxRounds} rounds
            </span>
          </div>
        </div>
      </header>

      {/* Negotiation mode */}
      <section className="space-y-4">
        <div className="flex items-center gap-3">
          <div className="rounded-xl bg-indigo-500/10 p-2.5">
            <Settings2 className="h-5 w-5 text-indigo-400" />
          </div>

          <div>
            <h2 className="text-lg font-bold text-white">
              Negotiation mode
            </h2>
            <p className="text-xs text-slate-400">
              Choose how you want to experience the negotiation.
            </p>
          </div>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          {([
            {
              value: 'simulation',
              title: 'AI Simulation',
              description: 'Watch AI agents negotiate automatically with each other.',
              icon: Bot,
              color: 'indigo',
            },
            {
              value: 'practice',
              title: 'Practice Mode',
              description: 'Take control of one role and negotiate against AI agents.',
              icon: Users,
              color: 'cyan',
            },
          ] as const).map((item) => {
            const selected = mode === item.value;
            const Icon = item.icon;

            return (
              <button
                key={item.value}
                type="button"
                onClick={() => setMode(item.value)}
                aria-pressed={selected}
                className={clsx(
                  'rounded-2xl border p-5 text-left transition-all duration-200 hover:-translate-y-0.5',
                  selected
                    ? 'border-indigo-400/60 bg-indigo-500/10 shadow-lg shadow-indigo-950/20'
                    : 'border-slate-700/70 bg-[#151F32] hover:border-slate-500',
                )}
              >
                <div className="flex items-start justify-between">
                  <div
                    className={clsx(
                      'rounded-xl p-3',
                      selected ? 'bg-indigo-500/20' : 'bg-slate-800',
                    )}
                  >
                    <Icon className="h-6 w-6 text-indigo-300" />
                  </div>

                  {selected && (
                    <CheckCircle2 className="h-5 w-5 text-indigo-400" />
                  )}
                </div>

                <h3 className="mt-4 font-semibold text-white">
                  {item.title}
                </h3>

                <p className="mt-2 text-sm leading-6 text-slate-400">
                  {item.description}
                </p>
              </button>
            );
          })}
        </div>
      </section>

      {/* Scenario parameters */}
      {scenario.parameters.length > 0 && (
        <section className="space-y-4">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-cyan-500/10 p-2.5">
              <BriefcaseBusiness className="h-5 w-5 text-cyan-400" />
            </div>

            <div>
              <h2 className="text-lg font-bold text-white">
                Scenario details
              </h2>
              <p className="text-xs text-slate-400">
                Provide the information required for this negotiation.
              </p>
            </div>
          </div>

          <div className="card grid gap-5 p-5 md:grid-cols-2">
            {scenario.parameters.map((p) => (
              <label
                key={p.key}
                className={clsx(
                  'block text-sm font-medium text-slate-200',
                  p.type === 'textarea' && 'md:col-span-2',
                )}
              >
                {p.label}

                {p.required && (
                  <span className="ml-1 text-rose-400">*</span>
                )}

                {p.type === 'textarea' ? (
                  <textarea
                    className="input mt-2 min-h-28 resize-y"
                    rows={4}
                    placeholder={p.placeholder}
                    value={params[p.key] ?? ''}
                    onChange={(e) =>
                      setParams({ ...params, [p.key]: e.target.value })
                    }
                  />
                ) : (
                  <input
                    className="input mt-2"
                    type={p.type === 'number' ? 'number' : 'text'}
                    placeholder={p.placeholder}
                    value={params[p.key] ?? ''}
                    onChange={(e) =>
                      setParams({ ...params, [p.key]: e.target.value })
                    }
                  />
                )}

                {p.help && (
                  <span className="mt-2 block text-xs font-normal text-slate-500">
                    {p.help}
                  </span>
                )}
              </label>
            ))}
          </div>
        </section>
      )}

      {/* Vendor settings */}
      {scenario.id === 'vendor-pricing' && mode === 'simulation' && (
        <section className="card grid gap-5 p-5 sm:grid-cols-2">
          <label className="text-sm font-medium text-slate-200">
            Number of vendors

            <select
              className="input mt-2"
              value={numberOfVendors}
              onChange={(e) => setNumberOfVendors(Number(e.target.value))}
            >
              {Array.from({ length: 10 }, (_, index) => index + 1).map((count) => (
                <option key={count} value={count}>
                  {count}
                </option>
              ))}
            </select>
          </label>

          <label className="text-sm font-medium text-slate-200">
            Currency code

            <input
              className="input mt-2"
              value={currency}
              maxLength={3}
              onChange={(e) => setCurrency(e.target.value.toUpperCase())}
            />
          </label>
        </section>
      )}

      {/* Agent configuration */}
      {(scenario.id !== 'vendor-pricing' || mode === 'practice') && (
        <section className="space-y-4">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-violet-500/10 p-2.5">
              <BrainCircuit className="h-5 w-5 text-violet-400" />
            </div>

            <div>
              <h2 className="text-lg font-bold text-white">
                Agent configuration
              </h2>
              <p className="text-xs text-slate-400">
                Customize agent objectives and negotiation personalities.
              </p>
            </div>
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            {scenario.agents.map((base, index) => {
              const agent = agents.find((a) => a.id === base.id)!;
              const isYou = mode === 'practice' && userAgentId === base.id;

              return (
                <div
                  key={base.id}
                  className="card overflow-hidden"
                >
                  <div
                    className="h-1.5"
                    style={{ backgroundColor: agentColor(index) }}
                  />

                  <div className="p-5">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="flex min-w-0 items-center gap-3">
                        <div
                          className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl text-sm font-bold text-white"
                          style={{ backgroundColor: agentColor(index) }}
                        >
                          {agent.name
                            .split(' ')
                            .map((part) => part[0])
                            .slice(0, 2)
                            .join('')
                            .toUpperCase()}
                        </div>

                        <div className="min-w-0">
                          <p className="text-xs uppercase tracking-wider text-slate-500">
                            {base.role}
                          </p>

                          <input
                            className="mt-1 w-full max-w-full border-b border-slate-700 bg-transparent pb-1 font-semibold text-white outline-none focus:border-indigo-400"
                            aria-label={`${base.role} name`}
                            value={agent.name}
                            onChange={(e) =>
                              updateAgent(base.id, { name: e.target.value })
                            }
                          />
                        </div>
                      </div>

                      {mode === 'practice' && (
                        <button
                          type="button"
                          className={isYou ? 'btn-primary' : 'btn-ghost'}
                          onClick={() => setUserAgentId(base.id)}
                        >
                          {isYou ? 'Your role' : 'Play this role'}
                        </button>
                      )}
                    </div>

                    <label className="mt-5 block text-xs font-semibold text-slate-300">
                      <span className="flex items-center gap-2">
                        <Target className="h-3.5 w-3.5 text-indigo-400" />
                        Agent goals
                      </span>

                      <textarea
                        className="input mt-2 min-h-28 resize-y font-normal"
                        rows={4}
                        value={agent.goals.join('\n')}
                        onChange={(e) =>
                          updateAgent(base.id, {
                            goals: e.target.value
                              .split('\n')
                              .filter((goal) => goal.trim()),
                          })
                        }
                      />

                      <span className="mt-1 block font-normal text-slate-500">
                        Enter one goal per line.
                      </span>
                    </label>

                    {base.constraints.length > 0 && (
                      <div className="mt-4 rounded-lg bg-slate-800/60 p-3">
                        <p className="flex items-center gap-2 text-xs font-semibold text-slate-300">
                          <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                          Constraints
                        </p>

                        <ul className="mt-2 space-y-1">
                          {base.constraints.map((constraint) => (
                            <li
                              key={constraint}
                              className="text-xs leading-5 text-slate-400"
                            >
                              • {constraint}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {!isYou && (
                      <fieldset className="mt-5">
                        <legend className="text-xs font-semibold text-slate-300">
                          Negotiation personality
                        </legend>

                        <div className="mt-3 grid gap-2 sm:grid-cols-3">
                          {PERSONALITIES.map((personality) => (
                            <button
                              key={personality.value}
                              type="button"
                              aria-pressed={agent.personality === personality.value}
                              onClick={() =>
                                updateAgent(base.id, {
                                  personality: personality.value,
                                })
                              }
                              className={clsx(
                                'rounded-xl border p-3 text-left transition-colors',
                                agent.personality === personality.value
                                  ? 'border-indigo-400/50 bg-indigo-500/10'
                                  : 'border-slate-700 bg-slate-800/30 hover:border-slate-500',
                              )}
                            >
                              <span className="block text-xs font-semibold text-white">
                                {personality.label}
                              </span>

                              <span className="mt-1 block text-[11px] leading-4 text-slate-400">
                                {personality.hint}
                              </span>
                            </button>
                          ))}
                        </div>
                      </fieldset>
                    )}

                    {isYou && (
                      <div className="mt-4 flex items-center gap-2 rounded-lg bg-emerald-500/10 p-3 text-xs text-emerald-300">
                        <CheckCircle2 className="h-4 w-4" />
                        You will control this agent during practice.
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Round configuration */}
      <section className="card p-5">
        <div className="flex items-center gap-3">
          <div className="rounded-xl bg-cyan-500/10 p-2.5">
            <Clock3 className="h-5 w-5 text-cyan-400" />
          </div>

          <div>
            <h2 className="text-lg font-bold text-white">
              Negotiation duration
            </h2>
            <p className="text-xs text-slate-400">
              Set the maximum number of negotiation rounds.
            </p>
          </div>
        </div>

        <label className="mt-5 block max-w-sm text-sm font-medium text-slate-200">
          Maximum rounds

          <input
            className="input mt-2"
            type="number"
            min={1}
            step={1}
            value={maxRounds}
            onChange={(e) => setMaxRounds(Number(e.target.value))}
          />
        </label>

        <p className="mt-2 text-xs text-slate-500">
          If no deal is reached by then, the orchestrator declares a breakdown.
        </p>
      </section>

      {/* Submit section */}
      <section className="rounded-2xl border border-indigo-400/20 bg-gradient-to-r from-indigo-500/10 to-cyan-500/5 p-5 sm:p-6">
        <div className="flex flex-col justify-between gap-5 sm:flex-row sm:items-center">
          <div>
            <p className="font-semibold text-white">
              Ready to begin?
            </p>

            <p className="mt-1 text-sm text-slate-400">
              Review your configuration and start the negotiation session.
            </p>
          </div>

          <button
            className="btn-primary min-w-48"
            disabled={!canStart}
            onClick={start}
          >
            {submitting ? (
              <>
                <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                Starting...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                {scenario.id === 'vendor-pricing' && mode === 'simulation'
                  ? 'Create vendor negotiations'
                  : 'Start negotiation'}
                <ArrowRight className="h-4 w-4" />
              </>
            )}
          </button>
        </div>

        {missing.length > 0 && (
          <p className="mt-4 text-xs text-amber-400">
            Required fields: {missing.map((m) => m.label).join(', ')}
          </p>
        )}

        {submitError && (
          <div className="mt-4">
            <ErrorBox message={submitError} />
          </div>
        )}
      </section>
    </div>
  );
}
