
import type { AgentConfig, Metrics } from '../types';
import { agentColor } from '../lib/utils';
import StanceBadge from './StanceBadge';
import {
  Activity,
  BrainCircuit,
  Gauge,
  Users,
  AlertTriangle,
  Target,
} from 'lucide-react';

interface Props {
  agents: Array<Pick<AgentConfig, 'id' | 'name' | 'role'> & {
    personality?: AgentConfig['personality']
  }>;
  metrics: Metrics | null;
  maxRounds: number;
  turnCount: number;
  thinkingAgentId: string | null;
  deadlockMessage: string | null;
}

export default function MetricsPanel({
  agents,
  metrics,
  maxRounds,
  turnCount,
  thinkingAgentId,
  deadlockMessage,
}: Props) {
  const round = metrics?.round ?? 0;
  const max = metrics?.max_rounds ?? maxRounds;
  const pct = max > 0 ? Math.min(100, (round / max) * 100) : 0;

  return (
    <aside className="space-y-5" aria-label="Live negotiation metrics">

      {/* Round intelligence */}
      <section className="card overflow-hidden">
        <div className="border-b border-slate-700/70 p-4">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-white">
              Negotiation progress
            </h2>
          </div>
        </div>

        <div className="p-4">
          <div className="flex items-end justify-between">
            <div>
              <p className="text-xs text-slate-400">Current round</p>
              <p className="mt-1 text-3xl font-bold text-white">
                {round}
                <span className="ml-1 text-base font-normal text-slate-500">
                  / {max}
                </span>
              </p>
            </div>

            <span className="rounded-lg bg-indigo-500/10 px-3 py-1.5 text-sm font-semibold text-indigo-300">
              {Math.round(pct)}%
            </span>
          </div>

          <div
            className="mt-4 h-2 overflow-hidden rounded-full bg-slate-700"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={max}
            aria-valuenow={round}
          >
            <div
              className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all duration-500"
              style={{ width: `${pct}%` }}
            />
          </div>

          <div className="mt-4 flex items-center justify-between border-t border-slate-700/70 pt-3">
            <span className="text-xs text-slate-400">
              Messages exchanged
            </span>
            <span className="text-sm font-semibold text-white">
              {turnCount}
            </span>
          </div>
        </div>
      </section>

      {/* Deadlock notification */}
      {deadlockMessage && (
        <section
          className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4"
          role="alert"
        >
          <div className="flex items-center gap-2 text-amber-400">
            <AlertTriangle className="h-4 w-4" />
            <h2 className="text-sm font-semibold">
              Deadlock detected
            </h2>
          </div>

          <p className="mt-2 text-sm leading-relaxed text-slate-300">
            {deadlockMessage}
          </p>
        </section>
      )}

      {/* Agent intelligence */}
      <section className="card overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-700/70 p-4">
          <div className="flex items-center gap-2">
            <BrainCircuit className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-white">
              Agent intelligence
            </h2>
          </div>

          <span className="rounded-full bg-slate-800 px-2 py-1 text-xs text-slate-400">
            {agents.length} agents
          </span>
        </div>

        <div className="divide-y divide-slate-700/70">
          {agents.map((agent, index) => {
            const stance = metrics?.stances[agent.id];
            const satisfaction = metrics?.satisfaction[agent.id];
            const isThinking = thinkingAgentId === agent.id;
            const color = agentColor(index);

            return (
              <div key={agent.id} className="p-4">

                <div className="flex items-start justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-3">
                    <div
                      className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl text-sm font-bold text-white"
                      style={{ backgroundColor: color }}
                    >
                      {agent.name
                        .split(' ')
                        .map((part) => part[0])
                        .slice(0, 2)
                        .join('')
                        .toUpperCase()}
                    </div>

                    <div className="min-w-0">
                      <p className="truncate text-sm font-semibold text-white">
                        {agent.name}
                      </p>
                      <p className="mt-0.5 text-xs text-slate-400">
                        {agent.role}
                      </p>
                    </div>
                  </div>

                  {stance && <StanceBadge stance={stance} />}
                </div>

                {agent.personality && (
                  <div className="mt-3 flex items-center gap-2">
                    <span className="text-xs text-slate-500">
                      Personality
                    </span>
                    <span className="rounded-md bg-slate-800 px-2 py-1 text-xs capitalize text-slate-300">
                      {agent.personality}
                    </span>
                  </div>
                )}

                {isThinking && (
                  <div className="mt-3 flex items-center gap-2 rounded-lg bg-indigo-500/10 p-2">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-indigo-400" />
                    <span className="text-xs font-medium text-indigo-300">
                      Agent is thinking...
                    </span>
                  </div>
                )}

                {satisfaction !== undefined && (
                  <div className="mt-4">
                    <div className="flex items-center justify-between">
                      <span className="flex items-center gap-1.5 text-xs text-slate-400">
                        <Target className="h-3.5 w-3.5" />
                        Objective satisfaction
                      </span>

                      <span className="text-sm font-semibold text-white">
                        {Math.round(satisfaction)}%
                      </span>
                    </div>

                    <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-slate-700">
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{
                          width: `${Math.max(0, Math.min(100, satisfaction))}%`,
                          backgroundColor: color,
                        }}
                      />
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* Activity summary */}
      <section className="rounded-xl border border-slate-700/60 bg-[#101B2D] p-4">
        <div className="flex items-center gap-2">
          <Gauge className="h-4 w-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-white">
            Session overview
          </h2>
        </div>

        <div className="mt-3 flex items-center justify-between">
          <span className="text-xs text-slate-400">
            Participating agents
          </span>
          <span className="flex items-center gap-1.5 text-sm font-medium text-white">
            <Users className="h-3.5 w-3.5 text-slate-400" />
            {agents.length}
          </span>
        </div>
      </section>
    </aside>
  );
}
