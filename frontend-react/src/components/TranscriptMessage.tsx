
import { useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  BrainCircuit,
  Clock3,
  MessageSquare,
  Sparkles,
} from 'lucide-react';

import type { OfferField, Turn } from '../types';
import { formatValue, humanize } from '../lib/utils';
import StanceBadge from './StanceBadge';

interface Props {
  turn: Turn;
  color: string;
  isYou: boolean;
  offerFields?: OfferField[];
  currency?: string;
}

export default function TranscriptMessage({
  turn,
  color,
  isYou,
  offerFields = [],
  currency,
}: Props) {
  const [open, setOpen] = useState(false);

  const actionLabel = humanize(turn.action);
  const timestamp = new Date(turn.timestamp);
  const validTimestamp = !Number.isNaN(timestamp.getTime());

  return (
    <article
      className="group relative overflow-hidden rounded-2xl border border-slate-700/70 bg-[#172338] shadow-lg shadow-black/10 transition-all duration-200 hover:border-slate-600"
      style={{ borderLeft: `4px solid ${color}` }}
    >
      <div className="p-5">

        {/* Agent identity */}
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div
              className="flex h-11 w-11 items-center justify-center rounded-xl text-sm font-bold text-white shadow-lg"
              style={{ backgroundColor: color }}
            >
              {turn.agent_name
                .split(' ')
                .map((part) => part[0])
                .slice(0, 2)
                .join('')
                .toUpperCase()}
            </div>

            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="font-semibold text-white">
                  {turn.agent_name}
                  {isYou && (
                    <span className="ml-2 text-xs font-normal text-indigo-300">
                      You
                    </span>
                  )}
                </h3>
              </div>

              <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-400">
                <span className="flex items-center gap-1">
                  <Clock3 className="h-3 w-3" />
                  Round {turn.round}
                </span>

                {validTimestamp && (
                  <>
                    <span>·</span>
                    <span>
                      {timestamp.toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                      })}
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-lg border border-slate-600 bg-slate-800 px-2.5 py-1 text-xs font-medium capitalize text-slate-300">
              {actionLabel}
            </span>
            <StanceBadge stance={turn.stance} />
          </div>
        </header>

        {/* Agent message */}
        <div className="mt-5">
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <MessageSquare className="h-3.5 w-3.5" />
            Agent message
          </div>

          <p className="whitespace-pre-wrap text-sm leading-7 text-slate-200">
            {turn.message}
          </p>
        </div>

        {/* Structured offer */}
        {turn.offer && Object.keys(turn.offer).length > 0 && (
          <section className="mt-5 rounded-xl border border-indigo-400/20 bg-indigo-500/5 p-4">
            <div className="mb-3 flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-indigo-400" />
              <h4 className="text-xs font-semibold uppercase tracking-wider text-indigo-300">
                Proposed offer
              </h4>
            </div>

            <dl className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {Object.entries(turn.offer).map(([key, value]) => {
                const field = offerFields.find((item) => item.key === key);

                return (
                  <div
                    key={key}
                    className="rounded-lg border border-slate-700/60 bg-[#101B2D] p-3"
                  >
                    <dt className="text-xs text-slate-400">
                      {field?.label ?? humanize(key)}
                    </dt>

                    <dd className="mt-1 font-semibold text-white">
                      {key === 'unit_price' && currency
                        ? `${currency} `
                        : ''}
                      {formatValue(value)}
                      {field?.unit ? ` ${field.unit}` : ''}
                    </dd>
                  </div>
                );
              })}
            </dl>
          </section>
        )}

        {/* Agent reasoning */}
        {turn.reasoning && (
          <section className="mt-4 border-t border-slate-700/60 pt-4">
            <button
              type="button"
              onClick={() => setOpen((previous) => !previous)}
              aria-expanded={open}
              className="flex w-full items-center justify-between rounded-lg text-left transition-colors hover:text-indigo-300"
            >
              <span className="flex items-center gap-2 text-sm font-medium text-indigo-300">
                <BrainCircuit className="h-4 w-4" />
                Agent reasoning
              </span>

              {open ? (
                <ChevronDown className="h-4 w-4 text-slate-400" />
              ) : (
                <ChevronRight className="h-4 w-4 text-slate-400" />
              )}
            </button>

            {open && (
              <div className="mt-3 rounded-xl border border-indigo-400/20 bg-[#101B2D] p-4">
                <p className="whitespace-pre-wrap text-sm leading-7 text-slate-300">
                  {turn.reasoning}
                </p>
              </div>
            )}
          </section>
        )}
      </div>
    </article>
  );
}
