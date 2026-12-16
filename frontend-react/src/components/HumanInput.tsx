
import { useState } from 'react';
import {
  Send,
  MessageSquare,
  Handshake,
  RotateCcw,
  CircleCheck,
  CircleX,
  Sparkles,
  AlertCircle,
  FileEdit,
} from 'lucide-react';
import clsx from 'clsx';

import type { Action, Offer, OfferField } from '../types';

interface Props {
  agentName: string;
  fields: OfferField[];
  disabled: boolean;
  scenarioId?: string;
  parameters?: Record<string, string | number>;
  onSubmit: (action: Action, message: string, offer: Offer | null) => boolean;
}

const ACTIONS: {
  value: Action;
  label: string;
  description: string;
  icon: typeof Send;
}[] = [
  {
    value: 'offer',
    label: 'Make an offer',
    description: 'Propose new terms',
    icon: Handshake,
  },
  {
    value: 'counter',
    label: 'Counter',
    description: 'Respond with revised terms',
    icon: RotateCcw,
  },
  {
    value: 'accept',
    label: 'Accept',
    description: 'Agree to the proposal',
    icon: CircleCheck,
  },
  {
    value: 'reject',
    label: 'Reject',
    description: 'Decline the proposal',
    icon: CircleX,
  },
];

export default function HumanInput({
  agentName,
  fields,
  disabled,
  scenarioId,
  parameters = {},
  onSubmit,
}: Props) {
  const [action, setAction] = useState<Action>('counter');
  const [message, setMessage] = useState('');
  const [values, setValues] = useState<Record<string, string>>({});
  const [validationError, setValidationError] = useState<string | null>(null);

  const needsTerms = action === 'offer' || action === 'counter';

  const submit = () => {
    let offer: Offer | null = null;

    if (needsTerms) {
      offer = {};

      for (const f of fields) {
        const raw = values[f.key]?.trim();

        if (!raw) {
          setValidationError(`Enter a value for ${f.label}.`);
          return;
        }

        if (f.type === 'number') {
          const value = Number(raw);

          if (!Number.isFinite(value)) {
            setValidationError(`${f.label} must be a valid number.`);
            return;
          }

          if (value < 0) {
            setValidationError(`${f.label} cannot be negative.`);
            return;
          }

          if (scenarioId === 'vendor-pricing') {
            if (f.key === 'unit_price' && value <= 0) {
              setValidationError('Unit price must be greater than zero.');
              return;
            }

            if (
              [
                'quantity',
                'delivery_days',
                'payment_terms_days',
                'warranty_months',
              ].includes(f.key) &&
              !Number.isInteger(value)
            ) {
              setValidationError(`${f.label} must be a whole number.`);
              return;
            }

            if (f.key === 'quantity') {
              const requestedQuantity = Number(parameters.quantity);

              if (
                !Number.isInteger(requestedQuantity) ||
                value !== requestedQuantity
              ) {
                setValidationError(
                  `Quantity must match the requested quantity (${requestedQuantity}).`,
                );
                return;
              }
            }
          }

          offer[f.key] = value;
        } else {
          offer[f.key] = raw;
        }
      }

      if (scenarioId === 'project-budget') {
        const totalBudget = Number(parameters.total_budget);
        let allocationTotal = 0;

        for (const value of Object.values(offer)) {
          if (typeof value === 'number') {
            allocationTotal += value;
          }
        }

        const roundedTotal =
          Math.round((allocationTotal + Number.EPSILON) * 100) / 100;

        const difference =
          Math.round(
            (totalBudget - roundedTotal + Number.EPSILON) * 100,
          ) / 100;

        if (
          Number.isFinite(totalBudget) &&
          Math.abs(difference) > 0.01
        ) {
          setValidationError(
            `Allocations must add up to the total budget (${totalBudget}).`,
          );
          return;
        }
      }
    }

    if (!onSubmit(action, message.trim(), offer)) {
      setValidationError(
        'The connection is not ready. Your entries are still here; try again when it reconnects.',
      );
      return;
    }

    setValidationError(null);
  };

  const canSend = !disabled;

  const selectedAction = ACTIONS.find((item) => item.value === action)!;
  const SelectedIcon = selectedAction.icon;

  return (
    <form
      className="relative overflow-hidden rounded-2xl border border-indigo-400/20 bg-[#151F32] shadow-xl shadow-black/10"
      onSubmit={(e) => {
        e.preventDefault();
        if (canSend) submit();
      }}
    >
      {/* Header */}
      <div className="border-b border-slate-700/60 bg-gradient-to-r from-indigo-500/10 to-cyan-500/5 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-indigo-500/15 p-2.5">
              <Sparkles className="h-5 w-5 text-indigo-300" />
            </div>

            <div>
              <h2 className="font-bold text-white">
                Your negotiation turn
              </h2>

              <p className="mt-1 text-xs text-slate-400">
                Acting as {agentName}
              </p>
            </div>
          </div>

          <span
            className={clsx(
              'rounded-full border px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider',
              disabled
                ? 'border-amber-400/20 bg-amber-500/10 text-amber-300'
                : 'border-emerald-400/20 bg-emerald-500/10 text-emerald-300',
            )}
          >
            {disabled ? 'Waiting' : 'Your turn'}
          </span>
        </div>
      </div>

      <div className="space-y-6 p-5">

        {/* Action selection */}
        <section>
          <div className="mb-3 flex items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Choose your action
              </h3>

              <p className="mt-1 text-xs text-slate-500">
                Select how you want to respond.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            {ACTIONS.map((item) => {
              const Icon = item.icon;
              const selected = action === item.value;

              return (
                <button
                  key={item.value}
                  type="button"
                  disabled={disabled}
                  aria-pressed={selected}
                  onClick={() => {
                    setAction(item.value);
                    setValidationError(null);
                  }}
                  className={clsx(
                    'rounded-xl border p-3 text-left transition-all duration-200',
                    selected
                      ? 'border-indigo-400/50 bg-indigo-500/10 shadow-lg shadow-indigo-950/20'
                      : 'border-slate-700 bg-slate-800/30 hover:border-slate-500 hover:bg-slate-800/70',
                    disabled && 'cursor-not-allowed opacity-50',
                  )}
                >
                  <div className="flex items-center justify-between gap-2">
                    <Icon
                      className={clsx(
                        'h-5 w-5',
                        selected ? 'text-indigo-300' : 'text-slate-400',
                      )}
                    />

                    {selected && (
                      <CircleCheck className="h-4 w-4 text-indigo-400" />
                    )}
                  </div>

                  <p className="mt-3 text-xs font-semibold text-white">
                    {item.label}
                  </p>

                  <p className="mt-1 text-[10px] leading-4 text-slate-500">
                    {item.description}
                  </p>
                </button>
              );
            })}
          </div>
        </section>

        {/* Offer terms */}
        {needsTerms && fields.length > 0 && (
          <section>
            <div className="mb-4 flex items-center gap-3">
              <div className="rounded-lg bg-cyan-500/10 p-2">
                <FileEdit className="h-4 w-4 text-cyan-300" />
              </div>

              <div>
                <h3 className="text-sm font-semibold text-white">
                  Offer details
                </h3>

                <p className="text-xs text-slate-500">
                  Enter the terms you want to propose.
                </p>
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {fields.map((field) => (
                <label
                  key={field.key}
                  className="block text-xs font-medium text-slate-300"
                >
                  {field.label}

                  {field.unit && (
                    <span className="ml-1 text-slate-500">
                      ({field.unit})
                    </span>
                  )}

                  <input
                    className="input mt-2"
                    type={field.type === 'number' ? 'number' : 'text'}
                    step={field.type === 'number' ? 'any' : undefined}
                    min={field.type === 'number' ? 0 : undefined}
                    disabled={disabled}
                    value={values[field.key] ?? ''}
                    placeholder={`Enter ${field.label.toLowerCase()}`}
                    onChange={(e) => {
                      setValues({
                        ...values,
                        [field.key]: e.target.value,
                      });

                      setValidationError(null);
                    }}
                  />
                </label>
              ))}
            </div>
          </section>
        )}

        {/* Message */}
        <section>
          <div className="mb-3 flex items-center gap-3">
            <div className="rounded-lg bg-violet-500/10 p-2">
              <MessageSquare className="h-4 w-4 text-violet-300" />
            </div>

            <div>
              <h3 className="text-sm font-semibold text-white">
                Your message
              </h3>

              <p className="text-xs text-slate-500">
                Explain your position or respond to the last offer.
              </p>
            </div>
          </div>

          <textarea
            className="input min-h-24 resize-y"
            rows={3}
            disabled={disabled}
            value={message}
            onChange={(e) => {
              setMessage(e.target.value);
              setValidationError(null);
            }}
            placeholder="Write your negotiation message here..."
          />
        </section>

        {/* Selected action summary */}
        <div className="flex items-center gap-3 rounded-xl border border-slate-700/60 bg-slate-800/40 p-3">
          <SelectedIcon className="h-5 w-5 shrink-0 text-indigo-300" />

          <div className="min-w-0">
            <p className="text-xs font-semibold text-white">
              {selectedAction.label}
            </p>

            <p className="mt-0.5 text-[11px] text-slate-400">
              {needsTerms
                ? 'Your offer terms will be submitted with your message.'
                : 'Your response will be submitted without new offer terms.'}
            </p>
          </div>
        </div>

        {/* Validation error */}
        {validationError && (
          <div
            className="flex items-start gap-2 rounded-xl border border-rose-400/20 bg-rose-500/5 p-3"
            role="alert"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />

            <p className="text-xs leading-5 text-rose-300">
              {validationError}
            </p>
          </div>
        )}

        {/* Submit */}
        <div className="flex flex-col justify-between gap-3 border-t border-slate-700/60 pt-5 sm:flex-row sm:items-center">
          <p className="text-[11px] text-slate-500">
            Review your offer before submitting.
          </p>

          <button
            type="submit"
            className="btn-primary min-w-36"
            disabled={!canSend}
          >
            <Send className="h-4 w-4" />
            Submit response
          </button>
        </div>
      </div>
    </form>
  );
}
