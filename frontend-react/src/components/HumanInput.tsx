import { useState } from 'react';
import type { Action, Offer, OfferField } from '../types';

interface Props {
  agentName: string;
  fields: OfferField[];
  disabled: boolean;
  scenarioId?: string;
  parameters?: Record<string, string | number>;
  onSubmit: (action: Action, message: string, offer: Offer | null) => boolean;
}

const ACTIONS: { value: Action; label: string }[] = [
  { value: 'offer', label: 'Make an offer' },
  { value: 'counter', label: 'Counter' },
  { value: 'accept', label: 'Accept' },
  { value: 'reject', label: 'Reject' },
];

export default function HumanInput({ agentName, fields, disabled, scenarioId, parameters = {}, onSubmit }: Props) {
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
            if (['quantity', 'delivery_days', 'payment_terms_days', 'warranty_months'].includes(f.key) && !Number.isInteger(value)) {
              setValidationError(`${f.label} must be a whole number.`);
              return;
            }
            if (f.key === 'quantity') {
              const requestedQuantity = Number(parameters.quantity);
              if (!Number.isInteger(requestedQuantity) || value !== requestedQuantity) {
                setValidationError(`Quantity must match the requested quantity (${requestedQuantity}).`);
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
          if (typeof value === 'number') allocationTotal += value;
        }
        const roundedTotal = Math.round((allocationTotal + Number.EPSILON) * 100) / 100;
        const difference = Math.round((totalBudget - roundedTotal + Number.EPSILON) * 100) / 100;
        if (Number.isFinite(totalBudget) && Math.abs(difference) > 0.01) {
          setValidationError(`Allocations must add up to the total budget (${totalBudget}).`);
          return;
        }
      }
    }
    if (!onSubmit(action, message.trim(), offer)) {
      setValidationError('The connection is not ready. Your entries are still here; try again when it reconnects.');
      return;
    }
    // Keep the draft while the server validates it. A successful turn remounts
    // this form for the next human turn; a recoverable error leaves it editable.
    setValidationError(null);
  };

  const canSend = !disabled;

  return (
    <form className="card space-y-3 p-4" onSubmit={(e) => { e.preventDefault(); if (canSend) submit(); }}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">Your turn as {agentName}</h2>
        <div className="flex gap-1" role="radiogroup" aria-label="Action">
          {ACTIONS.map((a) => (
            <button key={a.value} type="button" role="radio" aria-checked={action === a.value}
              className={`rounded-md border px-3 py-1 text-xs font-medium ${action === a.value ? 'border-teal bg-teal-tint text-teal-dark' : 'border-line bg-white text-ink-soft hover:bg-paper'}`}
              onClick={() => { setAction(a.value); setValidationError(null); }}>{a.label}</button>
          ))}
        </div>
      </div>

      {needsTerms && fields.length > 0 && (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {fields.map((f) => (
            <label key={f.key} className="text-xs text-ink-soft">
              {f.label}{f.unit ? ` (${f.unit})` : ''}
              <input className="input mt-1" type={f.type === 'number' ? 'number' : 'text'}
                step={f.type === 'number' ? 'any' : undefined}
                min={f.type === 'number' ? 0 : undefined}
                value={values[f.key] ?? ''}
                onChange={(e) => { setValues({ ...values, [f.key]: e.target.value }); setValidationError(null); }} />
            </label>
          ))}
        </div>
      )}

      <label className="block text-xs text-ink-soft">
        Message
        <textarea className="input mt-1" rows={3} value={message} onChange={(e) => { setMessage(e.target.value); setValidationError(null); }}
          placeholder="Explain your position or respond to the last offer" />
      </label>
      {validationError && <p className="text-sm text-brick" role="alert">{validationError}</p>}
      <div className="flex justify-end">
        <button type="submit" className="btn-primary" disabled={!canSend}>Send</button>
      </div>
    </form>
  );
}
