import { useState } from 'react';
import type { Action, Offer, OfferField } from '../types';

interface Props {
  agentName: string;
  fields: OfferField[];
  disabled: boolean;
  onSubmit: (action: Action, message: string, offer: Offer | null) => boolean;
}

const ACTIONS: { value: Action; label: string }[] = [
  { value: 'offer', label: 'Make an offer' },
  { value: 'counter', label: 'Counter' },
  { value: 'accept', label: 'Accept' },
  { value: 'reject', label: 'Reject' },
];

export default function HumanInput({ agentName, fields, disabled, onSubmit }: Props) {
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
          offer[f.key] = value;
        } else {
          offer[f.key] = raw;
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

  const canSend = !disabled && message.trim().length > 0;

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
              <input className="input mt-1" type={f.type === 'number' ? 'number' : 'text'} value={values[f.key] ?? ''}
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
