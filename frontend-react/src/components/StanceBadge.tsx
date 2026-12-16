
import clsx from 'clsx';
import {
  CheckCircle2,
  ShieldCheck,
  TrendingDown,
  AlertCircle,
  MinusCircle,
  CircleHelp,
} from 'lucide-react';

import type { Stance } from '../types';

const STYLES: Record<
  string,
  { className: string; icon: typeof CheckCircle2 }
> = {
  accepting: {
    className: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-400',
    icon: CheckCircle2,
  },
  flexible: {
    className: 'border-teal-500/30 bg-teal-500/10 text-teal-400',
    icon: ShieldCheck,
  },
  conceding: {
    className: 'border-amber-500/30 bg-amber-500/10 text-amber-400',
    icon: TrendingDown,
  },
  firm: {
    className: 'border-orange-500/30 bg-orange-500/10 text-orange-400',
    icon: AlertCircle,
  },
  rejecting: {
    className: 'border-rose-500/30 bg-rose-500/10 text-rose-400',
    icon: MinusCircle,
  },
};

export default function StanceBadge({ stance }: { stance: Stance }) {
  const normalized = stance.toLowerCase();
  const config = STYLES[normalized];

  const Icon = config?.icon ?? CircleHelp;

  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-1 text-xs font-semibold capitalize tracking-wide',
        config?.className ??
          'border-slate-600 bg-slate-800 text-slate-300',
      )}
    >
      <Icon className="h-3.5 w-3.5" />
      {stance}
    </span>
  );
}
