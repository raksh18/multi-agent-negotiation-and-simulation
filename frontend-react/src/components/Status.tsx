
import { Loader2, AlertTriangle, RefreshCw } from 'lucide-react';

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <div
      className="flex min-h-56 flex-col items-center justify-center gap-4 rounded-2xl border border-slate-700/60 bg-[#151F32] p-8 text-center"
      role="status"
      aria-live="polite"
    >
      <div className="rounded-2xl border border-indigo-400/20 bg-indigo-500/10 p-4">
        <Loader2 className="h-7 w-7 animate-spin text-indigo-400" />
      </div>

      <div>
        <p className="text-sm font-semibold text-white">{label}</p>
        <p className="mt-1 text-xs text-slate-500">
          Please wait while we prepare your workspace.
        </p>
      </div>
    </div>
  );
}

export function ErrorBox({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      className="rounded-2xl border border-rose-400/20 bg-rose-500/5 p-5"
      role="alert"
    >
      <div className="flex items-start gap-3">
        <div className="rounded-xl bg-rose-500/10 p-2.5">
          <AlertTriangle className="h-5 w-5 text-rose-400" />
        </div>

        <div className="min-w-0 flex-1">
          <p className="font-semibold text-rose-300">
            Something went wrong
          </p>

          <p className="mt-2 break-words text-sm leading-6 text-slate-400">
            {message}
          </p>

          {onRetry && (
            <button
              className="btn-ghost mt-4"
              type="button"
              onClick={onRetry}
            >
              <RefreshCw className="h-4 w-4" />
              Try again
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
