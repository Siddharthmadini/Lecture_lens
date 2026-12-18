import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";
import { formatApiError } from "../api/client";

export interface ToastItem {
  id: string;
  type: "success" | "error" | "info";
  message: string;
}

interface ToastContainerProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastContainer({ toasts, onDismiss }: ToastContainerProps) {
  if (toasts.length === 0) return null;

  return (
    <div
      className="fixed bottom-5 right-5 z-50 flex flex-col gap-2.5 max-w-sm w-full pointer-events-none px-4 sm:px-0"
      aria-live="polite"
    >
      {toasts.map((toast) => {
        const styles =
          toast.type === "success"
            ? "border-emerald-500/30 bg-white/95 dark:bg-slate-900/95 text-emerald-700 dark:text-emerald-300"
            : toast.type === "error"
            ? "border-rose-500/30 bg-white/95 dark:bg-slate-900/95 text-rose-700 dark:text-rose-300"
            : "border-indigo-500/30 bg-white/95 dark:bg-slate-900/95 text-slate-800 dark:text-slate-200";

        const Icon =
          toast.type === "success"
            ? CheckCircle2
            : toast.type === "error"
            ? AlertCircle
            : Info;

        const safeMessage =
          typeof toast.message === "string" &&
          toast.message.trim() &&
          toast.message.trim() !== "[object Object]"
            ? toast.message
            : formatApiError(toast.message, "Unexpected notification.");

        return (
          <div
            key={toast.id}
            className={`pointer-events-auto flex items-start gap-3 rounded-xl border px-4 py-3 shadow-lg backdrop-blur-md transition-all duration-200 ${styles}`}
          >
            <Icon className="h-4 w-4 shrink-0 mt-0.5" />
            <p className="text-xs sm:text-sm font-medium flex-1 leading-snug">
              {safeMessage}
            </p>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              className="opacity-60 hover:opacity-100 transition-opacity"
              aria-label="Dismiss notification"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
