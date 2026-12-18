import { useMemo, useState } from "react";
import {
  BookOpen,
  Clock,
  FileText,
  GraduationCap,
  ListChecks,
  MessageSquareText,
  Plus,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react";
import type { LectureRecord, WorkspaceTab } from "../types/lecture";
import {
  formatBytes,
  formatMmSs,
  friendlyErrorMessage,
  statusBadgeLabel,
} from "../utils/format";

interface DashboardViewProps {
  lectures: LectureRecord[];
  userName?: string | null;
  onNewLecture: () => void;
  onOpenLecture: (lecture: LectureRecord, tab?: WorkspaceTab) => void;
  onDeleteLecture: (lectureId: string) => Promise<void>;
}

export function DashboardView({
  lectures,
  userName,
  onNewLecture,
  onOpenLecture,
  onDeleteLecture,
}: DashboardViewProps) {
  const [search, setSearch] = useState("");
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const stats = useMemo(() => {
    const ready = lectures.filter((l) => l.status === "ready").length;
    const failed = lectures.filter((l) => l.status === "failed").length;
    const processing = lectures.length - ready - failed;
    return { total: lectures.length, ready, processing, failed };
  }, [lectures]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return lectures;
    return lectures.filter(
      (l) =>
        l.title.toLowerCase().includes(q) ||
        l.original_filename.toLowerCase().includes(q)
    );
  }, [lectures, search]);

  async function handleDelete(lec: LectureRecord) {
    setDeletingId(lec.id);
    try {
      await onDeleteLecture(lec.id);
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <div className="space-y-6 py-2">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
            {userName ? `${userName}'s Study Dashboard` : "Lecture Dashboard & History"}
          </h1>
          <p className="text-xs sm:text-sm text-slate-500 dark:text-slate-400 mt-1">
            Review recent lectures, check processing progress, or jump directly into study tools.
          </p>
        </div>
        <button
          type="button"
          onClick={onNewLecture}
          className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold bg-indigo-600 hover:bg-indigo-500 text-white shadow-sm shadow-indigo-600/20 transition-colors shrink-0"
        >
          <Plus className="h-4 w-4" />
          Upload Lecture
        </button>
      </div>

      {/* Stat Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-4">
          <p className="text-xs text-slate-500 dark:text-slate-400">Total Lectures</p>
          <p className="text-2xl font-bold mt-1">{stats.total}</p>
        </div>
        <div className="rounded-2xl border border-emerald-500/20 bg-emerald-500/5 p-4">
          <p className="text-xs text-emerald-600 dark:text-emerald-400">Ready to Study</p>
          <p className="text-2xl font-bold mt-1 text-emerald-700 dark:text-emerald-300">
            {stats.ready}
          </p>
        </div>
        <div className="rounded-2xl border border-amber-500/20 bg-amber-500/5 p-4">
          <p className="text-xs text-amber-600 dark:text-amber-400">Processing</p>
          <p className="text-2xl font-bold mt-1 text-amber-700 dark:text-amber-300">
            {stats.processing}
          </p>
        </div>
        <div className="rounded-2xl border border-rose-500/20 bg-rose-500/5 p-4">
          <p className="text-xs text-rose-600 dark:text-rose-400">Needs Attention</p>
          <p className="text-2xl font-bold mt-1 text-rose-700 dark:text-rose-300">
            {stats.failed}
          </p>
        </div>
      </div>

      {/* Search */}
      <div className="relative max-w-md">
        <Search className="h-4 w-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Filter lectures by title or source..."
          className="w-full pl-10 pr-4 py-2.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
        />
      </div>

      {/* Lecture Cards */}
      {filtered.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-300 dark:border-slate-800 bg-white/60 dark:bg-slate-900/50 p-10 text-center space-y-3">
          <p className="text-sm font-medium text-slate-700 dark:text-slate-300">
            {lectures.length === 0
              ? "No lectures uploaded yet."
              : "No lectures match your search."}
          </p>
          {lectures.length === 0 && (
            <button
              type="button"
              onClick={onNewLecture}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white"
            >
              <Plus className="h-3.5 w-3.5" /> Start your first lecture
            </button>
          )}
        </div>
      ) : (
        <div className="space-y-3">
          {filtered.map((lec) => {
            const badge = statusBadgeLabel(lec.status);
            const badgeCls =
              badge === "Ready"
                ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/20"
                : badge === "Failed"
                ? "bg-rose-500/10 text-rose-600 dark:text-rose-400 border-rose-500/20"
                : "bg-amber-500/10 text-amber-600 dark:text-amber-300 border-amber-500/20";

            return (
              <div
                key={lec.id}
                className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-5 shadow-sm space-y-3"
              >
                <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full border ${badgeCls}`}
                      >
                        {badge} {badge === "Processing" ? `(${lec.progress}%)` : ""}
                      </span>
                      {lec.duration_seconds && (
                        <span className="inline-flex items-center gap-1 text-xs text-slate-500 dark:text-slate-400">
                          <Clock className="h-3.5 w-3.5" />
                          {formatMmSs(lec.duration_seconds)}
                        </span>
                      )}
                      {lec.file_size_bytes && (
                        <span className="text-xs text-slate-400">
                          {formatBytes(lec.file_size_bytes)}
                        </span>
                      )}
                    </div>
                    <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 truncate">
                      {lec.title}
                    </h3>
                    <p className="text-xs text-slate-500 dark:text-slate-400 truncate">
                      Source: {lec.original_filename}
                    </p>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => onOpenLecture(lec, "summary")}
                      className="px-3.5 py-1.5 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition-colors"
                    >
                      {badge === "Ready" ? "Open Workspace" : "View Status"}
                    </button>
                    <button
                      type="button"
                      disabled={deletingId === lec.id}
                      onClick={() => handleDelete(lec)}
                      className="p-2 rounded-xl border border-slate-200 dark:border-slate-800 text-slate-400 hover:text-rose-500 hover:border-rose-500/40 transition-colors disabled:opacity-40"
                      title="Delete lecture"
                      aria-label={`Delete ${lec.title}`}
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>

                {badge === "Failed" && lec.error_message && (
                  <p className="text-xs text-rose-600 dark:text-rose-400 bg-rose-500/5 border border-rose-500/20 rounded-xl px-3 py-2">
                    {friendlyErrorMessage(lec.error_message)}
                  </p>
                )}

                {badge === "Ready" && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-2 border-t border-slate-100 dark:border-slate-800/80">
                    {(
                      [
                        { tab: "summary", label: "Summary", Icon: Sparkles },
                        { tab: "notes", label: "Study Notes", Icon: BookOpen },
                        { tab: "transcript", label: "Transcript", Icon: FileText },
                        { tab: "exam", label: "Exam Prep", Icon: GraduationCap },
                        { tab: "quiz", label: "Quiz", Icon: ListChecks },
                        { tab: "doubt", label: "Doubt Chat", Icon: MessageSquareText },
                      ] as const
                    ).map(({ tab, label, Icon }) => (
                      <button
                        key={tab}
                        type="button"
                        onClick={() => onOpenLecture(lec, tab)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-medium bg-slate-100 dark:bg-slate-800/80 hover:bg-indigo-500/10 hover:text-indigo-600 dark:hover:text-indigo-300 text-slate-600 dark:text-slate-300 transition-colors"
                      >
                        <Icon className="h-3 w-3" />
                        {label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
