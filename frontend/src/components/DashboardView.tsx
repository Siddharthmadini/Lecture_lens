import { useCallback, useEffect, useMemo, useState } from "react";
import {
  BarChart3,
  BookOpen,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  Download,
  FileText,
  GraduationCap,
  ListChecks,
  ListTodo,
  Loader2,
  MessageSquareText,
  Pencil,
  Plus,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  createCompletedTopic,
  createStudyTodo,
  deleteCompletedTopic,
  deleteStudyTodo,
  formatApiError,
  getDashboardAnalytics,
  listCompletedTopics,
  listStudyTodos,
  updateCompletedTopic,
  updateStudyTodo,
} from "../api/client";
import type {
  CompletedTopic,
  CompletedTopicsResponse,
  DashboardAnalyticsResponse,
  LectureRecord,
  StudyTodo,
  WorkspaceTab,
} from "../types/lecture";
import {
  formatBytes,
  formatMmSs,
  friendlyErrorMessage,
  statusBadgeLabel,
} from "../utils/format";

interface DashboardViewProps {
  lectures: LectureRecord[];
  userId?: string | null;
  userName?: string | null;
  onNewLecture: () => void;
  onOpenLecture: (lecture: LectureRecord, tab?: WorkspaceTab) => void;
  onDeleteLecture: (lectureId: string) => Promise<void>;
  onNotify?: (type: "success" | "error" | "info", message: string) => void;
}

const EMPTY_ANALYTICS: DashboardAnalyticsResponse = {
  average_score: 0,
  best_score: 0,
  attempts_count: 0,
  attempts: [],
};

const EMPTY_TOPICS: CompletedTopicsResponse = {
  total: 0,
  completed_count: 0,
  completion_rate: 0,
  topics: [],
};

export function DashboardView({
  lectures,
  userId,
  userName,
  onNewLecture,
  onOpenLecture,
  onDeleteLecture,
  onNotify,
}: DashboardViewProps) {
  const [search, setSearch] = useState("");
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // Widget 1: Quiz Analytics
  const [analytics, setAnalytics] = useState<DashboardAnalyticsResponse>(EMPTY_ANALYTICS);
  const [analyticsLectureFilter, setAnalyticsLectureFilter] = useState<string>("");
  const [loadingAnalytics, setLoadingAnalytics] = useState(false);

  // Widget 2: Completed Topics
  const [topicsData, setTopicsData] = useState<CompletedTopicsResponse>(EMPTY_TOPICS);
  const [loadingTopics, setLoadingTopics] = useState(false);
  const [newTopicTitle, setNewTopicTitle] = useState("");
  const [addingTopic, setAddingTopic] = useState(false);

  // Widget 3: Study To-Do & Short Notes
  const [todos, setTodos] = useState<StudyTodo[]>([]);
  const [loadingTodos, setLoadingTodos] = useState(false);
  const [newTodoTitle, setNewTodoTitle] = useState("");
  const [newTodoNote, setNewTodoNote] = useState("");
  const [addingTodo, setAddingTodo] = useState(false);
  const [editingTodoId, setEditingTodoId] = useState<string | null>(null);
  const [editTodoTitle, setEditTodoTitle] = useState("");
  const [editTodoNote, setEditTodoNote] = useState("");

  const stats = useMemo(() => {
    const ready = lectures.filter((l) => l.status === "ready").length;
    const failed = lectures.filter((l) => l.status === "failed").length;
    const processing = lectures.length - ready - failed;
    return { total: lectures.length, ready, processing, failed };
  }, [lectures]);

  const readyLectures = useMemo(
    () => lectures.filter((l) => l.status === "ready"),
    [lectures]
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return lectures;
    return lectures.filter(
      (l) =>
        l.title.toLowerCase().includes(q) ||
        l.original_filename.toLowerCase().includes(q)
    );
  }, [lectures, search]);

  const recomputeTopicsSummary = useCallback(
    (items: CompletedTopic[]): CompletedTopicsResponse => {
      const total = items.length;
      const completed_count = items.filter((t) => t.completed).length;
      const completion_rate =
        total > 0 ? Math.round((completed_count / total) * 1000) / 10 : 0;
      return { total, completed_count, completion_rate, topics: items };
    },
    []
  );

  // Reset & reload all 3 widgets cleanly whenever the authenticated user changes
  useEffect(() => {
    let cancelled = false;
    setAnalytics(EMPTY_ANALYTICS);
    setTopicsData(EMPTY_TOPICS);
    setTodos([]);
    setAnalyticsLectureFilter("");
    setEditingTodoId(null);

    if (!userId) return;

    setLoadingTopics(true);
    setLoadingTodos(true);

    listCompletedTopics()
      .then((res) => {
        if (!cancelled) setTopicsData(res);
      })
      .catch(() => {
        if (!cancelled) setTopicsData(EMPTY_TOPICS);
      })
      .finally(() => {
        if (!cancelled) setLoadingTopics(false);
      });

    listStudyTodos()
      .then((rows) => {
        if (!cancelled) setTodos(rows);
      })
      .catch(() => {
        if (!cancelled) setTodos([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingTodos(false);
      });

    return () => {
      cancelled = true;
    };
  }, [userId]);

  useEffect(() => {
    let cancelled = false;
    if (!userId) {
      setAnalytics(EMPTY_ANALYTICS);
      return;
    }
    setLoadingAnalytics(true);
    getDashboardAnalytics(analyticsLectureFilter || undefined)
      .then((res) => {
        if (!cancelled) setAnalytics(res);
      })
      .catch(() => {
        if (!cancelled) setAnalytics(EMPTY_ANALYTICS);
      })
      .finally(() => {
        if (!cancelled) setLoadingAnalytics(false);
      });
    return () => {
      cancelled = true;
    };
  }, [userId, analyticsLectureFilter]);

  const chartData = useMemo(
    () =>
      analytics.attempts.map((a) => ({
        ...a,
        label: `#${a.attempt_number}`,
      })),
    [analytics.attempts]
  );

  async function handleDelete(lec: LectureRecord) {
    setDeletingId(lec.id);
    try {
      await onDeleteLecture(lec.id);
    } finally {
      setDeletingId(null);
    }
  }

  async function handleAddTopic(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = newTopicTitle.trim();
    if (!trimmed || addingTopic) return;
    setAddingTopic(true);
    try {
      const created = await createCompletedTopic(trimmed, false);
      setNewTopicTitle("");
      setTopicsData((prev) => recomputeTopicsSummary([created, ...prev.topics]));
    } catch (err) {
      onNotify?.("error", formatApiError(err, "Failed to add topic."));
    } finally {
      setAddingTopic(false);
    }
  }

  async function handleToggleTopic(topic: CompletedTopic) {
    const nextVal = !topic.completed;
    try {
      const updated = await updateCompletedTopic(topic.id, { completed: nextVal });
      setTopicsData((prev) =>
        recomputeTopicsSummary(
          prev.topics.map((t) => (t.id === updated.id ? updated : t))
        )
      );
    } catch (err) {
      onNotify?.("error", formatApiError(err, "Failed to update topic."));
    }
  }

  async function handleDeleteTopic(topicId: string) {
    try {
      await deleteCompletedTopic(topicId);
      setTopicsData((prev) =>
        recomputeTopicsSummary(prev.topics.filter((t) => t.id !== topicId))
      );
    } catch (err) {
      onNotify?.("error", formatApiError(err, "Failed to delete topic."));
    }
  }

  async function handleAddTodo(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = newTodoTitle.trim();
    if (!trimmed || addingTodo) return;
    setAddingTodo(true);
    try {
      const created = await createStudyTodo(trimmed, newTodoNote.trim(), false);
      setNewTodoTitle("");
      setNewTodoNote("");
      setTodos((prev) => [created, ...prev]);
    } catch (err) {
      onNotify?.("error", formatApiError(err, "Failed to add study task."));
    } finally {
      setAddingTodo(false);
    }
  }

  async function handleToggleTodo(item: StudyTodo) {
    try {
      const updated = await updateStudyTodo(item.id, { completed: !item.completed });
      setTodos((prev) => prev.map((t) => (t.id === updated.id ? updated : t)));
    } catch (err) {
      onNotify?.("error", formatApiError(err, "Failed to update task."));
    }
  }

  async function handleSaveTodoEdit(todoId: string) {
    const trimmed = editTodoTitle.trim();
    if (!trimmed) {
      onNotify?.("error", "Task title cannot be empty.");
      return;
    }
    try {
      const updated = await updateStudyTodo(todoId, {
        title: trimmed,
        note: editTodoNote.trim(),
      });
      setTodos((prev) => prev.map((t) => (t.id === updated.id ? updated : t)));
      setEditingTodoId(null);
    } catch (err) {
      onNotify?.("error", formatApiError(err, "Failed to save note edits."));
    }
  }

  async function handleDeleteTodo(todoId: string) {
    try {
      await deleteStudyTodo(todoId);
      setTodos((prev) => prev.filter((t) => t.id !== todoId));
    } catch (err) {
      onNotify?.("error", formatApiError(err, "Failed to delete task."));
    }
  }

  function formatTodosAsText(): string {
    const header = `${userName ? `${userName}'s ` : ""}Study To-Do & Short Notes`;
    if (todos.length === 0) return `${header}\n\nNo tasks or notes yet.\n`;
    const lines = [header, ""];
    todos.forEach((t) => {
      lines.push(`${t.completed ? "[x]" : "[ ]"} ${t.title}`);
      if (t.note) lines.push(`    Note: ${t.note}`);
    });
    return lines.join("\n") + "\n";
  }

  async function handleCopyTodos() {
    try {
      await navigator.clipboard.writeText(formatTodosAsText());
      onNotify?.("success", "Study to-dos & short notes copied.");
    } catch {
      onNotify?.("error", "Could not copy notes to clipboard.");
    }
  }

  function handleExportTodosTxt() {
    const blob = new Blob([formatTodosAsText()], {
      type: "text/plain;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "study_todos_notes.txt";
    a.click();
    URL.revokeObjectURL(url);
    onNotify?.("success", "Exported study_todos_notes.txt");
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
            Review recent lectures, track quiz progress, manage completed topics, and keep study notes.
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

      {/* Study Analytics, Completed Topics & To-Do Widgets */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* 1. Quiz Performance Analysis Chart */}
        <div className="lg:col-span-2 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-5 shadow-sm flex flex-col justify-between gap-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <div className="h-8 w-8 rounded-xl bg-indigo-500/10 text-indigo-500 flex items-center justify-center">
                <BarChart3 className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Quiz Performance Analysis
                </h2>
                <p className="text-[11px] text-slate-500 dark:text-slate-400">
                  Score progression across your attempts
                </p>
              </div>
            </div>

            <select
              aria-label="Filter quiz analytics by lecture"
              value={analyticsLectureFilter}
              onChange={(e) => setAnalyticsLectureFilter(e.target.value)}
              className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs text-slate-700 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 max-w-xs"
            >
              <option value="">All Lectures</option>
              {readyLectures.map((lec) => (
                <option key={lec.id} value={lec.id}>
                  {lec.title}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-3 gap-2.5">
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2.5">
              <p className="text-[11px] text-slate-500 dark:text-slate-400">Average Score</p>
              <p className="text-lg font-bold text-indigo-600 dark:text-indigo-400">
                {analytics.average_score}%
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2.5">
              <p className="text-[11px] text-slate-500 dark:text-slate-400">Best Score</p>
              <p className="text-lg font-bold text-emerald-600 dark:text-emerald-400">
                {analytics.best_score}%
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2.5">
              <p className="text-[11px] text-slate-500 dark:text-slate-400">Attempts</p>
              <p className="text-lg font-bold text-slate-900 dark:text-slate-100">
                {analytics.attempts_count}
              </p>
            </div>
          </div>

          {loadingAnalytics ? (
            <div className="h-44 flex items-center justify-center text-xs text-slate-400 gap-2">
              <Loader2 className="h-4 w-4 animate-spin" /> Loading quiz analytics...
            </div>
          ) : chartData.length === 0 ? (
            <div className="h-44 rounded-xl border border-dashed border-slate-200 dark:border-slate-800 flex flex-col items-center justify-center text-center px-4">
              <ListChecks className="h-6 w-6 text-slate-400 mb-1.5" />
              <p className="text-xs font-medium text-slate-600 dark:text-slate-300">
                No quiz attempts recorded yet
              </p>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Complete a quiz inside any ready lecture to visualize your score trend.
              </p>
            </div>
          ) : (
            <div className="h-48 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={chartData}
                  margin={{ top: 8, right: 10, left: -20, bottom: 0 }}
                >
                  <defs>
                    <linearGradient id="quizScoreGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#6366f1" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#6366f1" stopOpacity={0.0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 11, fill: "#94a3b8" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    domain={[0, 100]}
                    unit="%"
                    tick={{ fontSize: 11, fill: "#94a3b8" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "0.75rem",
                      fontSize: "12px",
                      color: "#f8fafc",
                    }}
                    formatter={(value, _name, item) => {
                      const row = item?.payload as
                        | { score?: number; total_questions?: number; lecture_title?: string }
                        | undefined;
                      const displayVal = Array.isArray(value) ? value[0] : value;
                      return [
                        `${displayVal ?? 0}% (${row?.score ?? 0}/${row?.total_questions ?? 0})`,
                        row?.lecture_title || "Quiz",
                      ];
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="percentage"
                    stroke="#6366f1"
                    strokeWidth={2.5}
                    fill="url(#quizScoreGrad)"
                    activeDot={{ r: 5 }}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* 2. Completed Topics Card */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-5 shadow-sm flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="h-8 w-8 rounded-xl bg-emerald-500/10 text-emerald-500 flex items-center justify-center">
                <CheckCircle2 className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Completed Topics
                </h2>
                <p className="text-[11px] text-slate-500 dark:text-slate-400">
                  {topicsData.completed_count} of {topicsData.total} done ({topicsData.completion_rate}%)
                </p>
              </div>
            </div>
          </div>

          <div className="h-2 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
            <div
              className="h-full rounded-full bg-emerald-500 transition-all duration-300"
              style={{ width: `${Math.min(100, topicsData.completion_rate)}%` }}
            />
          </div>

          <form onSubmit={handleAddTopic} className="flex gap-2">
            <input
              type="text"
              value={newTopicTitle}
              onChange={(e) => setNewTopicTitle(e.target.value)}
              placeholder="Add completed or study topic..."
              className="flex-1 min-w-0 px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs focus:outline-none focus:ring-2 focus:ring-emerald-500/50"
            />
            <button
              type="submit"
              disabled={addingTopic || !newTopicTitle.trim()}
              aria-label="Add topic"
              className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white shrink-0"
            >
              {addingTopic ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : "Add"}
            </button>
          </form>

          <div className="flex-1 max-h-48 overflow-y-auto space-y-1.5 pr-1">
            {loadingTopics ? (
              <p className="text-xs text-slate-400 py-4 text-center">Loading topics...</p>
            ) : topicsData.topics.length === 0 ? (
              <p className="text-xs text-slate-400 py-4 text-center">
                No topics tracked yet. Add one above or complete a lecture quiz.
              </p>
            ) : (
              topicsData.topics.map((topic) => (
                <div
                  key={topic.id}
                  className="flex items-center justify-between gap-2 rounded-xl border border-slate-100 dark:border-slate-800/80 bg-slate-50/70 dark:bg-slate-950/50 px-2.5 py-2"
                >
                  <button
                    type="button"
                    onClick={() => handleToggleTopic(topic)}
                    className="flex items-center gap-2 min-w-0 flex-1 text-left"
                  >
                    <span
                      className={`h-4 w-4 rounded border flex items-center justify-center shrink-0 transition-colors ${
                        topic.completed
                          ? "bg-emerald-500 border-emerald-500 text-white"
                          : "border-slate-300 dark:border-slate-600"
                      }`}
                    >
                      {topic.completed && <Check className="h-3 w-3" />}
                    </span>
                    <span
                      className={`text-xs truncate ${
                        topic.completed
                          ? "line-through text-slate-400"
                          : "text-slate-700 dark:text-slate-200"
                      }`}
                    >
                      {topic.title}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteTopic(topic.id)}
                    aria-label={`Delete topic ${topic.title}`}
                    className="p-1 text-slate-400 hover:text-rose-500 shrink-0"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* 3. Study To-Do & Short Notes Widget */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <div className="h-8 w-8 rounded-xl bg-violet-500/10 text-violet-500 flex items-center justify-center">
              <ListTodo className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Study To-Do &amp; Short Notes
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Track revision tasks and quick formulas or takeaways per account
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopyTodos}
              disabled={todos.length === 0}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-40"
            >
              <Copy className="h-3.5 w-3.5" /> Copy Notes
            </button>
            <button
              type="button"
              onClick={handleExportTodosTxt}
              disabled={todos.length === 0}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-40"
            >
              <Download className="h-3.5 w-3.5" /> Export TXT
            </button>
          </div>
        </div>

        <form onSubmit={handleAddTodo} className="grid grid-cols-1 sm:grid-cols-12 gap-2.5">
          <input
            type="text"
            value={newTodoTitle}
            onChange={(e) => setNewTodoTitle(e.target.value)}
            placeholder="Task or topic (e.g., Revise AVL Rotations)"
            className="sm:col-span-4 px-3 py-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs sm:text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/50"
          />
          <input
            type="text"
            value={newTodoNote}
            onChange={(e) => setNewTodoNote(e.target.value)}
            placeholder="Short note (optional — key formula, page, reminder...)"
            className="sm:col-span-6 px-3 py-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs sm:text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/50"
          />
          <button
            type="submit"
            disabled={addingTodo || !newTodoTitle.trim()}
            className="sm:col-span-2 inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white"
          >
            {addingTodo ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
            Add Task
          </button>
        </form>

        {loadingTodos ? (
          <p className="text-xs text-slate-400 py-3 text-center">Loading study tasks...</p>
        ) : todos.length === 0 ? (
          <p className="text-xs text-slate-400 py-3 text-center">
            No study to-dos or short notes yet. Add a revision task above.
          </p>
        ) : (
          <div className="max-h-60 overflow-y-auto grid grid-cols-1 md:grid-cols-2 gap-2.5 pr-1">
            {todos.map((item) => {
              const isEditing = editingTodoId === item.id;
              return (
                <div
                  key={item.id}
                  className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3 space-y-2"
                >
                  {isEditing ? (
                    <div className="space-y-2">
                      <input
                        type="text"
                        value={editTodoTitle}
                        onChange={(e) => setEditTodoTitle(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs"
                      />
                      <textarea
                        rows={2}
                        value={editTodoNote}
                        onChange={(e) => setEditTodoNote(e.target.value)}
                        placeholder="Short note..."
                        className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs"
                      />
                      <div className="flex justify-end gap-1.5">
                        <button
                          type="button"
                          onClick={() => setEditingTodoId(null)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] border border-slate-300 dark:border-slate-700"
                        >
                          <X className="h-3 w-3" /> Cancel
                        </button>
                        <button
                          type="button"
                          onClick={() => handleSaveTodoEdit(item.id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-indigo-600 text-white"
                        >
                          <Check className="h-3 w-3" /> Save
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => handleToggleTodo(item)}
                        className="flex items-start gap-2.5 min-w-0 flex-1 text-left"
                      >
                        <span
                          className={`mt-0.5 h-4 w-4 rounded border flex items-center justify-center shrink-0 transition-colors ${
                            item.completed
                              ? "bg-indigo-600 border-indigo-600 text-white"
                              : "border-slate-300 dark:border-slate-600"
                          }`}
                        >
                          {item.completed && <Check className="h-3 w-3" />}
                        </span>
                        <div className="min-w-0 flex-1">
                          <p
                            className={`text-xs sm:text-sm font-medium ${
                              item.completed
                                ? "line-through text-slate-400"
                                : "text-slate-800 dark:text-slate-100"
                            }`}
                          >
                            {item.title}
                          </p>
                          {item.note && (
                            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5 whitespace-pre-wrap break-words">
                              {item.note}
                            </p>
                          )}
                        </div>
                      </button>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => {
                            setEditingTodoId(item.id);
                            setEditTodoTitle(item.title);
                            setEditTodoNote(item.note);
                          }}
                          aria-label={`Edit task ${item.title}`}
                          className="p-1 text-slate-400 hover:text-indigo-500"
                        >
                          <Pencil className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteTodo(item.id)}
                          aria-label={`Delete task ${item.title}`}
                          className="p-1 text-slate-400 hover:text-rose-500"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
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
