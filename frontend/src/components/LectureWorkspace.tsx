import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  Download,
  FileText,
  GraduationCap,
  HelpCircle,
  ListChecks,
  Loader2,
  MessageSquareText,
  Pencil,
  Save,
  Search,
  Send,
  Sparkles,
  Volume2,
  X,
  XCircle,
} from "lucide-react";
import {
  askDoubt,
  downloadExport,
  submitQuiz,
  updateOutputs,
  updateTranscript,
} from "../api/client";
import type {
  DoubtAnswer,
  LectureDetailResponse,
  QuizSubmitResponse,
  TimestampCitation,
  TranscriptSegment,
  WorkspaceTab,
} from "../types/lecture";
import { formatMmSs } from "../utils/format";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: TimestampCitation[];
  covered?: boolean;
}

interface LectureWorkspaceProps {
  detail: LectureDetailResponse;
  initialTab?: WorkspaceTab;
  onDetailUpdated?: (updated: LectureDetailResponse) => void;
  onNotify: (type: "success" | "error" | "info", message: string) => void;
}

export function LectureWorkspace({
  detail,
  initialTab = "summary",
  onDetailUpdated,
  onNotify,
}: LectureWorkspaceProps) {
  const { lecture, transcript, pack } = detail;
  const [activeTab, setActiveTab] = useState<WorkspaceTab>(initialTab);
  const [detailExpanded, setDetailExpanded] = useState(true);

  // Review / Edit states
  const [editingSummary, setEditingSummary] = useState(false);
  const [draftTitle, setDraftTitle] = useState(lecture.title);
  const [draftShortSummary, setDraftShortSummary] = useState(
    pack?.short_summary ?? ""
  );
  const [draftDetailedSummary, setDraftDetailedSummary] = useState(
    pack?.detailed_summary ?? ""
  );
  const [savingSummary, setSavingSummary] = useState(false);

  const [editingNotes, setEditingNotes] = useState(false);
  const [draftNotes, setDraftNotes] = useState(
    pack?.structured_notes_markdown ?? ""
  );
  const [savingNotes, setSavingNotes] = useState(false);

  const [editingTranscript, setEditingTranscript] = useState(false);
  const [draftSegments, setDraftSegments] = useState<TranscriptSegment[]>(
    transcript?.segments ?? []
  );
  const [savingTranscript, setSavingTranscript] = useState(false);

  // Notes & exports
  const [exportingFmt, setExportingFmt] = useState<"pdf" | "txt" | "audio" | null>(
    null
  );
  const [audioUrl, setAudioUrl] = useState<string | null>(null);

  // Transcript
  const [transcriptSearch, setTranscriptSearch] = useState("");
  const [highlightedStart, setHighlightedStart] = useState<number | null>(null);
  const segmentRefs = useRef<Record<number, HTMLDivElement | null>>({});

  // Exam Questions
  const [marksFilter, setMarksFilter] = useState<"all" | 2 | 5 | 10>("all");
  const [openQuestions, setOpenQuestions] = useState<Record<number, boolean>>({
    0: true,
  });

  // Quiz
  const [quizViewMode, setQuizViewMode] = useState<"step" | "list">("step");
  const [currentQuizIdx, setCurrentQuizIdx] = useState(0);
  const [quizAnswers, setQuizAnswers] = useState<Record<number, number>>({});
  const [quizSubmitting, setQuizSubmitting] = useState(false);
  const [quizResult, setQuizResult] = useState<QuizSubmitResponse | null>(null);

  // Doubt Chat
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const chatEndRef = useRef<HTMLDivElement>(null);

  // Reset per-lecture UI state when switching lectures
  useEffect(() => {
    setActiveTab(initialTab);
    setEditingSummary(false);
    setEditingNotes(false);
    setEditingTranscript(false);
    setDraftTitle(lecture.title);
    setDraftShortSummary(pack?.short_summary ?? "");
    setDraftDetailedSummary(pack?.detailed_summary ?? "");
    setDraftNotes(pack?.structured_notes_markdown ?? "");
    setDraftSegments(transcript?.segments ?? []);
    setTranscriptSearch("");
    setHighlightedStart(null);
    setMarksFilter("all");
    setOpenQuestions({ 0: true });
    setCurrentQuizIdx(0);
    setQuizAnswers({});
    setQuizResult(null);
    setChatMessages([]);
    setChatInput("");
    setAudioUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
  }, [lecture.id, initialTab]);

  useEffect(() => {
    setDraftTitle(lecture.title);
    setDraftShortSummary(pack?.short_summary ?? "");
    setDraftDetailedSummary(pack?.detailed_summary ?? "");
    setDraftNotes(pack?.structured_notes_markdown ?? "");
    setDraftSegments(transcript?.segments ?? []);
  }, [lecture.title, pack, transcript]);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatMessages, chatLoading]);

  const segments = transcript?.segments ?? [];
  const filteredSegments = useMemo(() => {
    const q = transcriptSearch.trim().toLowerCase();
    if (!q) return segments;
    return segments.filter((s) => s.text.toLowerCase().includes(q));
  }, [segments, transcriptSearch]);

  const examQuestions = pack?.exam_questions ?? [];
  const filteredExamQuestions = useMemo(() => {
    return examQuestions
      .map((q, idx) => ({ ...q, originalIndex: idx }))
      .filter((q) => (marksFilter === "all" ? true : q.marks === marksFilter));
  }, [examQuestions, marksFilter]);

  const quizItems = pack?.quiz ?? [];

  async function copyToClipboard(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text);
      onNotify("success", `${label} copied to clipboard.`);
    } catch {
      onNotify("error", "Clipboard access denied by browser.");
    }
  }

  async function handleSaveSummaryEdits() {
    setSavingSummary(true);
    try {
      const updated = await updateOutputs(lecture.id, {
        title: draftTitle.trim() || lecture.title,
        short_summary: draftShortSummary,
        detailed_summary: draftDetailedSummary,
      });
      onDetailUpdated?.({
        ...detail,
        lecture: updated.lecture,
        pack: updated.pack,
      });
      setAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return null;
      });
      setEditingSummary(false);
      onNotify("success", "Summary & title saved.");
    } catch (err) {
      onNotify(
        "error",
        err instanceof Error ? err.message : "Failed to save summary edits."
      );
    } finally {
      setSavingSummary(false);
    }
  }

  async function handleSaveNotesEdits() {
    setSavingNotes(true);
    try {
      const updated = await updateOutputs(lecture.id, {
        structured_notes_markdown: draftNotes,
      });
      onDetailUpdated?.({
        ...detail,
        lecture: updated.lecture,
        pack: updated.pack,
      });
      setEditingNotes(false);
      onNotify("success", "Study notes updated.");
    } catch (err) {
      onNotify(
        "error",
        err instanceof Error ? err.message : "Failed to save notes."
      );
    } finally {
      setSavingNotes(false);
    }
  }

  async function handleSaveTranscriptEdits() {
    setSavingTranscript(true);
    try {
      const cleaned = draftSegments.filter((s) => s.text.trim().length > 0);
      const updatedTranscript = await updateTranscript(lecture.id, {
        segments: cleaned,
      });
      onDetailUpdated?.({
        ...detail,
        transcript: updatedTranscript,
      });
      setEditingTranscript(false);
      onNotify("success", "Transcript saved and RAG index refreshed.");
    } catch (err) {
      onNotify(
        "error",
        err instanceof Error ? err.message : "Failed to save transcript."
      );
    } finally {
      setSavingTranscript(false);
    }
  }

  async function handleExport(format: "pdf" | "txt" | "audio") {
    setExportingFmt(format);
    try {
      const { blob, filename } = await downloadExport(lecture.id, format);
      if (format === "audio") {
        const nextUrl = URL.createObjectURL(blob);
        setAudioUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return nextUrl;
        });
        onNotify("success", "Audio summary ready to play.");
      } else {
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = filename;
        document.body.appendChild(anchor);
        anchor.click();
        anchor.remove();
        URL.revokeObjectURL(url);
        onNotify("success", `Downloaded ${filename}`);
      }
    } catch (err) {
      onNotify(
        "error",
        err instanceof Error ? err.message : `Failed to export ${format}`
      );
    } finally {
      setExportingFmt(null);
    }
  }

  function handleJumpToTimestamp(startTime: number) {
    setTranscriptSearch("");
    setActiveTab("transcript");
    // Find nearest segment
    let bestIdx = 0;
    let bestDiff = Infinity;
    segments.forEach((seg, idx) => {
      const diff = Math.abs(seg.start - startTime);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = idx;
      }
    });
    setHighlightedStart(bestIdx);
    setTimeout(() => {
      segmentRefs.current[bestIdx]?.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }, 120);
  }

  async function handleQuizSubmit() {
    if (quizItems.length === 0) return;
    const ordered: number[] = [];
    for (let i = 0; i < quizItems.length; i += 1) {
      if (quizAnswers[i] === undefined) {
        onNotify(
          "info",
          `Please answer question ${i + 1} before submitting the quiz.`
        );
        if (quizViewMode === "step") setCurrentQuizIdx(i);
        return;
      }
      ordered.push(quizAnswers[i]);
    }

    setQuizSubmitting(true);
    try {
      const res = await submitQuiz(lecture.id, ordered);
      setQuizResult(res);
      onNotify(
        "success",
        `Quiz graded: ${res.score}/${res.total_questions} (${res.percentage}%)`
      );
    } catch (err) {
      onNotify(
        "error",
        err instanceof Error ? err.message : "Failed to grade quiz."
      );
    } finally {
      setQuizSubmitting(false);
    }
  }

  async function handleSendDoubt(questionText?: string) {
    const q = (questionText ?? chatInput).trim();
    if (!q || chatLoading) return;
    setChatInput("");
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: q,
    };
    setChatMessages((prev) => [...prev, userMsg]);
    setChatLoading(true);
    try {
      const ans: DoubtAnswer = await askDoubt(lecture.id, q);
      setChatMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          content: ans.answer,
          citations: ans.citations,
          covered: ans.covered_in_lecture,
        },
      ]);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Unable to answer doubt.";
      onNotify("error", msg);
      setChatMessages((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: "assistant",
          content: `Error: ${msg}`,
          covered: false,
        },
      ]);
    } finally {
      setChatLoading(false);
    }
  }

  const tabs: Array<{
    id: WorkspaceTab;
    label: string;
    icon: typeof Sparkles;
  }> = [
    { id: "summary", label: "Overview", icon: Sparkles },
    { id: "notes", label: "Study Notes", icon: BookOpen },
    { id: "transcript", label: "Transcript", icon: FileText },
    { id: "exam", label: "Exam Questions", icon: GraduationCap },
    { id: "quiz", label: "Quiz", icon: ListChecks },
    { id: "doubt", label: "Doubt Chat", icon: MessageSquareText },
  ];

  return (
    <div className="space-y-6">
      {/* Workspace Header */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-5 sm:p-6 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1.5 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20">
                Ready
              </span>
              {transcript?.language && (
                <span className="text-[11px] font-medium px-2.5 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 uppercase">
                  {transcript.language}
                </span>
              )}
              {(lecture.duration_seconds || transcript?.duration) && (
                <span className="inline-flex items-center gap-1 text-xs text-slate-500 dark:text-slate-400">
                  <Clock className="h-3.5 w-3.5" />
                  {formatMmSs(lecture.duration_seconds ?? transcript?.duration)}
                </span>
              )}
            </div>
            <h2 className="text-xl sm:text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50 truncate">
              {lecture.title}
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={exportingFmt !== null || !pack}
              onClick={() => handleExport("pdf")}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 transition-colors disabled:opacity-50"
            >
              {exportingFmt === "pdf" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Download className="h-3.5 w-3.5" />
              )}
              PDF
            </button>
            <button
              type="button"
              disabled={exportingFmt !== null || !pack}
              onClick={() => handleExport("txt")}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 transition-colors disabled:opacity-50"
            >
              {exportingFmt === "txt" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Download className="h-3.5 w-3.5" />
              )}
              TXT
            </button>
            <button
              type="button"
              disabled={exportingFmt !== null || !pack}
              onClick={() => handleExport("audio")}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white transition-colors disabled:opacity-50"
            >
              {exportingFmt === "audio" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Volume2 className="h-3.5 w-3.5" />
              )}
              Audio Summary
            </button>
          </div>
        </div>

        {audioUrl && (
          <div className="mt-4 pt-4 border-t border-slate-200 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center gap-3">
            <span className="text-xs font-medium text-slate-600 dark:text-slate-300 flex items-center gap-1.5 shrink-0">
              <Volume2 className="h-4 w-4 text-indigo-500" />
              Summary Audio:
            </span>
            <audio controls src={audioUrl} className="w-full h-9" />
          </div>
        )}
      </div>

      {/* Tab Navigation */}
      <nav className="flex items-center gap-1.5 overflow-x-auto pb-1 no-scrollbar">
        {tabs.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`shrink-0 inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs sm:text-sm font-medium transition-all border ${
                isActive
                  ? "bg-indigo-600 text-white border-indigo-600 shadow-sm shadow-indigo-600/20"
                  : "bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-800 hover:bg-slate-50 dark:hover:bg-slate-800"
              }`}
            >
              <Icon className="h-4 w-4" />
              {tab.label}
            </button>
          );
        })}
      </nav>

      {/* Tab Panels */}
      {activeTab === "summary" && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Segments
              </p>
              <p className="text-xl font-bold mt-1">{segments.length}</p>
            </div>
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Exam Questions
              </p>
              <p className="text-xl font-bold mt-1">{examQuestions.length}</p>
            </div>
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Quiz MCQs
              </p>
              <p className="text-xl font-bold mt-1">{quizItems.length}</p>
            </div>
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                STT Engine
              </p>
              <p className="text-sm font-semibold mt-2 truncate">
                {transcript?.engine || lecture.stt_engine || "groq_whisper"}
              </p>
            </div>
          </div>

          <div className="rounded-2xl border border-indigo-500/25 bg-gradient-to-br from-indigo-500/10 via-white to-violet-500/5 dark:from-indigo-500/10 dark:via-slate-900 dark:to-violet-500/10 p-6">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <h3 className="text-sm font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-400 flex items-center gap-1.5">
                <Sparkles className="h-4 w-4" />
                Quick Overview
              </h3>
              <div className="flex items-center gap-3">
                {pack && !editingSummary && (
                  <button
                    type="button"
                    onClick={() => setEditingSummary(true)}
                    className="text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:underline inline-flex items-center gap-1"
                  >
                    <Pencil className="h-3.5 w-3.5" /> Review &amp; Edit
                  </button>
                )}
                {pack && (
                  <button
                    type="button"
                    onClick={() => copyToClipboard(pack.short_summary, "Short summary")}
                    className="text-xs text-slate-500 hover:text-slate-800 dark:hover:text-slate-200 inline-flex items-center gap-1"
                  >
                    <Copy className="h-3.5 w-3.5" /> Copy
                  </button>
                )}
              </div>
            </div>

            {editingSummary ? (
              <div className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1">
                    Lecture Title
                  </label>
                  <input
                    type="text"
                    value={draftTitle}
                    onChange={(e) => setDraftTitle(e.target.value)}
                    className="w-full px-3.5 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1">
                    Short Summary
                  </label>
                  <textarea
                    rows={3}
                    value={draftShortSummary}
                    onChange={(e) => setDraftShortSummary(e.target.value)}
                    className="w-full px-3.5 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1">
                    Detailed Summary
                  </label>
                  <textarea
                    rows={6}
                    value={draftDetailedSummary}
                    onChange={(e) => setDraftDetailedSummary(e.target.value)}
                    className="w-full px-3.5 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
                  />
                </div>
                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setEditingSummary(false);
                      setDraftTitle(lecture.title);
                      setDraftShortSummary(pack?.short_summary ?? "");
                      setDraftDetailedSummary(pack?.detailed_summary ?? "");
                    }}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl text-xs font-medium border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
                  >
                    <X className="h-3.5 w-3.5" /> Cancel
                  </button>
                  <button
                    type="button"
                    disabled={savingSummary}
                    onClick={handleSaveSummaryEdits}
                    className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-50"
                  >
                    {savingSummary ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Save className="h-3.5 w-3.5" />
                    )}
                    Save Changes
                  </button>
                </div>
              </div>
            ) : (
              <p className="text-sm sm:text-base leading-relaxed text-slate-800 dark:text-slate-200">
                {pack?.short_summary || "No short summary available."}
              </p>
            )}
          </div>

          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 overflow-hidden">
            <button
              type="button"
              onClick={() => setDetailExpanded((v) => !v)}
              className="w-full px-6 py-4 flex items-center justify-between text-left hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-colors"
            >
              <span className="font-semibold text-sm sm:text-base text-slate-900 dark:text-slate-100">
                Detailed Lecture Summary
              </span>
              {detailExpanded ? (
                <ChevronUp className="h-4 w-4 text-slate-400" />
              ) : (
                <ChevronDown className="h-4 w-4 text-slate-400" />
              )}
            </button>
            {detailExpanded && (
              <div className="px-6 pb-6 pt-1 border-t border-slate-100 dark:border-slate-800/70">
                <p className="text-sm sm:text-[15px] leading-7 text-slate-700 dark:text-slate-300 whitespace-pre-line">
                  {pack?.detailed_summary || "No detailed summary available."}
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === "notes" && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-5 sm:p-7 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 mb-5 border-b border-slate-200 dark:border-slate-800">
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Structured Study Notes
            </h3>
            <div className="flex flex-wrap items-center gap-2">
              {pack && !editingNotes && (
                <button
                  type="button"
                  onClick={() => setEditingNotes(true)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium border border-indigo-500/30 text-indigo-600 dark:text-indigo-300 hover:bg-indigo-500/10 transition-colors"
                >
                  <Pencil className="h-3.5 w-3.5" /> Review &amp; Edit
                </button>
              )}
              <button
                type="button"
                disabled={!pack}
                onClick={() =>
                  pack &&
                  copyToClipboard(pack.structured_notes_markdown, "Study notes")
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
              >
                <Copy className="h-3.5 w-3.5" /> Copy Markdown
              </button>
              <button
                type="button"
                disabled={exportingFmt !== null || !pack}
                onClick={() => handleExport("pdf")}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
              >
                <Download className="h-3.5 w-3.5" /> Export PDF
              </button>
              <button
                type="button"
                disabled={exportingFmt !== null || !pack}
                onClick={() => handleExport("txt")}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
              >
                <Download className="h-3.5 w-3.5" /> Export TXT
              </button>
            </div>
          </div>
          {editingNotes ? (
            <div className="space-y-3">
              <textarea
                rows={16}
                value={draftNotes}
                onChange={(e) => setDraftNotes(e.target.value)}
                className="w-full font-mono text-xs sm:text-sm p-4 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
              />
              <div className="flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setEditingNotes(false);
                    setDraftNotes(pack?.structured_notes_markdown ?? "");
                  }}
                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl text-xs font-medium border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
                >
                  <X className="h-3.5 w-3.5" /> Cancel
                </button>
                <button
                  type="button"
                  disabled={savingNotes}
                  onClick={handleSaveNotesEdits}
                  className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-50"
                >
                  {savingNotes ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Save className="h-3.5 w-3.5" />
                  )}
                  Save Notes
                </button>
              </div>
            </div>
          ) : (
            <div className="markdown-body">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {pack?.structured_notes_markdown || "_No study notes generated._"}
              </ReactMarkdown>
            </div>
          )}
        </div>
      )}

      {activeTab === "transcript" && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-5 sm:p-6 shadow-sm space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="relative flex-1 max-w-md">
              <Search className="h-4 w-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={transcriptSearch}
                onChange={(e) => setTranscriptSearch(e.target.value)}
                placeholder="Search transcript keywords..."
                className="w-full pl-10 pr-4 py-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
              />
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {transcript && !editingTranscript && (
                <button
                  type="button"
                  onClick={() => {
                    setDraftSegments(segments.map((s) => ({ ...s })));
                    setEditingTranscript(true);
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium border border-indigo-500/30 text-indigo-600 dark:text-indigo-300 hover:bg-indigo-500/10 transition-colors"
                >
                  <Pencil className="h-3.5 w-3.5" /> Review &amp; Edit
                </button>
              )}
              <button
                type="button"
                disabled={!transcript}
                onClick={() =>
                  transcript &&
                  copyToClipboard(transcript.full_text, "Full transcript")
                }
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
              >
                <Copy className="h-3.5 w-3.5" /> Copy All
              </button>
              <button
                type="button"
                disabled={!transcript}
                onClick={() => {
                  if (!transcript) return;
                  const text = segments
                    .map(
                      (s) =>
                        `[${formatMmSs(s.start)} - ${formatMmSs(s.end)}] ${s.text}`
                    )
                    .join("\n");
                  const blob = new Blob([text], {
                    type: "text/plain;charset=utf-8",
                  });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement("a");
                  a.href = url;
                  a.download = `${lecture.title.replace(/\s+/g, "_")}_transcript.txt`;
                  a.click();
                  URL.revokeObjectURL(url);
                }}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
              >
                <Download className="h-3.5 w-3.5" /> Download TXT
              </button>
            </div>
          </div>

          {editingTranscript ? (
            <div className="space-y-3">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Edit transcribed lines below. Timestamps remain preserved and saving refreshes Doubt Chat indexing.
              </p>
              <div className="space-y-2.5 max-h-[460px] overflow-y-auto pr-1">
                {draftSegments.map((seg, idx) => (
                  <div
                    key={`${seg.start}-${idx}`}
                    className="flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-3"
                  >
                    <span className="shrink-0 font-mono text-xs px-2 py-1 rounded-md bg-slate-100 dark:bg-slate-800 text-indigo-600 dark:text-indigo-300 w-fit">
                      [{formatMmSs(seg.start)} - {formatMmSs(seg.end)}]
                    </span>
                    <input
                      type="text"
                      value={seg.text}
                      onChange={(e) => {
                        const val = e.target.value;
                        setDraftSegments((prev) =>
                          prev.map((item, i) =>
                            i === idx ? { ...item, text: val } : item
                          )
                        );
                      }}
                      className="flex-1 px-3 py-1.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
                    />
                  </div>
                ))}
              </div>
              <div className="flex items-center justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setEditingTranscript(false)}
                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl text-xs font-medium border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
                >
                  <X className="h-3.5 w-3.5" /> Cancel
                </button>
                <button
                  type="button"
                  disabled={savingTranscript}
                  onClick={handleSaveTranscriptEdits}
                  className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-50"
                >
                  {savingTranscript ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Save className="h-3.5 w-3.5" />
                  )}
                  Save Transcript
                </button>
              </div>
            </div>
          ) : (
            <div className="space-y-2 max-h-[540px] overflow-y-auto pr-1">
            {filteredSegments.length === 0 ? (
              <p className="text-sm text-slate-500 py-8 text-center">
                {transcript
                  ? "No transcript segments match your search."
                  : "No transcript available."}
              </p>
            ) : (
              filteredSegments.map((seg, idx) => {
                const origIdx = segments.indexOf(seg);
                const isHighlighted = highlightedStart === origIdx;
                return (
                  <div
                    key={`${seg.start}-${idx}`}
                    ref={(el) => {
                      if (origIdx >= 0) segmentRefs.current[origIdx] = el;
                    }}
                    className={`flex flex-col sm:flex-row sm:items-start gap-2 sm:gap-4 rounded-xl px-3.5 py-2.5 border transition-colors ${
                      isHighlighted
                        ? "border-indigo-500 bg-indigo-500/10"
                        : "border-transparent hover:border-slate-200 dark:hover:border-slate-800 hover:bg-slate-50 dark:hover:bg-slate-800/40"
                    }`}
                  >
                    <span className="shrink-0 font-mono text-xs px-2 py-0.5 rounded-md bg-slate-100 dark:bg-slate-800 text-indigo-600 dark:text-indigo-300 w-fit">
                      [{formatMmSs(seg.start)} - {formatMmSs(seg.end)}]
                    </span>
                    <p className="text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                      {seg.text}
                    </p>
                  </div>
                );
              })
            )}
            </div>
          )}
        </div>
      )}

      {activeTab === "exam" && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              {(["all", 2, 5, 10] as const).map((weight) => {
                const count =
                  weight === "all"
                    ? examQuestions.length
                    : examQuestions.filter((q) => q.marks === weight).length;
                const active = marksFilter === weight;
                return (
                  <button
                    key={String(weight)}
                    type="button"
                    onClick={() => setMarksFilter(weight)}
                    className={`px-3.5 py-1.5 rounded-full text-xs font-medium border transition-colors ${
                      active
                        ? "bg-indigo-600 text-white border-indigo-600"
                        : "bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800"
                    }`}
                  >
                    {weight === "all" ? "All" : `${weight}-Mark`} ({count})
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  const next: Record<number, boolean> = {};
                  filteredExamQuestions.forEach((q) => {
                    next[q.originalIndex] = true;
                  });
                  setOpenQuestions(next);
                }}
                className="text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:underline"
              >
                Expand all
              </button>
              <span className="text-slate-400">·</span>
              <button
                type="button"
                onClick={() => setOpenQuestions({})}
                className="text-xs font-medium text-slate-500 hover:underline"
              >
                Collapse all
              </button>
            </div>
          </div>

          {filteredExamQuestions.length === 0 ? (
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-8 text-center text-sm text-slate-500">
              No exam questions in this category.
            </div>
          ) : (
            <div className="space-y-3">
              {filteredExamQuestions.map((item) => {
                const isOpen = Boolean(openQuestions[item.originalIndex]);
                const markBadge =
                  item.marks === 10
                    ? "bg-violet-500/10 text-violet-600 dark:text-violet-300 border-violet-500/20"
                    : item.marks === 5
                    ? "bg-indigo-500/10 text-indigo-600 dark:text-indigo-300 border-indigo-500/20"
                    : "bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border-emerald-500/20";

                return (
                  <div
                    key={item.originalIndex}
                    className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 overflow-hidden"
                  >
                    <button
                      type="button"
                      onClick={() =>
                        setOpenQuestions((prev) => ({
                          ...prev,
                          [item.originalIndex]: !isOpen,
                        }))
                      }
                      className="w-full px-5 py-4 flex items-start justify-between gap-4 text-left hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-colors"
                    >
                      <div className="flex items-start gap-3">
                        <span
                          className={`shrink-0 text-[11px] font-semibold px-2.5 py-0.5 rounded-full border mt-0.5 ${markBadge}`}
                        >
                          {item.marks}M
                        </span>
                        <span className="text-sm sm:text-[15px] font-medium text-slate-900 dark:text-slate-100">
                          {item.question}
                        </span>
                      </div>
                      {isOpen ? (
                        <ChevronUp className="h-4 w-4 shrink-0 text-slate-400 mt-1" />
                      ) : (
                        <ChevronDown className="h-4 w-4 shrink-0 text-slate-400 mt-1" />
                      )}
                    </button>
                    {isOpen && (
                      <div className="px-5 pb-5 pt-3 border-t border-slate-100 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-950/40">
                        <p className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                          Model Answer
                        </p>
                        <p className="text-sm leading-relaxed text-slate-700 dark:text-slate-300 whitespace-pre-line">
                          {item.answer}
                        </p>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {activeTab === "quiz" && (
        <div className="space-y-5">
          {quizItems.length === 0 ? (
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-8 text-center text-sm text-slate-500">
              No quiz questions generated for this lecture.
            </div>
          ) : (
            <>
              {quizResult && (
                <div className="rounded-2xl border border-indigo-500/30 bg-gradient-to-r from-indigo-500/10 to-violet-500/10 p-5 sm:p-6 flex flex-col sm:flex-row items-center justify-between gap-5">
                  <div className="flex items-center gap-4">
                    <div className="relative h-16 w-16 shrink-0">
                      <svg className="h-16 w-16 -rotate-90" viewBox="0 0 36 36">
                        <path
                          className="text-slate-200 dark:text-slate-800"
                          stroke="currentColor"
                          strokeWidth="3.5"
                          fill="none"
                          d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
                        />
                        <path
                          className="text-indigo-500"
                          stroke="currentColor"
                          strokeWidth="3.5"
                          strokeDasharray={`${quizResult.percentage}, 100`}
                          strokeLinecap="round"
                          fill="none"
                          d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
                        />
                      </svg>
                      <span className="absolute inset-0 flex items-center justify-center text-xs font-bold">
                        {Math.round(quizResult.percentage)}%
                      </span>
                    </div>
                    <div>
                      <h3 className="text-lg font-bold text-slate-900 dark:text-slate-50">
                        You scored {quizResult.score} out of{" "}
                        {quizResult.total_questions}
                      </h3>
                      <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-400">
                        Review the color-coded explanations below to lock in key concepts.
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setQuizResult(null);
                      setQuizAnswers({});
                      setCurrentQuizIdx(0);
                    }}
                    className="px-4 py-2 rounded-xl text-xs font-semibold border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
                  >
                    Retake Quiz
                  </button>
                </div>
              )}

              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                  {quizViewMode === "step" && !quizResult
                    ? `Question ${currentQuizIdx + 1} of ${quizItems.length} · `
                    : ""}
                  {Object.keys(quizAnswers).length} of {quizItems.length} answered
                </span>
                <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 p-0.5 bg-slate-100 dark:bg-slate-950">
                  <button
                    type="button"
                    onClick={() => setQuizViewMode("step")}
                    className={`px-3 py-1 rounded-lg text-xs font-medium ${
                      quizViewMode === "step"
                        ? "bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-sm"
                        : "text-slate-500"
                    }`}
                  >
                    One at a time
                  </button>
                  <button
                    type="button"
                    onClick={() => setQuizViewMode("list")}
                    className={`px-3 py-1 rounded-lg text-xs font-medium ${
                      quizViewMode === "list"
                        ? "bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-sm"
                        : "text-slate-500"
                    }`}
                  >
                    All questions
                  </button>
                </div>
              </div>

              {(quizViewMode === "step" && !quizResult
                ? [{ item: quizItems[currentQuizIdx], idx: currentQuizIdx }]
                : quizItems.map((item, idx) => ({ item, idx }))
              ).map(({ item, idx }) => {
                const graded = quizResult?.breakdown[idx];
                return (
                  <div
                    key={idx}
                    className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-5 space-y-3.5"
                  >
                    <p className="text-sm sm:text-base font-semibold text-slate-900 dark:text-slate-100">
                      Q{idx + 1}. {item.question}
                    </p>
                    <div className="grid grid-cols-1 gap-2">
                      {item.options.map((opt, optIdx) => {
                        const isSelected = quizAnswers[idx] === optIdx;
                        let optionStyle =
                          "border-slate-200 dark:border-slate-800 hover:border-indigo-400 bg-slate-50/50 dark:bg-slate-950/40";
                        if (graded) {
                          if (optIdx === graded.correct_index) {
                            optionStyle =
                              "border-emerald-500/60 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300";
                          } else if (isSelected && !graded.is_correct) {
                            optionStyle =
                              "border-rose-500/60 bg-rose-500/10 text-rose-700 dark:text-rose-300";
                          }
                        } else if (isSelected) {
                          optionStyle =
                            "border-indigo-500 bg-indigo-500/10 text-indigo-700 dark:text-indigo-200 ring-1 ring-indigo-500/30";
                        }

                        return (
                          <button
                            key={optIdx}
                            type="button"
                            disabled={Boolean(quizResult)}
                            onClick={() =>
                              setQuizAnswers((prev) => ({
                                ...prev,
                                [idx]: optIdx,
                              }))
                            }
                            className={`w-full text-left px-4 py-3 rounded-xl border text-sm flex items-center justify-between gap-3 transition-all ${optionStyle}`}
                          >
                            <span>
                              <span className="font-mono text-xs opacity-60 mr-2">
                                {String.fromCharCode(65 + optIdx)}.
                              </span>
                              {opt}
                            </span>
                            {graded && optIdx === graded.correct_index && (
                              <CheckCircle2 className="h-4 w-4 text-emerald-500 shrink-0" />
                            )}
                            {graded &&
                              isSelected &&
                              optIdx !== graded.correct_index && (
                                <XCircle className="h-4 w-4 text-rose-500 shrink-0" />
                              )}
                          </button>
                        );
                      })}
                    </div>

                    {graded && (
                      <div
                        className={`rounded-xl px-4 py-3 text-xs sm:text-sm border ${
                          graded.is_correct
                            ? "border-emerald-500/20 bg-emerald-500/5 text-emerald-800 dark:text-emerald-300"
                            : "border-amber-500/20 bg-amber-500/5 text-amber-800 dark:text-amber-300"
                        }`}
                      >
                        <span className="font-semibold">Explanation: </span>
                        {graded.explanation}
                      </div>
                    )}
                  </div>
                );
              })}

              {!quizResult && (
                <div className="flex items-center justify-between gap-3">
                  {quizViewMode === "step" ? (
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={currentQuizIdx === 0}
                        onClick={() => setCurrentQuizIdx((i) => Math.max(0, i - 1))}
                        className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-800 disabled:opacity-40"
                      >
                        <ArrowLeft className="h-3.5 w-3.5" /> Previous
                      </button>
                      <button
                        type="button"
                        disabled={currentQuizIdx >= quizItems.length - 1}
                        onClick={() =>
                          setCurrentQuizIdx((i) =>
                            Math.min(quizItems.length - 1, i + 1)
                          )
                        }
                        className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-800 disabled:opacity-40"
                      >
                        Next <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ) : (
                    <div />
                  )}

                  <button
                    type="button"
                    disabled={quizSubmitting}
                    onClick={handleQuizSubmit}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-semibold bg-indigo-600 hover:bg-indigo-500 text-white shadow-sm disabled:opacity-50"
                  >
                    {quizSubmitting ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" />
                        Grading...
                      </>
                    ) : (
                      "Submit Quiz"
                    )}
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {activeTab === "doubt" && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 flex flex-col h-[580px] overflow-hidden shadow-sm">
          <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <HelpCircle className="h-4 w-4 text-indigo-500" />
              <span className="text-sm font-semibold">
                Ask about &ldquo;{lecture.title}&rdquo;
              </span>
            </div>
            <span className="text-[11px] text-slate-400">
              Grounded in isolated lecture RAG index
            </span>
          </div>

          <div className="flex-1 overflow-y-auto p-5 space-y-4">
            {chatMessages.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center max-w-md mx-auto space-y-4">
                <div className="h-12 w-12 rounded-2xl bg-indigo-500/10 text-indigo-500 flex items-center justify-center">
                  <MessageSquareText className="h-6 w-6" />
                </div>
                <div className="space-y-1">
                  <p className="text-sm font-semibold text-slate-800 dark:text-slate-200">
                    Ask any doubt from this lecture
                  </p>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Answers are strictly grounded in the lecture transcript and include clickable timestamp citations.
                  </p>
                </div>
                <div className="flex flex-wrap justify-center gap-2">
                  {[
                    "What are the main definitions covered?",
                    "Summarize the key formulas or algorithms",
                    "Explain the core intuition with an example",
                  ].map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => handleSendDoubt(prompt)}
                      className="text-xs px-3 py-1.5 rounded-full border border-slate-200 dark:border-slate-700 hover:border-indigo-500/60 hover:bg-indigo-500/5 transition-colors"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              chatMessages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex ${
                    msg.role === "user" ? "justify-end" : "justify-start"
                  }`}
                >
                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed space-y-2.5 ${
                      msg.role === "user"
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-100 dark:bg-slate-800/90 text-slate-800 dark:text-slate-100 border border-slate-200 dark:border-slate-700/70"
                    }`}
                  >
                    <p className="whitespace-pre-line">{msg.content}</p>
                    {msg.citations && msg.citations.length > 0 && (
                      <div className="pt-2 border-t border-slate-200/70 dark:border-slate-700/70 space-y-1.5">
                        <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                          Timestamp Citations (click to jump)
                        </p>
                        <div className="flex flex-wrap gap-1.5">
                          {msg.citations.map((cite, cIdx) => (
                            <button
                              key={`${cite.timestamp_label}-${cIdx}`}
                              type="button"
                              onClick={() => handleJumpToTimestamp(cite.start_time)}
                              title={cite.excerpt}
                              className="inline-flex items-center gap-1 font-mono text-[11px] px-2.5 py-1 rounded-full bg-indigo-500/10 hover:bg-indigo-500/20 text-indigo-600 dark:text-indigo-300 border border-indigo-500/25 transition-colors"
                            >
                              <Clock className="h-3 w-3" />
                              {cite.timestamp_label}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}
            {chatLoading && (
              <div className="flex justify-start">
                <div className="rounded-2xl px-4 py-3 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 flex items-center gap-2 text-xs text-slate-500">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-500" />
                  Searching lecture context...
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSendDoubt();
            }}
            className="p-3.5 border-t border-slate-200 dark:border-slate-800 flex items-center gap-2 bg-slate-50/70 dark:bg-slate-950/50"
          >
            <input
              type="text"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask a doubt from this lecture..."
              className="flex-1 px-4 py-2.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
            />
            <button
              type="submit"
              disabled={chatLoading || !chatInput.trim()}
              className="p-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white transition-colors"
              aria-label="Send question"
            >
              <Send className="h-4 w-4" />
            </button>
          </form>
        </div>
      )}
    </div>
  );
}
