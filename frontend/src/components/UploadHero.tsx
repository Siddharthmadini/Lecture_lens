import { useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  Check,
  FileAudio,
  FileCheck2,
  FileText,
  Globe,
  HardDrive,
  Link2,
  Loader2,
  MessageSquareText,
  RefreshCw,
  Sparkles,
  Video,
  X,
} from "lucide-react";
import type { JobStage, JobStatus, UrlSourceType } from "../types/lecture";
import { formatBytes, friendlyErrorMessage } from "../utils/format";

const ALLOWED_EXTENSIONS = [".mp3", ".wav", ".m4a", ".mp4", ".mkv", ".webm"];
const MAX_UPLOAD_BYTES = 500 * 1024 * 1024;

const LANGUAGE_OPTIONS = [
  { label: "Auto-detect", value: "" },
  { label: "English", value: "en" },
  { label: "Hindi", value: "hi" },
  { label: "Telugu", value: "te" },
  { label: "Tamil", value: "ta" },
  { label: "Kannada", value: "kn" },
  { label: "Malayalam", value: "ml" },
  { label: "Bengali", value: "bn" },
  { label: "Marathi", value: "mr" },
  { label: "Spanish", value: "es" },
  { label: "French", value: "fr" },
  { label: "German", value: "de" },
];

const PIPELINE_STEPS: Array<{ key: JobStage; label: string }> = [
  { key: "uploaded", label: "Uploaded" },
  { key: "extracting_audio", label: "Extracting Audio" },
  { key: "transcribing", label: "Transcribing" },
  { key: "generating", label: "Generating Notes" },
  { key: "indexing_rag", label: "Indexing RAG" },
  { key: "ready", label: "Ready" },
];

const SOURCE_TYPE_META: Record<
  UrlSourceType,
  { label: string; Icon: typeof Globe }
> = {
  google_drive: { label: "Google Drive", Icon: HardDrive },
  youtube: { label: "YouTube / Video", Icon: Video },
  document: { label: "Document", Icon: FileText },
  media: { label: "Direct Media", Icon: FileAudio },
  webpage: { label: "Webpage", Icon: Globe },
};

function detectClientSourceType(rawUrl: string): UrlSourceType | null {
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return null;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return null;
  }
  const host = parsed.hostname.toLowerCase();
  const path = parsed.pathname.toLowerCase();
  if (host === "drive.google.com" || host === "docs.google.com") {
    return "google_drive";
  }
  if (
    host === "youtube.com" ||
    host.endsWith(".youtube.com") ||
    host === "youtu.be" ||
    host === "vimeo.com" ||
    host.endsWith(".vimeo.com") ||
    host === "dailymotion.com" ||
    host.endsWith(".dailymotion.com")
  ) {
    return "youtube";
  }
  if ([".pdf", ".docx", ".txt", ".md", ".csv"].some((ext) => path.endsWith(ext))) {
    return "document";
  }
  if (ALLOWED_EXTENSIONS.some((ext) => path.endsWith(ext))) {
    return "media";
  }
  return "webpage";
}

interface UploadHeroProps {
  activeJob: JobStatus | null;
  activeSourceType?: UrlSourceType | null;
  isSubmitting: boolean;
  uploadProgress: number | null;
  defaultLanguage?: string;
  isAuthenticated?: boolean;
  onOpenAuth?: () => void;
  onUploadFile: (file: File, title: string, language: string) => Promise<void>;
  onIngestUrl: (url: string, title: string, language: string) => Promise<void>;
  onRetry: () => void;
  onSwitchToFileUpload?: () => void;
  canRetry: boolean;
  onNotifyError: (msg: string) => void;
}

export function UploadHero({
  activeJob,
  activeSourceType = null,
  isSubmitting,
  uploadProgress,
  defaultLanguage = "",
  isAuthenticated = false,
  onOpenAuth,
  onUploadFile,
  onIngestUrl,
  onRetry,
  onSwitchToFileUpload,
  canRetry,
  onNotifyError,
}: UploadHeroProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [urlInput, setUrlInput] = useState("");
  const [dragActive, setDragActive] = useState(false);
  const [titleInput, setTitleInput] = useState("");
  const [language, setLanguage] = useState(defaultLanguage);
  const [inlineError, setInlineError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const detectedUrlType = detectClientSourceType(urlInput);

  function validateAndPickFile(file: File | undefined) {
    setInlineError(null);
    if (!file) return;
    const dotIdx = file.name.lastIndexOf(".");
    const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      const msg = `Unsupported file "${file.name}". Allowed formats: ${ALLOWED_EXTENSIONS.join(", ")}.`;
      setInlineError(msg);
      onNotifyError(msg);
      return;
    }
    if (file.size <= 0) {
      const msg = "Selected file is empty (0 bytes).";
      setInlineError(msg);
      onNotifyError(msg);
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      const msg = `File "${file.name}" (${formatBytes(file.size)}) exceeds the 500 MB upload limit.`;
      setInlineError(msg);
      onNotifyError(msg);
      return;
    }
    setSelectedFile(file);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setInlineError(null);

    const trimmedUrl = urlInput.trim();
    if (selectedFile && trimmedUrl) {
      setInlineError(
        "Please submit either a local file OR a lecture/document URL — remove the file or clear the URL field to continue."
      );
      return;
    }

    if (!selectedFile && !trimmedUrl) {
      setInlineError(
        "Please drop/choose a lecture file OR paste a Google Drive, webpage, document, or video URL."
      );
      return;
    }

    if (trimmedUrl) {
      if (!/^https?:\/\//i.test(trimmedUrl)) {
        setInlineError("URL must start with http:// or https://.");
        return;
      }
      if (!detectedUrlType) {
        setInlineError("Please enter a valid http:// or https:// URL.");
        return;
      }
      await onIngestUrl(trimmedUrl, titleInput, language);
      return;
    }

    if (selectedFile) {
      await onUploadFile(selectedFile, titleInput, language);
    }
  }

  const currentStageIndex = activeJob
    ? PIPELINE_STEPS.findIndex((s) => s.key === activeJob.status)
    : -1;

  return (
    <section className="mx-auto max-w-3xl py-6 sm:py-10">
      {/* Crisp 1-line intro + 3 subtle feature badges */}
      <div className="text-center mb-8 space-y-4">
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
          Turn lectures into{" "}
          <span className="bg-gradient-to-r from-indigo-500 to-violet-500 bg-clip-text text-transparent">
            exam-ready clarity
          </span>
        </h1>
        <p className="text-sm sm:text-base text-slate-600 dark:text-slate-400 max-w-2xl mx-auto">
          Transform long lecture recordings and videos into structured study notes, exam prep, and timestamp-cited Q&amp;A in minutes.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/80 text-slate-700 dark:text-slate-300 shadow-sm">
            <Sparkles className="h-3.5 w-3.5 text-indigo-500" />
            AI Summaries &amp; Notes
          </span>
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/80 text-slate-700 dark:text-slate-300 shadow-sm">
            <BookOpen className="h-3.5 w-3.5 text-violet-500" />
            2M/5M/10M Exam Prep
          </span>
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/80 text-slate-700 dark:text-slate-300 shadow-sm">
            <MessageSquareText className="h-3.5 w-3.5 text-emerald-500" />
            RAG Doubt Chat
          </span>
        </div>
        {!isAuthenticated && onOpenAuth && (
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Want private lecture storage &amp; saved preferences?{" "}
            <button
              type="button"
              onClick={onOpenAuth}
              className="font-semibold text-indigo-600 dark:text-indigo-400 hover:underline"
            >
              Sign in or create an account
            </button>
          </p>
        )}
      </div>

      {/* Main Hero Upload Card */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-xl shadow-slate-200/40 dark:shadow-black/30 p-5 sm:p-7">
        <form onSubmit={handleSubmit} className="space-y-5">
          <div>
            <input
              ref={fileInputRef}
              type="file"
              accept={ALLOWED_EXTENSIONS.join(",")}
              className="hidden"
              onChange={(e) => validateAndPickFile(e.target.files?.[0])}
            />
            <div
              role="button"
              tabIndex={0}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                validateAndPickFile(e.dataTransfer.files?.[0]);
              }}
              className={`rounded-2xl border-2 border-dashed px-6 py-9 text-center cursor-pointer transition-all ${
                dragActive
                  ? "border-indigo-500 bg-indigo-500/5 dark:bg-indigo-500/10"
                  : "border-slate-300 dark:border-slate-700 hover:border-indigo-400 dark:hover:border-indigo-500/70 bg-slate-50/70 dark:bg-slate-950/60"
              }`}
            >
              {selectedFile ? (
                <div className="flex flex-col items-center gap-2">
                  <div className="h-11 w-11 rounded-xl bg-indigo-500/10 text-indigo-500 flex items-center justify-center">
                    <FileCheck2 className="h-6 w-6" />
                  </div>
                  <p className="text-sm font-semibold text-slate-900 dark:text-slate-100 break-all">
                    {selectedFile.name}
                  </p>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    {formatBytes(selectedFile.size)} · Ready to process
                  </p>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setSelectedFile(null);
                      if (fileInputRef.current) fileInputRef.current.value = "";
                    }}
                    className="mt-1 inline-flex items-center gap-1 text-xs font-medium text-rose-500 hover:text-rose-400"
                  >
                    <X className="h-3.5 w-3.5" /> Remove file
                  </button>
                </div>
              ) : (
                <div className="flex flex-col items-center gap-2.5">
                  <div className="h-12 w-12 rounded-2xl bg-indigo-500/10 border border-indigo-500/20 text-indigo-500 flex items-center justify-center">
                    <FileAudio className="h-6 w-6" />
                  </div>
                  <div>
                    <p className="text-sm font-medium text-slate-800 dark:text-slate-200">
                      Drag and drop your lecture recording, or{" "}
                      <span className="text-indigo-600 dark:text-indigo-400 font-semibold">
                        browse files
                      </span>
                    </p>
                    <p className="text-xs text-slate-500 dark:text-slate-400 mt-1.5">
                      Supported formats:{" "}
                      <span className="font-mono text-slate-700 dark:text-slate-300">
                        .mp3, .wav, .m4a, .mp4, .mkv, .webm
                      </span>{" "}
                      · Max file size:{" "}
                      <span className="font-semibold text-slate-700 dark:text-slate-300">
                        500 MB
                      </span>
                    </p>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Optional Lecture or Document URL Input */}
          <div className="relative flex items-center py-0.5">
            <div className="flex-grow border-t border-slate-200 dark:border-slate-800" />
            <span className="mx-3 shrink-0 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              or paste a link
            </span>
            <div className="flex-grow border-t border-slate-200 dark:border-slate-800" />
          </div>

          <div>
            <div className="flex items-center justify-between gap-2 mb-1.5">
              <label
                htmlFor="lecture-url-input"
                className="block text-xs font-medium text-slate-600 dark:text-slate-300"
              >
                Lecture or Document URL{" "}
                <span className="text-slate-400 font-normal">(optional)</span>
              </label>
              {detectedUrlType && (() => {
                const { label, Icon } = SOURCE_TYPE_META[detectedUrlType];
                return (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-indigo-500/10 text-indigo-600 dark:text-indigo-300 border border-indigo-500/20">
                    <Icon className="h-3 w-3" />
                    {label}
                  </span>
                );
              })()}
            </div>
            <div className="relative">
              <Link2 className="h-4 w-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                id="lecture-url-input"
                type="url"
                value={urlInput}
                onChange={(e) => {
                  setInlineError(null);
                  setUrlInput(e.target.value);
                }}
                placeholder="https://drive.google.com/..., https://youtu.be/..., or article / PDF link"
                className="w-full pl-10 pr-9 py-2.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm text-slate-900 dark:text-slate-100 placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
              />
              {urlInput && (
                <button
                  type="button"
                  onClick={() => {
                    setUrlInput("");
                    setInlineError(null);
                  }}
                  aria-label="Clear URL"
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 rounded-md text-slate-400 hover:text-slate-600 dark:hover:text-slate-200"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1.5">
              Supports public Google Drive files/Docs/Slides/Sheets, webpages/articles, PDF/DOCX/TXT/MD links, and YouTube/video URLs.
            </p>
          </div>

          {/* Optional Metadata Row */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
                Lecture Title{" "}
                <span className="text-slate-400 font-normal">(optional)</span>
              </label>
              <input
                type="text"
                value={titleInput}
                onChange={(e) => setTitleInput(e.target.value)}
                placeholder="e.g., Operating Systems - Lecture 4"
                className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm text-slate-900 dark:text-slate-100 placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
                Spoken Language
              </label>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
              >
                {LANGUAGE_OPTIONS.map((opt) => (
                  <option key={opt.label} value={opt.value}>
                    {opt.value ? `${opt.label} (${opt.value})` : opt.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {inlineError && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs sm:text-sm text-rose-600 dark:text-rose-300">
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
              <span>{inlineError}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={
              isSubmitting ||
              (activeJob !== null &&
                activeJob.status !== "ready" &&
                activeJob.status !== "failed")
            }
            className="w-full py-3 px-5 rounded-xl font-semibold text-sm bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white shadow-md shadow-indigo-600/20 flex items-center justify-center gap-2 transition-all"
          >
            {isSubmitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                {uploadProgress !== null
                  ? `Uploading File (${uploadProgress}%)...`
                  : urlInput.trim()
                  ? "Submitting Link..."
                  : "Starting Processing..."}
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4" />
                {urlInput.trim() && !selectedFile
                  ? "Import URL & Generate Study Pack"
                  : "Upload & Generate Study Pack"}
              </>
            )}
          </button>

          {isSubmitting && uploadProgress !== null && (
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs text-slate-500 dark:text-slate-400">
                <span>Transferring media to backend...</span>
                <span className="font-mono">{uploadProgress}%</span>
              </div>
              <div className="h-1.5 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                <div
                  className="h-full rounded-full bg-indigo-500 transition-all duration-200"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          )}
        </form>

        {/* Live Animated Processing Stepper */}
        {activeJob && (
          <div className="mt-7 pt-6 border-t border-slate-200 dark:border-slate-800 space-y-4">
            <div className="flex items-center justify-between text-xs sm:text-sm">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-slate-800 dark:text-slate-200">
                  Processing Pipeline
                </span>
                {activeSourceType && (() => {
                  const { label, Icon } = SOURCE_TYPE_META[activeSourceType];
                  return (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-indigo-500/10 text-indigo-600 dark:text-indigo-300 border border-indigo-500/20">
                      <Icon className="h-3 w-3" />
                      {label}
                    </span>
                  );
                })()}
              </div>
              <span className="font-mono text-xs text-indigo-600 dark:text-indigo-400">
                {activeJob.progress}%
              </span>
            </div>

            {/* Progress bar */}
            <div className="h-2 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-500 ${
                  activeJob.status === "failed"
                    ? "bg-rose-500"
                    : activeJob.status === "ready"
                    ? "bg-emerald-500"
                    : "bg-gradient-to-r from-indigo-500 to-violet-500"
                }`}
                style={{ width: `${Math.max(4, activeJob.progress)}%` }}
              />
            </div>

            {/* 6-Stage Stepper */}
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-2">
              {PIPELINE_STEPS.map((step, idx) => {
                const isDone =
                  activeJob.status === "ready" ||
                  (currentStageIndex > idx && activeJob.status !== "failed");
                const isCurrent =
                  activeJob.status === step.key &&
                  activeJob.status !== "ready" &&
                  activeJob.status !== "failed";

                return (
                  <div
                    key={step.key}
                    className={`rounded-xl border px-2.5 py-2 flex items-center gap-2 text-xs transition-all ${
                      isDone
                        ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                        : isCurrent
                        ? "border-indigo-500/40 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300 ring-1 ring-indigo-500/20"
                        : "border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-950/50 text-slate-400"
                    }`}
                  >
                    {isDone ? (
                      <Check className="h-3.5 w-3.5 shrink-0" />
                    ) : isCurrent ? (
                      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
                    ) : (
                      <span className="h-2 w-2 rounded-full bg-current opacity-40 shrink-0" />
                    )}
                    <span className="truncate font-medium">{step.label}</span>
                  </div>
                );
              })}
            </div>

            {activeJob.status === "failed" && (() => {
              const errMsg = activeJob.error_message ?? "";
              const isDrmError = /\b(drm|widevine|fairplay)\b/i.test(errMsg);
              const suggestLocalUpload =
                isDrmError ||
                /\b(403|forbidden|private|sign-in|sign in)\b/i.test(errMsg);

              function switchToLocalUpload() {
                setUrlInput("");
                setInlineError(null);
                onSwitchToFileUpload?.();
                fileInputRef.current?.click();
              }

              return (
                <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="flex items-start gap-2.5 text-rose-700 dark:text-rose-300">
                    <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                    <div className="text-xs sm:text-sm">
                      <p className="font-semibold">
                        {isDrmError
                          ? "DRM-protected stream cannot be imported"
                          : "Processing failed"}
                      </p>
                      <p className="opacity-90 mt-0.5">
                        {friendlyErrorMessage(activeJob.error_message)}
                      </p>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    {suggestLocalUpload && (
                      <button
                        type="button"
                        onClick={switchToLocalUpload}
                        className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition-colors"
                      >
                        <FileAudio className="h-3.5 w-3.5" />
                        Upload Local File Instead
                      </button>
                    )}
                    {canRetry && !isDrmError && (
                      <button
                        type="button"
                        onClick={onRetry}
                        className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white transition-colors"
                      >
                        <RefreshCw className="h-3.5 w-3.5" />
                        Retry
                      </button>
                    )}
                  </div>
                </div>
              );
            })()}
          </div>
        )}
      </div>
    </section>
  );
}
