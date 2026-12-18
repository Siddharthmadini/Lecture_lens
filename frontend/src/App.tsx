import { useCallback, useEffect, useRef, useState } from "react";
import {
  checkHealth,
  deleteLecture,
  formatApiError,
  getAuthToken,
  getLectureDetail,
  getLectureStatus,
  getProfile,
  listLectures,
  logoutAccount,
  setAuthToken,
  updateProfile,
  uploadLectureFile,
  ingestLectureUrl,
} from "./api/client";
import { AuthView } from "./components/AuthView";
import { DashboardView } from "./components/DashboardView";
import { LectureWorkspace } from "./components/LectureWorkspace";
import { Navbar, type AppView } from "./components/Navbar";
import { ProfileView } from "./components/ProfileView";
import { ToastContainer, type ToastItem } from "./components/Toast";
import { UploadHero } from "./components/UploadHero";
import type {
  JobStatus,
  LectureDetailResponse,
  LectureRecord,
  UrlSourceType,
  UserProfile,
  WorkspaceTab,
} from "./types/lecture";

type RetryPayload =
  | {
      kind: "file";
      file: File;
      title: string;
      language: string;
    }
  | {
      kind: "url";
      url: string;
      title: string;
      language: string;
    };

export function App() {
  const [isDark, setIsDark] = useState(true);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [user, setUser] = useState<UserProfile | null>(null);
  const [authInitialized, setAuthInitialized] = useState(false);
  const [activeView, setActiveView] = useState<AppView>("auth");
  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>("summary");
  const [uploadSessionKey, setUploadSessionKey] = useState(0);

  const [lectures, setLectures] = useState<LectureRecord[]>([]);
  const [activeLectureId, setActiveLectureId] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [lectureDetail, setLectureDetail] =
    useState<LectureDetailResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [activeSourceType, setActiveSourceType] = useState<UrlSourceType | null>(null);
  const [retryPayload, setRetryPayload] = useState<RetryPayload | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  // Monotonically incremented on sign-in / sign-out so stale async callbacks never overwrite state
  const sessionEpochRef = useRef(0);
  const terminalNotifiedLectureRef = useRef<string | null>(null);

  const notify = useCallback(
    (
      type: ToastItem["type"],
      message: unknown,
      options?: { replace?: boolean }
    ) => {
      const safeMessage = formatApiError(
        message,
        type === "error"
          ? "Something went wrong. Please try again."
          : "Notification"
      );
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      let added = false;
      setToasts((prev) => {
        if (options?.replace) {
          added = true;
          return [{ id, type, message: safeMessage }];
        }
        if (prev.some((t) => t.type === type && t.message === safeMessage)) {
          return prev;
        }
        added = true;
        return [...prev.slice(-3), { id, type, message: safeMessage }];
      });
      if (added) {
        setTimeout(() => {
          setToasts((prev) => prev.filter((t) => t.id !== id));
        }, 4500);
      }
    },
    []
  );

  // Sync dark mode class on <html>
  useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [isDark]);

  const resetLectureWorkspaceState = useCallback(() => {
    setActiveLectureId(null);
    setActiveJob(null);
    setLectureDetail(null);
    setLoadingDetail(false);
    setIsSubmitting(false);
    setUploadProgress(null);
    setActiveSourceType(null);
    setRetryPayload(null);
    setWorkspaceTab("summary");
    setUploadSessionKey((k) => k + 1);
    terminalNotifiedLectureRef.current = null;
  }, []);

  const refreshHistory = useCallback(async () => {
    const epoch = sessionEpochRef.current;
    try {
      const rows = await listLectures();
      if (sessionEpochRef.current === epoch) {
        setLectures(rows);
      }
    } catch {
      if (sessionEpochRef.current === epoch) {
        setLectures([]);
      }
    }
  }, []);

  // Restore session + check backend health on mount
  useEffect(() => {
    let cancelled = false;

    async function initApp() {
      const epoch = sessionEpochRef.current;
      try {
        await checkHealth();
        if (cancelled || sessionEpochRef.current !== epoch) return;
        setBackendOnline(true);

        if (getAuthToken()) {
          try {
            const profile = await getProfile();
            if (!cancelled && sessionEpochRef.current === epoch) {
              setUser(profile);
              setIsDark(profile.theme !== "light");
              setActiveView("dashboard");
              await refreshHistory();
            }
          } catch {
            setAuthToken(null);
            if (!cancelled && sessionEpochRef.current === epoch) {
              setUser(null);
              setLectures([]);
              setActiveView("auth");
            }
          }
        } else if (!cancelled && sessionEpochRef.current === epoch) {
          setUser(null);
          setLectures([]);
          setActiveView("auth");
        }
      } catch {
        if (!cancelled) setBackendOnline(false);
      } finally {
        if (!cancelled) setAuthInitialized(true);
      }
    }

    initApp();
    const timer = setInterval(async () => {
      try {
        await checkHealth();
        if (!cancelled) setBackendOnline(true);
      } catch {
        if (!cancelled) setBackendOnline(false);
      }
    }, 15000);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [refreshHistory]);

  const loadReadyLecture = useCallback(
    async (lectureId: string, targetTab: WorkspaceTab = "summary") => {
      const epoch = sessionEpochRef.current;
      setLoadingDetail(true);
      try {
        const detail = await getLectureDetail(lectureId);
        if (sessionEpochRef.current !== epoch) return;
        setLectureDetail(detail);
        setWorkspaceTab(targetTab);
        setActiveView("workspace");
      } catch (err) {
        if (sessionEpochRef.current === epoch) {
          notify("error", formatApiError(err, "Failed to load lecture."));
        }
      } finally {
        if (sessionEpochRef.current === epoch) {
          setLoadingDetail(false);
        }
      }
    },
    [notify]
  );

  // Poll job status when an active lecture is processing
  const isJobPolling =
    Boolean(activeLectureId) &&
    activeJob !== null &&
    activeJob.status !== "ready" &&
    activeJob.status !== "failed";

  useEffect(() => {
    if (!activeLectureId || !isJobPolling) {
      return;
    }

    const epoch = sessionEpochRef.current;
    let cancelled = false;
    let inFlight = false;
    const poll = setInterval(async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const status = await getLectureStatus(activeLectureId);
        if (cancelled || sessionEpochRef.current !== epoch) return;
        setActiveJob(status);

        if (status.status === "ready") {
          clearInterval(poll);
          if (terminalNotifiedLectureRef.current !== activeLectureId) {
            terminalNotifiedLectureRef.current = activeLectureId;
            notify("success", "Lecture ready! Study pack generated.", {
              replace: true,
            });
          }
          await refreshHistory();
          await loadReadyLecture(activeLectureId, "summary");
        } else if (status.status === "failed") {
          clearInterval(poll);
          if (terminalNotifiedLectureRef.current !== activeLectureId) {
            terminalNotifiedLectureRef.current = activeLectureId;
            notify(
              "error",
              formatApiError(
                status.error_message,
                "Lecture processing failed."
              ),
              { replace: true }
            );
          }
          refreshHistory();
        }
      } catch {
        // retry on next tick
      } finally {
        inFlight = false;
      }
    }, 1200);

    return () => {
      cancelled = true;
      clearInterval(poll);
    };
  }, [activeLectureId, isJobPolling, loadReadyLecture, notify, refreshHistory]);

  async function handleUploadFile(file: File, title: string, language: string) {
    const epoch = sessionEpochRef.current;
    terminalNotifiedLectureRef.current = null;
    setToasts([]);
    setIsSubmitting(true);
    setUploadProgress(0);
    setActiveSourceType(null);
    setRetryPayload({ kind: "file", file, title, language });
    setLectureDetail(null);
    try {
      const accepted = await uploadLectureFile(
        file,
        title,
        language,
        (pct) => {
          if (sessionEpochRef.current === epoch) {
            setUploadProgress(pct);
          }
        }
      );
      if (sessionEpochRef.current !== epoch) return;
      setActiveLectureId(accepted.lecture_id);
      setActiveJob({
        lecture_id: accepted.lecture_id,
        status: accepted.status,
        progress: accepted.progress,
        error_message: null,
      });
      notify("info", `Uploaded "${accepted.title}". Processing started...`, {
        replace: true,
      });
      refreshHistory();
    } catch (err) {
      if (sessionEpochRef.current === epoch) {
        notify("error", formatApiError(err, "File upload failed."), {
          replace: true,
        });
      }
    } finally {
      if (sessionEpochRef.current === epoch) {
        setIsSubmitting(false);
        setUploadProgress(null);
      }
    }
  }

  async function handleRetry() {
    if (!retryPayload) return;
    setToasts([]);
    if (retryPayload.kind === "url") {
      await handleIngestUrl(
        retryPayload.url,
        retryPayload.title,
        retryPayload.language
      );
      return;
    }
    await handleUploadFile(
      retryPayload.file,
      retryPayload.title,
      retryPayload.language
    );
  }

  function handleSwitchToFileUpload() {
    setToasts([]);
    setActiveLectureId(null);
    setActiveJob(null);
    setActiveSourceType(null);
    setRetryPayload(null);
  }

  async function handleIngestUrl(url: string, title: string, language: string) {
    if (!user) {
      notify("error", "Please sign in or create an account before importing a URL.");
      setActiveView("auth");
      return;
    }
    const requestEpoch = sessionEpochRef.current;
    terminalNotifiedLectureRef.current = null;
    setToasts([]);
    setIsSubmitting(true);
    setUploadProgress(null);
    setActiveSourceType(null);
    setRetryPayload({ kind: "url", url, title, language });

    try {
      const accepted = await ingestLectureUrl(url, title, language);
      if (requestEpoch !== sessionEpochRef.current) return;
      const sourceType = accepted.source_type ?? null;
      setActiveSourceType(sourceType);
      setActiveLectureId(accepted.lecture_id);
      setActiveJob({
        lecture_id: accepted.lecture_id,
        status: accepted.status,
        progress: accepted.progress,
        error_message: null,
      });
      setLectureDetail(null);
      const sourceLabels: Record<UrlSourceType, string> = {
        google_drive: "Google Drive link accepted — downloading & extracting content.",
        youtube: "YouTube / Video link accepted — checking captions & processing.",
        document: "Document link accepted — extracting text & generating study pack.",
        media: "Direct media link accepted — downloading & transcribing.",
        webpage: "Webpage link accepted — extracting article text & generating study pack.",
      };
      notify(
        "info",
        sourceType
          ? sourceLabels[sourceType]
          : "URL accepted! Generating your study pack now.",
        { replace: true }
      );
      void refreshHistory();
    } catch (err) {
      if (requestEpoch !== sessionEpochRef.current) return;
      notify("error", formatApiError(err, "Failed to submit lecture URL."), {
        replace: true,
      });
    } finally {
      if (requestEpoch === sessionEpochRef.current) {
        setIsSubmitting(false);
      }
    }
  }

  function handleNewLecture() {
    resetLectureWorkspaceState();
    setActiveView("upload");
  }

  async function handleSelectLecture(
    lec: LectureRecord,
    tab: WorkspaceTab = "summary"
  ) {
    setActiveLectureId(lec.id);
    setLectureDetail(null);
    setActiveJob({
      lecture_id: lec.id,
      status: lec.status,
      progress: lec.progress,
      error_message: lec.error_message,
    });
    if (lec.status === "ready") {
      await loadReadyLecture(lec.id, tab);
    } else {
      setActiveView("upload");
    }
  }

  async function handleDeleteLecture(lectureId: string) {
    try {
      await deleteLecture(lectureId);
      if (activeLectureId === lectureId) {
        setActiveLectureId(null);
        setActiveJob(null);
        setLectureDetail(null);
      }
      await refreshHistory();
      notify("success", "Lecture deleted.");
    } catch (err) {
      notify("error", formatApiError(err, "Failed to delete lecture."));
    }
  }

  async function handleAuthenticated(initialProfile: UserProfile) {
    sessionEpochRef.current += 1;
    const epoch = sessionEpochRef.current;

    setToasts([]);
    resetLectureWorkspaceState();
    setLectures([]);

    let profile = initialProfile;
    try {
      profile = await getProfile();
    } catch {
      // fall back to auth response user if /auth/me probe fails transiently
    }
    if (sessionEpochRef.current !== epoch) return;

    setUser(profile);
    setIsDark(profile.theme !== "light");
    setActiveView("dashboard");
    await refreshHistory();
    if (sessionEpochRef.current === epoch) {
      notify("success", `Signed in as ${profile.name}`);
    }
  }

  async function handleLogout() {
    sessionEpochRef.current += 1;
    await logoutAccount();
    setToasts([]);
    setUser(null);
    setIsDark(true);
    setLectures([]);
    resetLectureWorkspaceState();
    setActiveView("auth");
    notify("info", "Signed out.");
  }

  async function handleToggleTheme() {
    const nextDark = !isDark;
    setIsDark(nextDark);
    if (user) {
      try {
        const updated = await updateProfile({
          theme: nextDark ? "dark" : "light",
        });
        setUser(updated);
      } catch {
        // non-fatal if offline
      }
    }
  }

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 transition-colors">
      <Navbar
        lectures={lectures}
        activeLectureId={activeLectureId}
        activeView={activeView}
        user={user}
        backendOnline={backendOnline}
        isDark={isDark}
        onToggleTheme={handleToggleTheme}
        onNewLecture={() => {
          if (!user) {
            setActiveView("auth");
            return;
          }
          handleNewLecture();
        }}
        onOpenDashboard={() => {
          if (!user) {
            setActiveView("auth");
            return;
          }
          refreshHistory();
          setActiveView("dashboard");
        }}
        onOpenAuth={() => setActiveView("auth")}
        onOpenProfile={() => {
          if (!user) {
            setActiveView("auth");
            return;
          }
          setActiveView("profile");
        }}
        onLogout={handleLogout}
        onSelectLecture={(lec) => {
          if (!user) {
            setActiveView("auth");
            return;
          }
          handleSelectLecture(lec, "summary");
        }}
      />

      <main className="flex-1 mx-auto w-full max-w-6xl px-4 sm:px-6 py-6">
        {!authInitialized || loadingDetail ? (
          <div className="space-y-4 animate-pulse">
            <div className="h-28 rounded-2xl bg-slate-200 dark:bg-slate-900" />
            <div className="h-10 w-2/3 rounded-xl bg-slate-200 dark:bg-slate-900" />
            <div className="h-72 rounded-2xl bg-slate-200 dark:bg-slate-900" />
          </div>
        ) : !user || activeView === "auth" ? (
          <AuthView
            key={`auth-${uploadSessionKey}`}
            onAuthenticated={handleAuthenticated}
          />
        ) : activeView === "profile" ? (
          <ProfileView
            key={user.id}
            user={user}
            onUpdated={(updated) => {
              setUser(updated);
              setIsDark(updated.theme !== "light");
            }}
            onLogout={handleLogout}
            onNotify={notify}
          />
        ) : activeView === "dashboard" ? (
          <DashboardView
            key={user?.id ?? "guest"}
            lectures={lectures}
            userId={user?.id ?? null}
            userName={user?.name}
            onNewLecture={handleNewLecture}
            onOpenLecture={handleSelectLecture}
            onDeleteLecture={handleDeleteLecture}
            onNotify={notify}
          />
        ) : activeView === "workspace" &&
          lectureDetail &&
          lectureDetail.lecture.status === "ready" ? (
          <LectureWorkspace
            detail={lectureDetail}
            initialTab={workspaceTab}
            onDetailUpdated={(updated) => {
              setLectureDetail(updated);
              refreshHistory();
            }}
            onNotify={notify}
          />
        ) : (
          <UploadHero
            key={`${user?.id ?? "guest"}-${uploadSessionKey}`}
            activeJob={activeJob}
            activeSourceType={activeSourceType}
            isSubmitting={isSubmitting}
            uploadProgress={uploadProgress}
            defaultLanguage={user?.default_language ?? ""}
            isAuthenticated={user !== null}
            onOpenAuth={() => setActiveView("auth")}
            onUploadFile={handleUploadFile}
            onIngestUrl={handleIngestUrl}
            onRetry={handleRetry}
            onSwitchToFileUpload={handleSwitchToFileUpload}
            canRetry={retryPayload !== null}
            onNotifyError={(msg) => notify("error", msg)}
          />
        )}
      </main>

      <footer className="border-t border-slate-200/70 dark:border-slate-800/70 py-4 px-4 text-center">
        <p className="text-[11px] sm:text-xs text-slate-500 dark:text-slate-400">
          AI-generated transcripts, notes, exam answers, and quiz explanations may contain errors — always review against your course materials.
        </p>
      </footer>

      <ToastContainer
        toasts={toasts}
        onDismiss={(id) =>
          setToasts((prev) => prev.filter((item) => item.id !== id))
        }
      />
    </div>
  );
}

export default App;
