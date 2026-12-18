import { useState, useRef, useEffect } from "react";
import {
  ChevronDown,
  GraduationCap,
  History,
  LayoutDashboard,
  LogIn,
  LogOut,
  Moon,
  Plus,
  Sun,
  User as UserIcon,
} from "lucide-react";
import type { LectureRecord, UserProfile } from "../types/lecture";
import { formatMmSs, statusBadgeLabel } from "../utils/format";

export type AppView = "upload" | "dashboard" | "workspace" | "auth" | "profile";

interface NavbarProps {
  lectures: LectureRecord[];
  activeLectureId: string | null;
  activeView: AppView;
  user: UserProfile | null;
  backendOnline: boolean | null;
  isDark: boolean;
  onToggleTheme: () => void;
  onNewLecture: () => void;
  onOpenDashboard: () => void;
  onOpenAuth: () => void;
  onOpenProfile: () => void;
  onLogout: () => void;
  onSelectLecture: (lecture: LectureRecord) => void;
}

export function Navbar({
  lectures,
  activeLectureId,
  activeView,
  user,
  backendOnline,
  isDark,
  onToggleTheme,
  onNewLecture,
  onOpenDashboard,
  onOpenAuth,
  onOpenProfile,
  onLogout,
  onSelectLecture,
}: NavbarProps) {
  const [historyOpen, setHistoryOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function handleOutsideClick(event: MouseEvent) {
      if (
        dropdownRef.current &&
        !dropdownRef.current.contains(event.target as Node)
      ) {
        setHistoryOpen(false);
      }
    }
    document.addEventListener("mousedown", handleOutsideClick);
    return () => document.removeEventListener("mousedown", handleOutsideClick);
  }, []);

  const activeLecture = lectures.find((l) => l.id === activeLectureId);

  return (
    <header className="sticky top-0 z-40 border-b border-slate-200/80 dark:border-slate-800/80 bg-white/80 dark:bg-slate-950/80 backdrop-blur-xl">
      <div className="mx-auto max-w-6xl px-4 sm:px-6 h-16 flex items-center justify-between gap-2 sm:gap-3">
        {/* Brand */}
        <button
          type="button"
          onClick={onNewLecture}
          className="flex items-center gap-2.5 group focus:outline-none shrink-0"
        >
          <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shadow-sm shadow-indigo-500/25 group-hover:scale-105 transition-transform">
            <GraduationCap className="h-5 w-5 text-white" />
          </div>
          <div className="text-left">
            <span className="font-semibold text-base tracking-tight text-slate-900 dark:text-slate-50">
              LectureLens
            </span>
            <span className="hidden lg:inline-block ml-2 text-[11px] font-medium px-2 py-0.5 rounded-full bg-indigo-500/10 text-indigo-600 dark:text-indigo-300 border border-indigo-500/20">
              Study AI
            </span>
          </div>
        </button>

        {/* Right Controls */}
        <div className="flex items-center gap-1.5 sm:gap-2.5">
          {/* Backend Health Dot */}
          <div
            className="hidden lg:flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border border-slate-200 dark:border-slate-800 bg-slate-100/70 dark:bg-slate-900/70 text-slate-600 dark:text-slate-300"
            title={
              backendOnline
                ? "FastAPI backend connected"
                : "FastAPI backend unreachable"
            }
          >
            <span
              className={`h-2 w-2 rounded-full ${
                backendOnline === true
                  ? "bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.7)]"
                  : backendOnline === false
                  ? "bg-rose-500"
                  : "bg-amber-400 animate-pulse"
              }`}
            />
            <span>
              {backendOnline === true
                ? "API Online"
                : backendOnline === false
                ? "API Offline"
                : "Checking..."}
            </span>
          </div>

          {/* Authenticated Navigation Controls */}
          {user && (
            <>
              <button
                type="button"
                onClick={onOpenDashboard}
                className={`flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-xl text-xs sm:text-sm font-medium border transition-colors ${
                  activeView === "dashboard"
                    ? "border-indigo-500 bg-indigo-500/10 text-indigo-600 dark:text-indigo-300"
                    : "border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200"
                }`}
                title="Dashboard & Lecture History"
              >
                <LayoutDashboard className="h-4 w-4 shrink-0" />
                <span className="hidden md:inline">Dashboard</span>
              </button>

              {/* Lecture History Dropdown */}
              <div className="relative" ref={dropdownRef}>
                <button
                  type="button"
                  onClick={() => setHistoryOpen((prev) => !prev)}
                  className="flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-xl text-xs sm:text-sm font-medium border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800/80 text-slate-700 dark:text-slate-200 transition-colors max-w-[140px] sm:max-w-[210px]"
                >
                  <History className="h-4 w-4 shrink-0 text-slate-400" />
                  <span className="truncate hidden sm:inline">
                    {activeLecture
                      ? activeLecture.title
                      : `History (${lectures.length})`}
                  </span>
                  <ChevronDown
                    className={`h-3.5 w-3.5 shrink-0 text-slate-400 transition-transform ${
                      historyOpen ? "rotate-180" : ""
                    }`}
                  />
                </button>

                {historyOpen && (
                  <div className="absolute right-0 mt-2 w-80 sm:w-96 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-2xl overflow-hidden z-50">
                    <div className="px-4 py-2.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
                      <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                        Recent Lectures
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          setHistoryOpen(false);
                          onOpenDashboard();
                        }}
                        className="text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:underline"
                      >
                        View all ({lectures.length})
                      </button>
                    </div>
                    <div className="max-h-80 overflow-y-auto divide-y divide-slate-100 dark:divide-slate-800/60">
                      {lectures.length === 0 ? (
                        <div className="p-6 text-center text-xs text-slate-500 dark:text-slate-400">
                          No lectures yet. Upload a lecture recording to begin.
                        </div>
                      ) : (
                        lectures.map((lec) => {
                          const badge = statusBadgeLabel(lec.status);
                          const badgeCls =
                            badge === "Ready"
                              ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/20"
                              : badge === "Failed"
                              ? "bg-rose-500/10 text-rose-600 dark:text-rose-400 border-rose-500/20"
                              : "bg-amber-500/10 text-amber-600 dark:text-amber-300 border-amber-500/20";

                          const isSelected = lec.id === activeLectureId;

                          return (
                            <button
                              key={lec.id}
                              type="button"
                              onClick={() => {
                                setHistoryOpen(false);
                                onSelectLecture(lec);
                              }}
                              className={`w-full text-left px-4 py-3 hover:bg-slate-50 dark:hover:bg-slate-800/70 transition-colors flex items-start justify-between gap-3 ${
                                isSelected ? "bg-indigo-500/5 dark:bg-indigo-500/10" : ""
                              }`}
                            >
                              <div className="min-w-0 flex-1">
                                <p className="text-sm font-medium text-slate-900 dark:text-slate-100 truncate">
                                  {lec.title}
                                </p>
                                <p className="text-xs text-slate-500 dark:text-slate-400 truncate mt-0.5">
                                  {lec.duration_seconds
                                    ? formatMmSs(lec.duration_seconds)
                                    : "Duration pending"}{" "}
                                  · {lec.original_filename}
                                </p>
                              </div>
                              <span
                                className={`shrink-0 text-[11px] font-medium px-2 py-0.5 rounded-full border ${badgeCls}`}
                              >
                                {badge}
                              </span>
                            </button>
                          );
                        })
                      )}
                    </div>
                  </div>
                )}
              </div>

              {/* + New Lecture */}
              <button
                type="button"
                onClick={onNewLecture}
                className="flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-xl text-xs sm:text-sm font-medium bg-indigo-600 hover:bg-indigo-500 text-white shadow-sm shadow-indigo-600/25 transition-colors"
              >
                <Plus className="h-4 w-4" />
                <span className="hidden sm:inline">New Lecture</span>
              </button>
            </>
          )}

          {/* Profile or Sign In */}
          {user ? (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={onOpenProfile}
                className={`flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-xl text-xs sm:text-sm font-medium border transition-colors ${
                  activeView === "profile"
                    ? "border-indigo-500 bg-indigo-500/10 text-indigo-600 dark:text-indigo-300"
                    : "border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200"
                }`}
                title={`Signed in as ${user.email}`}
              >
                <UserIcon className="h-4 w-4 shrink-0" />
                <span className="hidden md:inline max-w-[100px] truncate">
                  {user.name}
                </span>
              </button>
              <button
                type="button"
                onClick={onLogout}
                className="p-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-rose-500/10 hover:border-rose-500/40 text-slate-500 hover:text-rose-500 transition-colors"
                aria-label="Sign out"
                title="Sign out"
              >
                <LogOut className="h-4 w-4" />
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={onOpenAuth}
              className={`flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-xl text-xs sm:text-sm font-medium border transition-colors ${
                activeView === "auth"
                  ? "border-indigo-500 bg-indigo-500/10 text-indigo-600 dark:text-indigo-300"
                  : "border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200"
              }`}
            >
              <LogIn className="h-4 w-4 shrink-0" />
              <span className="hidden sm:inline">Sign In</span>
            </button>
          )}

          {/* Theme Toggle */}
          <button
            type="button"
            onClick={onToggleTheme}
            className="p-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 transition-colors"
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
            title={isDark ? "Switch to light mode" : "Switch to dark mode"}
          >
            {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </header>
  );
}
