import { useState } from "react";
import { Loader2, LogOut, Moon, Save, Sun, User } from "lucide-react";
import { updateProfile } from "../api/client";
import type { UserProfile } from "../types/lecture";

const LANGUAGE_OPTIONS = [
  { label: "Auto-detect", value: "" },
  { label: "English (en)", value: "en" },
  { label: "Hindi (hi)", value: "hi" },
  { label: "Telugu (te)", value: "te" },
  { label: "Tamil (ta)", value: "ta" },
  { label: "Kannada (kn)", value: "kn" },
  { label: "Malayalam (ml)", value: "ml" },
  { label: "Bengali (bn)", value: "bn" },
  { label: "Marathi (mr)", value: "mr" },
  { label: "Spanish (es)", value: "es" },
  { label: "French (fr)", value: "fr" },
  { label: "German (de)", value: "de" },
];

interface ProfileViewProps {
  user: UserProfile;
  onUpdated: (user: UserProfile) => void;
  onLogout: () => Promise<void>;
  onNotify: (type: "success" | "error" | "info", message: string) => void;
}

export function ProfileView({
  user,
  onUpdated,
  onLogout,
  onNotify,
}: ProfileViewProps) {
  const [name, setName] = useState(user.name);
  const [defaultLanguage, setDefaultLanguage] = useState(user.default_language || "");
  const [theme, setTheme] = useState<"dark" | "light">(user.theme || "dark");
  const [saving, setSaving] = useState(false);

  async function handleSave(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) {
      onNotify("error", "Display name cannot be empty.");
      return;
    }
    setSaving(true);
    try {
      const updated = await updateProfile({
        name: name.trim(),
        default_language: defaultLanguage,
        theme,
      });
      onUpdated(updated);
      onNotify("success", "Profile and preferences saved.");
    } catch (err) {
      onNotify(
        "error",
        err instanceof Error ? err.message : "Failed to save profile."
      );
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="mx-auto max-w-2xl py-4 space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
          Profile &amp; Settings
        </h1>
        <p className="text-xs sm:text-sm text-slate-500 dark:text-slate-400 mt-1">
          Manage your LectureLens account details and default study preferences.
        </p>
      </div>

      <form
        onSubmit={handleSave}
        className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 p-6 space-y-5 shadow-sm"
      >
        <div className="flex items-center gap-3 pb-4 border-b border-slate-100 dark:border-slate-800">
          <div className="h-11 w-11 rounded-2xl bg-indigo-500/10 text-indigo-500 flex items-center justify-center">
            <User className="h-5 w-5" />
          </div>
          <div>
            <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              {user.email}
            </p>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Member since {user.created_at.slice(0, 10)}
            </p>
          </div>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
            Display Name
          </label>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
            Default Spoken Language
          </label>
          <select
            value={defaultLanguage}
            onChange={(e) => setDefaultLanguage(e.target.value)}
            className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500/60"
          >
            {LANGUAGE_OPTIONS.map((opt) => (
              <option key={opt.label} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
          <p className="text-[11px] text-slate-400 mt-1">
            Pre-selected automatically whenever you upload a new lecture.
          </p>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-2">
            Appearance Theme
          </label>
          <div className="grid grid-cols-2 gap-3">
            <button
              type="button"
              onClick={() => setTheme("dark")}
              className={`flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl border text-sm font-medium transition-all ${
                theme === "dark"
                  ? "border-indigo-500 bg-indigo-500/10 text-indigo-600 dark:text-indigo-300"
                  : "border-slate-200 dark:border-slate-800 text-slate-500"
              }`}
            >
              <Moon className="h-4 w-4" /> Dark Mode
            </button>
            <button
              type="button"
              onClick={() => setTheme("light")}
              className={`flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl border text-sm font-medium transition-all ${
                theme === "light"
                  ? "border-indigo-500 bg-indigo-500/10 text-indigo-600 dark:text-indigo-300"
                  : "border-slate-200 dark:border-slate-800 text-slate-500"
              }`}
            >
              <Sun className="h-4 w-4" /> Light Mode
            </button>
          </div>
        </div>

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-2">
          <button
            type="button"
            onClick={onLogout}
            className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl text-xs sm:text-sm font-medium border border-rose-500/30 text-rose-600 dark:text-rose-400 hover:bg-rose-500/10 transition-colors"
          >
            <LogOut className="h-4 w-4" />
            Sign Out
          </button>

          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl text-xs sm:text-sm font-semibold bg-indigo-600 hover:bg-indigo-500 text-white shadow-sm disabled:opacity-50"
          >
            {saving ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Save className="h-4 w-4" />
            )}
            Save Preferences
          </button>
        </div>
      </form>
    </div>
  );
}
