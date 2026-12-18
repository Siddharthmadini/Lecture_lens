import type { JobStage } from "../types/lecture";

export function formatMmSs(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) {
    return "00:00";
  }
  const total = Math.max(0, Math.round(seconds));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(
    units.length - 1,
    Math.floor(Math.log(bytes) / Math.log(1024))
  );
  const value = bytes / 1024 ** idx;
  return `${value.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function statusBadgeLabel(stage: JobStage): "Ready" | "Failed" | "Processing" {
  if (stage === "ready") return "Ready";
  if (stage === "failed") return "Failed";
  return "Processing";
}

export function friendlyErrorMessage(raw: string | null | undefined): string {
  if (!raw) {
    return "Something went wrong while processing this lecture. Please try again.";
  }
  const lower = raw.toLowerCase();
  if (lower.includes("503 unavailable") || lower.includes("high demand") || lower.includes("rate limit reached")) {
    return "AI providers are temporarily busy (high demand / rate limit). Please wait ~20 seconds and click Retry.";
  }
  if (lower.includes("invalid_api_key") || lower.includes("invalid api key") || lower.includes("http 401")) {
    return `${raw} — Verify GROQ_API_KEY / GEMINI_API_KEY in your backend environment variables (no extra spaces or quotes).`;
  }
  if (lower.includes("groq_api_key") || lower.includes("gemini_api_key")) {
    return `${raw} — Check your API keys in the backend .env file.`;
  }
  if (lower.includes("max_upload_mb")) {
    return `${raw} Please upload a file under 500 MB.`;
  }
  if (lower.includes("drm")) {
    return raw;
  }
  if (lower.includes("corrupted") || lower.includes("audio stream")) {
    return `${raw} Try converting the file to MP3 or MP4.`;
  }
  return raw;
}
