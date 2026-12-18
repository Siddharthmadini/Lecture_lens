import type {
  AuthResponse,
  CompletedTopic,
  CompletedTopicsResponse,
  DashboardAnalyticsResponse,
  DoubtAnswer,
  HealthResponse,
  JobStatus,
  LectureDetailResponse,
  LecturePack,
  LectureRecord,
  QuizSubmitResponse,
  StudyTodo,
  TranscriptResult,
  TranscriptSegment,
  UploadAcceptedResponse,
  UserProfile,
} from "../types/lecture";

const rawApiUrl =
  (import.meta.env.VITE_API_URL as string | undefined)?.trim() || "";
const normalizedApiUrl = rawApiUrl
  ? (
      /^https?:\/\//i.test(rawApiUrl) ? rawApiUrl : `https://${rawApiUrl}`
    ).replace(/\/+$/, "")
  : "";

export const API_BASE_URL =
  normalizedApiUrl || (import.meta.env.DEV ? "http://127.0.0.1:8000" : "");

function getApiBaseUrl(): string {
  if (!API_BASE_URL) {
    throw new Error(
      "VITE_API_URL is not configured for this production build. Set VITE_API_URL to your Render backend URL and redeploy."
    );
  }
  return API_BASE_URL;
}

const TOKEN_STORAGE_KEY = "lecturelens_access_token";

export function getAuthToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setAuthToken(token: string | null): void {
  try {
    if (token) {
      localStorage.setItem(TOKEN_STORAGE_KEY, token);
    } else {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

function buildAuthHeaders(extra?: HeadersInit, includeAuth = true): Headers {
  const headers = new Headers(extra);
  if (includeAuth) {
    const token = getAuthToken();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
  }
  return headers;
}

export function formatApiError(
  err: unknown,
  fallback = "Request failed. Please try again."
): string {
  if (err === null || err === undefined) {
    return fallback;
  }
  if (typeof err === "string") {
    const trimmed = err.trim();
    if (!trimmed || trimmed === "[object Object]") {
      return fallback;
    }
    return trimmed;
  }
  if (err instanceof Error) {
    return formatApiError(err.message, fallback);
  }
  if (Array.isArray(err)) {
    const parts = err
      .map((item) => {
        if (item && typeof item === "object") {
          const rec = item as Record<string, unknown>;
          const msg =
            typeof rec.msg === "string"
              ? rec.msg.trim()
              : formatApiError(rec.detail ?? rec.message ?? rec.error, "");
          if (msg) {
            const loc = Array.isArray(rec.loc)
              ? rec.loc
                  .filter((p) => p !== "body")
                  .map((p) => String(p))
                  .join(".")
              : "";
            return loc ? `${loc}: ${msg}` : msg;
          }
        }
        return formatApiError(item, "");
      })
      .filter((s) => Boolean(s));
    return parts.length > 0 ? parts.join("; ") : fallback;
  }
  if (typeof err === "object") {
    const rec = err as Record<string, unknown>;
    const candidate =
      rec.detail ?? rec.message ?? rec.msg ?? rec.error ?? rec.error_message;
    if (candidate !== undefined) {
      return formatApiError(candidate, fallback);
    }
    try {
      const json = JSON.stringify(rec);
      if (json && json !== "{}") {
        return json;
      }
    } catch {
      // ignore circular structures
    }
    return fallback;
  }
  if (typeof err === "number" || typeof err === "boolean") {
    return String(err);
  }
  return fallback;
}

async function parseErrorMessage(response: Response): Promise<string> {
  const fallback = `Request failed (${response.status} ${response.statusText})`;
  try {
    const text = await response.text();
    if (!text) return fallback;
    try {
      const data = JSON.parse(text) as unknown;
      return formatApiError(data, fallback);
    } catch {
      return formatApiError(text, fallback);
    }
  } catch {
    return fallback;
  }
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
  options?: { skipAuth?: boolean }
): Promise<T> {
  const headers = buildAuthHeaders(init?.headers, !options?.skipAuth);
  if (typeof init?.body === "string" && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`${getApiBaseUrl()}${path}`, {
    ...init,
    headers,
  });
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as T;
}

export function checkHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

// ---------------------------------------------------------------------------
// Auth & Profile API
// ---------------------------------------------------------------------------

export async function registerAccount(
  name: string,
  email: string,
  password: string
): Promise<AuthResponse> {
  setAuthToken(null);
  const res = await requestJson<AuthResponse>(
    "/auth/register",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, email, password }),
    },
    { skipAuth: true }
  );
  setAuthToken(res.access_token);
  return res;
}

export async function loginAccount(
  email: string,
  password: string
): Promise<AuthResponse> {
  setAuthToken(null);
  const res = await requestJson<AuthResponse>(
    "/auth/login",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    },
    { skipAuth: true }
  );
  setAuthToken(res.access_token);
  return res;
}

export async function logoutAccount(): Promise<void> {
  const token = getAuthToken();
  try {
    if (token) {
      await requestJson<{ status: string }>("/auth/logout", { method: "POST" });
    }
  } catch {
    // always clear local token even if session already expired
  } finally {
    setAuthToken(null);
  }
}

export async function getProfile(): Promise<UserProfile> {
  const data = await requestJson<{ user: UserProfile }>("/auth/me");
  return data.user;
}

export async function updateProfile(payload: {
  name?: string;
  default_language?: string;
  theme?: "dark" | "light";
}): Promise<UserProfile> {
  const data = await requestJson<{ user: UserProfile }>("/auth/me", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return data.user;
}

// ---------------------------------------------------------------------------
// Lectures & Study Workspace API
// ---------------------------------------------------------------------------

export async function listLectures(): Promise<LectureRecord[]> {
  const data = await requestJson<{ lectures: LectureRecord[] }>("/lectures");
  return data.lectures;
}

export function uploadLectureFile(
  file: File,
  title?: string,
  language?: string,
  onUploadProgress?: (percent: number) => void
): Promise<UploadAcceptedResponse> {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    formData.append("file", file);
    if (title && title.trim()) {
      formData.append("title", title.trim());
    }
    if (language && language.trim()) {
      formData.append("language", language.trim());
    }

    let apiBase: string;
    try {
      apiBase = getApiBaseUrl();
    } catch (err) {
      reject(err);
      return;
    }

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${apiBase}/lectures/upload`, true);
    const token = getAuthToken();
    if (token) {
      xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onUploadProgress) {
        const pct = Math.min(100, Math.round((event.loaded / event.total) * 100));
        onUploadProgress(pct);
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as UploadAcceptedResponse);
        } catch {
          reject(new Error("Invalid server response after upload."));
        }
      } else {
        try {
          const parsed = JSON.parse(xhr.responseText) as unknown;
          reject(new Error(formatApiError(parsed, `Upload failed (${xhr.status})`)));
        } catch {
          reject(new Error(`Upload failed (${xhr.status})`));
        }
      }
    };

    xhr.onerror = () => {
      reject(new Error("Network error while uploading file. Check backend connection."));
    };

    xhr.send(formData);
  });
}

export function ingestLectureUrl(
  url: string,
  title?: string,
  language?: string
): Promise<UploadAcceptedResponse> {
  return requestJson<UploadAcceptedResponse>("/lectures/ingest-url", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url: url.trim(),
      title: title?.trim() || null,
      language: language?.trim() || null,
    }),
  });
}

export function getLectureStatus(lectureId: string): Promise<JobStatus> {
  return requestJson<JobStatus>(`/lectures/${lectureId}/status`);
}

export function getLectureDetail(lectureId: string): Promise<LectureDetailResponse> {
  return requestJson<LectureDetailResponse>(`/lectures/${lectureId}`);
}

export async function updateTranscript(
  lectureId: string,
  payload: { segments?: TranscriptSegment[]; full_text?: string }
): Promise<TranscriptResult> {
  const data = await requestJson<{ transcript: TranscriptResult }>(
    `/lectures/${lectureId}/transcript`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  return data.transcript;
}

export async function updateOutputs(
  lectureId: string,
  payload: {
    title?: string;
    short_summary?: string;
    detailed_summary?: string;
    structured_notes_markdown?: string;
  }
): Promise<{ lecture: LectureRecord; pack: LecturePack }> {
  return requestJson<{ lecture: LectureRecord; pack: LecturePack }>(
    `/lectures/${lectureId}/outputs`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function deleteLecture(lectureId: string): Promise<{ status: string }> {
  return requestJson<{ status: string }>(`/lectures/${lectureId}`, {
    method: "DELETE",
  });
}

export function askDoubt(
  lectureId: string,
  question: string,
  topK = 4
): Promise<DoubtAnswer> {
  return requestJson<DoubtAnswer>(`/lectures/${lectureId}/doubt`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, top_k: topK }),
  });
}

export function submitQuiz(
  lectureId: string,
  answers: number[]
): Promise<QuizSubmitResponse> {
  return requestJson<QuizSubmitResponse>(`/lectures/${lectureId}/quiz/submit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ answers }),
  });
}

export async function downloadExport(
  lectureId: string,
  format: "pdf" | "txt" | "audio"
): Promise<{ blob: Blob; filename: string }> {
  const response = await fetch(
    `${getApiBaseUrl()}/lectures/${lectureId}/export/${format}`,
    {
      headers: buildAuthHeaders(),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const disposition = response.headers.get("Content-Disposition") || "";
  const match = disposition.match(/filename="([^"]+)"/);
  const ext = format === "audio" ? "mp3" : format;
  const filename = match?.[1] || `lecture_${lectureId.slice(0, 8)}.${ext}`;
  const blob = await response.blob();
  return { blob, filename };
}

// ---------------------------------------------------------------------------
// Dashboard Study Widgets (Quiz Analytics, Completed Topics, Study To-Dos)
// ---------------------------------------------------------------------------

export function getDashboardAnalytics(
  lectureId?: string
): Promise<DashboardAnalyticsResponse> {
  const qs = lectureId
    ? `?lecture_id=${encodeURIComponent(lectureId)}`
    : "";
  return requestJson<DashboardAnalyticsResponse>(`/dashboard/analytics${qs}`);
}

export function listCompletedTopics(): Promise<CompletedTopicsResponse> {
  return requestJson<CompletedTopicsResponse>("/dashboard/topics");
}

export async function createCompletedTopic(
  title: string,
  completed = false,
  lectureId?: string
): Promise<CompletedTopic> {
  const data = await requestJson<{ topic: CompletedTopic }>("/dashboard/topics", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title,
      completed,
      lecture_id: lectureId || null,
    }),
  });
  return data.topic;
}

export async function updateCompletedTopic(
  topicId: string,
  payload: { title?: string; completed?: boolean }
): Promise<CompletedTopic> {
  const data = await requestJson<{ topic: CompletedTopic }>(
    `/dashboard/topics/${topicId}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  return data.topic;
}

export function deleteCompletedTopic(
  topicId: string
): Promise<{ status: string; id: string }> {
  return requestJson<{ status: string; id: string }>(
    `/dashboard/topics/${topicId}`,
    { method: "DELETE" }
  );
}

export async function listStudyTodos(): Promise<StudyTodo[]> {
  const data = await requestJson<{ todos: StudyTodo[] }>("/dashboard/todos");
  return data.todos;
}

export async function createStudyTodo(
  title: string,
  note = "",
  completed = false
): Promise<StudyTodo> {
  const data = await requestJson<{ todo: StudyTodo }>("/dashboard/todos", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, note, completed }),
  });
  return data.todo;
}

export async function updateStudyTodo(
  todoId: string,
  payload: { title?: string; note?: string; completed?: boolean }
): Promise<StudyTodo> {
  const data = await requestJson<{ todo: StudyTodo }>(
    `/dashboard/todos/${todoId}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  return data.todo;
}

export function deleteStudyTodo(
  todoId: string
): Promise<{ status: string; id: string }> {
  return requestJson<{ status: string; id: string }>(
    `/dashboard/todos/${todoId}`,
    { method: "DELETE" }
  );
}
