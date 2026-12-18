export type JobStage =
  | "uploaded"
  | "extracting_audio"
  | "transcribing"
  | "generating"
  | "indexing_rag"
  | "ready"
  | "failed";

export type WorkspaceTab =
  | "summary"
  | "notes"
  | "transcript"
  | "exam"
  | "quiz"
  | "doubt";

export interface UserProfile {
  id: string;
  email: string;
  name: string;
  default_language: string;
  theme: "dark" | "light";
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: UserProfile;
}

export interface JobStatus {
  lecture_id: string;
  status: JobStage;
  progress: number;
  error_message: string | null;
}

export interface LectureRecord {
  id: string;
  user_id: string | null;
  title: string;
  original_filename: string;
  file_path: string;
  audio_path: string | null;
  file_size_bytes: number | null;
  duration_seconds: number | null;
  stt_engine: string | null;
  status: JobStage;
  progress: number;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface TranscriptSegment {
  start: number;
  end: number;
  text: string;
}

export interface TranscriptResult {
  language: string;
  engine: string;
  duration: number;
  segments: TranscriptSegment[];
  full_text: string;
}

export interface ExamQuestion {
  marks: 2 | 5 | 10;
  question: string;
  answer: string;
}

export interface MCQItem {
  question: string;
  options: string[];
  correct_index: number;
  explanation: string;
}

export interface LecturePack {
  short_summary: string;
  detailed_summary: string;
  structured_notes_markdown: string;
  exam_questions: ExamQuestion[];
  quiz: MCQItem[];
}

export interface LectureDetailResponse {
  lecture: LectureRecord;
  transcript: TranscriptResult | null;
  pack: LecturePack | null;
  quiz_results: Array<{
    id: string;
    lecture_id: string;
    score: number;
    total_questions: number;
    created_at: string;
  }>;
}

export interface TimestampCitation {
  start_time: number;
  end_time: number;
  timestamp_label: string;
  excerpt: string;
}

export interface DoubtAnswer {
  lecture_id: string;
  question: string;
  answer: string;
  covered_in_lecture: boolean;
  citations: TimestampCitation[];
}

export interface QuizBreakdownItem {
  question_index: number;
  question: string;
  selected_index: number;
  correct_index: number;
  is_correct: boolean;
  explanation: string;
}

export interface QuizSubmitResponse {
  result_id: string;
  lecture_id: string;
  score: number;
  total_questions: number;
  percentage: number;
  breakdown: QuizBreakdownItem[];
}

export type UrlSourceType =
  | "google_drive"
  | "youtube"
  | "document"
  | "media"
  | "webpage";

export interface UploadAcceptedResponse {
  lecture_id: string;
  title: string;
  status: JobStage;
  progress: number;
  source_type?: UrlSourceType;
}

export interface HealthResponse {
  status: string;
  app: string;
  database: string;
  journal_mode: string;
}

export interface QuizAttemptPoint {
  attempt_number: number;
  result_id: string;
  lecture_id: string;
  lecture_title: string;
  score: number;
  total_questions: number;
  percentage: number;
  submitted_at: string;
}

export interface DashboardAnalyticsResponse {
  average_score: number;
  best_score: number;
  attempts_count: number;
  attempts: QuizAttemptPoint[];
}

export interface CompletedTopic {
  id: string;
  user_id: string;
  lecture_id: string | null;
  title: string;
  completed: boolean;
  source: string;
  created_at: string;
  updated_at: string;
}

export interface CompletedTopicsResponse {
  total: number;
  completed_count: number;
  completion_rate: number;
  topics: CompletedTopic[];
}

export interface StudyTodo {
  id: string;
  user_id: string;
  title: string;
  note: string;
  completed: boolean;
  created_at: string;
  updated_at: string;
}
