"""Strict Pydantic v2 schemas for LectureLens domain models."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictSchema(BaseModel):
    """Base schema forbidding unexpected extra fields."""

    model_config = ConfigDict(extra="forbid")


class TranscriptSegment(StrictSchema):
    """Single timed segment of a lecture transcript."""

    start: float = Field(..., ge=0.0, description="Segment start time in seconds.")
    end: float = Field(..., ge=0.0, description="Segment end time in seconds.")
    text: str = Field(..., min_length=1, description="Transcribed text for the segment.")

    @model_validator(mode="after")
    def _validate_time_range(self) -> "TranscriptSegment":
        """Ensure segment end timestamp is not earlier than start timestamp."""
        if self.end < self.start:
            raise ValueError("end must be greater than or equal to start")
        return self


class TranscriptResult(StrictSchema):
    """Complete transcription output returned by an STT engine."""

    language: str = Field(..., min_length=1)
    engine: str = Field(..., min_length=1)
    duration: float = Field(..., ge=0.0)
    segments: list[TranscriptSegment]
    full_text: str


class MCQItem(StrictSchema):
    """Multiple-choice quiz question with exactly four options."""

    question: str = Field(..., min_length=1)
    options: list[str] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Exactly 4 answer choices.",
    )
    correct_index: int = Field(..., ge=0, le=3)
    explanation: str = Field(..., min_length=1)


class ExamQuestion(StrictSchema):
    """Structured exam question categorized by mark weight."""

    marks: Literal[2, 5, 10]
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)


class LecturePack(StrictSchema):
    """Generated study pack containing summaries, notes, exam questions, and quiz."""

    short_summary: str
    detailed_summary: str
    structured_notes_markdown: str
    exam_questions: list[ExamQuestion]
    quiz: list[MCQItem]


JobStage = Literal[
    "uploaded",
    "extracting_audio",
    "transcribing",
    "generating",
    "indexing_rag",
    "ready",
    "failed",
]


class JobStatus(StrictSchema):
    """Current background processing state for a lecture."""

    lecture_id: str = Field(..., min_length=1)
    status: JobStage
    progress: int = Field(..., ge=0, le=100)
    error_message: str | None = None
