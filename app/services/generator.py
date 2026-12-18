"""Lecture study-pack generation with strict grounding, Map-Reduce, and minimum-count refill."""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from pydantic import Field, model_validator

from app.schemas import ExamQuestion, LecturePack, MCQItem, StrictSchema, TranscriptResult
from app.services.llm import DEFAULT_MAX_OUTPUT_TOKENS, generate_structured_json

logger = logging.getLogger(__name__)

GROUNDING_SYSTEM_PROMPT = (
    "Only use facts explicitly present in the provided lecture transcript. "
    "Do not add external facts. Preserve technical terms. Use simple, clear English."
)

DIRECT_GENERATION_MAX_WORDS = 6000
MAP_CHUNK_TARGET_WORDS = 1800

MIN_EXAM_2M = 5
MIN_EXAM_5M = 5
MIN_EXAM_10M = 5
MIN_QUIZ_MCQS = 10
MAX_REFILL_PASSES = 2

_STOP_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "of",
        "in",
        "to",
        "for",
        "and",
        "or",
        "on",
        "with",
        "by",
        "from",
        "as",
        "what",
        "which",
        "who",
        "how",
        "why",
        "when",
        "where",
        "define",
        "explain",
        "describe",
        "discuss",
        "state",
        "list",
    }
)


def _coerce_str_list(value: Any) -> list[str]:
    """Normalize LLM strings, bullet blocks, dicts, or scalars into a clean list[str]."""
    if value is None:
        return []
    if isinstance(value, str):
        lines = [re.sub(r"^\s*[-*•\d.)]+\s*", "", ln).strip() for ln in value.splitlines()]
        non_empty = [ln for ln in lines if ln]
        if non_empty:
            return non_empty
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, dict):
        items: list[str] = []
        for k, v in value.items():
            key_s = str(k).strip()
            val_s = str(v).strip() if v is not None else ""
            if key_s and val_s:
                items.append(f"{key_s}: {val_s}")
            elif val_s:
                items.append(val_s)
        return items
    if not isinstance(value, (list, tuple, set)):
        text = str(value).strip()
        return [text] if text else []

    out: list[str] = []
    for item in value:
        if item is None:
            continue
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                out.append(cleaned)
        elif isinstance(item, dict):
            term = item.get("term") or item.get("name") or item.get("concept") or item.get("title")
            defn = item.get("definition") or item.get("meaning") or item.get("explanation") or item.get("description") or item.get("text") or item.get("point")
            if term and defn:
                out.append(f"{str(term).strip()}: {str(defn).strip()}")
            else:
                parts = [str(v).strip() for v in item.values() if v is not None and str(v).strip()]
                if parts:
                    out.append(": ".join(parts[:2]) if len(parts) == 2 else " — ".join(parts))
        else:
            cleaned = str(item).strip()
            if cleaned:
                out.append(cleaned)
    return out


class ChunkExtract(StrictSchema):
    """Intermediate Map-step extraction for a single transcript chunk."""

    key_points: list[str] = Field(default_factory=list)
    definitions: list[str] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_chunk_extract(cls, data: Any) -> Any:
        """Coerce noisy LLM JSON structures into clean ChunkExtract string lists."""
        if isinstance(data, str):
            raw = data.strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw).strip()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                return {"key_points": _coerce_str_list(raw), "definitions": [], "concepts": []}

        if not isinstance(data, dict):
            return {"key_points": _coerce_str_list(data), "definitions": [], "concepts": []}

        key_points = (
            data.get("key_points")
            if "key_points" in data
            else data.get("points") or data.get("highlights") or data.get("takeaways")
        )
        definitions = (
            data.get("definitions")
            if "definitions" in data
            else data.get("glossary") or data.get("terms")
        )
        concepts = (
            data.get("concepts")
            if "concepts" in data
            else data.get("topics") or data.get("main_concepts") or data.get("ideas")
        )
        return {
            "key_points": _coerce_str_list(key_points),
            "definitions": _coerce_str_list(definitions),
            "concepts": _coerce_str_list(concepts),
        }


class QuestionTopUp(StrictSchema):
    """Targeted refill payload for missing exam questions and/or quiz MCQs."""

    exam_questions: list[ExamQuestion] = Field(default_factory=list)
    quiz: list[MCQItem] = Field(default_factory=list)


def normalize_transcript_text(text: str) -> str:
    """Clean and normalize transcript whitespace without altering meaning or terms."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    cleaned = re.sub(r"\r\n?|\n", " ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:?!])", r"\1", cleaned)
    return cleaned.strip()


def split_text_into_word_chunks(
    text: str,
    target_words: int = MAP_CHUNK_TARGET_WORDS,
) -> list[str]:
    """Split normalized text into ~target_words chunks, preferring sentence boundaries."""
    if target_words <= 0:
        raise ValueError("target_words must be greater than 0.")

    words = text.split()
    if not words:
        return []
    if len(words) <= target_words:
        return [" ".join(words)]

    chunks: list[str] = []
    start_idx = 0
    total_words = len(words)
    lookback = max(50, int(target_words * 0.15))

    while start_idx < total_words:
        end_idx = min(start_idx + target_words, total_words)
        if end_idx < total_words:
            # Prefer ending on a sentence boundary near target_words
            search_floor = max(start_idx + 1, end_idx - lookback)
            for candidate in range(end_idx - 1, search_floor - 1, -1):
                if words[candidate].endswith((".", "!", "?")):
                    end_idx = candidate + 1
                    break

        chunks.append(" ".join(words[start_idx:end_idx]))
        start_idx = end_idx

    return chunks


def _pack_question_requirements_block() -> str:
    """Return shared prompt instructions enforcing exam question and quiz minimums & depth."""
    return (
        "4. exam_questions: Subjective exam questions with marks strictly chosen from 2, 5, or 10.\n"
        f"   You MUST generate AT LEAST {MIN_EXAM_2M + MIN_EXAM_5M + MIN_EXAM_10M} non-duplicate exam questions "
        "covering ALL three mark tiers:\n"
        f"   - AT LEAST {MIN_EXAM_2M} questions with marks=2 (2M): concise definitions, core criteria, formulas, or short key distinctions (2-4 crisp sentences).\n"
        f"   - AT LEAST {MIN_EXAM_5M} questions with marks=5 (5M): structured multi-point explanations with mechanisms or concrete examples from the lecture.\n"
        f"   - AT LEAST {MIN_EXAM_10M} questions with marks=10 (10M): thorough, comprehensive answers covering derivations, step-by-step workflows, trade-off comparisons, or end-to-end applications grounded in the lecture.\n"
        f"5. quiz: AT LEAST {MIN_QUIZ_MCQS} distinct multiple-choice questions (MCQs). Every MCQ MUST have "
        "EXACTLY 4 distinct options, a 0-based correct_index (0-3), and a clear grounded explanation.\n"
        "   Make every question distinct and strictly grounded in facts explicitly present in the lecture."
    )


def _build_direct_pack_prompt(transcript_text: str) -> str:
    """Build the single-pass prompt for generating a complete LecturePack."""
    return (
        "Generate a complete study pack from the following lecture transcript.\n\n"
        "Requirements:\n"
        "1. short_summary: A concise 3-5 sentence overview of the lecture.\n"
        "2. detailed_summary: A thorough multi-paragraph summary covering all major topics.\n"
        "3. structured_notes_markdown: Well-organized Markdown study notes with headings and bullet points.\n"
        f"{_pack_question_requirements_block()}\n\n"
        "Lecture Transcript:\n"
        f"{transcript_text}"
    )


def _build_map_prompt(chunk_text: str, chunk_index: int, total_chunks: int) -> str:
    """Build the Map-step prompt to extract key facts from one chunk."""
    return (
        f"Extract all key points, technical definitions, and core concepts from "
        f"lecture transcript segment {chunk_index + 1} of {total_chunks}.\n"
        "Do not omit technical terms, equations, examples, or named algorithms present in this segment.\n\n"
        "Transcript Segment:\n"
        f"{chunk_text}"
    )


def _build_reduce_prompt(extracts: Sequence[ChunkExtract]) -> str:
    """Build the Reduce-step prompt to synthesize a LecturePack from chunk extracts."""
    serialized = json.dumps(
        [extract.model_dump() for extract in extracts],
        indent=2,
        ensure_ascii=True,
    )
    return (
        "Synthesize a unified study pack strictly from the extracted lecture notes below.\n\n"
        "Requirements:\n"
        "1. short_summary: A concise 3-5 sentence overview covering the whole lecture.\n"
        "2. detailed_summary: A cohesive multi-paragraph summary synthesizing all segments.\n"
        "3. structured_notes_markdown: Well-structured Markdown notes organized logically by topic.\n"
        f"{_pack_question_requirements_block()}\n\n"
        "Extracted Segment Knowledge:\n"
        f"{serialized}"
    )


def _normalize_question_key(text: str) -> str:
    """Produce a normalized alphanumeric representation for exact deduplication."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _content_tokens(text: str) -> set[str]:
    """Return meaningful non-stopword tokens for near-duplicate comparison."""
    words = _normalize_question_key(text).split()
    meaningful = {w for w in words if w not in _STOP_WORDS}
    return meaningful or set(words)


def _is_near_duplicate(candidate: str, existing_questions: Sequence[str]) -> bool:
    """Check if candidate question duplicates or closely overlaps any existing question."""
    cand_norm = _normalize_question_key(candidate)
    if not cand_norm:
        return True

    cand_tokens = _content_tokens(candidate)
    for existing in existing_questions:
        exist_norm = _normalize_question_key(existing)
        if cand_norm == exist_norm:
            return True

        exist_tokens = _content_tokens(existing)
        if len(cand_tokens) >= 3 and len(exist_tokens) >= 3:
            union_size = len(cand_tokens | exist_tokens)
            if union_size > 0:
                jaccard = len(cand_tokens & exist_tokens) / union_size
                if jaccard >= 0.80:
                    return True
    return False


def _shortfalls(
    exam_questions: Sequence[ExamQuestion],
    quiz: Sequence[MCQItem],
) -> dict[str, int]:
    """Return missing question counts per category relative to required minimums."""
    count_2m = sum(1 for q in exam_questions if q.marks == 2)
    count_5m = sum(1 for q in exam_questions if q.marks == 5)
    count_10m = sum(1 for q in exam_questions if q.marks == 10)
    return {
        "m2": max(0, MIN_EXAM_2M - count_2m),
        "m5": max(0, MIN_EXAM_5M - count_5m),
        "m10": max(0, MIN_EXAM_10M - count_10m),
        "quiz": max(0, MIN_QUIZ_MCQS - len(quiz)),
    }


def _deduplicate_exam_questions(items: Sequence[ExamQuestion]) -> list[ExamQuestion]:
    """Filter duplicate/near-duplicate exam questions while preserving order."""
    unique: list[ExamQuestion] = []
    seen_texts: list[str] = []
    for item in items:
        if _is_near_duplicate(item.question, seen_texts):
            continue
        unique.append(item)
        seen_texts.append(item.question)
    return unique


def _deduplicate_quiz(items: Sequence[MCQItem]) -> list[MCQItem]:
    """Filter duplicate/near-duplicate MCQs while preserving order."""
    unique: list[MCQItem] = []
    seen_texts: list[str] = []
    for item in items:
        if _is_near_duplicate(item.question, seen_texts):
            continue
        unique.append(item)
        seen_texts.append(item.question)
    return unique


def _build_refill_prompt(
    grounding_context: str,
    *,
    shortfall: dict[str, int],
    existing_exam_questions: Sequence[ExamQuestion],
    existing_quiz: Sequence[MCQItem],
) -> str:
    """Build a targeted top-up prompt requesting only missing exam tiers and/or MCQs."""
    needed_lines: list[str] = []
    if shortfall["m2"] > 0:
        needed_lines.append(
            f"- {shortfall['m2']} additional 2-Mark (marks=2) questions: concise definitions, criteria, or short facts (2-4 sentences each)."
        )
    if shortfall["m5"] > 0:
        needed_lines.append(
            f"- {shortfall['m5']} additional 5-Mark (marks=5) questions: structured multi-point explanations with lecture examples."
        )
    if shortfall["m10"] > 0:
        needed_lines.append(
            f"- {shortfall['m10']} additional 10-Mark (marks=10) questions: thorough derivations, comparisons, mechanisms, or full applications."
        )
    if shortfall["quiz"] > 0:
        needed_lines.append(
            f"- {shortfall['quiz']} additional MCQs in quiz (each with EXACTLY 4 options, correct_index 0-3, and grounded explanation)."
        )

    existing_exam_list = "\n".join(
        f"- ({q.marks}M) {q.question}" for q in existing_exam_questions
    ) or "- None"
    existing_quiz_list = "\n".join(
        f"- {item.question}" for item in existing_quiz
    ) or "- None"

    return (
        "Generate ONLY the missing non-duplicate study questions strictly grounded in the lecture source below.\n\n"
        "Exact items needed:\n"
        + "\n".join(needed_lines)
        + "\n\nDo NOT repeat or rephrase any of these already-covered questions:\n"
        + f"Existing Exam Questions:\n{existing_exam_list}\n\n"
        + f"Existing Quiz Questions:\n{existing_quiz_list}\n\n"
        + f"Lecture Source:\n{grounding_context}"
    )


def _sort_exam_questions(items: Sequence[ExamQuestion]) -> list[ExamQuestion]:
    """Order exam questions cleanly by mark weight (2M -> 5M -> 10M)."""
    order = {2: 0, 5: 1, 10: 2}
    return sorted(items, key=lambda q: order.get(q.marks, 99))


def _ensure_minimum_question_counts(
    pack: LecturePack,
    *,
    grounding_context: str,
) -> LecturePack:
    """Verify minimum 2M/5M/10M exam and quiz counts, running targeted refill passes if short."""
    exam_questions = _deduplicate_exam_questions(pack.exam_questions)
    quiz = _deduplicate_quiz(pack.quiz)

    for pass_idx in range(MAX_REFILL_PASSES):
        shortfall = _shortfalls(exam_questions, quiz)
        if not any(shortfall.values()):
            break

        logger.warning(
            "Generated LecturePack below minimum counts (shortfall=%s); running targeted refill pass %d/%d.",
            shortfall,
            pass_idx + 1,
            MAX_REFILL_PASSES,
        )
        top_up = generate_structured_json(
            system_prompt=GROUNDING_SYSTEM_PROMPT,
            user_prompt=_build_refill_prompt(
                grounding_context,
                shortfall=shortfall,
                existing_exam_questions=exam_questions,
                existing_quiz=quiz,
            ),
            response_model=QuestionTopUp,
            max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
        )
        validated_top_up = QuestionTopUp.model_validate(top_up)

        existing_exam_texts = [q.question for q in exam_questions]
        tier_remaining = {2: shortfall["m2"], 5: shortfall["m5"], 10: shortfall["m10"]}
        for candidate_q in validated_top_up.exam_questions:
            if tier_remaining.get(candidate_q.marks, 0) <= 0:
                continue
            if _is_near_duplicate(candidate_q.question, existing_exam_texts):
                continue
            exam_questions.append(candidate_q)
            existing_exam_texts.append(candidate_q.question)
            tier_remaining[candidate_q.marks] -= 1

        existing_quiz_texts = [item.question for item in quiz]
        quiz_remaining = shortfall["quiz"]
        for candidate_mcq in validated_top_up.quiz:
            if quiz_remaining <= 0:
                break
            if _is_near_duplicate(candidate_mcq.question, existing_quiz_texts):
                continue
            quiz.append(candidate_mcq)
            existing_quiz_texts.append(candidate_mcq.question)
            quiz_remaining -= 1

    final_shortfall = _shortfalls(exam_questions, quiz)
    if any(final_shortfall.values()):
        logger.warning(
            "LecturePack remains below target counts after %d refill passes (remaining shortfall=%s).",
            MAX_REFILL_PASSES,
            final_shortfall,
        )

    return LecturePack(
        short_summary=pack.short_summary,
        detailed_summary=pack.detailed_summary,
        structured_notes_markdown=pack.structured_notes_markdown,
        exam_questions=_sort_exam_questions(exam_questions),
        quiz=quiz,
    )


def generate_lecture_pack(
    transcript: str | TranscriptResult,
    *,
    max_words_direct: int = DIRECT_GENERATION_MAX_WORDS,
    chunk_target_words: int = MAP_CHUNK_TARGET_WORDS,
) -> LecturePack:
    """Generate and validate a LecturePack using single-pass or Map-Reduce synthesis."""
    raw_text = transcript.full_text if isinstance(transcript, TranscriptResult) else transcript
    normalized = normalize_transcript_text(raw_text)
    if not normalized:
        raise ValueError("Cannot generate LecturePack from an empty transcript.")

    word_count = len(normalized.split())

    if word_count <= max_words_direct:
        pack = generate_structured_json(
            system_prompt=GROUNDING_SYSTEM_PROMPT,
            user_prompt=_build_direct_pack_prompt(normalized),
            response_model=LecturePack,
            max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
        )
        validated = LecturePack.model_validate(pack)
        return _ensure_minimum_question_counts(
            validated,
            grounding_context=normalized,
        )

    chunks = split_text_into_word_chunks(normalized, target_words=chunk_target_words)
    total_chunks = len(chunks)

    def _map_one(item: tuple[int, str]) -> ChunkExtract:
        idx, chunk = item
        return generate_structured_json(
            system_prompt=GROUNDING_SYSTEM_PROMPT,
            user_prompt=_build_map_prompt(chunk, idx, total_chunks),
            response_model=ChunkExtract,
        )

    if total_chunks <= 1:
        extracts = [_map_one((0, chunks[0]))]
    else:
        with ThreadPoolExecutor(max_workers=min(3, total_chunks)) as executor:
            extracts = list(executor.map(_map_one, enumerate(chunks)))

    pack = generate_structured_json(
        system_prompt=GROUNDING_SYSTEM_PROMPT,
        user_prompt=_build_reduce_prompt(extracts),
        response_model=LecturePack,
        max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
    )
    validated = LecturePack.model_validate(pack)
    serialized_extracts = json.dumps(
        [extract.model_dump() for extract in extracts],
        indent=2,
        ensure_ascii=True,
    )
    return _ensure_minimum_question_counts(
        validated,
        grounding_context=serialized_extracts,
    )
