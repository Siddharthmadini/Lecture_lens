"""Per-lecture FAISS RAG indexing, timestamped retrieval, and grounded Q&A."""

import json
import logging
import re
import zlib
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import faiss
import numpy as np
from pydantic import Field

from app.config import get_settings
from app.schemas import StrictSchema, TranscriptResult, TranscriptSegment
from app.services.llm import generate_structured_json

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
DEFAULT_CHUNK_TARGET_WORDS = 400
DEFAULT_CHUNK_OVERLAP_WORDS = 60

RAG_SYSTEM_PROMPT = (
    "You are a grounded lecture teaching assistant. "
    "Answer the student's question ONLY using facts explicitly present in the provided lecture excerpts. "
    "Cite supporting timestamp labels exactly as [MM:SS - MM:SS]. "
    "If the excerpts do not contain enough information to answer the question, "
    "set covered_in_lecture to false and state clearly that it was not covered in the lecture."
)


class TimestampCitation(StrictSchema):
    """Supporting timestamp citation referencing a retrieved lecture chunk."""

    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., ge=0.0)
    timestamp_label: str = Field(..., min_length=1)
    excerpt: str = Field(..., min_length=1)


class DoubtAnswer(StrictSchema):
    """Grounded Q&A response with supporting lecture timestamp citations."""

    lecture_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    covered_in_lecture: bool
    citations: list[TimestampCitation] = Field(default_factory=list)


class _LLMDoubtOutput(StrictSchema):
    """Structured JSON output expected from the LLM during RAG doubt resolution."""

    answer: str = Field(..., min_length=1)
    covered_in_lecture: bool
    cited_chunk_indices: list[int] = Field(default_factory=list)


def format_timestamp_mmss(seconds: float) -> str:
    """Format seconds into MM:SS timestamp text."""
    total_seconds = max(0, int(round(seconds)))
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def format_timestamp_range(start_time: float, end_time: float) -> str:
    """Format a start/end range as [MM:SS - MM:SS]."""
    return f"[{format_timestamp_mmss(start_time)} - {format_timestamp_mmss(end_time)}]"


def _sanitize_lecture_id(lecture_id: str) -> str:
    """Validate lecture_id to guarantee strict path-isolated per-lecture storage."""
    cleaned = lecture_id.strip()
    if not cleaned or not re.fullmatch(r"[A-Za-z0-9._-]+", cleaned) or cleaned in {".", ".."}:
        raise ValueError(f"Invalid lecture_id for FAISS index isolation: {lecture_id!r}")
    return cleaned


def get_lecture_index_dir(
    lecture_id: str,
    index_root: Path | str | None = None,
) -> Path:
    """Return the isolated FAISS directory for a single lecture_id."""
    safe_id = _sanitize_lecture_id(lecture_id)
    if index_root is not None:
        base_dir = Path(index_root)
    else:
        resolved = get_settings().faiss_indexes_dir
        assert resolved is not None
        base_dir = resolved
    return base_dir / safe_id


@lru_cache(maxsize=1)
def _get_embedding_model() -> "SentenceTransformer":
    """Lazy-import and cache all-MiniLM-L6-v2 so PyTorch is never loaded unless needed."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def _embed_lightweight(texts: Sequence[str], dim: int = EMBEDDING_DIMENSION) -> np.ndarray:
    """Fast, low-memory 384-d hashed unigram/bigram/trigram embeddings (~0 MB RAM overhead)."""
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, raw_text in enumerate(texts):
        tokens = re.findall(r"[a-z0-9]+", raw_text.lower())
        if not tokens:
            continue
        vec = matrix[row_idx]
        # Word unigrams (weight 2.0) and bigrams (weight 1.5)
        for i, tok in enumerate(tokens):
            h = zlib.crc32(tok.encode("utf-8"))
            vec[h % dim] += 2.0 if (h & 1) == 0 else -2.0
            if i + 1 < len(tokens):
                bg = f"{tok}_{tokens[i + 1]}".encode("utf-8")
                bh = zlib.crc32(bg)
                vec[bh % dim] += 1.5 if (bh & 1) == 0 else -1.5
            # Character 3-grams for partial/morphological matching
            if len(tok) >= 4:
                for j in range(len(tok) - 2):
                    th = zlib.crc32(tok[j : j + 3].encode("utf-8"))
                    vec[th % dim] += 0.5 if (th & 1) == 0 else -0.5

    faiss.normalize_L2(matrix)
    return matrix


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """Compute L2-normalized float32 embeddings using SentenceTransformer or lightweight mode."""
    if not texts:
        return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

    if get_settings().rag_lightweight_embeddings:
        return _embed_lightweight(texts)

    try:
        model = _get_embedding_model()
        vectors = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        faiss.normalize_L2(arr)
        return arr
    except Exception as exc:
        logger.warning(
            "SentenceTransformer embedding unavailable (%s); falling back to lightweight hashed embeddings.",
            exc,
        )
        return _embed_lightweight(texts)


def _split_oversized_segment(
    segment: TranscriptSegment,
    target_words: int,
    overlap_words: int,
) -> list[TranscriptSegment]:
    """Split a single segment exceeding target_words while interpolating timestamps."""
    words = segment.text.split()
    if len(words) <= target_words:
        return [segment]

    total_words = len(words)
    duration = max(0.0, segment.end - segment.start)
    step = max(1, target_words - min(overlap_words, target_words // 2))
    sub_segments: list[TranscriptSegment] = []

    idx = 0
    while idx < total_words:
        end_idx = min(idx + target_words, total_words)
        sub_start = segment.start + duration * (idx / total_words)
        sub_end = segment.start + duration * (end_idx / total_words)
        sub_segments.append(
            TranscriptSegment(
                start=round(sub_start, 3),
                end=round(max(sub_start, sub_end), 3),
                text=" ".join(words[idx:end_idx]),
            )
        )
        if end_idx >= total_words:
            break
        idx += step
    return sub_segments


def chunk_transcript_segments(
    transcript: TranscriptResult | Sequence[TranscriptSegment],
    lecture_id: str,
    *,
    target_words: int = DEFAULT_CHUNK_TARGET_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> list[dict[str, Any]]:
    """Group Whisper segments into overlapping ~400-word blocks with timestamp metadata."""
    if target_words <= 0:
        raise ValueError("target_words must be greater than 0.")
    if overlap_words < 0:
        raise ValueError("overlap_words must be non-negative.")

    raw_segments = (
        transcript.segments
        if isinstance(transcript, TranscriptResult)
        else list(transcript)
    )
    if not raw_segments:
        return []

    expanded_segments: list[TranscriptSegment] = []
    for seg in raw_segments:
        if seg.text.strip():
            expanded_segments.extend(
                _split_oversized_segment(seg, target_words, overlap_words)
            )

    if not expanded_segments:
        return []

    chunks: list[dict[str, Any]] = []
    current_segs: list[TranscriptSegment] = []
    current_word_count = 0

    def _emit_chunk(segs: list[TranscriptSegment], chunk_idx: int) -> dict[str, Any]:
        start_time = float(segs[0].start)
        end_time = float(segs[-1].end)
        text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
        return {
            "chunk_id": chunk_idx,
            "lecture_id": lecture_id,
            "start_time": start_time,
            "end_time": end_time,
            "timestamp_label": format_timestamp_range(start_time, end_time),
            "text": text,
        }

    for seg in expanded_segments:
        seg_words = len(seg.text.split())
        if current_segs and current_word_count + seg_words > target_words:
            chunks.append(_emit_chunk(current_segs, len(chunks)))

            # Keep trailing segments up to overlap_words for continuity
            overlap_segs: list[TranscriptSegment] = []
            accumulated = 0
            if overlap_words > 0 and len(current_segs) > 1:
                for prev in reversed(current_segs):
                    prev_words = len(prev.text.split())
                    if overlap_segs and accumulated + prev_words > overlap_words:
                        break
                    overlap_segs.insert(0, prev)
                    accumulated += prev_words
                    if accumulated >= overlap_words:
                        break

            current_segs = overlap_segs
            current_word_count = sum(len(s.text.split()) for s in current_segs)

        current_segs.append(seg)
        current_word_count += seg_words

    if current_segs:
        # Avoid trailing duplicate if all segments were already covered in the previous chunk
        if not chunks or current_segs[-1].end > chunks[-1]["end_time"] or current_segs[-1].end == 0.0:
            chunks.append(_emit_chunk(current_segs, len(chunks)))

    return chunks


def build_lecture_index(
    lecture_id: str,
    transcript: TranscriptResult | Sequence[TranscriptSegment],
    *,
    target_words: int = DEFAULT_CHUNK_TARGET_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
    index_root: Path | str | None = None,
) -> dict[str, Any]:
    """Build and persist an isolated FAISS index and metadata file for one lecture."""
    safe_id = _sanitize_lecture_id(lecture_id)
    chunks = chunk_transcript_segments(
        transcript,
        lecture_id=safe_id,
        target_words=target_words,
        overlap_words=overlap_words,
    )
    if not chunks:
        raise ValueError(f"Cannot build FAISS index for '{safe_id}': no transcript segments.")

    embeddings = embed_texts([chunk["text"] for chunk in chunks])
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    lecture_dir = get_lecture_index_dir(safe_id, index_root=index_root)
    lecture_dir.mkdir(parents=True, exist_ok=True)

    index_path = lecture_dir / "index.faiss"
    metadata_path = lecture_dir / "chunks.json"

    faiss.write_index(index, str(index_path))
    metadata_path.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "lecture_id": safe_id,
        "index_dir": str(lecture_dir),
        "chunk_count": len(chunks),
        "dimension": dimension,
    }


def search_lecture_chunks(
    lecture_id: str,
    query: str,
    *,
    top_k: int = 4,
    index_root: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the top_k most relevant chunks strictly from lecture_id's FAISS index."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    safe_id = _sanitize_lecture_id(lecture_id)
    lecture_dir = get_lecture_index_dir(safe_id, index_root=index_root)
    index_path = lecture_dir / "index.faiss"
    metadata_path = lecture_dir / "chunks.json"

    if not index_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"FAISS index not found for lecture '{safe_id}' in {lecture_dir}"
        )

    chunks: list[dict[str, Any]] = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not chunks:
        return []

    index = faiss.read_index(str(index_path))
    query_vec = embed_texts([query])
    k = min(top_k, len(chunks))
    scores, indices = index.search(query_vec, k)

    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = dict(chunks[idx])
        chunk["score"] = float(score)
        results.append(chunk)
    return results


def answer_doubt(
    lecture_id: str,
    question: str,
    top_k: int = 4,
    *,
    index_root: Path | str | None = None,
) -> DoubtAnswer:
    """Answer a student question strictly from retrieved lecture chunks with citations."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    retrieved = search_lecture_chunks(
        lecture_id=lecture_id,
        query=cleaned_question,
        top_k=top_k,
        index_root=index_root,
    )

    if not retrieved:
        return DoubtAnswer(
            lecture_id=lecture_id,
            question=cleaned_question,
            answer="This topic was not covered in the lecture.",
            covered_in_lecture=False,
            citations=[],
        )

    context_blocks = [
        f"[{idx}] {chunk['timestamp_label']} {chunk['text']}"
        for idx, chunk in enumerate(retrieved)
    ]
    user_prompt = (
        f"Student Question:\n{cleaned_question}\n\n"
        "Retrieved Lecture Excerpts:\n"
        + "\n\n".join(context_blocks)
        + "\n\nInstructions:\n"
        "- Answer strictly from the retrieved lecture excerpts above.\n"
        "- Reference the supporting timestamps like [MM:SS - MM:SS].\n"
        "- Populate cited_chunk_indices with the 0-based excerpt indices used.\n"
        "- If the excerpts do not answer the question, set covered_in_lecture=false, "
        "cited_chunk_indices=[], and state clearly that it was not covered in the lecture."
    )

    llm_output = generate_structured_json(
        system_prompt=RAG_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=_LLMDoubtOutput,
    )

    if not llm_output.covered_in_lecture:
        return DoubtAnswer(
            lecture_id=lecture_id,
            question=cleaned_question,
            answer=llm_output.answer,
            covered_in_lecture=False,
            citations=[],
        )

    valid_indices = [
        idx for idx in dict.fromkeys(llm_output.cited_chunk_indices)
        if 0 <= idx < len(retrieved)
    ]
    if not valid_indices:
        valid_indices = [0]

    citations = [
        TimestampCitation(
            start_time=float(retrieved[idx]["start_time"]),
            end_time=float(retrieved[idx]["end_time"]),
            timestamp_label=retrieved[idx]["timestamp_label"],
            excerpt=retrieved[idx]["text"][:280],
        )
        for idx in valid_indices
    ]

    return DoubtAnswer(
        lecture_id=lecture_id,
        question=cleaned_question,
        answer=llm_output.answer,
        covered_in_lecture=True,
        citations=citations,
    )
