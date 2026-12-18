"""Phase 4 tests for LectureLens LLM provider fallback and Map-Reduce LecturePack generator."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.config import get_settings
from app.schemas import ExamQuestion, LecturePack, MCQItem
from app.services.generator import (
    GROUNDING_SYSTEM_PROMPT,
    MIN_EXAM_2M,
    MIN_EXAM_5M,
    MIN_EXAM_10M,
    MIN_QUIZ_MCQS,
    ChunkExtract,
    QuestionTopUp,
    generate_lecture_pack,
    normalize_transcript_text,
    split_text_into_word_chunks,
)
from app.services.llm import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    GEMINI_MODEL,
    GROQ_CHAT_COMPLETIONS_URL,
    GROQ_MAX_OUTPUT_TOKENS,
    GROQ_MODEL,
    OPENROUTER_CHAT_COMPLETIONS_URL,
    OPENROUTER_FREE_MODEL,
    generate_structured_json,
)


def _sample_lecture_pack_dict() -> dict:
    """Return a valid LecturePack payload satisfying 5x2M, 5x5M, 5x10M, and 10 MCQs."""
    exam_questions = [
        *[
            {
                "marks": 2,
                "question": f"2M Topic {idx}: Define AVL tree concept #{idx}.",
                "answer": f"Concise 2-mark definition for AVL concept #{idx}.",
            }
            for idx in range(1, 6)
        ],
        *[
            {
                "marks": 5,
                "question": f"5M Topic {idx}: Explain BST insertion and balance case #{idx}.",
                "answer": f"Structured multi-point 5-mark explanation with example #{idx}.",
            }
            for idx in range(1, 6)
        ],
        *[
            {
                "marks": 10,
                "question": f"10M Topic {idx}: Derive complexity and rotation strategy #{idx}.",
                "answer": f"Thorough 10-mark derivation, comparison, and application #{idx}.",
            }
            for idx in range(1, 6)
        ],
    ]
    quiz = [
        {
            "question": f"MCQ {idx}: Which complexity or invariant holds for AVL operation #{idx}?",
            "options": ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
            "correct_index": 1,
            "explanation": f"AVL trees maintain logarithmic height for operation #{idx}.",
        }
        for idx in range(1, 11)
    ]
    return {
        "short_summary": "This lecture introduces binary search trees and balanced AVL trees.",
        "detailed_summary": (
            "The lecture covers binary search tree invariants, search and insertion complexity, "
            "and why unbalanced trees degrade to linear time. It then introduces AVL rotations "
            "to guarantee logarithmic height."
        ),
        "structured_notes_markdown": (
            "# Binary Search Trees\n"
            "- Left subtree keys < root < right subtree keys.\n"
            "# AVL Trees\n"
            "- Balance factor is height(left) - height(right) in {-1, 0, 1}."
        ),
        "exam_questions": exam_questions,
        "quiz": quiz,
    }


def test_gemini_primary_structured_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Primary Gemini 3.5 Flash-Lite path validates and returns LecturePack."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeSecretKeyForTesting12345")
    get_settings.cache_clear()

    expected_pack = LecturePack.model_validate(_sample_lecture_pack_dict())
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        parsed=expected_pack,
        text=expected_pack.model_dump_json(),
    )

    try:
        with patch("app.services.llm.genai.Client", return_value=fake_client):
            result = generate_structured_json(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt="Summarize BSTs.",
                response_model=LecturePack,
            )
    finally:
        get_settings.cache_clear()

    assert isinstance(result, LecturePack)
    assert result == expected_pack
    call_kwargs = fake_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == GEMINI_MODEL
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert call_kwargs["config"].response_mime_type == "application/json"


def test_gemini_failure_triggers_groq_fallback_without_logging_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Gemini 429/timeout/validation failure falls back cleanly to Groq openai/gpt-oss-20b."""
    secret_gemini = "AIzaVerySecretGeminiKey99999"
    secret_groq = "gsk_VerySecretGroqKey99999"
    private_transcript = "CONFIDENTIAL_TRANSCRIPT_MARKER_DO_NOT_LOG"

    monkeypatch.setenv("GEMINI_API_KEY", secret_gemini)
    monkeypatch.setenv("GROQ_API_KEY", secret_groq)
    get_settings.cache_clear()

    fake_gemini_client = MagicMock()
    fake_gemini_client.models.generate_content.side_effect = TimeoutError(
        f"429 rate limit exceeded for key {secret_gemini}"
    )

    pack_json = json.dumps(_sample_lecture_pack_dict())
    captured_groq_payload: dict = {}

    def fake_groq_post(self, url, headers=None, json=None):
        assert url == GROQ_CHAT_COMPLETIONS_URL
        captured_groq_payload.update(json or {})
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": pack_json}}]},
            request=req,
        )

    sleep_calls: list[float] = []
    caplog.set_level(logging.WARNING)

    try:
        with (
            patch("app.services.llm.genai.Client", return_value=fake_gemini_client),
            patch.object(httpx.Client, "post", new=fake_groq_post),
            patch("app.services.llm.time.sleep", side_effect=sleep_calls.append),
        ):
            result = generate_structured_json(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt=f"Lecture text: {private_transcript}",
                response_model=LecturePack,
                max_attempts=3,
                base_delay=0.5,
            )
    finally:
        get_settings.cache_clear()

    assert isinstance(result, LecturePack)
    assert fake_gemini_client.models.generate_content.call_count == 3
    assert sleep_calls == [0.5, 1.0]
    assert captured_groq_payload["model"] == GROQ_MODEL
    assert captured_groq_payload["model"] == "openai/gpt-oss-20b"
    assert captured_groq_payload["response_format"] == {"type": "json_object"}

    # Ensure secrets and private transcript content were never logged
    log_text = caplog.text
    assert secret_gemini not in log_text
    assert secret_groq not in log_text
    assert private_transcript not in log_text


def test_gemini_validation_error_triggers_groq_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid JSON / Pydantic ValidationError from Gemini triggers Groq fallback."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKey123456")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_TestKey123456")
    get_settings.cache_clear()

    fake_gemini_client = MagicMock()
    # Return invalid MCQ with only 3 options so Pydantic ValidationError is raised
    invalid_pack = _sample_lecture_pack_dict()
    invalid_pack["quiz"][0]["options"] = ["A", "B", "C"]
    fake_gemini_client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text=json.dumps(invalid_pack),
    )

    valid_json = json.dumps(_sample_lecture_pack_dict())

    def fake_groq_post(self, url, headers=None, json=None):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": valid_json}}]},
            request=httpx.Request("POST", url),
        )

    try:
        with (
            patch("app.services.llm.genai.Client", return_value=fake_gemini_client),
            patch.object(httpx.Client, "post", new=fake_groq_post),
            patch("app.services.llm.time.sleep"),
        ):
            result = generate_structured_json(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt="Generate pack",
                response_model=LecturePack,
                max_attempts=2,
                base_delay=0.1,
            )
    finally:
        get_settings.cache_clear()

    assert isinstance(result, LecturePack)
    assert len(result.quiz[0].options) == 4


def test_combined_error_when_both_gemini_and_groq_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When both Gemini and Groq fail, raised error includes both sanitized reasons."""
    secret_gemini = "AIzaSecretGeminiKey987654"
    secret_groq = "gsk_SecretGroqKey987654"
    monkeypatch.setenv("GEMINI_API_KEY", secret_gemini)
    monkeypatch.setenv("GROQ_API_KEY", secret_groq)
    get_settings.cache_clear()

    fake_gemini_client = MagicMock()
    fake_gemini_client.models.generate_content.side_effect = TimeoutError(
        f"quota exceeded for {secret_gemini}"
    )

    sleep_calls: list[float] = []
    req = httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL)
    groq_429 = httpx.Response(429, json={"error": "rate_limit"}, request=req)

    try:
        with (
            patch("app.services.llm.genai.Client", return_value=fake_gemini_client),
            patch.object(httpx.Client, "post", return_value=groq_429),
            patch("app.services.llm.time.sleep", side_effect=sleep_calls.append),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                generate_structured_json(
                    system_prompt=GROUNDING_SYSTEM_PROMPT,
                    user_prompt="Test",
                    response_model=LecturePack,
                    max_attempts=2,
                    base_delay=0.5,
                )
    finally:
        get_settings.cache_clear()

    err_msg = str(exc_info.value)
    assert "Gemini failed:" in err_msg
    assert "Groq fallback failed:" in err_msg
    assert "HTTP 429" in err_msg
    assert secret_gemini not in err_msg
    assert secret_groq not in err_msg
    # Gemini backoff (0.5s) + Groq longer 429 backoff (0.5 * 5 = 2.5s)
    assert sleep_calls == [0.5, 2.5]


def test_direct_generation_for_short_transcript() -> None:
    """Transcripts <= 6000 words generate LecturePack in a single LLM call."""
    short_text = "Dynamic programming solves overlapping subproblems using memoization. " * 20
    expected = LecturePack.model_validate(_sample_lecture_pack_dict())

    with patch(
        "app.services.generator.generate_structured_json",
        return_value=expected,
    ) as mock_gen:
        pack = generate_lecture_pack(short_text)

    assert mock_gen.call_count == 1
    assert mock_gen.call_args.kwargs["system_prompt"] == GROUNDING_SYSTEM_PROMPT
    assert mock_gen.call_args.kwargs["response_model"] is LecturePack
    assert isinstance(pack, LecturePack)


def test_map_reduce_triggers_for_long_transcript() -> None:
    """Transcripts > 6000 words split into ~1800-word chunks, Map extracts, then Reduce into LecturePack."""
    sentence = "Gradient descent iteratively updates weights along the negative gradient of loss. "
    # 11 words per sentence * 590 = 6490 words (> 6000)
    long_transcript = sentence * 590
    normalized = normalize_transcript_text(long_transcript)
    assert len(normalized.split()) > 6000

    chunks = split_text_into_word_chunks(normalized, target_words=1800)
    assert len(chunks) == 4
    assert all(len(c.split()) <= 1800 for c in chunks)

    expected_pack = LecturePack.model_validate(_sample_lecture_pack_dict())
    observed_models: list[type] = []

    def fake_structured_json(*, system_prompt, user_prompt, response_model, **kwargs):
        assert system_prompt == GROUNDING_SYSTEM_PROMPT
        observed_models.append(response_model)
        if response_model is ChunkExtract:
            return ChunkExtract(
                key_points=["Gradient descent updates weights using negative gradients."],
                definitions=["Learning rate controls step size."],
                concepts=["First-order optimization"],
            )
        if response_model is LecturePack:
            assert "Extracted Segment Knowledge" in user_prompt
            return expected_pack
        raise AssertionError(f"Unexpected response_model: {response_model}")

    with patch(
        "app.services.generator.generate_structured_json",
        side_effect=fake_structured_json,
    ):
        result = generate_lecture_pack(long_transcript)

    assert isinstance(result, LecturePack)
    assert observed_models == [
        ChunkExtract,
        ChunkExtract,
        ChunkExtract,
        ChunkExtract,
        LecturePack,
    ]
    assert {q.marks for q in result.exam_questions} == {2, 5, 10}
    assert all(len(mcq.options) == 4 for mcq in result.quiz)


def test_gemini_schema_sanitization_validates_with_genai_types() -> None:
    """Sanitized LecturePack schema removes additionalProperties/$defs/int-enum for Gemini."""
    from google.genai import types as genai_types

    from app.services.llm import _build_gemini_response_schema

    cleaned = _build_gemini_response_schema(LecturePack)
    serialized = json.dumps(cleaned)
    assert "additionalProperties" not in serialized
    assert "additional_properties" not in serialized
    assert "$defs" not in serialized
    assert "$schema" not in serialized

    # Must validate cleanly as a Gemini Schema object
    genai_schema = genai_types.Schema.model_validate(cleaned)
    assert genai_schema.properties is not None


def test_groq_400_error_includes_sanitized_body_and_json_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Groq 4xx errors include sanitized response body and request messages contain 'json'."""
    secret_groq = "gsk_SecretInBody123456"
    monkeypatch.setenv("GROQ_API_KEY", secret_groq)
    get_settings.cache_clear()

    captured: dict = {}

    def fake_post(self, url, headers=None, json=None):
        captured.update(json or {})
        return httpx.Response(
            400,
            text=f'{{"error":{{"message":"Bad json schema for key {secret_groq}"}}}}',
            request=httpx.Request("POST", url),
        )

    try:
        with patch.object(httpx.Client, "post", new=fake_post):
            with pytest.raises(ValueError) as exc_info:
                llm_call_groq = __import__(
                    "app.services.llm", fromlist=["_call_groq_structured"]
                )._call_groq_structured
                llm_call_groq(
                    system_prompt="System",
                    user_prompt="Summarize topic.",
                    response_model=LecturePack,
                    temperature=0.2,
                    max_attempts=1,
                    base_delay=0.1,
                    timeout_seconds=10.0,
                )
    finally:
        get_settings.cache_clear()

    assert "HTTP 400:" in str(exc_info.value)
    assert "Bad json schema" in str(exc_info.value)
    assert secret_groq not in str(exc_info.value)
    assert all("json" in m["content"].lower() for m in captured["messages"])


def test_refill_enforces_minimum_counts_and_deduplicates() -> None:
    """Under-filled LecturePack triggers targeted QuestionTopUp refills and rejects near-duplicates."""
    short_text = "AVL trees keep binary search tree height balanced via LL, RR, LR, RL rotations. " * 25

    initial_underfilled = LecturePack(
        short_summary="Short summary.",
        detailed_summary="Detailed summary.",
        structured_notes_markdown="# Notes\n- Balance factor in {-1, 0, 1}.",
        exam_questions=[
            ExamQuestion(
                marks=2,
                question="Define the balance factor of a node in an AVL tree.",
                answer="Left height minus right height.",
            ),
            ExamQuestion(
                marks=2,
                question="What is a skewed binary search tree?",
                answer="A BST where nodes form a single linear chain.",
            ),
            ExamQuestion(
                marks=5,
                question="Explain how an unbalanced BST degrades to O(n) search time.",
                answer="Sorted insertions elongate one branch to height n.",
            ),
            ExamQuestion(
                marks=10,
                question="Analyze LL, RR, LR, and RL AVL rotations in detail.",
                answer="Detailed walkthrough of single and double tree rotations.",
            ),
        ],
        quiz=[
            MCQItem(
                question=f"Initial quiz Q{i}: Which invariant holds for balanced tree rule {i}?",
                options=["A", "B", "C", "D"],
                correct_index=0,
                explanation=f"Grounded explanation {i}.",
            )
            for i in range(1, 4)
        ],
    )

    refill_pass_1 = QuestionTopUp(
        exam_questions=[
            # Near-duplicate of existing 2M question (should be ignored)
            ExamQuestion(
                marks=2,
                question="Define balance factor of a node in AVL tree?",
                answer="Duplicate answer.",
            ),
            ExamQuestion(marks=2, question="State the height bound of an AVL tree.", answer="O(log n)."),
            ExamQuestion(marks=2, question="What triggers an LL rotation?", answer="Left-left insertion imbalance."),
            ExamQuestion(marks=5, question="Describe BST deletion cases with examples.", answer="Leaf, one-child, two-child."),
            ExamQuestion(marks=5, question="Compare single vs double AVL rotations.", answer="One vs two pointer updates."),
            ExamQuestion(marks=10, question="Compare BST, AVL, and linear scan performance.", answer="Full trade-off analysis."),
        ],
        quiz=[
            # Exact duplicate of Initial quiz Q1 (should be ignored)
            MCQItem(
                question="Initial quiz Q1: Which invariant holds for balanced tree rule 1?",
                options=["A", "B", "C", "D"],
                correct_index=0,
                explanation="Duplicate.",
            ),
            *[
                MCQItem(
                    question=f"Refill1 MCQ {i}: What rotation fixes imbalance case {i}?",
                    options=["LL", "RR", "LR", "RL"],
                    correct_index=i % 4,
                    explanation=f"Case {i} uses the matching rotation.",
                )
                for i in range(1, 5)
            ],
        ],
    )

    refill_pass_2 = QuestionTopUp(
        exam_questions=[
            ExamQuestion(marks=2, question="When does an LR double rotation occur?", answer="Left child's right subtree grows."),
            ExamQuestion(marks=5, question="Illustrate RR rotation step-by-step.", answer="Promote right child as new root."),
            ExamQuestion(marks=5, question="Explain why AVL trees rebalance after insertion.", answer="To preserve O(log n) lookup."),
            ExamQuestion(marks=10, question="Derive O(log n) search bound from Fibonacci tree minimum nodes.", answer="Minimum nodes grow exponentially."),
            ExamQuestion(marks=10, question="Walk through inserting sorted keys 10..60 into an AVL tree.", answer="Multiple RR rotations keep height logarithmic."),
            ExamQuestion(marks=10, question="Discuss space overhead of storing balance factors per node.", answer="Two bits or integer height field per node."),
        ],
        quiz=[
            MCQItem(
                question=f"Refill2 MCQ {i}: Which property applies to node rotation step {i}?",
                options=["Option 1", "Option 2", "Option 3", "Option 4"],
                correct_index=2,
                explanation=f"Refill2 explanation {i}.",
            )
            for i in range(1, 4)
        ],
    )

    calls: list[type] = []

    def fake_gen(*, system_prompt, user_prompt, response_model, **kwargs):
        calls.append(response_model)
        assert kwargs.get("max_output_tokens") == DEFAULT_MAX_OUTPUT_TOKENS
        if response_model is LecturePack:
            return initial_underfilled
        if response_model is QuestionTopUp:
            if calls.count(QuestionTopUp) == 1:
                return refill_pass_1
            return refill_pass_2
        raise AssertionError(f"Unexpected model: {response_model}")

    with patch("app.services.generator.generate_structured_json", side_effect=fake_gen):
        result = generate_lecture_pack(short_text)

    assert calls == [LecturePack, QuestionTopUp, QuestionTopUp]
    assert sum(1 for q in result.exam_questions if q.marks == 2) >= MIN_EXAM_2M
    assert sum(1 for q in result.exam_questions if q.marks == 5) >= MIN_EXAM_5M
    assert sum(1 for q in result.exam_questions if q.marks == 10) >= MIN_EXAM_10M
    assert len(result.quiz) >= MIN_QUIZ_MCQS
    # Ordered 2M -> 5M -> 10M
    marks_sequence = [q.marks for q in result.exam_questions]
    assert marks_sequence == sorted(marks_sequence)
    # Near-duplicate in pass 1 must not appear twice
    bf_2m_questions = [
        q
        for q in result.exam_questions
        if q.marks == 2 and "balance factor" in q.question.lower()
    ]
    assert len(bf_2m_questions) == 1
    assert all(q.answer != "Duplicate answer." for q in result.exam_questions)


def test_map_reduce_refill_uses_extract_context() -> None:
    """Long-lecture Map-Reduce mode runs QuestionTopUp refill using chunk extracts if under-filled."""
    sentence = "Backpropagation propagates gradients through layered neural weights cleanly. "
    long_transcript = sentence * 800  # > 6000 words

    underfilled_reduce = LecturePack(
        short_summary="Short summary.",
        detailed_summary="Detailed summary.",
        structured_notes_markdown="# Notes\n- Chain rule computes gradients.",
        exam_questions=[
            ExamQuestion(marks=2, question="Define chain rule in backprop.", answer="Product of local derivatives."),
            ExamQuestion(marks=5, question="Explain forward vs backward pass.", answer="Activations forward, gradients backward."),
            ExamQuestion(marks=10, question="Derive weight update for an MLP layer.", answer="Chain rule over loss and activations."),
        ],
        quiz=[
            MCQItem(
                question="What computes parameter gradients in neural nets?",
                options=["Backprop", "K-Means", "PCA", "Dijkstra"],
                correct_index=0,
                explanation="Backpropagation uses reverse-mode autodiff.",
            )
        ],
    )

    full_top_up = QuestionTopUp(
        exam_questions=[
            *[ExamQuestion(marks=2, question=f"MR 2M #{i}: Term {i}", answer=f"Ans {i}") for i in range(1, 5)],
            *[ExamQuestion(marks=5, question=f"MR 5M #{i}: Concept {i}", answer=f"Ans {i}") for i in range(1, 5)],
            *[ExamQuestion(marks=10, question=f"MR 10M #{i}: Derivation {i}", answer=f"Ans {i}") for i in range(1, 5)],
        ],
        quiz=[
            MCQItem(
                question=f"MR MCQ #{i}: Backprop step {i}?",
                options=["A", "B", "C", "D"],
                correct_index=1,
                explanation=f"Exp {i}",
            )
            for i in range(1, 10)
        ],
    )

    seen_models: list[type] = []

    def fake_gen(*, system_prompt, user_prompt, response_model, **kwargs):
        seen_models.append(response_model)
        if response_model is ChunkExtract:
            return ChunkExtract(key_points=["Chain rule"], definitions=["Gradient"], concepts=["Backprop"])
        if response_model is LecturePack:
            return underfilled_reduce
        assert "Chain rule" in user_prompt
        return full_top_up

    with patch("app.services.generator.generate_structured_json", side_effect=fake_gen):
        result = generate_lecture_pack(long_transcript)

    assert QuestionTopUp in seen_models
    assert sum(1 for q in result.exam_questions if q.marks == 2) >= MIN_EXAM_2M
    assert sum(1 for q in result.exam_questions if q.marks == 5) >= MIN_EXAM_5M
    assert sum(1 for q in result.exam_questions if q.marks == 10) >= MIN_EXAM_10M
    assert len(result.quiz) >= MIN_QUIZ_MCQS


def test_max_output_tokens_forwarded_to_gemini_and_groq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify max_output_tokens is configured on Gemini and max_tokens on Groq fallback."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeGeminiKeyForTokenTest123")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_FakeGroqKeyForTokenTest123")
    get_settings.cache_clear()

    expected_pack = LecturePack.model_validate(_sample_lecture_pack_dict())
    fake_gemini = MagicMock()
    fake_gemini.models.generate_content.return_value = SimpleNamespace(
        parsed=expected_pack,
        text=expected_pack.model_dump_json(),
    )

    try:
        with patch("app.services.llm.genai.Client", return_value=fake_gemini):
            generate_structured_json(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt="Summarize.",
                response_model=LecturePack,
                max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
            )
        gemini_cfg = fake_gemini.models.generate_content.call_args.kwargs["config"]
        assert gemini_cfg.max_output_tokens == DEFAULT_MAX_OUTPUT_TOKENS

        fake_gemini_fail = MagicMock()
        fake_gemini_fail.models.generate_content.side_effect = TimeoutError("429")
        captured_groq: dict = {}

        def fake_groq_post(self, url, headers=None, json=None):
            captured_groq.update(json or {})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": expected_pack.model_dump_json()}}]},
                request=httpx.Request("POST", url),
            )

        with (
            patch("app.services.llm.genai.Client", return_value=fake_gemini_fail),
            patch.object(httpx.Client, "post", new=fake_groq_post),
            patch("app.services.llm.time.sleep"),
        ):
            generate_structured_json(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt="Summarize.",
                response_model=LecturePack,
                max_attempts=1,
                max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
            )
        assert captured_groq["max_tokens"] == GROQ_MAX_OUTPUT_TOKENS
    finally:
        get_settings.cache_clear()


def test_no_hardcoded_gemini_2_5_flash_and_ordered_fallback_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """gemini-3.5-flash-lite is primary with zero hardcoded 2.5-flash fallbacks; 404/429 steps through configured list."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeGeminiKeyPrimary123")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey123")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_FakeGroqKeyFallback123")
    monkeypatch.setenv(
        "LLM_FALLBACK_MODELS",
        "openrouter:meta-llama/llama-3.3-70b-instruct:free,groq:openai/gpt-oss-20b",
    )
    get_settings.cache_clear()

    expected_pack = LecturePack.model_validate(_sample_lecture_pack_dict())
    seen_gemini_models: list[str] = []
    seen_http_calls: list[tuple[str, str]] = []

    def fake_gemini_404(*, model, contents, config):
        seen_gemini_models.append(model)
        raise RuntimeError("404 NOT_FOUND: model unavailable")

    fake_gemini_client = MagicMock()
    fake_gemini_client.models.generate_content.side_effect = fake_gemini_404

    def fake_http_post(self, url, headers=None, json=None):
        seen_http_calls.append((url, json["model"]))
        if url == OPENROUTER_CHAT_COMPLETIONS_URL:
            return httpx.Response(
                429,
                text='{"error":{"message":"Rate limit exceeded on free tier"}}',
                request=httpx.Request("POST", url),
            )
        assert url == GROQ_CHAT_COMPLETIONS_URL
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": expected_pack.model_dump_json()}}]},
            request=httpx.Request("POST", url),
        )

    try:
        settings_obj = get_settings()
        assert settings_obj.gemini_primary_model == "gemini-3.5-flash-lite"
        fallbacks = settings_obj.parsed_llm_fallback_models()
        assert all("gemini-2.5-flash" not in model_id for _, model_id in fallbacks)
        assert fallbacks == [
            ("openrouter", OPENROUTER_FREE_MODEL),
            ("groq", GROQ_MODEL),
        ]

        with (
            patch("app.services.llm.genai.Client", return_value=fake_gemini_client),
            patch.object(httpx.Client, "post", new=fake_http_post),
            patch("app.services.llm.time.sleep"),
        ):
            result = generate_structured_json(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt="Summarize lecture.",
                response_model=LecturePack,
                max_attempts=2,
                base_delay=0.1,
            )
    finally:
        get_settings.cache_clear()

    assert result == expected_pack
    assert seen_gemini_models == ["gemini-3.5-flash-lite"]
    assert seen_http_calls == [
        (OPENROUTER_CHAT_COMPLETIONS_URL, OPENROUTER_FREE_MODEL),
        (OPENROUTER_CHAT_COMPLETIONS_URL, OPENROUTER_FREE_MODEL),
        (GROQ_CHAT_COMPLETIONS_URL, GROQ_MODEL),
    ]


def test_groq_429_parses_try_again_delay_and_compacts_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Groq 429 parses 'Please try again in Xs' and strips schema descriptions."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeGeminiKey429Test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_FakeGroqKey429Test")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_MODELS", raising=False)
    get_settings.cache_clear()

    expected_pack = LecturePack.model_validate(_sample_lecture_pack_dict())
    fake_gemini = MagicMock()
    fake_gemini.models.generate_content.side_effect = TimeoutError("503 UNAVAILABLE")

    seen_systems: list[str] = []
    sleep_calls: list[float] = []
    groq_calls = 0

    def fake_post(self, url, headers=None, json=None):
        nonlocal groq_calls
        groq_calls += 1
        seen_systems.append(json["messages"][0]["content"])
        if groq_calls == 1:
            return httpx.Response(
                429,
                text='{"error":{"message":"Rate limit reached ... Please try again in 14.5s."}}',
                request=httpx.Request("POST", url),
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": expected_pack.model_dump_json()}}]},
            request=httpx.Request("POST", url),
        )

    try:
        with (
            patch("app.services.llm.genai.Client", return_value=fake_gemini),
            patch.object(httpx.Client, "post", new=fake_post),
            patch("app.services.llm.time.sleep", side_effect=sleep_calls.append),
        ):
            result = generate_structured_json(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt="Summarize.",
                response_model=LecturePack,
                max_attempts=2,
                base_delay=0.5,
            )
    finally:
        get_settings.cache_clear()

    assert result == expected_pack
    assert '"description"' not in seen_systems[0]
    # Gemini attempt backoff (0.5) + Groq parsed '14.5s + 1.0s buffer' = 15.5s
    assert sleep_calls == [0.5, 15.5]


def test_chunk_extract_normalization_and_validation_repair(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """ChunkExtract normalizes code fences, dict items, and triggers repair retry on bad JSON."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeGeminiRepairKey123")
    get_settings.cache_clear()

    # 1. Direct normalization of messy LLM object structures
    normalized = ChunkExtract.model_validate(
        {
            "key_points": "- First point\n- Second point",
            "definitions": [{"term": "RAG", "definition": "Retrieval-Augmented Generation"}],
            "topics": ["Vector search", "Embeddings"],
            "unexpected_extra_field": "should be ignored safely",
        }
    )
    assert normalized.key_points == ["First point", "Second point"]
    assert normalized.definitions == ["RAG: Retrieval-Augmented Generation"]
    assert normalized.concepts == ["Vector search", "Embeddings"]

    # 2. Repair retry when Gemini first returns invalid non-JSON prose, then fenced JSON
    calls: list[str] = []
    fenced_valid = (
        "Here is the output:\n```json\n"
        + json.dumps(
            {
                "key_points": ["Gradient descent updates weights."],
                "definitions": [{"term": "Learning rate", "definition": "Step size"}],
            }
        )
        + "\n```"
    )

    def fake_generate_content(*, model, contents, config):
        calls.append(contents)
        if len(calls) == 1:
            return SimpleNamespace(parsed=None, text="NOT_JSON_AT_ALL")
        return SimpleNamespace(parsed=None, text=fenced_valid)

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = fake_generate_content
    caplog.set_level(logging.WARNING)

    try:
        with (
            patch("app.services.llm.genai.Client", return_value=fake_client),
            patch("app.services.llm.time.sleep"),
        ):
            result = generate_structured_json(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt="Extract key points from PRIVATE_TRANSCRIPT_SECRET.",
                response_model=ChunkExtract,
                max_attempts=2,
                base_delay=0.1,
            )
    finally:
        get_settings.cache_clear()

    assert len(calls) == 2
    assert "REPAIR INSTRUCTION" in calls[1]
    assert result.key_points == ["Gradient descent updates weights."]
    assert result.definitions == ["Learning rate: Step size"]
    assert result.concepts == []
    assert "provider=gemini model=gemini-3.5-flash-lite" in caplog.text
    assert "AIzaFakeGeminiRepairKey123" not in caplog.text
    assert "PRIVATE_TRANSCRIPT_SECRET" not in caplog.text
