"""Export utilities for LectureLens: PDF, UTF-8 TXT, and edge-tts audio summaries."""

import asyncio
import concurrent.futures
import os
import re
from pathlib import Path

import edge_tts
from fpdf import FPDF

DEFAULT_TTS_VOICE = "en-US-AriaNeural"

_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2022": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2192": "->",
        "\u2190": "<-",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2260": "!=",
    }
)


def _find_unicode_font() -> Path | None:
    """Locate a standard TrueType Unicode font if available on the host OS."""
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    if os.name == "nt":
        win_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        candidates.extend(
            [
                win_dir / "arial.ttf",
                win_dir / "segoeui.ttf",
                win_dir / "calibri.ttf",
            ]
        )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _sanitize_latin1(text: str) -> str:
    """Normalize punctuation and strip unsupported glyphs when using core PDF fonts."""
    normalized = text.translate(_UNICODE_REPLACEMENTS)
    return normalized.encode("latin-1", errors="replace").decode("latin-1")


def _strip_inline_markdown(text: str) -> str:
    """Strip common inline markdown decorators (**bold**, *italic*, `code`) for clean text."""
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    cleaned = re.sub(r"__(.+?)__", r"\1", cleaned)
    cleaned = re.sub(r"`(.+?)`", r"\1", cleaned)
    return cleaned


def export_pdf(
    lecture_title: str,
    content_markdown: str,
    output_path: str | Path | None = None,
) -> bytes:
    """Render lecture title and Markdown notes into a clean downloadable PDF."""
    title = (lecture_title or "Lecture Notes").strip()
    markdown = (content_markdown or "").strip()

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    unicode_font = _find_unicode_font()
    use_unicode = False
    font_family = "Helvetica"
    if unicode_font is not None:
        try:
            pdf.add_font("LectureFont", "", str(unicode_font))
            pdf.add_font("LectureFont", "B", str(unicode_font))
            font_family = "LectureFont"
            use_unicode = True
        except Exception:
            font_family = "Helvetica"
            use_unicode = False

    def _prep(value: str) -> str:
        return value if use_unicode else _sanitize_latin1(value)

    def _write_block(height: float, text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, height, _prep(text), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font_family, "B", 18)
    _write_block(10, title)
    pdf.ln(2)
    pdf.set_draw_color(180, 180, 180)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(5)

    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            pdf.ln(3)
            continue

        heading_match = re.match(r"^(#{1,3})\s+(.*)$", line.strip())
        if heading_match:
            level = len(heading_match.group(1))
            heading_text = _strip_inline_markdown(heading_match.group(2))
            size = {1: 15, 2: 13, 3: 11}[level]
            pdf.ln(2)
            pdf.set_font(font_family, "B", size)
            _write_block(7, heading_text)
            pdf.ln(1)
            continue

        bullet_match = re.match(r"^\s*[-*]\s+(.*)$", line)
        if bullet_match:
            bullet_text = _strip_inline_markdown(bullet_match.group(1))
            pdf.set_font(font_family, "", 11)
            _write_block(6, f"  - {bullet_text}")
            continue

        pdf.set_font(font_family, "", 11)
        _write_block(6, _strip_inline_markdown(line))

    pdf_bytes = bytes(pdf.output())

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(pdf_bytes)

    return pdf_bytes


def export_txt(
    lecture_title: str,
    content: str,
    output_path: str | Path | None = None,
) -> str:
    """Format lecture notes/content as UTF-8 plain text and optionally save to disk."""
    title = (lecture_title or "Lecture Notes").strip()
    body = (content or "").strip()
    underline = "=" * len(title)
    text_output = f"{title}\n{underline}\n\n{body}\n"

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text_output, encoding="utf-8")

    return text_output


async def generate_audio_summary_async(
    text: str,
    output_path: str | Path,
    voice: str = DEFAULT_TTS_VOICE,
) -> str:
    """Asynchronously synthesize speech audio summary using edge-tts."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Cannot generate audio summary from empty text.")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    communicator = edge_tts.Communicate(cleaned, voice=voice)
    await communicator.save(str(target))
    return str(target)


def generate_audio_summary(
    text: str,
    output_path: str | Path,
    voice: str = DEFAULT_TTS_VOICE,
) -> str:
    """Synchronously synthesize an MP3 audio summary using edge-tts."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Cannot generate audio summary from empty text.")

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            generate_audio_summary_async(cleaned, output_path, voice=voice)
        )

    # Run in a dedicated thread if called inside an already-running event loop
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            asyncio.run,
            generate_audio_summary_async(cleaned, output_path, voice=voice),
        )
        return future.result()
