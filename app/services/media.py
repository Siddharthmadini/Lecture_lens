"""Media validation, FFmpeg audio extraction, chunking, and cleanup utilities."""

import html
import ipaddress
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import docx
import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from app.config import get_settings

logger = logging.getLogger(__name__)

ALLOWED_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".m4a", ".mp4", ".mkv", ".webm"}
)
ALLOWED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".txt", ".md", ".csv"}
)
YOUTUBE_VIDEO_HOSTS: frozenset[str] = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "vimeo.com",
        "www.vimeo.com",
        "player.vimeo.com",
        "dailymotion.com",
        "www.dailymotion.com",
    }
)
GOOGLE_DRIVE_HOSTS: frozenset[str] = frozenset({"drive.google.com", "docs.google.com"})
SINGLE_CHUNK_MAX_BYTES: int = 22 * 1024 * 1024
MAX_DOCUMENT_BYTES: int = 50 * 1024 * 1024
MAX_WEBPAGE_BYTES: int = 10 * 1024 * 1024
MAX_REDIRECTS: int = 5
URL_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)
DEFAULT_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class UrlAccessError(ValueError):
    """Raised when a URL is private, permission-denied, DRM-protected, or blocked."""


def _resolve_binary(name: str) -> str:
    """Locate an external binary (ffmpeg/ffprobe) on PATH or WinGet Links."""
    found = shutil.which(name)
    if found:
        return found

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            winget_link = (
                Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
            )
            if winget_link.is_file():
                return str(winget_link)

            packages_dir = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            if packages_dir.is_dir():
                for candidate in packages_dir.glob(f"Gyan.FFmpeg*/**/{name}.exe"):
                    if candidate.is_file():
                        return str(candidate)

    raise RuntimeError(
        f"Required binary '{name}' was not found on PATH. "
        "Please install FFmpeg (including ffprobe) and ensure it is on PATH."
    )


def _run_subprocess(cmd: list[str], error_prefix: str) -> subprocess.CompletedProcess[str]:
    """Run an external command and raise ValueError on non-zero exit."""
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"{error_prefix}: failed to execute {cmd[0]}: {exc}") from exc

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise ValueError(
            f"{error_prefix}: {detail or f'{cmd[0]} exited with code {result.returncode}'}"
        )
    return result


def validate_media_file(
    input_path: str | Path,
    max_upload_mb: int | None = None,
) -> Path:
    """Validate file existence, extension, size limit, and media stream readability."""
    path = Path(input_path)
    if not path.exists() or not path.is_file():
        raise ValueError(f"Media file does not exist: {path}")

    ext = path.suffix.lower()
    if ext not in ALLOWED_MEDIA_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_MEDIA_EXTENSIONS))
        raise ValueError(
            f"Unsupported media extension '{ext or '<none>'}'. Allowed extensions: {allowed}"
        )

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Media file is empty (0 bytes): {path.name}")

    limit_mb = max_upload_mb if max_upload_mb is not None else get_settings().max_upload_mb
    max_bytes = limit_mb * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise ValueError(
            f"Media file '{path.name}' ({size_mb:.2f} MB) exceeds MAX_UPLOAD_MB ({limit_mb} MB)."
        )

    ffprobe_bin = _resolve_binary("ffprobe")
    probe_result = _run_subprocess(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-show_entries",
            "format=format_name,duration",
            "-of",
            "json",
            str(path),
        ],
        error_prefix=f"Corrupted or invalid media file '{path.name}'",
    )

    try:
        metadata = json.loads(probe_result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Corrupted or invalid media file '{path.name}': unreadable probe metadata"
        ) from exc

    streams = metadata.get("streams") or []
    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
    if not streams or not has_audio:
        raise ValueError(
            f"Media file '{path.name}' does not contain a readable audio stream."
        )

    return path


def extract_audio(input_path: str | Path, output_dir: str | Path) -> str:
    """Extract mono 16kHz 48kbps MP3 audio from a validated media file via FFmpeg."""
    source_path = validate_media_file(input_path)

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"{source_path.stem}_{uuid.uuid4().hex[:8]}.mp3"

    ffmpeg_bin = _resolve_binary("ffmpeg")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "48k",
        "-compression_level",
        "0",
        "-f",
        "mp3",
        str(output_path),
    ]

    try:
        _run_subprocess(
            cmd,
            error_prefix=f"Failed to extract audio from '{source_path.name}'",
        )
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    if not output_path.exists() or output_path.stat().st_size <= 0:
        output_path.unlink(missing_ok=True)
        raise ValueError(
            f"FFmpeg produced an empty audio file for '{source_path.name}'."
        )

    return str(output_path)


def get_audio_duration(audio_path: str | Path) -> float:
    """Return audio duration in seconds using ffprobe."""
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise ValueError(f"Audio file does not exist: {path}")

    ffprobe_bin = _resolve_binary("ffprobe")
    result = _run_subprocess(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        error_prefix=f"Failed to probe duration for '{path.name}'",
    )

    raw_duration = (result.stdout or "").strip()
    try:
        duration = float(raw_duration)
    except ValueError as exc:
        raise ValueError(
            f"Unable to parse duration for '{path.name}': {raw_duration!r}"
        ) from exc

    if duration <= 0.0:
        raise ValueError(f"Audio file '{path.name}' has invalid duration ({duration}s).")

    return duration


def split_audio_into_chunks(
    audio_path: str | Path,
    chunk_minutes: int = 12,
    overlap_seconds: float = 5,
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Split audio >= 22 MB into overlapping MP3 chunks; otherwise return a single chunk."""
    if chunk_minutes <= 0:
        raise ValueError("chunk_minutes must be greater than 0.")
    if overlap_seconds < 0:
        raise ValueError("overlap_seconds must be non-negative.")

    chunk_duration = float(chunk_minutes * 60)
    if overlap_seconds >= chunk_duration:
        raise ValueError("overlap_seconds must be smaller than chunk_minutes * 60.")

    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise ValueError(f"Audio file does not exist: {path}")

    total_duration = get_audio_duration(path)
    file_size = path.stat().st_size

    if file_size < SINGLE_CHUNK_MAX_BYTES:
        return [{"path": str(path), "offset_seconds": 0.0}]

    chunk_dir = Path(output_dir) if output_dir is not None else path.parent
    chunk_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = _resolve_binary("ffmpeg")
    step = chunk_duration - float(overlap_seconds)
    chunks: list[dict[str, Any]] = []
    created_paths: list[str] = []

    start = 0.0
    index = 0
    try:
        while start < total_duration:
            chunk_path = chunk_dir / f"{path.stem}_chunk_{index:03d}_{uuid.uuid4().hex[:6]}.mp3"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{chunk_duration:.3f}",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "48k",
                "-f",
                "mp3",
                str(chunk_path),
            ]
            _run_subprocess(
                cmd,
                error_prefix=f"Failed to create audio chunk {index} for '{path.name}'",
            )
            if not chunk_path.exists() or chunk_path.stat().st_size <= 0:
                raise ValueError(f"FFmpeg produced an empty chunk at offset {start:.3f}s.")

            chunk_str = str(chunk_path)
            created_paths.append(chunk_str)
            chunks.append({"path": chunk_str, "offset_seconds": round(start, 3)})

            if start + chunk_duration >= total_duration:
                break
            start += step
            index += 1
    except Exception:
        cleanup_files(created_paths)
        raise

    return chunks


def cleanup_files(paths: Sequence[str | Path]) -> int:
    """Immediately remove temporary media and chunk files, returning count deleted."""
    deleted = 0
    for item in paths:
        if not item:
            continue
        path = Path(item)
        try:
            if path.exists() and path.is_file():
                path.unlink()
                deleted += 1
        except OSError as exc:
            logger.warning("Failed to delete temporary file %s: %s", path, exc)
    return deleted


# ---------------------------------------------------------------------------
# SSRF Protection & Multi-Source URL Ingestion
# ---------------------------------------------------------------------------


NAT64_WELL_KNOWN_NETWORK = ipaddress.ip_network("64:ff9b::/96")
NAT64_LOCAL_USE_NETWORK = ipaddress.ip_network("64:ff9b:1::/48")
METADATA_IPV4_NETWORK = ipaddress.ip_network("169.254.0.0/16")


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address is private, loopback, link-local, metadata, or reserved."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        # Always keep local-use NAT64 prefix (RFC 8215) blocked
        if ip_obj in NAT64_LOCAL_USE_NETWORK:
            return True

        # Unwrap RFC 6052 well-known NAT64 addresses (64:ff9b::/96) to their embedded IPv4
        if ip_obj in NAT64_WELL_KNOWN_NETWORK:
            embedded_ipv4 = ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF)
            return _is_blocked_ip(embedded_ipv4)

        # Unwrap IPv4-mapped IPv6 addresses (e.g., ::ffff:127.0.0.1, ::ffff:10.0.0.1)
        if ip_obj.ipv4_mapped is not None:
            return _is_blocked_ip(ip_obj.ipv4_mapped)

    if isinstance(ip_obj, ipaddress.IPv4Address):
        if ip_obj in METADATA_IPV4_NETWORK or not ip_obj.is_global:
            return True

    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_safe_url(url: str) -> str:
    """Validate HTTP(S) URL format and block private/loopback/link-local SSRF targets."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("URL must not be empty.")

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise ValueError(
            f"Invalid URL scheme '{scheme or '<none>'}'. Only http:// and https:// URLs are allowed."
        )

    hostname = parsed.hostname.strip().lower().rstrip(".")
    if (
        hostname == "localhost"
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise ValueError(f"Blocked internal or local hostname: '{hostname}'.")

    # Reject literal private/loopback/link-local IP addresses immediately
    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_blocked_ip(literal_ip):
            raise ValueError(f"Blocked private or non-routable IP address: '{hostname}'.")
        return cleaned

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    if not addr_infos:
        raise ValueError(f"Could not resolve hostname '{hostname}'.")

    for info in addr_infos:
        raw_ip = info[4][0].split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        if _is_blocked_ip(resolved_ip):
            raise ValueError(
                f"Blocked URL resolving to private or non-routable IP ({raw_ip})."
            )

    return cleaned


def classify_url(url: str) -> str:
    """Classify a validated HTTP(S) URL into google_drive, youtube, document, media, or webpage."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host in GOOGLE_DRIVE_HOSTS:
        return "google_drive"
    if host in YOUTUBE_VIDEO_HOSTS or host.endswith(".youtube.com"):
        return "youtube"

    ext = Path(unquote(parsed.path)).suffix.lower()
    if ext in ALLOWED_DOCUMENT_EXTENSIONS:
        return "document"
    if ext in ALLOWED_MEDIA_EXTENSIONS:
        return "media"
    return "webpage"


def _extract_filename_from_disposition(header_value: str | None) -> str | None:
    """Extract filename from a Content-Disposition header if present."""
    if not header_value:
        return None
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', header_value, re.IGNORECASE)
    if match:
        return Path(unquote(match.group(1).strip())).name
    return None


def _stream_download_with_ssrf_checks(
    start_url: str,
    dest_path: Path,
    *,
    max_bytes: int,
    drive_mode: bool = False,
) -> dict[str, Any]:
    """Stream-download an HTTP(S) URL with per-hop SSRF redirect validation and size caps."""
    current_url = validate_safe_url(start_url)
    headers = {"User-Agent": DEFAULT_BROWSER_USER_AGENT}

    with httpx.Client(timeout=URL_TIMEOUT, follow_redirects=False, headers=headers) as client:
        for _hop in range(MAX_REDIRECTS + 1):
            with client.stream("GET", current_url) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("Location")
                    if not location:
                        raise ValueError("Remote server returned a redirect without a Location header.")
                    next_url = urljoin(current_url, location)
                    if drive_mode and "accounts.google.com" in (urlparse(next_url).hostname or "").lower():
                        raise UrlAccessError(
                            "Google Drive link is private or requires sign-in. "
                            "Please set sharing to 'Anyone with the link' and retry."
                        )
                    current_url = validate_safe_url(next_url)
                    continue

                if response.status_code in {401, 403}:
                    if drive_mode:
                        raise UrlAccessError(
                            "Google Drive file is private or permission-denied. "
                            "Please set sharing to 'Anyone with the link' and retry."
                        )
                    raise UrlAccessError(
                        f"Remote server denied access (HTTP {response.status_code})."
                    )

                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise ValueError(
                        f"Failed to fetch URL (HTTP {exc.response.status_code})."
                    ) from exc

                content_length = response.headers.get("Content-Length")
                if content_length:
                    try:
                        if int(content_length) > max_bytes:
                            limit_mb = max_bytes / (1024 * 1024)
                            raise ValueError(
                                f"Remote content exceeds size limit ({limit_mb:.0f} MB)."
                            )
                    except ValueError as exc:
                        if "size limit" in str(exc):
                            raise

                total_bytes = 0
                try:
                    with dest_path.open("wb") as out_file:
                        for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                limit_mb = max_bytes / (1024 * 1024)
                                raise ValueError(
                                    f"Remote content exceeds size limit ({limit_mb:.0f} MB)."
                                )
                            out_file.write(chunk)
                except Exception:
                    dest_path.unlink(missing_ok=True)
                    raise

                if total_bytes <= 0:
                    dest_path.unlink(missing_ok=True)
                    raise ValueError("Remote URL returned an empty response (0 bytes).")

                return {
                    "final_url": current_url,
                    "content_type": (response.headers.get("Content-Type") or "").split(";")[0].strip().lower(),
                    "filename": _extract_filename_from_disposition(
                        response.headers.get("Content-Disposition")
                    ),
                    "size_bytes": total_bytes,
                }

    dest_path.unlink(missing_ok=True)
    raise ValueError(f"Too many redirects (exceeded {MAX_REDIRECTS} hops).")


def _extract_text_from_document(file_path: Path, ext: str) -> str:
    """Extract clean text from .pdf, .docx, .txt, .md, or .csv files."""
    ext_lower = ext.lower()
    if ext_lower == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages if p).strip()
    elif ext_lower == ".docx":
        doc = docx.Document(str(file_path))
        parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n\n".join(parts).strip()
    else:
        text = file_path.read_text(encoding="utf-8", errors="replace").strip()

    if not text:
        raise ValueError(
            f"No readable text could be extracted from '{file_path.name}'."
        )
    return text


def _extract_text_from_html(html: str, fallback_title: str) -> tuple[str, str]:
    """Extract main readable article text and title from an HTML webpage."""
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        title = str(og_title["content"]).strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)

    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "svg", "form"]):
        tag.decompose()

    main_node = soup.find("main") or soup.find("article")
    target_node = main_node if main_node and len(main_node.get_text(strip=True)) >= 120 else (soup.body or soup)

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in target_node.get_text("\n").splitlines()
    ]
    cleaned_lines = [line for line in lines if line]
    text = "\n".join(cleaned_lines).strip()

    if len(text) < 40:
        raise ValueError(
            "Could not extract enough readable text from this webpage. "
            "It may require JavaScript login or contain no article body."
        )

    return text, (title or fallback_title)


def _resolve_google_drive_export(clean_url: str) -> tuple[str, str, str | None]:
    """Convert Google Drive/Docs/Sheets/Slides URLs into direct download/export URLs.

    Returns:
        Tuple of (download_url, default_title, forced_doc_ext).
    """
    parsed = urlparse(clean_url)
    host = (parsed.hostname or "").lower()
    path = parsed.path

    doc_match = re.search(r"/document/d/([A-Za-z0-9_-]+)", path)
    if host == "docs.google.com" and doc_match:
        file_id = doc_match.group(1)
        return (
            f"https://docs.google.com/document/d/{file_id}/export?format=txt",
            "Google Doc Lecture",
            ".txt",
        )

    sheet_match = re.search(r"/spreadsheets/d/([A-Za-z0-9_-]+)", path)
    if host == "docs.google.com" and sheet_match:
        file_id = sheet_match.group(1)
        return (
            f"https://docs.google.com/spreadsheets/d/{file_id}/export?format=csv",
            "Google Sheet Data",
            ".csv",
        )

    slides_match = re.search(r"/presentation/d/([A-Za-z0-9_-]+)", path)
    if host == "docs.google.com" and slides_match:
        file_id = slides_match.group(1)
        return (
            f"https://docs.google.com/presentation/d/{file_id}/export/txt",
            "Google Slides Lecture",
            ".txt",
        )

    drive_match = re.search(r"/file/d/([A-Za-z0-9_-]+)", path)
    file_id = drive_match.group(1) if drive_match else parse_qs(parsed.query).get("id", [None])[0]
    if file_id:
        return (
            f"https://drive.google.com/uc?export=download&id={file_id}",
            "Google Drive File",
            None,
        )

    raise ValueError(
        "Unsupported Google Drive URL format. Please paste a shared file, Doc, Sheet, or Slides link."
    )


def _ingest_google_drive(
    clean_url: str,
    target_dir: Path,
    limit_mb: int,
) -> dict[str, Any]:
    """Ingest a public Google Drive file or Google Doc/Sheet/Slides link."""
    download_url, default_title, forced_ext = _resolve_google_drive_export(clean_url)
    download_id = uuid.uuid4().hex[:12]
    temp_path = target_dir / f"gdrive_{download_id}.bin"

    try:
        meta = _stream_download_with_ssrf_checks(
            download_url,
            temp_path,
            max_bytes=limit_mb * 1024 * 1024,
            drive_mode=True,
        )
        content_type = meta["content_type"]
        filename = meta["filename"]
        ext = forced_ext or (Path(filename).suffix.lower() if filename else "")

        if content_type == "text/html" or ext in {".html", ".htm"}:
            html_snippet = temp_path.read_text(encoding="utf-8", errors="replace")
            lower_html = html_snippet.lower()
            if any(
                marker in lower_html
                for marker in (
                    "you need access",
                    "request access",
                    "accounts.google.com",
                    "sign in to continue",
                    "serviceLogin".lower(),
                )
            ):
                raise UrlAccessError(
                    "Google Drive file is private or permission-denied. "
                    "Set sharing to 'Anyone with the link' and try again."
                )

            # Handle Google Drive large-file virus scan confirmation token if present
            confirm_match = re.search(r"confirm=([0-9A-Za-z_\-]+)", html_snippet)
            uuid_match = re.search(r'name="uuid"\s+value="([^"]+)"', html_snippet)
            if confirm_match or uuid_match:
                sep = "&" if "?" in download_url else "?"
                confirmed_url = download_url
                if confirm_match:
                    confirmed_url += f"{sep}confirm={confirm_match.group(1)}"
                    sep = "&"
                if uuid_match:
                    confirmed_url += f"{sep}uuid={uuid_match.group(1)}"
                temp_path.unlink(missing_ok=True)
                meta = _stream_download_with_ssrf_checks(
                    confirmed_url,
                    temp_path,
                    max_bytes=limit_mb * 1024 * 1024,
                    drive_mode=True,
                )
                content_type = meta["content_type"]
                filename = meta["filename"]
                ext = forced_ext or (Path(filename).suffix.lower() if filename else "")
            else:
                text, page_title = _extract_text_from_html(html_snippet, default_title)
                temp_path.unlink(missing_ok=True)
                return {
                    "source_type": "google_drive",
                    "kind": "text",
                    "text": text,
                    "title": page_title,
                }

        title = (Path(filename).stem if filename else default_title) or default_title
        if ext in ALLOWED_MEDIA_EXTENSIONS or content_type.startswith(("audio/", "video/")):
            final_ext = ext if ext in ALLOWED_MEDIA_EXTENSIONS else ".mp4"
            media_path = target_dir / f"gdrive_{download_id}{final_ext}"
            temp_path.replace(media_path)
            return {
                "source_type": "google_drive",
                "kind": "media",
                "file_path": str(media_path),
                "title": title,
            }

        if ext in ALLOWED_DOCUMENT_EXTENSIONS or content_type in {
            "application/pdf",
            "text/plain",
            "text/markdown",
            "text/csv",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }:
            doc_ext = ext
            if not doc_ext:
                doc_ext = {
                    "application/pdf": ".pdf",
                    "text/csv": ".csv",
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
                }.get(content_type, ".txt")
            text = _extract_text_from_document(temp_path, doc_ext)
            temp_path.unlink(missing_ok=True)
            return {
                "source_type": "google_drive",
                "kind": "text",
                "text": text,
                "title": title,
            }

        raise ValueError(
            f"Unsupported Google Drive file type ({content_type or ext or 'unknown'}). "
            "Supported: audio/video (.mp3, .wav, .m4a, .mp4, .mkv, .webm) and documents (.pdf, .docx, .txt, .md, Google Docs/Slides)."
        )
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _detect_ytdlp_access_error(detail: str) -> UrlAccessError | None:
    """Map DRM, 403 Forbidden, or private/login yt-dlp stderr to a clear UrlAccessError."""
    lower = (detail or "").lower()
    if any(marker in lower for marker in ("drm", "widevine", "fairplay")):
        return UrlAccessError(
            "This video is DRM-protected and cannot be downloaded. "
            "Please upload a local recording instead."
        )
    if any(
        marker in lower
        for marker in (
            "private video",
            "this video is private",
            "sign in to confirm",
            "members-only",
            "members only",
            "login required",
            "cookies-from-browser",
        )
    ):
        return UrlAccessError(
            "This video is private or requires sign-in. "
            "Please make it public/unlisted or upload a local file instead."
        )
    if "403" in lower or "forbidden" in lower:
        return UrlAccessError(
            "Video platform blocked automated download (HTTP 403 Forbidden). "
            "Please download the video/audio and upload the file directly."
        )
    return None


def _is_youtube_host(url: str) -> bool:
    """Return True if URL hostname belongs to YouTube."""
    host = (urlparse(url).hostname or "").lower()
    return host in {"youtube.com", "youtu.be"} or host.endswith(".youtube.com")


def _parse_timestamp_seconds(ts: str) -> float:
    """Parse VTT/SRT timestamp (HH:MM:SS.mmm or MM:SS.mmm) into seconds."""
    cleaned = ts.strip().replace(",", ".")
    parts = cleaned.split(":")
    if len(parts) == 3:
        hours, mins, secs = parts
        return int(hours) * 3600 + int(mins) * 60 + float(secs)
    if len(parts) == 2:
        mins, secs = parts
        return int(mins) * 60 + float(secs)
    return float(cleaned)


def _clean_caption_text(raw: str) -> str:
    """Strip VTT/HTML cue tags and collapse whitespace cleanly."""
    no_tags = re.sub(r"<[^>]+>", " ", raw)
    unescaped = html.unescape(no_tags)
    collapsed = re.sub(r"\s+", " ", unescaped).strip()
    if re.fullmatch(r"\[(?:music|applause|laughter|silence)\]", collapsed, re.IGNORECASE):
        return ""
    return collapsed


def _parse_caption_file(caption_path: Path) -> list[dict[str, Any]]:
    """Parse .json3, .vtt, or .srt subtitle files into usable transcript segments."""
    ext = caption_path.suffix.lower()
    raw = caption_path.read_text(encoding="utf-8", errors="replace")
    segments: list[dict[str, Any]] = []

    if ext == ".json3":
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return []
        for ev in payload.get("events") or []:
            segs = ev.get("segs") or []
            text = _clean_caption_text("".join(str(s.get("utf8") or "") for s in segs))
            if not text:
                continue
            start_s = max(0.0, float(ev.get("tStartMs", 0)) / 1000.0)
            dur_ms = ev.get("dDurationMs")
            end_s = start_s + (float(dur_ms) / 1000.0 if dur_ms is not None else 2.0)
            if segments and segments[-1]["text"] == text:
                continue
            segments.append({"start": round(start_s, 3), "end": round(max(start_s, end_s), 3), "text": text})
        return segments

    # VTT / SRT fallback parser
    cue_re = re.compile(
        r"((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
    )
    lines = raw.splitlines()
    idx = 0
    recent_lines: list[str] = []
    while idx < len(lines):
        match = cue_re.search(lines[idx])
        if not match:
            idx += 1
            continue
        start_s = max(0.0, _parse_timestamp_seconds(match.group(1)))
        end_s = max(start_s, _parse_timestamp_seconds(match.group(2)))
        idx += 1
        cue_parts: list[str] = []
        while idx < len(lines) and lines[idx].strip():
            cleaned_line = _clean_caption_text(lines[idx])
            if cleaned_line and cleaned_line not in recent_lines[-3:]:
                cue_parts.append(cleaned_line)
                recent_lines.append(cleaned_line)
            idx += 1
        text = " ".join(cue_parts).strip()
        if text and (not segments or segments[-1]["text"] != text):
            segments.append({"start": round(start_s, 3), "end": round(end_s, 3), "text": text})
    return segments


def _fetch_youtube_transcript(
    clean_url: str,
    target_dir: Path,
    language: str | None = None,
) -> dict[str, Any] | None:
    """Attempt YouTube caption/transcript extraction before downloading audio."""
    cap_id = f"cap_{uuid.uuid4().hex[:10]}"
    output_template = str(target_dir / f"{cap_id}_%(id)s.%(ext)s")
    sub_langs = f"{language}.*,{language},en.*,en" if language else "en.*,en"

    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        sub_langs,
        "--sub-format",
        "json3/vtt/srt",
        "--extractor-args",
        "youtube:player_client=android,web",
        "--user-agent",
        DEFAULT_BROWSER_USER_AGENT,
        "--retries",
        "2",
        "--no-progress",
        "--no-warnings",
        "--print-json",
        "-o",
        output_template,
        clean_url,
    ]

    try:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except OSError:
            return None

        detail = (result.stderr or result.stdout or "").strip()
        if result.returncode != 0:
            lower_detail = detail.lower()
            if any(m in lower_detail for m in ("drm", "widevine", "fairplay", "private video", "this video is private", "sign in to confirm", "members-only", "login required")):
                access_err = _detect_ytdlp_access_error(detail)
                if access_err is not None:
                    raise access_err
            return None

        metadata: dict[str, Any] = {}
        for line in reversed((result.stdout or "").splitlines()):
            stripped = line.strip()
            if stripped.startswith("{"):
                try:
                    metadata = json.loads(stripped)
                    break
                except json.JSONDecodeError:
                    continue

        caption_files = sorted(
            [
                p
                for p in target_dir.glob(f"{cap_id}_*")
                if p.suffix.lower() in {".json3", ".vtt", ".srt"}
            ],
            key=lambda p: {".json3": 0, ".vtt": 1, ".srt": 2}.get(p.suffix.lower(), 3),
        )
        for cap_file in caption_files:
            segments = _parse_caption_file(cap_file)
            full_text = " ".join(seg["text"] for seg in segments).strip()
            if segments and len(full_text.split()) >= 5:
                detected_title = str(metadata.get("title") or "").strip() or "YouTube Lecture"
                return {
                    "source_type": "youtube",
                    "kind": "text",
                    "text": full_text,
                    "segments": segments,
                    "title": detected_title,
                }
        return None
    finally:
        for leftover in target_dir.glob(f"{cap_id}_*"):
            leftover.unlink(missing_ok=True)


def _build_ytdlp_cmd(
    clean_url: str,
    output_template: str,
    limit_mb: int,
    player_client: str,
    format_selector: str = "bestaudio/best/b",
) -> list[str]:
    """Construct yt-dlp CLI arguments with YouTube 403/format mitigation and retry options."""
    return [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "-f",
        format_selector,
        "--max-filesize",
        f"{limit_mb}M",
        "--extractor-args",
        f"youtube:player_client={player_client}",
        "--user-agent",
        DEFAULT_BROWSER_USER_AGENT,
        "--retries",
        "3",
        "--fragment-retries",
        "3",
        "--no-progress",
        "--no-warnings",
        "--print-json",
        "-o",
        output_template,
        clean_url,
    ]


def _should_retry_ytdlp(detail: str) -> bool:
    """Return True if yt-dlp failed with 403 Forbidden or unavailable format."""
    lower = detail.lower()
    return (
        "403" in lower
        or "forbidden" in lower
        or "requested format is not available" in lower
    )


def _cleanup_download_prefix(target_dir: Path, download_id: str) -> None:
    """Remove any partial yt-dlp files matching download_id."""
    for leftover in target_dir.glob(f"{download_id}_*"):
        leftover.unlink(missing_ok=True)


def _download_with_ytdlp(
    clean_url: str,
    target_dir: Path,
    limit_mb: int,
) -> dict[str, Any]:
    """Download lightweight audio/media from YouTube/video links via yt-dlp."""
    download_id = uuid.uuid4().hex[:12]
    output_template = str(target_dir / f"{download_id}_%(id)s.%(ext)s")

    attempts: list[tuple[str, str]] = [
        ("android,web", "bestaudio/best/b"),
        ("tv,web", "b/best"),
        ("ios", "b/best"),
    ]

    result: subprocess.CompletedProcess[str] | None = None
    last_detail = ""

    for idx, (player_client, fmt) in enumerate(attempts):
        cmd = _build_ytdlp_cmd(
            clean_url,
            output_template,
            limit_mb,
            player_client=player_client,
            format_selector=fmt,
        )
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except OSError as exc:
            raise ValueError(f"Failed to invoke yt-dlp: {exc}") from exc

        if result.returncode == 0:
            break

        last_detail = (result.stderr or result.stdout or "").strip()
        _cleanup_download_prefix(target_dir, download_id)

        lower_detail = last_detail.lower()
        if any(marker in lower_detail for marker in ("drm", "widevine", "fairplay")):
            access_err = _detect_ytdlp_access_error(last_detail)
            assert access_err is not None
            raise access_err

        has_more_attempts = idx < len(attempts) - 1
        if has_more_attempts and _should_retry_ytdlp(last_detail):
            next_client, next_fmt = attempts[idx + 1]
            logger.warning(
                "yt-dlp failed with player_client=%s (%s); retrying with player_client=%s and -f %s.",
                player_client,
                last_detail.splitlines()[0] if last_detail else f"exit {result.returncode}",
                next_client,
                next_fmt,
            )
            continue

        access_err = _detect_ytdlp_access_error(last_detail)
        if access_err is not None:
            raise access_err

        raise ValueError(
            f"Unable to download video from URL: "
            f"{last_detail or f'yt-dlp exited with {result.returncode}'}"
        )

    assert result is not None

    metadata: dict[str, Any] = {}
    for line in reversed((result.stdout or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith("{"):
            try:
                metadata = json.loads(stripped)
                break
            except json.JSONDecodeError:
                continue

    candidate_path: Path | None = None
    requested_downloads = metadata.get("requested_downloads") or []
    if requested_downloads and isinstance(requested_downloads[0], dict):
        fp = requested_downloads[0].get("filepath")
        if fp:
            candidate_path = Path(fp)

    if candidate_path is None and metadata.get("_filename"):
        candidate_path = Path(metadata["_filename"])

    if candidate_path is None or not candidate_path.is_file():
        matches = sorted(target_dir.glob(f"{download_id}_*"))
        candidate_path = matches[0] if matches else None

    if candidate_path is None or not candidate_path.is_file():
        raise ValueError(
            "Video URL did not produce a downloadable media file "
            "(it may be private, unavailable, or exceed MAX_UPLOAD_MB)."
        )

    max_bytes = limit_mb * 1024 * 1024
    file_size = candidate_path.stat().st_size
    if file_size <= 0:
        candidate_path.unlink(missing_ok=True)
        raise ValueError("Downloaded video audio track is empty (0 bytes).")
    if file_size > max_bytes:
        candidate_path.unlink(missing_ok=True)
        raise ValueError(f"Downloaded media exceeds MAX_UPLOAD_MB ({limit_mb} MB).")

    detected_title = str(metadata.get("title") or "").strip() or candidate_path.stem
    return {
        "source_type": "youtube",
        "kind": "media",
        "file_path": str(candidate_path),
        "title": detected_title,
    }


def _ingest_direct_or_webpage(
    clean_url: str,
    source_type: str,
    target_dir: Path,
    limit_mb: int,
) -> dict[str, Any]:
    """Fetch a direct media file, direct document (.pdf/.docx/.txt/.md), or HTML webpage."""
    parsed = urlparse(clean_url)
    url_ext = Path(unquote(parsed.path)).suffix.lower()
    raw_stem = Path(unquote(parsed.path)).stem.strip()
    fallback_title = (
        raw_stem.replace("_", " ").replace("-", " ").strip()
        or parsed.hostname
        or "Imported Resource"
    )

    download_id = uuid.uuid4().hex[:12]
    temp_path = target_dir / f"url_{download_id}{url_ext or '.bin'}"
    max_bytes = (
        limit_mb * 1024 * 1024
        if source_type == "media"
        else min(MAX_DOCUMENT_BYTES, limit_mb * 1024 * 1024)
        if source_type == "document"
        else MAX_WEBPAGE_BYTES
    )

    try:
        meta = _stream_download_with_ssrf_checks(
            clean_url,
            temp_path,
            max_bytes=max_bytes,
            drive_mode=False,
        )
        content_type = meta["content_type"]
        filename = meta["filename"]
        ext = url_ext or (Path(filename).suffix.lower() if filename else "")
        title = (Path(filename).stem if filename else fallback_title) or fallback_title

        if ext in ALLOWED_MEDIA_EXTENSIONS or content_type.startswith(("audio/", "video/")):
            final_ext = ext if ext in ALLOWED_MEDIA_EXTENSIONS else ".mp4"
            final_path = target_dir / f"url_{download_id}{final_ext}"
            if temp_path != final_path:
                temp_path.replace(final_path)
            return {
                "source_type": "media",
                "kind": "media",
                "file_path": str(final_path),
                "title": title,
            }

        if ext in ALLOWED_DOCUMENT_EXTENSIONS or content_type in {
            "application/pdf",
            "text/plain",
            "text/markdown",
            "text/csv",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }:
            doc_ext = ext or {
                "application/pdf": ".pdf",
                "text/csv": ".csv",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
            }.get(content_type, ".txt")
            text = _extract_text_from_document(temp_path, doc_ext)
            temp_path.unlink(missing_ok=True)
            return {
                "source_type": "document",
                "kind": "text",
                "text": text,
                "title": title,
            }

        # Webpage HTML extraction
        html = temp_path.read_text(encoding="utf-8", errors="replace")
        temp_path.unlink(missing_ok=True)
        text, page_title = _extract_text_from_html(html, fallback_title)
        return {
            "source_type": "webpage",
            "kind": "text",
            "text": text,
            "title": page_title,
        }
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def ingest_from_url(
    url: str,
    output_dir: str | Path,
    *,
    max_upload_mb: int | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Ingest a Google Drive, YouTube/video, document, direct media, or webpage URL safely."""
    clean_url = validate_safe_url(url)
    limit_mb = max_upload_mb if max_upload_mb is not None else get_settings().max_upload_mb

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    source_type = classify_url(clean_url)
    if source_type == "google_drive":
        return _ingest_google_drive(clean_url, target_dir, limit_mb)
    if source_type == "youtube":
        if _is_youtube_host(clean_url):
            caption_result = _fetch_youtube_transcript(
                clean_url, target_dir, language=language
            )
            if caption_result is not None:
                return caption_result
        return _download_with_ytdlp(clean_url, target_dir, limit_mb)
    return _ingest_direct_or_webpage(clean_url, source_type, target_dir, limit_mb)
