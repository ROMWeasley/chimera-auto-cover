"""Hardened media probing, audio extraction, and video remuxing via ffmpeg."""

from __future__ import annotations

import json
import math
import re
import shutil
import stat
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chimera_cover._proc import run_streaming_subprocess
from chimera_cover.ir import DEFAULT_SAMPLE_RATE, MAX_DURATION_SEC, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE

_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_BLOCKED_PROTOCOLS = (
    "file:",
    "concat:",
    "pipe:",
    "data:",
    "crypto:",
    "subfile:",
    "tcp:",
    "udp:",
    "rtp:",
    "rtsp:",
    "http:",
    "https:",
    "ftp:",
    "fd:",
    "cache:",
    "async:",
    "tee:",
)
_BITRATE_RE = re.compile(r"^[0-9]+[kKmM]?$")


class IngestError(RuntimeError):
    """Raised when media validation, probing, extraction, or remuxing fails."""


@dataclass(slots=True)
class MediaInfo:
    source_path: str
    duration_sec: float
    has_audio: bool
    has_video: bool
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    video_codec: str | None = None
    video_width: int | None = None
    video_height: int | None = None
    format_name: str | None = None
    file_size_bytes: int | None = None
    bit_rate: int | None = None
    audio_bit_rate: int | None = None
    video_fps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "duration_sec": self.duration_sec,
            "has_audio": self.has_audio,
            "has_video": self.has_video,
            "audio_codec": self.audio_codec,
            "audio_sample_rate": self.audio_sample_rate,
            "audio_channels": self.audio_channels,
            "video_codec": self.video_codec,
            "video_width": self.video_width,
            "video_height": self.video_height,
            "format_name": self.format_name,
            "file_size_bytes": self.file_size_bytes,
            "bit_rate": self.bit_rate,
            "audio_bit_rate": self.audio_bit_rate,
            "video_fps": self.video_fps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MediaInfo:
        return cls(
            source_path=str(data["source_path"]),
            duration_sec=float(data["duration_sec"]),
            has_audio=bool(data["has_audio"]),
            has_video=bool(data["has_video"]),
            audio_codec=data.get("audio_codec"),
            audio_sample_rate=data.get("audio_sample_rate"),
            audio_channels=data.get("audio_channels"),
            video_codec=data.get("video_codec"),
            video_width=data.get("video_width"),
            video_height=data.get("video_height"),
            format_name=data.get("format_name"),
            file_size_bytes=data.get("file_size_bytes"),
            bit_rate=data.get("bit_rate"),
            audio_bit_rate=data.get("audio_bit_rate"),
            video_fps=data.get("video_fps"),
        )


@dataclass(slots=True)
class IngestResult:
    info: MediaInfo
    audio_wav_path: Path
    media_info_path: Path


def _require_tool(name: str) -> str:
    tool = shutil.which(name)
    if not tool:
        raise IngestError(f"required tool not found on PATH: {name}")
    return tool


def _validate_input_file(path: str | Path) -> Path:
    raw = str(path)
    if not raw or "\x00" in raw:
        raise IngestError("input path must be a non-empty path without NUL bytes")
    lower = raw.lower()
    if _URL_SCHEME_RE.match(raw) or any(lower.startswith(proto) for proto in _BLOCKED_PROTOCOLS):
        raise IngestError(f"remote URLs and ffmpeg pseudo-protocols are not allowed: {raw}")

    candidate = Path(raw)
    try:
        resolved = candidate.resolve(strict=True)
        mode = resolved.stat().st_mode
    except OSError as exc:
        raise IngestError(f"input file is missing or unreadable: {raw}") from exc

    if not stat.S_ISREG(mode):
        raise IngestError(f"input path must be a regular file: {resolved}")
    return resolved


def _parse_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_optional_fps(value: Any) -> float | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw or raw in ("0/0", "N/A"):
        return None
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            num = float(num_s)
            den = float(den_s)
            if den <= 0.0:
                return None
            fps = num / den
        else:
            fps = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fps) or fps <= 0.0 or fps > 1_000.0:
        return None
    return fps


def _parse_duration(fmt: dict[str, Any], streams: list[dict[str, Any]]) -> float:
    candidates: list[Any] = [fmt.get("duration")]
    for stream in streams:
        candidates.append(stream.get("duration"))
    for raw in candidates:
        if raw is None:
            continue
        try:
            dur = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(dur) and dur > 0.0:
            return dur
    raise IngestError("could not determine a valid positive media duration")


def probe_media(
    input_path: str | Path,
    *,
    max_duration_sec: float = MAX_DURATION_SEC,
    timeout_sec: float = 30.0,
) -> MediaInfo:
    """Probe a local media file with ffprobe using a file-only protocol whitelist."""
    if not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec}")

    resolved = _validate_input_file(input_path)
    ffprobe = _require_tool("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(resolved),
    ]

    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise IngestError(f"ffprobe timed out after {timeout_sec}s") from exc

    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise IngestError(f"ffprobe failed: {detail}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise IngestError("ffprobe returned invalid JSON") from exc

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}
    duration_sec = _parse_duration(fmt, streams)
    if duration_sec > max_duration_sec:
        raise IngestError(
            f"media duration {duration_sec:.2f}s exceeds limit of {max_duration_sec:.2f}s"
        )

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    video_stream = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video"
            and int((s.get("disposition") or {}).get("attached_pic", 0) or 0) == 0
        ),
        None,
    )

    file_size_bytes: int | None = None
    try:
        file_size_bytes = resolved.stat().st_size
    except OSError:
        file_size_bytes = None

    return MediaInfo(
        source_path=str(resolved),
        duration_sec=duration_sec,
        has_audio=audio_stream is not None,
        has_video=video_stream is not None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        audio_sample_rate=_parse_optional_int(audio_stream.get("sample_rate")) if audio_stream else None,
        audio_channels=_parse_optional_int(audio_stream.get("channels")) if audio_stream else None,
        video_codec=video_stream.get("codec_name") if video_stream else None,
        video_width=_parse_optional_int(video_stream.get("width")) if video_stream else None,
        video_height=_parse_optional_int(video_stream.get("height")) if video_stream else None,
        format_name=fmt.get("format_name"),
        file_size_bytes=file_size_bytes,
        bit_rate=_parse_optional_int(fmt.get("bit_rate")),
        audio_bit_rate=_parse_optional_int(audio_stream.get("bit_rate")) if audio_stream else None,
        video_fps=(
            (
                _parse_optional_fps(video_stream.get("avg_frame_rate"))
                or _parse_optional_fps(video_stream.get("r_frame_rate"))
            )
            if video_stream
            else None
        ),
    )


def _run_ffmpeg(
    cmd: list[str],
    *,
    total_duration_sec: float,
    timeout_sec: float,
    on_progress: Callable[[float, float], None] | None,
    error_prefix: str,
) -> None:
    if on_progress is None:
        try:
            proc = subprocess.run(
                cmd,
                shell=False,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise IngestError(f"{error_prefix} timed out after {timeout_sec}s") from exc

        if proc.returncode != 0:
            detail = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise IngestError(f"{error_prefix} failed: {detail}")
        return

    # Inject -progress pipe:1 -nostats right after -loglevel error.
    progress_cmd = list(cmd)
    insert_at = 5 if len(progress_cmd) >= 5 and progress_cmd[3] == "-loglevel" else 1
    progress_cmd[insert_at:insert_at] = ["-progress", "pipe:1", "-nostats"]

    on_progress(0.0, total_duration_sec)

    def _on_line(line: str) -> None:
        if "=" not in line:
            return
        key, val = line.split("=", 1)
        if key == "out_time_us":
            if val == "N/A":
                return
            try:
                us = int(val)
            except ValueError:
                return
            if us >= 0:
                sec = min(total_duration_sec, max(0.0, us / 1_000_000.0))
                on_progress(sec, total_duration_sec)
        elif key == "progress" and val == "end":
            on_progress(total_duration_sec, total_duration_sec)

    try:
        res = run_streaming_subprocess(
            progress_cmd,
            stream="stdout",
            timeout_sec=timeout_sec,
            on_line=_on_line,
        )
    except subprocess.TimeoutExpired as exc:
        raise IngestError(f"{error_prefix} timed out after {timeout_sec}s") from exc

    if res.returncode != 0:
        detail = res.other_output.strip() or f"exit code {res.returncode}"
        raise IngestError(f"{error_prefix} failed: {detail}")


def _resolve_media_info(
    input_path: str | Path,
    *,
    media_info: MediaInfo | None,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> tuple[MediaInfo, Path]:
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")
    if media_info is None:
        info = probe_media(input_path, max_duration_sec=max_duration_sec)
        return info, Path(info.source_path)

    resolved_in = _validate_input_file(input_path)
    resolved_info = _validate_input_file(media_info.source_path)
    if resolved_in != resolved_info:
        raise IngestError(
            f"media_info.source_path ({resolved_info}) does not match input path ({resolved_in})"
        )
    if (
        isinstance(media_info.duration_sec, bool)
        or not math.isfinite(media_info.duration_sec)
        or media_info.duration_sec <= 0.0
    ):
        raise IngestError("could not determine a valid positive media duration")
    if media_info.duration_sec > max_duration_sec:
        raise IngestError(
            f"media duration {media_info.duration_sec:.2f}s exceeds limit of {max_duration_sec:.2f}s"
        )
    return media_info, resolved_in


def ingest_media(
    input_path: str | Path,
    work_dir: str | Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = 2,
    output_name: str = "audio_48k.wav",
    max_duration_sec: float = MAX_DURATION_SEC,
    timeout_sec: float = 300.0,
    media_info: MediaInfo | None = None,
    on_progress: Callable[[float, float], None] | None = None,
) -> IngestResult:
    """Extract normalized PCM float32 WAV audio and media_info.json into work_dir."""
    if not (MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE):
        raise ValueError(f"sample_rate must be within {MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE}, got {sample_rate}")
    if channels not in (1, 2):
        raise ValueError(f"channels must be 1 or 2, got {channels}")
    if not output_name or "/" in output_name or "\\" in output_name or output_name in (".", "..") or "\x00" in output_name:
        raise ValueError(f"invalid output_name: {output_name!r}")

    info, resolved_src = _resolve_media_info(
        input_path,
        media_info=media_info,
        max_duration_sec=max_duration_sec,
    )
    if not info.has_audio:
        raise IngestError(f"input media contains no audio stream: {info.source_path}")

    ffmpeg = _require_tool("ffmpeg")
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    out_wav = work_path / output_name
    media_info_path = work_path / "media_info.json"

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "2",
        "-protocol_whitelist",
        "file",
        "-i",
        str(resolved_src),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-c:a",
        "pcm_f32le",
        str(out_wav),
    ]

    _run_ffmpeg(
        cmd,
        total_duration_sec=info.duration_sec,
        timeout_sec=timeout_sec,
        on_progress=on_progress,
        error_prefix="ffmpeg ingest",
    )

    media_info_path.write_text(
        json.dumps(info.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return IngestResult(info=info, audio_wav_path=out_wav, media_info_path=media_info_path)


def remux_audio_into_video(
    source_video: str | Path,
    audio_wav: str | Path,
    out_video: str | Path,
    *,
    audio_bitrate: str = "192k",
    timeout_sec: float = 300.0,
    media_info: MediaInfo | None = None,
    on_progress: Callable[[float, float], None] | None = None,
) -> Path:
    """Remux a replacement audio track onto source_video without re-encoding video."""
    if not _BITRATE_RE.match(audio_bitrate):
        raise ValueError(f"invalid audio_bitrate: {audio_bitrate!r}")

    video_info, resolved_src = _resolve_media_info(source_video, media_info=media_info)
    if not video_info.has_video:
        raise IngestError(f"source_video contains no video stream: {video_info.source_path}")
    audio_path = _validate_input_file(audio_wav)

    ffmpeg = _require_tool("ffmpeg")
    out_path = Path(out_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "2",
        "-protocol_whitelist",
        "file",
        "-i",
        str(resolved_src),
        "-protocol_whitelist",
        "file",
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        audio_bitrate,
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_path),
    ]

    _run_ffmpeg(
        cmd,
        total_duration_sec=video_info.duration_sec,
        timeout_sec=timeout_sec,
        on_progress=on_progress,
        error_prefix="ffmpeg remux",
    )
    return out_path
