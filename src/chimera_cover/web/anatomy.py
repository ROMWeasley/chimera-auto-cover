"""Read-only, LRU-cached vocal-tract anatomy export backed by chimera-render."""

from __future__ import annotations

import json
import math
import subprocess
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from chimera_cover.render import RenderError, find_renderer
from chimera_cover.web.timeline import _is_regular_file, _read_json_dict

DEFAULT_ANATOMY_FPS = 30.0
MIN_ANATOMY_FPS = 1.0
MAX_ANATOMY_FPS = 62.5
MAX_ANATOMY_FRAMES = 2400
MAX_ANATOMY_TELE_BYTES = 64 * 1024 * 1024
ANATOMY_CACHE_MAX_ENTRIES = 12
ANATOMY_SUBPROCESS_TIMEOUT_SEC = 30.0

_CACHE_LOCK = threading.Lock()
_ANATOMY_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


def _cache_get(key: tuple[Any, ...]) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        value = _ANATOMY_CACHE.get(key)
        if value is not None:
            _ANATOMY_CACHE.move_to_end(key)
        return value


def _cache_put(key: tuple[Any, ...], value: dict[str, Any]) -> None:
    with _CACHE_LOCK:
        _ANATOMY_CACHE[key] = value
        _ANATOMY_CACHE.move_to_end(key)
        while len(_ANATOMY_CACHE) > ANATOMY_CACHE_MAX_ENTRIES:
            _ANATOMY_CACHE.popitem(last=False)


def _validate_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _read_configured_epilarynx(song_ir_path: Path | None) -> tuple[int | None, float | None]:
    if song_ir_path is None or not _is_regular_file(song_ir_path):
        return None, None
    try:
        mtime_ns = song_ir_path.stat().st_mtime_ns
    except OSError:
        return None, None
    doc = _read_json_dict(song_ir_path)
    voice = doc.get("voice") if isinstance(doc, dict) else None
    raw_epi = voice.get("epilarynx") if isinstance(voice, dict) else None
    if isinstance(raw_epi, (int, float)) and not isinstance(raw_epi, bool) and math.isfinite(float(raw_epi)):
        return mtime_ns, float(raw_epi)
    return mtime_ns, None


def build_anatomy(
    tele_path: Path,
    *,
    song_ir_path: Path | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    fps: float = DEFAULT_ANATOMY_FPS,
    max_frames: int = MAX_ANATOMY_FRAMES,
    meta_only: bool = False,
    include_grid: bool = True,
    include_scope: bool = True,
) -> dict[str, Any]:
    """Export cached, size-guarded vocal-tract anatomy JSON from a CHTL v1 telemetry file."""
    # Reject symlinks and oversized files before spawning the Rust exporter subprocess.
    if not _is_regular_file(tele_path):
        raise FileNotFoundError("telemetry file not found")

    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not (1 <= max_frames <= MAX_ANATOMY_FRAMES):
        raise ValueError(f"max_frames must be an integer in 1..{MAX_ANATOMY_FRAMES}")
    fps_val = _validate_finite_float(fps, "fps")
    if not (MIN_ANATOMY_FPS <= fps_val <= MAX_ANATOMY_FPS):
        raise ValueError(f"fps must be in [{MIN_ANATOMY_FPS}, {MAX_ANATOMY_FPS}]")

    start_val = _validate_finite_float(start_sec, "start_sec") if start_sec is not None else None
    end_val = _validate_finite_float(end_sec, "end_sec") if end_sec is not None else None
    if start_val is not None and start_val < 0.0:
        raise ValueError("start_sec must be >= 0")
    if end_val is not None and end_val < 0.0:
        raise ValueError("end_sec must be >= 0")
    if start_val is not None and end_val is not None and end_val < start_val:
        raise ValueError("end_sec must be >= start_sec")

    resolved_tele = tele_path.resolve(strict=True)
    tele_st = resolved_tele.stat()
    if tele_st.st_size > MAX_ANATOMY_TELE_BYTES:
        raise ValueError(f"telemetry file exceeds max size of {MAX_ANATOMY_TELE_BYTES} bytes")

    # Cache in memory keyed on mtime/size instead of writing cache files into the run dir,
    # keeping this endpoint strictly read-only and auto-invalidating on re-render.
    song_ir_mtime_ns, configured_epilarynx = _read_configured_epilarynx(song_ir_path)
    cache_key = (
        str(resolved_tele),
        tele_st.st_mtime_ns,
        tele_st.st_size,
        song_ir_mtime_ns,
        start_val,
        end_val,
        fps_val,
        max_frames,
        bool(meta_only),
        bool(include_grid),
        bool(include_scope),
    )
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    cmd = [
        str(find_renderer()),
        "anatomy",
        str(resolved_tele),
        "-",
        "--fps",
        str(fps_val),
        "--max-frames",
        str(max_frames),
    ]
    if start_val is not None:
        cmd.extend(["--start", str(start_val)])
    if end_val is not None:
        cmd.extend(["--end", str(end_val)])
    if meta_only:
        cmd.append("--meta-only")
    if not include_grid:
        cmd.append("--no-grid")
    if not include_scope:
        cmd.append("--no-scope")

    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=ANATOMY_SUBPROCESS_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RenderError(f"chimera-render anatomy timed out after {ANATOMY_SUBPROCESS_TIMEOUT_SEC}s") from exc

    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RenderError(f"chimera-render anatomy failed: {detail}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RenderError("chimera-render anatomy returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise RenderError("chimera-render anatomy returned unexpected payload")

    # Attach configured epilarynx as metadata without passing --epilarynx, so live
    # animated artic[13] values recorded in chimera.tele remain intact.
    if isinstance(payload.get("body"), dict):
        payload["body"]["configured_epilarynx"] = configured_epilarynx

    _cache_put(cache_key, payload)
    return payload
