"""Subprocess bridge to the compiled chimera-render Rust binary."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from chimera_cover._proc import run_streaming_subprocess
from chimera_cover.ir import SongIR

_PROGRESS_RE = re.compile(r"^progress (\d+) (\d+)$")


class RenderError(RuntimeError):
    """Raised when chimera-render cannot be found, fails, or times out."""


def find_renderer() -> Path:
    """Locate the compiled chimera-render binary."""
    repo_root = Path(__file__).resolve().parents[2]
    for profile in ("release", "debug"):
        candidate = repo_root / "target" / profile / "chimera-render"
        if candidate.is_file():
            return candidate
    on_path = shutil.which("chimera-render")
    if on_path:
        return Path(on_path)
    raise FileNotFoundError(
        "chimera-render binary not found. Build it with: cargo build --release --locked"
    )


def render_request_file(
    request_path: str | Path,
    out_wav: str | Path,
    *,
    tele_path: str | Path | None = None,
    float_pcm: bool = False,
    timeout_sec: float = 600.0,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Execute chimera-render on an existing RenderRequest JSON file."""
    req_file = Path(request_path)
    if not req_file.is_file():
        raise RenderError(f"render request file does not exist: {req_file}")

    renderer = find_renderer()
    out_file = Path(out_wav)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(renderer), str(req_file), str(out_file)]
    if tele_path is not None:
        tele_file = Path(tele_path)
        tele_file.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--tele", str(tele_file)])
    if float_pcm:
        cmd.append("--float")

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
            raise RenderError(f"chimera-render timed out after {timeout_sec}s") from exc

        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RenderError(f"chimera-render failed: {detail}")
        return out_file

    cmd.append("--progress")
    err_lines: list[str] = []

    def _on_line(line: str) -> None:
        match = _PROGRESS_RE.match(line.strip())
        if match is not None:
            on_progress(int(match.group(1)), int(match.group(2)))
        elif line.strip():
            err_lines.append(line.strip())

    try:
        res = run_streaming_subprocess(
            cmd,
            stream="stderr",
            timeout_sec=timeout_sec,
            on_line=_on_line,
        )
    except subprocess.TimeoutExpired as exc:
        raise RenderError(f"chimera-render timed out after {timeout_sec}s") from exc

    if res.returncode != 0:
        detail = "\n".join(err_lines).strip() or res.other_output.strip() or f"exit code {res.returncode}"
        raise RenderError(f"chimera-render failed: {detail}")
    return out_file


def render_song_ir(
    song_ir: SongIR,
    out_wav: str | Path,
    *,
    tele_path: str | Path | None = None,
    float_pcm: bool = False,
    keep_request_path: str | Path | None = None,
    timeout_sec: float = 600.0,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Validate a SongIR, export its RenderRequest JSON, and render via chimera-render."""
    payload = json.dumps(song_ir.to_render_request(), ensure_ascii=False)
    if keep_request_path is not None:
        req_file = Path(keep_request_path)
        req_file.parent.mkdir(parents=True, exist_ok=True)
        req_file.write_text(payload, encoding="utf-8")
        return render_request_file(
            req_file,
            out_wav,
            tele_path=tele_path,
            float_pcm=float_pcm,
            timeout_sec=timeout_sec,
            on_progress=on_progress,
        )

    with tempfile.TemporaryDirectory(prefix="chimera_render_") as tmp_dir:
        req_file = Path(tmp_dir) / "render_request.json"
        req_file.write_text(payload, encoding="utf-8")
        return render_request_file(
            req_file,
            out_wav,
            tele_path=tele_path,
            float_pcm=float_pcm,
            timeout_sec=timeout_sec,
            on_progress=on_progress,
        )
