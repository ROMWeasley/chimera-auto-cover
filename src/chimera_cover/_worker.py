"""Isolated worker subprocess runner, SHA-256 stage cache, and memory trimming."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from chimera_cover._proc import ProcessCancelledError, run_streaming_subprocess

CACHE_FILENAME = ".pipeline_cache.json"
CACHE_SCHEMA_VERSION = 1
DEFAULT_WORKER_TIMEOUT_SEC = 3600.0
WORKER_MALLOC_ARENA_MAX = "2"
WORKER_LRU_CACHE_CAPACITY = "64"

_EVENT_PREFIX = "@@CHIMERA_EVENT@@"
_HASH_CACHE_RACY_WINDOW_NS = 250_000_000
_HASH_CACHE_LOCK = threading.Lock()
_FILE_HASH_CACHE: dict[Path, tuple[int, int, int, int, int, str]] = {}

_WORKER_STAGES = frozenset(
    {"separate", "dereverb", "lead", "analyze", "transcribe", "align", "mix"}
)


class PipelineError(RuntimeError):
    """Raised when pipeline orchestration, caching, or worker dispatch fails."""


class PipelineCancelledError(PipelineError):
    """Raised when an active pipeline run is cancelled via should_cancel."""


def trim_process_memory() -> bool:
    """Collect Python garbage and ask glibc on Linux to return freed arenas to the OS."""
    gc.collect()
    if sys.platform != "linux":
        return False
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
        return True
    except (OSError, AttributeError):
        return False


def _hash_file_sha256(path: Path) -> str:
    """Compute a regular file's SHA-256 hex digest with stat-validated memoization."""
    resolved = path.resolve()
    try:
        st = resolved.stat()
    except OSError as exc:
        raise PipelineError(f"cannot stat cache input {resolved}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise PipelineError(f"cache input is not a regular file: {resolved}")

    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    now_ns = time.time_ns()
    with _HASH_CACHE_LOCK:
        cached = _FILE_HASH_CACHE.get(resolved)
        if cached is not None and cached[:4] == key and cached[4] >= st.st_mtime_ns:
            return cached[5]

    with resolved.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()

    if abs(now_ns - st.st_mtime_ns) >= _HASH_CACHE_RACY_WINDOW_NS:
        with _HASH_CACHE_LOCK:
            _FILE_HASH_CACHE[resolved] = (*key, now_ns, digest)
    return digest


def _json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class _StageCache:
    """JSON manifest tracking SHA-256 stage keys and output digests in work_dir."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.path = work_dir / CACHE_FILENAME
        self.stages: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict) or raw.get("schema_version") != CACHE_SCHEMA_VERSION:
            return
        stages = raw.get("stages")
        if isinstance(stages, dict):
            self.stages = {str(k): v for k, v in stages.items() if isinstance(v, dict)}

    def save(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": CACHE_SCHEMA_VERSION, "stages": self.stages}
        encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=self.work_dir, prefix=".cache_", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(encoded)
            os.replace(tmp_path, self.path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _resolve_output(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else self.work_dir / p

    def _encode_output(self, path: Path) -> str:
        resolved_work = self.work_dir.resolve()
        resolved_out = path.resolve()
        try:
            return str(resolved_out.relative_to(resolved_work))
        except ValueError:
            return str(resolved_out)

    def lookup(self, stage: str, expected_key: str) -> dict[str, Any] | None:
        entry = self.stages.get(stage)
        if not isinstance(entry, dict) or entry.get("key") != expected_key:
            return None
        outputs = entry.get("outputs")
        if not isinstance(outputs, dict) or not outputs:
            return None
        for rel_or_abs, expected_sha in outputs.items():
            if not isinstance(expected_sha, str):
                return None
            out_path = self._resolve_output(str(rel_or_abs))
            if not out_path.is_file():
                return None
            try:
                if _hash_file_sha256(out_path) != expected_sha:
                    return None
            except PipelineError:
                return None
        meta = entry.get("meta")
        return dict(meta) if isinstance(meta, dict) else {}

    def record(
        self,
        stage: str,
        key: str,
        output_paths: Sequence[Path],
        meta: dict[str, Any] | None = None,
    ) -> None:
        outputs = {self._encode_output(p): _hash_file_sha256(p) for p in output_paths}
        self.stages[stage] = {
            "key": key,
            "outputs": outputs,
            "meta": dict(meta) if meta is not None else {},
        }
        self.save()


def _build_worker_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("MALLOC_ARENA_MAX", WORKER_MALLOC_ARENA_MAX)
    env.setdefault("LRU_CACHE_CAPACITY", WORKER_LRU_CACHE_CAPACITY)
    t_str = str(threads)
    env["OMP_NUM_THREADS"] = t_str
    env["OPENBLAS_NUM_THREADS"] = t_str
    env["MKL_NUM_THREADS"] = t_str
    env["NUMEXPR_NUM_THREADS"] = t_str
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _raise_worker_error(error_type: str, message: str) -> None:
    if error_type == "ValueError":
        raise ValueError(message)
    if error_type == "OSError":
        raise OSError(message)
    if error_type == "AlignmentError":
        from chimera_cover.align import AlignmentError

        raise AlignmentError(message)
    if error_type == "AnalysisError":
        from chimera_cover.analyze import AnalysisError

        raise AnalysisError(message)
    if error_type == "IngestError":
        from chimera_cover.ingest import IngestError

        raise IngestError(message)
    if error_type == "MixError":
        from chimera_cover.mix import MixError

        raise MixError(message)
    if error_type == "ModelError":
        from chimera_cover.models import ModelError

        raise ModelError(message)
    if error_type == "PlanError":
        from chimera_cover.plan import PlanError

        raise PlanError(message)
    if error_type == "RenderError":
        from chimera_cover.render import RenderError

        raise RenderError(message)
    if error_type == "SeparationError":
        from chimera_cover.separate import SeparationError

        raise SeparationError(message)
    if error_type == "TranscribeError":
        from chimera_cover.transcribe import TranscribeError

        raise TranscribeError(message)
    raise PipelineError(message)


def _execute_worker_stage(
    stage: str,
    payload: dict[str, Any],
    *,
    on_stage: Callable[[str, str], None] | None,
    on_progress: Callable[[str, int | float, int | float], None] | None,
) -> dict[str, Any]:
    """Import only the requested stage module and execute it inside a worker subprocess."""
    if stage == "separate":
        from chimera_cover.separate import separate_audio

        res = separate_audio(
            Path(payload["audio_wav"]),
            Path(payload["work_dir"]),
            model_id=str(payload["model_id"]),
            lead_model_id=None,
            dereverb_model_id=None,
            models_dir=payload.get("models_dir"),
            overlap=float(payload["overlap"]),
            num_threads=int(payload["threads"]),
            on_stage=on_stage,
            on_progress=on_progress,
        )
        return res.to_dict()

    if stage == "dereverb":
        from chimera_cover.separate import dereverb_vocals

        res_d = dereverb_vocals(
            Path(payload["vocals_wav"]),
            Path(payload["work_dir"]),
            model_id=str(payload["model_id"]),
            models_dir=payload.get("models_dir"),
            overlap=float(payload["overlap"]),
            num_threads=int(payload["threads"]),
            on_stage=on_stage,
            on_progress=on_progress,
        )
        return res_d.to_dict()

    if stage == "lead":
        from chimera_cover.separate import isolate_lead_vocals

        res_l = isolate_lead_vocals(
            Path(payload["vocals_wav"]),
            Path(payload["work_dir"]),
            model_id=str(payload["model_id"]),
            models_dir=payload.get("models_dir"),
            overlap=float(payload["overlap"]),
            num_threads=int(payload["threads"]),
            on_stage=on_stage,
            on_progress=on_progress,
        )
        return res_l.to_dict()

    if stage == "analyze":
        from chimera_cover.analyze import analyze_vocals

        _, out_json = analyze_vocals(
            Path(payload["vocals_wav"]),
            Path(payload["work_dir"]),
            num_threads=int(payload["threads"]),
            on_stage=on_stage,
            on_progress=on_progress,
        )
        return {"analysis_path": str(out_json)}

    if stage == "transcribe":
        from chimera_cover.transcribe import transcribe_vocals

        tr_res = transcribe_vocals(
            Path(payload["vocals_wav"]),
            Path(payload["work_dir"]),
            language=str(payload["language"]),
            model_id=str(payload["model_id"]),
            vad_model=payload.get("vad_choice"),
            models_dir=payload.get("models_dir"),
            num_threads=int(payload["threads"]),
            on_stage=on_stage,
            on_progress=on_progress,
        )
        return {
            "transcript_path": str(tr_res.transcript_path) if tr_res.transcript_path is not None else None,
            "lyrics_path": str(tr_res.lyrics_path) if tr_res.lyrics_path is not None else None,
            "detected_language": tr_res.transcript.detected_language,
        }

    if stage == "align":
        from chimera_cover.align import AlignmentWindow, align_lyrics

        raw_windows = payload.get("windows")
        windows = (
            [AlignmentWindow(str(w["text"]), float(w["start_sec"]), float(w["end_sec"])) for w in raw_windows]
            if isinstance(raw_windows, list)
            else None
        )
        _, out_json = align_lyrics(
            Path(payload["vocals_wav"]),
            str(payload["lyrics_text"]),
            Path(payload["work_dir"]),
            language=str(payload["language"]),
            model_id=payload.get("model_id"),
            models_dir=payload.get("models_dir"),
            windows=windows,
            num_threads=int(payload["threads"]),
            on_stage=on_stage,
            on_progress=on_progress,
        )
        return {"alignment_path": str(out_json)}

    if stage == "mix":
        from chimera_cover.mix import MixConfig, mix_cover

        mix_progress = (
            (lambda done, total: on_progress("mix", done, total))
            if on_progress is not None
            else None
        )
        mix_res = mix_cover(
            Path(payload["vocal_wav"]),
            Path(payload["out_wav"]),
            instrumental_path=Path(payload["instrumental_wav"]) if payload.get("instrumental_wav") else None,
            reference_vocal_path=(
                Path(payload["reference_vocals_wav"]) if payload.get("reference_vocals_wav") else None
            ),
            backing_vocal_path=(
                Path(payload["backing_vocals_wav"]) if payload.get("backing_vocals_wav") else None
            ),
            config=MixConfig(**dict(payload["config"])),
            on_stage=on_stage,
            on_progress=mix_progress,
        )
        return mix_res.to_dict()

    raise PipelineError(f"unsupported worker stage: {stage!r}")


def _run_worker_stage(
    stage: str,
    payload: dict[str, Any],
    work_dir: Path,
    *,
    threads: int,
    timeout_sec: float,
    on_stage: Callable[[str, str], None] | None = None,
    on_progress: Callable[[str, int | float, int | float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run one heavy stage inside a fresh short-lived Python worker subprocess."""
    if stage not in _WORKER_STAGES:
        raise PipelineError(f"unknown worker stage: {stage!r}")

    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_dir, prefix=f".worker_{stage}_") as tmp_name:
        tmp_dir = Path(tmp_name)
        req_path = tmp_dir / "request.json"
        res_path = tmp_dir / "result.json"
        req_path.write_text(
            json.dumps({**payload, "result_path": str(res_path)}, ensure_ascii=False),
            encoding="utf-8",
        )

        def _on_line(line: str) -> None:
            if not line.startswith(_EVENT_PREFIX):
                return
            try:
                evt = json.loads(line[len(_EVENT_PREFIX) :])
            except json.JSONDecodeError:
                return
            if not isinstance(evt, dict):
                return
            kind = evt.get("type")
            if kind == "stage" and on_stage is not None:
                on_stage(str(evt.get("stage", stage)), str(evt.get("message", "")))
            elif kind == "progress" and on_progress is not None:
                on_progress(str(evt.get("stage", stage)), evt.get("done", 0), evt.get("total", 0))

        cmd = [sys.executable, "-m", "chimera_cover._worker", "--worker", stage, str(req_path)]
        try:
            proc_res = run_streaming_subprocess(
                cmd,
                stream="stdout",
                timeout_sec=timeout_sec,
                env=_build_worker_env(threads),
                on_line=_on_line,
                should_cancel=should_cancel,
            )
        except ProcessCancelledError as exc:
            raise PipelineCancelledError(str(exc)) from exc
        except subprocess.TimeoutExpired as exc:
            raise PipelineError(f"{stage} worker timed out after {timeout_sec:.0f}s") from exc

        if res_path.is_file():
            try:
                result_doc = json.loads(res_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise PipelineError(f"{stage} worker wrote invalid result JSON: {exc}") from exc
            if result_doc.get("ok") is True and isinstance(result_doc.get("data"), dict):
                return dict(result_doc["data"])
            _raise_worker_error(
                str(result_doc.get("error_type", "PipelineError")),
                str(result_doc.get("message", f"{stage} worker failed")),
            )

        detail = proc_res.other_output.strip() or f"exit code {proc_res.returncode}"
        raise PipelineError(f"{stage} worker exited unexpectedly ({proc_res.returncode}): {detail}")


def _worker_main(argv: Sequence[str]) -> int:
    if len(argv) != 3 or argv[0] != "--worker":
        print("usage: python -m chimera_cover._worker --worker <stage> <request.json>", file=sys.stderr)
        return 2

    stage, req_path = argv[1], Path(argv[2])
    payload = json.loads(req_path.read_text(encoding="utf-8"))
    res_path = Path(payload["result_path"])

    def _emit_line(doc: dict[str, Any]) -> None:
        sys.stdout.write(_EVENT_PREFIX + json.dumps(doc, ensure_ascii=True) + "\n")
        sys.stdout.flush()

    try:
        data = _execute_worker_stage(
            stage,
            payload,
            on_stage=lambda s, msg: _emit_line({"type": "stage", "stage": s, "message": msg}),
            on_progress=lambda s, d, t: _emit_line(
                {"type": "progress", "stage": s, "done": d, "total": t}
            ),
        )
    except Exception as exc:
        err_doc = {"ok": False, "error_type": type(exc).__name__, "message": str(exc)}
        res_path.write_text(json.dumps(err_doc, ensure_ascii=False), encoding="utf-8")
        return 1

    res_path.write_text(json.dumps({"ok": True, "data": data}, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_main(sys.argv[1:]))
