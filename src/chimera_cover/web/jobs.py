"""Subprocess-backed JobRunner with process-group cancellation and async SSE fanout."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sys
import tempfile
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from chimera_cover.models import download_model
from chimera_cover.pipeline import (
    PipelineCancelledError,
    PipelineEvent,
    prepare_cover,
    remix_cover,
    run_cover_pipeline,
    run_stage,
    synthesize_cover,
)
from chimera_cover.ui import sanitize_text
from chimera_cover.web.config import (
    parse_cover_config,
    parse_prepare_config,
    parse_remix_config,
    parse_synthesize_config,
)

JOB_EVENT_PREFIX = "__CHIMERA_JOB_EVENT__:"
DEFAULT_JOB_TIMEOUT_SEC = 1800.0
CANCEL_GRACE_SEC = 3.0
MAX_EVENT_HISTORY = 200
MAX_RETAINED_JOBS = 32
_MAX_STDERR_BYTES = 32_768

HEAVY_JOB_KINDS = frozenset({"cover", "prepare", "synthesize", "stage"})
MIX_JOB_KINDS = frozenset({"remix", "remux"})
MODEL_JOB_KINDS = frozenset({"model_download"})
ALL_JOB_KINDS = HEAVY_JOB_KINDS | MIX_JOB_KINDS | MODEL_JOB_KINDS
TERMINAL_JOB_STATUSES = frozenset({"done", "failed", "cancelled"})


class JobError(RuntimeError):
    """Base error raised by the Web Studio job runner."""


class JobConflictError(JobError):
    """Raised when a mutually exclusive job slot is already occupied."""


class JobNotFoundError(JobError):
    """Raised when a requested job ID does not exist."""


def _slot_for_kind(kind: str) -> str:
    if kind in HEAVY_JOB_KINDS:
        return "ml"
    if kind in MIX_JOB_KINDS:
        return "mix"
    if kind in MODEL_JOB_KINDS:
        return "model"
    raise JobError(f"unsupported job kind: {kind!r}")


@dataclass(slots=True)
class JobSnapshot:
    """JSON-serializable status snapshot for one background job."""

    job_id: str
    kind: str
    slot: str
    status: str = "queued"
    run_id: str | None = None
    stage: str | None = None
    message: str = ""
    done: float | None = None
    total: float | None = None
    cached_stages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class _JobRecord:
    snapshot: JobSnapshot
    tmp_dir: Path
    proc: asyncio.subprocess.Process | None = None
    task: asyncio.Task[None] | None = None
    cancel_requested: bool = False
    history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=MAX_EVENT_HISTORY))
    subscribers: set[asyncio.Queue[dict[str, Any] | None]] = field(default_factory=set)


def _build_job_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("MALLOC_ARENA_MAX", "2")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _default_worker_cmd(req_path: Path) -> list[str]:
    return [sys.executable, "-m", "chimera_cover.web.jobs", "--job-worker", str(req_path)]


async def _terminate_process_group(
    proc: asyncio.subprocess.Process | None,
    *,
    grace_sec: float = CANCEL_GRACE_SEC,
) -> None:
    if proc is None or proc.returncode is not None:
        return
    for sig, wait_sec in ((signal.SIGTERM, grace_sec), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        except OSError:
            try:
                proc.terminate() if sig == signal.SIGTERM else proc.kill()
            except ProcessLookupError:
                return
        try:
            await asyncio.wait_for(proc.wait(), timeout=wait_sec)
            return
        except asyncio.TimeoutError:
            pass


class JobRunner:
    """Manage subprocess-isolated pipeline, mix, and model-download jobs."""

    def __init__(
        self,
        *,
        worker_cmd_factory: Callable[[Path], list[str]] | None = None,
        timeout_sec: float = DEFAULT_JOB_TIMEOUT_SEC,
        cancel_grace_sec: float = CANCEL_GRACE_SEC,
    ) -> None:
        self._worker_cmd_factory = worker_cmd_factory or _default_worker_cmd
        self._timeout_sec = float(timeout_sec)
        self._cancel_grace_sec = float(cancel_grace_sec)
        self._lock: asyncio.Lock | None = None
        self._jobs: OrderedDict[str, _JobRecord] = OrderedDict()

    def _get_lock(self) -> asyncio.Lock:
        # Bind lazily inside the active ASGI event loop.
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def has_active_workspace_job(self) -> bool:
        return any(
            rec.snapshot.slot in ("ml", "mix") and rec.snapshot.status not in TERMINAL_JOB_STATUSES
            for rec in self._jobs.values()
        )

    def active_job_ids(self) -> list[str]:
        return [jid for jid, rec in self._jobs.items() if rec.snapshot.status not in TERMINAL_JOB_STATUSES]

    def list_jobs(self) -> list[dict[str, Any]]:
        return [rec.snapshot.to_dict() for rec in reversed(self._jobs.values())]

    def get_job(self, job_id: str) -> dict[str, Any]:
        rec = self._jobs.get(job_id)
        if rec is None:
            raise JobNotFoundError(f"unknown job_id: {job_id!r}")
        return rec.snapshot.to_dict()

    def _prune_finished(self) -> None:
        while len(self._jobs) > MAX_RETAINED_JOBS:
            evict_id = next(
                (jid for jid, r in self._jobs.items() if r.snapshot.status in TERMINAL_JOB_STATUSES and not r.subscribers),
                None,
            )
            if evict_id is None:
                break
            self._jobs.pop(evict_id, None)

    def _push_event(self, rec: _JobRecord, event_name: str, payload: dict[str, Any]) -> None:
        frame = {"event": event_name, "data": payload}
        rec.history.append(frame)
        for q in list(rec.subscribers):
            q.put_nowait(frame)

    def _close_subscribers(self, rec: _JobRecord) -> None:
        for q in list(rec.subscribers):
            q.put_nowait(None)

    async def submit(self, kind: str, payload: dict[str, Any], *, run_id: str | None = None) -> dict[str, Any]:
        """Validate slot concurrency, spawn a subprocess job, and start monitoring."""
        slot = _slot_for_kind(kind)
        async with self._get_lock():
            for rec in self._jobs.values():
                if rec.snapshot.status in TERMINAL_JOB_STATUSES:
                    continue
                if rec.snapshot.slot == slot or {slot, rec.snapshot.slot} == {"ml", "mix"}:
                    raise JobConflictError(
                        f"cannot start {kind!r} while {rec.snapshot.kind!r} ({rec.snapshot.job_id}) is running"
                    )

            job_id = uuid.uuid4().hex
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"chimera-job-{job_id[:8]}-"))
            req_path = tmp_dir / "request.json"
            req_path.write_text(json.dumps({"job_id": job_id, "kind": kind, **payload}, ensure_ascii=False), encoding="utf-8")

            snap = JobSnapshot(
                job_id=job_id,
                kind=kind,
                slot=slot,
                status="running",
                run_id=run_id,
                message=f"Starting {kind}",
                started_at=time.time(),
            )
            rec = _JobRecord(snapshot=snap, tmp_dir=tmp_dir)
            self._jobs[job_id] = rec
            self._prune_finished()

            try:
                proc = await asyncio.create_subprocess_exec(
                    *self._worker_cmd_factory(req_path),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                    env=_build_job_env(),
                )
            except BaseException as exc:
                snap.status = "failed"
                snap.error = sanitize_text(exc)
                snap.finished_at = time.time()
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

            rec.proc = proc
            self._push_event(rec, "status", snap.to_dict())
            rec.task = asyncio.create_task(self._monitor_job(rec))
            return snap.to_dict()

    async def _monitor_job(self, rec: _JobRecord) -> None:
        proc = rec.proc
        assert proc is not None
        stderr_chunks: list[bytes] = []
        stderr_total = 0

        async def _read_stdout() -> None:
            assert proc.stdout is not None
            while raw_line := await proc.stdout.readline():
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not text.startswith(JOB_EVENT_PREFIX):
                    continue
                try:
                    evt = json.loads(text[len(JOB_EVENT_PREFIX) :])
                except json.JSONDecodeError:
                    continue
                if isinstance(evt, dict):
                    self._apply_worker_event(rec, evt)

        async def _read_stderr() -> None:
            nonlocal stderr_total
            assert proc.stderr is not None
            while chunk := await proc.stderr.read(4096):
                if stderr_total < _MAX_STDERR_BYTES:
                    keep = chunk[: _MAX_STDERR_BYTES - stderr_total]
                    stderr_chunks.append(keep)
                    stderr_total += len(keep)

        timed_out = False
        try:
            await asyncio.wait_for(asyncio.gather(_read_stdout(), _read_stderr(), proc.wait()), timeout=self._timeout_sec)
        except asyncio.TimeoutError:
            timed_out = True
            await _terminate_process_group(proc, grace_sec=self._cancel_grace_sec)
        except asyncio.CancelledError:
            rec.cancel_requested = True
            await _terminate_process_group(proc, grace_sec=self._cancel_grace_sec)
            raise
        finally:
            shutil.rmtree(rec.tmp_dir, ignore_errors=True)

        snap = rec.snapshot
        snap.finished_at = time.time()
        if rec.cancel_requested:
            snap.status, snap.message, snap.error = "cancelled", "Cancelled by user", None
            self._push_event(rec, "cancelled", snap.to_dict())
        elif timed_out:
            snap.status = "failed"
            snap.error = snap.message = f"job timed out after {self._timeout_sec:.0f}s"
            self._push_event(rec, "error", snap.to_dict())
        elif proc.returncode == 0 and snap.status != "failed":
            snap.status = "done"
            snap.message = snap.message or f"{snap.kind} complete"
            self._push_event(rec, "done", snap.to_dict())
        else:
            snap.status = "failed"
            if not snap.error:
                stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
                detail = sanitize_text(stderr_text[-400:]) if stderr_text else f"exit code {proc.returncode}"
                snap.error = f"{snap.kind} failed: {detail}"
            snap.message = snap.error
            self._push_event(rec, "error", snap.to_dict())

        self._close_subscribers(rec)

    def _apply_worker_event(self, rec: _JobRecord, evt: dict[str, Any]) -> None:
        snap = rec.snapshot
        kind = str(evt.get("kind", "progress"))
        stage, msg = evt.get("stage"), evt.get("message")
        if isinstance(stage, str) and stage:
            snap.stage = stage
        if isinstance(msg, str) and msg:
            snap.message = msg
        if evt.get("done") is not None:
            snap.done = float(evt["done"])
        if evt.get("total") is not None:
            snap.total = float(evt["total"])

        if kind == "stage_cached" and isinstance(stage, str) and stage not in snap.cached_stages:
            snap.cached_stages.append(stage)
        elif kind == "warning" and isinstance(msg, str) and msg:
            snap.warnings.append(msg)
        elif kind == "job_result" and isinstance(evt.get("result"), dict):
            res = evt["result"]
            snap.result = res
            if isinstance(res.get("cached_stages"), list):
                snap.cached_stages = [str(s) for s in res["cached_stages"]]
            if isinstance(res.get("warnings"), list):
                snap.warnings = [str(w) for w in res["warnings"]]
        elif kind == "job_error":
            snap.status = "failed"
            snap.error = sanitize_text(evt.get("error", "job failed"))

        self._push_event(rec, kind, snap.to_dict())

    async def cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel an active job by terminating its entire POSIX process group."""
        rec = self._jobs.get(job_id)
        if rec is None:
            raise JobNotFoundError(f"unknown job_id: {job_id!r}")
        if rec.snapshot.status in TERMINAL_JOB_STATUSES:
            return rec.snapshot.to_dict()

        rec.cancel_requested = True
        await _terminate_process_group(rec.proc, grace_sec=self._cancel_grace_sec)
        if rec.task is not None:
            try:
                await rec.task
            except asyncio.CancelledError:
                pass
        return rec.snapshot.to_dict()

    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        """Yield buffered and live job event dicts until the job reaches a terminal state."""
        rec = self._jobs.get(job_id)
        if rec is None:
            raise JobNotFoundError(f"unknown job_id: {job_id!r}")

        history_copy = list(rec.history)
        if rec.snapshot.status in TERMINAL_JOB_STATUSES:
            for frame in history_copy or [{"event": "status", "data": rec.snapshot.to_dict()}]:
                yield frame
            return

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        rec.subscribers.add(queue)
        try:
            for frame in history_copy:
                yield frame
            while (item := await queue.get()) is not None:
                yield item
        finally:
            rec.subscribers.discard(queue)

    async def shutdown(self) -> None:
        for jid in self.active_job_ids():
            try:
                await self.cancel(jid)
            except JobNotFoundError:
                pass


def _emit_worker_event(kind: str, **fields: Any) -> None:
    print(f"{JOB_EVENT_PREFIX}{json.dumps({'kind': kind, **fields}, ensure_ascii=False)}", flush=True)


def _on_pipeline_event(evt: PipelineEvent) -> None:
    _emit_worker_event(evt.kind, stage=evt.stage, message=evt.message, done=evt.done, total=evt.total)


def _run_job_request(req: dict[str, Any]) -> dict[str, Any]:
    kind = str(req["kind"])
    models_dir = Path(req["models_dir"]) if req.get("models_dir") else None

    if kind == "model_download":
        model_id = str(req["model_id"])
        dest = download_model(
            model_id,
            models_dir=models_dir,
            force=bool(req.get("force", False)),
            on_progress=lambda d, t: _emit_worker_event("progress", stage="models", message=f"Downloading {model_id}", done=d, total=t),
            on_status=lambda s: _emit_worker_event("step", stage="models", message=f"{model_id}: {s}"),
        )
        return {"model_id": model_id, "path": str(dest)}

    work_dir = Path(req["work_dir"])
    input_media = Path(req["input_media"]) if req.get("input_media") else None
    use_cache = bool(req.get("use_cache", True))

    if kind == "cover":
        if input_media is None:
            raise ValueError("cover job requires input_media")
        cfg = parse_cover_config(req.get("prepare"), req.get("synthesize"), models_dir)
        res = run_cover_pipeline(input_media, work_dir, config=cfg, use_cache=use_cache, on_event=_on_pipeline_event)
        return {
            "work_dir": str(res.work_dir),
            "resolved_language": res.prepare.resolved_language,
            "cached_stages": list(res.cached_stages),
            "warnings": list(res.warnings),
            "elapsed_sec": round(res.elapsed_sec, 3),
        }

    if kind == "prepare":
        if input_media is None:
            raise ValueError("prepare job requires input_media")
        res = prepare_cover(
            input_media,
            work_dir,
            config=parse_prepare_config(req.get("prepare"), models_dir),
            use_cache=use_cache,
            on_event=_on_pipeline_event,
        )
        return {
            "work_dir": str(res.work_dir),
            "resolved_language": res.resolved_language,
            "cached_stages": list(res.cached_stages),
            "warnings": list(res.warnings),
            "elapsed_sec": round(res.elapsed_sec, 3),
        }

    if kind == "synthesize":
        res = synthesize_cover(
            work_dir,
            config=parse_synthesize_config(req.get("synthesize"), models_dir),
            use_cache=use_cache,
            on_event=_on_pipeline_event,
        )
        return {"work_dir": str(res.work_dir), "cached_stages": list(res.cached_stages), "elapsed_sec": round(res.elapsed_sec, 3)}

    if kind in ("remix", "remux"):
        res = remix_cover(
            work_dir,
            config=parse_remix_config(req.get("remix"), force_remux=(kind == "remux")),
            use_cache=use_cache,
            on_event=_on_pipeline_event,
        )
        return {
            "work_dir": str(res.work_dir),
            "cached_stages": list(res.cached_stages),
            "remuxed_mp4": res.remuxed_mp4_path is not None,
            "elapsed_sec": round(res.elapsed_sec, 3),
        }

    if kind == "stage":
        cfg = parse_cover_config(req.get("prepare"), req.get("synthesize"), models_dir)
        res = run_stage(
            input_media,
            work_dir,
            str(req["target_stage"]),
            config=cfg,
            use_cache=use_cache,
            on_event=_on_pipeline_event,
        )
        return {
            "work_dir": str(res.work_dir),
            "target_stage": res.target_stage,
            "resolved_language": res.resolved_language,
            "cached_stages": list(res.cached_stages),
            "warnings": list(res.warnings),
            "elapsed_sec": round(res.elapsed_sec, 3),
        }

    raise ValueError(f"unsupported job kind: {kind!r}")


def _job_worker_main(argv: Sequence[str]) -> int:
    if len(argv) != 2 or argv[0] != "--job-worker":
        print("usage: python -m chimera_cover.web.jobs --job-worker <request.json>", file=sys.stderr)
        return 2
    try:
        req = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        if not isinstance(req, dict):
            raise ValueError("job request JSON must be an object")
        _emit_worker_event("job_result", result=_run_job_request(req))
        return 0
    except PipelineCancelledError:
        return 130
    except Exception as exc:
        _emit_worker_event("job_error", error=sanitize_text(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(_job_worker_main(sys.argv[1:]))
