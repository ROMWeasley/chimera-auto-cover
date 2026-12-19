"""Hardened 127.0.0.1-only FastAPI server for Chimera Auto-Cover Web Studio."""

from __future__ import annotations

import hmac
import json
import mimetypes
import secrets
import shutil
import stat
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from chimera_cover import __version__
from chimera_cover.ingest import IngestError
from chimera_cover.mix import MixError
from chimera_cover.models import ModelError, get_model_spec, list_models, model_local_status, verify_model
from chimera_cover.pipeline import (
    PIPELINE_STAGES,
    PipelineError,
    preflight_cover,
    preflight_prepare,
    preflight_synthesize,
)
from chimera_cover.plan import PlanError
from chimera_cover.render import RenderError, find_renderer
from chimera_cover.ui import sanitize_text
from chimera_cover.web.config import (
    parse_cover_config,
    parse_prepare_config,
    parse_remix_config,
    parse_synthesize_config,
)
from chimera_cover.web.anatomy import (
    DEFAULT_ANATOMY_FPS,
    MAX_ANATOMY_FPS,
    MAX_ANATOMY_FRAMES,
    MIN_ANATOMY_FPS,
)
from chimera_cover.web.jobs import JobConflictError, JobError, JobNotFoundError, JobRunner
from chimera_cover.web.workspace import DEFAULT_MAX_UPLOAD_MIB, WorkspaceManager, sanitize_upload_filename

SESSION_COOKIE_NAME = "chimera_session"
_MIB_BYTES = 1024 * 1024
_STREAM_CHUNK_BYTES = 65_536

_STRICT_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; "
    "img-src 'self' blob:; media-src 'self'; connect-src 'self'; "
    "font-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)
_FALLBACK_INDEX_HTML = (
    "<!doctype html>\n<html lang=\"en\">\n"
    "<head><meta charset=\"utf-8\"><title>Chimera Auto-Cover Studio</title></head>\n"
    "<body><h1>Chimera Auto-Cover Web Studio API</h1>"
    "<p>Backend active on 127.0.0.1. Frontend UI arrives in Step 7b.</p></body>\n</html>\n"
)
_DOMAIN_ERRORS = (ValueError, IngestError, PlanError, MixError, RenderError, PipelineError, ModelError, JobError)


@dataclass(frozen=True, slots=True)
class WebConfig:
    """Validated runtime settings for the loopback-only Web Studio server."""

    host: str = "127.0.0.1"
    port: int = 8765
    work_dir: Path | None = None
    models_dir: Path | None = None
    max_upload_mib: int = DEFAULT_MAX_UPLOAD_MIB
    static_dir: Path | None = None

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mib * _MIB_BYTES

    def validate(self) -> None:
        if self.host != "127.0.0.1":
            raise ValueError(f"Web Studio binds strictly to 127.0.0.1, got {self.host!r}")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not (1 <= self.port <= 65535):
            raise ValueError(f"port must be an integer in 1..65535, got {self.port!r}")
        if isinstance(self.max_upload_mib, bool) or not isinstance(self.max_upload_mib, int) or self.max_upload_mib < 1:
            raise ValueError(f"max_upload_mib must be an integer >= 1, got {self.max_upload_mib!r}")


class WebServerState:
    """In-memory session secrets, workspace manager, and subprocess job runner."""

    def __init__(
        self,
        config: WebConfig,
        *,
        worker_cmd_factory: Callable[[Path], list[str]] | None = None,
    ) -> None:
        self.config = config
        self.launch_token = secrets.token_urlsafe(32)
        self.session_cookie_value = secrets.token_urlsafe(32)
        self.api_token = secrets.token_urlsafe(32)
        self.workspace = WorkspaceManager(config.work_dir, models_dir=config.models_dir)
        self.jobs = JobRunner(worker_cmd_factory=worker_cmd_factory)

    @property
    def launch_url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}/?token={self.launch_token}"


class _StrictEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobCreateRequest(_StrictEnvelope):
    kind: Literal["cover", "prepare", "synthesize", "remix", "remux", "stage", "model_download"]
    target_stage: str | None = None
    model_id: str | None = None
    force: bool = False
    use_cache: bool = True
    prepare: dict[str, Any] = Field(default_factory=dict)
    synthesize: dict[str, Any] = Field(default_factory=dict)
    remix: dict[str, Any] = Field(default_factory=dict)


class PreflightRequest(_StrictEnvelope):
    kind: Literal["cover", "prepare", "synthesize"] = "cover"
    prepare: dict[str, Any] = Field(default_factory=dict)
    synthesize: dict[str, Any] = Field(default_factory=dict)


class LyricsUpdateRequest(_StrictEnvelope):
    text: str


class ModelDownloadRequest(_StrictEnvelope):
    force: bool = False


def _apply_security_headers(response: Response) -> Response:
    response.headers["Content-Security-Policy"] = _STRICT_CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    return response


def _parse_single_byte_range(header: str, file_size: int) -> tuple[int, int] | None:
    """Parse RFC 9110 single byte-range header; return inclusive (start, end) or None."""
    spec = header.strip()
    if not spec.lower().startswith("bytes=") or file_size <= 0:
        return None
    part = spec[6:].strip()
    if not part or "," in part or "-" not in part:
        return None

    start_s, end_s = (s.strip() for s in part.split("-", 1))
    try:
        if not start_s:
            suffix = int(end_s)
            return (max(0, file_size - suffix), file_size - 1) if suffix > 0 else None
        start = int(start_s)
        if not (0 <= start < file_size):
            return None
        if not end_s:
            return start, file_size - 1
        end = int(end_s)
        return (start, min(end, file_size - 1)) if end >= start else None
    except ValueError:
        return None


def _iter_file_range(path: Path, start: int, length: int) -> Iterator[bytes]:
    remaining = length
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0 and (chunk := handle.read(min(_STREAM_CHUNK_BYTES, remaining))):
            remaining -= len(chunk)
            yield chunk


def _resolve_static_asset(static_dir: Path, asset_path: str) -> Path:
    if not static_dir.is_dir() or not asset_path or "\\" in asset_path or "\x00" in asset_path:
        raise FileNotFoundError("asset not found")
    parts = [p for p in asset_path.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise FileNotFoundError("asset not found")
    base = static_dir.resolve(strict=True)
    candidate = base.joinpath(*parts)
    st = candidate.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise FileNotFoundError("asset not found")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(base):
        raise FileNotFoundError("asset not found")
    return resolved


def _model_summary_dict(model_id: str, models_dir: Path | None) -> dict[str, Any]:
    spec = get_model_spec(model_id)
    local_status, dest = model_local_status(model_id, models_dir=models_dir, verify_hashes=False)
    return {
        "model_id": spec.model_id,
        "stage": spec.stage,
        "filename": spec.filename,
        "is_bundle": spec.is_bundle,
        "size_bytes": sum(f.size_bytes for f in spec.iter_files()),
        "status": local_status,
        "local_path": str(dest) if local_status == "installed" else None,
        "attribution": spec.attribution,
        "license_note": spec.license_note,
        "usage_caveat": spec.usage_caveat,
    }


def _domain_status_code(exc: Exception) -> int:
    if isinstance(exc, (JobNotFoundError, FileNotFoundError)):
        return status.HTTP_404_NOT_FOUND
    if isinstance(exc, JobConflictError):
        return status.HTTP_409_CONFLICT
    if isinstance(exc, ModelError) and "unknown model" in str(exc).lower():
        return status.HTTP_404_NOT_FOUND
    return status.HTTP_400_BAD_REQUEST


def create_app(
    config: WebConfig | None = None,
    *,
    _worker_cmd_factory: Callable[[Path], list[str]] | None = None,
) -> FastAPI:
    """Create the hardened FastAPI application for the local Web Studio."""
    cfg = config or WebConfig()
    cfg.validate()
    static_dir = cfg.static_dir if cfg.static_dir is not None else (Path(__file__).resolve().parent / "static")
    state = WebServerState(cfg, worker_cmd_factory=_worker_cmd_factory)

    allowed_hosts = {f"127.0.0.1:{cfg.port}", f"localhost:{cfg.port}"}
    allowed_origins = {f"http://127.0.0.1:{cfg.port}", f"http://localhost:{cfg.port}"}
    if cfg.port == 80:
        allowed_hosts.update({"127.0.0.1", "localhost"})
        allowed_origins.update({"http://127.0.0.1", "http://localhost"})

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await state.jobs.shutdown()
            state.workspace.cleanup()

    app = FastAPI(
        title="chimera-auto-cover",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.web = state

    for exc_type in (*_DOMAIN_ERRORS, FileNotFoundError):
        @app.exception_handler(exc_type)
        async def _handle_exc(_request: Request, exc: Exception) -> JSONResponse:
            resp = JSONResponse({"detail": sanitize_text(exc)}, status_code=_domain_status_code(exc))
            return _apply_security_headers(resp)  # type: ignore[return-value]

    @app.middleware("http")
    async def security_middleware(request: Request, call_next: Callable[[Request], Any]) -> Response:
        if request.headers.get("host", "").strip().lower() not in allowed_hosts:
            return _apply_security_headers(JSONResponse({"detail": "invalid Host header"}, status_code=403))

        origin_hdr = request.headers.get("origin", "").strip().lower()
        if origin_hdr and origin_hdr not in allowed_origins:
            return _apply_security_headers(JSONResponse({"detail": "invalid Origin header"}, status_code=403))

        sfs_hdr = request.headers.get("sec-fetch-site", "").strip().lower()
        if sfs_hdr and sfs_hdr != "same-origin":
            if not (sfs_hdr == "none" and request.method in ("GET", "HEAD") and request.url.path == "/"):
                return _apply_security_headers(JSONResponse({"detail": "cross-site request blocked"}, status_code=403))

        return _apply_security_headers(await call_next(request))

    def _has_valid_cookie(request: Request) -> bool:
        raw = request.cookies.get(SESSION_COOKIE_NAME)
        return isinstance(raw, str) and hmac.compare_digest(raw, state.session_cookie_value)

    def require_session(request: Request) -> None:
        if not _has_valid_cookie(request):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="authentication required")

    def require_api_token(request: Request) -> None:
        require_session(request)
        tok = request.headers.get("x-chimera-token")
        if not isinstance(tok, str) or not hmac.compare_digest(tok, state.api_token):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="missing or invalid X-Chimera-Token")

    def _guard_workspace_idle(action: str) -> None:
        if state.jobs.has_active_workspace_job():
            raise JobConflictError(f"cannot {action} while a pipeline or mix job is running")

    @app.get("/")
    async def root(request: Request, token: str | None = Query(default=None)) -> Response:
        if token is not None:
            if not hmac.compare_digest(token, state.launch_token):
                return PlainTextResponse("Invalid launch token.", status_code=status.HTTP_401_UNAUTHORIZED)
            resp = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
            resp.set_cookie(SESSION_COOKIE_NAME, state.session_cookie_value, httponly=True, samesite="strict", path="/")
            return resp
        if not _has_valid_cookie(request):
            return PlainTextResponse("Unauthorized. Open the launch URL printed by `chimera-cover web`.", status_code=401)
        index_path = static_dir / "index.html"
        if index_path.is_file() and not index_path.is_symlink():
            return FileResponse(index_path, media_type="text/html; charset=utf-8")
        return HTMLResponse(_FALLBACK_INDEX_HTML)

    @app.get("/static/{asset_path:path}")
    async def get_static_asset(asset_path: str, _auth: None = Depends(require_session)) -> FileResponse:
        resolved = _resolve_static_asset(static_dir, asset_path)
        media_type, _ = mimetypes.guess_type(resolved.name)
        return FileResponse(resolved, media_type=media_type or "application/octet-stream")

    @app.get("/api/health")
    async def get_health(_auth: None = Depends(require_session)) -> dict[str, Any]:
        try:
            find_renderer()
            renderer_ok = True
        except FileNotFoundError:
            renderer_ok = False
        return {
            "ok": True,
            "version": __version__,
            "ffmpeg": shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None,
            "renderer": renderer_ok,
        }

    @app.get("/api/session")
    async def get_session(_auth: None = Depends(require_session)) -> dict[str, Any]:
        return {
            "token": state.api_token,
            "version": __version__,
            "max_upload_bytes": cfg.max_upload_bytes,
            "ephemeral_workspace": state.workspace.ephemeral,
        }

    @app.get("/api/workspace")
    async def get_workspace(_auth: None = Depends(require_session)) -> dict[str, Any]:
        summary = await run_in_threadpool(state.workspace.describe)
        summary["active_job_ids"] = state.jobs.active_job_ids()
        return summary

    @app.put("/api/workspace/media")
    async def put_workspace_media(request: Request, _auth: None = Depends(require_api_token)) -> dict[str, Any]:
        _guard_workspace_idle("replace workspace media")
        max_bytes = cfg.max_upload_bytes
        if (cl := request.headers.get("content-length")) is not None:
            try:
                content_len = int(cl)
            except ValueError as exc:
                raise ValueError("invalid Content-Length") from exc
            if content_len < 0:
                raise ValueError("invalid Content-Length")
            if content_len > max_bytes:
                raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=f"upload exceeds max size of {max_bytes} bytes")

        safe_name = sanitize_upload_filename(request.headers.get("x-filename"))
        run_id, run_dir = state.workspace.begin_upload_dir()
        dest_path = run_dir / f"input_{safe_name}"
        received = 0
        try:
            with dest_path.open("wb") as handle:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > max_bytes:
                        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=f"upload exceeds max size of {max_bytes} bytes")
                    handle.write(chunk)
        except BaseException:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise
        if received == 0:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise ValueError("empty media upload")

        await run_in_threadpool(state.workspace.commit_uploaded_media, run_id, run_dir, dest_path, safe_name)
        summary = await run_in_threadpool(state.workspace.describe)
        summary["active_job_ids"] = state.jobs.active_job_ids()
        return {"ok": True, "workspace": summary}

    @app.delete("/api/workspace")
    async def delete_workspace(_auth: None = Depends(require_api_token)) -> dict[str, Any]:
        _guard_workspace_idle("clear workspace")
        await run_in_threadpool(state.workspace.clear_active_run)
        summary = await run_in_threadpool(state.workspace.describe)
        summary["active_job_ids"] = state.jobs.active_job_ids()
        return summary

    @app.get("/api/workspace/lyrics")
    async def get_workspace_lyrics(_auth: None = Depends(require_session)) -> dict[str, Any]:
        return await run_in_threadpool(state.workspace.read_lyrics)

    @app.put("/api/workspace/lyrics")
    async def put_workspace_lyrics(payload: LyricsUpdateRequest, _auth: None = Depends(require_api_token)) -> dict[str, Any]:
        _guard_workspace_idle("edit lyrics")
        return await run_in_threadpool(state.workspace.write_lyrics, payload.text)

    @app.get("/api/workspace/timeline")
    async def get_workspace_timeline(_auth: None = Depends(require_session)) -> dict[str, Any]:
        return await run_in_threadpool(state.workspace.build_timeline)

    @app.get("/api/workspace/anatomy")
    async def get_workspace_anatomy(
        start_sec: float | None = Query(default=None, ge=0.0),
        end_sec: float | None = Query(default=None, ge=0.0),
        fps: float = Query(default=DEFAULT_ANATOMY_FPS, ge=MIN_ANATOMY_FPS, le=MAX_ANATOMY_FPS),
        max_frames: int = Query(default=MAX_ANATOMY_FRAMES, ge=1, le=MAX_ANATOMY_FRAMES),
        meta_only: bool = Query(default=False),
        include_grid: bool = Query(default=True),
        include_scope: bool = Query(default=True),
        _auth: None = Depends(require_session),
    ) -> dict[str, Any]:
        """Return windowed vocal-tract anatomy geometry derived from chimera.tele."""
        return await run_in_threadpool(
            state.workspace.build_anatomy,
            start_sec=start_sec,
            end_sec=end_sec,
            fps=fps,
            max_frames=max_frames,
            meta_only=meta_only,
            include_grid=include_grid,
            include_scope=include_scope,
        )

    def _stream_file_response(
        resolved: Path,
        mime_type: str,
        download_name: str,
        request: Request,
        *,
        download: bool,
    ) -> Response:
        file_size = resolved.stat().st_size
        headers: dict[str, str] = {"Accept-Ranges": "bytes"}
        if download:
            safe_dl = sanitize_upload_filename(download_name)
            headers["Content-Disposition"] = f'attachment; filename="{safe_dl}"'

        if (range_hdr := request.headers.get("range")) is None:
            headers["Content-Length"] = str(file_size)
            return StreamingResponse(_iter_file_range(resolved, 0, file_size), media_type=mime_type, headers=headers)

        byte_range = _parse_single_byte_range(range_hdr, file_size)
        if byte_range is None:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"})
        start, end = byte_range
        chunk_len = (end - start) + 1
        headers.update({"Content-Range": f"bytes {start}-{end}/{file_size}", "Content-Length": str(chunk_len)})
        return StreamingResponse(_iter_file_range(resolved, start, chunk_len), status_code=206, media_type=mime_type, headers=headers)

    @app.get("/api/workspace/media")
    async def get_workspace_media(
        request: Request,
        download: bool = Query(default=False),
        _auth: None = Depends(require_session),
    ) -> Response:
        resolved, mime_type, download_name = state.workspace.resolve_uploaded_media()
        return _stream_file_response(resolved, mime_type, download_name, request, download=download)

    @app.get("/api/workspace/artifacts/{name}")
    async def get_workspace_artifact(
        name: str,
        request: Request,
        download: bool = Query(default=False),
        _auth: None = Depends(require_session),
    ) -> Response:
        resolved, mime_type, _playable = state.workspace.resolve_artifact(name)
        return _stream_file_response(resolved, mime_type, name, request, download=download)

    @app.post("/api/preflight")
    async def post_preflight(payload: PreflightRequest, _auth: None = Depends(require_api_token)) -> dict[str, Any]:
        models_dir = state.workspace.models_dir
        if payload.kind == "prepare":
            report = await run_in_threadpool(preflight_prepare, parse_prepare_config(payload.prepare, models_dir), raise_on_missing=False)
        elif payload.kind == "synthesize":
            report = await run_in_threadpool(preflight_synthesize, parse_synthesize_config(payload.synthesize, models_dir))
        else:
            report = await run_in_threadpool(
                preflight_cover, parse_cover_config(payload.prepare, payload.synthesize, models_dir), raise_on_missing=False
            )
        return {
            "ok": len(report.missing_models) == 0,
            "required_models": list(report.required_models),
            "missing_models": list(report.missing_models),
            "warnings": list(report.warnings),
        }

    @app.get("/api/jobs")
    async def get_jobs(_auth: None = Depends(require_session)) -> dict[str, Any]:
        return {"jobs": state.jobs.list_jobs()}

    @app.post("/api/jobs", status_code=status.HTTP_202_ACCEPTED)
    async def post_job(payload: JobCreateRequest, _auth: None = Depends(require_api_token)) -> dict[str, Any]:
        models_dir = state.workspace.models_dir
        job_payload: dict[str, Any] = {"models_dir": str(models_dir) if models_dir else None, "use_cache": payload.use_cache}

        if payload.kind == "model_download":
            if not payload.model_id:
                raise ValueError("model_id is required")
            get_model_spec(payload.model_id)
            job_payload.update({"model_id": payload.model_id, "force": payload.force})
            return await state.jobs.submit(payload.kind, job_payload, run_id=state.workspace.active_run_id)

        run_dir = state.workspace.require_active_run_dir()
        job_payload["work_dir"] = str(run_dir)
        needs_media = payload.kind in ("cover", "prepare") or (
            payload.kind == "stage" and payload.target_stage in ("ingest", "separate", "analyze", "transcribe", "align")
        )
        if payload.kind == "stage":
            if payload.target_stage not in PIPELINE_STAGES:
                raise ValueError(f"unknown target_stage {payload.target_stage!r}")
            job_payload["target_stage"] = payload.target_stage
        if needs_media:
            if state.workspace.active_media_path is None:
                raise ValueError("no media uploaded")
            job_payload["input_media"] = str(state.workspace.active_media_path)

        if payload.kind in ("cover", "prepare", "stage"):
            parse_prepare_config(payload.prepare, models_dir)
        if payload.kind in ("cover", "synthesize", "stage"):
            parse_synthesize_config(payload.synthesize, models_dir)
        if payload.kind in ("remix", "remux"):
            parse_remix_config(payload.remix, force_remux=(payload.kind == "remux"))

        job_payload.update({"prepare": payload.prepare, "synthesize": payload.synthesize, "remix": payload.remix})
        return await state.jobs.submit(payload.kind, job_payload, run_id=state.workspace.active_run_id)

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str, _auth: None = Depends(require_session)) -> dict[str, Any]:
        return state.jobs.get_job(job_id)

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str, _auth: None = Depends(require_session)) -> StreamingResponse:
        state.jobs.get_job(job_id)

        async def _sse() -> AsyncIterator[str]:
            async for frame in state.jobs.subscribe(job_id):
                yield f"event: {frame['event']}\ndata: {json.dumps(frame['data'], ensure_ascii=False)}\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str, _auth: None = Depends(require_api_token)) -> dict[str, Any]:
        return await state.jobs.cancel(job_id)

    @app.get("/api/models")
    async def get_models(_auth: None = Depends(require_session)) -> dict[str, Any]:
        items = await run_in_threadpool(lambda: [_model_summary_dict(s.model_id, state.workspace.models_dir) for s in list_models()])
        return {"models": items}

    @app.post("/api/models/{model_id}/download", status_code=status.HTTP_202_ACCEPTED)
    async def post_model_download(
        model_id: str,
        payload: ModelDownloadRequest | None = None,
        _auth: None = Depends(require_api_token),
    ) -> dict[str, Any]:
        get_model_spec(model_id)
        models_dir = state.workspace.models_dir
        return await state.jobs.submit(
            "model_download",
            {"model_id": model_id, "force": bool(payload.force) if payload else False, "models_dir": str(models_dir) if models_dir else None},
        )

    @app.post("/api/models/{model_id}/verify")
    async def post_model_verify(model_id: str, _auth: None = Depends(require_api_token)) -> dict[str, Any]:
        get_model_spec(model_id)
        try:
            dest = await run_in_threadpool(verify_model, model_id, models_dir=state.workspace.models_dir)
        except ModelError as exc:
            return {"ok": False, "model_id": model_id, "status": "corrupt", "detail": sanitize_text(exc)}
        return {"ok": True, "model_id": model_id, "status": "installed", "local_path": str(dest)}

    @app.get("/api/notices")
    async def get_notices(_auth: None = Depends(require_session)) -> dict[str, Any]:
        return await run_in_threadpool(state.workspace.build_notices)

    return app
