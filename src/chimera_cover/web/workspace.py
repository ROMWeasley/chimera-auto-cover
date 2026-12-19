"""Isolated per-run UUID workspace, allowlisted artifacts, and lyrics I/O."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chimera_cover.ingest import IngestError, MediaInfo, probe_media
from chimera_cover.pipeline import CACHE_FILENAME
from chimera_cover.web.anatomy import DEFAULT_ANATOMY_FPS, MAX_ANATOMY_FRAMES, build_anatomy
from chimera_cover.web.timeline import (
    DEFAULT_PITCH_POINTS,
    DEFAULT_WAVEFORM_BARS,
    _read_json_dict,
    build_notices,
    build_timeline,
)

DEFAULT_MAX_UPLOAD_MIB = 4096
MAX_LYRICS_BYTES = 262_144
STAGE_ORDER = ("ingest", "separate", "analyze", "transcribe", "align", "plan", "render", "mix")

_UPLOAD_MIME_TYPES: dict[str, str] = {
    ".aac": "audio/aac",
    ".aiff": "audio/aiff",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".mp3": "audio/mpeg",
    ".mp4": "video/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".wav": "audio/wav",
    ".webm": "video/webm",
}
_ALLOWED_UPLOAD_EXTS = frozenset(_UPLOAD_MIME_TYPES)
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WEB_META_FILENAME = ".web_meta.json"
_ACTIVE_RUN_FILENAME = ".active_run"


@dataclass(frozen=True, slots=True)
class ArtifactSpec:
    """Metadata describing an allowlisted workspace artifact."""

    stage: str
    mime_type: str
    playable: bool


ARTIFACT_SPECS: dict[str, ArtifactSpec] = {
    "media_info.json": ArtifactSpec("ingest", "application/json", False),
    "audio_48k.wav": ArtifactSpec("ingest", "audio/wav", True),
    "vocals.wav": ArtifactSpec("separate", "audio/wav", True),
    "instrumental.wav": ArtifactSpec("separate", "audio/wav", True),
    "vocals_wet.wav": ArtifactSpec("separate", "audio/wav", True),
    "vocals_backing.wav": ArtifactSpec("separate", "audio/wav", True),
    "vocal_analysis.json": ArtifactSpec("analyze", "application/json", False),
    "transcript.json": ArtifactSpec("transcribe", "application/json", False),
    "lyrics.txt": ArtifactSpec("transcribe", "text/plain; charset=utf-8", False),
    "alignment.json": ArtifactSpec("align", "application/json", False),
    "song_ir.json": ArtifactSpec("plan", "application/json", False),
    "chimera_dry.wav": ArtifactSpec("render", "audio/wav", True),
    "chimera.tele": ArtifactSpec("render", "application/octet-stream", False),
    "cover.wav": ArtifactSpec("mix", "audio/wav", True),
    "cover.mp4": ArtifactSpec("mix", "video/mp4", True),
}

_STAGE_ARTIFACTS: dict[str, tuple[str, ...]] = {
    stage: tuple(name for name, spec in ARTIFACT_SPECS.items() if spec.stage == stage)
    for stage in STAGE_ORDER
}


def sanitize_upload_filename(raw_name: str | None) -> str:
    """Normalize an untrusted upload filename into a safe local basename."""
    if not raw_name:
        return "media.bin"
    base = "".join(ch for ch in raw_name.replace("\\", "/").split("/")[-1].strip() if ch >= " " and ch != "\x7f")
    if not base or base in (".", ".."):
        return "media.bin"
    suffix = Path(base).suffix.lower()
    ext = suffix if suffix in _ALLOWED_UPLOAD_EXTS else ".bin"
    clean_stem = _SAFE_STEM_RE.sub("_", Path(base).stem).strip("._-")[:80] or "media"
    return f"{clean_stem}{ext}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class WorkspaceManager:
    """Manage single-active-run UUID workspaces, allowlisted artifacts, and lyrics."""

    def __init__(self, work_dir: Path | None = None, *, models_dir: Path | None = None) -> None:
        self.models_dir = Path(models_dir).resolve() if models_dir is not None else None
        if work_dir is None:
            self.ephemeral = True
            self.root_dir = Path(tempfile.mkdtemp(prefix="chimera-web-")).resolve()
        else:
            self.ephemeral = False
            self.root_dir = Path(work_dir).resolve()
            self.root_dir.mkdir(parents=True, exist_ok=True)

        self.active_run_id: str | None = None
        self.active_run_dir: Path | None = None
        self.active_media_path: Path | None = None
        self.original_filename: str | None = None
        if not self.ephemeral:
            self._restore_existing_run()

    def _restore_existing_run(self) -> None:
        marker = self.root_dir / _ACTIVE_RUN_FILENAME
        if not marker.is_file() or marker.is_symlink():
            return
        try:
            candidate_id = marker.read_text(encoding="utf-8").strip()
            uuid.UUID(candidate_id)
        except (OSError, ValueError):
            return
        run_dir = (self.root_dir / candidate_id).resolve()
        if run_dir.parent != self.root_dir or not run_dir.is_dir() or run_dir.is_symlink():
            return
        meta = _read_json_dict(run_dir / _WEB_META_FILENAME)
        if meta is None or not isinstance(meta.get("uploaded_media_name"), str):
            return
        media_path = run_dir / meta["uploaded_media_name"]
        if media_path.is_file() and not media_path.is_symlink():
            self.active_run_id = candidate_id
            self.active_run_dir = run_dir
            self.active_media_path = media_path
            orig = meta.get("original_filename")
            self.original_filename = orig if isinstance(orig, str) else media_path.name

    def begin_upload_dir(self) -> tuple[str, Path]:
        """Allocate a fresh UUID directory for an incoming streaming upload."""
        run_id = uuid.uuid4().hex
        run_dir = (self.root_dir / run_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_id, run_dir

    def commit_uploaded_media(
        self,
        run_id: str,
        run_dir: Path,
        media_path: Path,
        original_name: str,
    ) -> MediaInfo:
        """Probe uploaded media, activate its UUID workspace, and delete any prior run."""
        try:
            info = probe_media(media_path)
            _atomic_write_text(run_dir / "media_info.json", json.dumps(info.to_dict(), indent=2, ensure_ascii=False) + "\n")
            _atomic_write_text(
                run_dir / _WEB_META_FILENAME,
                json.dumps(
                    {"run_id": run_id, "original_filename": original_name, "uploaded_media_name": media_path.name},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
            )
        except BaseException:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise

        prev_dir = self.active_run_dir
        self.active_run_id = run_id
        self.active_run_dir = run_dir.resolve()
        self.active_media_path = media_path.resolve()
        self.original_filename = original_name
        _atomic_write_text(self.root_dir / _ACTIVE_RUN_FILENAME, run_id + "\n")

        if prev_dir is not None and prev_dir != self.active_run_dir:
            shutil.rmtree(prev_dir, ignore_errors=True)
        return info

    def clear_active_run(self) -> None:
        """Delete the active run directory and reset workspace pointers."""
        prev_dir = self.active_run_dir
        self.active_run_id = None
        self.active_run_dir = None
        self.active_media_path = None
        self.original_filename = None
        (self.root_dir / _ACTIVE_RUN_FILENAME).unlink(missing_ok=True)
        if prev_dir is not None:
            shutil.rmtree(prev_dir, ignore_errors=True)

    def cleanup(self) -> None:
        """Delete the root directory on shutdown when running in ephemeral mode."""
        if self.ephemeral:
            shutil.rmtree(self.root_dir, ignore_errors=True)

    def require_active_run_dir(self) -> Path:
        if self.active_run_dir is None or not self.active_run_dir.is_dir():
            raise IngestError("no media uploaded to workspace")
        return self.active_run_dir

    def _validate_workspace_file(self, candidate: Path, label: str) -> Path:
        if self.active_run_dir is None:
            raise FileNotFoundError(f"{label} unavailable without active workspace")
        run_dir = self.active_run_dir.resolve(strict=True)
        try:
            st = candidate.lstat()
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{label} not found") from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise FileNotFoundError(f"{label} is not a regular file")
        resolved = candidate.resolve(strict=True)
        if resolved.parent != run_dir:
            raise FileNotFoundError(f"{label} escapes workspace boundary")
        return resolved

    def resolve_uploaded_media(self) -> tuple[Path, str, str]:
        """Resolve the active uploaded input media file inside the active run directory."""
        if self.active_run_dir is None or self.active_media_path is None:
            raise FileNotFoundError("no media uploaded")
        resolved = self._validate_workspace_file(self.active_media_path, "uploaded media")
        mime_type = _UPLOAD_MIME_TYPES.get(resolved.suffix.lower(), "application/octet-stream")
        download_name = self.original_filename or resolved.name
        return resolved, mime_type, download_name

    def resolve_artifact(self, name: str) -> tuple[Path, str, bool]:
        """Resolve an allowlisted artifact inside the active run directory."""
        spec = ARTIFACT_SPECS.get(name)
        if spec is None or "/" in name or "\\" in name:
            raise FileNotFoundError(f"unknown or disallowed artifact: {name!r}")
        if self.active_run_dir is None:
            raise FileNotFoundError(f"artifact unavailable without active workspace: {name!r}")

        run_dir = self.active_run_dir.resolve(strict=True)
        resolved = self._validate_workspace_file(run_dir / name, f"artifact {name!r}")
        return resolved, spec.mime_type, spec.playable

    def infer_resolved_language(self) -> str | None:
        if self.active_run_dir is None:
            return None
        for filename, key in (
            ("alignment.json", "language"),
            ("song_ir.json", "language"),
            ("transcript.json", "detected_language"),
        ):
            doc = _read_json_dict(self.active_run_dir / filename)
            if doc is not None and isinstance(doc.get(key), str) and doc[key] in ("en", "de"):
                return str(doc[key])
        return None

    def _is_mp4_stale(self, run_dir: Path, media_info: dict[str, Any] | None) -> bool:
        if not media_info or not bool(media_info.get("has_video")):
            return False
        cover_wav, cover_mp4 = run_dir / "cover.wav", run_dir / "cover.mp4"
        if not cover_wav.is_file() or cover_wav.is_symlink():
            return False
        if not cover_mp4.is_file() or cover_mp4.is_symlink():
            return True
        try:
            return cover_wav.stat().st_mtime > cover_mp4.stat().st_mtime
        except OSError:
            return False

    def _stage_summary(self, run_dir: Path, stage: str) -> dict[str, Any]:
        if stage == "ingest" and (doc := _read_json_dict(run_dir / "media_info.json")):
            return {
                "duration_sec": doc.get("duration_sec"),
                "has_video": bool(doc.get("has_video")),
                "video_width": doc.get("video_width"),
                "video_height": doc.get("video_height"),
            }
        if stage == "analyze" and (doc := _read_json_dict(run_dir / "vocal_analysis.json")):
            notes = doc.get("notes")
            return {
                "voiced_ratio": doc.get("voiced_ratio"),
                "note_count": len(notes) if isinstance(notes, list) else 0,
                "suggested_body": doc.get("suggested_body"),
            }
        if stage == "transcribe" and (doc := _read_json_dict(run_dir / "transcript.json")):
            segs = doc.get("segments")
            return {
                "detected_language": doc.get("detected_language"),
                "segment_count": len(segs) if isinstance(segs, list) else 0,
            }
        if stage == "align" and (doc := _read_json_dict(run_dir / "alignment.json")):
            words = doc.get("words")
            return {
                "language": doc.get("language"),
                "word_count": len(words) if isinstance(words, list) else 0,
                "coverage": doc.get("coverage"),
            }
        if stage == "plan" and (doc := _read_json_dict(run_dir / "song_ir.json")):
            phrases = doc.get("phrases") if isinstance(doc.get("phrases"), list) else []
            words = doc.get("words") if isinstance(doc.get("words"), list) else []
            return {
                "language": doc.get("language"),
                "phrase_count": len(phrases),
                "note_count": sum(len(p.get("notes", [])) for p in phrases if isinstance(p, dict)),
                "word_count": len(words),
                "voice": doc.get("voice"),
            }
        return {}

    def describe(self) -> dict[str, Any]:
        """Build a UI-ready summary of workspace state, stages, and artifacts."""
        run_dir = self.active_run_dir
        if run_dir is None or not run_dir.is_dir():
            return {
                "run_id": None,
                "ephemeral": self.ephemeral,
                "has_media": False,
                "original_filename": None,
                "media_info": None,
                "resolved_language": None,
                "has_lyrics": False,
                "mp4_stale": False,
                "stages": [{"id": s, "status": "pending", "summary": {}, "artifacts": []} for s in STAGE_ORDER],
            }

        media_info = _read_json_dict(run_dir / "media_info.json")
        cache_doc = _read_json_dict(run_dir / CACHE_FILENAME)
        cache_stages = cache_doc.get("stages") if isinstance(cache_doc, dict) and isinstance(cache_doc.get("stages"), dict) else {}

        stages_out: list[dict[str, Any]] = []
        for stage in STAGE_ORDER:
            artifacts: list[dict[str, Any]] = []
            for name in _STAGE_ARTIFACTS[stage]:
                try:
                    resolved, mime_type, playable = self.resolve_artifact(name)
                except FileNotFoundError:
                    continue
                artifacts.append({
                    "name": name,
                    "size_bytes": resolved.stat().st_size,
                    "mime_type": mime_type,
                    "playable": playable,
                    "url": f"/api/workspace/artifacts/{name}",
                    "download_url": f"/api/workspace/artifacts/{name}?download=1",
                })
            has_cache = stage in cache_stages or (stage == "mix" and "remux" in cache_stages)
            stage_ready = any(a["name"] == "audio_48k.wav" for a in artifacts) if stage == "ingest" else bool(artifacts)
            stages_out.append({
                "id": stage,
                "status": ("cached" if has_cache else "done") if stage_ready else "pending",
                "summary": self._stage_summary(run_dir, stage),
                "artifacts": artifacts,
            })

        lyrics_file = run_dir / "lyrics.txt"
        return {
            "run_id": self.active_run_id,
            "ephemeral": self.ephemeral,
            "has_media": self.active_media_path is not None and self.active_media_path.is_file(),
            "original_filename": self.original_filename,
            "media_info": media_info,
            "resolved_language": self.infer_resolved_language(),
            "has_lyrics": lyrics_file.is_file() and not lyrics_file.is_symlink(),
            "mp4_stale": self._is_mp4_stale(run_dir, media_info),
            "stages": stages_out,
        }

    def read_lyrics(self) -> dict[str, Any]:
        run_dir = self.require_active_run_dir()
        lyrics_path = run_dir / "lyrics.txt"
        if not lyrics_path.is_file() or lyrics_path.is_symlink():
            return {"exists": False, "text": "", "byte_length": 0, "resolved_language": self.infer_resolved_language()}
        text = lyrics_path.read_text(encoding="utf-8")
        return {
            "exists": True,
            "text": text,
            "byte_length": len(text.encode("utf-8")),
            "resolved_language": self.infer_resolved_language(),
        }

    def write_lyrics(self, text: str) -> dict[str, Any]:
        if not isinstance(text, str):
            raise ValueError("lyrics text must be a string")
        encoded = text.encode("utf-8")
        if len(encoded) > MAX_LYRICS_BYTES:
            raise ValueError(f"lyrics text exceeds {MAX_LYRICS_BYTES} bytes")
        run_dir = self.require_active_run_dir()
        _atomic_write_text(run_dir / "lyrics.txt", text)
        return {
            "exists": True,
            "text": text,
            "byte_length": len(encoded),
            "resolved_language": self.infer_resolved_language(),
        }

    def build_timeline(
        self,
        *,
        max_waveform_bars: int = DEFAULT_WAVEFORM_BARS,
        max_pitch_points: int = DEFAULT_PITCH_POINTS,
    ) -> dict[str, Any]:
        return build_timeline(
            self.active_run_dir,
            resolved_language=self.infer_resolved_language(),
            max_waveform_bars=max_waveform_bars,
            max_pitch_points=max_pitch_points,
        )

    def build_anatomy(
        self,
        *,
        start_sec: float | None = None,
        end_sec: float | None = None,
        fps: float = DEFAULT_ANATOMY_FPS,
        max_frames: int = MAX_ANATOMY_FRAMES,
        meta_only: bool = False,
        include_grid: bool = True,
        include_scope: bool = True,
    ) -> dict[str, Any]:
        """Resolve allowlisted chimera.tele (and optional song_ir.json) and export anatomy frames."""
        tele_path, _mime, _playable = self.resolve_artifact("chimera.tele")
        song_ir_path: Path | None = None
        try:
            song_ir_path, _ir_mime, _ir_playable = self.resolve_artifact("song_ir.json")
        except FileNotFoundError:
            song_ir_path = None
        return build_anatomy(
            tele_path,
            song_ir_path=song_ir_path,
            start_sec=start_sec,
            end_sec=end_sec,
            fps=fps,
            max_frames=max_frames,
            meta_only=meta_only,
            include_grid=include_grid,
            include_scope=include_scope,
        )

    def build_notices(self) -> dict[str, Any]:
        return build_notices()
