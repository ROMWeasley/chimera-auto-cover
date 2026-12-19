"""Read-only playback timeline, cached waveform peaks, and local attribution views."""

from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from chimera_cover.analyze import load_vocal_analysis
from chimera_cover.ir import load_song_ir
from chimera_cover.models import list_models

DEFAULT_WAVEFORM_BARS = 240
DEFAULT_PITCH_POINTS = 1200
WAVEFORM_READ_BLOCK_FRAMES = 65_536
WAVEFORM_CACHE_MAX_ENTRIES = 32

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_WAVEFORM_SOURCES: tuple[tuple[str, str], ...] = (
    ("original", "audio_48k.wav"),
    ("cover", "cover.wav"),
    ("vocals", "vocals.wav"),
    ("instrumental", "instrumental.wav"),
    ("chimera_dry", "chimera_dry.wav"),
)

_WAVEFORM_LOCK = threading.Lock()
_WAVEFORM_CACHE: OrderedDict[tuple[str, int, int, int], list[float]] = OrderedDict()


def _is_regular_file(path: Path) -> bool:
    """Reject symlinks so workspace readers never follow links outside the run dir."""
    return path.is_file() and not path.is_symlink()


def _waveform_cache_get(key: tuple[str, int, int, int]) -> list[float] | None:
    with _WAVEFORM_LOCK:
        value = _WAVEFORM_CACHE.get(key)
        if value is not None:
            _WAVEFORM_CACHE.move_to_end(key)
        return value


def _waveform_cache_put(key: tuple[str, int, int, int], value: list[float]) -> None:
    with _WAVEFORM_LOCK:
        _WAVEFORM_CACHE[key] = value
        _WAVEFORM_CACHE.move_to_end(key)
        while len(_WAVEFORM_CACHE) > WAVEFORM_CACHE_MAX_ENTRIES:
            _WAVEFORM_CACHE.popitem(last=False)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _midi_to_note_name(midi: float | None) -> str | None:
    if midi is None or not math.isfinite(midi):
        return None
    rounded = int(round(midi))
    if not (0 <= rounded <= 127):
        return None
    return f"{_NOTE_NAMES[rounded % 12]}{(rounded // 12) - 1}"


def _hz_to_midi(hz: float) -> float | None:
    if not math.isfinite(hz) or hz <= 0.0:
        return None
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def _downsample_f0_track(
    f0_hz: list[float] | None,
    hop_samples: int,
    sample_rate: int,
    max_points: int,
) -> list[dict[str, float]]:
    if not f0_hz or hop_samples <= 0 or sample_rate <= 0 or max_points <= 0:
        return []
    step = max(1, math.ceil(len(f0_hz) / max_points))
    dt = hop_samples / float(sample_rate)
    points: list[dict[str, float]] = []
    for idx in range(0, len(f0_hz), step):
        val = float(f0_hz[idx])
        midi = _hz_to_midi(val)
        if midi is not None:
            points.append({"t": round(idx * dt, 4), "hz": round(val, 2), "midi": round(midi, 3)})
    return points


def _compute_streaming_waveform_peaks(wav_path: Path, num_bars: int) -> list[float]:
    if num_bars <= 0 or not _is_regular_file(wav_path):
        return []
    # Key cache entries on mtime_ns and byte size so overwritten stems recompute cleanly.
    try:
        st = wav_path.stat()
        cache_key = (str(wav_path.resolve()), st.st_mtime_ns, st.st_size, num_bars)
    except OSError:
        return []
    cached = _waveform_cache_get(cache_key)
    if cached is not None:
        return cached
    try:
        with sf.SoundFile(str(wav_path), mode="r") as snd:
            total_frames = int(snd.frames)
            if total_frames <= 0:
                return []
            peaks = np.zeros(num_bars, dtype=np.float32)
            offset = 0
            for block in snd.blocks(blocksize=WAVEFORM_READ_BLOCK_FRAMES, dtype="float32", always_2d=True):
                blen = len(block)
                if blen == 0:
                    continue
                mono_abs = np.max(np.abs(block), axis=1)
                start_bar = int((offset * num_bars) // total_frames)
                end_bar = min(num_bars - 1, int(((offset + blen - 1) * num_bars) // total_frames))
                for bar in range(start_bar, end_bar + 1):
                    b0 = max(0, int(math.floor((bar * total_frames) / num_bars)) - offset)
                    b1 = min(blen, int(math.ceil(((bar + 1) * total_frames) / num_bars)) - offset)
                    if b1 > b0:
                        peaks[bar] = max(float(peaks[bar]), float(np.max(mono_abs[b0:b1])))
                offset += blen
            max_peak = float(np.max(peaks))
            if max_peak > 0.0:
                peaks = peaks / max_peak
            result = [round(float(p), 4) for p in peaks]
    except Exception:
        return []
    _waveform_cache_put(cache_key, result)
    return result


def build_timeline(
    run_dir: Path | None,
    *,
    resolved_language: str | None = None,
    max_waveform_bars: int = DEFAULT_WAVEFORM_BARS,
    max_pitch_points: int = DEFAULT_PITCH_POINTS,
) -> dict[str, Any]:
    """Assemble synced words, note names, F0 contours, and streaming waveform peaks."""
    if run_dir is None or not run_dir.is_dir():
        return {
            "duration_sec": 0.0,
            "has_video": False,
            "resolved_language": None,
            "voice": None,
            "words": [],
            "phrases": [],
            "chimera_f0": [],
            "original_f0": [],
            "waveform_peaks": [],
            "waveform_peaks_by_source": {},
        }

    media_info = _read_json_dict(run_dir / "media_info.json")
    has_video = bool(media_info.get("has_video")) if media_info else False
    duration_sec = float(media_info.get("duration_sec", 0.0)) if media_info else 0.0

    song_ir = None
    if (p := run_dir / "song_ir.json").is_file() and not p.is_symlink():
        try:
            song_ir = load_song_ir(p)
            duration_sec = max(duration_sec, float(song_ir.duration_sec))
        except Exception:
            song_ir = None

    analysis = None
    if (p := run_dir / "vocal_analysis.json").is_file() and not p.is_symlink():
        try:
            analysis = load_vocal_analysis(p)
            duration_sec = max(duration_sec, float(analysis.duration_sec))
        except Exception:
            analysis = None

    phrases_out: list[dict[str, Any]] = []
    note_spans: list[tuple[float, float, float]] = []
    chimera_f0: list[dict[str, float]] = []
    voice_out: dict[str, Any] | None = None

    if song_ir is not None:
        voice_out = {"body": song_ir.voice.body.to_dict(), "epilarynx": song_ir.voice.epilarynx}
        for phrase in song_ir.phrases:
            cursor = float(phrase.t0_sec)
            notes_out: list[dict[str, Any]] = []
            for note in phrase.notes:
                t0, t1, midi = cursor, cursor + float(note.beats), float(note.midi)
                cursor = t1
                note_spans.append((t0, t1, midi))
                notes_out.append({
                    "t0_sec": round(t0, 4),
                    "t1_sec": round(t1, 4),
                    "midi": round(midi, 3),
                    "note_name": _midi_to_note_name(midi),
                    "text": note.syl.text,
                    "melisma": bool(note.syl.melisma),
                })
            phrases_out.append({
                "t0_sec": round(float(phrase.t0_sec), 4),
                "vibrato_cents": round(float(phrase.vibrato_cents), 2),
                "notes": notes_out,
            })
        if song_ir.frames is not None and song_ir.frames.f0_hz is not None:
            chimera_f0 = _downsample_f0_track(
                song_ir.frames.f0_hz, song_ir.frames.hop_samples, song_ir.sample_rate, max_pitch_points
            )

    original_f0 = (
        _downsample_f0_track(
            analysis.frames.f0_hz, analysis.frames.hop_samples, analysis.sample_rate, max_pitch_points
        )
        if analysis is not None and analysis.frames.f0_hz is not None
        else []
    )

    words_out: list[dict[str, Any]] = []
    if song_ir is not None:
        for word in song_ir.words:
            midis = sorted(
                n_midi for n_t0, n_t1, n_midi in note_spans if min(word.end_sec, n_t1) - max(word.start_sec, n_t0) > 1e-4
            )
            word_midi = midis[len(midis) // 2] if midis else None
            words_out.append({
                "text": word.text,
                "start_sec": round(float(word.start_sec), 4),
                "end_sec": round(float(word.end_sec), 4),
                "midi": round(word_midi, 3) if word_midi is not None else None,
                "note_name": _midi_to_note_name(word_midi),
            })

    waveform_peaks_by_source: dict[str, list[float]] = {}
    for source_key, filename in _WAVEFORM_SOURCES:
        candidate = run_dir / filename
        if _is_regular_file(candidate):
            peaks = _compute_streaming_waveform_peaks(candidate, max_waveform_bars)
            if peaks:
                waveform_peaks_by_source[source_key] = peaks

    # Preserve legacy single-array waveform_peaks (cover preferred over original).
    waveform_peaks = (
        waveform_peaks_by_source.get("cover")
        or waveform_peaks_by_source.get("original")
        or []
    )
    return {
        "duration_sec": round(duration_sec, 4),
        "has_video": has_video,
        "resolved_language": resolved_language,
        "voice": voice_out,
        "words": words_out,
        "phrases": phrases_out,
        "chimera_f0": chimera_f0,
        "original_f0": original_f0,
        "waveform_peaks": waveform_peaks,
        "waveform_peaks_by_source": waveform_peaks_by_source,
    }


def build_notices(repo_root: Path | None = None) -> dict[str, Any]:
    """Return local attribution, license texts, and model caveats (zero external links)."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[3]
    models_md = (p.read_text(encoding="utf-8") if (p := root / "MODELS_AND_LICENSES.md").is_file() else "")
    notices_md = (p.read_text(encoding="utf-8") if (p := root / "THIRD_PARTY_NOTICES.md").is_file() else "")
    return {
        "primary_credits": [
            {
                "name": "CHIMERA",
                "author": "Jameson Hodge",
                "license": "MIT License, Copyright (c) 2026 Jameson Hodge",
                "role": "Deterministic physical vocal-tract synthesis engine",
            },
            {
                "name": "chimera-auto-cover",
                "author": "chimera-auto-cover contributors",
                "license": "MIT License",
                "role": "Audio/video cover pipeline and Web Studio",
            },
        ],
        "models": [
            {
                "model_id": s.model_id,
                "stage": s.stage,
                "attribution": s.attribution,
                "license_note": s.license_note,
                "usage_caveat": s.usage_caveat,
            }
            for s in list_models()
        ],
        "models_and_licenses_text": models_md,
        "third_party_notices_text": notices_md,
    }
