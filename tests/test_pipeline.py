"""Unit and subprocess-isolation tests for the UI-agnostic pipeline orchestrator."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import chimera_cover.pipeline as pipeline_mod
from chimera_cover.align import AlignedWord, AlignmentDiagnostics, LyricsAlignment, save_alignment
from chimera_cover.analyze import FrameTracks, VocalAnalysis, save_vocal_analysis
from chimera_cover.ingest import IngestResult, MediaInfo
from chimera_cover.ir import BodyMix, Phrase, Segment, SongIR, SungNote, Syllable, VoiceConfig
from chimera_cover.mix import MixConfig, MixError, MixResult
from chimera_cover.models import (
    DEFAULT_ALIGN_MODELS,
    DEFAULT_DEREVERB_MODEL,
    DEFAULT_LEAD_MODEL,
    MODEL_REGISTRY,
    MdxNetParams,
    ModelError,
    ModelSpec,
)
from chimera_cover.pipeline import (
    CACHE_FILENAME,
    CoverConfig,
    PipelineEvent,
    PrepareConfig,
    RemixConfig,
    SynthesizeConfig,
    WORKER_LRU_CACHE_CAPACITY,
    WORKER_MALLOC_ARENA_MAX,
    _build_worker_env,
    _run_worker_stage,
    preflight_cover,
    preflight_prepare,
    prepare_cover,
    remix_cover,
    run_cover_pipeline,
    synthesize_cover,
    trim_process_memory,
)
from chimera_cover.plan import PlanConfig, PlanError, PlanResult
from chimera_cover.separate import (
    AudioStats,
    SeparationResult,
    dereverb_vocals,
    isolate_lead_vocals,
    separate_audio,
)
from chimera_cover.transcribe import Transcript, TranscriptSegment, TranscribeResult, save_transcript


def _sine(freq_hz: float, duration_sec: float, sr: int = 48_000, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def _fake_analysis(sr: int = 48_000) -> VocalAnalysis:
    n_frames = 50
    return VocalAnalysis(
        source_path="vocals.wav",
        duration_sec=0.5,
        sample_rate=sr,
        hop_samples=480,
        voiced_ratio=1.0,
        f0_min_hz=220.0,
        f0_max_hz=220.0,
        f0_median_hz=220.0,
        f0_p10_hz=220.0,
        f0_p90_hz=220.0,
        vibrato_rate_hz=None,
        vibrato_depth_cents=None,
        formant_f3_hz=2500.0,
        formant_f4_hz=3500.0,
        suggested_body=BodyMix(female=0.5, child=0.0),
        notes=[],
        frames=FrameTracks(
            hop_samples=480,
            f0_hz=[220.0] * n_frames,
            pressure_cmh2o=[8.0] * n_frames,
            tension=[0.5] * n_frames,
            brightness=[0.3] * n_frames,
            breathiness=[0.1] * n_frames,
        ),
        voicing_confidence=[0.95] * n_frames,
        rms_dbfs=[-18.0] * n_frames,
    )


def _fake_alignment(lang: str = "en") -> LyricsAlignment:
    return LyricsAlignment(
        source_path="vocals.wav",
        language=lang,
        model_id=f"wav2vec2-{lang}",
        duration_sec=0.5,
        sample_rate=16_000,
        frame_duration_sec=0.02,
        words=[AlignedWord("hello", "HELLO", 0.05, 0.45, 0.9, 0)],
        mean_confidence=0.9,
        diagnostics=AlignmentDiagnostics(
            mean_confidence=0.9,
            low_confidence_words=0,
            short_words=0,
            active_frame_coverage=0.9,
            windowed=True,
        ),
    )


def _fake_song_ir(lang: str = "en") -> SongIR:
    return SongIR(
        schema_version=1,
        sample_rate=48_000,
        duration_sec=0.5,
        language=lang,
        voice=VoiceConfig(body=BodyMix(female=0.5, child=0.0), epilarynx=0.70),
        phrases=[
            Phrase(
                t0_sec=0.05,
                vibrato_cents=25.0,
                notes=[
                    SungNote(
                        midi=57.0,
                        beats=0.4,
                        syl=Syllable(text="hello", nucleus=Segment(ipa="o")),
                    )
                ],
            )
        ],
        words=[],
        frames=None,
    )


def _pb_varint(value: int) -> bytes:
    buf = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            buf.append(byte | 0x80)
        else:
            buf.append(byte)
            break
    return bytes(buf)


def _pb_bytes(field: int, data: bytes) -> bytes:
    return _pb_varint((field << 3) | 2) + _pb_varint(len(data)) + data


def _pb_varint_field(field: int, value: int) -> bytes:
    return _pb_varint((field << 3) | 0) + _pb_varint(value)


def _pb_value_info(name: str, shape: tuple[int, ...]) -> bytes:
    dims = b"".join(_pb_bytes(1, _pb_varint_field(1, d)) for d in shape)
    tensor_type = _pb_varint_field(1, 1) + _pb_bytes(2, dims)
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_bytes(1, name.encode()) + _pb_bytes(2, type_proto)


def _register_scale_onnx(
    monkeypatch: pytest.MonkeyPatch,
    cache_dir: Path,
    *,
    model_id: str,
    filename: str,
    stage: str,
    scale: float,
    params: MdxNetParams,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    shape = (1, 4, params.dim_f, params.dim_t)
    initializer = (
        _pb_varint_field(2, 1) + _pb_bytes(8, b"scale") + _pb_bytes(9, struct.pack("<f", scale))
    )
    node = (
        _pb_bytes(1, b"X")
        + _pb_bytes(1, b"scale")
        + _pb_bytes(2, b"Y")
        + _pb_bytes(4, b"Mul")
    )
    graph = (
        _pb_bytes(1, node)
        + _pb_bytes(2, b"scale_graph")
        + _pb_bytes(5, initializer)
        + _pb_bytes(11, _pb_value_info("X", shape))
        + _pb_bytes(12, _pb_value_info("Y", shape))
    )
    opset = _pb_varint_field(2, 13)
    model_bytes = _pb_varint_field(1, 8) + _pb_bytes(7, graph) + _pb_bytes(8, opset)
    onnx_path = cache_dir / filename
    onnx_path.write_bytes(model_bytes)
    spec = ModelSpec(
        model_id=model_id,
        filename=filename,
        stage=stage,
        url=f"https://github.com/TRvlvr/model_repo/releases/download/tag/{filename}",
        sha256=hashlib.sha256(model_bytes).hexdigest(),
        size_bytes=len(model_bytes),
        attribution="Synthetic Test",
        license_note="MIT",
        usage_caveat="Test fixture",
        mdx=params,
    )
    monkeypatch.setitem(MODEL_REGISTRY, model_id, spec)
    return onnx_path


def test_preflight_lang_auto_aligners_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. --lyrics with --lang auto is rejected upfront.
    with pytest.raises(PlanError, match="--lang auto"):
        preflight_prepare(PrepareConfig(language="auto", lyrics_text="hello"), check_tools=False)

    # 2. --lang auto fails fast when NO default aligner is installed.
    monkeypatch.setattr(
        pipeline_mod,
        "model_local_status",
        lambda mid, models_dir=None, verify_hashes=True: (
            ("missing", tmp_path / mid)
            if mid in DEFAULT_ALIGN_MODELS.values()
            else ("installed", tmp_path / mid)
        ),
    )
    with pytest.raises(ModelError, match="wav2vec2-en.*wav2vec2-de"):
        preflight_prepare(PrepareConfig(language="auto"), check_tools=False)

    # 3. --lang auto warns (does not fail) when only one aligner is installed.
    monkeypatch.setattr(
        pipeline_mod,
        "model_local_status",
        lambda mid, models_dir=None, verify_hashes=True: (
            ("missing", tmp_path / mid)
            if mid == DEFAULT_ALIGN_MODELS["de"]
            else ("installed", tmp_path / mid)
        ),
    )
    report = preflight_prepare(PrepareConfig(language="auto"), check_tools=False)
    assert any("de" in w and DEFAULT_ALIGN_MODELS["de"] in w for w in report.warnings)

    # 4. Explicit dereverb and vad model IDs are verified during preflight.
    checked_ids: list[str] = []

    def _recording_status(mid: str, models_dir=None, verify_hashes=True):
        checked_ids.append(mid)
        return ("installed", tmp_path / mid)

    monkeypatch.setattr(pipeline_mod, "model_local_status", _recording_status)
    preflight_prepare(
        PrepareConfig(
            language="en",
            dereverb=DEFAULT_DEREVERB_MODEL,
            vad_model="silero-vad",
        ),
        check_tools=False,
    )
    assert DEFAULT_DEREVERB_MODEL in checked_ids
    assert "silero-vad" in checked_ids


def test_trim_process_memory_and_worker_env(monkeypatch: pytest.MonkeyPatch) -> None:
    res = trim_process_memory()
    assert isinstance(res, bool)

    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.delenv("LRU_CACHE_CAPACITY", raising=False)
    env = _build_worker_env(threads=2)
    assert env["MALLOC_ARENA_MAX"] == WORKER_MALLOC_ARENA_MAX
    assert env["LRU_CACHE_CAPACITY"] == WORKER_LRU_CACHE_CAPACITY
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["OPENBLAS_NUM_THREADS"] == "2"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"


def test_worker_subprocess_real_mix_and_error_propagation(tmp_path: Path) -> None:
    sr = 48_000
    dry_wav = tmp_path / "chimera_dry.wav"
    out_wav = tmp_path / "cover.wav"
    sf.write(str(dry_wav), _sine(220.0, 0.5, sr=sr, amp=0.2), sr, subtype="FLOAT")

    stages_seen: list[str] = []
    progress_seen: list[tuple[float, float]] = []

    res_dict = _run_worker_stage(
        "mix",
        {
            "vocal_wav": str(dry_wav),
            "out_wav": str(out_wav),
            "instrumental_wav": None,
            "reference_vocals_wav": None,
            "config": {
                "proximity_db": 2.0,
                "presence_db": 2.5,
                "harshness_cut_db": -2.0,
                "comp_threshold_dbfs": -18.0,
                "comp_ratio": 3.5,
                "comp_attack_ms": 8.0,
                "comp_release_ms": 70.0,
                "comp_knee_db": 6.0,
                "reverb_mix": 0.14,
                "reverb_rt60_sec": 0.75,
                "vocal_gain_db": 0.0,
                "duck_depth_db": -2.5,
                "duck_low_hz": 300.0,
                "duck_high_hz": 3500.0,
                "target_lufs": -14.0,
                "limiter_ceiling_dbfs": -1.0,
            },
        },
        tmp_path,
        threads=1,
        timeout_sec=60.0,
        on_stage=lambda s, _msg: stages_seen.append(s),
        on_progress=lambda _s, d, t: progress_seen.append((float(d), float(t))),
    )
    mix_res = MixResult.from_dict(res_dict)
    assert mix_res.output_path == out_wav
    assert out_wav.is_file()
    assert len(stages_seen) >= 3
    assert len(progress_seen) >= 3

    # Failing worker propagates the original domain exception type and message.
    missing_wav = tmp_path / "missing_dry.wav"
    with pytest.raises(MixError):
        _run_worker_stage(
            "mix",
            {
                "vocal_wav": str(missing_wav),
                "out_wav": str(out_wav),
                "instrumental_wav": None,
                "reference_vocals_wav": None,
                "config": {
                    "proximity_db": 2.0,
                    "presence_db": 2.5,
                    "harshness_cut_db": -2.0,
                    "comp_threshold_dbfs": -18.0,
                    "comp_ratio": 3.5,
                    "comp_attack_ms": 8.0,
                    "comp_release_ms": 70.0,
                    "comp_knee_db": 6.0,
                    "reverb_mix": 0.14,
                    "reverb_rt60_sec": 0.75,
                    "vocal_gain_db": 0.0,
                    "duck_depth_db": -2.5,
                    "duck_low_hz": 300.0,
                    "duck_high_hz": 3500.0,
                    "target_lufs": -14.0,
                    "limiter_ceiling_dbfs": -1.0,
                },
            },
            tmp_path,
            threads=1,
            timeout_sec=60.0,
        )


def test_stage_caching_hits_invalidation_and_separate_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 48_000
    media = tmp_path / "song.mp4"
    media.write_bytes(b"mp4-content")
    work = tmp_path / "work"

    monkeypatch.setattr(
        pipeline_mod,
        "model_local_status",
        lambda mid, models_dir=None, verify_hashes=True: ("installed", tmp_path / mid),
    )
    monkeypatch.setattr(pipeline_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    fake_bin = tmp_path / "chimera-render"
    fake_bin.write_bytes(b"fake-renderer")
    monkeypatch.setattr(pipeline_mod, "find_renderer", lambda: fake_bin)

    counts = {
        "ingest": 0,
        "separate": 0,
        "dereverb": 0,
        "lead": 0,
        "analyze": 0,
        "transcribe": 0,
        "align": 0,
        "plan": 0,
        "render": 0,
        "mix": 0,
        "remux": 0,
    }

    monkeypatch.setattr(
        pipeline_mod,
        "probe_media",
        lambda p: MediaInfo(str(p), 0.5, True, True, audio_sample_rate=sr, audio_channels=2),
    )

    def _fake_ingest(src: Path, work_dir: Path, **_: object) -> IngestResult:
        counts["ingest"] += 1
        wav = Path(work_dir) / "audio_48k.wav"
        info_json = Path(work_dir) / "media_info.json"
        stereo = np.stack([_sine(220.0, 0.5, sr=sr), _sine(220.0, 0.5, sr=sr)], axis=1)
        sf.write(str(wav), stereo, sr)
        info = MediaInfo(str(src), 0.5, True, True, audio_sample_rate=sr, audio_channels=2)
        info_json.write_text(json.dumps(info.to_dict()), encoding="utf-8")
        return IngestResult(info, wav, info_json)

    def _fake_sep(audio_wav: Path, work_dir: Path, **_: object) -> SeparationResult:
        counts["separate"] += 1
        voc = Path(work_dir) / "vocals.wav"
        inst = Path(work_dir) / "instrumental.wav"
        stereo = np.stack([_sine(220.0, 0.5, sr=sr, amp=0.1), _sine(220.0, 0.5, sr=sr, amp=0.1)], axis=1)
        sf.write(str(voc), stereo, sr)
        sf.write(str(inst), stereo, sr)
        stats = AudioStats(0.5, sr, 2, -20.0, -23.0, 1.0)
        return SeparationResult(voc, inst, "uvr-mdx-voc-ft", sr, sr // 2, vocals_stats=stats, instrumental_stats=stats)

    def _fake_derev(vocals_wav: Path, work_dir: Path, **_: object) -> pipeline_mod.DereverbResult:
        counts["dereverb"] += 1
        wet = Path(work_dir) / "vocals_wet.wav"
        wet.write_bytes(Path(vocals_wav).read_bytes())
        stats = AudioStats(0.5, sr, 2, -20.0, -23.0, 1.0)
        return pipeline_mod.DereverbResult(
            vocals_path=Path(vocals_wav),
            vocals_wet_path=wet,
            model_id=DEFAULT_DEREVERB_MODEL,
            chunks=1,
            vocals_stats=stats,
            vocals_wet_stats=stats,
        )

    def _fake_lead(vocals_wav: Path, work_dir: Path, **_: object) -> pipeline_mod.LeadIsolationResult:
        counts["lead"] += 1
        backing = Path(work_dir) / "vocals_backing.wav"
        backing.write_bytes(Path(vocals_wav).read_bytes())
        stats = AudioStats(0.5, sr, 2, -20.0, -23.0, 1.0)
        return pipeline_mod.LeadIsolationResult(
            vocals_path=Path(vocals_wav),
            vocals_backing_path=backing,
            model_id=DEFAULT_LEAD_MODEL,
            chunks=1,
            vocals_stats=stats,
            vocals_backing_stats=stats,
        )

    def _fake_analyze(vocals_wav: Path, work_dir: Path, **_: object) -> tuple[VocalAnalysis, Path]:
        counts["analyze"] += 1
        analysis = _fake_analysis(sr)
        out_json = save_vocal_analysis(analysis, Path(work_dir) / "vocal_analysis.json")
        return analysis, out_json

    def _fake_transcribe(vocals_wav: Path, work_dir: Path, **_: object) -> TranscribeResult:
        counts["transcribe"] += 1
        tr = Transcript(
            source_path=str(vocals_wav),
            language="en",
            model_id="whisper-large-v3-turbo",
            duration_sec=0.5,
            segments=[TranscriptSegment("hello", 0.05, 0.45)],
            text="hello",
            detected_language="en",
        )
        tr_path = save_transcript(tr, Path(work_dir) / "transcript.json")
        lyr_path = Path(work_dir) / "lyrics.txt"
        lyr_path.write_text("hello", encoding="utf-8")
        return TranscribeResult(transcript=tr, transcript_path=tr_path, lyrics_path=lyr_path)

    def _fake_align(vocals_wav: Path, lyrics_text: str, work_dir: Path, **kw: object) -> tuple[LyricsAlignment, Path]:
        counts["align"] += 1
        alignment = _fake_alignment(str(kw.get("language", "en")))
        out_json = save_alignment(alignment, Path(work_dir) / "alignment.json")
        return alignment, out_json

    def _fake_plan(analysis: VocalAnalysis, alignment: LyricsAlignment, **kw: object) -> PlanResult:
        counts["plan"] += 1
        return PlanResult(
            song_ir=_fake_song_ir(alignment.language),
            word_count=1,
            syllable_count=1,
            phrase_count=1,
            used_lexicon=False,
            elapsed_sec=0.01,
        )

    def _fake_render(ir: SongIR, out_wav: Path, *, tele_path: Path | None = None, **_: object) -> Path:
        counts["render"] += 1
        sf.write(str(out_wav), _sine(220.0, 0.5, sr=sr, amp=0.2), sr, subtype="FLOAT")
        if tele_path is not None:
            Path(tele_path).write_bytes(b"CHTL")
        return Path(out_wav)

    def _fake_mix(vocal_wav: Path, out_wav: Path, *, config: MixConfig | None = None, **_: object) -> MixResult:
        counts["mix"] += 1
        gain_db = config.vocal_gain_db if config is not None else 0.0
        amp = 0.2 * (10.0 ** (gain_db / 20.0))
        stereo = np.stack([_sine(220.0, 0.5, sr=sr, amp=amp), _sine(220.0, 0.5, sr=sr, amp=amp)], axis=1)
        sf.write(str(out_wav), stereo, sr, subtype="PCM_24")
        stats = AudioStats(0.5, sr, 2, -14.0, -17.0, 1.0)
        return MixResult(Path(out_wav), sr, sr // 2, 0.5, -18.0, -14.0, -16.0, 2.0, -14.0, 0.0, -14.0, -17.0, stats, 0.01)

    def _fake_remux(source_video: Path, audio_wav: Path, video_out: Path, **_: object) -> Path:
        counts["remux"] += 1
        Path(video_out).write_bytes(b"remuxed-mp4")
        return Path(video_out)

    monkeypatch.setattr(pipeline_mod, "ingest_media", _fake_ingest)
    monkeypatch.setattr(pipeline_mod, "separate_audio", _fake_sep)
    monkeypatch.setattr(pipeline_mod, "dereverb_vocals", _fake_derev)
    monkeypatch.setattr(pipeline_mod, "isolate_lead_vocals", _fake_lead)
    monkeypatch.setattr(pipeline_mod, "analyze_vocals", _fake_analyze)
    monkeypatch.setattr(pipeline_mod, "transcribe_vocals", _fake_transcribe)
    monkeypatch.setattr(pipeline_mod, "align_lyrics", _fake_align)
    monkeypatch.setattr(pipeline_mod, "build_song_ir", _fake_plan)
    monkeypatch.setattr(pipeline_mod, "render_song_ir", _fake_render)
    monkeypatch.setattr(pipeline_mod, "mix_cover", _fake_mix)
    monkeypatch.setattr(pipeline_mod, "remux_audio_into_video", _fake_remux)

    cfg = CoverConfig(
        prepare=PrepareConfig(language="en", lead_only=True, dereverb="auto"),
        synthesize=SynthesizeConfig(plan=PlanConfig(language="en")),
    )
    events1: list[PipelineEvent] = []
    res1 = run_cover_pipeline(
        media, work, config=cfg, isolate_stages=False, on_event=events1.append
    )
    assert res1.cached_stages == ()
    assert all(v == 1 for v in counts.values())
    assert (work / CACHE_FILENAME).is_file()
    assert (work / "vocals_wet.wav").is_file()
    assert (work / "vocals_backing.wav").is_file()
    assert res1.synthesize.tele_path is not None and res1.synthesize.tele_path.is_file()

    # Run 2: exact same config -> 100% cache hit, zero stage re-executions.
    res2 = run_cover_pipeline(media, work, config=cfg, isolate_stages=False)
    assert set(res2.cached_stages) == {
        "ingest",
        "separate",
        "analyze",
        "transcribe",
        "align",
        "plan",
        "render",
        "mix",
        "remux",
    }
    assert all(v == 1 for v in counts.values())

    # Run 3: tweak mix gain -> upstream cached, only mix + remux re-run.
    remix_res = remix_cover(
        work,
        config=RemixConfig(mix=MixConfig(vocal_gain_db=1.5)),
        isolate_stages=False,
    )
    assert remix_res.cached_stages == ()
    assert counts["mix"] == 2
    assert counts["remux"] == 2
    assert counts["render"] == 1

    # Run 4: disabling dereverb & lead cleans stale vocals_wet.wav and vocals_backing.wav.
    cfg_no_extras = CoverConfig(
        prepare=PrepareConfig(language="en", lead_only=False, dereverb=None),
        synthesize=SynthesizeConfig(plan=PlanConfig(language="en")),
    )
    run_cover_pipeline(media, work, config=cfg_no_extras, isolate_stages=False)
    assert counts["separate"] == 2
    assert counts["dereverb"] == 1
    assert counts["lead"] == 1
    assert counts["plan"] == 1
    assert not (work / "vocals_wet.wav").exists()
    assert not (work / "vocals_backing.wav").exists()

    # Run 5: use_cache=False forces re-execution of downstream synthesis.
    synth_res = synthesize_cover(
        work,
        config=SynthesizeConfig(plan=PlanConfig(language="en")),
        isolate_stages=False,
        use_cache=False,
    )
    assert synth_res.cached_stages == ()
    assert counts["plan"] == 2
    assert counts["render"] == 2


def test_dereverb_vocals_and_isolate_lead_vocals_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "models"
    vocal_params = MdxNetParams(
        sample_rate=44_100, n_fft=512, hop_length=128, dim_f=256, dim_t=16, compensate=1.0,
        primary_stem="vocals", secondary_stem="instrumental",
    )
    reverb_params = MdxNetParams(
        sample_rate=44_100, n_fft=512, hop_length=128, dim_f=256, dim_t=16, compensate=1.0,
        primary_stem="reverb", secondary_stem="dry_vocals",
    )
    lead_params = MdxNetParams(
        sample_rate=44_100, n_fft=512, hop_length=128, dim_f=256, dim_t=16, compensate=1.0,
        primary_stem="vocals", secondary_stem="instrumental",
    )
    _register_scale_onnx(
        monkeypatch, cache_dir, model_id="test-voc", filename="voc.onnx",
        stage="separate", scale=0.6, params=vocal_params,
    )
    _register_scale_onnx(
        monkeypatch, cache_dir, model_id="test-derev", filename="derev.onnx",
        stage="dereverb", scale=0.25, params=reverb_params,
    )
    _register_scale_onnx(
        monkeypatch, cache_dir, model_id="test-lead", filename="lead.onnx",
        stage="lead", scale=0.8, params=lead_params,
    )

    sr = 44_100
    n = 3_840
    t = np.arange(n, dtype=np.float32) / sr
    stereo = np.stack([0.4 * np.sin(2.0 * np.pi * 440.0 * t), 0.3 * np.sin(2.0 * np.pi * 660.0 * t)], axis=1)
    in_wav = tmp_path / "mix.wav"
    sf.write(str(in_wav), stereo, sr, subtype="FLOAT")

    work_mono = tmp_path / "monolithic"
    res_mono = separate_audio(
        in_wav,
        work_mono,
        model_id="test-voc",
        dereverb_model_id="test-derev",
        lead_model_id="test-lead",
        models_dir=cache_dir,
        num_threads=1,
    )

    work_split = tmp_path / "split"
    separate_audio(in_wav, work_split, model_id="test-voc", models_dir=cache_dir, num_threads=1)
    dereverb_vocals(
        work_split / "vocals.wav", work_split, model_id="test-derev", models_dir=cache_dir, num_threads=1
    )
    isolate_lead_vocals(
        work_split / "vocals.wav", work_split, model_id="test-lead", models_dir=cache_dir, num_threads=1
    )

    for name in ("vocals.wav", "instrumental.wav", "vocals_wet.wav", "vocals_backing.wav"):
        a, sr_a = sf.read(str(work_mono / name), dtype="float32")
        b, sr_b = sf.read(str(work_split / name), dtype="float32")
        assert sr_a == sr_b
        assert np.max(np.abs(a - b)) < 1e-6
    assert res_mono.vocals_wet_path is not None
    assert res_mono.vocals_backing_path is not None
