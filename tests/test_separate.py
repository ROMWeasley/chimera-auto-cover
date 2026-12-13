"""Offline tests for MDX-Net STFT/iSTFT, resampling, and ONNX stem separation."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from chimera_cover.cli import main as cli_main
from chimera_cover.models import DEFAULT_DEREVERB_MODEL, DEFAULT_LEAD_MODEL, MODEL_REGISTRY, MdxNetParams, ModelError, ModelSpec
from chimera_cover.separate import (
    SeparationError,
    _create_ort_session,
    compute_audio_stats,
    compute_wav_audio_stats,
    mdx_istft,
    mdx_stft,
    resample_stereo,
    resolve_dereverb_model,
    run_mdx_onnx,
    separate_audio,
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
    tensor_type = _pb_varint_field(1, 1) + _pb_bytes(2, dims)  # FLOAT = 1
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_bytes(1, name.encode()) + _pb_bytes(2, type_proto)


def _write_synthetic_scale_onnx(
    path: Path,
    *,
    dim_f: int,
    dim_t: int,
    scale: float,
) -> Path:
    """Write a minimal valid ONNX IR v8 / opset 13 graph computing Y = Mul(X, scale)."""
    shape = (1, 4, dim_f, dim_t)
    initializer = (
        _pb_varint_field(2, 1)  # FLOAT
        + _pb_bytes(8, b"scale")
        + _pb_bytes(9, struct.pack("<f", scale))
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
    model = (
        _pb_varint_field(1, 8)  # ir_version = 8
        + _pb_bytes(7, graph)
        + _pb_bytes(8, opset)
    )
    path.write_bytes(model)
    return path


def test_mdx_stft_istft_roundtrip_and_channel_order() -> None:
    n_fft = 512
    hop = 128
    dim_f = 256
    sr = 44_100
    length = hop * 15  # 1920 samples (> n_fft // 2)
    t = np.arange(length, dtype=np.float32) / sr
    left = 0.4 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.cos(2.0 * np.pi * 1_760.0 * t)
    right = 0.3 * np.sin(2.0 * np.pi * 660.0 * t + 0.4)
    stereo = np.vstack([left, right]).astype(np.float32)

    spec = mdx_stft(stereo, n_fft=n_fft, hop_length=hop, dim_f=dim_f)
    assert spec.shape == (1, 4, dim_f, length // hop + 1)
    assert spec.dtype == np.float32

    recon = mdx_istft(spec, n_fft=n_fft, hop_length=hop, length=length)
    assert recon.shape == stereo.shape
    assert np.max(np.abs(recon - stereo)) < 1e-4

    # Verify channel packing order: channels 0..1 are Left, 2..3 are Right.
    spec_left_only = spec.copy()
    spec_left_only[0, 2:] = 0.0
    recon_left_only = mdx_istft(spec_left_only, n_fft=n_fft, hop_length=hop, length=length)
    assert np.max(np.abs(recon_left_only[0] - stereo[0])) < 1e-4
    assert np.max(np.abs(recon_left_only[1])) < 1e-6


def test_resample_stereo_roundtrip_phase_and_length() -> None:
    sr_hi = 48_000
    sr_lo = 44_100
    n_samples = 48_000  # 1.0 s
    t = np.arange(n_samples, dtype=np.float32) / sr_hi
    sig = np.vstack(
        [
            0.35 * np.sin(2.0 * np.pi * 440.0 * t) + 0.2 * np.sin(2.0 * np.pi * 2_000.0 * t),
            0.25 * np.cos(2.0 * np.pi * 8_000.0 * t),
        ]
    ).astype(np.float32)

    mid = resample_stereo(sig, sr_hi, sr_lo)
    back = resample_stereo(mid, sr_lo, sr_hi, target_len=n_samples)
    assert back.shape == (2, n_samples)
    assert back.dtype == np.float32

    interior = slice(2_000, n_samples - 2_000)
    assert np.max(np.abs(back[:, interior] - sig[:, interior])) < 1e-3


@pytest.mark.parametrize("overlap", [0.25, 0.0])
def test_run_mdx_onnx_multi_chunk_overlap_and_silence(tmp_path: Path, overlap: float) -> None:
    params = MdxNetParams(
        sample_rate=44_100,
        n_fft=512,
        hop_length=128,
        dim_f=256,
        dim_t=16,
        compensate=1.05,
    )
    scale = 0.4
    onnx_path = _write_synthetic_scale_onnx(
        tmp_path / "scale_04.onnx",
        dim_f=params.dim_f,
        dim_t=params.dim_t,
        scale=scale,
    )
    chunk_size = params.hop_length * (params.dim_t - 1)  # 1920

    for n_samples in (1_000, int(chunk_size * 2.7)):
        t = np.arange(n_samples, dtype=np.float32) / params.sample_rate
        stereo = np.vstack(
            [
                0.35 * np.sin(2.0 * np.pi * 440.0 * t),
                0.25 * np.sin(2.0 * np.pi * 880.0 * t),
            ]
        ).astype(np.float32)

        out = run_mdx_onnx(stereo, onnx_path, params, overlap=overlap, num_threads=1)
        assert out.shape == stereo.shape
        assert np.all(np.isfinite(out))

        expected = stereo * (scale * params.compensate)
        margin = params.n_fft // 2
        if n_samples > 2 * margin:
            assert np.max(np.abs(out[:, margin:-margin] - expected[:, margin:-margin])) < 5e-3
        else:
            assert np.max(np.abs(out - expected)) < 5e-3

    silence = np.zeros((2, 2_048), dtype=np.float32)
    out_silence = run_mdx_onnx(silence, onnx_path, params, overlap=overlap, num_threads=1)
    assert np.array_equal(out_silence, silence)


def _register_synthetic_model(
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
    onnx_path = _write_synthetic_scale_onnx(
        cache_dir / filename,
        dim_f=params.dim_f,
        dim_t=params.dim_t,
        scale=scale,
    )
    payload = onnx_path.read_bytes()
    spec = ModelSpec(
        model_id=model_id,
        filename=filename,
        stage=stage,
        url=f"https://github.com/TRvlvr/model_repo/releases/download/tag/{filename}",
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        attribution="Synthetic Test",
        license_note="MIT",
        usage_caveat="Test fixture",
        mdx=params,
    )
    monkeypatch.setitem(MODEL_REGISTRY, model_id, spec)
    return onnx_path


def test_separate_audio_end_to_end_and_dereverb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "models"
    vocal_params = MdxNetParams(
        sample_rate=44_100,
        n_fft=512,
        hop_length=128,
        dim_f=256,
        dim_t=16,
        compensate=1.0,
        primary_stem="vocals",
        secondary_stem="instrumental",
    )
    reverb_params = MdxNetParams(
        sample_rate=44_100,
        n_fft=512,
        hop_length=128,
        dim_f=256,
        dim_t=16,
        compensate=1.0,
        primary_stem="reverb",
        secondary_stem="dry_vocals",
    )
    _register_synthetic_model(
        monkeypatch,
        cache_dir,
        model_id="synth-vocal",
        filename="synth_vocal.onnx",
        stage="separate",
        scale=0.6,
        params=vocal_params,
    )
    _register_synthetic_model(
        monkeypatch,
        cache_dir,
        model_id="synth-reverb",
        filename="synth_reverb.onnx",
        stage="dereverb",
        scale=0.25,
        params=reverb_params,
    )

    sr = 48_000
    n_samples = 12_000
    t = np.arange(n_samples, dtype=np.float32) / sr
    stereo = np.vstack(
        [
            0.3 * np.sin(2.0 * np.pi * 330.0 * t),
            0.2 * np.sin(2.0 * np.pi * 550.0 * t),
        ]
    ).astype(np.float32)

    in_stereo = tmp_path / "mix_stereo.wav"
    sf.write(in_stereo, stereo.T, sr, subtype="FLOAT")

    work_a = tmp_path / "work_stereo"
    stages: list[str] = []
    sep_progress: list[tuple[str, int, int]] = []
    res = separate_audio(
        in_stereo,
        work_a,
        model_id="synth-vocal",
        models_dir=cache_dir,
        num_threads=1,
        on_stage=lambda s, _: stages.append(s),
        on_progress=lambda s, d, t: sep_progress.append((s, d, t)),
    )
    assert res.vocals_wet_path is None
    assert res.sample_rate == sr
    assert res.num_samples == n_samples
    assert "separate" in stages and "write" in stages
    assert sep_progress[0][1] == 0 and sep_progress[-1][1] == sep_progress[-1][2]
    assert res.chunks_processed == sep_progress[-1][2]
    assert res.input_stats is not None and res.vocals_stats is not None and res.instrumental_stats is not None
    assert res.vocals_stats.active_ratio > 0.9

    silent_stats = compute_audio_stats(np.zeros((2, 4_800), dtype=np.float32), 48_000)
    assert silent_stats.peak_dbfs == float("-inf")
    assert silent_stats.active_ratio == 0.0

    voc, sr_v = sf.read(res.vocals_path, dtype="float32", always_2d=True)
    inst, sr_i = sf.read(res.instrumental_path, dtype="float32", always_2d=True)
    assert sr_v == sr and sr_i == sr
    assert voc.shape == (n_samples, 2)
    assert inst.shape == (n_samples, 2)
    assert sf.info(res.vocals_path).subtype == "FLOAT"
    assert np.max(np.abs((voc + inst).T - stereo)) < 1e-5
    assert np.max(np.abs(voc[1000:-1000].T - 0.6 * stereo[:, 1000:-1000])) < 5e-3

    # Mono WAV + dereverb pass
    in_mono = tmp_path / "mix_mono.wav"
    sf.write(in_mono, stereo[0], sr, subtype="FLOAT")
    work_b = tmp_path / "work_dereverb"
    res_dr = separate_audio(
        in_mono,
        work_b,
        model_id="synth-vocal",
        dereverb_model_id="synth-reverb",
        models_dir=cache_dir,
        num_threads=1,
    )
    assert res_dr.vocals_wet_path is not None and res_dr.vocals_wet_path.is_file()
    wet, _ = sf.read(res_dr.vocals_wet_path, dtype="float32", always_2d=True)
    dry, _ = sf.read(res_dr.vocals_path, dtype="float32", always_2d=True)
    assert wet.shape == (n_samples, 2)
    assert dry.shape == (n_samples, 2)
    assert np.max(np.abs(dry[1000:-1000] - 0.75 * wet[1000:-1000])) < 5e-3


def test_separate_rejects_bad_inputs_and_shape_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "models_err"
    params = MdxNetParams(
        sample_rate=44_100,
        n_fft=512,
        hop_length=128,
        dim_f=256,
        dim_t=16,
    )
    # Register a model whose ONNX graph has dim_t=8 while params expect dim_t=16.
    bad_onnx = _write_synthetic_scale_onnx(
        cache_dir_file := (tmp_path / "bad_shape.onnx"),
        dim_f=256,
        dim_t=8,
        scale=0.5,
    )
    payload = bad_onnx.read_bytes()
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "bad_shape.onnx").write_bytes(payload)
    monkeypatch.setitem(
        MODEL_REGISTRY,
        "bad-shape",
        ModelSpec(
            model_id="bad-shape",
            filename="bad_shape.onnx",
            stage="separate",
            url="https://github.com/TRvlvr/model_repo/releases/download/tag/bad_shape.onnx",
            sha256=hashlib.sha256(payload).hexdigest(),
            size_bytes=len(payload),
            attribution="Test",
            license_note="MIT",
            usage_caveat="Test",
            mdx=params,
        ),
    )

    wav = tmp_path / "ok.wav"
    sf.write(wav, np.zeros((4_800, 2), dtype=np.float32), 48_000, subtype="FLOAT")

    # Non-zero signal triggers ONNX execution (silence short-circuits).
    noisy = tmp_path / "noisy.wav"
    sf.write(noisy, 0.1 * np.ones((4_800, 2), dtype=np.float32), 48_000, subtype="FLOAT")
    with pytest.raises(SeparationError, match="axis 3 mismatch"):
        separate_audio(noisy, tmp_path / "w1", model_id="bad-shape", models_dir=cache_dir)

    with pytest.raises(SeparationError, match="URLs"):
        separate_audio("https://example.com/song.wav", tmp_path / "w2", models_dir=cache_dir)

    nan_wav = tmp_path / "nan.wav"
    sf.write(nan_wav, np.full((1_000, 2), np.nan, dtype=np.float32), 48_000, subtype="FLOAT")
    with pytest.raises(SeparationError, match="non-finite"):
        separate_audio(nan_wav, tmp_path / "w3", model_id="bad-shape", models_dir=cache_dir)

    four_ch = tmp_path / "four_ch.wav"
    sf.write(four_ch, np.zeros((1_000, 4), dtype=np.float32), 48_000, subtype="FLOAT")
    with pytest.raises(SeparationError, match="4 channels"):
        separate_audio(four_ch, tmp_path / "w4", model_id="bad-shape", models_dir=cache_dir)

    with pytest.raises(SeparationError, match="exceeds limit"):
        separate_audio(wav, tmp_path / "w5", model_id="bad-shape", models_dir=cache_dir, max_duration_sec=0.01)

    with pytest.raises(ValueError, match="overlap"):
        run_mdx_onnx(np.ones((2, 1_000), dtype=np.float32), cache_dir_file, params, overlap=1.0)


def test_cli_separate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "cli_models"
    params = MdxNetParams(
        sample_rate=44_100,
        n_fft=512,
        hop_length=128,
        dim_f=256,
        dim_t=16,
        compensate=1.0,
    )
    _register_synthetic_model(
        monkeypatch,
        cache_dir,
        model_id="cli-vocal",
        filename="cli_vocal.onnx",
        stage="separate",
        scale=0.5,
        params=params,
    )
    wav = tmp_path / "cli_in.wav"
    sf.write(wav, 0.2 * np.ones((4_800, 2), dtype=np.float32), 48_000, subtype="FLOAT")
    work = tmp_path / "cli_work"

    rc = cli_main(
        ["separate", str(wav), str(work), "--model", "cli-vocal", "--models-dir", str(cache_dir)]
    )
    assert rc == 0
    assert (work / "vocals.wav").is_file()
    assert (work / "instrumental.wav").is_file()


def test_separate_lead_isolation_and_auto_dereverb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "chain_models"
    params = MdxNetParams(
        sample_rate=44_100,
        n_fft=512,
        hop_length=128,
        dim_f=256,
        dim_t=16,
        compensate=1.0,
    )
    _register_synthetic_model(
        monkeypatch,
        cache_dir,
        model_id="chain-vocal",
        filename="chain_vocal.onnx",
        stage="separate",
        scale=0.6,
        params=params,
    )
    lead_backing_params = MdxNetParams(
        sample_rate=44_100,
        n_fft=512,
        hop_length=128,
        dim_f=256,
        dim_t=16,
        compensate=1.0,
        primary_stem="backing",
        secondary_stem="lead_vocals",
    )
    _register_synthetic_model(
        monkeypatch,
        cache_dir,
        model_id=DEFAULT_LEAD_MODEL,
        filename="chain_lead_backing.onnx",
        stage="lead",
        scale=0.25,
        params=lead_backing_params,
    )
    lead_direct_params = MdxNetParams(
        sample_rate=44_100,
        n_fft=512,
        hop_length=128,
        dim_f=256,
        dim_t=16,
        compensate=1.0,
        primary_stem="lead_vocals",
        secondary_stem="backing",
    )
    _register_synthetic_model(
        monkeypatch,
        cache_dir,
        model_id="lead-direct",
        filename="chain_lead_direct.onnx",
        stage="lead",
        scale=0.75,
        params=lead_direct_params,
    )

    # Missing default dereverb resolves to None; corrupt default raises ModelError.
    assert resolve_dereverb_model("auto", models_dir=cache_dir) is None
    reverb_params = MdxNetParams(
        sample_rate=44_100,
        n_fft=512,
        hop_length=128,
        dim_f=256,
        dim_t=16,
        compensate=1.0,
        primary_stem="reverb",
        secondary_stem="dry_vocals",
    )
    dereverb_path = _register_synthetic_model(
        monkeypatch,
        cache_dir,
        model_id=DEFAULT_DEREVERB_MODEL,
        filename="chain_reverb.onnx",
        stage="dereverb",
        scale=0.2,
        params=reverb_params,
    )
    assert resolve_dereverb_model("auto", models_dir=cache_dir) == DEFAULT_DEREVERB_MODEL

    sr = 48_000
    n_samples = 12_000
    t = np.arange(n_samples, dtype=np.float32) / sr
    stereo = np.vstack(
        [
            0.3 * np.sin(2.0 * np.pi * 330.0 * t),
            0.2 * np.sin(2.0 * np.pi * 550.0 * t),
        ]
    ).astype(np.float32)
    wav = tmp_path / "mix.wav"
    sf.write(wav, stereo.T, sr, subtype="FLOAT")

    # Separate + auto dereverb (0.8x) + lead (0.75x).
    res = separate_audio(
        wav,
        tmp_path / "work_chain",
        model_id="chain-vocal",
        lead_model_id=DEFAULT_LEAD_MODEL,
        dereverb_model_id="auto",
        models_dir=cache_dir,
        num_threads=1,
    )
    assert res.lead_model_id == DEFAULT_LEAD_MODEL
    assert res.dereverb_model_id == DEFAULT_DEREVERB_MODEL
    assert res.lead_fallback_reason is None
    assert res.vocals_backing_path is not None and res.vocals_backing_path.is_file()
    assert res.vocals_wet_path is not None and res.vocals_wet_path.is_file()
    backing, _ = sf.read(res.vocals_backing_path, dtype="float32", always_2d=True)
    wet, _ = sf.read(res.vocals_wet_path, dtype="float32", always_2d=True)
    dry, _ = sf.read(res.vocals_path, dtype="float32", always_2d=True)
    # wet = 0.6; after dereverb = 0.6 * 0.8 = 0.48; backing = 0.48 * 0.25 = 0.12; final = 0.48 * 0.75 = 0.36.
    assert np.max(np.abs(wet[1000:-1000].T - 0.60 * stereo[:, 1000:-1000])) < 5e-3
    assert np.max(np.abs(backing[1000:-1000].T - 0.12 * stereo[:, 1000:-1000])) < 5e-3
    assert np.max(np.abs(dry[1000:-1000].T - 0.36 * stereo[:, 1000:-1000])) < 5e-3

    # Collapsing lead model (95% stripped into backing -> -26 dB) triggers safe fallback by default.
    _register_synthetic_model(
        monkeypatch,
        cache_dir,
        model_id="lead-collapse",
        filename="chain_lead_collapse.onnx",
        stage="lead",
        scale=0.95,
        params=lead_backing_params,
    )
    res_fb = separate_audio(
        wav,
        tmp_path / "work_collapse_fb",
        model_id="chain-vocal",
        lead_model_id="lead-collapse",
        models_dir=cache_dir,
        num_threads=1,
    )
    assert res_fb.lead_fallback_reason is not None
    assert res_fb.vocals_backing_path is None
    kept_voc, _ = sf.read(res_fb.vocals_path, dtype="float32", always_2d=True)
    assert np.max(np.abs(kept_voc[1000:-1000].T - 0.60 * stereo[:, 1000:-1000])) < 5e-3

    res_nofb = separate_audio(
        wav,
        tmp_path / "work_collapse_nofb",
        model_id="chain-vocal",
        lead_model_id="lead-collapse",
        lead_fallback=False,
        models_dir=cache_dir,
        num_threads=1,
    )
    assert res_nofb.lead_fallback_reason is None
    assert res_nofb.vocals_backing_path is not None and res_nofb.vocals_backing_path.is_file()
    forced_voc, _ = sf.read(res_nofb.vocals_path, dtype="float32", always_2d=True)
    assert np.max(np.abs(forced_voc[1000:-1000].T - 0.03 * stereo[:, 1000:-1000])) < 5e-3

    # Direct primary_stem='lead_vocals' yields matching lead/backing stems.
    res_direct = separate_audio(
        wav,
        tmp_path / "work_direct",
        model_id="chain-vocal",
        lead_model_id="lead-direct",
        models_dir=cache_dir,
        num_threads=1,
    )
    assert res_direct.vocals_backing_path is not None
    lead_d, _ = sf.read(res_direct.vocals_path, dtype="float32", always_2d=True)
    back_d, _ = sf.read(res_direct.vocals_backing_path, dtype="float32", always_2d=True)
    assert np.max(np.abs(lead_d[1000:-1000].T - 0.45 * stereo[:, 1000:-1000])) < 5e-3
    assert np.max(np.abs(back_d[1000:-1000].T - 0.15 * stereo[:, 1000:-1000])) < 5e-3

    # CLI --lead-only auto-enables installed dereverb; --no-dereverb disables it.
    rc_auto = cli_main(
        [
            "separate",
            str(wav),
            str(tmp_path / "cli_lead_auto"),
            "--model",
            "chain-vocal",
            "--lead-only",
            "--models-dir",
            str(cache_dir),
            "--no-color",
        ]
    )
    assert rc_auto == 0
    out_auto = capsys.readouterr().out
    assert DEFAULT_LEAD_MODEL in out_auto
    assert DEFAULT_DEREVERB_MODEL in out_auto
    assert "Vocals (backing)" in out_auto
    assert (tmp_path / "cli_lead_auto" / "vocals_backing.wav").is_file()
    assert (tmp_path / "cli_lead_auto" / "vocals_wet.wav").is_file()
    assert not any(p.name.startswith(".sep_tmp_") for p in (tmp_path / "cli_lead_auto").iterdir())

    rc_no_dr = cli_main(
        [
            "separate",
            str(wav),
            str(tmp_path / "cli_no_dr"),
            "--model",
            "chain-vocal",
            "--no-dereverb",
            "--models-dir",
            str(cache_dir),
            "--quiet",
        ]
    )
    assert rc_no_dr == 0
    assert not (tmp_path / "cli_no_dr" / "vocals_wet.wav").exists()

    # Corrupt installed dereverb fails loudly instead of silently skipping.
    dereverb_path.write_bytes(b"corrupt")
    with pytest.raises(ModelError, match="corrupt"):
        resolve_dereverb_model("auto", models_dir=cache_dir)


def test_streaming_audio_stats_ort_arena_and_temp_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onnxruntime as ort

    # Parity on non-contiguous .T stereo buffer and short (< hop) clip.
    sr = 48_000
    t = np.arange(sr // 2 + 123, dtype=np.float32) / sr
    ch0 = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    ch1 = 0.15 * np.sin(2.0 * np.pi * 330.0 * t)
    stereo_nc = np.column_stack([ch0, ch1]).T  # non-contiguous (2, N)

    stats = compute_audio_stats(stereo_nc, sr)
    arr64 = np.asarray(stereo_nc, dtype=np.float64)
    exp_peak = 20.0 * np.log10(np.max(np.abs(arr64)))
    exp_rms = 20.0 * np.log10(np.sqrt(np.mean(arr64 * arr64)))
    assert stats.peak_dbfs == pytest.approx(float(exp_peak), abs=1e-6)
    assert stats.rms_dbfs == pytest.approx(float(exp_rms), abs=1e-6)

    wav_path = tmp_path / "stats.wav"
    sf.write(wav_path, stereo_nc.T, sr, subtype="FLOAT")
    wav_stats = compute_wav_audio_stats(wav_path)
    assert wav_stats.peak_dbfs == pytest.approx(stats.peak_dbfs, abs=1e-6)
    assert wav_stats.rms_dbfs == pytest.approx(stats.rms_dbfs, abs=1e-6)
    assert wav_stats.active_ratio == pytest.approx(stats.active_ratio, abs=1e-6)

    # Short (< 100 ms hop) clip no longer raises reshape ValueError.
    short = np.full((2, 500), 0.25, dtype=np.float32)
    short_stats = compute_audio_stats(short, sr)
    assert short_stats.active_ratio == pytest.approx(1.0)

    # ORT session disables CPU memory arena to prevent power-of-2 BFC arena bloat.
    seen_opts: list[ort.SessionOptions] = []

    class _DummySession:
        def __init__(self, path: str, sess_options: ort.SessionOptions, providers: list[str]) -> None:
            seen_opts.append(sess_options)

    monkeypatch.setattr(ort, "InferenceSession", _DummySession)
    _create_ort_session(tmp_path / "dummy.onnx", num_threads=2)
    assert len(seen_opts) == 1
    assert seen_opts[0].enable_cpu_mem_arena is False
