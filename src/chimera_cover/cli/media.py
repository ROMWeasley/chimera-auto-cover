"""Media probing, ingest, and model registry CLI commands."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from chimera_cover.cli._common import (
    channel_label,
    format_audio_stream,
    format_bytes_pair,
    format_bytes_rate,
    format_realtime_rate,
    format_sec_pair,
    format_video_stream,
    print_media_info,
)
from chimera_cover.ingest import ingest_media, probe_media
from chimera_cover.ir import DEFAULT_SAMPLE_RATE
from chimera_cover.models import (
    default_models_dir,
    download_model,
    get_model_spec,
    list_models,
    model_local_status,
    verify_model,
)
from chimera_cover.ui import ProgressBar, TerminalUI, format_bytes, format_duration, format_hz, sanitize_text


def register_media_subparsers(sub: argparse._SubParsersAction[argparse.ArgumentParser], common: argparse.ArgumentParser) -> None:
    probe_p = sub.add_parser("probe", parents=[common], help="Inspect local audio or video file metadata")
    probe_p.add_argument("input_media", type=Path, help="Input local audio or video file")

    ingest_p = sub.add_parser("ingest", parents=[common], help="Probe and extract normalized WAV audio into a work dir")
    ingest_p.add_argument("input_media", type=Path, help="Input local audio or video file")
    ingest_p.add_argument("work_dir", type=Path, help="Output directory for audio_48k.wav and media_info.json")
    ingest_p.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Target sample rate (Hz)")
    ingest_p.add_argument("--channels", type=int, default=2, choices=(1, 2), help="Target channel count")

    models_p = sub.add_parser("models", parents=[common], help="List, download, or verify pinned ONNX models")
    models_sub = models_p.add_subparsers(dest="models_command", required=True)

    models_list_p = models_sub.add_parser(
        "list", parents=[common], help="List registered models and local cache status"
    )
    models_list_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")

    models_dl_p = models_sub.add_parser(
        "download", parents=[common], help="Download and SHA-256-verify a pinned ONNX model"
    )
    models_dl_p.add_argument("model_id", help="Registered model ID (see: chimera-cover models list)")
    models_dl_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    models_dl_p.add_argument("--force", action="store_true", help="Re-download even if a file already exists")

    models_ver_p = models_sub.add_parser(
        "verify", parents=[common], help="Verify locally cached model SHA-256 checksums"
    )
    models_ver_p.add_argument("model_id", nargs="?", default=None, help="Optional specific model ID to verify")
    models_ver_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")


def handle_probe(args: argparse.Namespace, ui: TerminalUI) -> int:
    info = probe_media(args.input_media)
    if ui.quiet:
        size_part = f" | {format_bytes(info.file_size_bytes)}" if info.file_size_bytes is not None else ""
        print(
            sanitize_text(
                f"{Path(info.source_path).name}: {format_duration(info.duration_sec)}"
                f"{size_part} | audio={format_audio_stream(info)} | video={format_video_stream(info)}"
            )
        )
        return 0
    print_media_info(ui, info)
    return 0


def handle_ingest(args: argparse.Namespace, ui: TerminalUI) -> int:
    info = probe_media(args.input_media)
    print_media_info(ui, info)

    t0 = time.monotonic()
    with ui.progress(
        "Extracting audio",
        total=info.duration_sec,
        format_amount=format_sec_pair,
        format_rate=format_realtime_rate,
    ) as bar:
        res = ingest_media(
            args.input_media,
            args.work_dir,
            sample_rate=args.sample_rate,
            channels=args.channels,
            on_progress=lambda done, total: bar.update(done, total),
        )
        bar.finish()

    if ui.quiet:
        print(f"ingested {res.info.duration_sec:.2f}s -> {sanitize_text(res.audio_wav_path)}")
        return 0

    elapsed = time.monotonic() - t0
    wav_size = res.audio_wav_path.stat().st_size if res.audio_wav_path.is_file() else 0
    ui.section("Ingest Output")
    ui.kv_block(
        [
            (
                "Audio WAV",
                f"{res.audio_wav_path} ({format_bytes(wav_size)}, "
                f"{format_hz(args.sample_rate)}, {channel_label(args.channels)}, float32)",
            ),
            ("Media JSON", str(res.media_info_path)),
            ("Elapsed", format_duration(elapsed)),
        ]
    )
    return 0


def handle_models(args: argparse.Namespace, ui: TerminalUI) -> int:
    if args.models_command == "list":
        cache_dir = default_models_dir(args.models_dir)
        if not ui.quiet:
            ui.section("Registered Models")
            ui.kv("Cache dir", str(cache_dir), label_width=13)
        for spec in list_models():
            status, path = model_local_status(spec.model_id, models_dir=args.models_dir)
            total_bytes = spec.total_size_bytes
            if ui.quiet:
                print(
                    sanitize_text(
                        f"{spec.model_id}\t{spec.stage}\t{format_bytes(total_bytes)}\t{status}\t{path}"
                    )
                )
                continue
            print()
            print(
                sanitize_text(f"{spec.model_id} ")
                + ui.badge(status)
                + sanitize_text(f"  ({spec.stage}, {format_bytes(total_bytes)})")
            )
            detail_rows: list[tuple[str, object]] = []
            if spec.mdx is not None:
                detail_rows.append(("File", spec.filename))
                detail_rows.append(
                    (
                        "MDX params",
                        f"{format_hz(spec.mdx.sample_rate)}, n_fft={spec.mdx.n_fft}, "
                        f"hop={spec.mdx.hop_length}, dim_f={spec.mdx.dim_f}, dim_t={spec.mdx.dim_t}",
                    )
                )
            elif spec.ctc is not None:
                detail_rows.append(("Bundle dir", spec.filename))
                detail_rows.append(
                    (
                        "CTC aligner",
                        f"lang={spec.ctc.language}, {format_hz(spec.ctc.sample_rate)}, "
                        f"{len(spec.files)} files (SafeTensors)",
                    )
                )
                if spec.ctc.repo_id:
                    rev_short = spec.ctc.revision[:12] if spec.ctc.revision else "pinned"
                    detail_rows.append(("Repo", f"{spec.ctc.repo_id} @ {rev_short}"))
            elif spec.asr is not None:
                detail_rows.append(("Bundle dir", spec.filename))
                mode_label = "multilingual" if spec.asr.multilingual else "monolingual"
                detail_rows.append(
                    (
                        "Whisper ASR",
                        f"{format_hz(spec.asr.sample_rate)}, {mode_label}, "
                        f"{len(spec.files)} files (SafeTensors)",
                    )
                )
                if spec.asr.repo_id:
                    rev_short = spec.asr.revision[:12] if spec.asr.revision else "pinned"
                    detail_rows.append(("Repo", f"{spec.asr.repo_id} @ {rev_short}"))
            elif spec.vad is not None:
                detail_rows.append(("File", spec.filename))
                detail_rows.append(
                    (
                        "VAD params",
                        f"{format_hz(spec.vad.sample_rate)}, window={spec.vad.window_samples} samples, ONNX",
                    )
                )
                if spec.vad.repo_id:
                    rev_short = spec.vad.revision[:12] if spec.vad.revision else "pinned"
                    detail_rows.append(("Repo", f"{spec.vad.repo_id} @ {rev_short}"))
            elif spec.lexicon is not None:
                detail_rows.append(("File", spec.filename))
                detail_rows.append(
                    (
                        "Lexicon",
                        f"lang={spec.lexicon.language}, format={spec.lexicon.format}",
                    )
                )
                if spec.lexicon.repo_id:
                    rev_short = spec.lexicon.revision[:12] if spec.lexicon.revision else "pinned"
                    detail_rows.append(("Repo", f"{spec.lexicon.repo_id} @ {rev_short}"))
            else:
                detail_rows.append(("Artifact", spec.filename))
            detail_rows.extend(
                [
                    ("Path", str(path)),
                    ("Attribution", spec.attribution),
                    ("Caveat", spec.usage_caveat),
                ]
            )
            ui.kv_block(detail_rows)
        return 0

    if args.models_command == "download":
        spec = get_model_spec(args.model_id)
        total_bytes = spec.total_size_bytes
        if not ui.quiet:
            ui.section("Model Download")
            ui.kv_block(
                [
                    ("Model ID", spec.model_id),
                    (
                        "Bundle" if spec.is_bundle else "File",
                        f"{spec.filename} ({format_bytes(total_bytes)})",
                    ),
                    ("Stage", spec.stage),
                    ("Attribution", spec.attribution),
                    ("License", spec.license_note),
                    ("Caveat", spec.usage_caveat),
                ]
            )

        t0 = time.monotonic()
        active_bar: ProgressBar | None = None

        def _on_status(status: str) -> None:
            nonlocal active_bar
            if active_bar is not None:
                active_bar.finish()
            label = (
                f"Verifying cached {spec.model_id}"
                if status == "verifying_cached"
                else f"Downloading {spec.model_id}"
            )
            active_bar = ui.progress(
                label,
                total=float(total_bytes),
                format_amount=format_bytes_pair,
                format_rate=format_bytes_rate,
            )
            active_bar.__enter__()

        def _on_progress(done: int, total: int) -> None:
            if active_bar is not None:
                active_bar.update(float(done), float(total))

        try:
            dest = download_model(
                args.model_id,
                models_dir=args.models_dir,
                force=args.force,
                on_status=_on_status,
                on_progress=_on_progress,
            )
            if active_bar is not None:
                active_bar.finish()
        except BaseException:
            if active_bar is not None:
                active_bar.__exit__(*sys.exc_info())
            raise

        elapsed = time.monotonic() - t0
        if ui.quiet:
            print(f"verified: {sanitize_text(dest)}")
            return 0
        ui.kv_block(
            [
                ("SHA-256", f"{spec.manifest_sha256[:16]}... (verified)"),
                ("Saved to", str(dest)),
                ("Elapsed", format_duration(elapsed)),
            ]
        )
        return 0

    if args.models_command == "verify":
        def _verify_with_bar(model_id: str) -> Path:
            spec = get_model_spec(model_id)
            with ui.progress(
                f"Verifying {model_id}",
                total=float(spec.total_size_bytes),
                format_amount=format_bytes_pair,
                format_rate=format_bytes_rate,
            ) as bar:
                dest = verify_model(
                    model_id,
                    models_dir=args.models_dir,
                    on_progress=lambda done, total: bar.update(float(done), float(total)),
                )
                bar.finish()
                return dest

        if args.model_id is not None:
            dest = _verify_with_bar(args.model_id)
            spec = get_model_spec(args.model_id)
            print(
                sanitize_text(
                    f"verified {args.model_id} (sha256:{spec.manifest_sha256[:12]}...): {dest}"
                )
            )
            return 0

        verified_any = False
        for spec in list_models():
            status, _ = model_local_status(spec.model_id, models_dir=args.models_dir)
            if status != "missing":
                dest = _verify_with_bar(spec.model_id)
                print(
                    sanitize_text(
                        f"verified {spec.model_id} (sha256:{spec.manifest_sha256[:12]}...): {dest}"
                    )
                )
                verified_any = True
        if not verified_any:
            cache_dir = default_models_dir(args.models_dir)
            print(sanitize_text(f"no models installed in {cache_dir}"))
        return 0

    return 1
