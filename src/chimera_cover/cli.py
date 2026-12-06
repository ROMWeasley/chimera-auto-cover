"""Command-line entry point for chimera-auto-cover."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chimera_cover import __version__
from chimera_cover.ingest import IngestError, ingest_media
from chimera_cover.ir import DEFAULT_SAMPLE_RATE, load_song_ir
from chimera_cover.models import (
    DEFAULT_VOCAL_MODEL,
    ModelError,
    default_models_dir,
    download_model,
    get_model_spec,
    list_models,
    model_local_status,
    verify_model,
)
from chimera_cover.render import RenderError, find_renderer, render_request_file, render_song_ir
from chimera_cover.separate import SeparationError, separate_audio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chimera-cover")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print package version")

    ingest_p = sub.add_parser("ingest", help="Probe and extract normalized WAV audio into a work dir")
    ingest_p.add_argument("input_media", type=Path, help="Input local audio or video file")
    ingest_p.add_argument("work_dir", type=Path, help="Output directory for audio_48k.wav and media_info.json")
    ingest_p.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Target sample rate (Hz)")
    ingest_p.add_argument("--channels", type=int, default=2, choices=(1, 2), help="Target channel count")

    models_p = sub.add_parser("models", help="List, download, or verify pinned ONNX models")
    models_sub = models_p.add_subparsers(dest="models_command", required=True)

    models_list_p = models_sub.add_parser("list", help="List registered models and local cache status")
    models_list_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")

    models_dl_p = models_sub.add_parser("download", help="Download and SHA-256-verify a pinned ONNX model")
    models_dl_p.add_argument("model_id", help="Registered model ID (see: chimera-cover models list)")
    models_dl_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    models_dl_p.add_argument("--force", action="store_true", help="Re-download even if a file already exists")

    models_ver_p = models_sub.add_parser("verify", help="Verify locally cached model SHA-256 checksums")
    models_ver_p.add_argument("model_id", nargs="?", default=None, help="Optional specific model ID to verify")
    models_ver_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")

    sep_p = sub.add_parser("separate", help="Separate WAV audio into vocals.wav and instrumental.wav offline")
    sep_p.add_argument("input_wav", type=Path, help="Input mono or stereo WAV file")
    sep_p.add_argument("work_dir", type=Path, help="Output directory for vocals.wav and instrumental.wav")
    sep_p.add_argument("--model", default=DEFAULT_VOCAL_MODEL, help="Vocal separation model ID")
    sep_p.add_argument("--dereverb", default=None, help="Optional de-reverb model ID (e.g. foxjoy-reverb-hq)")
    sep_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    sep_p.add_argument("--overlap", type=float, default=0.25, help="Chunk overlap ratio in [0.0, 0.75]")
    sep_p.add_argument("--threads", type=int, default=2, help="ONNX Runtime intra-op CPU threads (1-4)")

    render_ir_p = sub.add_parser("render-ir", help="Render a RenderRequest JSON via chimera-render")
    render_ir_p.add_argument("request", type=Path, help="Path to RenderRequest JSON")
    render_ir_p.add_argument("out_wav", type=Path, help="Output WAV path")
    render_ir_p.add_argument("--tele", type=Path, default=None, help="Optional output .tele path")
    render_ir_p.add_argument("--float", dest="float_pcm", action="store_true", help="Write 32-bit float WAV")

    render_song_p = sub.add_parser("render-song", help="Validate and render a SongIR JSON via chimera-render")
    render_song_p.add_argument("song_ir", type=Path, help="Path to SongIR v1 JSON")
    render_song_p.add_argument("out_wav", type=Path, help="Output WAV path")
    render_song_p.add_argument("--tele", type=Path, default=None, help="Optional output .tele path")
    render_song_p.add_argument("--float", dest="float_pcm", action="store_true", help="Write 32-bit float WAV")
    render_song_p.add_argument("--keep-request", type=Path, default=None, help="Save exported RenderRequest JSON")
    return parser


def _handle_models(args: argparse.Namespace) -> int:
    if args.models_command == "list":
        for spec in list_models():
            status, path = model_local_status(spec.model_id, models_dir=args.models_dir)
            size_mb = spec.size_bytes / 1_000_000
            print(
                f"{spec.model_id}\t{spec.stage}\t{size_mb:.1f} MB\t{status}\t{path}\n"
                f"  attribution: {spec.attribution}\n"
                f"  caveat: {spec.usage_caveat}"
            )
        return 0

    if args.models_command == "download":
        spec = get_model_spec(args.model_id)
        print(f"model: {spec.model_id} ({spec.filename})")
        print(f"attribution: {spec.attribution}")
        print(f"license: {spec.license_note}")
        print(f"caveat: {spec.usage_caveat}")
        dest = download_model(
            args.model_id,
            models_dir=args.models_dir,
            force=args.force,
        )
        print(f"verified: {dest}")
        return 0

    if args.models_command == "verify":
        if args.model_id is not None:
            dest = verify_model(args.model_id, models_dir=args.models_dir)
            print(f"verified {args.model_id}: {dest}")
            return 0

        verified_any = False
        for spec in list_models():
            status, _ = model_local_status(spec.model_id, models_dir=args.models_dir)
            if status != "missing":
                dest = verify_model(spec.model_id, models_dir=args.models_dir)
                print(f"verified {spec.model_id}: {dest}")
                verified_any = True
        if not verified_any:
            cache_dir = default_models_dir(args.models_dir)
            print(f"no models installed in {cache_dir}")
        return 0

    return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "version":
            print(f"chimera-auto-cover {__version__}")
            return 0

        if args.command == "ingest":
            res = ingest_media(
                args.input_media,
                args.work_dir,
                sample_rate=args.sample_rate,
                channels=args.channels,
            )
            print(f"ingested {res.info.duration_sec:.2f}s -> {res.audio_wav_path}")
            return 0

        if args.command == "models":
            return _handle_models(args)

        if args.command == "separate":
            res = separate_audio(
                args.input_wav,
                args.work_dir,
                model_id=args.model,
                dereverb_model_id=args.dereverb,
                models_dir=args.models_dir,
                overlap=args.overlap,
                num_threads=args.threads,
            )
            print(f"vocals -> {res.vocals_path}")
            print(f"instrumental -> {res.instrumental_path}")
            if res.vocals_wet_path is not None:
                print(f"vocals_wet -> {res.vocals_wet_path}")
            return 0

        if args.command == "render-ir":
            render_request_file(
                args.request,
                args.out_wav,
                tele_path=args.tele,
                float_pcm=args.float_pcm,
            )
            return 0

        if args.command == "render-song":
            ir = load_song_ir(args.song_ir)
            render_song_ir(
                ir,
                args.out_wav,
                tele_path=args.tele,
                float_pcm=args.float_pcm,
                keep_request_path=args.keep_request,
            )
            return 0
    except (IngestError, ModelError, SeparationError, RenderError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 1


__all__ = ["build_parser", "find_renderer", "main"]

if __name__ == "__main__":
    sys.exit(main())
