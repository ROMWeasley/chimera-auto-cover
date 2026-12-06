"""Command-line entry point for chimera-auto-cover."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chimera_cover import __version__
from chimera_cover.ingest import IngestError, ingest_media
from chimera_cover.ir import DEFAULT_SAMPLE_RATE, load_song_ir
from chimera_cover.render import RenderError, find_renderer, render_request_file, render_song_ir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chimera-cover")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print package version")

    ingest_p = sub.add_parser("ingest", help="Probe and extract normalized WAV audio into a work dir")
    ingest_p.add_argument("input_media", type=Path, help="Input local audio or video file")
    ingest_p.add_argument("work_dir", type=Path, help="Output directory for audio_48k.wav and media_info.json")
    ingest_p.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Target sample rate (Hz)")
    ingest_p.add_argument("--channels", type=int, default=2, choices=(1, 2), help="Target channel count")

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
    except (IngestError, RenderError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 1


__all__ = ["build_parser", "find_renderer", "main"]

if __name__ == "__main__":
    sys.exit(main())
