"""Command-line package for chimera-auto-cover."""

from __future__ import annotations

import argparse
import sys

from chimera_cover import __version__
from chimera_cover.align import AlignmentError
from chimera_cover.analyze import AnalysisError
from chimera_cover.diagnose import DiagnoseError
from chimera_cover.cli._common import common_flags_parser
from chimera_cover.cli.cover import handle_cover, register_cover_subparser
from chimera_cover.cli.diagnose import handle_diagnose, register_diagnose_subparser
from chimera_cover.cli.media import handle_ingest, handle_models, handle_probe, register_media_subparsers
from chimera_cover.cli.render import (
    handle_mix,
    handle_render_ir,
    handle_render_song,
    register_render_subparsers,
)
from chimera_cover.cli.stages import (
    handle_align,
    handle_analyze,
    handle_plan,
    handle_separate,
    handle_transcribe,
    register_stage_subparsers,
)
from chimera_cover.cli.web import handle_web, register_web_subparser
from chimera_cover.ingest import IngestError
from chimera_cover.mix import MixError
from chimera_cover.models import ModelError
from chimera_cover.phonetics import PhoneticsError
from chimera_cover.pipeline import PipelineError
from chimera_cover.plan import PlanError
from chimera_cover.render import RenderError, find_renderer
from chimera_cover.separate import SeparationError
from chimera_cover.transcribe import TranscribeError
from chimera_cover.ui import TerminalUI, sanitize_text
from chimera_cover.web.jobs import JobError

__all__ = ["build_parser", "find_renderer", "main"]


def build_parser() -> argparse.ArgumentParser:
    common = common_flags_parser()
    parser = argparse.ArgumentParser(prog="chimera-cover", parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", parents=[common], help="Print package version")
    register_media_subparsers(sub, common)
    register_stage_subparsers(sub, common)
    register_render_subparsers(sub, common)
    register_cover_subparser(sub, common)
    register_diagnose_subparser(sub, common)
    register_web_subparser(sub, common)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ui = TerminalUI(
        quiet=bool(getattr(args, "quiet", False)),
        no_color=bool(getattr(args, "no_color", False)),
    )

    handlers = {
        "probe": handle_probe,
        "ingest": handle_ingest,
        "models": handle_models,
        "separate": handle_separate,
        "analyze": handle_analyze,
        "align": handle_align,
        "transcribe": handle_transcribe,
        "plan": handle_plan,
        "render-ir": handle_render_ir,
        "render-song": handle_render_song,
        "mix": handle_mix,
        "cover": handle_cover,
        "diagnose": handle_diagnose,
        "web": handle_web,
    }

    try:
        if args.command == "version":
            print(f"chimera-auto-cover {__version__}")
            return 0
        handler = handlers.get(args.command)
        if handler is not None:
            return handler(args, ui)
    except (
        IngestError,
        ModelError,
        SeparationError,
        AnalysisError,
        AlignmentError,
        TranscribeError,
        PhoneticsError,
        PlanError,
        PipelineError,
        DiagnoseError,
        RenderError,
        MixError,
        JobError,
        ValueError,
        OSError,
    ) as exc:
        print(f"error: {sanitize_text(exc)}", file=sys.stderr)
        return 1

    return 1
