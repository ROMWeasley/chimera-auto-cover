"""CLI subcommand (`chimera-cover web`) for launching the local Web Studio server."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import uvicorn

from chimera_cover.ui import TerminalUI
from chimera_cover.web.server import WebConfig, create_app
from chimera_cover.web.workspace import DEFAULT_MAX_UPLOAD_MIB


def register_web_subparser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    common: argparse.ArgumentParser,
) -> None:
    web_p = sub.add_parser(
        "web",
        parents=[common],
        help="Start the local 127.0.0.1 Web Studio backend server",
    )
    web_p.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Loopback TCP port to bind on 127.0.0.1 (default: 8765)",
    )
    web_p.add_argument(
        "-w",
        "--work-dir",
        type=Path,
        default=None,
        help="Optional persistent workspace directory (default: ephemeral temp dir)",
    )
    web_p.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Override local model cache directory",
    )
    web_p.add_argument(
        "--max-upload-mib",
        type=int,
        default=DEFAULT_MAX_UPLOAD_MIB,
        help=f"Maximum streaming media upload size in MiB (default: {DEFAULT_MAX_UPLOAD_MIB})",
    )
    web_p.add_argument(
        "--open",
        action="store_true",
        help="Open the authenticated Web Studio URL in the default browser",
    )


def build_web_config(args: argparse.Namespace) -> WebConfig:
    """Construct and validate WebConfig from parsed CLI arguments."""
    cfg = WebConfig(
        host="127.0.0.1",
        port=int(args.port),
        work_dir=args.work_dir,
        models_dir=args.models_dir,
        max_upload_mib=int(args.max_upload_mib),
    )
    cfg.validate()
    return cfg


def handle_web(args: argparse.Namespace, ui: TerminalUI) -> int:
    cfg = build_web_config(args)
    app = create_app(cfg)
    state = app.state.web

    mode_label = (
        f"ephemeral ({state.workspace.root_dir})"
        if state.workspace.ephemeral
        else f"persistent ({state.workspace.root_dir})"
    )
    ui.kv("Studio URL", state.launch_url)
    ui.kv("Workspace", mode_label)
    ui.kv("Max upload", f"{cfg.max_upload_mib} MiB")

    if getattr(args, "open", False):
        webbrowser.open(state.launch_url)

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=cfg.port,
        log_level="warning" if ui.quiet else "info",
    )
    return 0
