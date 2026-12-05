"""Command-line entry point for chimera-auto-cover."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from chimera_cover import __version__


def find_renderer() -> Path:
    """Locate the compiled chimera-render binary."""
    repo_root = Path(__file__).resolve().parents[2]
    for profile in ("release", "debug"):
        candidate = repo_root / "target" / profile / "chimera-render"
        if candidate.is_file():
            return candidate
    on_path = shutil.which("chimera-render")
    if on_path:
        return Path(on_path)
    raise FileNotFoundError(
        "chimera-render binary not found. Build it with: cargo build --release --locked"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chimera-cover")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print package version")

    render_p = sub.add_parser("render-ir", help="Render a RenderRequest JSON via chimera-render")
    render_p.add_argument("request", type=Path, help="Path to RenderRequest JSON")
    render_p.add_argument("out_wav", type=Path, help="Output WAV path")
    render_p.add_argument("--tele", type=Path, default=None, help="Optional output .tele path")
    render_p.add_argument("--float", dest="float_pcm", action="store_true", help="Write 32-bit float WAV")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"chimera-auto-cover {__version__}")
        return 0

    if args.command == "render-ir":
        renderer = find_renderer()
        cmd = [str(renderer), str(args.request), str(args.out_wav)]
        if args.tele is not None:
            cmd.extend(["--tele", str(args.tele)])
        if args.float_pcm:
            cmd.append("--float")
        subprocess.run(cmd, check=True)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
