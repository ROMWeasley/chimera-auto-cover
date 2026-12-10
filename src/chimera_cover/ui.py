"""Zero-dependency terminal UI formatting, progress bars, and ANSI sanitization."""

from __future__ import annotations

import math
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from typing import TextIO

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def sanitize_text(value: object) -> str:
    """Strip ANSI escape sequences and replace control characters with spaces."""
    cleaned = _ANSI_ESCAPE_RE.sub("", str(value))
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    return cleaned


def format_bytes(num_bytes: int) -> str:
    """Format a byte count using decimal units (B, KB, MB, GB)."""
    n = max(0, int(num_bytes))
    if n < 1_000:
        return f"{n} B"
    if n < 1_000_000:
        return f"{n / 1_000:.1f} KB"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.1f} MB"
    return f"{n / 1_000_000_000:.2f} GB"


def format_duration(seconds: float) -> str:
    """Format a duration in seconds into a compact human-readable string."""
    if not math.isfinite(seconds) or seconds < 0.0:
        return "0.0s"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    if seconds < 3_600.0:
        mins = int(seconds // 60)
        rem = seconds - mins * 60
        return f"{mins}m {rem:04.1f}s"
    hours = int(seconds // 3_600)
    mins = int((seconds % 3_600) // 60)
    secs = int(seconds % 60)
    return f"{hours}h {mins:02d}m {secs:02d}s"


def format_bitrate(bps: int) -> str:
    """Format bits-per-second as kbps or Mbps."""
    if bps <= 0:
        return "unknown"
    if bps < 1_000_000:
        return f"{round(bps / 1_000)} kbps"
    return f"{bps / 1_000_000:.1f} Mbps"


def format_db(db: float) -> str:
    """Format decibels full scale safely."""
    if not math.isfinite(db) or db <= -120.0:
        return "-inf dBFS"
    return f"{db:.1f} dBFS"


def format_hz(hz: float) -> str:
    """Format frequency in Hz or kHz."""
    if not math.isfinite(hz) or hz <= 0.0:
        return "0 Hz"
    if hz >= 1_000.0:
        khz = hz / 1_000.0
        if abs(khz - round(khz, 1)) < 1e-6:
            return f"{khz:.1f} kHz"
        return f"{khz:.2f} kHz"
    return f"{hz:.1f} Hz"


def format_eta(seconds: float | None) -> str:
    """Format an estimated remaining time string, or '' if unavailable."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0.0:
        return ""
    if seconds < 1.0:
        return "ETA <1s"
    if seconds < 60.0:
        return f"ETA {round(seconds)}s"
    if seconds < 3_600.0:
        mins = int(seconds // 60)
        secs = round(seconds % 60)
        if secs == 60:
            mins += 1
            secs = 0
        return f"ETA {mins}m {secs:02d}s"
    hours = int(seconds // 3_600)
    mins = round((seconds % 3_600) / 60)
    return f"ETA {hours}h {mins:02d}m"


def _is_tty(stream: TextIO) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def _supports_color(stream: TextIO, *, no_color: bool) -> bool:
    if no_color or os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return _is_tty(stream)


def _supports_unicode(stream: TextIO) -> bool:
    enc = getattr(stream, "encoding", None) or ""
    return "utf" in enc.lower()


class ProgressBar:
    """Zero-dependency terminal progress bar & spinner context manager."""

    _TTY_SPINNER_UTF = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    _TTY_SPINNER_ASCII = ("|", "/", "-", "\\")
    _MILESTONES = (0.0, 0.25, 0.50, 0.75)

    def __init__(
        self,
        label: str,
        *,
        total: float | None = None,
        unit: str = "",
        format_amount: Callable[[float, float | None], str] | None = None,
        format_rate: Callable[[float, float], str] | None = None,
        stream: TextIO = sys.stderr,
        quiet: bool = False,
        color: bool = False,
        unicode_ok: bool = True,
        min_interval: float = 0.08,
    ) -> None:
        self.label = sanitize_text(label)
        self.total = float(total) if total is not None and total > 0.0 else None
        self.unit = sanitize_text(unit)
        self.format_amount = format_amount
        self.format_rate = format_rate
        self.stream = stream
        self.quiet = quiet
        self.color = color
        self.unicode_ok = unicode_ok
        self.min_interval = max(0.0, float(min_interval))
        self.is_tty = _is_tty(stream)

        self._started_at = time.monotonic()
        self._last_draw = 0.0
        self._completed = 0.0
        self._detail = ""
        self._spin_idx = 0
        self._drawn_tty = False
        self._finished = False
        self._next_milestone_idx = 0

    def __enter__(self) -> ProgressBar:
        self._started_at = time.monotonic()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            if not self.quiet and self.is_tty and self._drawn_tty and not self._finished:
                self.stream.write("\n")
                self.stream.flush()
            return
        if not self._finished:
            self.finish(self._detail)

    def _style(self, text: str, code: str) -> str:
        if not self.color:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def _terminal_cols(self) -> int:
        try:
            cols = shutil.get_terminal_size((80, 24)).columns
            return max(40, cols)
        except Exception:
            return 80

    def _format_amount_str(self, completed: float, total: float | None) -> str:
        if self.format_amount is not None:
            return sanitize_text(self.format_amount(completed, total))
        suffix = f" {self.unit}" if self.unit else ""
        if total is not None:
            return f"{completed:.0f}/{total:.0f}{suffix}"
        return f"{completed:.0f}{suffix}"

    def _format_rate_str(self, completed: float, elapsed: float) -> str:
        if elapsed <= 0.05 or completed <= 0.0:
            return ""
        if self.format_rate is not None:
            return sanitize_text(self.format_rate(completed, elapsed))
        return ""

    def _build_bar(self, ratio: float, width: int) -> str:
        clamped = max(0.0, min(1.0, ratio))
        filled = round(clamped * width)
        fill_ch = "█" if self.unicode_ok else "#"
        empty_ch = "░" if self.unicode_ok else "-"
        bar = fill_ch * filled + empty_ch * (width - filled)
        return self._style(bar, "36")

    def _draw_tty(self, completed: float, detail: str, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and self._drawn_tty and (now - self._last_draw) < self.min_interval:
            return
        self._last_draw = now
        elapsed = max(0.0, now - self._started_at)
        cols = self._terminal_cols()

        if self.total is not None and self.total > 0.0:
            ratio = max(0.0, min(1.0, completed / self.total))
            pct = ratio * 100.0
            amount = self._format_amount_str(completed, self.total)
            rate = self._format_rate_str(completed, elapsed)
            eta = ""
            if 0.0 < ratio < 1.0 and elapsed >= 0.15:
                eta = format_eta(elapsed * (1.0 - ratio) / ratio)
            parts = [f"{pct:5.1f}%", amount]
            if rate:
                parts.append(rate)
            if eta:
                parts.append(eta)
            if detail:
                parts.append(detail)
            tail = "  ".join(p for p in parts if p)
            bar_width = max(10, min(28, cols - len(self.label) - len(tail) - 6))
            bar = self._build_bar(ratio, bar_width)
            line = f"{self.label} [{bar}] {tail}"
        else:
            frames = self._TTY_SPINNER_UTF if self.unicode_ok else self._TTY_SPINNER_ASCII
            spinner = self._style(frames[self._spin_idx % len(frames)], "36")
            self._spin_idx += 1
            parts = [spinner, self.label]
            if detail:
                parts.append(detail)
            parts.append(format_duration(elapsed))
            line = "  ".join(parts)

        if len(line) > cols - 1:
            line = line[: max(1, cols - 2)]
        self.stream.write(f"\r{line}\x1b[K")
        self.stream.flush()
        self._drawn_tty = True

    def _draw_non_tty_milestones(self, completed: float, detail: str) -> None:
        if self.total is None or self.total <= 0.0:
            if self._next_milestone_idx == 0:
                self._next_milestone_idx = 1
                msg = f"  {self.label}..."
                if detail:
                    msg = f"{msg} ({detail})"
                self.stream.write(msg + "\n")
                self.stream.flush()
            return

        ratio = max(0.0, min(1.0, completed / self.total))
        while (
            self._next_milestone_idx < len(self._MILESTONES)
            and ratio >= self._MILESTONES[self._next_milestone_idx]
        ):
            pct = self._MILESTONES[self._next_milestone_idx] * 100.0
            amount = self._format_amount_str(completed, self.total)
            suffix = f"  {detail}" if detail else ""
            self.stream.write(f"  {self.label}: {pct:3.0f}% ({amount}){suffix}\n")
            self.stream.flush()
            self._next_milestone_idx += 1

    def update(self, completed: float, total: float | None = None, *, detail: str = "") -> None:
        """Update progress and redraw if appropriate."""
        if self.quiet or self._finished:
            return
        if total is not None and total > 0.0:
            self.total = float(total)
        self._completed = max(0.0, float(completed))
        if self.total is not None:
            self._completed = min(self._completed, self.total)
        clean_detail = sanitize_text(detail)
        if clean_detail:
            self._detail = clean_detail

        if self.is_tty:
            self._draw_tty(self._completed, self._detail, force=not self._drawn_tty)
        else:
            self._draw_non_tty_milestones(self._completed, self._detail)

    def finish(self, detail: str = "") -> None:
        """Mark progress complete and write a final newline."""
        if self._finished:
            return
        self._finished = True
        if self.quiet:
            return

        clean_detail = sanitize_text(detail) or self._detail
        if self.total is not None:
            self._completed = self.total
        elapsed = max(0.0, time.monotonic() - self._started_at)
        mark = self._style("✓" if self.unicode_ok else "[ok]", "32")

        if self.total is not None and self.total > 0.0:
            amount = self._format_amount_str(self._completed, self.total)
            rate = self._format_rate_str(self._completed, elapsed)
            parts = [amount]
            if rate:
                parts.append(rate)
            parts.append(f"in {format_duration(elapsed)}")
            if clean_detail:
                parts.append(clean_detail)
            summary = "  ".join(p for p in parts if p)
            if self.is_tty:
                bar = self._build_bar(1.0, 24)
                line = f"{mark} {self.label} [{bar}] 100.0%  {summary}"
                self.stream.write(f"\r{line}\x1b[K\n")
            else:
                self.stream.write(f"  {self.label}: 100% ({summary})\n")
        else:
            suffix = f"  {clean_detail}" if clean_detail else ""
            if self.is_tty:
                self.stream.write(f"\r{mark} {self.label} ({format_duration(elapsed)}){suffix}\x1b[K\n")
            else:
                self.stream.write(f"  {self.label}: done in {format_duration(elapsed)}{suffix}\n")
        self.stream.flush()


class TerminalUI:
    """Clean, ANSI-safe terminal output helper for CLI commands."""

    def __init__(
        self,
        *,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        quiet: bool = False,
        no_color: bool = False,
    ) -> None:
        self.stdout = stdout if stdout is not None else sys.stdout
        self.stderr = stderr if stderr is not None else sys.stderr
        self.quiet = quiet
        self.no_color = no_color
        self.stdout_color = _supports_color(self.stdout, no_color=no_color)
        self.stderr_color = _supports_color(self.stderr, no_color=no_color)
        self.stdout_unicode = _supports_unicode(self.stdout)
        self.stderr_unicode = _supports_unicode(self.stderr)

    def _style_out(self, text: str, code: str) -> str:
        if not self.stdout_color:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def _style_err(self, text: str, code: str) -> str:
        if not self.stderr_color:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def section(self, title: str) -> None:
        """Print a clean section heading to stdout."""
        if self.quiet:
            return
        clean = sanitize_text(title)
        bar = "──" if self.stdout_unicode else "--"
        header = f"{bar} {clean} {bar}"
        self.stdout.write(self._style_out(header, "1;36") + "\n")
        self.stdout.flush()

    def kv(self, label: str, value: object, *, label_width: int = 14) -> None:
        """Print one aligned key-value line to stdout."""
        if self.quiet:
            return
        clean_label = sanitize_text(label)
        clean_val = sanitize_text(value)
        padded = f"{clean_label:<{label_width}}"
        self.stdout.write(f"  {self._style_out(padded, '2')} {clean_val}\n")
        self.stdout.flush()

    def kv_block(self, rows: Sequence[tuple[str, object]]) -> None:
        """Print aligned key-value rows computed from the widest label."""
        if self.quiet or not rows:
            return
        width = max(len(sanitize_text(k)) for k, _ in rows) + 2
        for k, v in rows:
            self.kv(k, v, label_width=width)

    def badge(self, status: str) -> str:
        """Render a status badge such as [installed], [missing], or [corrupt]."""
        clean = sanitize_text(status)
        raw = f"[{clean}]"
        if not self.stdout_color:
            return raw
        colors = {"installed": "32", "missing": "33", "corrupt": "31"}
        code = colors.get(clean)
        return f"\x1b[{code}m{raw}\x1b[0m" if code else raw

    def step(self, message: str) -> None:
        """Print a live processing step line to stderr."""
        if self.quiet:
            return
        prefix = "▸" if self.stderr_unicode else ">"
        clean = sanitize_text(message)
        self.stderr.write(f"{self._style_err(prefix, '36')} {clean}\n")
        self.stderr.flush()

    def warn(self, message: str) -> None:
        """Print a sanitized warning line to stderr."""
        if self.quiet:
            return
        clean = sanitize_text(message)
        self.stderr.write(f"{self._style_err('!', '33')} {clean}\n")
        self.stderr.flush()

    def progress(
        self,
        label: str,
        *,
        total: float | None = None,
        unit: str = "",
        format_amount: Callable[[float, float | None], str] | None = None,
        format_rate: Callable[[float, float], str] | None = None,
    ) -> ProgressBar:
        """Create a ProgressBar bound to this TerminalUI's stderr configuration."""
        return ProgressBar(
            label,
            total=total,
            unit=unit,
            format_amount=format_amount,
            format_rate=format_rate,
            stream=self.stderr,
            quiet=self.quiet,
            color=self.stderr_color,
            unicode_ok=self.stderr_unicode,
        )
