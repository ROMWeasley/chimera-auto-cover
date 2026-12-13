"""Zero-thread streaming subprocess runner using selectors."""

from __future__ import annotations

import os
import selectors
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal


class ProcessCancelledError(RuntimeError):
    """Raised when a streaming subprocess is aborted via should_cancel."""


@dataclass(slots=True)
class StreamingProcessResult:
    """Result returned by run_streaming_subprocess."""

    returncode: int
    other_output: str
    streamed_tail: list[str]


def _kill_and_wait(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.kill()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def run_streaming_subprocess(
    cmd: list[str],
    *,
    stream: Literal["stdout", "stderr"],
    timeout_sec: float,
    on_line: Callable[[str], None] | None = None,
    env: Mapping[str, str] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    max_tail_lines: int = 40,
    max_other_bytes: int = 65_536,
) -> StreamingProcessResult:
    """Execute cmd with shell=False, streaming one pipe line-by-line via selectors."""
    if timeout_sec <= 0.0:
        raise ValueError(f"timeout_sec must be > 0, got {timeout_sec!r}")
    if stream not in ("stdout", "stderr"):
        raise ValueError(f"stream must be 'stdout' or 'stderr', got {stream!r}")

    tail: deque[str] = deque(maxlen=max(1, max_tail_lines))
    deadline = time.monotonic() + timeout_sec

    with tempfile.TemporaryFile(mode="w+b") as other_tmp:
        stdout_arg = subprocess.PIPE if stream == "stdout" else other_tmp
        stderr_arg = subprocess.PIPE if stream == "stderr" else other_tmp

        proc = subprocess.Popen(
            cmd,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=stdout_arg,
            stderr=stderr_arg,
            env=dict(env) if env is not None else None,
            bufsize=0,
        )
        pipe = proc.stdout if stream == "stdout" else proc.stderr
        assert pipe is not None

        sel = selectors.DefaultSelector()
        buf = bytearray()
        try:
            fd = pipe.fileno()
            sel.register(fd, selectors.EVENT_READ)

            def _emit(raw_line: bytes) -> None:
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r")
                if text:
                    tail.append(text)
                if on_line is not None:
                    on_line(text)

            while True:
                if should_cancel is not None and should_cancel():
                    _kill_and_wait(proc)
                    raise ProcessCancelledError(f"subprocess cancelled: {cmd[0]}")

                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    _kill_and_wait(proc)
                    raise subprocess.TimeoutExpired(cmd, timeout_sec)

                events = sel.select(timeout=min(remaining, 0.25))
                if not events:
                    continue

                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    nl_idx = buf.find(b"\n")
                    if nl_idx < 0:
                        break
                    line_bytes = bytes(buf[:nl_idx])
                    del buf[: nl_idx + 1]
                    _emit(line_bytes)

            if should_cancel is not None and should_cancel():
                _kill_and_wait(proc)
                raise ProcessCancelledError(f"subprocess cancelled: {cmd[0]}")

            if buf:
                _emit(bytes(buf))
                buf.clear()

            wait_remaining = max(0.1, deadline - time.monotonic())
            try:
                returncode = proc.wait(timeout=wait_remaining)
            except subprocess.TimeoutExpired as exc:
                _kill_and_wait(proc)
                raise subprocess.TimeoutExpired(cmd, timeout_sec) from exc
        except BaseException:
            _kill_and_wait(proc)
            raise
        finally:
            try:
                sel.close()
            finally:
                pipe.close()

        other_tmp.seek(0)
        other_bytes = other_tmp.read(max(0, max_other_bytes))
        other_output = other_bytes.decode("utf-8", errors="replace")
        return StreamingProcessResult(
            returncode=returncode,
            other_output=other_output,
            streamed_tail=list(tail),
        )
