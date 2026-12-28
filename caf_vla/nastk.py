import errno
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def _report_nastk_stderr(stderr):
    stderr.seek(0)
    excerpt = stderr.read(200).lower()
    if not excerpt.strip():
        return
    reasons = (
        "absolute path", "relative path", "invalid path", "invalid argument", "permission denied",
        "access denied", "not authorized", "unauthorized", "authentication failed", "forbidden",
        "no such file or directory", "not found", "file exists", "no space left on device",
        "operation not supported", "function not implemented", "input/output error",
        "i/o error", "connection refused", "connection reset", "network unreachable",
        "timed out", "timeout", "deadline exceeded", "service unavailable",
    )
    matched = [reason for reason in reasons if reason.encode("ascii") in excerpt]
    detail = ", ".join(matched) if matched else "[redacted]"
    try:
        print(f"[WARN] nastk cp stderr: {detail}", file=sys.stderr, flush=True)
    except OSError:
        pass
    return b"no space left on device" in excerpt or b"disk quota exceeded" in excerpt


def run_nastk_copy(args, timeout_s, stop=None):
    if stop is not None and stop.is_set():
        raise InterruptedError("Checkpoint staging cancelled")
    target = Path(args[3]) / Path(args[2]).name
    started = last_growth = last_report = time.monotonic()
    high_water = 0
    with tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=stderr,
                                start_new_session=os.name == "posix")
        reason = "interrupted"
        try:
            while True:
                if stop is not None and stop.is_set():
                    reason = "cancelled"
                    raise InterruptedError("Checkpoint staging cancelled")
                try:
                    rc = proc.wait(timeout=min(0.25, timeout_s))
                except subprocess.TimeoutExpired:
                    rc = None
                now = time.monotonic()
                try:
                    size = target.stat().st_size
                except FileNotFoundError:
                    size = 0
                if size > high_water:
                    high_water = size
                    last_growth = now
                if rc is not None:
                    reason = f"exit_code={rc}"
                    return rc
                if now - last_growth >= timeout_s:
                    reason = f"idle_timeout idle_s={now - last_growth:.1f}"
                    raise subprocess.TimeoutExpired(args, timeout_s)
                if now - last_report >= 60:
                    try:
                        print(f"[CKPT_STAGE] nastk file={target.name} bytes={size} "
                              f"elapsed_s={now - started:.1f} idle_s={now - last_growth:.1f}", flush=True)
                    except OSError:
                        pass
                    last_report = now
        finally:
            if proc.returncode != 0:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    elif proc.returncode is None:
                        proc.kill()
                except ProcessLookupError:
                    pass
                if proc.returncode is None:
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
                try:
                    print(f"[WARN] nastk file={target.name} reason={reason} bytes={high_water} "
                          f"elapsed_s={time.monotonic() - started:.1f}", file=sys.stderr, flush=True)
                except OSError:
                    pass
                if _report_nastk_stderr(stderr) and reason.startswith("exit_code="):
                    raise OSError(errno.ENOSPC, "Insufficient local space for nastk copy")
