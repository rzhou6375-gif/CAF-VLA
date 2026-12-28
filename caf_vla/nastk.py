import contextlib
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
        return False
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
    with contextlib.suppress(OSError, ValueError):
        print(f"[WARN] nastk cp stderr: {detail}", file=sys.stderr, flush=True)
    return b"no space left on device" in excerpt or b"disk quota exceeded" in excerpt


def _staging_progress(staging_dir, target):
    if staging_dir is not None and staging_dir.name.startswith(".nastk_tmp_"):
        total = 0
        max_mtime_ns = 0
        try:
            with os.scandir(staging_dir) as entries:
                for entry in entries:
                    try:
                        st = os.stat(entry.path, follow_symlinks=False)
                        total += int(st.st_size)
                        if int(st.st_mtime_ns) > max_mtime_ns:
                            max_mtime_ns = int(st.st_mtime_ns)
                    except OSError:
                        pass
            if total > 0 or max_mtime_ns > 0:
                return total, max_mtime_ns
        except OSError:
            pass
    try:
        st = target.stat()
        return int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        return 0, 0


def run_nastk_copy(args, timeout_s, stop=None):
    if stop is not None and stop.is_set():
        raise InterruptedError("Checkpoint staging cancelled")
    staging_dir = Path(args[3]) if len(args) >= 4 else None
    target = staging_dir / Path(args[2]).name if staging_dir is not None else Path(args[-1])
    started = last_growth = last_report = time.monotonic()
    high_water = 0
    last_mtime_ns = 0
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
                    rc = proc.wait(timeout=min(0.25, max(0.05, float(timeout_s))))
                except subprocess.TimeoutExpired:
                    rc = None
                now = time.monotonic()
                size, mtime_ns = _staging_progress(staging_dir, target)
                if size > high_water or (size > 0 and mtime_ns > last_mtime_ns):
                    if size > high_water:
                        high_water = size
                    if mtime_ns > last_mtime_ns:
                        last_mtime_ns = mtime_ns
                    last_growth = now
                if rc is not None:
                    reason = f"exit_code={rc}"
                    return rc
                if now - last_growth >= timeout_s:
                    reason = f"idle_timeout idle_s={now - last_growth:.1f}"
                    raise subprocess.TimeoutExpired(args, timeout_s)
                if now - last_report >= 60:
                    with contextlib.suppress(OSError, ValueError):
                        print(f"[CKPT_STAGE] nastk file={target.name} bytes={size} "
                              f"elapsed_s={now - started:.1f} idle_s={now - last_growth:.1f}", flush=True)
                    last_report = now
        finally:
            if proc.returncode != 0:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    elif proc.returncode is None:
                        proc.kill()
                except (ProcessLookupError, OSError):
                    pass
                if proc.returncode is None:
                    try:
                        proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                with contextlib.suppress(OSError, ValueError):
                    print(f"[WARN] nastk file={target.name} reason={reason} bytes={high_water} "
                          f"elapsed_s={time.monotonic() - started:.1f}", file=sys.stderr, flush=True)
                if _report_nastk_stderr(stderr) and reason.startswith("exit_code="):
                    raise OSError(errno.ENOSPC, "Insufficient local space for nastk copy")
