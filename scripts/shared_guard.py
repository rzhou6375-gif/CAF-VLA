import contextlib
import errno
import time
from pathlib import Path


def _retry_io(op):
    for attempt in range(4):
        try:
            return op()
        except OSError as exc:
            if attempt == 3 or exc.errno not in (errno.EIO, getattr(errno, "ESTALE", None)):
                raise
            time.sleep(0.05 * (attempt + 1))


def _release(marker):
    try:
        owned = _retry_io(marker.stat)
        for attempt in range(4):
            try:
                marker.rmdir()
                return
            except OSError as exc:
                if attempt == 3 or exc.errno not in (errno.EIO, getattr(errno, "ESTALE", None)):
                    raise
                time.sleep(0.05 * (attempt + 1))
                current = _retry_io(marker.stat)
                if not owned.st_ino or (owned.st_ino, owned.st_ctime_ns) != (current.st_ino, current.st_ctime_ns):
                    return
    except FileNotFoundError:
        return


@contextlib.contextmanager
def shared_guard(path, *, blocking=True, timeout=600.0):
    path = Path(path)
    marker = path.with_name(path.name + ".held")
    deadline = time.monotonic() + timeout
    while True:
        try:
            _retry_io(marker.mkdir)
            break
        except FileExistsError as exc:
            if not blocking:
                raise BlockingIOError(errno.EAGAIN, "Shared guard busy", str(marker)) from exc
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Shared guard still held: {marker}") from exc
            time.sleep(0.05)
    try:
        yield
    finally:
        _release(marker)
