import contextlib
import errno
import time
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None


@contextlib.contextmanager
def shared_guard(path, *, shared=False, blocking=True, timeout=600.0):
    if fcntl is None:
        yield
        return
    path = Path(path)
    if path.parts[:3] != ("/", "mnt", "bn"):
        flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if not blocking:
            flags |= fcntl.LOCK_NB
        with path.open("a+b") as handle:
            try:
                fcntl.flock(handle.fileno(), flags)
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP):
                    raise
            else:
                yield
                return
    marker = path.with_name(path.name + ".held")
    deadline = time.monotonic() + timeout
    while True:
        try:
            marker.mkdir()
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
        marker.rmdir()
