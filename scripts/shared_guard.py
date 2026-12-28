import contextlib
import errno
import os
import threading
import time
import uuid
from pathlib import Path


_TRANSIENT = (errno.EINTR, errno.EIO, getattr(errno, "ESTALE", errno.EIO))
_active = {}
_refresher = None
_registry = threading.Lock()


def _retry_io(op):
    for attempt in range(4):
        try:
            return op()
        except OSError as exc:
            if attempt == 3 or exc.errno not in _TRANSIENT:
                raise
            time.sleep(0.05 * (attempt + 1))


def _refresh():
    global _refresher
    while True:
        time.sleep(20)
        with _registry:
            if not _active:
                _refresher = None
                return
            held = tuple(_active.items())
        for owner, since in held:
            if time.monotonic() - since >= 20:
                with contextlib.suppress(OSError):
                    _retry_io(lambda: os.utime(owner, None))


def _rmdir(path):
    try:
        _retry_io(path.rmdir)
    except FileNotFoundError:
        pass


def _drop_empty(marker):
    try:
        _rmdir(marker)
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


def _reap(marker, stale_after):
    try:
        if time.time() - marker.stat().st_mtime < stale_after:
            return
        owner = next(marker.iterdir(), None)
        if owner is not None:
            if not owner.name.startswith("lease-") or time.time() - owner.stat().st_mtime < stale_after:
                return
            stale = marker.with_name(".stale-" + owner.name)
            os.rename(owner, stale)
            _rmdir(stale)
        _drop_empty(marker)
    except FileNotFoundError:
        pass


@contextlib.contextmanager
def shared_guard(path, *, blocking=True, timeout=600.0, stale_after=120.0):
    global _refresher
    path = Path(path)
    marker = path.with_name(path.name + ".held")
    owner = marker / (("lease-" if blocking and stale_after else "fixed-") + uuid.uuid4().hex)
    pending = marker.with_name(".pending-" + owner.name)
    token = pending / owner.name
    started = time.monotonic()
    deadline = started + timeout
    probe_at = 0.0

    def publish():
        try:
            pending.rename(marker)
        except OSError as exc:
            if exc.errno in _TRANSIENT or isinstance(exc, FileNotFoundError):
                if _retry_io(owner.is_dir):
                    return
            raise

    try:
        _retry_io(lambda: pending.mkdir(exist_ok=True))
        _retry_io(lambda: token.mkdir(exist_ok=True))
        while True:
            now = time.monotonic()
            if not _retry_io(marker.exists):
                if now - started >= 20:
                    _retry_io(lambda: os.utime(token, None))
                try:
                    _retry_io(publish)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) and not (
                        os.name == "nt" and exc.errno == errno.EACCES and _retry_io(marker.is_dir)
                    ):
                        raise
            if not blocking:
                raise BlockingIOError(errno.EAGAIN, "Shared guard busy", str(marker))
            if stale_after and now >= probe_at:
                _retry_io(lambda: _reap(marker, stale_after))
                probe_at = now + 1.0
            if now >= deadline:
                raise TimeoutError(f"Shared guard still held: {marker}")
            time.sleep(0.05)
    except BaseException:
        _rmdir(token)
        _rmdir(pending)
        raise
    try:
        if blocking and stale_after:
            with _registry:
                _active[owner] = time.monotonic()
                if _refresher is None or not _refresher.is_alive():
                    _refresher = threading.Thread(target=_refresh, daemon=True)
                    _refresher.start()
        yield
    finally:
        with _registry:
            _active.pop(owner, None)
        _rmdir(owner)
        _drop_empty(marker)
