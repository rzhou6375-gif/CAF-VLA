from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import ExitStack, suppress
from pathlib import Path


_LOCAL_FEATURE_HEADROOM = 60 << 30
_LOCAL_DISK_TYPES = frozenset({"ext2", "ext3", "ext4", "xfs", "f2fs"})


def _local_disk(directory_fd):
    info = Path(f"/proc/self/fdinfo/{directory_fd}").read_text(encoding="ascii")
    mount_id = next((line.split()[-1] for line in info.splitlines() if line.startswith("mnt_id:")), None)
    if mount_id is None:
        return False
    with Path("/proc/self/mountinfo").open(encoding="utf-8", errors="surrogateescape") as mounts:
        for row in mounts:
            if row.split(" ", 1)[0] == mount_id:
                return row.split(" - ", 1)[-1].split()[0] in _LOCAL_DISK_TYPES
    return False


def _available_bytes(fd):
    stats = os.fstatvfs(fd)
    return stats.f_bavail * stats.f_frsize


def _reserve_local_features(size, headroom=_LOCAL_FEATURE_HEADROOM):
    if not hasattr(os, "posix_fallocate"):
        return None
    with ExitStack() as directory, ExitStack() as candidate:
        try:
            directory_fd = os.open("/tmp", os.O_RDONLY | os.O_DIRECTORY)
            directory.callback(os.close, directory_fd)
            if not _local_disk(directory_fd) or _available_bytes(directory_fd) < size + headroom:
                return None
            backing = candidate.enter_context(tempfile.TemporaryFile(dir=f"/proc/self/fd/{directory_fd}"))
            file_fd = backing.fileno()
            os.posix_fallocate(file_fd, 0, size)
            if os.fstat(file_fd).st_blocks * 512 < size or _available_bytes(directory_fd) < headroom:
                return None
        except OSError:
            return None
        candidate.pop_all()
        return backing


_WRIST_ENV = "CAF_WRIST_BACKING"
_WRIST_MIN = 40 << 30


def _source_id(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _file_id(fd):
    st = os.fstat(fd)
    return [st.st_dev, st.st_ino, st.st_size]


def wrist_capacity(size, env):
    if size <= _WRIST_MIN or env.get("CAF_FAST_MMAP_PREFETCH", "2").strip() == "0":
        return 0
    limit = int(env.get("CAF_WRIST_LOCAL_GIB", "0"))
    return min(size + (4 << 20), min(176, max(0, limit)) << 30)


class WristPool:
    def __init__(self):
        self._guard = threading.Lock()
        self._backing = None
        self._spec = None
        self._prepared = None
        self._attempted = False

    def for_command(self, cmd, env, root):
        limit = env.get("CAF_WRIST_LOCAL_GIB", "0")
        if (limit == "0" or env.get("CAF_LOCAL_FAST_TRAIN") != "1"
                or env.get("CAF_FAST_MMAP_PREFETCH", "2").strip() == "0"
                or cmd.module != "caf_vla.train_stage2_fast" or "--no_wrist_vis" in cmd.args
                or "--preload_ram" not in cmd.args or "--deepstack_cache_h5" not in cmd.args
                or not hasattr(os, "preadv")):
            return env
        path = root / cmd.args[cmd.args.index("--deepstack_cache_h5") + 1]
        if path.parts[-3:] != ("rc24", "motion_42", "wrist.npy"):
            return env
        if not self._attempted:
            from caf_vla.ckpt_io import is_nas_path

            try:
                if not is_nas_path(path):
                    return env
                source = _source_id(path)
                capacity = wrist_capacity(source[2], env)
                if capacity <= 0:
                    return env
            except (OSError, ValueError):
                return env
            with self._guard:
                if not self._attempted:
                    if capacity >= source[2]:
                        from caf_vla.ckpt_io import CkptStageError, pin_prepared_wrist
                        with suppress(OSError, ValueError, CkptStageError):
                            self._prepared = pin_prepared_wrist(path)
                            if self._prepared is not None:
                                self._spec = json.dumps([str(self._prepared), source, _source_id(self._prepared)])
                    if self._spec is None:
                        if self._prepared is not None:
                            self.close()
                            self._prepared = None
                        self._backing = _reserve_local_features(capacity, headroom=80 << 30)
                    if self._backing is not None:
                        try:
                            fd = self._backing.fileno()
                            self._spec = json.dumps([os.getpid(), fd, _file_id(fd), source])
                        except OSError:
                            self.close()
                    self._attempted = True
                    with suppress(OSError, ValueError):
                        if self._prepared is not None:
                            print(f"[PERF] phase=wrist_prepared_hit bytes={source[2]}", flush=True)
                        else:
                            print(f"[PERF] phase=wrist_reservation bytes={capacity if self._spec else 0}", flush=True)
        if self._prepared is not None:
            return dict(env, CAF_PREPARED_WRIST=self._spec)
        return dict(env, CAF_WRIST_BACKING=self._spec) if self._spec else env

    def close(self):
        if self._prepared is not None:
            from caf_vla.ckpt_io import unpin_ckpt_for_pid
            unpin_ckpt_for_pid(self._prepared)
        if self._backing is not None:
            with suppress(OSError):
                self._backing.close()


class WristRows:
    def __init__(self, backing, count, width):
        self.file = backing
        self.fd = backing.fileno()
        self.count = count
        self.width = width
        self.slots = min(count, os.fstat(self.fd).st_size // (width + 1))
        self.hits = self.misses = 0

    @classmethod
    def attach(cls, spec, path, before, array):
        with ExitStack() as resources:
            try:
                pid, fd, identity, source = json.loads(spec)
                if (pid != os.getppid() or not isinstance(fd, int) or source != before
                        or _source_id(path) != source or array.ndim != 3 or not array.flags.c_contiguous):
                    return None
                backing = resources.enter_context(open(f"/proc/{pid}/fd/{fd}", "r+b", buffering=0))
                if _file_id(backing.fileno()) != identity or os.fstat(backing.fileno()).st_nlink != 0:
                    return None
                rows = cls(backing, len(array), array[0:1].nbytes)
            except (OSError, ValueError, TypeError, ZeroDivisionError):
                return None
            resources.pop_all()
            return rows

    def read(self, source, index, target):
        row = int(index)
        slot = row * self.slots // self.count
        if (self.file.closed or not 0 <= row < self.count or self.slots == 0
                or (slot * self.count + self.slots - 1) // self.slots != row):
            target[:] = source[row]
            self.misses += 1
            return
        offset = slot * self.width
        marker = self.slots * self.width + slot
        try:
            if os.pread(self.fd, 1, marker) == b"1" and os.preadv(self.fd, [target], offset) == self.width:
                self.hits += 1
                return
        except OSError:
            self.close()
        target[:] = source[row]
        self.misses += 1
        if not self.file.closed:
            try:
                if os.pwrite(self.fd, target, offset) == self.width:
                    os.pwrite(self.fd, b"1", marker)
            except OSError:
                self.close()

    def close(self):
        with suppress(OSError):
            self.file.close()


def mapped_wrist(path):
    import numpy as np

    spec = os.environ.get(_WRIST_ENV)
    before = None
    path = Path(path)
    prepared = os.environ.get("CAF_PREPARED_WRIST")
    if prepared:
        with suppress(OSError, ValueError, TypeError, EOFError):
            local, source, snapshot = json.loads(prepared)
            if _source_id(path) == source and _source_id(Path(local)) == snapshot:
                array = np.load(local, mmap_mode="r", allow_pickle=False)
                if _source_id(Path(local)) == snapshot and _source_id(path) == source:
                    return array, None
    if spec:
        with suppress(OSError):
            before = _source_id(path)
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    rows = WristRows.attach(spec, path, before, array) if before else None
    return array, rows
