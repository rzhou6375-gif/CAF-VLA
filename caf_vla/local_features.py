from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import ExitStack, contextmanager, suppress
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


def stage_group_inputs(cmd, root, seen, stop):
    from caf_vla import ckpt_io as io

    if cmd.module not in ("caf_vla.train_stage2_fast", "caf_vla.a2c2_adapter"):
        return
    for flag in ("--anchor_cache_h5", "--pack_dir", "--deepstack_cache_h5"):
        if flag not in cmd.args or (flag == "--deepstack_cache_h5" and "--no_wrist_vis" in cmd.args):
            continue
        path = root / cmd.args[cmd.args.index(flag) + 1]
        if flag == "--pack_dir":
            path = path / "fit_256.hdf5"
        if path in seen:
            continue
        seen.add(path)
        try:
            if not io.is_nas_path(path) or not path.is_file() or path.is_symlink():
                continue
            sig = io._stat_sig(path)
            if sig[2] > (256 << 20 if flag == "--pack_dir" else 40 << 30):
                continue
            pin = io.pin_prepared_wrist if flag == "--deepstack_cache_h5" else io.pin_prepared_feature
            if pin(path) is not None or not hasattr(os, "O_DIRECTORY"):
                continue
            tool = io.resolve_nastk_bin()
            if not tool:
                continue
            local = io._local_cache_root()
            real = path.resolve(strict=True)
            _, key, entry = _feature_entry(io, local, real, sig)
            if (entry.exists() or (local / "meta" / f"{key}.ready.json").exists()
                    or (local / "meta" / f"{key}.rejected.json").exists()):
                continue
            local.mkdir(parents=True, exist_ok=True)
            fd = os.open(local, os.O_RDONLY | os.O_DIRECTORY)
            try:
                if not _local_disk(fd) or _available_bytes(fd) < sig[2] + (80 << 30):
                    continue
            finally:
                os.close(fd)
            with tempfile.TemporaryDirectory(dir=local, prefix="feature-", ignore_cleanup_errors=True) as scratch:
                dest = Path(scratch) / path.name
                io._copy_one_file(real, dest, sig, tool, stop=stop, default_timeout_s=45)
                if adopt_feature_file(path, dest, sig):
                    pin(path)
        except InterruptedError:
            raise
        except (OSError, ValueError, RuntimeError):
            continue


def _feature_entry(io, root, real, sig):
    rows = io._source_manifest([(real.name, real, *sig)])
    key = io._source_cache_key(real, False, rows)
    return rows, key, io._cache_entry(root, real, key)


def _feature_limit(path):
    if path.parts[-3:] in (("rc24", "motion_42", "wrist.npy"), ("rc24", "cmd_42", "wrist.npy")):
        return 176 << 30
    return 40 << 30


def adopt_feature_file(source, local, published):
    import time
    from caf_vla import ckpt_io as io

    root = io._local_cache_root()
    if (source.name not in ("anchor.h5", "wrist.npy", "fit_256.hdf5") or local.name != source.name
            or local.parent.parent != root or not local.parent.name.startswith("feature-")
            or local.resolve(strict=True) != local or source.is_symlink() or not io.is_nas_path(source)
            or not local.is_file() or local.stat().st_size != published[2] or published[2] <= 0
            or published[2] > _feature_limit(source) or io._stat_sig(source) != published):
        return False
    real = source.resolve(strict=True)
    rows, key, entry = _feature_entry(io, root, real, published)
    meta = root / "meta"
    locks = root / ".locks"
    for folder in (meta, locks, entry.parent):
        if folder.is_symlink():
            return False
        folder.mkdir(parents=True, exist_ok=True)
    ready = meta / f"{key}.ready.json"
    with io._key_lock(locks / f"{key}.lock", nonblocking=True) as acquired:
        if not acquired or entry.exists() or ready.exists() or (meta / f"{key}.rejected.json").exists():
            return False
        with io._key_lock(locks / "allocation.lock", timeout_s=0.5):
            io._evict_lru_if_needed(root, published[2], active_key=key, already_local=True)
            entry.mkdir()
            try:
                os.replace(local, entry / source.name)
                snapshot = io._snapshot_staged_resume(entry, rows)
                io._write_ready(ready, key, dict(key=key, src=str(real), is_dir=False, used_nastk=False,
                                            files=rows, staged_files=snapshot, staged_ts=time.time()))
            except BaseException:
                (entry / source.name).unlink(missing_ok=True)
                raise
    return True


def cmd_wrist_finished(run):
    from scripts.cluster import verify_job_outputs

    control = run / "cluster_queue"
    return all(
        any(verify_job_outputs(control / stage / f"{job}.done", sizes_only=True)
            for stage in ("kitchen_train", "kitchen_cmd_train"))
        for job in ("cmd_fresh", "cmd_stale_trained")
    )


def _reserved_wrist_bytes(path, *, cmd_only=False):
    from caf_vla import ckpt_io as io

    used = 0
    configured = os.environ.get("CAF_LOCAL_CKPT_DIR") or io.DEFAULT_LOCAL_CKPT_DIR
    if not (Path(configured).expanduser() / "entries").is_dir():
        return 0
    root = io._local_cache_root()
    if (root / "entries").is_symlink() or (root / "meta").is_symlink():
        raise ValueError("Unsafe cache root")
    for local in (root / "entries").glob("wrist.npy_*/wrist.npy"):
        try:
            size = local.stat().st_size
            if size <= _WRIST_MIN:
                continue
            key = local.parent.name.rsplit("_", 1)[-1]
            meta = root / "meta"
            ready = meta / f"{key}.ready.json"
            cmd = path.parent.parent / "cmd_42" / "wrist.npy"
            if cmd_only:
                doc = json.loads(ready.read_text(encoding="utf-8"))
                if not isinstance(doc, dict) or doc.get("src") != str(cmd.resolve()):
                    continue
            used += size
            if path.parent.name != "motion_42" or local.is_symlink() or local.parent.is_symlink():
                continue
            if not cmd_wrist_finished(path.parents[3]):
                continue
            with io._key_lock(root / ".locks" / f"{key}.lock", nonblocking=True) as acquired:
                if not acquired or io._has_live_pin(meta, key):
                    continue
                doc = json.loads(ready.read_text(encoding="utf-8"))
                if (not isinstance(doc, dict) or doc.get("key") != key or doc.get("src") != str(cmd.resolve())
                        or doc.get("staged_files") != {"wrist.npy": list(io._stat_sig(local))}):
                    continue
                ready.unlink()
                local.unlink()
                used -= size
        except (OSError, ValueError, RuntimeError):
            continue
    return used


class WristPool:
    def __init__(self):
        self._guard = threading.RLock()
        self._users = 0
        self._path = None
        self._backing = None
        self._spec = None
        self._prepared = None
        self._attempted = False

    @contextmanager
    def use(self, cmd, env, root):
        if cmd.module == "caf_vla.cache_builder" and "--out_h5" in cmd.args:
            target = root / cmd.args[cmd.args.index("--out_h5") + 1]
            if target.parts[-3:] == ("rc24", "motion_42", "wrist.npy"):
                with self._guard:
                    if (not self._users and self._path == target.parent.parent / "cmd_42" / "wrist.npy"
                            and cmd_wrist_finished(target.parents[3])):
                        self.close()
                        self._spec = self._prepared = self._backing = self._path = None
                        self._attempted = False
        if cmd.module != "caf_vla.train_stage2_fast" or "--deepstack_cache_h5" not in cmd.args:
            yield env
            return
        with self._guard:
            updated = self.for_command(cmd, env, root)
            if updated is not env:
                self._users += 1
        try:
            yield updated
        finally:
            if updated is not env:
                with self._guard:
                    self._users -= 1

    def for_command(self, cmd, env, root):
        limit = env.get("CAF_WRIST_LOCAL_GIB", "0")
        if (limit == "0" or env.get("CAF_LOCAL_FAST_TRAIN") != "1"
                or env.get("CAF_FAST_MMAP_PREFETCH", "2").strip() == "0"
                or cmd.module != "caf_vla.train_stage2_fast" or "--no_wrist_vis" in cmd.args
                or "--preload_ram" not in cmd.args or "--deepstack_cache_h5" not in cmd.args
                or not hasattr(os, "preadv")):
            return env
        path = root / cmd.args[cmd.args.index("--deepstack_cache_h5") + 1]
        if path.parts[-3:] not in (("rc24", "motion_42", "wrist.npy"), ("rc24", "cmd_42", "wrist.npy")):
            return env
        if self._path is not None and path != self._path:
            if self._users:
                return env
            self.close()
            self._spec = self._prepared = self._backing = self._path = None
            self._attempted = False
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
                        from caf_vla.ckpt_io import pin_prepared_wrist
                        with suppress(OSError, ValueError, RuntimeError):
                            self._prepared = pin_prepared_wrist(path)
                            if self._prepared is not None:
                                self._spec = json.dumps([str(self._prepared), source, _source_id(self._prepared)])
                    if self._spec is None:
                        if self._prepared is not None:
                            self.close()
                            self._prepared = None
                        try:
                            if _reserved_wrist_bytes(path) > 0:
                                return env
                        except (OSError, RuntimeError, ValueError):
                            return env
                        self._backing = _reserve_local_features(capacity, headroom=80 << 30)
                    if self._backing is not None:
                        try:
                            fd = self._backing.fileno()
                            self._spec = json.dumps([os.getpid(), fd, _file_id(fd), source])
                        except OSError:
                            self.close()
                    self._path = path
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
