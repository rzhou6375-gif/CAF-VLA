from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from pathlib import Path
from threading import Event, Lock
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from .nastk import run_nastk_copy as _run_nastk_copy

DEFAULT_NAS_PREFIXES: Tuple[str, ...] = ("/mnt/bn/",)
DEFAULT_LOCAL_CKPT_DIR = (
    f"/tmp/caf_vla_ckpt_cache_{os.geteuid()}" if hasattr(os, "geteuid") else "/tmp/caf_vla_ckpt_cache"
)
DEFAULT_LOCAL_CKPT_MAX_GB = 120.0
_FAST_FEATURE_NAMES = ("anchor.h5", "fit_256.hdf5")
DEFAULT_NASTK_TIMEOUT_S = 1800.0
DEFAULT_LOCK_TIMEOUT_S = 3600.0
DEFAULT_EVICT_GRACE_S = 300.0
_PROC = Path("/proc") if sys.platform.startswith("linux") else None
_INTERNAL_NAMES = frozenset({".stage_ready.json", ".last_used"})


class CkptStageError(RuntimeError):
    pass


class _NastkTransferError(CkptStageError):
    pass


def _nas_prefixes() -> Tuple[str, ...]:
    raw = os.environ.get("CAF_NAS_PREFIXES", "").strip()
    override = os.environ.get("CAF_OVERRIDE_DEFAULT_NAS", "0").strip() == "1"
    out: List[str] = []
    if not override:
        out.extend(DEFAULT_NAS_PREFIXES)
    if raw:
        for p in raw.split(","):
            s = p.strip()
            if not s:
                continue
            norm = os.path.normpath(s)
            if not norm.endswith(os.sep):
                norm = norm + os.sep
            if norm not in out:
                out.append(norm)
    return tuple(out) if out else DEFAULT_NAS_PREFIXES


def is_nas_path(path: Union[str, Path]) -> bool:
    try:
        real = os.path.realpath(str(Path(path).expanduser()))
    except OSError:
        real = str(Path(path).expanduser())
    real_norm = os.path.normpath(real)
    real_slash = real_norm.replace("\\", "/")
    if os.name == "nt":
        real_slash = real_slash.lower()
    for pref in _nas_prefixes():
        pref_slash = os.path.normpath(pref).replace("\\", "/").rstrip("/")
        if os.name == "nt":
            pref_slash = pref_slash.lower()
        if not pref_slash:
            continue
        if real_slash == pref_slash or real_slash.startswith(pref_slash + "/"):
            return True
    return False


def resolve_nastk_bin() -> Optional[str]:
    env_bin = os.environ.get("NASTK_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
        found = shutil.which(env_bin)
        if found:
            return found
    found = shutil.which("nastk")
    if found:
        return found
    for cand in (
        "/usr/local/bin/nastk",
        "/usr/bin/nastk",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _local_cache_root() -> Path:
    raw = os.environ.get("CAF_LOCAL_CKPT_DIR", "").strip() or DEFAULT_LOCAL_CKPT_DIR
    root = Path(raw).expanduser().resolve()
    if is_nas_path(root):
        raise CkptStageError(f"CAF_LOCAL_CKPT_DIR must be on local disk, not NAS: {root}")
    return root


def _collect_files(src: Path) -> Tuple[bool, List[Tuple[str, Path, int, int, int, int, int]]]:
    if src.is_file():
        real_f = Path(os.path.realpath(str(src)))
        st = real_f.stat()
        return False, [
            (
                src.name,
                real_f,
                int(st.st_dev),
                int(st.st_ino),
                int(st.st_size),
                int(st.st_mtime_ns),
                int(st.st_ctime_ns),
            )
        ]
    if not src.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {src}")

    entries: List[Tuple[str, Path, int, int, int, int, int]] = []
    visited_dirs: set[Tuple[int, int]] = set()
    root_st = src.stat()
    visited_dirs.add((int(root_st.st_dev), int(root_st.st_ino)))

    def _on_walk_err(err: OSError) -> None:
        raise CkptStageError(f"Error scanning checkpoint directory {src}: {err}") from err

    for root_s, dirnames, filenames in os.walk(str(src), followlinks=True, onerror=_on_walk_err):
        root_p = Path(root_s)
        kept_dirs: List[str] = []
        for d in sorted(dirnames):
            if d in (".cache", "__pycache__") or d.startswith(".nastk_tmp_"):
                continue
            dp = root_p / d
            if dp.is_symlink() and not dp.exists():
                raise CkptStageError(f"Broken directory symlink inside checkpoint: {dp}")
            try:
                dst_st = dp.stat()
            except OSError as exc:
                raise CkptStageError(f"Cannot stat checkpoint subdirectory {dp}: {exc}") from exc
            sig = (int(dst_st.st_dev), int(dst_st.st_ino))
            if sig in visited_dirs:
                continue
            visited_dirs.add(sig)
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            if fn in _INTERNAL_NAMES or fn.startswith(".nastk_tmp_"):
                continue
            fp = root_p / fn
            if fp.is_symlink() and not fp.exists():
                raise CkptStageError(f"Broken file symlink inside checkpoint: {fp}")
            real_f = Path(os.path.realpath(str(fp)))
            if not real_f.is_file():
                continue
            rel = fp.relative_to(src).as_posix()
            st = real_f.stat()
            entries.append(
                (
                    rel,
                    real_f,
                    int(st.st_dev),
                    int(st.st_ino),
                    int(st.st_size),
                    int(st.st_mtime_ns),
                    int(st.st_ctime_ns),
                )
            )
    entries.sort(key=lambda x: x[0])
    return True, entries


def _lock_timeout_s() -> float:
    try:
        return max(10.0, float(os.environ.get("CAF_LOCK_TIMEOUT_S", str(DEFAULT_LOCK_TIMEOUT_S))))
    except ValueError:
        return DEFAULT_LOCK_TIMEOUT_S


def _check_stop(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("Checkpoint preparation cancelled")


@contextmanager
def _key_lock(lock_path: Path, *, nonblocking: bool = False, timeout_s: Optional[float] = None, stop=None) -> Iterator[bool]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    timeout_s = _lock_timeout_s() if timeout_s is None else timeout_s
    import socket

    local = sys.platform.startswith("linux")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) if local else None
    marker = lock_path.with_suffix(".lockdir")
    t0 = time.monotonic()
    acquired = False
    try:
        while True:
            _check_stop(stop)
            try:
                if sock is None:
                    marker.mkdir()
                else:
                    sock.bind(b"\0ckpt-" + hashlib.sha256(os.fsencode(lock_path.resolve())).hexdigest().encode())
                acquired = True
                break
            except OSError as exc:
                if exc.errno != (errno.EADDRINUSE if local else errno.EEXIST):
                    raise
                if nonblocking:
                    yield False
                    return
                if time.monotonic() - t0 > timeout_s:
                    raise CkptStageError(f"Timed out after {timeout_s:.0f}s waiting for local staging lock {lock_path}")
                time.sleep(0.05)
        yield True
    finally:
        if sock is not None:
            sock.close()
        elif acquired:
            marker.rmdir()


def _dir_size_bytes(p: Path, *, include_temporary: bool = True) -> int:
    total = 0
    if not p.is_dir():
        return 0
    for root_s, dirs, files in os.walk(str(p)):
        if not include_temporary:
            dirs[:] = [name for name in dirs if not name.startswith(".nastk_tmp_")]
        for fn in files:
            try:
                total += (Path(root_s) / fn).stat().st_size
            except OSError:
                pass
    return total


def local_cache_cap_gb(cache_root: Path, evictable_bytes: int = 0) -> float:
    return _cache_cap_for_free_bytes(shutil.disk_usage(cache_root).free + evictable_bytes)


def _configured_cache_limit_gb():
    limit = float(os.environ.get("CAF_LOCAL_CKPT_MAX_GB") or DEFAULT_LOCAL_CKPT_MAX_GB)
    if not 0 < limit < float("inf"):
        raise CkptStageError("Invalid CAF_LOCAL_CKPT_MAX_GB")
    return limit


def _cache_cap_for_free_bytes(free_bytes: int) -> float:
    return min(_configured_cache_limit_gb(), 0.60 * free_bytes / (1024**3))


def _proc_stat(pid: int) -> Tuple[Optional[str], Optional[int]]:
    if _PROC is not None:
        try:
            raw = (_PROC / str(pid) / "stat").read_text(encoding="ascii", errors="replace")
            fields = raw.rsplit(")", 1)[1].split()
            return fields[0], int(fields[19])
        except (OSError, IndexError, ValueError):
            pass
    return None, None


def _boot_id() -> Optional[str]:
    if _PROC is not None:
        try:
            return (_PROC / "sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        except OSError:
            pass
    return None


def _pid_is_alive(pid: int, *, start_ticks: Optional[int] = None, boot_id: Optional[str] = None) -> bool:
    if pid <= 0:
        return False
    if boot_id is not None and (current_boot := _boot_id()) is not None and boot_id != current_boot:
        return False
    state, ticks = _proc_stat(pid)
    if state is not None:
        return state not in {"Z", "X", "x"} and (start_ticks is None or ticks == start_ticks)
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x100000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87
        try:
            return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) != 0
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


_launch_pins = ContextVar("launch_pins", default=None)
_launch_guard = Lock()
_launch_users = {}


@contextmanager
def launch_checkpoint_pin():
    held = set()
    token = _launch_pins.set(held)
    try:
        yield
    finally:
        _launch_pins.reset(token)
        with _launch_guard:
            for pin in held:
                _launch_users[pin] -= 1
                if not _launch_users[pin]:
                    del _launch_users[pin]
                    with suppress(OSError):
                        pin.unlink(missing_ok=True)


_temporary_files = ContextVar("temporary_checkpoint_files", default=None)
_temporary_owner = uuid.uuid4().hex


@contextmanager
def temporary_checkpoint_inputs():
    if _temporary_files.get() is not None:
        yield
        return
    files = {}
    token = _temporary_files.set(files)
    try:
        with launch_checkpoint_pin():
            yield
    finally:
        _temporary_files.reset(token)
        for path, generation in files.items():
            _release_cached_file(path, generation)


def wave_input_key(source, path):
    src = Path(source)
    if is_nas_path(path):
        rows = _source_manifest([(src.name, path, *_stat_sig(path))])
        return _source_cache_key(path, False, rows)
    if path.parent.parent == _local_cache_root() / "entries":
        return path.parent.name.rsplit("_", 1)[-1]
    return None


def _release_cached_file(path, generation):
    try:
        root = _local_cache_root()
        entry = path.parent
        meta = root / "meta"
        locks = root / ".locks"
        if (entry.parent != root / "entries" or entry.parent.is_symlink()
                or meta.is_symlink() or locks.is_symlink()):
            return
        key = entry.name.rsplit("_", 1)[-1]
        if not re.fullmatch(r"[0-9a-f]{20}", key):
            return
        with _key_lock(locks / "allocation.lock", timeout_s=0.5):
            with _key_lock(locks / f"{key}.lock", nonblocking=True) as acquired:
                if not acquired or entry.is_symlink() or path.is_symlink() or _has_live_pin(meta, key):
                    return
                ready = meta / f"{key}.ready.json"
                if ready.is_symlink() or not ready.is_file():
                    return
                doc = json.loads(ready.read_text(encoding="utf-8"))
                if (not isinstance(doc, dict) or doc.get("key") != key or doc.get("is_dir") is not False
                        or doc.get("temporary_owner") != _temporary_owner or doc.get("temporary_id") != generation):
                    return
                source = doc.get("src")
                if not isinstance(source, str) or entry != _cache_entry(root, Path(source), key):
                    return
                path.unlink(missing_ok=True)
                ready.unlink(missing_ok=True)
                (meta / f"{key}.last_used").unlink(missing_ok=True)
                entry.rmdir()
    except (OSError, ValueError, CkptStageError):
        return


def _pin_entry_for_pid(meta_root: Path, key: str) -> None:
    meta_root.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    _, ticks = _proc_stat(pid)
    record = dict(pid=pid, start_ticks=ticks, boot_id=_boot_id())
    held = _launch_pins.get()
    pin = meta_root / (f"{key}.pid.{pid}" if held is None else f"{key}.pid.launch.{pid}")
    tmp = meta_root / f".{key}.pin.{uuid.uuid4().hex}"
    try:
        tmp.write_text(json.dumps(record) + "\n", encoding="utf-8", newline="\n")
        if held is None:
            os.replace(tmp, pin)
        else:
            with _launch_guard:
                if pin not in held:
                    os.replace(tmp, pin)
                    _launch_users[pin] = _launch_users.get(pin, 0) + 1
                    held.add(pin)
    finally:
        tmp.unlink(missing_ok=True)


def _has_live_pin(meta_root: Path, key: str) -> bool:
    any_live = False
    for pin in meta_root.glob(f"{key}.pid.*"):
        suffix = pin.name.rsplit(".", 1)[-1]
        if not suffix.isdecimal():
            continue
        pid = int(suffix)
        try:
            record = json.loads(pin.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except ValueError:
            record = {}
        if not isinstance(record, dict):
            record = {}
        if record.get("pid", pid) == pid and _pid_is_alive(
            pid, start_ticks=record.get("start_ticks"), boot_id=record.get("boot_id")
        ):
            any_live = True
        else:
            pin.unlink(missing_ok=True)
    return any_live


def _write_reservation(reservation: Path, size: int) -> None:
    temp = reservation.with_suffix(".reserved.tmp")
    try:
        temp.unlink(missing_ok=True)
        with temp.open("x", encoding="ascii") as handle:
            handle.write(str(size))
        os.replace(temp, reservation)
    finally:
        temp.unlink(missing_ok=True)


def _read_reservation(reservation: Path) -> int:
    try:
        if reservation.is_symlink():
            raise ValueError("Reservation is a symlink")
        size = reservation.read_text(encoding="ascii")
        if not re.fullmatch(r"[0-9]+", size):
            raise ValueError("Reservation size is not a nonnegative integer")
        return int(size)
    except FileNotFoundError:
        return 0
    except ValueError as exc:
        raise CkptStageError(f"Invalid checkpoint cache reservation: {reservation}") from exc


def _clear_reservation(reservation: Path) -> None:
    reservation.unlink(missing_ok=True)
    reservation.with_suffix(".reserved.tmp").unlink(missing_ok=True)


def _evict_lru_if_needed(cache_root: Path, needed_bytes: int, active_key: str, *, already_local=False) -> None:
    entries_root = cache_root / "entries"
    meta_root = cache_root / "meta"
    locks_root = cache_root / ".locks"
    hit_free_bytes = shutil.disk_usage(cache_root).free if needed_bytes == 0 else 0
    min_free_bytes = (0 if already_local else needed_bytes) + (2 << 30)
    wrist_bytes = needed_bytes if already_local and needed_bytes > 40 << 30 else 0

    def large_wrist(directory, size):
        return size > 40 << 30 and directory.name.startswith("wrist.npy_")

    def entry_bytes(directory):
        nonlocal wrist_bytes
        size = _dir_size_bytes(directory)
        if large_wrist(directory, size):
            wrist_bytes = max(wrist_bytes, size)
        return size

    total_cache = evictable_bytes = reserved_cache = 0
    all_cands: List[Tuple[float, int, str, Path]] = []
    entries_by_key: Dict[str, List[Path]] = {}
    if entries_root.is_dir():
        for d in entries_root.iterdir():
            if d.is_symlink() or not d.is_dir() or not re.fullmatch(r".+_[0-9a-f]{20}", d.name):
                continue
            key = d.name.rsplit("_", 1)[-1]
            entries_by_key.setdefault(key, []).append(d)
    for marker in meta_root.glob("*.reserved*"):
        match = re.fullmatch(r"([0-9a-f]{20})\.reserved(?:\.tmp)?", marker.name)
        if match:
            entries_by_key.setdefault(match[1], [])

    for key, entries in entries_by_key.items():
        reservation = meta_root / f"{key}.reserved"
        if key == active_key:
            _clear_reservation(reservation)
            total_cache += sum(entry_bytes(d) for d in entries)
            continue
        with _key_lock(locks_root / f"{key}.lock", nonblocking=True) as got_lock:
            if got_lock:
                _clear_reservation(reservation)
                evictable = not _has_live_pin(meta_root, key)
                for d in entries:
                    if not d.is_dir() or d.is_symlink():
                        continue
                    sz = entry_bytes(d)
                    total_cache += sz
                    if evictable:
                        lu = meta_root / f"{key}.last_used"
                        mtime = (lu if lu.exists() else d).stat().st_mtime
                        all_cands.append((mtime, sz, key, d))
                        evictable_bytes += sz
            else:
                reserved = _read_reservation(reservation)
                sz = sum(entry_bytes(d) for d in entries)
                total_cache += sz
                if reserved:
                    landed = _dir_size_bytes(entries[0], include_temporary=False) if len(entries) == 1 else 0
                    reserved_cache += max(0, reserved - sz) if len(entries) == 1 else reserved
                    min_free_bytes += max(0, reserved - landed)

    if needed_bytes == 0:
        cap_gb = _cache_cap_for_free_bytes(hit_free_bytes + total_cache)
    else:
        cap_gb = local_cache_cap_gb(cache_root, total_cache + (needed_bytes if already_local else 0))
    if wrist_bytes:
        cap_gb = min(_configured_cache_limit_gb(), cap_gb + 0.40 * wrist_bytes / (1 << 30))
    max_bytes = int(cap_gb * (1024**3))
    total_cache += reserved_cache
    if total_cache - evictable_bytes + needed_bytes > max_bytes:
        raise CkptStageError("Insufficient local cache space: checkpoint exceeds the local cache cap")
    if all_cands:
        now_s = time.time()
        all_cands.sort(key=lambda x: (large_wrist(x[3], x[1]), x[0]))

        for enforce_grace in (True, False):
            for _mtime, sz, key, d in all_cands:
                if not d.exists():
                    continue
                if enforce_grace and (large_wrist(d, sz) or (now_s - _mtime) < DEFAULT_EVICT_GRACE_S):
                    continue
                free_b = shutil.disk_usage(cache_root).free
                if total_cache + needed_bytes <= max_bytes and free_b >= min_free_bytes:
                    return
                lp = locks_root / f"{key}.lock"
                with _key_lock(lp, nonblocking=True) as got_lock:
                    if not got_lock or _has_live_pin(meta_root, key):
                        continue
                    lu = meta_root / f"{key}.last_used"
                    if enforce_grace:
                        try:
                            cur_mtime = lu.stat().st_mtime if lu.exists() else d.stat().st_mtime
                        except OSError:
                            cur_mtime = 0.0
                        if (time.time() - cur_mtime) < DEFAULT_EVICT_GRACE_S:
                            continue
                    (meta_root / f"{key}.ready.json").unlink(missing_ok=True)
                    lu.unlink(missing_ok=True)
                    shutil.rmtree(d, ignore_errors=True)
                    total_cache = max(0, total_cache - sz + _dir_size_bytes(d))

    free_after = shutil.disk_usage(cache_root).free
    if total_cache + needed_bytes > max_bytes or (needed_bytes > 0 and free_after < min_free_bytes):
        raise CkptStageError(
            f"Insufficient local cache space under {cache_root}: used={total_cache}, "
            f"needed={needed_bytes}, cap={max_bytes}, free={free_after}, required={min_free_bytes}"
        )


def _stat_sig(p: Path) -> Tuple[int, int, int, int, int]:
    st = p.stat()
    return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))


def save_result_checkpoint(payload, path):
    import torch

    path = Path(path)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    receipt = path.with_name(f".{path.name}.sha256")
    digest = hashlib.sha256()

    class Writer:
        def write(self, data):
            count = output.write(data)
            if count != len(data):
                raise OSError("Incomplete checkpoint write")
            digest.update(data)
            return count

        def flush(self):
            output.flush()

    try:
        with temp.open("xb") as output:
            torch.save(payload, Writer())
        identity = _stat_sig(temp)
        os.replace(temp, path)
        with suppress(OSError):
            current = _stat_sig(path)
            if identity[:4] == current[:4]:
                temp.write_text(json.dumps([current, digest.hexdigest()]), encoding="ascii")
                os.replace(temp, receipt)
    finally:
        with suppress(OSError):
            temp.unlink(missing_ok=True)


def saved_result_sha(path, signature):
    if os.environ.get("CAF_FAST_VERIFY", "1") != "1":
        return None
    try:
        stamp = path.with_name(f".{path.name}.sha256")
        ident, digest = json.loads(stamp.read_text(encoding="ascii"))
        if ident == list(signature) and isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest):
            return digest
    except (OSError, TypeError, ValueError):
        pass
    return None


class _CombinedStop:
    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary

    def is_set(self) -> bool:
        return (self._primary is not None and self._primary.is_set()) or self._secondary.is_set()

    def wait(self, timeout=None) -> bool:
        if self.is_set():
            return True
        if self._primary is None:
            return self._secondary.wait(timeout)
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            if self.is_set():
                return True
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                step = min(0.05, rem)
            else:
                step = 0.05
            if self._secondary.wait(step):
                return True


def _copy_one_file(
    src_real: Path,
    dst_file: Path,
    expected_sig: Tuple[int, int, int, int, int],
    nastk_bin: Optional[str],
    *,
    stop=None,
    default_timeout_s=DEFAULT_NASTK_TIMEOUT_S,
) -> str:
    expected_size = int(expected_sig[2])
    require_nastk = os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1"
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst_file.parent / f".nastk_tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_target = tmp_dir / src_real.name
    try:
        timeout_s = max(30.0, float(os.environ.get("CAF_NASTK_TIMEOUT_S", str(default_timeout_s))))
    except ValueError:
        timeout_s = default_timeout_s
    try:
        if nastk_bin is not None:
            last_err = ""
            attempts = 1 if stop is not None and not require_nastk else 3
            for attempt in range(1, attempts + 1):
                _check_stop(stop)
                if tmp_target.is_dir():
                    shutil.rmtree(tmp_target, ignore_errors=True)
                elif tmp_target.exists():
                    tmp_target.unlink(missing_ok=True)
                if _stat_sig(src_real) != expected_sig:
                    raise CkptStageError(f"Source checkpoint file mutated before nastk cp: {src_real}")
                try:
                    returncode = _run_nastk_copy([nastk_bin, "cp", str(src_real), str(tmp_dir) + os.sep], timeout_s, stop)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    if (isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT)) or (stop is not None and isinstance(exc, InterruptedError)):
                        raise
                    last_err = f"{type(exc).__name__}: {exc}"
                    returncode = None
                _check_stop(stop)
                if returncode == 0:
                    if tmp_target.is_file() and not tmp_target.is_symlink() and tmp_target.stat().st_size == expected_size:
                        if _stat_sig(src_real) != expected_sig:
                            raise CkptStageError(
                                f"Source checkpoint file mutated during nastk cp: {src_real}"
                            )
                        _check_stop(stop)
                        os.replace(str(tmp_target), str(dst_file))
                        return "nastk cp"
                    last_err = (
                        f"size mismatch or missing target after nastk cp: "
                        f"expected={expected_size}, target={tmp_target}"
                    )
                elif returncode is not None:
                    last_err = f"rc={returncode}"
                if attempt < attempts:
                    if stop is None:
                        time.sleep(attempt * 1.5)
                    else:
                        stop.wait(attempt * 1.5)
            if attempts == 1 and _stat_sig(src_real) != expected_sig:
                raise CkptStageError(f"Source checkpoint file mutated during nastk cp: {src_real}")
            error = _NastkTransferError if attempts == 1 else CkptStageError
            raise error(
                f"nastk cp failed after {attempts} attempts for {src_real} -> {tmp_target}: {last_err}"
            )
        if require_nastk and is_nas_path(src_real):
            raise CkptStageError(f"CAF_REQUIRE_NASTK=1 but nastk binary not found for {src_real}")
        if _stat_sig(src_real) != expected_sig:
            raise CkptStageError(f"Source checkpoint file mutated before local copy: {src_real}")
        if stop is None:
            shutil.copy2(str(src_real), str(tmp_target))
        else:
            for attempt in range(3):
                _check_stop(stop)
                try:
                    with src_real.open("rb") as source, tmp_target.open("wb") as target:
                        while True:
                            _check_stop(stop)
                            chunk = source.read(8 << 20)
                            if not chunk:
                                break
                            _check_stop(stop)
                            target.write(chunk)
                    _check_stop(stop)
                    shutil.copystat(src_real, tmp_target)
                    break
                except OSError as exc:
                    if attempt == 2 or exc.errno not in (errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN):
                        raise
                    print(f"[WARN] phase=stage_retry errno={exc.errno} retry={attempt + 1}", flush=True)
                    stop.wait(0.5 * (attempt + 1))
        if (not tmp_target.is_file()) or tmp_target.stat().st_size != expected_size:
            raise CkptStageError(f"Local copy size mismatch for {src_real} -> {tmp_target}")
        if _stat_sig(src_real) != expected_sig:
            raise CkptStageError(f"Source checkpoint file mutated during local copy: {src_real}")
        _check_stop(stop)
        os.replace(str(tmp_target), str(dst_file))
        return "local copy"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


_BASE_COPY_ONE_FILE = _copy_one_file


def copy_model_input(source: Path, target: Path, stop) -> Path:
    target = target.absolute()
    is_dir, files = _collect_files(source)
    binary = resolve_nastk_bin()
    required = os.environ.get("CAF_REQUIRE_NASTK", "0") == "1"
    for rel, real, dev, ino, size, mt, ct in files:
        _check_stop(stop)
        dst = target / rel if is_dir else target
        weight = dst.suffix in {".safetensors", ".pt", ".pth", ".bin"}
        cmd = binary if (weight or required) and is_nas_path(real) else None
        sig = (dev, ino, size, mt, ct)
        start = time.monotonic()
        if weight:
            print(f"[PERF] phase=model_copy file={dst.name} bytes={size} nastk={int(bool(cmd))}", flush=True)
        try:
            method = _copy_one_file(real, dst, sig, cmd, stop=stop, default_timeout_s=300)
        except _NastkTransferError:
            _check_stop(stop)
            print(f"[WARN] nastk unavailable for {dst.name}, copying from mount to local disk", flush=True)
            binary = None
            method = _copy_one_file(real, dst, sig, None, stop=stop)
        if weight:
            print(f"[PERF] phase=model_copied file={dst.name} method={method!r} elapsed_s={time.monotonic()-start:.2f}", flush=True)
    return target


def _touch_last_used(meta_root: Path, key: str) -> None:
    try:
        meta_root.mkdir(parents=True, exist_ok=True)
        lu = meta_root / f"{key}.last_used"
        lu.write_text(f"{time.time():.3f}\n", encoding="utf-8")
    except OSError:
        pass


def _pin_cache_hit(cache_root: Path, key: str) -> None:
    with _key_lock(cache_root / ".locks" / "allocation.lock"):
        _evict_lru_if_needed(cache_root, 0, active_key=key)
        _pin_entry_for_pid(cache_root / "meta", key)
    _touch_last_used(cache_root / "meta", key)


def _checkpoint_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_manifest(files):
    return [
        {"rel": rel, "src": str(f_real), "dev": dev, "ino": ino, "size": sz, "mtime_ns": mt, "ctime_ns": ct}
        for rel, f_real, dev, ino, sz, mt, ct in files
    ]


def _source_cache_key(source: Path, is_dir: bool, files: list) -> str:
    payload = json.dumps(
        {"src": str(source), "is_dir": is_dir, "files": files}, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def _cache_entry(root: Path, source: Path, key: str) -> Path:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", source.name)[:48] or "ckpt"
    return root / "entries" / f"{name}_{key}"


def _snapshot_staged_resume(path: Path, files: list) -> dict:
    snapshot = {}
    for row in files:
        relative = row["rel"]
        name = Path(relative)
        if not name.parts or name.anchor or ".." in name.parts or name.as_posix() != relative:
            raise CkptStageError("Invalid prepared resume file name")
        local = path / name
        if local.resolve(strict=True) != local or not local.is_file():
            raise CkptStageError("Invalid file in prepared resume snapshot")
        signature = _stat_sig(local)
        if signature[2] != row["size"]:
            raise CkptStageError("Prepared resume snapshot size changed")
        snapshot[relative] = list(signature)
    if not snapshot or len(snapshot) != len(files):
        raise CkptStageError("Invalid prepared resume file manifest")
    return snapshot


def _write_ready(ready_path: Path, key: str, record: dict) -> None:
    temp = ready_path.parent / f".nastk_tmp_ready_{key}_{os.getpid()}.json"
    try:
        temp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp, ready_path)
    finally:
        temp.unlink(missing_ok=True)


def _stage(
    path: Union[str, Path], *, force: bool = False, prepare_resume: bool = False, stop=None, expected_file_key=None
) -> Path:
    _check_stop(stop)
    src_in = Path(path).expanduser()
    if src_in.is_symlink() and not src_in.exists():
        raise CkptStageError(f"Broken checkpoint link: {src_in}")
    if not src_in.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {src_in}")
    src_real = Path(os.path.realpath(str(src_in)))
    require_nastk = os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1"
    mode = os.environ.get("CAF_STAGE_CKPT", "auto" if require_nastk else "0").strip().lower()
    stage_off = not force and mode in ("0", "off", "false", "no")
    configured = os.environ.get("CAF_LOCAL_CKPT_DIR", "").strip() or DEFAULT_LOCAL_CKPT_DIR
    entries = Path(configured).expanduser().resolve() / "entries"
    if src_real.is_relative_to(entries) and src_real != entries:
        entry = src_real.relative_to(entries).parts[0]
        if re.fullmatch(r".+_[0-9a-f]{20}", entry):
            key = entry.rsplit("_", 1)[-1]
            root = _local_cache_root()
            with _key_lock(root / ".locks" / f"{key}.lock", stop=stop):
                if (root / "meta" / f"{key}.rejected.json").exists():
                    raise CkptStageError(f"Rejected local checkpoint entry: {key}")
                if not src_real.exists() or not (root / "meta" / f"{key}.ready.json").is_file():
                    raise CkptStageError("Incomplete local checkpoint entry")
                _pin_cache_hit(root, key)
                return src_real
    if stage_off and not require_nastk:
        return src_real

    is_dir, files = _collect_files(src_in)
    prepare_resume = prepare_resume and is_dir and src_real.name.startswith(".resume-")
    prepared_vlm = is_dir and src_real.parent.name == "prepared_slow_v1" and src_real.name == "Qwen3-VL-4B-Instruct"
    snapshot_required = prepare_resume or prepared_vlm or (not is_dir and src_in.name in ("wrist.npy", *_FAST_FEATURE_NAMES))
    on_nas = (
        is_nas_path(src_in)
        or is_nas_path(src_real)
        or any(is_nas_path(f_real) for _rel, f_real, _d, _i, _sz, _mt, _ct in files)
    )
    if stage_off:
        if require_nastk and on_nas:
            raise CkptStageError(
                f"Refusing CAF_STAGE_CKPT={mode!r} while CAF_REQUIRE_NASTK=1 on NAS path {src_real}"
            )
        return src_real

    needs_stage = bool(force) or mode in ("1", "always", "true", "yes") or on_nas
    if not needs_stage:
        return src_real

    cache_root = _local_cache_root()
    if (not force) and (not on_nas):
        try:
            src_real.relative_to(cache_root)
            return src_real
        except ValueError:
            pass
    if is_dir and cache_root.is_relative_to(src_real):
        raise CkptStageError("Cache directory inside source checkpoint")
    for name in ("entries", "meta", ".locks"):
        if (cache_root / name).is_symlink():
            raise CkptStageError("Unsafe staging directory")
    meta_root = cache_root / "meta"
    cache_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = _source_manifest(files)
    key = _source_cache_key(src_real, is_dir, manifest_rows)
    if expected_file_key is not None and key != expected_file_key:
        raise RuntimeError("VLAct source changed between Slow and CSDW")
    target_dir = _cache_entry(cache_root, src_real, key)
    result_path = target_dir if is_dir else (target_dir / src_in.name)
    temporary = None if is_dir else _temporary_files.get()
    ready_p = meta_root / f"{key}.ready.json"
    rejected_p = meta_root / f"{key}.rejected.json"
    lock_p = cache_root / ".locks" / f"{key}.lock"
    report_copy = is_dir and on_nas
    lock_start = time.monotonic()
    if report_copy:
        print(f"[CKPT_STAGE][PROGRESS] key={key} phase=key_lock_wait", flush=True)

    with _key_lock(lock_p, stop=stop):
        if report_copy:
            print(f"[CKPT_STAGE][PROGRESS] key={key} phase=key_lock elapsed_s={time.monotonic() - lock_start:.2f}", flush=True)
        if rejected_p.is_symlink():
            raise CkptStageError(f"Unexpected local resume entry metadata link: {rejected_p}")
        if prepare_resume and ready_p.is_symlink():
            raise CkptStageError("Unexpected ready record symlink for prepared resume")
        rebuild_rejected = rejected_p.exists()
        if not rebuild_rejected and ready_p.is_file() and not target_dir.is_symlink():
            try:
                ready_doc = json.loads(ready_p.read_text(encoding="utf-8"))
                method_ok = (not require_nastk) or bool(ready_doc.get("used_nastk", False))
                files_ok = (
                    ready_doc.get("key") == key
                    and ready_doc.get("files") == manifest_rows
                    and method_ok
                    and all(
                        (target_dir / r["rel"]).is_file()
                        and (not (target_dir / r["rel"]).is_symlink())
                        and (not is_nas_path(target_dir / r["rel"]))
                        and (target_dir / r["rel"]).stat().st_size == int(r["size"])
                        for r in manifest_rows
                    )
                )
                if files_ok and snapshot_required:
                    snapshot = ready_doc.get("staged_files")
                    files_ok = isinstance(snapshot, dict) and snapshot == _snapshot_staged_resume(target_dir, manifest_rows)
            except (CkptStageError, OSError, ValueError, TypeError, AttributeError):
                files_ok = False
            if files_ok:
                _pin_cache_hit(cache_root, key)
                if temporary is not None and ready_doc.get("temporary_owner") == _temporary_owner and ready_doc.get("temporary_id"):
                    temporary[result_path] = ready_doc["temporary_id"]
                return result_path
        if _has_live_pin(meta_root, key):
            raise CkptStageError(f"Cannot replace active checkpoint entry: {key}")
        if rebuild_rejected:
            rejected_doc = json.loads(rejected_p.read_text(encoding="utf-8"))
            if (
                not isinstance(rejected_doc, dict)
                or rejected_doc.get("key") != key
                or rejected_doc.get("src") != str(src_real)
                or rejected_doc.get("is_dir") is not True
                or rejected_doc.get("files") != manifest_rows
            ):
                raise CkptStageError(f"Rejected resume cache entry does not match the source: {target_dir}")
        total_bytes = sum(sz for _rel, _f_real, _d, _i, sz, _mt, _ct in files)
        workers = 1
        if prepare_resume and on_nas and not rebuild_rejected:
            workers_value = os.environ.get("CAF_RESUME_STAGE_COPY_WORKERS", "").strip()
            if workers_value not in ("", "1", "2"):
                raise CkptStageError("CAF_RESUME_STAGE_COPY_WORKERS must be 1 or 2")
            workers = int(workers_value) if workers_value else (2 if total_bytes >= 32 << 30 else 1)
        elif on_nas and not rebuild_rejected and sum(Path(f[0]).suffix == ".safetensors" for f in files) > 1:
            workers = 2
        allocation_start = time.monotonic()
        reservation = meta_root / f"{key}.reserved"
        allocation_lock = cache_root / ".locks" / "allocation.lock"
        with _key_lock(allocation_lock, stop=stop):
            if report_copy:
                print(f"[CKPT_STAGE][PROGRESS] key={key} phase=allocation_lock elapsed_s={time.monotonic() - allocation_start:.2f} files={len(files)} workers={workers}", flush=True)
            if rebuild_rejected and (
                target_dir.is_symlink()
                or (target_dir.exists() and (not target_dir.is_dir() or target_dir.resolve(strict=True) != target_dir))
            ):
                raise CkptStageError(f"Unsafe rejected cache entry: {target_dir}")
            ready_p.unlink(missing_ok=True)
            if target_dir.is_symlink():
                target_dir.unlink(missing_ok=True)
            elif target_dir.exists():
                shutil.rmtree(target_dir)
            _evict_lru_if_needed(cache_root, total_bytes, active_key=key)
            _check_stop(stop)
            _write_reservation(reservation, total_bytes)
            try:
                target_dir.mkdir(parents=True, exist_ok=False)
            except BaseException:
                reservation.unlink(missing_ok=True)
                raise
        try:
            nastk_bin = resolve_nastk_bin()
            nastk_failed = Event()
            abort = Event()
            worker_stop = _CombinedStop(stop, abort) if workers > 1 else stop
            pass_stop = (worker_stop is not None) and (stop is not None or _copy_one_file is _BASE_COPY_ONE_FILE)
            resume_probe = Lock() if prepare_resume and stop is not None and not require_nastk else None
            t0 = time.monotonic()

            def copy_file(item):
                index, (rel, f_real, dev, ino, sz, mt, ct) = item
                dst_f = target_dir / rel
                nas = is_nas_path(f_real)
                metadata = dst_f.suffix in {".json", ".txt", ".md", ".jinja"} or dst_f.name == ".gitattributes"
                use_nastk = nas and (require_nastk or not metadata)
                expected_sig = (dev, ino, sz, mt, ct)
                tag = f"[CKPT_STAGE][PROGRESS] key={key} file={index}/{len(files)} bytes={sz}"
                copy_start = time.monotonic()
                if report_copy:
                    print(f"{tag} phase=copy_start", flush=True)
                try:
                    options = {"stop": worker_stop} if pass_stop else {}
                    method = None
                    if use_nastk and nastk_bin is not None:
                        with resume_probe if resume_probe is not None else nullcontext():
                            if not nastk_failed.is_set():
                                try:
                                    method = _copy_one_file(f_real, dst_f, expected_sig, nastk_bin, **options)
                                except _NastkTransferError:
                                    _check_stop(worker_stop)
                                    nastk_failed.set()
                                    print(f"[WARN] {tag} nastk failed, continuing via mounted filesystem", flush=True)
                    if method is None:
                        method = _copy_one_file(f_real, dst_f, expected_sig, None, **options)
                    _check_stop(worker_stop)
                except BaseException as exc:
                    abort.set()
                    if report_copy and isinstance(exc, (CkptStageError, OSError, ValueError, subprocess.SubprocessError)):
                        print(f"{tag} phase=copy_failed elapsed_s={time.monotonic() - copy_start:.2f} error={type(exc).__name__}", flush=True)
                    raise
                if report_copy:
                    print(f"{tag} phase=copy_done method={method!r} elapsed_s={time.monotonic() - copy_start:.2f}", flush=True)
                if rebuild_rejected:
                    verify_start = time.monotonic()
                    if report_copy:
                        print(f"{tag} phase=rebuild_verify_start", flush=True)
                    if (
                        _checkpoint_file_sha256(dst_f) != _checkpoint_file_sha256(f_real)
                        or _stat_sig(f_real) != expected_sig
                    ):
                        abort.set()
                        raise CkptStageError(f"Rebuilt checkpoint differs from its source: {f_real}")
                    if report_copy:
                        print(f"{tag} phase=rebuild_verify_done elapsed_s={time.monotonic() - verify_start:.2f}", flush=True)
                return method, nas

            if workers == 1:
                methods = set(map(copy_file, enumerate(files, 1)))
            else:
                pool = ThreadPoolExecutor(max_workers=workers)
                copies = []
                failed = False
                try:
                    copies = [pool.submit(copy_file, item) for item in enumerate(files, 1)]
                    methods = set()
                    for copy in as_completed(copies):
                        try:
                            methods.add(copy.result())
                        except BaseException:
                            failed = True
                            abort.set()
                            break
                except BaseException:
                    abort.set()
                    raise
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
                if failed:
                    non_abort_errs = []
                    abort_errs = []
                    for copy in copies:
                        if copy.cancelled():
                            continue
                        exc = copy.exception()
                        if exc is None:
                            continue
                        if isinstance(exc, InterruptedError) and (stop is None or not stop.is_set()):
                            abort_errs.append(exc)
                        else:
                            non_abort_errs.append(exc)
                    if non_abort_errs:
                        raise non_abort_errs[0]
                    if abort_errs:
                        raise abort_errs[0]

            _check_stop(stop)
            used_nastk = all(method == "nastk cp" for method, nas in methods if nas)
            methods = {method for method, nas in methods}
            ready_doc = {
                "key": key,
                "src": str(src_real),
                "is_dir": is_dir,
                "used_nastk": bool(used_nastk),
                "files": manifest_rows,
                "staged_ts": time.time(),
            }
            if snapshot_required:
                ready_doc["staged_files"] = _snapshot_staged_resume(target_dir, manifest_rows)
            _check_stop(stop)
            if temporary is not None:
                ready_doc["temporary_owner"] = _temporary_owner
                ready_doc["temporary_id"] = uuid.uuid4().hex
                temporary[result_path] = ready_doc["temporary_id"]
            _write_ready(ready_p, key, ready_doc)
            _pin_entry_for_pid(meta_root, key)
            if rebuild_rejected:
                rejected_p.unlink()
        except BaseException:
            ready_p.unlink(missing_ok=True)
            (meta_root / f"{key}.pid.{os.getpid()}").unlink(missing_ok=True)
            shutil.rmtree(target_dir, ignore_errors=True)
            raise
        finally:
            with _key_lock(allocation_lock):
                reservation.unlink(missing_ok=True)
        _touch_last_used(meta_root, key)
        dt = time.monotonic() - t0
        m_str = "+".join(sorted(methods)) if methods else "cached"
        print(
            f"[CKPT_STAGE] {m_str}: {src_real} -> {result_path} "
            f"({len(files)} file(s), {total_bytes / (1024 ** 2):.1f} MiB, {dt:.2f}s)",
            flush=True,
        )
        return result_path


def _launch_input(path, stop):
    prepared = os.environ.get("CAF_PREPARED_INPUTS")
    direct = os.environ.get("CAF_DIRECT_INPUTS")
    if not (prepared or direct):
        return None
    _check_stop(stop)
    source = Path(path).expanduser().resolve()
    required = os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1"
    if direct and not required:
        with suppress(ValueError):
            paths = json.loads(direct)
            if isinstance(paths, list) and str(source) in paths and is_nas_path(source) and source.exists():
                return source
    if not prepared:
        return None
    try:
        mapping = json.loads(prepared)
        value = mapping.get(str(source)) if isinstance(mapping, dict) else None
        if not isinstance(value, str) or not value:
            return None
        try:
            local = Path(value).resolve()
        except RuntimeError:
            return None
        if local.name != source.name or not local.is_file() or not is_nas_path(source):
            return None
        root = _local_cache_root()
        sig = _stat_sig(source)
        rows = _source_manifest([(source.name, source, *sig)])
        key = _source_cache_key(source, False, rows)
        if local != _cache_entry(root, source, key) / source.name or local.stat().st_size != sig[2]:
            return None
        if required:
            ready = json.loads((root / "meta" / f"{key}.ready.json").read_text(encoding="utf-8"))
            if not isinstance(ready, dict) or ready.get("used_nastk") is not True:
                return None
        return _stage(local, stop=stop)
    except InterruptedError:
        raise
    except (ValueError, OSError, CkptStageError):
        return None


def stage_ckpt_for_load(
    path: Union[str, Path], *, force: bool = False, allow_direct_fallback: bool = True, stop=None, expected_file_key=None
) -> Path:
    def _direct_nas_fallback(reason: object) -> Optional[Path]:
        _check_stop(stop)
        if force or not allow_direct_fallback or os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1":
            return None
        src_in = Path(path).expanduser()
        if (not src_in.exists()) or (src_in.is_symlink() and not src_in.exists()):
            return None
        src_real = Path(os.path.realpath(str(src_in)))
        configured = os.environ.get("CAF_LOCAL_CKPT_DIR", "").strip() or DEFAULT_LOCAL_CKPT_DIR
        entries = Path(configured).expanduser().resolve() / "entries"
        if src_real.is_relative_to(entries) and src_real != entries:
            return None
        if not (is_nas_path(src_in) or is_nas_path(src_real)):
            return None
        print(f"[CKPT_STAGE][WARN] Falling back to direct read ({reason}): {src_real}", flush=True)
        return src_real

    try:
        if expected_file_key is None and not force and allow_direct_fallback and _launch_pins.get() is None:
            prepared = _launch_input(path, stop)
            if prepared is not None:
                return prepared
        result = _stage(path, force=force, prepare_resume=not allow_direct_fallback, stop=stop,
                        expected_file_key=expected_file_key)
        if not allow_direct_fallback and is_nas_path(result):
            raise CkptStageError("Refusing direct NAS checkpoint loading when local staging is required")
        return result
    except InterruptedError:
        raise
    except CkptStageError as exc:
        fb = _direct_nas_fallback(exc)
        if fb is not None:
            return fb
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        fb = _direct_nas_fallback(type(exc).__name__)
        if fb is not None:
            return fb
        raise CkptStageError(f"Checkpoint staging failed for {path}: {type(exc).__name__}") from exc


def confirm_prepared_source(source: Path, staged: Path) -> None:
    is_dir, files = _collect_files(source)
    if not is_dir or _source_cache_key(source, True, _source_manifest(files)) != staged.name.rsplit("_", 1)[-1]:
        raise CkptStageError("NAS resume source changed during preparation")


def pin_prepared_resume(source: Path, staged: Path, *, owner_pid: int) -> Path:
    cache_root = _local_cache_root()
    entries = cache_root / "entries"
    meta = cache_root / "meta"
    locks = cache_root / ".locks"
    if (
        not source.is_absolute()
        or not source.name.startswith(".resume-")
        or staged.parent != entries
        or not re.fullmatch(r".+_[0-9a-f]{20}", staged.name)
        or type(owner_pid) is not int
        or owner_pid <= 0
        or any(folder.is_symlink() for folder in (entries, meta, locks))
    ):
        raise CkptStageError("Invalid prepared resume location or owner")
    key = staged.name.rsplit("_", 1)[1]
    ready_file = meta / f"{key}.ready.json"
    rejected_file = meta / f"{key}.rejected.json"
    owner_pin = meta / f"{key}.pid.{owner_pid}"
    with _key_lock(locks / f"{key}.lock", timeout_s=30.0):
        if staged.is_symlink() or not staged.is_dir() or rejected_file.exists() or rejected_file.is_symlink():
            raise CkptStageError("Prepared resume directory is missing or rejected")
        if owner_pin.is_symlink() or not owner_pin.is_file():
            raise CkptStageError("Prepared resume owner pin is missing")
        try:
            owner = json.loads(owner_pin.read_text(encoding="utf-8"))
            if owner["pid"] != owner_pid or not _pid_is_alive(
                owner_pid, start_ticks=owner["start_ticks"], boot_id=owner["boot_id"]
            ):
                raise CkptStageError("Prepared resume owner pin is stale")
            if ready_file.is_symlink():
                raise CkptStageError("Prepared resume ready record is a symlink")
            ready = json.loads(ready_file.read_text(encoding="utf-8"))
            files = ready["files"]
            if (
                ready["key"] != key
                or ready["src"] != str(source)
                or ready["is_dir"] is not True
                or not isinstance(files, list)
                or _source_cache_key(source, True, files) != key
            ):
                raise CkptStageError("Prepared resume ready record does not match the source")
            if os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1" and ready["used_nastk"] is not True:
                raise CkptStageError("Prepared resume was not copied with required nastk")
            if ready["staged_files"] != _snapshot_staged_resume(staged, files):
                raise CkptStageError("Prepared resume snapshot changed since staging")
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            raise CkptStageError(f"Cannot verify prepared resume snapshot: {type(exc).__name__}") from exc
        _pin_entry_for_pid(meta, key)
    return staged


def reject_staged_resume(path: Path, source: Path) -> None:
    cache_root = _local_cache_root()
    meta_root = cache_root / "meta"
    locks_root = cache_root / ".locks"
    entries_root = cache_root / "entries"
    if (
        not is_nas_path(source)
        or path.parent != entries_root
        or not re.fullmatch(r".+_[0-9a-f]{20}", path.name)
        or any(folder.is_symlink() for folder in (entries_root, meta_root, locks_root))
    ):
        raise CkptStageError(f"Refusing to reject an unmanaged local resume entry: {path}")
    key = path.name.rsplit("_", 1)[-1]
    ready = meta_root / f"{key}.ready.json"
    rejected = meta_root / f"{key}.rejected.json"
    with _key_lock(locks_root / f"{key}.lock"):
        pin = meta_root / f"{key}.pid.{os.getpid()}"
        if path.is_symlink() or not path.is_dir() or not pin.is_file():
            raise CkptStageError(f"Cannot identify a pinned local resume entry: {path}")
        rejected_already = rejected.exists()
        record_path = rejected if rejected_already else ready
        if record_path.is_symlink():
            raise CkptStageError(f"Unexpected local resume entry metadata link: {record_path}")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("key") != key or record.get("src") != str(source) or record.get("is_dir") is not True:
            raise CkptStageError(f"Local resume entry does not match source: {path}")
        if not rejected_already:
            os.replace(ready, rejected)


def pin_prepared_wrist(source):
    return _pin_prepared_file(source, ("wrist.npy",))


def pin_prepared_feature(source):
    return _pin_prepared_file(source, _FAST_FEATURE_NAMES)


def prepared_fast_input(path):
    if os.environ.get("CAF_LOCAL_FAST_TRAIN") == "1":
        try:
            local = pin_prepared_wrist(path) if Path(path).name == "wrist.npy" else pin_prepared_feature(path)
            if local is not None:
                print(f"[PERF] phase=fast_input_hit source={path} local={local}", flush=True)
                return local
        except (OSError, ValueError, RuntimeError, CkptStageError):
            pass
    return path


def _pin_prepared_file(source, names):
    source = Path(source)
    if source.name not in names:
        return None
    root = _local_cache_root()
    if not (root / "meta").is_dir():
        return None
    _, files = _collect_files(source)
    real = source.resolve(strict=True)
    manifest = _source_manifest(files)
    key = _source_cache_key(real, False, manifest)
    entry = _cache_entry(root, real, key)
    meta = root / "meta"
    ready = meta / f"{key}.ready.json"
    if not ready.is_file() or ready.is_symlink():
        return None
    for attempt in range(13):
        if attempt:
            time.sleep(0.002)
        with _key_lock(root / ".locks" / f"{key}.lock", nonblocking=True) as acquired:
            if not acquired:
                continue
            if (meta / f"{key}.rejected.json").exists():
                return None
            doc = json.loads(ready.read_text(encoding="utf-8"))
            if (not isinstance(doc, dict) or doc.get("key") != key or doc.get("files") != manifest
                    or doc.get("staged_files") != _snapshot_staged_resume(entry, manifest)):
                return None
            _pin_entry_for_pid(meta, key)
            return entry / source.name
    return None


def unpin_ckpt_for_pid(path: Union[str, Path]) -> bool:
    try:
        p_real = Path(os.path.realpath(str(Path(path).expanduser())))
        cache_root = _local_cache_root()
        entries = cache_root / "entries"
        if not (p_real.is_relative_to(entries) and p_real != entries):
            return False
        entry = p_real.relative_to(entries).parts[0]
        if not re.fullmatch(r".+_[0-9a-f]{20}", entry):
            return False
        key = entry.rsplit("_", 1)[-1]
        pin = cache_root / "meta" / f"{key}.pid.{os.getpid()}"
        if pin.exists():
            pin.unlink(missing_ok=True)
            return True
    except OSError:
        return False
    return False


def prune_unpinned_cache() -> Tuple[int, int]:
    cache_root = _local_cache_root()
    entries_root = cache_root / "entries"
    meta_root = cache_root / "meta"
    locks_root = cache_root / ".locks"
    if not entries_root.is_dir():
        return (0, 0)
    removed = 0
    freed = 0
    for d in sorted(entries_root.iterdir()):
        if d.is_symlink() or not d.is_dir() or not re.fullmatch(r".+_[0-9a-f]{20}", d.name):
            continue
        key = d.name.rsplit("_", 1)[-1]
        with _key_lock(locks_root / "allocation.lock"):
            with _key_lock(locks_root / f"{key}.lock", nonblocking=True) as got_lock:
                if not got_lock or not d.is_dir() or d.is_symlink() or _has_live_pin(meta_root, key):
                    continue
                _clear_reservation(meta_root / f"{key}.reserved")
                sz = _dir_size_bytes(d)
                (meta_root / f"{key}.ready.json").unlink(missing_ok=True)
                (meta_root / f"{key}.last_used").unlink(missing_ok=True)
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
                freed += sz
    return (removed, freed)
