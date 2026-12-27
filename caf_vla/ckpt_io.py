from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

try:
    import fcntl
except ImportError:
    fcntl = None

DEFAULT_NAS_PREFIXES: Tuple[str, ...] = ("/mnt/bn/",)
DEFAULT_LOCAL_CKPT_DIR = (
    f"/tmp/caf_vla_ckpt_cache_{os.geteuid()}" if hasattr(os, "geteuid") else "/tmp/caf_vla_ckpt_cache"
)
DEFAULT_LOCAL_CKPT_MAX_GB = 120.0
DEFAULT_NASTK_TIMEOUT_S = 1800.0
DEFAULT_LOCK_TIMEOUT_S = 3600.0
DEFAULT_EVICT_GRACE_S = 300.0
_PROC = Path("/proc") if sys.platform.startswith("linux") else None
_INTERNAL_NAMES = frozenset({".stage_ready.json", ".last_used"})


class CkptStageError(RuntimeError):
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


@contextmanager
def _key_lock(lock_path: Path, *, nonblocking: bool = False) -> Iterator[bool]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is not None:
        fh = lock_path.open("a+", encoding="utf-8")
        acquired = False
        try:
            if nonblocking:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except OSError:
                    acquired = False
                yield acquired
                return
            t0 = time.monotonic()
            timeout_s = _lock_timeout_s()
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except OSError:
                    if time.monotonic() - t0 > timeout_s:
                        raise CkptStageError(
                            f"Timed out after {timeout_s:.0f}s waiting for local staging lock {lock_path}"
                        )
                    time.sleep(0.05)
            yield True
        finally:
            try:
                if acquired:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()
        return

    lock_dir = lock_path.with_suffix(".lockdir")
    acquired = False
    if nonblocking:
        try:
            os.mkdir(str(lock_dir))
            acquired = True
        except FileExistsError:
            acquired = False
        try:
            yield acquired
        finally:
            if acquired:
                try:
                    os.rmdir(str(lock_dir))
                except OSError:
                    pass
        return

    t0 = time.monotonic()
    timeout_s = _lock_timeout_s()
    while True:
        try:
            os.mkdir(str(lock_dir))
            acquired = True
            break
        except FileExistsError:
            if time.monotonic() - t0 > timeout_s:
                raise CkptStageError(
                    f"Timed out after {timeout_s:.0f}s waiting for local staging lock {lock_dir}"
                )
            time.sleep(0.05)
    try:
        yield True
    finally:
        if acquired:
            try:
                os.rmdir(str(lock_dir))
            except OSError:
                pass


def _dir_size_bytes(p: Path) -> int:
    total = 0
    if not p.is_dir():
        return 0
    for root_s, _dirs, files in os.walk(str(p)):
        for fn in files:
            try:
                total += (Path(root_s) / fn).stat().st_size
            except OSError:
                pass
    return total


def local_cache_cap_gb(cache_root: Path, evictable_bytes: int = 0) -> float:
    free_gb = (shutil.disk_usage(cache_root).free + evictable_bytes) / (1024**3)
    limit = float(os.environ.get("CAF_LOCAL_CKPT_MAX_GB") or DEFAULT_LOCAL_CKPT_MAX_GB)
    if not 0 < limit < float("inf"):
        raise CkptStageError("Invalid CAF_LOCAL_CKPT_MAX_GB")
    return min(limit, 0.60 * free_gb)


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


def _pin_entry_for_pid(meta_root: Path, key: str) -> None:
    meta_root.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    _, ticks = _proc_stat(pid)
    record = dict(pid=pid, start_ticks=ticks, boot_id=_boot_id())
    pin = meta_root / f"{key}.pid.{pid}"
    tmp = meta_root / f".{key}.pin.{uuid.uuid4().hex}"
    try:
        tmp.write_text(json.dumps(record) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, pin)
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


def _evict_lru_if_needed(cache_root: Path, needed_bytes: int, active_key: str) -> None:
    entries_root = cache_root / "entries"
    meta_root = cache_root / "meta"
    locks_root = cache_root / ".locks"
    min_free_bytes = int(needed_bytes) + (2 << 30)
    total_cache = evictable_bytes = active_bytes = 0
    all_cands: List[Tuple[float, int, str, Path]] = []
    if entries_root.is_dir():
        for d in entries_root.iterdir():
            if d.is_symlink() or not d.is_dir() or not re.fullmatch(r".+_[0-9a-f]{20}", d.name):
                continue
            sz = _dir_size_bytes(d)
            total_cache += sz
            key = d.name.rsplit("_", 1)[-1]
            if key == active_key:
                active_bytes += sz
                continue
            with _key_lock(locks_root / f"{key}.lock", nonblocking=True) as got_lock:
                if not got_lock or _has_live_pin(meta_root, key):
                    continue
                lu = meta_root / f"{key}.last_used"
                mtime = (lu if lu.exists() else d).stat().st_mtime
                all_cands.append((mtime, sz, key, d))
                evictable_bytes += sz

    capacity_base = total_cache if needed_bytes == 0 else evictable_bytes
    max_bytes = int(local_cache_cap_gb(cache_root, capacity_base) * (1024**3))
    if active_bytes + needed_bytes > max_bytes:
        raise CkptStageError("Checkpoint exceeds the local cache cap")
    if all_cands:
        now_s = time.time()
        all_cands.sort(key=lambda x: x[0])

        for enforce_grace in (True, False):
            for _mtime, sz, key, d in all_cands:
                if not d.exists():
                    continue
                if enforce_grace and (now_s - _mtime) < DEFAULT_EVICT_GRACE_S:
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


def _copy_one_file(
    src_real: Path,
    dst_file: Path,
    expected_sig: Tuple[int, int, int, int, int],
    nastk_bin: Optional[str],
) -> str:
    expected_size = int(expected_sig[2])
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst_file.parent / f".nastk_tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_target = tmp_dir / src_real.name
    try:
        timeout_s = max(30.0, float(os.environ.get("CAF_NASTK_TIMEOUT_S", str(DEFAULT_NASTK_TIMEOUT_S))))
    except ValueError:
        timeout_s = DEFAULT_NASTK_TIMEOUT_S
    try:
        if nastk_bin is not None:
            last_err = ""
            for attempt in range(1, 4):
                if tmp_target.is_dir():
                    shutil.rmtree(tmp_target, ignore_errors=True)
                elif tmp_target.exists():
                    tmp_target.unlink(missing_ok=True)
                if _stat_sig(src_real) != expected_sig:
                    raise CkptStageError(f"Source checkpoint file mutated before nastk cp: {src_real}")
                try:
                    proc = subprocess.run(
                        [nastk_bin, "cp", str(src_real), str(tmp_target)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=timeout_s,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    if attempt < 3:
                        time.sleep(float(attempt) * 1.5)
                    continue
                if proc.returncode == 0:
                    copied: Optional[Path] = None
                    if tmp_target.is_file() and (not tmp_target.is_symlink()):
                        copied = tmp_target
                    elif (
                        tmp_target.is_dir()
                        and (tmp_target / src_real.name).is_file()
                        and (not (tmp_target / src_real.name).is_symlink())
                    ):
                        copied = tmp_target / src_real.name
                    if copied is not None and copied.stat().st_size == expected_size:
                        if _stat_sig(src_real) != expected_sig:
                            raise CkptStageError(
                                f"Source checkpoint file mutated during nastk cp: {src_real}"
                            )
                        os.replace(str(copied), str(dst_file))
                        return "nastk cp"
                    last_err = (
                        f"size mismatch or missing target after nastk cp: "
                        f"expected={expected_size}, copied={copied}"
                    )
                else:
                    last_err = f"rc={proc.returncode}"
                if attempt < 3:
                    time.sleep(float(attempt) * 1.5)
            raise CkptStageError(
                f"nastk cp failed after 3 attempts for {src_real} -> {tmp_target}: {last_err}"
            )
        if os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1" and is_nas_path(src_real):
            raise CkptStageError(f"CAF_REQUIRE_NASTK=1 but nastk binary not found for {src_real}")
        if _stat_sig(src_real) != expected_sig:
            raise CkptStageError(f"Source checkpoint file mutated before local copy: {src_real}")
        shutil.copy2(str(src_real), str(tmp_target))
        if (not tmp_target.is_file()) or tmp_target.stat().st_size != expected_size:
            raise CkptStageError(f"Local copy size mismatch for {src_real} -> {tmp_target}")
        if _stat_sig(src_real) != expected_sig:
            raise CkptStageError(f"Source checkpoint file mutated during local copy: {src_real}")
        os.replace(str(tmp_target), str(dst_file))
        return "local copy"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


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


def _stage(path: Union[str, Path], *, force: bool = False) -> Path:
    src_in = Path(path).expanduser()
    if src_in.is_symlink() and not src_in.exists():
        raise CkptStageError(f"Broken checkpoint link: {src_in}")
    if not src_in.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {src_in}")
    src_real = Path(os.path.realpath(str(src_in)))

    is_dir, files = _collect_files(src_in)
    on_nas = (
        is_nas_path(src_in)
        or is_nas_path(src_real)
        or any(is_nas_path(f_real) for _rel, f_real, _d, _i, _sz, _mt, _ct in files)
    )
    require_nastk = os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1"
    mode = os.environ.get("CAF_STAGE_CKPT", "auto").strip().lower()
    configured = os.environ.get("CAF_LOCAL_CKPT_DIR", "").strip() or DEFAULT_LOCAL_CKPT_DIR
    entries = Path(configured).expanduser().resolve() / "entries"
    if src_real.is_relative_to(entries) and src_real != entries:
        entry = src_real.relative_to(entries).parts[0]
        if re.fullmatch(r".+_[0-9a-f]{20}", entry):
            key = entry.rsplit("_", 1)[-1]
            root = _local_cache_root()
            with _key_lock(root / ".locks" / f"{key}.lock"):
                if (root / "meta" / f"{key}.rejected.json").exists():
                    raise CkptStageError(f"Rejected local checkpoint entry: {key}")
                if not src_real.exists() or not (root / "meta" / f"{key}.ready.json").is_file():
                    raise CkptStageError("Incomplete local checkpoint entry")
                _pin_cache_hit(root, key)
                return src_real
    if (not force) and mode in ("0", "off", "false", "no"):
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
    manifest_rows = [
        {"rel": rel, "src": str(f_real), "dev": dev, "ino": ino, "size": sz, "mtime_ns": mt, "ctime_ns": ct}
        for rel, f_real, dev, ino, sz, mt, ct in files
    ]
    key_payload = json.dumps(
        {"src": str(src_real), "is_dir": is_dir, "files": manifest_rows},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    key = hashlib.sha256(key_payload).hexdigest()[:20]
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", src_real.name)[:48] or "ckpt"
    target_dir = cache_root / "entries" / f"{safe_name}_{key}"
    result_path = target_dir if is_dir else (target_dir / src_in.name)
    ready_p = meta_root / f"{key}.ready.json"
    rejected_p = meta_root / f"{key}.rejected.json"
    lock_p = cache_root / ".locks" / f"{key}.lock"

    with _key_lock(lock_p):
        if rejected_p.is_symlink():
            raise CkptStageError(f"Unexpected local resume entry metadata link: {rejected_p}")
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
            except (OSError, ValueError, TypeError, AttributeError):
                files_ok = False
            if files_ok:
                _pin_cache_hit(cache_root, key)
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
        ready_p.unlink(missing_ok=True)

        total_bytes = sum(sz for _rel, _f_real, _d, _i, sz, _mt, _ct in files)
        with _key_lock(cache_root / ".locks" / "allocation.lock"):
            if rebuild_rejected and (
                target_dir.is_symlink()
                or (target_dir.exists() and (not target_dir.is_dir() or target_dir.resolve(strict=True) != target_dir))
            ):
                raise CkptStageError(f"Unsafe rejected cache entry: {target_dir}")
            if target_dir.is_symlink():
                target_dir.unlink(missing_ok=True)
            elif target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=not rebuild_rejected)
            _evict_lru_if_needed(cache_root, total_bytes, active_key=key)
            target_dir.mkdir(parents=True, exist_ok=False)
            nastk_bin = resolve_nastk_bin()
            methods: set[str] = set()
            t0 = time.monotonic()
            for rel, f_real, dev, ino, sz, mt, ct in files:
                dst_f = target_dir / rel
                file_bin = nastk_bin if is_nas_path(f_real) else None
                expected_sig = (dev, ino, sz, mt, ct)
                methods.add(_copy_one_file(f_real, dst_f, expected_sig, file_bin))
                if rebuild_rejected and (
                    _checkpoint_file_sha256(dst_f) != _checkpoint_file_sha256(f_real)
                    or _stat_sig(f_real) != expected_sig
                ):
                    raise CkptStageError(f"Rebuilt checkpoint differs from its source: {f_real}")

            nas_files = [f_real for _rel, f_real, _d, _i, _sz, _mt, _ct in files if is_nas_path(f_real)]
            used_nastk = (len(nas_files) == 0) or (
                "nastk cp" in methods and (not any(is_nas_path(f) and nastk_bin is None for f in nas_files))
            )
            ready_tmp = meta_root / f".nastk_tmp_ready_{key}_{os.getpid()}.json"
            ready_tmp.write_text(
                json.dumps(
                    {
                        "key": key,
                        "src": str(src_real),
                        "is_dir": is_dir,
                        "used_nastk": bool(used_nastk),
                        "files": manifest_rows,
                        "staged_ts": time.time(),
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(str(ready_tmp), str(ready_p))
            if rebuild_rejected:
                rejected_p.unlink()
            _pin_entry_for_pid(meta_root, key)
        _touch_last_used(meta_root, key)
        dt = time.monotonic() - t0
        m_str = "+".join(sorted(methods)) if methods else "cached"
        print(
            f"[CKPT_STAGE] {m_str}: {src_real} -> {result_path} "
            f"({len(files)} file(s), {total_bytes / (1024 ** 2):.1f} MiB, {dt:.2f}s)",
            flush=True,
        )
        return result_path


def stage_ckpt_for_load(path: Union[str, Path], *, force: bool = False) -> Path:
    def _direct_nas_fallback(reason: object) -> Optional[Path]:
        if force or os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1":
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
        return _stage(path, force=force)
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
        with _key_lock(locks_root / f"{key}.lock", nonblocking=True) as got_lock:
            if not got_lock or _has_live_pin(meta_root, key):
                continue
            sz = _dir_size_bytes(d)
            (meta_root / f"{key}.ready.json").unlink(missing_ok=True)
            (meta_root / f"{key}.last_used").unlink(missing_ok=True)
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
            freed += sz
    return (removed, freed)
