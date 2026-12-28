from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from caf_vla import ckpt_io


GiB = 1024**3


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(root))
    monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", "1")
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "0")
    monkeypatch.delenv("CAF_PREPARED_INPUTS", raising=False)
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * GiB))
    return root


def _stage(source):
    return ckpt_io.stage_ckpt_for_load(source, force=True, allow_direct_fallback=False)


def _source(directory, name="model.pt", size=8):
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / name
    source.write_bytes(b"x" * size)
    return source


def _set_cap(monkeypatch, size):
    monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", str(size / GiB))


def test_different_keys_copy_concurrently_and_fit_the_cache(cache, tmp_path, monkeypatch):
    one = _source(tmp_path / "source1")
    two = _source(tmp_path / "source2")
    _set_cap(monkeypatch, 16)
    entered = Barrier(2, timeout=5)
    checked = Barrier(2, timeout=5)
    real_copy = ckpt_io._copy_one_file

    def copy(*args, **kwargs):
        entered.wait()
        assert sorted(marker.read_text() for marker in (cache / "meta").glob("*.reserved")) == ["8", "8"]
        assert ckpt_io.prune_unpinned_cache() == (0, 0)
        checked.wait()
        return real_copy(*args, **kwargs)

    monkeypatch.setattr(ckpt_io, "_copy_one_file", copy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.submit(_stage, one), pool.submit(_stage, two)
        staged_one, staged_two = first.result(timeout=10), second.result(timeout=10)
    assert staged_one != staged_two
    assert staged_one.read_bytes() == one.read_bytes()
    assert staged_two.read_bytes() == two.read_bytes()
    assert not list((cache / "meta").glob("*.reserved*"))


def test_combined_quota_rejects_only_the_later_writer(cache, tmp_path, monkeypatch):
    one = _source(tmp_path / "source1")
    two = _source(tmp_path / "source2")
    _set_cap(monkeypatch, 12)
    entered, release = Event(), Event()
    real_copy = ckpt_io._copy_one_file

    def copy(source, *args, **kwargs):
        assert source == one
        entered.set()
        assert release.wait(timeout=10)
        return real_copy(source, *args, **kwargs)

    monkeypatch.setattr(ckpt_io, "_copy_one_file", copy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_stage, one)
        try:
            assert entered.wait(timeout=5)
            second = pool.submit(_stage, two)
            with pytest.raises(ckpt_io.CkptStageError, match="Insufficient local cache space"):
                second.result(timeout=5)
            assert not first.done()
        finally:
            release.set()
        staged = first.result(timeout=5)
    assert staged.read_bytes() == one.read_bytes()
    assert list((cache / "entries").iterdir()) == [staged.parent]
    assert not list((cache / "meta").glob("*.reserved*"))
    assert _stage(one) == staged


@pytest.mark.parametrize("state", ["copying", "pinned"])
def test_dynamic_cap_includes_already_landed_cache_bytes(cache, monkeypatch, state):
    key = "a" * 20
    old = cache / "entries" / f"model_{key}"
    old.mkdir(parents=True)
    meta = cache / "meta"
    meta.mkdir()
    monkeypatch.delenv("CAF_LOCAL_CKPT_MAX_GB")
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda _: SimpleNamespace(free=14 * GiB))
    monkeypatch.setattr(ckpt_io, "_dir_size_bytes", lambda path, **_: 16 * GiB if path == old else 0)

    if state == "pinned":
        ckpt_io._pin_entry_for_pid(meta, key)
        ckpt_io._evict_lru_if_needed(cache, 2 * GiB, "new")
    else:
        ckpt_io._write_reservation(meta / f"{key}.reserved", 16 * GiB)
        with ckpt_io._key_lock(cache / ".locks" / f"{key}.lock"):
            ckpt_io._evict_lru_if_needed(cache, 2 * GiB, "new")
    assert old.is_dir()


def test_shared_launch_scope_removes_its_pin_and_keeps_ordinary_pin(cache, monkeypatch):
    key = "a" * 20
    meta = cache / "meta"
    entered = Barrier(2, timeout=5)
    guard = ckpt_io._launch_guard

    class SynchronizedGuard:
        def __enter__(self):
            if ckpt_io._launch_pins.get() is not None:
                entered.wait()
            guard.acquire()

        def __exit__(self, *args):
            guard.release()

    ckpt_io._pin_entry_for_pid(meta, key)
    ordinary_pin = next(meta.glob(f"{key}.pid.*"))
    monkeypatch.setattr(ckpt_io, "_launch_guard", SynchronizedGuard())
    monkeypatch.setattr(ckpt_io, "_launch_users", {})
    with ckpt_io.launch_checkpoint_pin():
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(copy_context().run, ckpt_io._pin_entry_for_pid, meta, key)
                for _ in range(2)
            ]
            for future in futures:
                future.result(timeout=10)
        assert len(list(meta.glob(f"{key}.pid.launch.*"))) == 1

    assert list(meta.glob(f"{key}.pid.*")) == [ordinary_pin]


def test_physical_reservation_ignores_temporary_data_that_may_be_retried(cache, tmp_path, monkeypatch):
    one = _source(tmp_path / "source1")
    two = _source(tmp_path / "source2", size=4)
    entered, release = Event(), Event()
    temp_files = []
    real_copy = ckpt_io._copy_one_file
    real_size = ckpt_io._dir_size_bytes

    def disk_usage(_):
        return SimpleNamespace(free=2 * GiB + 11 - real_size(cache / "entries"))

    def size(path, **kwargs):
        total = real_size(path, **kwargs)
        if path.name.startswith("model.pt_") and kwargs.get("include_temporary", True):
            temp_files[0].unlink(missing_ok=True)
        return total

    def copy(source, target, *args, **kwargs):
        assert source == one
        temp = target.parent / ".nastk_tmp_retry" / source.name
        temp.parent.mkdir()
        temp.write_bytes(b"x" * 7)
        temp_files.append(temp)
        entered.set()
        assert release.wait(timeout=10)
        return real_copy(source, target, *args, **kwargs)

    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(ckpt_io, "_dir_size_bytes", size)
    monkeypatch.setattr(ckpt_io, "_copy_one_file", copy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_stage, one)
        try:
            assert entered.wait(timeout=5)
            second = pool.submit(_stage, two)
            with pytest.raises(ckpt_io.CkptStageError, match="Insufficient local cache space"):
                second.result(timeout=5)
            assert not temp_files[0].exists()
        finally:
            release.set()
        assert first.result(timeout=5).read_bytes() == one.read_bytes()


def test_physical_reservation_credits_files_already_published(cache, tmp_path, monkeypatch):
    source_dir = tmp_path / "source1"
    _source(source_dir, name="one.pt", size=5)
    _source(source_dir, name="two.pt", size=3)
    other = _source(tmp_path / "source2", size=4)
    entered, release = Event(), Event()
    real_copy = ckpt_io._copy_one_file

    def disk_usage(_):
        return SimpleNamespace(free=2 * GiB + 12 - ckpt_io._dir_size_bytes(cache / "entries"))

    def copy(source, *args, **kwargs):
        if source.name == "two.pt":
            entered.set()
            assert release.wait(timeout=10)
        return real_copy(source, *args, **kwargs)

    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(ckpt_io, "_copy_one_file", copy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_stage, source_dir)
        try:
            assert entered.wait(timeout=5)
            assert pool.submit(_stage, other).result(timeout=5).read_bytes() == other.read_bytes()
        finally:
            release.set()
        staged = first.result(timeout=5)
    assert sorted(path.name for path in staged.iterdir()) == ["one.pt", "two.pt"]



def test_managed_entry_reader_waits_for_copy_and_pins_under_allocation_lock(cache, tmp_path, monkeypatch):
    source = _source(tmp_path / "source")
    copied, waiting, release = Event(), Event(), Event()
    reader_stop = Event()
    target_files = []
    real_copy = ckpt_io._copy_one_file
    real_key_lock = ckpt_io._key_lock
    real_pin = ckpt_io._pin_entry_for_pid

    def copy(_source, target, *args, **kwargs):
        method = real_copy(_source, target, *args, **kwargs)
        target_files.append(target)
        copied.set()
        assert release.wait(timeout=10)
        return method

    @contextmanager
    def key_lock(path, **kwargs):
        if kwargs.get("stop") is reader_stop:
            waiting.set()
        with real_key_lock(path, **kwargs) as held:
            yield held

    def pin(meta, key, **kwargs):
        if waiting.is_set() and not (meta / f"{key}.reserved").exists():
            with real_key_lock(cache / ".locks" / "allocation.lock", nonblocking=True) as held:
                assert not held
        return real_pin(meta, key, **kwargs)

    monkeypatch.setattr(ckpt_io, "_copy_one_file", copy)
    monkeypatch.setattr(ckpt_io, "_key_lock", key_lock)
    monkeypatch.setattr(ckpt_io, "_pin_entry_for_pid", pin)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(_stage, source)
        try:
            assert copied.wait(timeout=5)
            reader = pool.submit(ckpt_io.stage_ckpt_for_load, target_files[0], stop=reader_stop)
            assert waiting.wait(timeout=5)
            assert not reader.done()
            assert not list((cache / "meta").glob("*.ready.json"))
        finally:
            release.set()
        assert reader.result(timeout=5) == writer.result(timeout=5)


def test_cache_hit_remains_valid_as_an_admitted_writer_fills_disk(cache, tmp_path, monkeypatch):
    source = _source(tmp_path / "source")
    staged = _stage(source)
    number = "a" * 20
    busy_entry = cache / "entries" / f"busy_{number}"
    busy_entry.mkdir()
    (cache / "meta" / f"{number}.reserved").write_text(str(4 * GiB), encoding="ascii")
    free = [9 * GiB]
    monkeypatch.delenv("CAF_LOCAL_CKPT_MAX_GB")
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda _: SimpleNamespace(free=free[0]))

    def size(path, **kwargs):
        if path == busy_entry:
            free[0] = 5 * GiB
            return 0 if kwargs.get("include_temporary", True) else 4 * GiB
        return GiB

    monkeypatch.setattr(ckpt_io, "_dir_size_bytes", size)
    with ckpt_io._key_lock(cache / ".locks" / f"{number}.lock"):
        assert _stage(source) == staged


def test_stale_reservations_with_and_without_entries_are_reaped(cache, tmp_path, monkeypatch):
    _set_cap(monkeypatch, 8)
    orphaned, partial = "a" * 20, "b" * 20
    meta = cache / "meta"
    meta.mkdir(parents=True)
    (meta / f"{orphaned}.reserved").write_text("1000", encoding="ascii")
    (meta / f"{partial}.reserved").write_text("1000", encoding="ascii")
    (meta / f"{orphaned}.reserved.tmp").write_text("1", encoding="ascii")
    partial_entry = cache / "entries" / f"incomplete_{partial}"
    _source(partial_entry, size=3)

    source = _source(tmp_path / "source")
    staged = _stage(source)
    assert staged.read_bytes() == source.read_bytes()
    assert not partial_entry.exists()
    assert not list(meta.glob("*.reserved*"))


@pytest.mark.parametrize("phase", ["reserve", "mkdir", "copy", "ready"])
def test_failed_stage_releases_quota_without_exposing_partial_data(cache, tmp_path, monkeypatch, phase):
    source = _source(tmp_path / "source")
    _set_cap(monkeypatch, 8)
    meta = cache / "meta"
    real_copy = ckpt_io._copy_one_file
    real_mkdir = Path.mkdir
    real_replace = ckpt_io.os.replace

    def replace(src, dst):
        if phase == "reserve" and Path(dst).suffix == ".reserved":
            raise OSError("Injected reservation publication failure")
        if phase == "ready" and Path(dst).name.endswith(".ready.json"):
            raise OSError("Injected ready publication failure")
        return real_replace(src, dst)

    def mkdir(path, *args, **kwargs):
        if path.parent == cache / "entries":
            assert len(list(meta.glob("*.reserved"))) == 1
            raise OSError("Injected entry mkdir failure")
        return real_mkdir(path, *args, **kwargs)

    def copy(source, target, *args, **kwargs):
        assert len(list(meta.glob("*.reserved"))) == 1
        real_copy(source, target, *args, **kwargs)
        raise OSError("Injected copy failure")

    with monkeypatch.context() as fault:
        if phase in {"reserve", "ready"}:
            fault.setattr(ckpt_io.os, "replace", replace)
        elif phase == "mkdir":
            fault.setattr(Path, "mkdir", mkdir)
        else:
            fault.setattr(ckpt_io, "_copy_one_file", copy)
        with pytest.raises(ckpt_io.CkptStageError, match="Checkpoint staging failed"):
            _stage(source)

    assert not list((cache / "entries").glob("*"))
    assert not list(meta.iterdir())
    assert _stage(source).read_bytes() == source.read_bytes()
