import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from caf_vla import ckpt_io as io
from caf_vla import local_features as lf
from scripts import cluster


@pytest.fixture
def storage(tmp_path, monkeypatch):
    nas = (tmp_path / "nas").resolve()
    cache = (tmp_path / "cache").resolve()
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", "250")
    monkeypatch.setenv("CAF_WRIST_LOCAL_GIB", "164")
    monkeypatch.setenv("CAF_FAST_MMAP_PREFETCH", "2")
    monkeypatch.setattr(lf, "_local_disk", lambda fd: True)
    return nas, cache


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="Linux scratch")
@pytest.mark.parametrize("task,variant,gib", [
    ("Stack_D1", "motion_42", 35),
    ("rc24", "cmd_42", 162),
    ("rc24", "motion_42", 162),
])
def test_feature_budget(storage, monkeypatch, task, variant, gib):
    nas, cache = storage
    target = nas / task / variant / "wrist.npy"
    cmd = cluster.Command("train", "caf_vla.cache_builder", ("--pack_dir", str(nas)))
    env = {"CAF_LOCAL_FAST_TRAIN": "1"}
    monkeypatch.setattr(cluster, "read_json", lambda path: {"fit_episode_lengths": [gib * 2048]})
    threshold = ((80 + gib) << 30) + (8 << 20)
    monkeypatch.setattr(lf, "_available_bytes", lambda fd: threshold - 1)
    assert cluster._feature_scratch(cmd, target, env) is None
    monkeypatch.setattr(lf, "_available_bytes", lambda fd: threshold)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(cluster._feature_scratch, cmd, target, env) for _ in range(2)]
        admitted = [item for item in (f.result() for f in futures) if item is not None]
    assert len(admitted) == 1
    directory, resources = admitted[0]
    with resources:
        assert directory.parent == cache and directory.is_dir()
    assert not directory.exists()
    monkeypatch.setattr(lf, "_available_bytes", lambda fd: 320 << 30)
    with cluster._feature_scratch(cmd, target, env)[1]:
        assert sum(cluster._feature_reservations.values()) == threshold - (80 << 30)


@pytest.mark.parametrize("variant,gib", [("cmd_42", 162), ("motion_42", 162), ("other", 35)])
def test_adopt_already_allocated_wrist(storage, monkeypatch, variant, gib):
    nas, cache = storage
    source = nas / "rc24" / variant / "wrist.npy"
    local = cache / "feature-test" / source.name
    for path in (source, local):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"data")
    stat = Path.stat

    def large_stat(path, *args, **kwargs):
        result = stat(path, *args, **kwargs)
        if path.name == "wrist.npy":
            return SimpleNamespace(
                st_size=gib << 30, st_dev=result.st_dev, st_ino=result.st_ino, st_mode=result.st_mode,
                st_mtime_ns=result.st_mtime_ns, st_ctime_ns=result.st_ctime_ns, st_mtime=result.st_mtime)
        return result

    monkeypatch.setattr(Path, "stat", large_stat)
    monkeypatch.setattr(io.shutil, "disk_usage", lambda path: SimpleNamespace(free=80 << 30))
    monkeypatch.delenv("CAF_WRIST_LOCAL_GIB", raising=False)
    assert lf.adopt_feature_file(source, local, io._stat_sig(source))
    io._evict_lru_if_needed(cache, 0, active_key="other")
    hit = io.pin_prepared_wrist(source)
    assert hit.is_relative_to(cache) and hit.read_bytes() == b"data"
    assert io.unpin_ckpt_for_pid(hit)


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="Linux scratch")
def test_reclaim_cmd_before_motion_only_when_finished_and_unpinned(storage, monkeypatch):
    nas, cache = storage
    root = nas / "run"
    cmd = root / "features/rc24/cmd_42/wrist.npy"
    motion = cmd.parent.parent / "motion_42/wrist.npy"
    local = cache / "feature-from-previous-stage" / cmd.name
    for p in (cmd, local):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"abcd")
    monkeypatch.setattr(lf, "_WRIST_MIN", 1)
    monkeypatch.setattr(io.shutil, "disk_usage", lambda path: SimpleNamespace(free=300 << 30))
    monkeypatch.setattr(lf, "_available_bytes", lambda fd: 300 << 30)
    assert lf.adopt_feature_file(cmd, local, io._stat_sig(cmd))
    stored = io.pin_prepared_wrist(cmd)
    assert io.unpin_ckpt_for_pid(stored)
    build = cluster.Command("cache", "caf_vla.cache_builder",
                            ("--pack_dir", str(nas), "--out_h5", str(motion)))
    env = dict(os.environ, CAF_LOCAL_FAST_TRAIN="1")
    monkeypatch.setattr(cluster, "read_json", lambda p: {"fit_episode_lengths": [162 * 2048]})
    monkeypatch.setattr(lf, "cmd_wrist_finished", lambda p: False)
    assert cluster._feature_scratch(build, motion, env) is None
    assert stored.is_file()
    fast = cluster.Command("fast", "caf_vla.train_stage2_fast",
                           ("--preload_ram", "--deepstack_cache_h5", str(cmd)))
    pool = lf.WristPool()
    with pool.use(fast, env, root) as use_env:
        assert "CAF_PREPARED_WRIST" in use_env
        monkeypatch.setattr(lf, "cmd_wrist_finished", lambda p: p == root)
        with pool.use(build, env, root):
            assert cluster._feature_scratch(build, motion, env) is None
        assert stored.is_file()
    with pool.use(build, env, root):
        with cluster._feature_scratch(build, motion, env)[1]:
            assert not stored.exists()
    assert cmd.read_bytes() == b"abcd"
    pool.close()


def test_recent_disposable_entries_go_before_large_wrist(storage, monkeypatch):
    _, cache = storage
    for name in ("entries", "meta", ".locks"):
        (cache / name).mkdir(parents=True)
    wrist = cache / "entries" / ("wrist.npy_" + "a" * 20)
    other = cache / "entries" / ("wrist.npy_" + "b" * 20)
    wrist.mkdir()
    other.mkdir()
    os.utime(wrist, (10, 10))
    sizes = {wrist: 162 << 30, other: 35 << 30}
    monkeypatch.setattr(io, "_dir_size_bytes", lambda d: sizes[d] if d.exists() else 0)
    monkeypatch.setattr(io.shutil, "disk_usage", lambda _: SimpleNamespace(free=300 << 30))
    io._evict_lru_if_needed(cache, 60 << 30, active_key="incoming")
    assert wrist.is_dir() and not other.exists()
