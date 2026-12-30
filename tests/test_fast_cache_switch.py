import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading

import numpy as np
import pytest

from caf_vla import ckpt_io as io
from caf_vla import local_features as lf
from scripts import cluster


@pytest.fixture
def paths(tmp_path, monkeypatch):
    src = tmp_path / "nas"
    src.mkdir()
    cache = tmp_path / "local"
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(src))
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", "1")
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto")
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "0")
    monkeypatch.setenv("CAF_WRIST_LOCAL_GIB", "164")
    monkeypatch.setattr(io, "resolve_nastk_bin", lambda: None)
    monkeypatch.setattr(io.shutil, "disk_usage", lambda path: SimpleNamespace(free=415 << 30))
    monkeypatch.setattr(lf, "_local_disk", lambda fd: True)
    monkeypatch.setattr(lf, "_available_bytes", lambda fd: 415 << 30)
    return src, cache


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="Linux scratch")
@pytest.mark.parametrize("file", ["wrist.npy", "anchor.h5"])
@pytest.mark.parametrize("method", ["nastk", "buffered", "failed", "interrupted", "adopt_failure"])
def test_local_feature_publish_and_reuse(paths, monkeypatch, file, method):
    src, root = paths
    out = src / "features" / "Stack_D1" / "motion_42" / file
    pack = src / "packs" / "Stack_D1"
    pack.mkdir(parents=True)
    (pack / "manifest.json").write_text(json.dumps({"fit_episode_lengths": [23]}))
    suffix = ".json" if file == "wrist.npy" else ".c1.json"
    cmd = cluster.Command("train", "caf_vla.cache_builder", (
        "--mode", "deepstack" if file == "wrist.npy" else "anchor_c1",
        "--pack_dir", str(pack), "--out_h5", str(out)))
    stop = threading.Event()
    lease = SimpleNamespace(attempt_id="aa12", check=lambda: None)
    monkeypatch.setattr(cluster, "current_cancel_file", lambda: None)
    monkeypatch.setattr(cluster, "_publication_fence", lambda *args: contextlib.nullcontext())
    calls = []

    def build(cmd, env, log, event):
        dest = Path(cmd.args[cmd.args.index("--out_h5") + 1])
        assert dest.parent.parent == root and dest.name == file
        assert Path(env["CAF_FEATURE_ORIGIN"]).parent == out.parent
        dest.write_bytes(b"new bytes")
        dest.with_suffix(suffix).write_bytes(b"{}")
        if method == "failed":
            raise RuntimeError("failed build")
        if method == "interrupted":
            event.set()

    def copy(args, timeout, event):
        assert args[0:2] == ["nastk", "cp"] and args[3].endswith(os.sep)
        origin, folder = Path(args[2]), Path(args[3])
        assert origin.parent.parent == root and folder.is_relative_to(src)
        calls.append(origin)
        if method == "buffered":
            return 2
        (folder / origin.name).write_bytes(origin.read_bytes())
        return 0

    def fail(*args):
        raise OSError("optional failure")

    monkeypatch.setattr(io, "_run_nastk_copy", copy)
    monkeypatch.setattr(io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(cluster, "run_streaming", build)
    if method == "adopt_failure":
        monkeypatch.setattr(lf, "adopt_feature_file", fail)
    out.parent.mkdir(parents=True)
    out.write_bytes(b"old")
    out.with_suffix(suffix).write_bytes(b"old meta")
    failure = method in ("interrupted", "failed")
    with (pytest.raises((RuntimeError, InterruptedError)) if failure else contextlib.nullcontext()):
        cluster._run_attempt(cmd, dict(os.environ), src / "log", stop, lease)
    assert not list(root.glob("feature-*"))
    assert sorted(out.parent.iterdir()) == sorted([out, out.with_suffix(suffix)])
    assert out.read_bytes() == (b"old" if failure else b"new bytes")
    assert out.with_suffix(suffix).read_bytes() == (b"old meta" if failure else b"{}")
    if not failure:
        assert len(calls) == 1
        local = Path(io.prepared_fast_input(out))
        if method == "adopt_failure":
            assert local == out
        else:
            assert local.is_relative_to(root) and local.read_bytes() == out.read_bytes()
            out.write_bytes(b"changed")
            assert io.prepared_fast_input(out) == out


def test_adoption_does_not_bind_changed_source(paths):
    src, root = paths
    out = src / "anchor.h5"
    out.write_bytes(b"old")
    previous = io._stat_sig(out)
    working = root / "feature-example" / out.name
    working.parent.mkdir(parents=True)
    working.write_bytes(b"old")
    out.write_bytes(b"other bytes")
    assert not lf.adopt_feature_file(out, working, previous)
    assert io.prepared_fast_input(out) == out and working.read_bytes() == b"old"


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="Linux shared file")
@pytest.mark.parametrize("warm", [False, True])
def test_cmd_then_motion_use_one_slot_with_overlapping_readers(paths, monkeypatch, warm):
    src, root = paths
    pool = lf.WristPool()
    monkeypatch.setattr(lf, "_WRIST_MIN", 1)
    files = []
    for number, name in enumerate(("cmd_42", "motion_42")):
        p = src / "features" / "rc24" / name / "wrist.npy"
        p.parent.mkdir(parents=True)
        np.save(p, np.full((6, 2, 8), number, np.uint16))
        files.append(p)
    cmd, motion = files
    if warm:
        local = io.stage_ckpt_for_load(cmd)
        assert io.unpin_ckpt_for_pid(local)
    allocations = []

    def reserve(size, headroom):
        assert all(f.closed for f in allocations)
        f = tempfile.TemporaryFile(dir=src.parent)
        f.truncate(size)
        allocations.append(f)
        return f

    monkeypatch.setattr(lf, "_reserve_local_features", reserve)
    env = dict(os.environ)
    def use(p):
        req = SimpleNamespace(module="caf_vla.train_stage2_fast",
                              args=("--preload_ram", "--deepstack_cache_h5", str(p)))
        return pool.use(req, env, src)
    if warm:
        with use(motion) as skipped:
            assert skipped is env
    with use(cmd) as first:
        key = "CAF_PREPARED_WRIST" if warm else lf._WRIST_ENV
        assert key in first
        with use(cmd) as other:
            assert other[key] == first[key]
            with use(motion) as cold:
                assert cold is env
        if warm:
            assert local.is_file()
    control = src / "cluster_queue" / "kitchen_train"
    control.mkdir(parents=True)
    for job in ("cmd_fresh", "cmd_stale_trained"):
        (control / f"{job}.done").write_text(json.dumps({"outputs": {cmd.relative_to(src).as_posix(): cmd.stat().st_size}}))
    with use(motion) as second:
        assert lf._WRIST_ENV in second
        assert json.loads(second[lf._WRIST_ENV])[-1] == lf._source_id(motion)
        if warm:
            assert not local.exists()
    pool.close()
    assert all(f.closed for f in allocations)
    assert all(p.is_file() for p in files)


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="Linux scratch")
def test_cold_mg_inputs_staged_once_across_variants(paths, monkeypatch):
    src, root = paths
    files = [src / "anchor.h5", src / "fit_256.hdf5", src / "wrist.npy"]
    for n, path in enumerate(files):
        path.write_bytes(bytes([n]) * 64)
    calls = []

    def copy(args, timeout, stop):
        origin, folder = Path(args[2]), Path(args[3])
        assert args[3].endswith(os.sep)
        (folder / origin.name).write_bytes(origin.read_bytes())
        calls.append(origin)
        return 0

    monkeypatch.setattr(io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(io, "_run_nastk_copy", copy)
    cmd = cluster.Command("train", "caf_vla.train_stage2_fast", (
        "--pack_dir", str(src), "--anchor_cache_h5", str(files[0]), "--deepstack_cache_h5", str(files[2])))
    with io.launch_checkpoint_pin():
        seen = set()
        for _ in range(14):
            lf.stage_group_inputs(cmd, src, seen, threading.Event())
        assert calls == files
        assert len(list((root / "meta").glob("*.pid.launch.*"))) == 3
    assert not list((root / "meta").glob("*.pid.launch.*"))
    with io.launch_checkpoint_pin():
        lf.stage_group_inputs(cmd, src, set(), threading.Event())
    assert calls == files
    assert all(io.prepared_fast_input(p).read_bytes() == p.read_bytes() for p in files)


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="Linux scratch")
def test_cold_mg_transfer_failure_never_starts_another_mount_copy(paths, monkeypatch):
    src, root = paths
    path = src / "anchor.h5"
    path.write_bytes(b"live")
    cmd = cluster.Command("train", "caf_vla.train_stage2_fast", ("--anchor_cache_h5", str(path)))
    calls = []

    def stall(args, timeout, event):
        calls.append(timeout)
        return 2

    monkeypatch.delenv("CAF_NASTK_TIMEOUT_S", raising=False)
    monkeypatch.setattr(io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(io, "_run_nastk_copy", stall)
    seen = set()
    for _ in range(4):
        lf.stage_group_inputs(cmd, src, seen, threading.Event())
    assert calls == [45]
    assert io.prepared_fast_input(path) == path and path.read_bytes() == b"live"
    assert not list(root.glob("feature-*"))
