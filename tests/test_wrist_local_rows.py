import os
from pathlib import Path
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from caf_vla import ckpt_io, local_features as lf


pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux scratch files")


def request(path, limit="88"):
    command = SimpleNamespace(
        module="caf_vla.train_stage2_fast",
        args=("--preload_ram", "--deepstack_cache_h5", str(path)),
    )
    env = dict(os.environ, CAF_WRIST_LOCAL_GIB=limit, CAF_LOCAL_FAST_TRAIN="1")
    return command, env


def setup_rows(tmp_path, monkeypatch):
    path = tmp_path / "rc24" / "motion_42" / "wrist.npy"
    path.parent.mkdir(parents=True)
    np.save(path, np.arange(96, dtype=np.uint16).reshape(6, 2, 8))
    monkeypatch.setattr(lf, "_WRIST_MIN", 1)
    monkeypatch.setattr(ckpt_io, "is_nas_path", lambda p: True)
    return path, lf.WristPool()


def test_share_real_anonymous_backing_across_processes(tmp_path, monkeypatch):
    path, pool = setup_rows(tmp_path, monkeypatch)
    calls = []

    def reserve(size, headroom):
        calls.append((size, headroom))
        f = tempfile.TemporaryFile(dir=tmp_path)
        os.posix_fallocate(f.fileno(), 0, size)
        return f

    monkeypatch.setattr(lf, "_reserve_local_features", reserve)
    cmd, env = request(path)
    with ThreadPoolExecutor(8) as threads:
        payloads = list(threads.map(lambda _: pool.for_command(cmd, env, tmp_path), range(12)))
    assert calls == [(path.stat().st_size + (4 << 20), 80 << 30)]
    assert len({item[lf._WRIST_ENV] for item in payloads}) == 1
    code = """
import sys
import numpy as np
from caf_vla.local_features import mapped_wrist
arr, cache = mapped_wrist(sys.argv[1])
if sys.argv[2] == 'stale':
    assert cache is None
else:
    assert cache is not None
    got = np.empty((2, 8), dtype=np.uint16)
    for i in (4, 2, 4, 1):
        cache.read(arr, i, got)
        np.testing.assert_array_equal(got, arr[i])
    assert cache.hits == int(sys.argv[2])
    cache.close()
"""

    def run(check):
        subprocess.run([sys.executable, "-B", "-c", code, str(path), check],
                       cwd=Path(__file__).resolve().parents[1], env=payloads[0], timeout=40, check=True)

    run("1")
    run("4")
    other = tmp_path / "other.npy"
    np.save(other, np.zeros((6, 2, 8), np.uint16))
    other.replace(path)
    run("stale")
    pool.close()
    assert pool._backing.closed


@pytest.mark.parametrize("case", ["disabled", "cmd", "no_wrist", "mg", "local", "small", "space", "off", "no_prefetch"])
def test_ignore_other_inputs_or_unavailable_scratch(tmp_path, monkeypatch, case):
    path, pool = setup_rows(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(lf, "_reserve_local_features", lambda *a, **kw: calls.append(1))
    if case == "cmd":
        path = path.parent.parent / "cmd_42" / "wrist.npy"
    if case == "mg":
        path = tmp_path / "mg" / "motion_42" / "wrist.npy"
    if case == "local":
        monkeypatch.setattr(ckpt_io, "is_nas_path", lambda p: False)
    if case == "small":
        monkeypatch.setattr(lf, "_WRIST_MIN", 8 << 30)
    cmd, env = request(path, "0" if case == "disabled" else "88")
    if case == "no_wrist":
        cmd.args += ("--no_wrist_vis",)
    if case == "no_prefetch":
        env["CAF_FAST_MMAP_PREFETCH"] = "0"
    if case == "off":
        env["CAF_LOCAL_FAST_TRAIN"] = "0"
    assert all(pool.for_command(cmd, env, tmp_path) is env for _ in range(3))
    assert len(calls) == int(case == "space")
    pool.close()


@pytest.mark.parametrize("fault", ["none", "pread", "pwrite", "short"])
def test_budget_limited_rows_are_exact_and_local_failure_keeps_source(tmp_path, monkeypatch, fault):
    arr = np.arange(320, dtype=np.uint16).reshape(10, 2, 16)
    target = np.empty_like(arr[0])

    def fail(*args):
        raise OSError("scratch offline")

    with tempfile.TemporaryFile(dir=tmp_path) as f:
        f.truncate((target.nbytes + 1) * 4)
        rows = lf.WristRows(f, len(arr), target.nbytes)
        if fault in ("pread", "pwrite"):
            monkeypatch.setattr(lf.os, fault, fail)
        if fault == "short":
            monkeypatch.setattr(lf.os, "pwrite", lambda fd, buf, pos: 2)
        for i in list(range(10)) * 2:
            rows.read(arr, i, target)
            np.testing.assert_array_equal(arr[i], target)
        assert rows.hits == (4 if fault == "none" else 0)
        assert rows.hits + rows.misses == 20


def test_racing_immutable_readers(tmp_path):
    source = np.random.default_rng(42).integers(0, 65536, (8, 16, 128), dtype=np.uint16)
    with tempfile.TemporaryFile(dir=tmp_path) as f:
        f.truncate(source.nbytes + len(source))

        def gather(seed):
            reader = lf.WristRows(f, len(source), source[0].nbytes)
            out = np.empty_like(source[0])
            for idx in np.random.default_rng(seed).integers(0, 8, size=64):
                reader.read(source, idx, out)
                np.testing.assert_array_equal(source[idx], out)
            return reader.hits

        with ThreadPoolExecutor(8) as threads:
            assert min(threads.map(gather, range(12))) >= 56
