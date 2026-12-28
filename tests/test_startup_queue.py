import hashlib
import io
import os
import threading
from unittest.mock import Mock

import pytest

from scripts import cluster, download_assets


@pytest.mark.parametrize("disable,override,expect_kill", [
    (None, None, True), ("0", None, True), ("1", None, False),
    ("1", "25", True), ("0", "0", False), ("1", "7200", False),
])
def test_real_supervisor_silent_child_and_explicit_policy(tmp_path, monkeypatch, disable, override, expect_kill):
    for name, value in [("ACTIONSKETCH_DISABLE_STALL_KILL", disable), ("CAF_SUBPROC_STALL_S", override)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    process = Mock(pid=111, stdout=io.StringIO(""))
    process.poll.side_effect = [None, None, 0]
    process.wait.return_value = 0
    kill = Mock()
    monkeypatch.setattr(cluster, "check_cli", Mock())
    monkeypatch.setattr(cluster.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(cluster.os, "killpg", kill, raising=False)
    monkeypatch.setattr(cluster, "time", Mock(monotonic=Mock(side_effect=[0.0, 4000.0, 4000.0])))
    cmd = cluster.Command("train", "fake", ())
    if expect_kill:
        with pytest.raises(TimeoutError, match="stalled"):
            cluster.run_streaming(cmd, {}, tmp_path / "silent.log", threading.Event())
        kill.assert_called_once_with(process.pid, cluster.signal.SIGTERM)
    else:
        cluster.run_streaming(cmd, {}, tmp_path / "silent.log", threading.Event())
        kill.assert_not_called()


@pytest.mark.parametrize("jobs,width,expected", [(0, 1, []), (1, 1, [1]), (2, 4, [2]), (5, 4, [2])])
def test_workers_limited_by_runnable_work(tmp_path, monkeypatch, jobs, width, expected):
    queue = cluster.Queue(tmp_path, list(map(str, range(8))), {})
    real_pool = cluster.ThreadPoolExecutor
    sizes = []

    def pool(n):
        sizes.append(n)
        return real_pool(n)

    def env(ids, slot, _):
        assert len(ids) == width and slot % width == 0
        return {}

    monkeypatch.setattr(cluster, "ThreadPoolExecutor", pool)
    monkeypatch.setattr(cluster, "slot_env", env)
    product = tmp_path / "product.json"
    product.write_text("{}")
    after = []
    queue.run("stage", {str(i): lambda run: [product] for i in range(jobs)}, width, after=after.append)
    assert sizes == expected
    assert sorted(after) == list(map(str, range(jobs)))
    assert (queue.control / "stage").is_dir()
    with pytest.raises(ValueError, match="does not fit"):
        queue.run("invalid", {}, width=3)


@pytest.mark.parametrize("outcome", ["success", "cancel", "read_error", "nonzero"])
def test_reader_completion_and_group_cleanup(tmp_path, monkeypatch, outcome):
    stop = threading.Event()
    waits = []
    monkeypatch.setattr(stop, "wait", lambda t: waits.append(t) or stop.is_set())
    release = threading.Event()
    started = threading.Event()
    process = Mock(pid=100, stdout=io.StringIO("ok\n"))
    process.wait.return_value = 9 if outcome == "nonzero" else 0
    kill = Mock()

    def output():
        assert started.wait(4)
        if outcome == "cancel":
            stop.set()
        if outcome == "read_error":
            raise OSError("broken stdout")
        yield "ok\n"
        release.set()

    def poll():
        if not started.is_set():
            started.set()
            return None
        if outcome in ("cancel", "read_error"):
            return None
        return process.wait.return_value if release.is_set() else None

    process.stdout = output()
    process.poll.side_effect = poll
    monkeypatch.setattr(cluster, "check_cli", Mock())
    monkeypatch.setattr(cluster.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(cluster.os, "killpg", kill, raising=False)
    cmd = cluster.Command("train", "fake", ())
    if outcome == "success":
        cluster.run_streaming(cmd, {}, tmp_path / "test.log", stop)
        assert (tmp_path / "test.log").read_text() == "ok\n"
    else:
        with pytest.raises(OSError if outcome == "read_error" else RuntimeError):
            cluster.run_streaming(cmd, {}, tmp_path / "test.log", stop)
    assert kill.call_count == int(outcome in ("cancel", "read_error"))
    assert not any(w >= 1 for w in waits)


def test_bounded_model_and_weight_reads_preserve_receipts(tmp_path, monkeypatch):
    data = tmp_path
    vlact = data / download_assets.VLACT
    vlact.parent.mkdir(parents=True)
    vlact.write_bytes(b"a")
    resnet = data / download_assets.RESNET
    resnet.write_bytes(b"b")
    qwen = data / download_assets.QWEN
    qwen.mkdir()
    (qwen / "config.json").write_text("{}")
    shard = qwen / "model.safetensors"
    shard.write_bytes(b"x")
    barrier = threading.Barrier(2, timeout=5)
    real_hash = download_assets.sha256_file

    def overlap(path):
        if path in (vlact, shard):
            barrier.wait()
        return real_hash(path)

    monkeypatch.setattr(download_assets, "sha256_file", overlap)
    result = download_assets.build_assets_provenance(data, data, skip_raw=True, allow_missing_receipt=True)
    assert result["vlact_sha256"] == hashlib.sha256(b"a").hexdigest()
    assert result["resnet_sha256"] == hashlib.sha256(b"b").hexdigest()
    monkeypatch.setattr(download_assets, "sha256_file", real_hash)
    assert result == download_assets.build_assets_provenance(data, data, skip_raw=True, allow_missing_receipt=True)
    with pytest.raises(FileNotFoundError, match="receipt"):
        download_assets.build_assets_provenance(data, data, skip_raw=True)


@pytest.mark.parametrize("warm", [False, True])
def test_replaced_asset_is_never_cached(tmp_path, monkeypatch, warm):
    monkeypatch.setattr(download_assets, "_SHA256_MEMO_MIN_BYTES", 1)
    monkeypatch.setattr(download_assets, "_SHA256_CACHE", {})
    path = tmp_path / "weights"
    path.write_bytes(b"ab")
    if warm:
        download_assets.sha256_file(path)
    prior = download_assets._SHA256_CACHE.copy()
    real_fstat = os.fstat
    calls = []

    def changed(fd):
        st = real_fstat(fd)
        calls.append(fd)
        if len(calls) == 2:
            return Mock(st_dev=st.st_dev, st_ino=st.st_ino + 1, st_size=st.st_size,
                        st_mtime_ns=st.st_mtime_ns, st_ctime_ns=st.st_ctime_ns)
        return st

    monkeypatch.setattr(download_assets.os, "fstat", changed)
    with pytest.raises(OSError, match="changed during"):
        download_assets.sha256_file(path)
    assert download_assets._SHA256_CACHE == prior
    assert download_assets.sha256_file(path) == hashlib.sha256(b"ab").hexdigest()


def test_asset_distinct_handle_ctime_and_same_size_rewrite(tmp_path, monkeypatch):
    monkeypatch.setattr(download_assets, "_SHA256_MEMO_MIN_BYTES", 1)
    monkeypatch.setattr(download_assets, "_SHA256_CACHE", {})
    path = tmp_path / "weights"
    path.write_bytes(b"before")
    st = path.stat()
    ctime = [st.st_ctime_ns + 7]
    real_fstat = os.fstat

    def handle_stat(fd):
        actual = real_fstat(fd)
        return Mock(st_dev=actual.st_dev, st_ino=actual.st_ino, st_size=actual.st_size,
                    st_mtime_ns=actual.st_mtime_ns, st_ctime_ns=ctime[0])

    monkeypatch.setattr(download_assets.os, "fstat", handle_stat)
    assert download_assets.sha256_file(path) == hashlib.sha256(b"before").hexdigest()
    path.write_bytes(b"after!")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    ctime[0] += 1
    assert download_assets.sha256_file(path) == hashlib.sha256(b"after!").hexdigest()
