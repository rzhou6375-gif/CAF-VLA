import io
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import cluster


@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("fresh", [True, False])
def test_peer_failure_drains_active_work_and_stops_dispatch(tmp_path, monkeypatch, mixed, fresh):
    monkeypatch.setenv("CAF_FRESH_INPUTS", str(int(fresh)))
    queue = cluster.Queue(tmp_path, ["0", "1"], {})
    queue.run_uuid = "generation"
    product = tmp_path / "good.json"
    entered = threading.Event()
    monkeypatch.setattr(cluster, "slot_env", lambda *a: {})

    def run_child(cmd, env, log, interrupt):
        assert "CAF_CANCEL_FILE" not in env
        assert not cluster.current_stop_event().is_set()
        entered.set()
        assert queue.stop.wait(5)
        assert not cluster.current_stop_event().is_set()
        with cluster.job_fence():
            Path(cmd.args[-1]).write_text('{"ok":true}')

    def good(run):
        run(cluster.Command("train", "synthetic", ("--out_json", str(product))))
        return [product]

    def bad(run):
        assert entered.wait(5)
        raise ValueError("original worker failure")

    def later(run):
        pytest.fail("dispatched new work after failure")

    work = dict(good=good, bad=bad, later=later)
    monkeypatch.setattr(cluster, "run_streaming", run_child)
    with pytest.raises(ValueError, match="original worker failure"):
        if mixed:
            queue.run_mixed([cluster.MixedJob("train", k, v) for k, v in work.items()])
        else:
            queue.run("train", work)
    assert queue.stop.is_set() and not queue.interrupt.is_set()
    assert product.read_text() == '{"ok":true}'
    assert cluster.verify_job_outputs(queue.control / "train/good.done")
    assert not (queue.control / "train/bad.done").exists()
    assert not (queue.control / "train/later.done").exists()


def test_remote_generation_cancel_preserves_checkpoint_and_done(tmp_path, monkeypatch):
    q = cluster.Queue(tmp_path, ["0"], {})
    peer = cluster.Queue(tmp_path, ["1"], {})
    q.run_uuid = peer.run_uuid = "generation"
    monkeypatch.setattr(cluster, "slot_env", lambda *a: {})
    checkpoint = tmp_path / "weights.pt"

    def trainer(cmd, env, log, interrupt):
        peer.cancel()
        q.stop.set()
        assert not cluster.current_stop_event().is_set()
        assert cluster.current_cancel_file() is None
        assert "CAF_CANCEL_FILE" not in env
        with cluster.job_fence():
            checkpoint.write_bytes(b"weights")

    def action(run):
        run(cluster.Command("train", "caf_vla.train_stage1_slow", ()))
        return [checkpoint]

    monkeypatch.setattr(cluster, "run_streaming", trainer)
    with pytest.raises(InterruptedError):
        q.run("slow_8", dict(active=action))
    assert cluster.verify_job_outputs(q.control / "slow_8/active.done")


def test_fresh_claim_has_no_renewal_or_time_based_reassignment(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_FRESH_INPUTS", "1")
    q = cluster.Queue(tmp_path, ["0"], {})
    lock = q.control / "slow_8/motion.lock"
    with q._claim_job(lock) as (owner, error):
        assert error is None and owner
        os.utime(lock, (1, 1))
        with q._claim_job(lock) as (second, err):
            assert not second and err is None
        owner.check()
    assert not lock.exists()


def test_renewal_errors_beyond_old_limit_do_not_cancel(tmp_path, monkeypatch):
    lock = tmp_path / "worker.claim"
    lost = threading.Event()
    recovered = threading.Event()
    original = os.utime
    attempts = []

    def flaky(path, *a, **kw):
        if path == lock:
            attempts.append(1)
            if len(attempts) <= 12:
                raise OSError("temporary renewal failure")
            recovered.set()
        return original(path, *a, **kw)

    monkeypatch.setattr(os, "utime", flaky)
    with cluster.claim(lock, interval=0.01, on_lost=lost.set) as lease:
        assert recovered.wait(5)
        assert not lost.is_set()
        lease.check()


def test_replaced_attempt_cannot_publish_under_new_owners_name(tmp_path, monkeypatch):
    q = cluster.Queue(tmp_path, ["0"], {})
    monkeypatch.setattr(cluster, "slot_env", lambda *a: {})
    target = tmp_path / "result.json"
    target.write_text("new-owner")

    def replace_owner(cmd, env, log, interrupt):
        lease = cluster.Lease.from_identity(env["CAF_JOB_LEASE"])
        lease.path.write_text("replacement")
        Path(cmd.args[-1]).write_text("old-owner")
        assert not cluster.current_stop_event().is_set()

    def action(run):
        run(cluster.Command("train", "synthetic", ("--out_json", str(target))))
        return [target]

    monkeypatch.setattr(cluster, "run_streaming", replace_owner)
    with pytest.raises(cluster.LeaseLost):
        q.run("stage", {"one": action})
    assert target.read_text() == "new-owner"
    assert not (q.control / "stage/one.done").exists()


def test_real_child_finishes_after_scheduler_cancel(tmp_path, monkeypatch):
    stop = threading.Event()
    success = tmp_path / "finished"
    cmd = SimpleNamespace(venv="train", module="test", args=(),
        argv=lambda env: [sys.executable, "-B", "-c",
            "import time,pathlib,sys;print('ready',flush=True);time.sleep(.2);pathlib.Path(sys.argv[1]).write_text('done')", str(success)])
    monkeypatch.setattr(cluster, "check_cli", lambda *a: None)
    real = cluster.subprocess.Popen

    def launch(*a, **kw):
        child = real(*a, **kw)
        stop.set()
        return child

    monkeypatch.setattr(cluster.subprocess, "Popen", launch)
    cluster.run_streaming(cmd, dict(os.environ), tmp_path / "run.log", stop)
    assert success.read_text() == "done"
    assert (tmp_path / "run.log").read_text().strip() == "ready"


@pytest.mark.parametrize("ignore_signal", [True, False])
def test_external_signal_still_reaches_child(tmp_path, monkeypatch, ignore_signal):
    q = cluster.Queue(tmp_path, ["0"], {})
    proc = Mock(pid=123, stdout=io.StringIO(""))
    if ignore_signal:
        proc.wait.side_effect = [cluster.subprocess.TimeoutExpired("child", 15), -15]
    else:
        proc.wait.return_value = -15
    proc.poll.side_effect = lambda: q.request_interrupt()
    kill = Mock()
    monkeypatch.setattr(cluster, "check_cli", lambda *a: None)
    monkeypatch.setattr(cluster.subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setattr(cluster.os, "killpg", kill, raising=False)
    scope = cluster._job_stop_event.set(q.interrupt)
    try:
        with pytest.raises(RuntimeError, match="exited with code -15"):
            cluster.run_streaming(cluster.Command("train", "child", ()), {}, tmp_path / "log", q.interrupt)
    finally:
        cluster._job_stop_event.reset(scope)
    if os.name == "nt":
        proc.terminate.assert_called_once()
        assert proc.kill.call_count == int(ignore_signal)
    else:
        assert kill.call_count == 1 + int(ignore_signal)

def test_cancel_during_input_preparation_prevents_launch(tmp_path, monkeypatch):
    q = cluster.Queue(tmp_path, ["0"], {})
    launch = Mock(side_effect=AssertionError("launched after dispatch stop"))
    monkeypatch.setattr(cluster, "slot_env", lambda *a: {})
    monkeypatch.setattr(cluster, "check_cli", lambda *a: None)
    monkeypatch.setattr(cluster.subprocess, "Popen", launch)

    def work(run):
        q.stop.set()
        run(cluster.Command("train", "synthetic", ()))

    with pytest.raises(InterruptedError):
        q.run("stage", {"one": work})
    launch.assert_not_called()


def test_slow_log_writer_cannot_block_child_pipe(tmp_path, monkeypatch):
    blocked = threading.Event()
    release = threading.Event()
    artifact = tmp_path / "complete"
    cmd = SimpleNamespace(venv="train", module="fake", args=(), argv=lambda env: [
        sys.executable, "-B", "-c",
        "import sys,pathlib;print('go',flush=True);print(('a'*4096+chr(10))*2048,flush=True);pathlib.Path(sys.argv[1]).touch()", str(artifact)])
    monkeypatch.setattr(cluster, "check_cli", lambda *a: None)
    original = Path.open
    log = tmp_path / "output.log"

    def hang(path, *a, **kw):
        if path == log:
            blocked.set()
            release.wait(15)
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, "open", hang)
    from concurrent.futures import ThreadPoolExecutor
    import time
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(cluster.run_streaming, cmd, dict(os.environ), log, threading.Event())
        try:
            assert blocked.wait(5)
            until = time.monotonic() + 6
            while not artifact.exists() and time.monotonic() < until:
                time.sleep(.02)
            assert artifact.exists()
        finally:
            release.set()
        result.result(timeout=10)
    assert "Dropped " in log.read_text()
