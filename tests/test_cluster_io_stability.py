import contextlib
import errno
import io
import os
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import cluster


def nas_error():
    return OSError(errno.EIO, "synthetic NAS error")


@pytest.mark.parametrize("fault_at", ["log-open", "lease-exit"])
def test_mixed_queue_recovers_without_restarting_child(tmp_path, monkeypatch, fault_at):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "test"
    marker = queue.control / "stage" / "job.done"
    product = tmp_path / "result.json"
    product.write_text("{}", encoding="utf-8")
    command = cluster.Command("train", "synthetic", ())
    process = Mock(stdout=io.StringIO("synthetic output\n"))
    process.poll.return_value = 0
    process.wait.return_value = 0
    popen = Mock(return_value=process)
    kill = Mock(side_effect=AssertionError("an active child must be left alone"))
    monkeypatch.setattr(cluster, "check_cli", Mock())
    monkeypatch.setattr(cluster, "slot_env", Mock(return_value={}))
    monkeypatch.setattr(cluster.subprocess, "Popen", popen)
    monkeypatch.setattr(cluster.os, "killpg", kill, raising=False)
    opens = Path.open
    checks = cluster.Lease.check
    injected = []

    def open_log(path, *args, **kwargs):
        if fault_at == "log-open" and path.name == "job.log" and not injected:
            injected.append(fault_at)
            raise nas_error()
        return opens(path, *args, **kwargs)

    def check_lease(lease):
        if fault_at == "lease-exit" and lease.path.name == "job.lock" and marker.is_file() and not injected:
            injected.append(fault_at)
            raise nas_error()
        checks(lease)

    monkeypatch.setattr(Path, "open", open_log)
    monkeypatch.setattr(cluster.Lease, "check", check_lease)

    def action(run):
        run(command)
        return [product]

    queue.run_mixed([cluster.MixedJob("stage", "job", action)])
    assert injected == [fault_at]
    assert marker.is_file()
    assert (tmp_path / "logs" / "stage" / "job.log").read_text(encoding="utf-8") == "synthetic output\n"
    assert not queue.stop.is_set()
    assert not (queue.control / "cancel_test.json").exists()
    popen.assert_called_once()
    kill.assert_not_called()


def test_inner_claim_recovers_before_running_body(tmp_path, monkeypatch):
    lock = tmp_path / "inner.lock"
    create = cluster._create_lease
    called = []

    def create_with_fault(path, stale_after, token):
        called.append(token)
        if len(called) == 1:
            raise nas_error()
        return create(path, stale_after, token)

    monkeypatch.setattr(cluster, "_create_lease", create_with_fault)
    with cluster.claim(lock, acquire_stop=threading.Event()) as lease:
        assert lease and lock.read_text(encoding="ascii") == lease.attempt_id
    assert called == [lease.attempt_id] * 2
    assert not lock.exists()


def test_claim_retries_identity_read_without_repeating_exclusive_open(tmp_path, monkeypatch):
    lock = tmp_path / "job.lock"
    open_file = os.open
    stat_file = Path.stat
    exclusive_opens = []
    injected = []

    def create(path, flags, *args):
        if path == lock and flags & os.O_EXCL:
            exclusive_opens.append(path)
        return open_file(path, flags, *args)

    def stat(path, *args, **kwargs):
        if path == lock and exclusive_opens and not injected:
            injected.append(path)
            raise nas_error()
        return stat_file(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", create)
    monkeypatch.setattr(Path, "stat", stat)
    with cluster.claim(lock, acquire_stop=threading.Event()) as lease:
        assert lease.path == lock
    assert exclusive_opens == injected == [lock]
    assert not lock.exists()


@pytest.mark.parametrize("owner", ["other-attempt", ""])
def test_claim_leaves_existing_lock_intact_after_exclusive_open_error(tmp_path, monkeypatch, owner):
    lock = tmp_path / "job.lock"
    open_file = os.open
    exclusive_opens = []

    def ambiguous_open(path, flags, *args):
        if path == lock and flags & os.O_EXCL:
            exclusive_opens.append(path)
            lock.write_text(owner, encoding="ascii")
            raise nas_error()
        return open_file(path, flags, *args)

    monkeypatch.setattr(os, "open", ambiguous_open)
    if owner:
        with cluster.claim(lock, acquire_stop=threading.Event()) as acquired:
            assert acquired is False
    else:
        with pytest.raises(RuntimeError, match="Uncertain lease creation"):
            with cluster.claim(lock, acquire_stop=threading.Event()):
                pytest.fail("ambiguous ownership cannot enter the claimed body")
    assert exclusive_opens == [lock]
    assert lock.read_text(encoding="ascii") == owner


def test_claim_exit_reports_actual_ownership_loss(tmp_path):
    lock = tmp_path / "job.lock"
    with pytest.raises(cluster.LeaseLost):
        with cluster.claim(lock):
            lock.write_text("new-owner", encoding="ascii")
    assert lock.read_text(encoding="ascii") == "new-owner"


def test_serial_claim_eio_budget_survives_completion_checks(tmp_path, monkeypatch):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "test"
    claim = Mock(side_effect=nas_error())
    action = Mock(side_effect=AssertionError("cannot launch without the lease"))
    monkeypatch.setattr(cluster, "_create_lease", claim)
    monkeypatch.setattr(queue.stop, "wait", Mock(return_value=False))
    with pytest.raises(OSError, match="synthetic NAS error"):
        queue.run("assets", {"job": action})
    assert claim.call_count == 20
    action.assert_not_called()
    assert queue.stop.is_set()


def test_done_staging_retries_without_post_replace_unlink(tmp_path, monkeypatch):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "test"
    monkeypatch.setattr(cluster, "slot_env", Mock(return_value={}))
    product = tmp_path / "product.json"
    product.write_text("{}", encoding="utf-8")
    folder = queue.control / "stage"
    marker = folder / "job.done"
    write = Path.write_text
    unlink = Path.unlink
    attempts = []

    def flaky_write(path, *args, **kwargs):
        if path.parent == folder and path.suffix == ".tmp":
            attempts.append(path)
            if len(attempts) == 1:
                raise nas_error()
        return write(path, *args, **kwargs)

    def no_post_replace_unlink(path, *args, **kwargs):
        if path.parent == folder and path.suffix == ".tmp" and marker.is_file():
            pytest.fail("successful replacement already removed the staging path")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", flaky_write)
    monkeypatch.setattr(Path, "unlink", no_post_replace_unlink)
    action = Mock(return_value=[product])
    queue.run_mixed([cluster.MixedJob("stage", "job", action)])
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert marker.is_file()
    assert not queue.stop.is_set()
    action.assert_called_once()


@pytest.mark.parametrize("committed", [False, True])
def test_atomic_replace_eio_is_reconciled_without_replaying(tmp_path, monkeypatch, committed):
    target = tmp_path / "published.json"
    replace = os.replace
    attempts = []

    def ambiguous_replace(src, dst):
        attempts.append(src)
        if committed:
            replace(src, dst)
        raise nas_error()

    monkeypatch.setattr(os, "replace", ambiguous_replace)
    if committed:
        cluster.write_json(target, {"value": "committed"})
        assert cluster.read_json(target) == {"value": "committed"}
    else:
        with pytest.raises(OSError, match="synthetic NAS error"):
            cluster.write_json(target, {"value": "committed"})
        assert not target.exists()
    assert len(attempts) == 1


@pytest.mark.parametrize("when", ["after-child", "before-done-replace"])
def test_explicit_publication_fence_blocks_publication_without_local_watcher(tmp_path, monkeypatch, when):
    queue = cluster.Queue(tmp_path, ["0"], {})
    peer = cluster.Queue(tmp_path, ["1"], {})
    queue.run_uuid = peer.run_uuid = "test"
    monkeypatch.setenv("CAF_CANCEL_FILE", str(queue.control / "cancel_test.json"))
    monkeypatch.setattr(cluster, "slot_env", Mock(return_value={}))
    final = tmp_path / "eval.json"
    marker = queue.control / "evaluate" / "job.done"
    command = cluster.Command("train", "synthetic", ("--out_json", str(final)))

    def complete_child(staged_command, env, log, stop):
        stage = Path(staged_command.args[1])
        assert stage != final
        stage.write_text("{}", encoding="utf-8")
        if when == "after-child":
            peer.cancel()
            assert not stop.is_set()

    monkeypatch.setattr(cluster, "run_streaming", complete_child)
    if when == "before-done-replace":
        write = Path.write_text

        def cancel_during_marker_staging(path, *args, **kwargs):
            if path.parent == marker.parent and path.suffix == ".tmp":
                peer.cancel()
                assert not queue.stop.is_set()
            return write(path, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", cancel_during_marker_staging)

    def action(run):
        run(command)
        return [final]

    with pytest.raises(InterruptedError, match="Cancelled before publication"):
        queue.run_mixed([cluster.MixedJob("evaluate", "job", action)])
    assert (queue.control / "cancel_test.json").is_file()
    assert not marker.exists()
    assert final.exists() is (when == "before-done-replace")


def test_trace_batches_honor_explicit_fence_before_remaining_publication(tmp_path, monkeypatch):
    queue = cluster.Queue(tmp_path, ["0"], {})
    peer = cluster.Queue(tmp_path, ["1"], {})
    queue.run_uuid = peer.run_uuid = "test"
    monkeypatch.setenv("CAF_CANCEL_FILE", str(queue.control / "cancel_test.json"))
    monkeypatch.setattr(cluster, "slot_env", Mock(return_value={}))
    final = tmp_path / "eval.json"
    traces = tmp_path / "failures"
    command = cluster.Command("train", "synthetic", ("--out_json", str(final), "--save_failed_dir", str(traces)))
    original_fence = cluster._publication_fence
    cancelled = []

    @contextlib.contextmanager
    def cancel_between_batches(*args):
        with original_fence(*args):
            yield
        if traces.is_dir() and not cancelled:
            cancelled.append(len(list(traces.iterdir())))
            peer.cancel()
            assert not queue.stop.is_set()

    def complete_child(staged_command, env, log, stop):
        Path(staged_command.args[1]).write_text("{}", encoding="utf-8")
        staged_traces = Path(staged_command.args[3])
        staged_traces.mkdir()
        for i in range(10):
            (staged_traces / f"{i}.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(cluster, "run_streaming", complete_child)
    monkeypatch.setattr(cluster, "_publication_fence", cancel_between_batches)

    def action(run):
        run(command)
        return [final]

    with pytest.raises(InterruptedError, match="Cancelled before publication"):
        queue.run_mixed([cluster.MixedJob("evaluate", "job", action)])
    assert cancelled == [8]
    assert len(list(traces.iterdir())) == 8
    assert not final.exists()
    assert not (queue.control / "evaluate" / "job.done").exists()


@pytest.mark.parametrize("short_write", [False, True])
def test_lease_token_recovers_on_same_descriptor(tmp_path, monkeypatch, short_write):
    original = os.fdopen
    calls = []
    lock = tmp_path / "job.lock"

    def wrapped(fd, *args, **kwargs):
        stream = original(fd, *args, **kwargs)
        if args[0] != "wb":
            return stream

        class Writer:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                stream.close()

            def seek(self, pos):
                return stream.seek(pos)

            def write(self, data):
                calls.append(fd)
                if len(calls) == 1:
                    if short_write:
                        return stream.write(data[:2])
                    raise nas_error()
                return stream.write(data)

        return Writer()

    monkeypatch.setattr(os, "fdopen", wrapped)
    with cluster.claim(lock, token="test-token") as lease:
        assert lease and lock.read_text(encoding="ascii") == "test-token"
        assert len(calls) == 2 and calls[0] == calls[1]
    assert not lock.exists()


@pytest.mark.parametrize("cancel", [False, True])
def test_done_replace_rechecks_fence_after_uncommitted_eio(tmp_path, monkeypatch, cancel):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "test"
    target = queue.control / "stage" / "job.done"
    cancel_path = queue.control / "cancel_test.json"
    replace = os.replace
    calls = []

    def flaky(src, dst):
        if dst == target:
            calls.append(src)
            if len(calls) == 1:
                if cancel:
                    cancel_path.write_text("{}", encoding="ascii")
                raise nas_error()
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    with cluster.claim(target.with_suffix(".lock")) as lease:
        if cancel:
            with pytest.raises(InterruptedError):
                queue._publish_done(target, {"attempt": "synthetic"}, lease, cancel_path)
            assert len(calls) == 1 and not target.exists()
        else:
            queue._publish_done(target, {"attempt": "synthetic"}, lease, cancel_path)
            assert len(calls) == 2 and calls[0] == calls[1]
            assert cluster.read_json(target)["attempt"] == "synthetic"
