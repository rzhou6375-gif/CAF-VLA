"""Fault injection at the launcher boundary. Uses local control files only."""
import builtins
import contextlib
import errno
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import cluster, run_pipeline as pipeline


def test_retry_provenance_read_without_adopting_stale_width(tmp_path, monkeypatch):
    provenance = tmp_path / "assets_provenance.json"
    cluster.write_json(tmp_path / "contract.json", {"name": "test"})
    cluster.write_json(provenance, {"test": True})
    (tmp_path / "out").write_bytes(b"ok")
    cluster.write_json(tmp_path / "cluster_queue/slow_4/rc24_cmd_42.done",
                       {"contract_sha": "different", "outputs": {"out": 2}})
    calls = []

    def read(path):
        if path == provenance:
            calls.append(path)
            if len(calls) == 1:
                raise OSError(errno.EIO, "temporary read error")
        return cluster.read_json(path)

    monkeypatch.setattr(pipeline, "read_json", read)
    monkeypatch.setattr(pipeline, "_fast_schedule_env_enabled", lambda: True)
    monkeypatch.setattr(pipeline, "_contract_provenance_sha", lambda _: "digest")
    args = SimpleNamespace(train_only=True, smoke=False, eval_deferred=False, mg_only=False, gpus=16)
    recipe = pipeline.Recipe(tmp_path, tmp_path / "raw", "rc24", 75000, "12d", 4, "PandaOmron")
    _, widths = pipeline._resolve_train_only_schedule(args, tmp_path, {"rc24": recipe}, 8, adopt_launch=False)
    assert len(calls) == 2 and widths["cmd"] == 8


def test_old_cancel_eio_then_new_primary_after_grace(tmp_path, monkeypatch):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "test"
    launch = queue.control / "launch.json"
    cancel = queue.control / "cancel_prior.json"
    cluster.write_json(launch, dict(run_uuid="prior", job_id="same", primary_attempt="old", primary_inode=1))
    cluster.write_json(cancel, {"cancelled": True})
    now = [10000]
    os.utime(cancel, (9900, 9900))
    original_stat = Path.stat
    faults = []

    def stat(path, *args, **kwargs):
        if path == cancel and not faults:
            faults.append(path)
            raise OSError(errno.EIO, "temporary stat")
        return original_stat(path, *args, **kwargs)

    def tick(seconds):
        now[0] += seconds
        if now[0] == 10659:
            new_primary = queue.control / "primary.claim"
            new_primary.write_text("b" * 32, encoding="ascii")
            os.utime(new_primary, (now[0], now[0]))
        elif now[0] == 10661:
            cluster.write_json(launch, dict(run_uuid="new", contract_sha="test", job_id="same"))
        elif now[0] == 10662:
            participant = cluster.read_json(queue.control / "join_1.json")
            cluster.write_json(queue.control / "ready.json",
                               dict(run_uuid="new", assets_verified=True, contract_sha="test",
                                    participants={"1": participant["nonce"]}))
        return False

    monkeypatch.setattr(pipeline, "_current_job_id", lambda: "same")
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0]))
    monkeypatch.setenv("CAF_RELAUNCH_GRACE_S", "660")
    monkeypatch.setattr(queue.stop, "wait", tick)
    monkeypatch.setattr(Path, "stat", stat)
    assert pipeline.generation_barrier(queue, 1, 2, timeout=14400)["run_uuid"] == "new"
    assert faults == [cancel] and not queue.stop.is_set()


def _virtual_barrier_clock(queue, monkeypatch, callback=None):
    clock = [10_000.0]

    def wait(seconds):
        clock[0] += seconds
        if callback is not None:
            callback()
        return queue.stop.is_set()

    monkeypatch.setattr(pipeline, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0]))
    monkeypatch.setattr(pipeline, "_current_job_id", lambda: "same")
    monkeypatch.setattr(queue.stop, "wait", wait)
    return clock


@pytest.mark.parametrize("rank", [0, 1])
def test_resume_handshake_uses_remaining_startup_budget(tmp_path, monkeypatch, rank):
    queue = cluster.Queue(tmp_path, ["0"], {})
    clock = _virtual_barrier_clock(queue, monkeypatch)
    monkeypatch.setenv("CAF_RESUME_INPUTS", "1")
    monkeypatch.setenv("CAF_STARTUP_TIMEOUT_S", "37")
    deadline = clock[0] + pipeline._startup_timeout()
    clock[0] += 34.75
    with pytest.raises(TimeoutError):
        pipeline._join_with_asset_prefetch(queue, tmp_path, rank, 2, prefetch=False, deadline=deadline)
    assert clock[0] == deadline
    assert not (queue.control / "ready.json").exists()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("outcome", ["recover", "timeout", "cancel", "stop"])
def test_generation_waits_for_cancel_observation(tmp_path, monkeypatch, rank, outcome):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "test"
    control = queue.control
    current = "new"
    if rank == 0:
        queue.run_uuid = current
    launch = control / "launch.json"
    cancel = control / f"cancel_{current}.json"
    join = control / "join_1.json"
    ready = control / "ready.json"
    cluster.write_json(launch, dict(run_uuid=current, contract_sha="test", job_id="same"))
    if rank == 0:
        cluster.write_json(join, dict(run_uuid=current, contract_sha="test", nonce="joined"))
    else:
        assert queue.run_uuid != current

    def advance():
        if outcome == "stop" and clock[0] == 10_003.0:
            queue.stop.set()
        if rank == 1 and join.is_file():
            participant = cluster.read_json(join)
            cluster.write_json(ready, dict(run_uuid=current, contract_sha="test", assets_verified=True,
                                          participants={"1": participant["nonce"]}))

    clock = _virtual_barrier_clock(queue, monkeypatch, advance)
    if outcome == "cancel":
        cluster.write_json(cancel, {"cancelled": True})
        os.utime(cancel, (clock[0], clock[0]))
    original_stat = Path.stat
    faults = []

    def stat_path(path, *args, **kwargs):
        if path == cancel and (outcome in ("timeout", "stop") or len(faults) < 7):
            assert not ready.exists()
            if rank == 1:
                assert not join.exists() and queue.run_uuid != current
            faults.append(clock[0])
            raise OSError(errno.EIO, "cancel stat")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_path)
    if outcome == "recover":
        assert pipeline.generation_barrier(queue, rank, 2, timeout=10)["run_uuid"] == current
        assert ready.is_file() and not queue.stop.is_set()
        assert len(faults) == 7
    elif outcome == "timeout":
        with pytest.raises(pipeline._BarrierStateUnknownError, match="could not be verified") as err:
            pipeline.generation_barrier(queue, rank, 2, timeout=7.5)
        assert err.value.__cause__.errno == errno.EIO
        assert clock[0] == 10_007.5 and faults[:8] == [10_000.0 + i for i in range(8)]
        assert faults[8:] == ([10_007.5] if rank == 0 else [])
        assert not ready.exists() and not queue.stop.is_set()
    else:
        with pytest.raises(InterruptedError, match="aborted"):
            pipeline.generation_barrier(queue, rank, 2, timeout=10)
        assert not ready.exists()
        assert len(faults) == (7 if outcome == "cancel" else 3)
    assert os.path.exists(cancel) is (outcome == "cancel")


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("prior_eio", [False, True])
def test_generation_observes_cancel_in_last_wait(tmp_path, monkeypatch, rank, prior_eio):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "test"
    if rank == 0:
        queue.run_uuid = "new"
    cancel = queue.control / "cancel_new.json"
    cluster.write_json(queue.control / "launch.json", dict(run_uuid="new", contract_sha="test", job_id="same"))

    def advance():
        if clock[0] == 10_002.0:
            cancel.write_text("{}", encoding="ascii")

    clock = _virtual_barrier_clock(queue, monkeypatch, advance)
    original_stat = Path.stat

    def stat_path(path, *args, **kwargs):
        if path == cancel and prior_eio and clock[0] == 10_001.0:
            raise OSError(errno.EIO, "cancel temporarily unavailable")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_path)
    with pytest.raises(InterruptedError, match="aborted"):
        pipeline.generation_barrier(queue, rank, 2, timeout=2)
    assert clock[0] == 10_002.0 and cancel.read_text() == "{}"
    assert not (queue.control / "ready.json").exists()
    assert not queue.stop.is_set()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("committed", [False, True])
def test_generation_retries_only_uncommitted_publication(tmp_path, monkeypatch, rank, committed):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "test"
    control = queue.control
    join = control / "join_1.json"
    ready = control / "ready.json"
    active = dict(run_uuid="current", contract_sha="test", job_id="same")
    cluster.write_json(control / "launch.json", active)
    if rank == 0:
        queue.run_uuid = "current"
        cluster.write_json(join, dict(run_uuid="current", contract_sha="test", nonce="joined"))

    def on_wait():
        if rank == 1 and join.is_file():
            nonce = cluster.read_json(join)["nonce"]
            cluster.write_json(ready, dict(run_uuid="current", contract_sha="test", assets_verified=True,
                               participants={"1": nonce}))

    _virtual_barrier_clock(queue, monkeypatch, on_wait)
    target = ready if rank == 0 else join
    nonces = []

    def write(path, doc, **kwargs):
        if path == target:
            assert doc["run_uuid"] == "current"
            nonces.append(doc["participants"]["1"] if rank == 0 else doc["nonce"])
            assert not target.exists()
            assert queue.run_uuid == ("current" if rank == 0 else None)
            if committed:
                cluster.write_json(path, doc, **kwargs)
                raise OSError(errno.EIO, "commit acknowledgement lost")
            if len(nonces) <= 7:
                raise OSError(errno.EIO, "temporary marker publication")
        cluster.write_json(path, doc, **kwargs)

    monkeypatch.setattr(pipeline, "write_json", write)
    assert pipeline.generation_barrier(queue, rank, 2, timeout=10) == active
    assert len(nonces) == (1 if committed else 8) and len(set(nonces)) == 1
    assert cluster.read_json(ready)["participants"]["1"] == nonces[0]


@pytest.mark.skipif(os.name != "nt", reason="Windows join sharing denial")
def test_primary_retries_windows_join_read_denial(tmp_path, monkeypatch):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "current"
    queue.contract_sha = "test"
    launch = queue.control / "launch.json"
    join = queue.control / "join_1.json"
    cluster.write_json(launch, dict(run_uuid="current"))
    cluster.write_json(join, dict(run_uuid="current", contract_sha="test", nonce="joined"))
    _virtual_barrier_clock(queue, monkeypatch)
    faults = []

    def read(path):
        if path == join and len(faults) < 7:
            faults.append(path)
            raise PermissionError(errno.EACCES, "join read denied by sharing", path)
        return cluster.read_json(path)

    monkeypatch.setattr(pipeline, "read_json", read)
    assert pipeline.generation_barrier(queue, 0, 2, timeout=8)["run_uuid"] == "current"
    assert len(faults) == 7


@pytest.mark.parametrize("outcome", ["cancel_at_commit", "cancel_at_confirmation", "deadline"])
def test_primary_checks_stop_conditions_at_ready_publication(tmp_path, monkeypatch, outcome):
    committed = outcome == "cancel_at_confirmation"
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "current"
    queue.contract_sha = "test"
    control = queue.control
    primary_path = control / "primary.claim"
    ready = control / "ready.json"
    cancel = control / "cancel_current.json"
    cluster.write_json(control / "launch.json", dict(run_uuid="current"))
    cluster.write_json(control / "join_1.json", dict(run_uuid="current", contract_sha="test", nonce="joined"))
    primary_path.write_text("a" * 32, encoding="ascii")
    lease = cluster.Lease(primary_path, primary_path.stat().st_ino, "a" * 32, threading.Event())
    clock = _virtual_barrier_clock(queue, monkeypatch)
    original_guard = pipeline._lease_guard
    entries = []

    @contextlib.contextmanager
    def guard(path):
        with original_guard(path):
            entries.append(path)
            if len(entries) == (2 if committed else 1):
                if outcome == "deadline":
                    clock[0] += 8
                else:
                    cluster.write_json(cancel, {"cancelled": True})
            yield

    def write(path, doc, **kwargs):
        cluster.write_json(path, doc, **kwargs)
        if committed:
            raise OSError(errno.EIO, "ready commit acknowledgement lost")

    monkeypatch.setattr(pipeline, "_lease_guard", guard)
    monkeypatch.setattr(pipeline, "write_json", write)
    expected = TimeoutError if outcome == "deadline" else InterruptedError
    with pytest.raises(expected, match="generation barrier publication"):
        pipeline.generation_barrier(queue, 0, 2, timeout=8, rank_lease=lease)
    assert ready.exists() is committed
    assert cancel.is_file() is (outcome != "deadline")
    assert len(entries) == (2 if committed else 1)


@pytest.mark.parametrize("fault", ["second_cancel_stat", "primary_stat", "primary_read", "helper_read"])
@pytest.mark.parametrize("recover", [True, False])
def test_helper_rejoin_waits_for_cancel_and_lease_observations(tmp_path, monkeypatch, fault, recover):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "current"
    queue.contract_sha = "test"
    control = queue.control
    primary_path = control / "primary.claim"
    helper_path = control / "helper_1.claim"
    launch = control / "launch.json"
    ready = control / "ready.json"
    cancel = control / f"cancel_{queue.run_uuid}.json"
    control.mkdir(exist_ok=True)
    primary_path.write_text("a" * 32, encoding="ascii")
    helper_path.write_text("b" * 32, encoding="ascii")
    lease = cluster.Lease(helper_path, helper_path.stat().st_ino, "b" * 32, threading.Event())
    cluster.write_json(launch, dict(run_uuid=queue.run_uuid, contract_sha="test", job_id="same",
                                    primary_inode=primary_path.stat().st_ino, primary_attempt="a" * 32))
    cluster.write_json(ready, dict(run_uuid=queue.run_uuid, contract_sha="test", assets_verified=True,
                                   participants={"1": "prior_nonce"}))
    clock = _virtual_barrier_clock(queue, monkeypatch)
    os.utime(primary_path, (clock[0], clock[0]))

    original_stat = Path.stat
    original_read = Path.read_text
    original_guard = pipeline._lease_guard
    inside_fence = []
    faults = []

    @contextlib.contextmanager
    def guard(path):
        inside_fence.append(True)
        try:
            with original_guard(path):
                yield
        finally:
            inside_fence.pop()

    def fail():
        if recover and len(faults) >= 7:
            return
        faults.append(clock[0])
        raise OSError(errno.EIO, fault)

    def stat_path(path, *args, **kwargs):
        if (path == cancel and inside_fence and fault == "second_cancel_stat") or (
            path == primary_path and fault == "primary_stat"
        ):
            fail()
        return original_stat(path, *args, **kwargs)

    def read_path(path, *args, **kwargs):
        if (path == primary_path and fault == "primary_read") or (path == helper_path and fault == "helper_read"):
            fail()
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_path)
    monkeypatch.setattr(Path, "read_text", read_path)
    monkeypatch.setattr(pipeline, "_lease_guard", guard)
    if recover:
        assert pipeline.generation_barrier(queue, 1, 2, timeout=10, rank_lease=lease)["run_uuid"] == queue.run_uuid
        assert len(faults) == 7
    else:
        with pytest.raises(pipeline._BarrierStateUnknownError, match="could not be verified"):
            pipeline.generation_barrier(queue, 1, 2, timeout=8, rank_lease=lease)
        assert clock[0] == 10_008.0 and len(faults) >= 7
    assert not cancel.exists() and not queue.stop.is_set()


@pytest.mark.parametrize("failure", ["cancel", "primary_lost", "helper_lost"])
def test_helper_rejoin_respects_cancel_and_confirmed_lease_loss(tmp_path, monkeypatch, failure):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "current"
    queue.contract_sha = "test"
    control = queue.control
    control.mkdir(exist_ok=True)
    primary_path = control / "primary.claim"
    helper_path = control / "helper_1.claim"
    primary_path.write_text("a" * 32, encoding="ascii")
    helper_path.write_text("b" * 32, encoding="ascii")
    lease = cluster.Lease(helper_path, helper_path.stat().st_ino, "b" * 32, threading.Event())
    cluster.write_json(control / "launch.json", dict(run_uuid=queue.run_uuid, contract_sha="test", job_id="same",
                       primary_inode=primary_path.stat().st_ino, primary_attempt="a" * 32))
    cluster.write_json(control / "ready.json", dict(run_uuid=queue.run_uuid, contract_sha="test", assets_verified=True,
                       participants={"1": "prior_nonce"}))
    clock = _virtual_barrier_clock(queue, monkeypatch)
    os.utime(primary_path, (clock[0], clock[0]))
    if failure == "cancel":
        original_guard = pipeline._lease_guard

        @contextlib.contextmanager
        def guard(path):
            with original_guard(path):
                cluster.write_json(control / f"cancel_{queue.run_uuid}.json", {"cancelled": True})
                yield

        monkeypatch.setattr(pipeline, "_lease_guard", guard)
        expected, message = InterruptedError, "Primary aborted"
    elif failure == "primary_lost":
        primary_path.write_text("c" * 32, encoding="ascii")
        os.utime(primary_path, (clock[0], clock[0]))
        expected, message = RuntimeError, "Primary lease disappeared"
    else:
        helper_path.write_text("d" * 32, encoding="ascii")
        expected, message = cluster.LeaseLost, "Lease lost for helper"
    with pytest.raises(expected, match=message):
        pipeline.generation_barrier(queue, 1, 2, timeout=130, rank_lease=lease)


@pytest.mark.parametrize("fault", ["old_cancel", "replacement_stat", "replacement_read", "old_owner_stat", "old_owner_read"])
def test_helper_can_wait_for_relaunch_through_long_io_failure(tmp_path, monkeypatch, fault):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "test"
    control = queue.control
    prior = "prior"
    launch = control / "launch.json"
    cancel = control / f"cancel_{prior}.json"
    primary = control / "primary.claim"
    join = control / "join_1.json"
    old_owner = fault.startswith("old_owner_")
    control.mkdir(exist_ok=True)
    primary.write_text("b" * 32, encoding="ascii")
    cluster.write_json(launch, dict(run_uuid=prior, job_id="" if old_owner else "same",
                                    primary_inode=primary.stat().st_ino, primary_attempt="a" * 32))
    cluster.write_json(cancel, {"cancelled": True})
    faults = []

    def advance():
        if join.is_file():
            participant = cluster.read_json(join)
            assert participant["run_uuid"] == "new"
            cluster.write_json(control / "ready.json", dict(run_uuid="new", assets_verified=True, contract_sha="test",
                               participants={"1": participant["nonce"]}))
        elif clock[0] == 10_012.0:
            assert len(faults) == 7 and queue.run_uuid != prior
            cluster.write_json(launch, dict(run_uuid="new", contract_sha="test", job_id="same"))

    clock = _virtual_barrier_clock(queue, monkeypatch, advance)
    monkeypatch.setenv("CAF_RELAUNCH_GRACE_S", "2")
    os.utime(cancel, (clock[0] - 100.0, clock[0] - 100.0))
    os.utime(primary, (clock[0], clock[0]))
    original_stat = Path.stat
    original_read = Path.read_text

    def stat_path(path, *args, **kwargs):
        if len(faults) < 7 and (
            (path == cancel and fault == "old_cancel")
            or (path == primary and fault in ("replacement_stat", "old_owner_stat"))
        ):
            faults.append(clock[0])
            raise OSError(errno.EIO, fault)
        return original_stat(path, *args, **kwargs)

    def read_path(path, *args, **kwargs):
        if path == primary and fault in ("replacement_read", "old_owner_read") and len(faults) < 7:
            faults.append(clock[0])
            raise OSError(errno.EIO, fault)
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_path)
    monkeypatch.setattr(Path, "read_text", read_path)
    assert pipeline.generation_barrier(queue, 1, 2, timeout=25)["run_uuid"] == "new"
    assert len(faults) == 7 and not queue.stop.is_set()
    assert original_stat(cancel).st_mtime == 9900.0


def test_stale_helper_wait_observes_real_cancel_after_stat_recovery(tmp_path, monkeypatch):
    primary = tmp_path / "primary.claim"
    helper = tmp_path / "helper_1.claim"
    cancel = tmp_path / "cancel_current.json"
    primary.write_text("a" * 32, encoding="ascii")
    helper.write_text("b" * 32, encoding="ascii")
    cluster.write_json(tmp_path / "launch.json", dict(run_uuid="current", contract_sha="test",
                       primary_inode=primary.stat().st_ino, primary_attempt="a" * 32))
    clock = [10_000.0]
    for lock in (primary, helper):
        os.utime(lock, (clock[0], clock[0]))
    original_stat = Path.stat
    faults = []

    def stat_path(path, *args, **kwargs):
        if path == cancel and len(faults) < 7:
            faults.append(clock[0])
            raise OSError(errno.EIO, "cancel stat during rejoin")
        return original_stat(path, *args, **kwargs)

    def sleep(seconds):
        clock[0] += seconds
        if clock[0] == 10_001.0:
            cluster.write_json(cancel, {"cancelled": True})
            os.utime(cancel, (clock[0], clock[0]))

    monkeypatch.setattr(pipeline, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(pipeline, "_current_job_id", lambda: "")
    monkeypatch.setattr(Path, "stat", stat_path)
    with pytest.raises(InterruptedError, match="Primary cancelled before helper rejoin"):
        pipeline._wait_for_stale_rank_lock(tmp_path, helper, primary=False, rank=1, contract_sha="test", max_wait=10, poll=1)
    assert len(faults) == 7 and clock[0] == 10_007.0
    assert original_stat(cancel).st_mtime == 10_001.0


@pytest.mark.parametrize("outcome", ["cleanup_error", "cancel", "lease_lost"])
def test_train_slow_keeps_valid_outputs_during_repeated_cleanup(tmp_path, monkeypatch, capsys, outcome):
    from caf_vla import train_stage1_slow as slow

    recipe = pipeline.Recipe(tmp_path, tmp_path / "raw", "rc24", 20, "12d", 4, "PandaOmron")
    folder = recipe.slow_dir("motion", 42)
    export = recipe.ckpt("motion", 42)
    receipt = folder / "TRAINING_COMPLETE.json"
    cancel = tmp_path / "cancel.json"
    finished = []
    cleanup_faults = []
    original_lstat = slow._lstat_or_none

    def lstat(path):
        if finished and path == folder / "resume_state":
            cleanup_faults.append(path)
            raise OSError(errno.EIO, "deferred cleanup")
        return original_lstat(path)

    def run(_):
        export.parent.mkdir(parents=True, exist_ok=True)
        export.write_bytes(b"verified export")
        with cluster.job_fence():
            cluster.write_json(
                receipt,
                dict(successful_steps=20, max_steps=20, seed=42, target_type="motion", allow_tf32=False,
                     use_csdw_weights=False, smoke_run=False, final_ckpt_sha256=cluster.sha256_file(export)),
            )
            slow.discard_resume(folder, after_completion=True)
        finished.append(True)
        if outcome == "cancel":
            cluster.write_json(cancel, {"cancelled": True})
        if outcome == "lease_lost":
            cluster._aux_job_lease.get().lost.set()

    monkeypatch.setattr(pipeline, "_soft_require_space", lambda *args, **kwargs: None)
    monkeypatch.setattr(cluster, "current_cancel_file", lambda: cancel)
    monkeypatch.setattr(slow, "_lstat_or_none", lstat)
    if outcome == "cleanup_error":
        assert pipeline.train_slow(recipe, "motion", 42, SimpleNamespace(enabled=False), run) == [receipt, export]
        assert len(cleanup_faults) > 5
        assert capsys.readouterr().err.count("Could not finish resume cleanup") == 2
    else:
        expected = InterruptedError if outcome == "cancel" else cluster.LeaseLost
        with pytest.raises(expected):
            pipeline.train_slow(recipe, "motion", 42, SimpleNamespace(enabled=False), run)
        assert not cleanup_faults
    assert finished == [True] and receipt.is_file() and export.is_file()


def test_fast_log_short_write_separated_from_next_record(tmp_path, monkeypatch):
    from caf_vla.train_stage2_fast import _append_jsonl_resilient

    path = tmp_path / "fast_train_log.jsonl"
    pending = []
    with path.open("a", encoding="utf-8") as part:
        handle = SimpleNamespace(write=lambda data: part.write(data[:3]), close=part.close, flush=part.flush)
        with monkeypatch.context() as scoped:
            scoped.setattr(builtins, "open", lambda *args, **kwargs: handle)
            _append_jsonl_resilient(path, {"step": 1}, pending)
    _append_jsonl_resilient(path, {"step": 2}, pending)
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[-1]) == {"step": 2}
    assert not pending
