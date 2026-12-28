import contextlib
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from caf_vla import train_stage1_slow as slow
from scripts import cluster


@pytest.mark.parametrize("loss", ["before_save", "before_publish", "other_error", "unavailable", "rank_io_error"])
def test_resume_publication_result_is_shared_across_ranks(tmp_path, monkeypatch, loss):
    if os.name == "nt":
        monkeypatch.setattr(slow, "_sync_file", lambda _path: None)
    rank_local = threading.local()
    barrier = threading.Barrier(2, timeout=5)
    values = [None, None]
    writes = []
    prior = tmp_path / ".resume-prior"
    prior.mkdir()
    (prior / "resume_meta.json").write_text('{"successful_steps": 100}', encoding="utf-8")
    publication = tmp_path / "resume_state"
    publication.write_text(prior.name, encoding="utf-8")
    monkeypatch.setattr(slow, "_managed_resume_target", lambda _path: prior)
    monkeypatch.setattr(Path, "symlink_to", lambda path, target, **kw: path.write_text(target, encoding="utf-8"))

    def gather(result, value):
        values[rank_local.rank] = value
        barrier.wait()
        result[:] = values
        barrier.wait()

    def broadcast(payload, src):
        gathered = [None, None]
        gather(gathered, payload[0])
        payload[0] = gathered[src]

    @contextlib.contextmanager
    def fence():
        if loss == "before_save":
            raise cluster.LeaseLost("before writing")
        if loss == "unavailable" and any(tmp_path.glob(".link-*")):
            raise cluster.LeaseUnavailable("ownership unknown")
        if loss == "before_publish" and any(tmp_path.glob(".link-*")):
            raise cluster.LeaseLost("before switching resume_state")
        if loss == "other_error":
            raise OSError("failed publication probe")
        yield

    def rank_save(rank):
        rank_local.rank = rank

        def save_state(folder):
            if loss == "rank_io_error" and rank == 1:
                raise OSError("incomplete shard")
            path = Path(folder) / f"rank-{rank}.pt"
            path.write_bytes(b"new weights")
            writes.append(path)

        accelerator = SimpleNamespace(is_main_process=rank == 0, wait_for_everyone=barrier.wait, save_state=save_state)
        if loss == "rank_io_error":
            with pytest.raises(RuntimeError, match="rank=1: save_state failed"):
                slow.save_resume(accelerator, tmp_path, {"successful_steps": 200})
            return None
        if loss == "other_error":
            with pytest.raises(RuntimeError, match="failed publication probe"):
                slow.save_resume(accelerator, tmp_path, {"successful_steps": 200})
            return None
        return slow.save_resume(accelerator, tmp_path, {"successful_steps": 200})

    if loss == "unavailable":
        replace = os.replace
        def fail_rename(src, dst):
            if Path(dst).name.startswith(".unpublished-resume-"):
                raise OSError("unavailable")
            return replace(src, dst)
        monkeypatch.setattr(os, "replace", fail_rename)
    monkeypatch.setattr(cluster, "job_fence", fence)
    monkeypatch.setattr(slow, "dist", SimpleNamespace(
        is_initialized=lambda: True, get_world_size=lambda: 2, all_gather_object=gather, broadcast_object_list=broadcast,
    ))
    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(rank_save, range(2)))
    assert outcomes == ([None, None] if loss in ("other_error", "unavailable", "rank_io_error") else [False, False])
    assert publication.read_text(encoding="utf-8") == prior.name
    if loss == "rank_io_error":
        assert len(writes) == 1 and prior.is_dir()
        return
    if loss == "unavailable":
        assert len(writes) == 2 and writes[0].is_file() and prior.is_dir()
        return
    assert sorted(tmp_path.glob(".resume-*")) == [prior]
    isolated = list(tmp_path.glob(".unpublished-resume-*"))
    if loss == "before_publish":
        assert len(writes) == 2
        assert len(isolated) == 1
        assert all((isolated[0] / path.name).read_bytes() == b"new weights" for path in writes)
    else:
        assert not writes and not isolated


@pytest.mark.parametrize("state", ["owned", "already_lost", "lost_at_export", "other_error"])
def test_final_export_preserves_weights_without_claiming_completion(tmp_path, monkeypatch, state):
    if os.name == "nt":
        monkeypatch.setattr(slow, "_sync_file", lambda _path: None)
    final = tmp_path / "checkpoints" / "steps_200_pytorch_model.pt"
    final.parent.mkdir()
    final.write_bytes(b"previous artifact")
    pending = final.with_name(".attempt.pending")
    pending.write_bytes(b"trained weights")
    receipt = {"successful_steps": 200, "run_attempt_uuid": "attempt"}
    receipt_path = tmp_path / "TRAINING_COMPLETE.json"

    @contextlib.contextmanager
    def fence():
        if state == "already_lost":
            pytest.fail("A drained attempt must not attempt shared publication")
        if state == "lost_at_export":
            raise cluster.LeaseLost("replacement attempt owns the lease")
        if state == "other_error":
            raise OSError("failed publication probe")
        yield

    monkeypatch.setattr(cluster, "job_fence", fence)
    if state == "other_error":
        with pytest.raises(OSError, match="failed publication probe"):
            slow._finish_training_export(tmp_path, pending, final, receipt, True)
        assert pending.read_bytes() == b"trained weights"
        assert not receipt_path.exists()
    else:
        published = slow._finish_training_export(tmp_path, pending, final, receipt, state != "already_lost")
        assert published == (state == "owned")
        assert not pending.exists()
        retained = tmp_path / ".unpublished-attempt" / final.name
        if published:
            assert final.read_bytes() == b"trained weights"
            assert not retained.exists()
            completion = json.loads(receipt_path.read_text(encoding="utf-8"))
            assert completion == dict(receipt, final_ckpt_name=final.name, final_ckpt_size=final.stat().st_size,
                                      final_ckpt_mtime_ns=final.stat().st_mtime_ns)
        else:
            assert retained.read_bytes() == b"trained weights"
            assert final.read_bytes() == b"previous artifact"
            assert not receipt_path.exists()


def test_unreadable_lease_only_skips_current_resume(tmp_path, monkeypatch):
    import errno
    lease = cluster.Lease(tmp_path / "task.lock", 1, "owner", threading.Event())
    token = cluster._job_lease.set(lease)
    monkeypatch.setattr(cluster.time, "sleep", lambda _: None)
    checks = []

    def unavailable():
        checks.append(1)
        raise OSError(errno.EIO, "transient lease read")

    monkeypatch.setattr(lease, "check", unavailable)
    try:
        acc = SimpleNamespace(is_main_process=True)
        assert slow.save_resume(acc, tmp_path, {"successful_steps": 100}) is None
        assert len(checks) == 5
        monkeypatch.setattr(lease, "check", lambda: None)
        with pytest.raises(OSError, match="actual save error"):
            with cluster.job_fence():
                raise OSError(errno.EIO, "actual save error")
    finally:
        cluster._job_lease.reset(token)

@pytest.mark.parametrize("name", [".unpublished-resume-attempt", ".unpublished-attempt"])
def test_unpublished_first_save_never_restarts_from_zero(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    artifact = folder / "weights.pt"
    artifact.write_bytes(b"pending")
    with pytest.raises(RuntimeError, match=name):
        slow.discover_resume_state(tmp_path, resume_save_every_steps=5000)
    assert artifact.read_bytes() == b"pending"


def test_failed_final_export_only_removes_own_partial_file(tmp_path, monkeypatch):
    def partial(payload, target):
        target.write(b"incomplete")
        raise OSError("no space")

    monkeypatch.setattr(slow.torch, "save", partial)
    path = tmp_path / ".attempt.tmp"
    with pytest.raises(OSError, match="no space"):
        slow._save_with_digest({}, path)
    assert not path.exists()
    path.write_bytes(b"prior")
    with pytest.raises(FileExistsError):
        slow._save_with_digest({}, path)
    assert path.read_bytes() == b"prior"
