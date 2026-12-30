import threading
from types import SimpleNamespace

import pytest

from scripts import cluster
from scripts.cluster import MixedJob, Queue


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    launches = {}
    reservations = []

    def slot_env(ids, slot, base):
        reservations.append((tuple(ids), slot))
        return {"CUDA_VISIBLE_DEVICES": ",".join(ids), "slot": slot}

    def run_attempt(cmd, env, *args):
        launches[cmd.key] = dict(env)
        cmd.work()

    monkeypatch.setattr(cluster, "slot_env", slot_env)
    monkeypatch.setattr(cluster, "_run_attempt", run_attempt)

    def job(key, work=lambda: None, *, shared=True, width=1, deps=()):
        def action(run):
            run(SimpleNamespace(module="test", args=(), key=key, work=work))
            output = tmp_path / (key + ".pt")
            output.write_bytes(b"done")
            return [output]

        return MixedJob("jobs", key, action, width=width, share_fast_gpu=shared, deps=deps)

    queue = Queue(tmp_path, ["0", "1"], {"CAF_FAST_PER_GPU": "2"})
    queue.contract_sha = "contract"
    return queue, job, launches, reservations


def test_empty_first_then_two_per_gpu(scheduler):
    queue, job, launches, reservations = scheduler
    barrier = threading.Barrier(4, timeout=10)
    jobs = [job(str(i), barrier.wait) for i in range(4)]
    queue.run_mixed(jobs)
    assert sorted(reservations, key=lambda row: row[1]) == [(("0",), 0), (("1",), 1), (("0",), 2), (("1",), 3)]
    assert all(env["CAF_GPU_SHARED"] == "1" for env in launches.values())
    queue.run_mixed(jobs)
    assert len(reservations) == 4


def test_exclusive_and_primary_slot_reuse(scheduler):
    queue, job, launches, reservations = scheduler
    queue.ids = ["0"]
    second_started = threading.Event()
    third_started = threading.Event()

    def first():
        assert second_started.wait(10)

    def second():
        second_started.set()
        assert third_started.wait(10)

    queue.run_mixed([
        job("first", first),
        job("second", second),
        job("third", third_started.set, deps=(("jobs", "first"),)),
        job("diag", shared=False, deps=(("jobs", "first"),)),
    ])
    assert sorted(slot for _, slot in reservations) == [0, 0, 0, 1]
    assert launches["third"]["slot"] != launches["second"]["slot"]
    assert "CAF_GPU_SHARED" not in launches["diag"]


@pytest.mark.parametrize("limit,wide", [("1", False), ("3", False), ("2", True)])
def test_packing_disabled(scheduler, limit, wide):
    queue, job, launches, reservations = scheduler
    queue.env["CAF_FAST_PER_GPU"] = limit
    jobs = [job(str(i)) for i in range(4)]
    if wide:
        jobs.append(job("wide", shared=False, width=2))
    queue.run_mixed(jobs)
    assert all("CAF_GPU_SHARED" not in env for env in launches.values())
    assert all(slot < 2 for ids, slot in reservations)


def test_ready_exclusive_drains_one_gpu_without_reordering(scheduler):
    queue, job, launches, reservations = scheduler
    packed = threading.Event()
    exclusive = threading.Event()

    def first():
        assert packed.wait(10)

    def second():
        assert exclusive.wait(10)

    queue.run_mixed([
        job("first", first),
        job("second", second),
        job("exclusive", exclusive.set, shared=False),
        job("packed", packed.set),
    ])
    assert launches["first"]["slot"] == launches["exclusive"]["slot"] == 0
    assert launches["second"]["slot"] == 1
    assert launches["packed"]["slot"] == 3
