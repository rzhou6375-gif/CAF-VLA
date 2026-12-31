import threading
from dataclasses import replace
from types import SimpleNamespace

from scripts.cluster import MixedJob
from test_fast_packing import scheduler


def test_mixed_fast_pairs_keep_exclusive_jobs(scheduler, tmp_path):
    queue, job, launches, reservations = scheduler
    queue.env["CAF_COSCHEDULE_CSDW"] = "1"
    active = threading.Barrier(4, timeout=10)

    def benchmark(run):
        commands = [SimpleNamespace(module="test", args=(), key=str(i), work=active.wait) for i in range(2)]
        run.fast_variants(commands, lambda _: None)
        output = tmp_path / "mg.pt"
        output.write_bytes(b"done")
        return [output]

    queue.run_mixed([
        MixedJob("benchmark_train", "mg", benchmark),
        job("rc1", active.wait),
        job("rc2", active.wait),
        replace(job("wide", shared=False, width=2), stage="slow_csdw_2"),
        job("cache", shared=False),
    ])
    assert sorted(slot for ids, slot in reservations if len(ids) == 1) == [0, 0, 1, 2, 3]
    assert launches["rc1"]["CUDA_VISIBLE_DEVICES"] == launches["rc2"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert launches["wide"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    for key in ("cache", "wide"):
        assert "CAF_GPU_SHARED" not in launches[key]


def test_waiting_pair_drains_free_and_shared_slots(scheduler):
    queue, job, launches, _ = scheduler
    queue.ids = list("0123")
    wide = threading.Event()
    outside = threading.Barrier(3, timeout=10)
    deps = (("jobs", "cache"),)

    def hold():
        assert wide.wait(10)

    def occupy_outside():
        outside.wait()
        hold()

    def tail():
        assert wide.is_set()

    queue.run_mixed([
        job("left", hold),
        job("right", hold),
        job("drain", outside.wait),
        job("cache", shared=False),
        replace(job("pair", wide.set, shared=False, width=2, deps=deps), stage="slow_csdw_2"),
        job("outside1", occupy_outside, deps=deps),
        job("outside2", occupy_outside, deps=deps),
        job("tail", tail, deps=deps),
    ])
    assert launches["pair"]["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert {launches[k]["slot"] for k in ("outside1", "outside2")} == {4, 5}


def test_fragmented_free_slots_drain_for_adjacent_pair(scheduler):
    queue, job, launches, _ = scheduler
    queue.ids = list("0123")
    queue.env["CAF_COSCHEDULE_CSDW"] = "1"
    outside = threading.Event()
    wide = threading.Event()
    deps = (("jobs", "free0"), ("jobs", "free2"))

    ready = threading.Barrier(4, timeout=10)

    def wait_outside():
        ready.wait()
        assert outside.wait(10)

    def wait_wide():
        ready.wait()
        assert wide.wait(10)

    queue.run_mixed([
        job("free0", ready.wait, shared=False),
        job("busy1", wait_outside),
        job("free2", ready.wait, shared=False),
        job("busy3", wait_wide),
        replace(job("pair", wide.set, shared=False, width=2, deps=deps), stage="slow_csdw_2"),
        job("outside", outside.set, deps=deps),
    ])
    assert launches["pair"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert launches["outside"]["CUDA_VISIBLE_DEVICES"] == "2"


def test_eight_gpu_csdw_runs_exclusively_after_fast(scheduler):
    queue, job, launches, _ = scheduler
    queue.ids = list("01234567")
    queue.env["CAF_COSCHEDULE_CSDW"] = "1"
    first = threading.Barrier(8, timeout=10)
    wide = threading.Event()

    def tail():
        assert wide.is_set()

    queue.run_mixed([
        *(job(f"first{i}", first.wait) for i in range(8)),
        replace(job("wide", wide.set, shared=False, width=8), stage="slow_csdw_8"),
        job("tail", tail),
    ])
    assert launches["wide"]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    assert "CAF_GPU_SHARED" not in launches["wide"]
