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


@pytest.mark.parametrize("mode,stage,resume", [("2","0","0"),("2","auto","0"),("2","auto","1"),("1","auto","1")])
def test_mg_pairing_independent_of_staging(scheduler,mode,stage,resume,tmp_path):
    queue,job,launches,reservations=scheduler
    queue.ids=["0"]
    queue.env.update(CAF_FAST_PER_GPU=mode,CAF_STAGE_CKPT=stage,
                     CAF_LOCAL_FAST_TRAIN="1",CAF_RESUME_PREBUILT=resume)
    barrier=threading.Barrier(2,timeout=10)
    def action(run):
        commands=[SimpleNamespace(module="test",args=(),key=str(i),work=barrier.wait) for i in range(2)]
        if mode=="2":
            run.fast_variants(commands,lambda _:None)
        else:
            assert not hasattr(run,"fast_variants")
        output=tmp_path/"weights.pt"
        output.write_bytes(b"done")
        return [output]
    items=[MixedJob("benchmark_train","mg",action)]
    queue.run_mixed(items)
    queue.run_mixed(items)
    if mode=="2":
        assert sorted(reservations)==[(("0",),0),(("0",),1)]
        assert all(env["CAF_GPU_SHARED"]=="1" for env in launches.values())
    else:
        assert reservations==[(("0",),0)]


@pytest.mark.parametrize("limit",["1","2"])
def test_mg_only_pipeline_pairing(tmp_path,monkeypatch,limit):
    from scripts import run_pipeline as pipeline
    from pathlib import Path
    from test_fast_schedule import _seed_fake_packs,_make_queue,_make_fake_run_attempt
    root=tmp_path/"mg"
    recipes={"Stack_D1":pipeline.Recipe(root,tmp_path/"raw","Stack_D1",6000,"7d",2,"Panda")}
    _seed_fake_packs(root,recipes)
    q=_make_queue(root,[str(i) for i in range(8)])
    q.env.update(CAF_FAST_PER_GPU=limit,CAF_STAGE_CKPT="0")
    sync=cluster.HuggingFaceResultsSync(root,"test",enabled=False,primary=True)
    fake=_make_fake_run_attempt(tmp_path)
    seen={}
    def attempt(cmd,env,log,stop,lease):
        if cmd.module=="caf_vla.train_stage2_fast":
            out=cmd.args[cmd.args.index("--output_dir")+1]
            seen[Path(out).name]=env.get("CAF_GPU_SHARED")
        return fake(cmd,env,log,stop,lease)
    monkeypatch.setenv("CAF_FAST_SCHEDULE","1")
    monkeypatch.setenv("CAF_FRESH_INPUTS","0")
    monkeypatch.setattr(pipeline,"require_space",lambda *a,**kw:None)
    monkeypatch.setattr(cluster,"slot_env",lambda ids,slot,base=None:dict(base,CUDA_VISIBLE_DEVICES=",".join(ids)))
    monkeypatch.setattr(cluster,"_run_attempt",attempt)
    args=SimpleNamespace(rc_mode="rc24",rc_action_mode="12d",rc_include_csdw=True,local_only=False,
                         train_only=True,eval_deferred=False,smoke=False,mg_only=True,track_c=False,gpus=8,
                         candidates="Dynamic,Base",candidate=None,include_offline_calib_ablation=True,
                         eval_non_primary_pool="dev50",prune_archived_slow=False,offline_assets=True)
    pipeline.run_experiment(args,recipes,q,sync,tmp_path)
    for name in ("cmd_fresh","cmd_stale_trained","Dynamic","Base"):
        assert seen[name]==("1" if limit=="2" else None)
    assert seen["motion_rpred"] is None
    assert (q.control/"benchmark_train"/"Stack_D1.done").is_file()
