from pathlib import Path
from types import SimpleNamespace
import threading

import pytest

from scripts import cluster
from scripts.run_pipeline import CompletedCommands


def _variants(tmp_path, count):
    wrist = tmp_path / "wrist.npy"
    wrist.write_bytes(b"input")
    return [SimpleNamespace(key=i, args=["--deepstack_cache_h5",str(wrist),"--anchor_cache_h5",
                str(tmp_path / "anchor.h5"),"--output_dir",str(tmp_path/str(i))],
                module="caf_vla.train_stage2_fast") for i in range(count)]


def _run(commands, record, execute, prepared, log):
    env = {"CAF_JOB_LEASE":"test", "CUDA_VISIBLE_DEVICES":"0"}
    cluster._run_fast_variants(commands, record, execute, prepared.append,
                               lambda: {"CUDA_VISIBLE_DEVICES":"0"}, env, log, None, None)


def test_group_context_markers_and_reuse(tmp_path,monkeypatch):
    from scripts import run_pipeline
    monkeypatch.setattr(run_pipeline,"check_cli",lambda cmd:None)
    commands = _variants(tmp_path,6)
    prepared,done,launched = [],{1},{}
    overlap = threading.Barrier(2,timeout=15)
    def attempt(cmd,env,log,stop,lease):
        assert env["CAF_GPU_SHARED"]=="1"
        assert env["CAF_JOB_LEASE"]=="test"
        assert env["CUDA_VISIBLE_DEVICES"]=="0"
        assert cluster._job_lease.get()=="held"
        launched[cmd.key] = log
        if cmd.key != 5:
            overlap.wait()

    monkeypatch.setattr(cluster,"_run_attempt",attempt)
    def plain(cmd):
        assert cmd.key==5
        launched[cmd.key]=tmp_path/"exclusive.log"
    def group(pending,record):
        _run(pending,record,plain,prepared,tmp_path/"motion.log")
    plain.fast_variants=group
    cc=CompletedCommands(SimpleNamespace(root=tmp_path,robot="test"),plain)
    monkeypatch.setattr(cc,"ready",lambda cmd:cmd.key in done)
    monkeypatch.setattr(cc,"_record",lambda cmd:done.add(cmd.key))
    token=cluster._job_lease.set("held")
    try:
        cc.fast_variants(commands)
        cc.fast_variants(commands)
    finally:
        cluster._job_lease.reset(token)
    assert len(prepared)==1 and len(launched)==5
    assert done==set(range(6)) and 1 not in launched
    assert launched[0]!=launched[2]
    assert launched[5].name=="exclusive.log"


def test_lone_variant_serial(tmp_path):
    commands = _variants(tmp_path,1)
    started,done,prepared=[],[],[]
    _run(commands,done.append,started.append,prepared,tmp_path/"one.log")
    assert started==done==commands
    assert not prepared


@pytest.mark.parametrize("size", [13,16.2,16.3,18,24,31,34])
def test_parallel_independent_of_wrist_size(tmp_path,monkeypatch,size):
    commands = _variants(tmp_path,2)
    commands[0].args.append("--no_wrist_vis")
    stat = Path.stat
    wrist = tmp_path / "wrist.npy"
    monkeypatch.setattr(Path,"stat",lambda p,*a,**kw: SimpleNamespace(st_size=int(size*(1<<30))) if p==wrist else stat(p,*a,**kw))
    prepared,done = [],[]
    barrier = threading.Barrier(2,timeout=10)
    monkeypatch.setattr(cluster,"_run_attempt",lambda *_:barrier.wait())
    _run(commands,done.append,None,prepared,tmp_path/"motion.log")
    assert prepared==[commands[1]]
    assert sorted(cmd.key for cmd in done)==[0,1]


def test_benchmark_groups_only_independent_fast_commands(tmp_path,monkeypatch):
    from scripts import run_pipeline as p
    r=p.Recipe(tmp_path,tmp_path/"data",next(iter(p.MG12)),20000,"7d",2,"robot")
    groups,serial=[],[]
    def out(cmd):
        return Path(cmd.args[cmd.args.index("--output_dir")+1]).name if "--output_dir" in cmd.args else cmd.module
    def dispatch(cmd):
        serial.append(out(cmd))
    def variants(commands,record):
        groups.append([out(c) for c in commands])
        for c in commands:
            record(c)
    dispatch.fast_variants=variants
    monkeypatch.setattr(p,"_soft_require_space",lambda *a,**kw:None)
    monkeypatch.setattr(p,"_run_feature_pair",lambda *a,**kw:None)
    monkeypatch.setattr(p,"cleanup_features",lambda *a:None)
    monkeypatch.setattr(p,"command_artifacts",lambda *a:[])
    monkeypatch.setattr(p,"check_cli",lambda cmd:None)
    monkeypatch.setattr(p.CompletedCommands,"ready",lambda *a:False)
    monkeypatch.setattr(p.CompletedCommands,"_record",lambda *a:None)
    p.benchmark_train(r,("Dynamic","Base"),False,False,SimpleNamespace(archive=lambda *_:None),dispatch)
    assert len(groups)==2 and groups[0]==["cmd_fresh","cmd_stale_trained"]
    assert "Dynamic" in groups[1] and "Base" in groups[1]
    assert len(serial)==4 and "motion_rpred" in serial


def test_failed_partner_does_not_lose_other_completion(tmp_path,monkeypatch):
    commands=_variants(tmp_path,3)
    done=[]
    def attempt(cmd,*_):
        if cmd.key==1:
            raise RuntimeError("partner error")
    monkeypatch.setattr(cluster,"_run_attempt",attempt)
    with pytest.raises(RuntimeError,match="partner error"):
        _run(commands,done.append,None,[],tmp_path/"motion.log")
    assert done==commands[:1]


def test_duplicate_candidates_do_not_share_output_paths():
    from scripts.run_pipeline import _norm_portfolio
    assert _norm_portfolio(("Dynamic", "Base", "Base", "Dynamic")) == ("Dynamic", "Base")
