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
        pytest.fail("unexpected serial execution")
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


def test_large_or_lone_variants_serial(tmp_path,monkeypatch):
    commands = _variants(tmp_path,3)
    started,done,prepared=[],[],[]
    _run(commands[:1],done.append,started.append,prepared,tmp_path/"one.log")
    assert started==done==commands[:1]
    for cmd in commands:
        cmd.args[1]=str(tmp_path/"unavailable.npy")
    _run(commands,done.append,started.append,prepared,tmp_path/"more.log")
    assert started==done==commands[:1]+commands
    assert not prepared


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
