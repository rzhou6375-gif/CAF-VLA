from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import cluster, run_pipeline as pipeline
from scripts.cluster import MixedJob, Queue, read_json, write_json


def _make_queue(tmp_path, ids, *, run_uuid="gen1", contract_sha="csha1"):
    q = Queue(tmp_path, list(ids), {})
    q.run_uuid = run_uuid
    q.contract_sha = contract_sha
    return q


def _touch_out(root, rel, data=b"ok"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def test_recipe_slow_widths_preserve_gbs64(tmp_path):
    for w, exp_bs, exp_ga in ((2, "16", "2"), (4, "16", "1"), (8, "8", "1")):
        r = pipeline.Recipe(tmp_path, tmp_path / "raw", "rc24", 75000, "12d", w, "PandaOmron")
        cmd = r.slow("motion", 42)
        args = list(cmd.args)
        assert cmd.ranks == w
        assert args[args.index("--per_device_batch_size") + 1] == exp_bs
        assert args[args.index("--grad_accum") + 1] == exp_ga
    r_bad = pipeline.Recipe(tmp_path, tmp_path / "raw", "rc24", 75000, "12d", 6, "PandaOmron")
    with pytest.raises(ValueError, match="Unsupported Stage-1 width"):
        r_bad.slow("motion", 42)
    r_sm = pipeline.Recipe(tmp_path, tmp_path / "raw", "CloseDrawer", 2, "12d", 1, "PandaOmron", smoke=True)
    cmd_sm = r_sm.slow("motion", 42)
    assert cmd_sm.args[cmd_sm.args.index("--per_device_batch_size") + 1] == "1"
    assert cmd_sm.args[cmd_sm.args.index("--grad_accum") + 1] == "1"


def test_resolve_train_only_schedule_topologies_and_fallbacks(tmp_path, monkeypatch):
    monkeypatch.delenv("CAF_FAST_SCHEDULE", raising=False)

    def _mk(gpus, local_gpus, *, train_only=True, smoke=False, eval_deferred=False, mg_only=False, root_dir=None):
        rd = root_dir or tmp_path / f"r_{gpus}_{local_gpus}"
        rd.mkdir(parents=True, exist_ok=True)
        args = SimpleNamespace(
            train_only=train_only,
            smoke=smoke,
            eval_deferred=eval_deferred,
            mg_only=mg_only,
            gpus=gpus,
        )
        rc_w = 4 if gpus in (8, 16, 32) else 2
        recs = {
            "Stack_D1": pipeline.Recipe(rd, rd / "raw", "Stack_D1", 6000, "7d", 2, "Panda"),
            "rc24": pipeline.Recipe(rd, rd / "raw", "rc24", 75000, "12d", rc_w, "PandaOmron"),
        }
        return pipeline._resolve_train_only_schedule(args, rd, recs, local_gpus), recs

    for gpus, loc in ((8, 8), (16, 8), (16, 16), (32, 8)):
        (fast, widths), recs = _mk(gpus, loc)
        assert fast is True
        assert recs["rc24"].width == 8
        assert widths == {"motion": 8, "cmd": 8, "csdw": 8}

    (fast, widths), recs = _mk(4, 2)
    assert fast is False
    assert recs["rc24"].width == 2

    (fast, widths), recs = _mk(16, 8, train_only=False)
    assert fast is False
    assert recs["rc24"].width == 4

    (fast, widths), recs = _mk(16, 8, eval_deferred=True)
    assert fast is False
    assert recs["rc24"].width == 4

    monkeypatch.setenv("CAF_FAST_SCHEDULE", "0")
    (fast, widths), recs = _mk(16, 8)
    assert fast is False
    assert recs["rc24"].width == 4

    rd_res8 = tmp_path / "resume_w8"
    rm_p = rd_res8 / "slow" / "rc24" / "cmd_42" / "resume_state" / "resume_meta.json"
    write_json(rm_p, {"world_size": 8})
    (fast, widths), recs = _mk(8, 8, root_dir=rd_res8)
    assert fast is False
    assert recs["rc24"].width == 8
    assert widths["cmd"] == 8

    monkeypatch.delenv("CAF_FAST_SCHEDULE", raising=False)
    rd_res4 = tmp_path / "resume_w4"
    rm_p4 = rd_res4 / "slow" / "rc24" / "motion_42" / "resume_state" / "resume_meta.json"
    write_json(rm_p4, {"world_size": 4})
    (fast, widths), recs = _mk(16, 8, root_dir=rd_res4)
    assert fast is True
    assert recs["rc24"].width == 4
    assert widths == {"motion": 4, "cmd": 4, "csdw": 4}

    rd_done4 = tmp_path / "done_w4"
    rd_done4.mkdir(parents=True, exist_ok=True)
    (rd_done4 / "slow.pt").write_bytes(b"x")
    write_json(rd_done4 / "cluster_queue" / "slow_4" / "rc24_motion_42.done", {"outputs": {"slow.pt": 1}})
    (fast, widths), recs = _mk(16, 8, root_dir=rd_done4)
    assert fast is True
    assert recs["rc24"].width == 4


def test_run_mixed_two_node_wave2_no_idle_and_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(cluster, "slot_env", lambda ids, slot, base=None: {"CUDA_VISIBLE_DEVICES": ",".join(ids), "SLOT": str(slot)})
    q0 = _make_queue(tmp_path, [str(i) for i in range(8)])
    q1 = _make_queue(tmp_path, [str(i) for i in range(8)])

    rc_started = threading.Event()
    mg_started_during_rc = threading.Event()
    rc_release = threading.Event()
    running_counts = {"mg_during_rc": 0}
    lock = threading.Lock()

    def _mk_items(q_root):
        items = []

        def _rc_action(run):
            rc_started.set()
            assert mg_started_during_rc.wait(timeout=5.0)
            rc_release.wait(timeout=5.0)
            return [_touch_out(q_root, "slow/rc24/csdw_42/final.pt")]

        items.append(MixedJob(stage="slow_csdw_8", key="rc24_csdw_42", action=_rc_action, width=8))
        for i in range(4):
            def _mg_action(run, idx=i):
                if rc_started.is_set():
                    with lock:
                        running_counts["mg_during_rc"] += 1
                    mg_started_during_rc.set()
                time.sleep(0.05)
                return [_touch_out(q_root, f"slow/mg_{idx}/csdw_42/final.pt")]

            items.append(MixedJob(stage="slow_csdw_2", key=f"mg_{i}_csdw_42", action=_mg_action, width=2))
        return items

    errs = []

    def _run_node(q):
        try:
            q.run_mixed(_mk_items(tmp_path))
        except BaseException as exc:
            errs.append(exc)

    t0 = threading.Thread(target=_run_node, args=(q0,))
    t1 = threading.Thread(target=_run_node, args=(q1,))
    t0.start()
    assert rc_started.wait(timeout=5.0)
    t1.start()
    assert mg_started_during_rc.wait(timeout=5.0)
    rc_release.set()
    t0.join(timeout=10.0)
    t1.join(timeout=10.0)
    assert not errs
    assert running_counts["mg_during_rc"] >= 1
    assert (tmp_path / "cluster_queue" / "slow_csdw_8" / "rc24_csdw_42.done").is_file()
    for i in range(4):
        assert (tmp_path / "cluster_queue" / "slow_csdw_2" / f"mg_{i}_csdw_42.done").is_file()


def test_run_mixed_deps_lazy_digest_and_per_item_after(tmp_path, monkeypatch):
    monkeypatch.setattr(cluster, "slot_env", lambda ids, slot, base=None: {"CUDA_VISIBLE_DEVICES": ",".join(ids), "SLOT": str(slot)})
    q = _make_queue(tmp_path, ["0", "1", "2", "3"])
    cand_pt = tmp_path / "results" / "rc24" / "cand" / "Dynamic" / "fast_final.pt"
    after_calls = []
    digest_calls = []

    def _cand_action(run):
        time.sleep(0.05)
        return [_touch_out(tmp_path, "results/rc24/cand/Dynamic/fast_final.pt", b"new_weights")]

    def _post_digest():
        digest_calls.append(cand_pt.is_file())
        assert cand_pt.is_file()
        return cand_pt.read_bytes().decode()

    def _post_action(run):
        assert cand_pt.is_file()
        return [_touch_out(tmp_path, "results/rc24/motion_rpred/fast_final.pt", b"post")]

    def _mg_action(run):
        return [_touch_out(tmp_path, "results/Stack_D1/done.json", b"{}")]

    items = [
        MixedJob(stage="kitchen_train", key="cand_Dynamic", action=_cand_action, width=1),
        MixedJob(
            stage="kitchen_post_train",
            key="motion_rpred",
            action=_post_action,
            width=1,
            inputs_digest=_post_digest,
            deps=(("kitchen_train", "cand_Dynamic"),),
        ),
        MixedJob(
            stage="benchmark_train",
            key="Stack_D1",
            action=_mg_action,
            width=1,
            after=lambda k: after_calls.append(k),
        ),
    ]
    q.run_mixed(items)
    assert digest_calls and all(digest_calls)
    assert after_calls == ["Stack_D1"]
    assert (tmp_path / "cluster_queue" / "kitchen_post_train" / "motion_rpred.done").is_file()

    q2 = _make_queue(tmp_path, ["0", "1", "2", "3"], run_uuid="gen2")
    ext_ran = []

    def _ext_post(run):
        ext_ran.append(True)
        return [_touch_out(tmp_path, "results/rc24/diag_qfixed.json", b"{}")]

    q2.run_mixed(
        [
            MixedJob(
                stage="kitchen_post_train",
                key="diag_qfixed",
                action=_ext_post,
                width=1,
                deps=(("kitchen_train", "cand_Dynamic"),),
            )
        ]
    )
    assert ext_ran == [True]


def test_run_mixed_cycle_and_error_teardown(tmp_path, monkeypatch):
    monkeypatch.setattr(cluster, "slot_env", lambda ids, slot, base=None: {"CUDA_VISIBLE_DEVICES": ",".join(ids), "SLOT": str(slot)})
    q = _make_queue(tmp_path, ["0", "1"])
    with pytest.raises(ValueError, match="Cycle detected"):
        q.run_mixed(
            [
                MixedJob(stage="s", key="a", action=lambda r: [], deps=(("s", "b"),)),
                MixedJob(stage="s", key="b", action=lambda r: [], deps=(("s", "a"),)),
            ]
        )

    peer_started = threading.Event()
    joined_flag = threading.Event()

    def _fail(run):
        assert peer_started.wait(timeout=5.0)
        raise RuntimeError("boom")

    def _slow_peer(run):
        peer_started.set()
        time.sleep(0.15)
        joined_flag.set()
        return [_touch_out(tmp_path, "peer.txt")]

    with pytest.raises(RuntimeError, match="boom"):
        q.run_mixed(
            [
                MixedJob(stage="s", key="fail", action=_fail, width=1),
                MixedJob(stage="s", key="peer", action=_slow_peer, width=1),
            ]
        )
    assert joined_flag.is_set()
    assert q.stop.is_set()


def test_run_mixed_single_node_mixed_width_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(cluster, "slot_env", lambda ids, slot, base=None: {"CUDA_VISIBLE_DEVICES": ",".join(ids), "SLOT": str(slot)})
    q = _make_queue(tmp_path, [str(i) for i in range(8)])
    wide_active = threading.Event()
    narrow_overlap = threading.Event()
    wide_release = threading.Event()

    def _wide(run):
        wide_active.set()
        assert narrow_overlap.wait(timeout=5.0)
        wide_release.wait(timeout=5.0)
        return [_touch_out(tmp_path, "wide.pt")]

    def _narrow(run, idx):
        if wide_active.wait(timeout=1.0):
            narrow_overlap.set()
        time.sleep(0.05)
        return [_touch_out(tmp_path, f"narrow_{idx}.pt")]

    items = [
        MixedJob(stage="slow_4", key="rc24_csdw_42", action=_wide, width=4),
        MixedJob(stage="slow_2", key="mg_0_csdw_42", action=lambda r: _narrow(r, 0), width=2),
        MixedJob(stage="slow_2", key="mg_1_csdw_42", action=lambda r: _narrow(r, 1), width=2),
    ]
    t = threading.Thread(target=lambda: q.run_mixed(items))
    t.start()
    assert narrow_overlap.wait(timeout=5.0)
    wide_release.set()
    t.join(timeout=10.0)
    assert (tmp_path / "cluster_queue" / "slow_4" / "rc24_csdw_42.done").is_file()
    assert (tmp_path / "cluster_queue" / "slow_2" / "mg_0_csdw_42.done").is_file()
    assert (tmp_path / "cluster_queue" / "slow_2" / "mg_1_csdw_42.done").is_file()


def _seed_fake_packs(root, recipes):
    from caf_vla.robocasa_adapter import tasks_for_mode

    for t, r in recipes.items():
        r.pack.mkdir(parents=True, exist_ok=True)
        for fn in ("rgb.npy", "episode_offsets.npy", "fit_256.hdf5", "holdout_256.hdf5", "csdw_weights_gamma0p37.npz"):
            (r.pack / fn).write_bytes(b"stub")
        tasks = list(tasks_for_mode(t)) if r.rc else [t]
        n_views = 3 if r.rc else 2
        act_dim = int(r.mode[:-1])
        write_json(
            r.pack / "manifest.json",
            {
                "trajectory_sha256": "a" * 64,
                "action_dim": act_dim,
                "num_views": n_views,
                "tasks": tasks,
                "robot_names": [r.robot],
                "num_valid_transitions_by_task": {tn: 16000 for tn in tasks},
                "hardware_egl_verified": True,
            },
        )
        b1_diag = {r.robot: {"b1_arm_active_only": True, "norm_arm_active_only": True}} if act_dim == 12 else {}
        write_json(r.pack / "fit_stats_singletask.json", {"schema_version": 63, "b1_diagnostics": b1_diag})


def _make_fake_run_attempt(root):
    def _fake_attempt(cmd, env, log, stop, lease):
        args = list(cmd.args)
        mod = cmd.module
        if mod == "scripts.init_action_head":
            out = Path(args[args.index("--out_pt") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"init_head")
        elif mod == "caf_vla.train_stage1_slow":
            out_dir = Path(args[args.index("--output_dir") + 1])
            steps = int(args[args.index("--max_steps_override") + 1])
            seed = int(args[args.index("--seed") + 1])
            target_type = args[args.index("--target_type") + 1]
            use_csdw = "--use_csdw_weights" in args
            ckpt = out_dir / "checkpoints" / f"steps_{steps}_pytorch_model.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(f"slow:{out_dir.name}:{steps}".encode())
            write_json(
                out_dir / "TRAINING_COMPLETE.json",
                {
                    "successful_steps": steps,
                    "max_steps": steps,
                    "seed": seed,
                    "target_type": target_type,
                    "allow_tf32": False,
                    "use_csdw_weights": use_csdw,
                    "smoke_run": False,
                    "final_ckpt_sha256": cluster.sha256_file(ckpt),
                },
            )
        elif mod == "caf_vla.spindle":
            out_dir = Path(args[args.index("--output_dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            for rob in ("Panda", "PandaOmron"):
                (out_dir / f"{rob}.pt").write_bytes(b"spindle")
        elif mod == "caf_vla.cache_builder":
            out_h5 = Path(args[args.index("--out_h5") + 1])
            out_h5.parent.mkdir(parents=True, exist_ok=True)
            out_h5.write_bytes(b"cache")
            if out_h5.suffix == ".npy":
                out_h5.with_suffix(".json").write_text("{}", encoding="utf-8")
            else:
                out_h5.with_suffix(".c1.json").write_text("{}", encoding="utf-8")
        elif mod == "caf_vla.train_stage2_fast":
            out_dir = Path(args[args.index("--output_dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "STAGE2_COMPLETE.json").write_text("{}", encoding="utf-8")
            (out_dir / "fast_final.pt").write_bytes(b"fast")
            if "--save_peak10_milestones" in args:
                for j in range(9):
                    (out_dir / f"fast_peak_{j}.pt").write_bytes(b"pk")
            if "--save_swa_soup" in args:
                (out_dir / "fast_soup.pt").write_bytes(b"soup")
        elif mod == "caf_vla.a2c2_adapter":
            out_dir = Path(args[args.index("--output_dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "final.pt").write_bytes(b"a2c2")
            if "--save_peak10_milestones" in args:
                for j in range(9):
                    (out_dir / f"peak_{j}.pt").write_bytes(b"pk")
        elif mod in ("scripts.fit_qfixed", "scripts.diag_parity"):
            out_j = Path(args[args.index("--out_json") + 1])
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text("{}", encoding="utf-8")
        else:
            raise AssertionError(f"Unexpected module {mod}")

    return _fake_attempt


@pytest.mark.parametrize("fast_env,exp_fast,exp_rc_w", [("1", True, 8), ("0", False, 4)])
def test_run_experiment_train_only_fast_schedule_and_fallback(tmp_path, monkeypatch, fast_env, exp_fast, exp_rc_w):
    monkeypatch.setenv("CAF_FAST_SCHEDULE", fast_env)
    monkeypatch.setattr(pipeline, "require_space", lambda *a, **k: None)
    monkeypatch.setattr(cluster, "slot_env", lambda ids, slot, base=None: {"CUDA_VISIBLE_DEVICES": ",".join(ids), "SLOT": str(slot)})
    monkeypatch.setattr(cluster, "_run_attempt", _make_fake_run_attempt(tmp_path))

    root = tmp_path / f"run_{fast_env}"
    raw = tmp_path / "raw"
    recipes = {
        "Stack_D1": pipeline.Recipe(root, raw, "Stack_D1", 6000, "7d", 2, "Panda"),
        "rc24": pipeline.Recipe(root, raw, "rc24", 75000, "12d", 4, "PandaOmron", fast_steps=120000),
    }
    _seed_fake_packs(root, recipes)
    q = _make_queue(root, [str(i) for i in range(8)])
    sync = cluster.HuggingFaceResultsSync(root, f"t_{fast_env}", enabled=False, primary=True)
    args = SimpleNamespace(
        rc_mode="rc24",
        rc_action_mode="12d",
        rc_include_csdw=True,
        train_only=True,
        eval_deferred=False,
        smoke=False,
        mg_only=False,
        track_c=False,
        gpus=16,
        candidates="Dynamic,Base",
        champion=None,
        include_offline_calib_ablation=True,
        eval_non_primary_pool="dev50",
        prune_archived_slow=False,
        offline_assets=True,
    )
    mixed_calls = []
    orig_mixed = q.run_mixed

    def _spy_mixed(items):
        mixed_calls.append([(it.stage, it.key, it.width) for it in items])
        return orig_mixed(items)

    monkeypatch.setattr(q, "run_mixed", _spy_mixed)
    pipeline.run_experiment(args, recipes, q, sync, tmp_path)

    man = read_json(root / "train_only_manifest.json")
    assert man["fast_schedule"] is exp_fast
    assert man["rc_slow_width"] == exp_rc_w
    assert (root / "cluster_queue" / f"slow_{exp_rc_w}" / "rc24_motion_42.done").is_file()
    assert (root / "cluster_queue" / f"slow_{exp_rc_w}" / "rc24_cmd_42.done").is_file()
    assert (root / "cluster_queue" / f"slow_csdw_{exp_rc_w}" / "rc24_csdw_42.done").is_file()
    assert (root / "cluster_queue" / "slow_2" / "Stack_D1_motion_42.done").is_file()
    assert (root / "cluster_queue" / "slow_csdw_2" / "Stack_D1_csdw_42.done").is_file()
    assert (root / "cluster_queue" / "benchmark_train" / "Stack_D1.done").is_file()
    assert (root / "cluster_queue" / "kitchen_train" / "cand_Dynamic.done").is_file()
    assert (root / "cluster_queue" / "kitchen_post_train" / "motion_rpred.done").is_file()
    assert not (root / "features" / "rc24" / "motion_42" / "anchor.h5").exists()
    assert not (root / "features" / "rc24" / "motion_42" / "wrist.npy").exists()
    assert not (root / "features" / "rc24" / "cmd_42" / "anchor.h5").exists()
    assert not (root / "features" / "rc24" / "cmd_42" / "wrist.npy").exists()
    if exp_fast:
        assert len(mixed_calls) == 4
        assert ("slow_8", "rc24_motion_42", 8) in mixed_calls[0]
        assert ("slow_2", "Stack_D1_motion_42", 2) in mixed_calls[0]
        assert ("kitchen_caches", "motion_42", 1) in mixed_calls[1]
        assert ("benchmark_train", "Stack_D1", 1) in mixed_calls[1]
        assert ("kitchen_train", "a2c2", 1) in mixed_calls[2]
        assert ("kitchen_post_train", "motion_rpred", 1) in mixed_calls[2]
        assert ("slow_csdw_8", "rc24_csdw_42", 8) in mixed_calls[3]
        assert ("slow_csdw_2", "Stack_D1_csdw_42", 2) in mixed_calls[3]
    else:
        assert mixed_calls == []


def test_snapshot_concurrent_request_sweep_and_backoff_and_launch_adoption(tmp_path, monkeypatch):
    monkeypatch.setattr(cluster, "slot_env", lambda ids, slot, base=None: {"CUDA_VISIBLE_DEVICES": ",".join(ids), "SLOT": str(slot)})
    root = tmp_path / "sweep_race"
    q = _make_queue(root, [str(i) for i in range(8)])
    sync = cluster.HuggingFaceResultsSync(root, "race", enabled=False, primary=True)

    items = [
        MixedJob(
            stage="slow_2",
            key=f"job_{i}",
            action=(lambda _run, idx=i: [_touch_out(root, f"out_{idx}.pt")]),
            width=1,
            after=(lambda _k: sync.request_sweep(q, lambda: None)),
        )
        for i in range(16)
    ]
    q.run_mixed(items)
    sync.wait_for_sweep()
    assert sync.fatal is None

    rd_l = tmp_path / "launch_adopt"
    write_json(rd_l / "cluster_queue" / "launch.json", {"fast_schedule": True})
    monkeypatch.setenv("CAF_FAST_SCHEDULE", "0")
    args = SimpleNamespace(train_only=True, smoke=False, eval_deferred=False, mg_only=False, gpus=16)
    recs = {
        "Stack_D1": pipeline.Recipe(rd_l, rd_l / "raw", "Stack_D1", 6000, "7d", 2, "Panda"),
        "rc24": pipeline.Recipe(rd_l, rd_l / "raw", "rc24", 75000, "12d", 4, "PandaOmron"),
    }
    fast, widths = pipeline._resolve_train_only_schedule(args, rd_l, recs, 8)
    assert fast is True and widths == {"motion": 8, "cmd": 8, "csdw": 8}

    rd_mix = tmp_path / "mixed_done"
    rd_mix.mkdir(parents=True, exist_ok=True)
    (rd_mix / "slow.pt").write_bytes(b"x")
    write_json(rd_mix / "cluster_queue" / "slow_4" / "rc24_motion_42.done", {"outputs": {"slow.pt": 1}})
    write_json(rd_mix / "slow" / "rc24" / "cmd_42" / "resume_state" / "resume_meta.json", {"world_size": 8})
    monkeypatch.delenv("CAF_FAST_SCHEDULE", raising=False)
    recs_m = {
        "Stack_D1": pipeline.Recipe(rd_mix, rd_mix / "raw", "Stack_D1", 6000, "7d", 2, "Panda"),
        "rc24": pipeline.Recipe(rd_mix, rd_mix / "raw", "rc24", 75000, "12d", 4, "PandaOmron"),
    }
    fast_m, widths_m = pipeline._resolve_train_only_schedule(args, rd_mix, recs_m, 8)
    assert fast_m is True
    assert widths_m["motion"] == 4
    assert widths_m["cmd"] == 8
    assert widths_m["csdw"] == 8

    with pytest.raises(ValueError, match="incompatible with local_gpus"):
        pipeline._resolve_train_only_schedule(args, rd_mix, dict(recs_m), 4)

    root_b = tmp_path / "backoff"
    qb = _make_queue(root_b, ["0", "1"])
    claim_calls = {"n": 0}
    orig_claim = cluster.claim

    from contextlib import contextmanager

    @contextmanager
    def _flaky_claim(path, **kw):
        claim_calls["n"] += 1
        if claim_calls["n"] == 1:
            yield False
            return
        with orig_claim(path, **kw) as acq:
            yield acq

    monkeypatch.setattr(cluster, "claim", _flaky_claim)
    qb.run_mixed([MixedJob(stage="s", key="k", action=lambda r: [_touch_out(root_b, "ok.pt")], width=1)])
    assert claim_calls["n"] == 2


def test_codex_p0_p1_p2_guards(tmp_path, monkeypatch):
    rd_lock = tmp_path / "rc_widths_lock"
    write_json(
        rd_lock / "cluster_queue" / "launch.json",
        {"fast_schedule": True, "rc_job_widths": {"motion": 4, "cmd": 4, "csdw": 4}},
    )
    args16 = SimpleNamespace(train_only=True, smoke=False, eval_deferred=False, mg_only=False, gpus=16)
    recs_lock = {
        "Stack_D1": pipeline.Recipe(rd_lock, rd_lock / "raw", "Stack_D1", 6000, "7d", 2, "Panda"),
        "rc24": pipeline.Recipe(rd_lock, rd_lock / "raw", "rc24", 75000, "12d", 4, "PandaOmron"),
    }
    fast_l, widths_l = pipeline._resolve_train_only_schedule(args16, rd_lock, recs_lock, 8)
    assert fast_l is True
    assert widths_l == {"motion": 4, "cmd": 4, "csdw": 4}
    assert recs_lock["rc24"].width == 4

    rd_non8 = tmp_path / "topo_4x2"
    args_4x2 = SimpleNamespace(train_only=True, smoke=False, eval_deferred=False, mg_only=False, gpus=8)
    recs_4x2 = {
        "Stack_D1": pipeline.Recipe(rd_non8, rd_non8 / "raw", "Stack_D1", 6000, "7d", 2, "Panda"),
        "rc24": pipeline.Recipe(rd_non8, rd_non8 / "raw", "rc24", 75000, "12d", 4, "PandaOmron"),
    }
    fast_4x2, widths_4x2 = pipeline._resolve_train_only_schedule(args_4x2, rd_non8, recs_4x2, 2)
    assert fast_4x2 is False
    assert widths_4x2 == {"motion": 2, "cmd": 2, "csdw": 2}
    assert recs_4x2["rc24"].width == 2

    monkeypatch.delenv("CAF_SKIP_DISK_CHECK", raising=False)
    monkeypatch.setattr(pipeline, "require_space", lambda *a: (_ for _ in ()).throw(RuntimeError("low disk")))
    pipeline._soft_require_space(tmp_path, 500, primary=True, hard_floor_gib=50, warn_only=True)
    with pytest.raises(RuntimeError, match="low disk"):
        pipeline._soft_require_space(tmp_path, 500, primary=True, hard_floor_gib=50, warn_only=False)

    r_off = pipeline.Recipe(tmp_path / "off_rest", tmp_path / "raw", "Stack_D1", 6000, "7d", 2, "Panda")
    arch_p = r_off.ckpt("motion", 42).with_suffix(".archived.json")
    write_json(arch_p, {"sha256": "0" * 64, "remote": "x"})
    sync_off = cluster.HuggingFaceResultsSync(r_off.root, "off", enabled=False, primary=True, warn_only_space=True)
    with pytest.raises(FileNotFoundError, match="remote restore is disabled"):
        pipeline.train_slow(r_off, "motion", 42, sync_off, lambda c: None)

    for k in ("CAF_ATTEMPT_ID", "ARNOLD_TRIAL_ID", "ARNOLD_JOB_ID", "BYTED_JOB_ID", "MLP_TASK_ID", "VOLCANO_JOB_NAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "99123")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "2")
    assert pipeline._current_job_id() == "99123_r2"

    a_off = pipeline.parse_args(["--gpus", "8", "--train-only", "--no-include-offline-calib-ablation"])
    assert a_off.include_offline_calib_ablation is False
    a_on = pipeline.parse_args(["--gpus", "8", "--train-only"])
    assert a_on.include_offline_calib_ablation is True

    big_log = tmp_path / "big.log"
    lines = [f"line-{i:06d}-" + ("x" * 120) + "\n" for i in range(1500)]
    big_log.write_text("".join(lines), encoding="utf-8")
    assert cluster._read_tail_lines(big_log, max_lines=200, chunk_size=4096) == "".join(lines[-200:])

    q_safe = _make_queue(tmp_path / "no_self_kill", ["0"])
    sync_off2 = cluster.HuggingFaceResultsSync(q_safe.root, "nosk", enabled=False, primary=True)
    sync_off2.request_sweep(q_safe, lambda: (_ for _ in ()).throw(OSError("transient nas")))
    assert not q_safe.stop.is_set()
    assert sync_off2.fatal is None

    lost_events = []
    utime_calls = {"n": 0}
    orig_utime = os.utime

    def _flaky_utime(p, times=None, *a, **kw):
        utime_calls["n"] += 1
        if utime_calls["n"] <= 3:
            raise OSError("transient stale nfs handle")
        return orig_utime(p, times, *a, **kw)

    monkeypatch.setattr(os, "utime", _flaky_utime)
    with cluster.claim(tmp_path / "flaky.claim", stale_after=60, interval=0.05, on_lost=lambda: lost_events.append(1)) as lse:
        assert lse
        deadline = time.monotonic() + 3.0
        while utime_calls["n"] < 4 and time.monotonic() < deadline:
            time.sleep(0.05)
    assert utime_calls["n"] >= 4
    assert not lost_events

    class _SimClock:
        def __init__(self):
            self.now = 0.0

        def is_set(self):
            return self.now > 700.0

        def wait(self, dt):
            self.now += float(dt)
            return False

    q_w = _make_queue(tmp_path / "watcher_oserr", ["0"], run_uuid="u_watch")
    write_json(q_w.control / "launch.json", {})
    clk = _SimClock()
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: clk.now)
    monkeypatch.setattr(pipeline, "read_json", lambda *a, **kw: (_ for _ in ()).throw(OSError("persistent nas fail")))
    pipeline.watch_cancellation(q_w, clk, is_helper=True)
    assert q_w.stop.is_set()
    assert 600.0 < clk.now <= 605.0

    monkeypatch.undo()
    empty_done = tmp_path / "empty.done"
    write_json(empty_done, {"outputs": {}})
    assert pipeline._valid_done_marker(empty_done) is False
    nonempty_done = tmp_path / "ok.done"
    write_json(nonempty_done, {"outputs": {"a.pt": 1}})
    assert pipeline._valid_done_marker(nonempty_done) is False
    (tmp_path / "a.pt").write_bytes(b"x")
    assert pipeline._valid_done_marker(nonempty_done) is True

    p_root = tmp_path / "packs_priority"
    data_d = p_root / "ds"
    (data_d / "packs_v63" / "mg12").mkdir(parents=True)
    (p_root / "packs_v63" / "v63_hw_egl_256" / "mg12").mkdir(parents=True)
    (p_root / "packs_v63" / "v63_hw_egl_256" / "rc24_shards").mkdir(parents=True)
    monkeypatch.delenv("CAF_PACKS_ARCHIVE_DIR", raising=False)
    assert pipeline._find_packs_archive_dir(data_d, require_rc=True) == p_root / "packs_v63" / "v63_hw_egl_256"
    assert pipeline._find_packs_archive_dir(data_d, require_rc=False) == data_d / "packs_v63"


def test_v27_multinode_nas_schedule_and_done_guards(tmp_path, monkeypatch):
    from scripts import assemble_packs

    q = _make_queue(tmp_path / "barrier_retry", ["0"], run_uuid="old")
    write_json(
        q.control / "launch.json",
        {
            "run_uuid": "new_u",
            "contract_sha": q.contract_sha,
            "launch_mode": "train_only",
            "fast_schedule": False,
            "rc_job_widths": {"motion": 4, "cmd": 4, "csdw": 4},
            "selected_candidate": "all",
            "include_offline_calib": False,
            "eval_non_primary_pool": "dev50",
        },
    )
    orig_read = pipeline.read_json
    calls = {"n": 0}

    def flaky_read(p):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OSError(5, "transient NAS error")
        if calls["n"] == 3:
            return []
        return orig_read(p)

    monkeypatch.setattr(pipeline, "read_json", flaky_read)
    def _write_ready_soon():
        time.sleep(0.15)
        j = q.control / "join_1.json"
        for _ in range(160):
            if j.is_file():
                jd = orig_read(j)
                write_json(
                    q.control / "ready.json",
                    {
                        "run_uuid": "new_u",
                        "contract_sha": q.contract_sha,
                        "launch_mode": "train_only",
                        "selected_candidate": "all",
                        "include_offline_calib": False,
                        "eval_non_primary_pool": "dev50",
                        "assets_verified": True,
                        "participants": {"1": jd["nonce"]},
                    },
                )
                return
            time.sleep(0.05)

    t_rdy = threading.Thread(target=_write_ready_soon, daemon=True)
    t_rdy.start()
    active_doc = pipeline.generation_barrier(
        q, 1, 2, timeout=8, launch_mode="train_only", selected_candidate="all"
    )
    t_rdy.join(timeout=2)
    assert isinstance(active_doc, dict) and active_doc["rc_job_widths"] == {"motion": 4, "cmd": 4, "csdw": 4}

    args = SimpleNamespace(train_only=True, smoke=False, eval_deferred=False, mg_only=False, gpus=16)
    recs = {"rc24": pipeline.Recipe(tmp_path / "barrier_retry", tmp_path / "raw", "rc24", 75000, "12d", 4, "PandaOmron")}
    monkeypatch.setenv("CAF_FAST_SCHEDULE", "1")
    monkeypatch.setattr(pipeline, "read_json", lambda *a, **kw: (_ for _ in ()).throw(OSError(5, "nas down")))
    with pytest.raises(RuntimeError, match="Failed to read verified cluster launch schedule"):
        pipeline._resolve_train_only_schedule(args, tmp_path / "barrier_retry", dict(recs), 8)
    fast_v, widths_v = pipeline._resolve_train_only_schedule(
        args, tmp_path / "barrier_retry", dict(recs), 8, verified_launch=active_doc, expected_run_uuid="new_u"
    )
    assert fast_v is False and widths_v == {"motion": 4, "cmd": 4, "csdw": 4}

    monkeypatch.setattr(pipeline, "read_json", orig_read)
    rm_conflict = tmp_path / "barrier_retry" / "slow" / "rc24" / "motion_42" / "resume_state" / "resume_meta.json"
    write_json(rm_conflict, {"world_size": 8})
    with pytest.raises(ValueError, match="conflicting with cluster launch"):
        pipeline._resolve_train_only_schedule(
            args, tmp_path / "barrier_retry", dict(recs), 8, verified_launch=active_doc, expected_run_uuid="new_u"
        )

    class _Clk:
        now = 0.0
        def is_set(self): return self.now > 700.0
        def wait(self, dt): self.now += float(dt); return False

    q_bad_done = _make_queue(tmp_path / "bad_done_watch", ["0"], run_uuid="u_bad")
    write_json(q_bad_done.control / "launch.json", {})
    (q_bad_done.control / "done_u_bad.json").write_text("{truncated", encoding="utf-8")
    clk2 = _Clk()
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: clk2.now)
    monkeypatch.setattr(pipeline, "read_json", lambda *a, **kw: (_ for _ in ()).throw(OSError(5, "nas err")))
    pipeline.watch_cancellation(q_bad_done, clk2, is_helper=True)
    assert q_bad_done.stop.is_set() and 600.0 < clk2.now <= 605.0

    monkeypatch.undo()
    nested = tmp_path / "nested_packs"
    (nested / "packs_v63" / "mg12").mkdir(parents=True)
    (nested / "packs_v63" / "v63_hw_egl_256" / "mg12").mkdir(parents=True)
    (nested / "packs_v63" / "v63_hw_egl_256" / "rc24_shards").mkdir(parents=True)
    picked = pipeline._find_packs_archive_dir(nested, require_rc=True)
    assert picked == nested / "packs_v63" / "v63_hw_egl_256"
    assert assemble_packs._resolve_archive_root(nested / "packs_v63") == nested / "packs_v63" / "v63_hw_egl_256"


def test_round2_real_lease_no_deadlock_and_strict_publish_and_retire(tmp_path, monkeypatch):
    import contextlib
    from caf_vla import train_stage1_slow as slow_mod
    from scripts import cluster

    out_dir = tmp_path / "slow_out"
    out_dir.mkdir()
    ctrl_dir = tmp_path / "ctrl"
    ctrl_dir.mkdir()
    claim_p = ctrl_dir / "job.claim"

    class _FakeAcc:
        is_main_process = True

        def __init__(self, include_rng1=True):
            self.include_rng1 = include_rng1

        def wait_for_everyone(self):
            pass

        def save_state(self, dst):
            p = Path(dst)
            (p / "custom_checkpoint_0.pkl").write_bytes(b"sched")
            (p / "random_states_0.pkl").write_bytes(b"rng0")
            if self.include_rng1:
                (p / "random_states_1.pkl").write_bytes(b"rng1")
            sub = p / "global_step2000"
            sub.mkdir(exist_ok=True)
            (sub / "mp_rank_00_model_states.pt").write_bytes(b"model")
            (sub / "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt").write_bytes(b"opt0")
            (sub / "bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt").write_bytes(b"opt1")

    monkeypatch.setattr(slow_mod, "host_save_lock", lambda: contextlib.nullcontext())
    if os.name == "nt":
        monkeypatch.setattr(slow_mod, "_sync_file", lambda p: None)
        monkeypatch.setattr(Path, "symlink_to", lambda self, target, target_is_directory=False: self.write_text(str(target), encoding="utf-8"))

        def _nt_managed_target(link, *, retries=3, retry_delay=0.2):
            if not link.is_file():
                return None
            return (link.parent / link.read_text(encoding="utf-8").strip()).resolve()

        monkeypatch.setattr(slow_mod, "_managed_resume_target", _nt_managed_target)

    errors = []

    def _run_leased_cycle():
        try:
            with cluster.claim(claim_p) as lease:
                assert lease is not None
                monkeypatch.setenv("CAF_JOB_LEASE", lease.identity())
                meta1 = {"world_size": 2, "successful_steps": 2000, "attempted_steps": 2000, "skipped_steps": 0}
                slow_mod.save_resume(_FakeAcc(True), out_dir, dict(meta1))
                slot1 = slow_mod.discover_resume_state(out_dir, resume_save_every_steps=2000)
                assert slot1 is not None and slot1.is_dir()

                partial = out_dir / ".resume-interrupted-step4000"
                partial.mkdir()
                (partial / slow_mod._RESUME_STAGING_MARKER).write_text(partial.name, encoding="utf-8")
                (partial / "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt").write_bytes(b"partial_opt")
                slow_mod.retire_interrupted_saves(out_dir, protected_slot=slot1)
                assert not partial.exists() and slot1.is_dir()

                with pytest.raises(RuntimeError, match="random_states_1.pkl"):
                    slow_mod.save_resume(_FakeAcc(False), out_dir, dict(meta1, successful_steps=4000))
                assert slow_mod._managed_resume_target(out_dir / "resume_state") == slot1.resolve() and slot1.is_dir()

                meta2 = {"world_size": 2, "successful_steps": 4000, "attempted_steps": 4000, "skipped_steps": 0}
                slow_mod.save_resume(_FakeAcc(True), out_dir, dict(meta2))
                slot2 = slow_mod.discover_resume_state(out_dir, resume_save_every_steps=2000)
                assert slot2 is not None and slot2 != slot1 and (not slot1.exists())

                (out_dir / "TRAINING_COMPLETE.json").write_text("{}", encoding="utf-8")
                with cluster.job_fence():
                    slow_mod.discard_resume(out_dir)
                assert not (out_dir / "resume_state").exists() and (not slot2.exists())
        except BaseException as exc:
            errors.append(exc)

    th = threading.Thread(target=_run_leased_cycle, daemon=True)
    th.start()
    th.join(timeout=15.0)
    assert not th.is_alive(), "Deadlock detected in leased save_resume/discard_resume cycle"
    if errors:
        raise errors[0]

    neg_dir = tmp_path / "nas_neg_cache"
    neg_dir.mkdir()
    hidden = neg_dir / ".resume-hidden-valid"
    hidden.mkdir()
    (hidden / slow_mod._RESUME_STAGING_MARKER).write_text(hidden.name, encoding="utf-8")
    opt_p = hidden / "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt"
    opt_p.write_bytes(b"precious_opt")
    slow_mod.retire_interrupted_saves(neg_dir, protected_slot=None)
    assert opt_p.is_file()
    slow_mod.retire_interrupted_saves(neg_dir, protected_slot=hidden)
    assert opt_p.is_file()

    ddp_slot = tmp_path / "ddp_bad"
    ddp_slot.mkdir()
    (ddp_slot / "custom_checkpoint_0.pkl").write_bytes(b"sched")
    (ddp_slot / "random_states_0.pkl").write_bytes(b"rng0")
    (ddp_slot / "optimizer.bin").write_bytes(b"opt")
    with pytest.raises(RuntimeError, match="missing model or optimizer"):
        slow_mod._validate_resume_slot_files(
            ddp_slot,
            {"slot_files": ["custom_checkpoint_0.pkl", "random_states_0.pkl", "optimizer.bin"]},
            expected_world_size=1,
            no_deepspeed=True,
        )

    bad_done_root = tmp_path / "bad_done_root"
    bad_done = bad_done_root / "control" / "stage" / "job.done"
    bad_done.parent.mkdir(parents=True)
    bad_done.write_text("[]", encoding="utf-8")
    assert cluster.verify_job_outputs(bad_done) is False

    rc_only = tmp_path / "rc_only_data"
    (rc_only / "packs_v63" / "rc24_shards").mkdir(parents=True)
    assert pipeline._find_packs_archive_dir(rc_only, require_rc=False, require_mg=True) is None
    assert pipeline._find_packs_archive_dir(rc_only, require_rc=True, require_mg=False) == rc_only / "packs_v63"







