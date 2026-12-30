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
@pytest.mark.parametrize("fresh,coschedule", [(False, False), (True, False), (True, True)])
def test_run_experiment_train_only_fast_schedule_and_fallback(tmp_path, monkeypatch, fast_env, exp_fast, exp_rc_w, fresh, coschedule):
    monkeypatch.setenv("CAF_COSCHEDULE_CSDW", "1" if coschedule else "0")
    monkeypatch.setenv("CAF_FRESH_INPUTS", "1" if fresh else "0")
    monkeypatch.setenv("CAF_FAST_SCHEDULE", fast_env)
    monkeypatch.setattr(pipeline, "require_space", lambda *a, **k: None)
    monkeypatch.setattr(cluster, "slot_env", lambda ids, slot, base=None: {"CUDA_VISIBLE_DEVICES": ",".join(ids), "SLOT": str(slot)})

    root = tmp_path / f"run_{fast_env}"
    raw = tmp_path / "raw"
    recipes = {
        "Stack_D1": pipeline.Recipe(root, raw, "Stack_D1", 6000, "7d", 2, "Panda"),
        "rc24": pipeline.Recipe(root, raw, "rc24", 75000, "12d", 4, "PandaOmron", fast_steps=120000),
    }
    _seed_fake_packs(root, recipes)
    q = _make_queue(root, [str(i) for i in range(8)])
    sync = cluster.HuggingFaceResultsSync(root, f"t_{fast_env}", enabled=False, primary=True)
    fake_attempt = _make_fake_run_attempt(tmp_path)
    cmd_fast_started = threading.Event()
    motion_fast_started = threading.Event()
    mg_benchmark_active = threading.Event()
    cmd_cache_done = q.control / "kitchen_caches" / "cmd_42.done"
    motion_cache_done = q.control / "kitchen_caches" / "motion_42.done"
    primary_fast_done = q.control / "kitchen_train" / "cand_Dynamic.done"
    original_benchmark_train = pipeline.benchmark_train

    def controlled_benchmark_train(*args):
        mg_benchmark_active.set()
        assert motion_fast_started.wait(timeout=15), "RC motion Fast did not start while MG training was active"
        return original_benchmark_train(*args)

    def controlled_attempt(cmd, env, log, stop, lease):
        if exp_fast:
            stage = log.parent.name
            if stage == "kitchen_caches" and log.stem == "motion_42":
                assert cmd_fast_started.wait(timeout=15), "RC cmd Fast waited for the unrelated motion cache"
            if stage == "kitchen_train" and log.stem == "a2c2":
                assert cmd_cache_done.is_file()
                assert not motion_cache_done.is_file()
                cmd_fast_started.set()
            if stage == "kitchen_train" and log.stem == "cand_Dynamic":
                assert motion_cache_done.is_file()
                assert mg_benchmark_active.wait(timeout=15)
                assert not (q.control / "benchmark_train" / "Stack_D1.done").is_file()
                motion_fast_started.set()
            if stage == "kitchen_post_train":
                assert motion_cache_done.is_file()
                assert primary_fast_done.is_file()
        return fake_attempt(cmd, env, log, stop, lease)

    if exp_fast:
        monkeypatch.setattr(pipeline, "benchmark_train", controlled_benchmark_train)
    monkeypatch.setattr(cluster, "_run_attempt", controlled_attempt)
    args = SimpleNamespace(
        rc_mode="rc24",
        rc_action_mode="12d",
        rc_include_csdw=True,
        local_only=fresh,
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
    released = []
    pipeline.run_experiment(args, recipes, q, sync, tmp_path, enter_fast=lambda: released.append(len(mixed_calls)))
    assert released == [2 if exp_fast and coschedule else int(exp_fast)]

    assert (q.control / "heads").exists() is not fresh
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
        assert cmd_fast_started.is_set() and motion_fast_started.is_set()
        assert len(mixed_calls) == (2 if coschedule else 3)
        if coschedule:
            assert mixed_calls[1][0] == ("slow_csdw_8", "rc24_csdw_42", 8)
            assert man["wave_order"] == "core_stage1_then_stage2_with_csdw"
        assert ("slow_8", "rc24_motion_42", 8) in mixed_calls[0]
        assert ("slow_2", "Stack_D1_motion_42", 2) in mixed_calls[0]
        assert ("kitchen_caches", "motion_42", 1) in mixed_calls[1]
        assert ("benchmark_train", "Stack_D1", 1) in mixed_calls[1]
        assert ("kitchen_train", "a2c2", 1) in mixed_calls[1]
        assert ("kitchen_post_train", "motion_rpred", 1) in mixed_calls[1]
        assert ("slow_csdw_8", "rc24_csdw_42", 8) in mixed_calls[-1]
        assert ("slow_csdw_2", "Stack_D1_csdw_42", 2) in mixed_calls[-1]

        legacy_primary_done = q.control / "kitchen_motion_42_train" / primary_fast_done.name
        legacy_primary_done.parent.mkdir()
        primary_fast_done.rename(legacy_primary_done)
        qfixed = recipes["rc24"].out / "qfixed.json"
        assert qfixed.read_bytes() == b"{}"
        qfixed.write_bytes(b"[]")
        resumed_queue = _make_queue(root, q.ids, run_uuid="gen2")
        resumed_calls = []

        def resumed_attempt(cmd, env, log, stop, lease):
            resumed_calls.append((log.parent.name, log.stem))
            if log.parent.name == "kitchen_post_train":
                assert read_json(motion_cache_done)["run_uuid"] == resumed_queue.run_uuid
                assert cluster.verify_job_outputs(legacy_primary_done, resumed_queue.contract_sha)
            return fake_attempt(cmd, env, log, stop, lease)

        monkeypatch.setattr(cluster, "_run_attempt", resumed_attempt)
        pipeline.run_experiment(args, recipes, resumed_queue, sync, tmp_path)
        assert resumed_calls == [
            ("kitchen_caches", "motion_42"),
            ("kitchen_caches", "motion_42"),
            ("kitchen_post_train", "diag_qfixed"),
        ]
        assert qfixed.read_bytes() == b"{}"
        assert read_json(cmd_cache_done)["run_uuid"] == q.run_uuid
        assert not (root / "features" / "rc24" / "motion_42" / "wrist.npy").exists()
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
                try:
                    jd = orig_read(j)
                except OSError as exc:
                    if not pipeline._is_barrier_json_read_transient(exc):
                        raise
                    time.sleep(0.05)
                    continue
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
            import torch

            p = Path(dst)
            (p / "latest").write_text("pytorch_model", encoding="utf-8")
            step = 4000 if (out_dir / "resume_state").exists() else 2000
            torch.save({"last_epoch": step, "base_lrs": [1e-4]}, p / "custom_checkpoint_0.pkl")
            torch.save(slow_mod._snapshot_rng_state(), p / "random_states_0.pkl")
            if self.include_rng1:
                torch.save(slow_mod._snapshot_rng_state(), p / "random_states_1.pkl")
            sub = p / "pytorch_model"
            sub.mkdir(exist_ok=True)
            torch.save({"module": {}}, sub / "mp_rank_00_model_states.pt")
            for rank in range(2):
                torch.save({"step": step}, sub / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")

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
    with pytest.raises(RuntimeError, match="missing model state files"):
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


def _write_valid_real_ds_slot(slot: Path, *, ws: int = 2, include_v2: bool = False, include_latest: bool = True):
    import torch
    from caf_vla import train_stage1_slow as slow_mod

    slot.mkdir(parents=True, exist_ok=True)
    files = []
    if include_latest:
        (slot / "latest").write_text("pytorch_model", encoding="utf-8")
        files.append("latest")
    torch.save({"last_epoch": 2000, "base_lrs": [1e-4]}, slot / "custom_checkpoint_0.pkl")
    files.append("custom_checkpoint_0.pkl")
    snap = slow_mod._snapshot_rng_state()
    for r in range(ws):
        fn = f"random_states_{r}.pkl"
        torch.save(snap, slot / fn)
        files.append(fn)
    pm = slot / "pytorch_model"
    pm.mkdir(exist_ok=True)
    torch.save({"module": {"w": torch.ones(2)}}, pm / "mp_rank_00_model_states.pt")
    files.append("pytorch_model/mp_rank_00_model_states.pt")
    for r in range(ws):
        rel = f"pytorch_model/bf16_zero_pp_rank_{r}_mp_rank_00_optim_states.pt"
        torch.save({"optimizer_state_dict": {"step": 2000, "exp_avg": torch.ones(16, dtype=torch.float32)}}, slot / rel)
        files.append(rel)
    meta = {
        "successful_steps": 2000,
        "attempted_steps": 2000,
        "skipped_steps": 0,
        "world_size": ws,
        "slot_files": sorted(files),
    }
    if include_v2:
        meta["slot_format_version"] = 2
        meta["slot_write_token"] = slot.name.removeprefix(".resume-")
        meta["slot_file_sizes"] = {rel: int((slot / rel).stat().st_size) for rel in meta["slot_files"]}
        meta["slot_file_sha256"] = {rel: slow_mod._file_sha256(slot / rel) for rel in meta["slot_files"]}
        meta["slot_small_sha256"] = {
            rel: meta["slot_file_sha256"][rel]
            for rel in meta["slot_files"]
            if rel in ("latest", "custom_checkpoint_0.pkl") or rel.startswith("random_states_")
        }
    (slot / "resume_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def test_r3_slow_slot_canonical_layout_payloads_and_legacy_8rank_compat(tmp_path, monkeypatch):
    import torch
    from caf_vla import train_stage1_slow as slow_mod

    def _mk_files(d: Path, rels: list[str], payload=b"x"):
        d.mkdir(parents=True, exist_ok=True)
        for rel in rels:
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(payload)
        return {"slot_files": list(rels)}

    good = [
        "custom_checkpoint_0.pkl",
        "random_states_0.pkl",
        "random_states_1.pkl",
        "pytorch_model/mp_rank_00_model_states.pt",
        "pytorch_model/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt",
        "pytorch_model/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt",
    ]
    slow_mod._validate_resume_slot_files(
        tmp_path / "good", _mk_files(tmp_path / "good", good), expected_world_size=2, require_in_manifest=True
    )
    for lbl, bad_rels in (
        ("dup_rank0_miss_rank1", good[:-1] + ["other/" + Path(good[-2]).name]),
        ("wrong_rng_loc", good[:2] + ["sub/random_states_1.pkl"] + good[3:]),
        ("wrong_sched_loc", ["sub/custom_checkpoint_9.pkl"] + good[1:]),
        ("extra_sched", good + ["custom_checkpoint_1.pkl"]),
        ("stray_ds", good + ["other/mp_rank_00_model_states.pt"]),
    ):
        d = tmp_path / lbl
        meta = _mk_files(d, bad_rels)
        with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
            slow_mod._validate_resume_slot_files(d, meta, expected_world_size=2, require_in_manifest=True)

    ddp_no_model = tmp_path / "ddp_no_model"
    ddp_meta = _mk_files(
        ddp_no_model,
        ["custom_checkpoint_0.pkl", "random_states_0.pkl", "optimizer.bin", "scheduler.bin"],
    )
    with pytest.raises(RuntimeError, match="missing model state files"):
        slow_mod._validate_resume_slot_files(
            ddp_no_model, ddp_meta, expected_world_size=1, no_deepspeed=True, require_in_manifest=True
        )

    real_v2 = tmp_path / ".resume-v2ok"
    m_v2 = _write_valid_real_ds_slot(real_v2, ws=2, include_v2=True, include_latest=True)
    slow_mod._validate_resume_slot_files(
        real_v2, m_v2, expected_world_size=2, require_in_manifest=True, verify_payloads=True, require_latest=True
    )
    (real_v2 / "latest").write_text("wrong_tag", encoding="utf-8")
    with pytest.raises(ValueError, match="size mismatch"):
        slow_mod._validate_resume_slot_files(
            real_v2, m_v2, expected_world_size=2, require_in_manifest=True, verify_payloads=True, require_latest=True
        )
    (real_v2 / "latest").write_text("pytorch_model", encoding="utf-8")
    real_v1_badtag = tmp_path / ".resume-v1badtag"
    m_v1_bt = _write_valid_real_ds_slot(real_v1_badtag, ws=2, include_v2=False, include_latest=True)
    (real_v1_badtag / "latest").write_text("wrong_tag_123", encoding="utf-8")
    with pytest.raises(RuntimeError, match="latest tag mismatch"):
        slow_mod._validate_resume_slot_files(
            real_v1_badtag, m_v1_bt, expected_world_size=2, require_in_manifest=True, verify_payloads=True, require_latest=True
        )
    opt0 = real_v2 / "pytorch_model/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt"
    orig_bytes = opt0.read_bytes()
    opt0.write_bytes(orig_bytes[:32])
    with pytest.raises(ValueError, match="size mismatch|ZIP"):
        slow_mod._validate_resume_slot_files(
            real_v2, m_v2, expected_world_size=2, require_in_manifest=True, verify_payloads=True, require_latest=True
        )
    opt0.write_bytes(b"\x00" * len(orig_bytes))
    with pytest.raises(ValueError, match="SHA-256|ZIP"):
        slow_mod._validate_resume_slot_files(
            real_v2, m_v2, expected_world_size=2, require_in_manifest=True, verify_payloads=True, require_latest=True
        )

    for kind_lbl in ("motion_42", "cmd_42"):
        leg_out = tmp_path / f"legacy_{kind_lbl}"
        leg_slot = leg_out / ".resume-legacy2000"
        m_leg = _write_valid_real_ds_slot(leg_slot, ws=8, include_v2=False, include_latest=True)
        before_snap = {p.relative_to(leg_slot).as_posix(): p.read_bytes() for p in sorted(leg_slot.rglob("*")) if p.is_file()}
        slow_mod._validate_resume_slot_files(
            leg_slot, m_leg, expected_world_size=8, no_deepspeed=False, verify_payloads=True, require_latest=False
        )
        monkeypatch.setattr(slow_mod, "_managed_resume_target", lambda link, retries=3, retry_delay=0.2, s=leg_slot: s.resolve())
        found = slow_mod.discover_resume_state(leg_out, expected_world_size=8, no_deepspeed=False, verify_payloads=True)
        assert found == leg_slot.resolve()
        after_snap = {p.relative_to(leg_slot).as_posix(): p.read_bytes() for p in sorted(leg_slot.rglob("*")) if p.is_file()}
        assert before_snap == after_snap

    monkeypatch.undo()
    pub_dir = tmp_path / "fsync_fail_pub"
    pub_dir.mkdir()
    old_slot = pub_dir / ".resume-old1"
    new_slot = pub_dir / ".resume-new2"
    _write_valid_real_ds_slot(old_slot, ws=2, include_v2=True, include_latest=True)
    _write_valid_real_ds_slot(new_slot, ws=2, include_v2=True, include_latest=True)
    link_p = pub_dir / "resume_state"
    link_p.write_text(old_slot.name, encoding="utf-8")
    monkeypatch.setattr(slow_mod, "_managed_resume_target", lambda lnk, **kw: (lnk.parent / lnk.read_text("utf-8").strip()).resolve())
    monkeypatch.setattr(Path, "symlink_to", lambda self, tgt, target_is_directory=False: self.write_text(str(tgt), encoding="utf-8"))
    monkeypatch.setattr(slow_mod, "_sync_file", lambda p: None)
    pub_syncs = {"n": 0}

    def _fail_final_dir_sync(d):
        if d == pub_dir:
            pub_syncs["n"] += 1
            if pub_syncs["n"] == 2:
                raise OSError(5, "parent fsync failed after replace")

    monkeypatch.setattr(slow_mod, "_sync_dir", _fail_final_dir_sync)
    with pytest.raises(OSError, match="parent fsync failed"):
        slow_mod.publish_resume(new_slot, link_p, expected_world_size=2, verify_payloads=True)
    assert link_p.read_text("utf-8").strip() == new_slot.name
    assert old_slot.is_dir() and (old_slot / "resume_meta.json").is_file()


def test_r3_verify_restored_training_state_common_lr_and_zero2_model_nan(tmp_path):
    import torch
    from caf_vla import train_stage1_slow as slow_mod

    slot = tmp_path / "state_chk"
    slot.mkdir()
    snap = slow_mod._snapshot_rng_state()
    torch.save(snap, slot / "random_states_0.pkl")
    fp32_p = torch.ones(4, dtype=torch.float32)
    bf16_p = fp32_p.to(torch.bfloat16)
    base_opt = SimpleNamespace(
        param_groups=[dict(name="g0", weight_decay=0.01, params=[fp32_p])],
        state={fp32_p: dict(step=1, exp_avg=torch.zeros(4), exp_avg_sq=torch.ones(4))},
    )
    inner = SimpleNamespace(
        optimizer=base_opt,
        single_partition_of_fp32_groups=[fp32_p],
        bf16_partitioned_groups=[[bf16_p]],
    )

    good_model = SimpleNamespace(named_parameters=lambda: [("w", torch.ones(2))])
    good_opt = SimpleNamespace(optimizer=inner, param_groups=[dict(name="g0", weight_decay=0.01, lr=0.09)])
    good_lr = SimpleNamespace(last_epoch=1, get_last_lr=lambda: [0.09], base_lrs=[0.1], lr_lambdas=[lambda s: 0.9**s])
    slow_mod._verify_restored_training_state(
        SimpleNamespace(),
        slot,
        {"successful_steps": 1},
        good_model,
        good_opt,
        good_lr,
        1,
        0,
        False,
        expected_base_lrs=[0.1],
        expected_group_names=["g0"],
        expected_group_wds=[0.01],
    )

    bad_lr_opt = SimpleNamespace(optimizer=inner, param_groups=[dict(lr=0.02)])
    bad_lr_sched = SimpleNamespace(last_epoch=1, get_last_lr=lambda: [0.02], base_lrs=[0.1], lr_lambdas=[lambda s: 0.9**s])
    with pytest.raises(RuntimeError, match="diverges from schedule formula"):
        slow_mod._verify_restored_training_state(
            SimpleNamespace(), slot, {"successful_steps": 1}, good_model, bad_lr_opt, bad_lr_sched, 1, 0, False, expected_base_lrs=[0.1]
        )

    wrong_base_sched = SimpleNamespace(last_epoch=1, get_last_lr=lambda: [0.045], base_lrs=[0.05], lr_lambdas=[lambda s: 0.9**s])
    wrong_base_opt = SimpleNamespace(optimizer=inner, param_groups=[dict(lr=0.045)])
    with pytest.raises(RuntimeError, match="base_lrs"):
        slow_mod._verify_restored_training_state(
            SimpleNamespace(), slot, {"successful_steps": 1}, good_model, wrong_base_opt, wrong_base_sched, 1, 0, False, expected_base_lrs=[0.1]
        )

    nan_model = SimpleNamespace(named_parameters=lambda: [("frozen_nan", torch.tensor([float("nan")]))])
    with pytest.raises(RuntimeError, match="non-finite"):
        slow_mod._verify_restored_training_state(
            SimpleNamespace(), slot, {"successful_steps": 1}, nan_model, good_opt, good_lr, 1, 0, False, expected_base_lrs=[0.1]
        )


def test_r3_cancel_3state_eio_and_queue_verify_io_preservation(tmp_path, monkeypatch):
    ctrl = tmp_path / "ctrl_eio"
    ctrl.mkdir()
    orig_exists = Path.exists

    def _boom_exists(self):
        if self.name == "cancel_eio1.json":
            raise OSError(5, "simulated NAS EIO")
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", _boom_exists)
    assert pipeline._check_cancel_state(ctrl, "eio1", retries=3, delay=0.01) == "unknown"
    monkeypatch.setattr(Path, "exists", orig_exists)
    assert pipeline._check_cancel_state(ctrl, "eio1", retries=2, delay=0.01) == "clear"
    (ctrl / "cancel_eio1.json").write_text("{}", encoding="utf-8")
    assert pipeline._check_cancel_state(ctrl, "eio1", retries=2, delay=0.01) == "cancelled"

    sync_dir = tmp_path / "sync_3state"
    sync = cluster.HuggingFaceResultsSync(sync_dir, "t3", enabled=False, primary=True)
    pruned = []
    res_unknown = sync.finish(
        True,
        cancel_check=lambda: "unknown",
        pre_receipt_hook=lambda: pruned.append("ran"),
        execution_mode="train_only",
    )
    assert res_unknown is False and pruned == []
    rec_u = read_json(sync_dir / "DELIVERY_RECEIPT.json")
    assert rec_u["delivery_complete"] is False and rec_u["complete"] is False

    res_err = sync.finish(
        True,
        cancel_check=lambda: (_ for _ in ()).throw(OSError(5, "nas down")),
        pre_receipt_hook=lambda: pruned.append("ran_err"),
        execution_mode="train_only",
    )
    assert res_err is False and pruned == []

    res_clear = sync.finish(
        True,
        cancel_check=lambda: "clear",
        pre_receipt_hook=lambda: pruned.append("ran_clear"),
        execution_mode="train_only",
    )
    assert res_clear is True and pruned == ["ran_clear"]

    qroot = tmp_path / "q_io_keep"
    q = _make_queue(qroot, ["0"])
    out_f = _touch_out(qroot, "results/ok.json", b'{"v": 1}')
    done_f = q.control / "stage_io" / "k1.done"
    write_json(
        done_f,
        {
            "contract_sha": q.contract_sha,
            "run_uuid": q.run_uuid,
            "outputs": cluster.output_sizes(qroot, [out_f]),
            "output_sha256": cluster.output_shas(qroot, [out_f]),
        },
    )
    orig_read_json = cluster.read_json
    flaky = {"n": 0}

    def _flaky_rj(p):
        if Path(p) == done_f and flaky["n"] < 2:
            flaky["n"] += 1
            raise OSError(5, "transient EIO")
        return orig_read_json(p)

    monkeypatch.setattr(cluster, "read_json", _flaky_rj)
    with pytest.raises(OSError):
        cluster.verify_job_outputs(done_f, q.contract_sha, raise_on_io=True)
    assert done_f.is_file()
    ran = []
    q.run("stage_io", {"k1": lambda run: ran.append(1) or [out_f]}, width=1)
    assert ran == [] and done_f.is_file()


def test_r3_same_trial_restart_schedule_ws_validation_and_pack_matrix(tmp_path, monkeypatch):
    from scripts import assemble_packs
    from caf_vla.robocasa_adapter import tasks_for_mode

    for k in ("CAF_ATTEMPT_ID", "ARNOLD_JOB_ID", "BYTED_JOB_ID", "MLP_TASK_ID", "SLURM_JOB_ID", "VOLCANO_JOB_NAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ARNOLD_TRIAL_ID", "trial_777")
    monkeypatch.setenv("ARNOLD_RETRY_COUNT", "2")
    assert pipeline._current_job_id() == "trial_777_a2"
    monkeypatch.delenv("ARNOLD_RETRY_COUNT", raising=False)

    q_re = _make_queue(tmp_path / "same_trial_old", ["0"], run_uuid="old_local")
    write_json(
        q_re.control / "launch.json",
        dict(run_uuid="u_prev", contract_sha=q_re.contract_sha, job_id="trial_777", primary_inode=999999, primary_attempt="dead"),
    )
    c_old = q_re.control / "cancel_u_prev.json"
    d_old = q_re.control / "done_u_prev.json"
    write_json(c_old, {"cancelled": True})
    write_json(d_old, {"complete": False})
    old_t = time.time() - 400.0
    os.utime(c_old, (old_t, old_t))
    os.utime(d_old, (old_t, old_t))

    from concurrent.futures import ThreadPoolExecutor

    def _restart_p():
        try:
            time.sleep(0.15)
            write_json(
                q_re.control / "launch.json",
                dict(run_uuid="u_new2", contract_sha=q_re.contract_sha, job_id="trial_777", primary_inode=1, primary_attempt="live"),
            )
            j1 = q_re.control / "join_1.json"
            dl = time.monotonic() + 5.0
            last_read_error = None
            while time.monotonic() < dl:
                try:
                    jd = read_json(j1)
                except FileNotFoundError:
                    time.sleep(0.05)
                    continue
                except OSError as exc:
                    if not pipeline._is_barrier_json_read_transient(exc):
                        raise
                    last_read_error = exc
                    time.sleep(0.05)
                    continue
                assert jd["run_uuid"] == "u_new2"
                write_json(
                    q_re.control / "ready.json",
                    dict(run_uuid="u_new2", contract_sha=q_re.contract_sha, assets_verified=True, participants={"1": jd["nonce"]}),
                )
                return
            if last_read_error is not None:
                raise last_read_error
            raise TimeoutError("Fixture primary timed out reading the helper's join")
        except BaseException:
            q_re.stop.set()
            raise

    with ThreadPoolExecutor(max_workers=1) as executor:
        restarted = executor.submit(_restart_p)
        try:
            pipeline.generation_barrier(q_re, 1, 2, timeout=8)
        except (InterruptedError, TimeoutError):
            restarted.result(timeout=3)
            raise
        restarted.result(timeout=3)
    assert q_re.run_uuid == "u_new2"

    rd_bad_ws = tmp_path / "bad_ws_str"
    write_json(rd_bad_ws / "slow" / "rc24" / "motion_42" / "resume_state" / "resume_meta.json", {"world_size": "8"})
    args16 = SimpleNamespace(train_only=True, smoke=False, eval_deferred=False, mg_only=False, gpus=16)
    recs_b = {"rc24": pipeline.Recipe(rd_bad_ws, rd_bad_ws / "raw", "rc24", 75000, "12d", 4, "PandaOmron")}
    with pytest.raises(ValueError, match="Invalid world_size"):
        pipeline._resolve_train_only_schedule(args16, rd_bad_ws, recs_b, 8)

    arch_root = tmp_path / "pack_matrix"
    outer = arch_root / "packs_v63"
    inner = outer / "v63_hw_egl_256"
    import io
    import tarfile
    import zstandard as zstd

    def _mk_valid_tar_zst_bytes():
        tbuf = io.BytesIO()
        with tarfile.open(fileobj=tbuf, mode="w") as tf:
            payload = b'{"ok": true}\n'
            ti = tarfile.TarInfo(name="manifest.json")
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
        return zstd.ZstdCompressor().compress(tbuf.getvalue())

    zstd_ok = _mk_valid_tar_zst_bytes()

    def _write_arch_with_sidecar(p: Path, data: bytes):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        p.with_name(p.name.removesuffix(".tar.zst") + ".sha256.json").write_text(
            json.dumps({"archive_sha256": assemble_packs._sha256(p)}), encoding="utf-8"
        )

    _write_arch_with_sidecar(outer / "mg12" / "Stack_D1.tar.zst", zstd_ok)
    _write_arch_with_sidecar(outer / "rc24_shards" / "CloseDrawer.tar.zst", zstd_ok)
    for t_m in ("Stack_D1", "Coffee_D1"):
        _write_arch_with_sidecar(inner / "mg12" / f"{t_m}.tar.zst", zstd_ok)
    for t_r in tasks_for_mode("rc24"):
        _write_arch_with_sidecar(inner / "rc24_shards" / f"{t_r}.tar.zst", zstd_ok)
    monkeypatch.delenv("CAF_PACKS_ARCHIVE_DIR", raising=False)
    assert (
        pipeline._find_packs_archive_dir(
            arch_root, require_rc=True, require_mg=True, missing_mg_tasks=("Stack_D1", "Coffee_D1"), rc_mode="rc24", require_files=True
        )
        == inner
    )
    assert (
        pipeline._find_packs_archive_dir(
            arch_root, require_rc=True, require_mg=False, rc_mode="rc24", require_files=True
        )
        == inner
    )
    (inner / "rc24_shards" / "CloseDrawer.tar.zst").unlink()
    assert (
        pipeline._find_packs_archive_dir(
            arch_root, require_rc=True, require_mg=False, rc_mode="rc24", require_files=True
        )
        is None
    )
    assert (
        pipeline._find_packs_archive_dir(
            arch_root, require_rc=False, require_mg=True, missing_mg_tasks=("Stack_D1", "Coffee_D1"), require_files=True
        )
        == inner
    )
    assert (
        pipeline._find_packs_archive_dir(
            arch_root, require_rc=False, require_mg=True, missing_mg_tasks=("Stack_D1", "NutAssembly_D0"), require_files=True
        )
        is None
    )
    assert assemble_packs._resolve_archive_root(outer, require_mg=True, missing_mg_tasks=("Stack_D1", "Coffee_D1"), require_files=True) == inner


def test_r32_staged_v2_token_crc32_bitflip_loader_rules_and_realistic_legacy_8rank(tmp_path, monkeypatch):
    import shutil
    import zipfile
    import torch
    from caf_vla import train_stage1_slow as slow_mod

    v2_src = tmp_path / ".resume-tok1234567890abcdef"
    m_v2 = _write_valid_real_ds_slot(v2_src, ws=2, include_v2=True, include_latest=True)
    staged_ok = tmp_path / ".resume-tok1234567890abcdef_0123456789abcdef0123"
    shutil.copytree(v2_src, staged_ok)
    slow_mod._validate_resume_slot_files(
        staged_ok, m_v2, expected_world_size=2, verify_payloads=True, require_latest=True
    )
    slow_mod._validate_resume_slot_files(
        staged_ok, m_v2, expected_world_size=2, verify_payloads=True, require_latest=True, expected_slot_name=v2_src.name
    )
    staged_bad = tmp_path / ".resume-wrongtoken_0123456789abcdef0123"
    shutil.copytree(v2_src, staged_bad)
    with pytest.raises(RuntimeError, match="token mismatch"):
        slow_mod._validate_resume_slot_files(
            staged_bad, m_v2, expected_world_size=2, verify_payloads=True, require_latest=True
        )

    def _flip_one_tensor_bit(pt_path: Path):
        raw = bytearray(pt_path.read_bytes())
        with zipfile.ZipFile(pt_path, "r") as zf:
            ent = [i for i in zf.infolist() if "/data/" in i.filename][0]
            with zf.open(ent) as fh:
                head = fh.read(8)
        pos = raw.index(head)
        raw[pos + 2] ^= 0x01
        pt_path.write_bytes(bytes(raw))

    v1_flip = tmp_path / ".resume-v1flip"
    m_v1f = _write_valid_real_ds_slot(v1_flip, ws=2, include_v2=False, include_latest=True)
    opt_v1 = v1_flip / "pytorch_model/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt"
    sz_before = opt_v1.stat().st_size
    _flip_one_tensor_bit(opt_v1)
    assert opt_v1.stat().st_size == sz_before
    with pytest.raises(ValueError, match="CRC-32"):
        slow_mod._validate_resume_slot_files(
            v1_flip, m_v1f, expected_world_size=2, verify_payloads=True, require_latest=True
        )

    v2_flip = tmp_path / ".resume-v2flip"
    m_v2f = _write_valid_real_ds_slot(v2_flip, ws=2, include_v2=True, include_latest=True)
    _flip_one_tensor_bit(v2_flip / "pytorch_model/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt")
    with pytest.raises(ValueError, match="SHA-256"):
        slow_mod._validate_resume_slot_files(
            v2_flip, m_v2f, expected_world_size=2, verify_payloads=True, require_latest=True
        )

    fp16_bad = tmp_path / ".resume-fp16bad"
    m_fp16 = _write_valid_real_ds_slot(fp16_bad, ws=2, include_v2=False, include_latest=True)
    p_bf = fp16_bad / "pytorch_model/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt"
    p_fp = fp16_bad / "pytorch_model/fp16_zero_pp_rank_0_mp_rank_00_optim_states.pt"
    p_bf.rename(p_fp)
    m_fp16["slot_files"] = [
        ("pytorch_model/fp16_zero_pp_rank_0_mp_rank_00_optim_states.pt" if f.endswith("rank_0_mp_rank_00_optim_states.pt") else f)
        for f in m_fp16["slot_files"]
    ]
    with pytest.raises(RuntimeError, match="BF16 optim_states.pt"):
        slow_mod._validate_resume_slot_files(fp16_bad, m_fp16, expected_world_size=2, no_deepspeed=False)

    ddp_bad_opt = tmp_path / "ddp_bad_opt"
    ddp_bad_opt.mkdir()
    for fn in ("custom_checkpoint_0.pkl", "random_states_0.pkl", "model.safetensors", "optimizer.safetensors"):
        (ddp_bad_opt / fn).write_bytes(b"1234567890123456")
    with pytest.raises(RuntimeError, match="optimizer.bin"):
        slow_mod._validate_resume_slot_files(
            ddp_bad_opt,
            {"slot_files": ["custom_checkpoint_0.pkl", "random_states_0.pkl", "model.safetensors", "optimizer.safetensors"]},
            expected_world_size=1,
            no_deepspeed=True,
        )

    ddp_bad_idx = tmp_path / "ddp_bad_idx"
    ddp_bad_idx.mkdir()
    for fn in ("custom_checkpoint_0.pkl", "random_states_0.pkl", "optimizer.bin", "model-00001-of-00002.safetensors"):
        (ddp_bad_idx / fn).write_bytes(b"1234567890123456")
    (ddp_bad_idx / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="missing model state files"):
        slow_mod._validate_resume_slot_files(
            ddp_bad_idx,
            {
                "slot_files": [
                    "custom_checkpoint_0.pkl",
                    "random_states_0.pkl",
                    "optimizer.bin",
                    "model.safetensors.index.json",
                    "model-00001-of-00002.safetensors",
                ]
            },
            expected_world_size=1,
            no_deepspeed=True,
        )

    bad_sched_slot = tmp_path / ".resume-badsched"
    m_bs = _write_valid_real_ds_slot(bad_sched_slot, ws=2, include_v2=False, include_latest=True)
    torch.save({"last_epoch": 1999, "base_lrs": [1e-4]}, bad_sched_slot / "custom_checkpoint_0.pkl")
    with pytest.raises(ValueError, match="last_epoch"):
        slow_mod._validate_resume_slot_files(
            bad_sched_slot, m_bs, expected_world_size=2, verify_payloads=True, require_latest=True
        )

    ddp_p0 = torch.ones(4, dtype=torch.float32, requires_grad=True)
    ddp_p1 = torch.ones(4, dtype=torch.float32, requires_grad=True)
    ddp_opt_base = SimpleNamespace(
        param_groups=[dict(name="g0", weight_decay=0.01, params=[ddp_p0, ddp_p1])],
        state={ddp_p0: dict(step=1, exp_avg=torch.zeros(4), exp_avg_sq=torch.ones(4))},
    )
    ddp_opt = SimpleNamespace(optimizer=ddp_opt_base, param_groups=[dict(name="g0", weight_decay=0.01, lr=0.09)])
    ddp_sched = SimpleNamespace(last_epoch=1, get_last_lr=lambda: [0.09], base_lrs=[0.1], lr_lambdas=[lambda s: 0.9**s])
    ddp_dir = tmp_path / "ddp_partial_adam"
    ddp_dir.mkdir()
    torch.save(slow_mod._snapshot_rng_state(), ddp_dir / "random_states_0.pkl")
    with pytest.raises(RuntimeError, match="missing Adam entries"):
        slow_mod._verify_restored_training_state(
            SimpleNamespace(), ddp_dir, {"successful_steps": 1}, SimpleNamespace(named_parameters=lambda: []),
            ddp_opt, ddp_sched, 1, 0, True, expected_base_lrs=[0.1],
        )

    st_dir = tmp_path / "restored_mismatch"
    st_dir.mkdir()
    snap = slow_mod._snapshot_rng_state()
    torch.save(snap, st_dir / "random_states_0.pkl")
    p0 = torch.ones(4, dtype=torch.float32)
    p1 = torch.ones(4, dtype=torch.float32) * 2.0
    b0 = p0.to(torch.bfloat16)
    b1 = p1.to(torch.bfloat16)
    b1_wrong = (p1 + 1.0).to(torch.bfloat16)
    mod_ok = SimpleNamespace(named_parameters=lambda: [("w", torch.ones(2))])
    sched2 = SimpleNamespace(last_epoch=1, get_last_lr=lambda: [0.09, 0.045], base_lrs=[0.1, 0.05], lr_lambdas=[lambda s: 0.9**s, lambda s: 0.9**s])
    opt_half_base = SimpleNamespace(
        param_groups=[dict(name="g0", weight_decay=0.01, params=[p0]), dict(name="g1", weight_decay=0.0, params=[p1])],
        state={p0: dict(step=1, exp_avg=torch.zeros(4), exp_avg_sq=torch.ones(4))},
    )
    inner_half = SimpleNamespace(optimizer=opt_half_base, single_partition_of_fp32_groups=[p0, p1], bf16_partitioned_groups=[[b0], [b1]])
    opt_half = SimpleNamespace(optimizer=inner_half, param_groups=[dict(name="g0", weight_decay=0.01, lr=0.09), dict(name="g1", weight_decay=0.0, lr=0.045)])
    with pytest.raises(RuntimeError, match="missing Adam entries for param_group"):
        slow_mod._verify_restored_training_state(
            SimpleNamespace(), st_dir, {"successful_steps": 1}, mod_ok, opt_half, sched2, 2, 0, False,
            expected_base_lrs=[0.1, 0.05], expected_group_names=["g0", "g1"], expected_group_wds=[0.01, 0.0],
        )
    opt_full_base = SimpleNamespace(
        param_groups=[dict(name="g0", weight_decay=0.01, params=[p0]), dict(name="g1", weight_decay=0.0, params=[p1])],
        state={
            p0: dict(step=1, exp_avg=torch.zeros(4), exp_avg_sq=torch.ones(4)),
            p1: dict(step=1, exp_avg=torch.zeros(4), exp_avg_sq=torch.ones(4)),
        },
    )
    inner_mismatch = SimpleNamespace(optimizer=opt_full_base, single_partition_of_fp32_groups=[p0, p1], bf16_partitioned_groups=[[b0], [b1_wrong]])
    opt_mismatch = SimpleNamespace(optimizer=inner_mismatch, param_groups=[dict(name="g0", weight_decay=0.01, lr=0.09), dict(name="g1", weight_decay=0.0, lr=0.045)])
    with pytest.raises(RuntimeError, match="disagree with FP32 master"):
        slow_mod._verify_restored_training_state(
            SimpleNamespace(), st_dir, {"successful_steps": 1}, mod_ok, opt_mismatch, sched2, 2, 0, False,
            expected_base_lrs=[0.1, 0.05], expected_group_names=["g0", "g1"], expected_group_wds=[0.01, 0.0],
        )

    for target_type, sha_prefix in (("motion", "a"), ("cmd", "b")):
        leg_out = tmp_path / f"moran_8rank_{target_type}_42"
        leg_slot = leg_out / ".resume-moran2000"
        m_leg = _write_valid_real_ds_slot(leg_slot, ws=8, include_v2=False, include_latest=True)
        m_leg.update(
            target_type=target_type,
            seed=42,
            allow_tf32=False,
            max_steps=75000,
            manifest_sha256=sha_prefix * 64,
            normalizer_sha256="c" * 64,
            action_head_init_sha256="d" * 64,
            shared_backbone_sha256="e" * 64,
            checkpoint_format="raw_bf16",
            ema_applied=False,
        )
        (leg_slot / "resume_meta.json").write_text(json.dumps(m_leg, indent=2), encoding="utf-8")
        monkeypatch.setattr(slow_mod, "_managed_resume_target", lambda link, retries=3, retry_delay=0.2, s=leg_slot: s.resolve())
        found = slow_mod.discover_resume_state(leg_out, expected_world_size=8, no_deepspeed=False, verify_payloads=True)
        assert found == leg_slot.resolve()
        _flip_one_tensor_bit(leg_slot / "pytorch_model/bf16_zero_pp_rank_7_mp_rank_00_optim_states.pt")
        with pytest.raises(ValueError, match="CRC-32"):
            slow_mod.discover_resume_state(leg_out, expected_world_size=8, no_deepspeed=False, verify_payloads=True)


def test_r32_committed_slow_eio_slow_lease_fence_arnold_12s_restart_and_corrupt_archive(tmp_path, monkeypatch):
    from scripts import assemble_packs

    root = tmp_path / "slow_eio"
    pt_p = root / "slow" / "Stack_D1" / "motion_42" / "checkpoints" / "steps_100_pytorch_model.pt"
    pt_p.parent.mkdir(parents=True)
    pt_p.write_bytes(b"ckpt_payload")
    tc_p = pt_p.parent.parent / "TRAINING_COMPLETE.json"
    write_json(tc_p, {"final_ckpt_sha256": cluster.sha256_file(pt_p)})
    done_f = root / "cluster_queue" / "slow_2" / "Stack_D1_motion_42.done"
    write_json(
        done_f,
        {
            "contract_sha": "c1",
            "outputs": cluster.output_sizes(root, [pt_p]),
            "output_sha256": cluster.output_shas(root, [pt_p]),
        },
    )
    orig_rj = cluster.read_json

    def _boom_tc(p):
        if Path(p) == tc_p:
            raise OSError(5, "NAS EIO on TRAINING_COMPLETE")
        return orig_rj(p)

    monkeypatch.setattr(cluster, "read_json", _boom_tc)
    with pytest.raises(OSError, match="TRAINING_COMPLETE"):
        cluster.verify_job_outputs(done_f, "c1", raise_on_io=True)
    assert cluster.verify_job_outputs(done_f, "c1", raise_on_io=False) is False
    monkeypatch.setattr(cluster, "read_json", orig_rj)

    l1 = tmp_path / "job.lock"
    l2 = tmp_path / "slow.lock"
    with pytest.raises(cluster.LeaseLost):
        with cluster.claim(l1) as j_lease, cluster.claim(l2) as s_lease:
            s1 = cluster._job_lease.set(j_lease)
            s2 = cluster._aux_job_lease.set(s_lease)
            try:
                with cluster.job_fence():
                    pass
                l2.unlink()
                with pytest.raises(cluster.LeaseLost):
                    with cluster.job_fence():
                        pass
            finally:
                cluster._aux_job_lease.reset(s2)
                cluster._job_lease.reset(s1)

    rd_prov = tmp_path / "prov_eio"
    write_json(rd_prov / "contract.json", {"smoke": False})
    write_json(rd_prov / "assets_provenance.json", {"a": 1})
    orig_pipe_rj = pipeline.read_json

    def _boom_prov(p):
        if Path(p) == rd_prov / "assets_provenance.json":
            raise OSError(5, "EIO provenance")
        return orig_pipe_rj(p)

    monkeypatch.setattr(pipeline, "read_json", _boom_prov)
    args_p = SimpleNamespace(train_only=True, smoke=False, eval_deferred=False, mg_only=False, gpus=16)
    recs_p = {"rc24": pipeline.Recipe(rd_prov, rd_prov / "raw", "rc24", 75000, "12d", 8, "PandaOmron")}
    with pytest.raises(RuntimeError, match="Cannot read contract/provenance"):
        pipeline._resolve_train_only_schedule(args_p, rd_prov, recs_p, 8)
    monkeypatch.setattr(pipeline, "read_json", orig_pipe_rj)

    for k in ("CAF_ATTEMPT_ID", "ARNOLD_JOB_ID", "BYTED_JOB_ID", "MLP_TASK_ID", "SLURM_JOB_ID", "VOLCANO_JOB_NAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ARNOLD_TRIAL_ID", "trial_fast12")
    ctrl_12 = tmp_path / "ctrl_fast12"
    ctrl_12.mkdir()
    h_lock = ctrl_12 / "helper_1.claim"
    h_lock.write_text("old_h", encoding="ascii")
    t12 = time.time() - 12.0
    os.utime(h_lock, (t12 - 20.0, t12 - 20.0))
    write_json(ctrl_12 / "launch.json", dict(run_uuid="u12", contract_sha="c12", job_id="trial_fast12", primary_inode=999999, primary_attempt="dead"))
    write_json(ctrl_12 / "ready.json", dict(run_uuid="u12", contract_sha="c12", assets_verified=True, participants={"1": "n"}))
    d12 = ctrl_12 / "done_u12.json"
    c12 = ctrl_12 / "cancel_u12.json"
    write_json(d12, dict(complete=True))
    os.utime(d12, (t12, t12))
    assert pipeline._wait_for_stale_rank_lock(ctrl_12, h_lock, primary=False, rank=1, contract_sha="c12", max_wait=0.15, poll=0.04) is None
    write_json(c12, dict(cancelled=True))
    os.utime(c12, (t12, t12))
    assert pipeline._wait_for_stale_rank_lock(ctrl_12, h_lock, primary=False, rank=1, contract_sha="c12", max_wait=0.15, poll=0.04) is None

    monkeypatch.setenv("CAF_RELAUNCH_GRACE_S", "1.0")
    q_gb = _make_queue(tmp_path / "gb_fast12", ["0"], run_uuid="old_local")
    write_json(q_gb.control / "launch.json", dict(run_uuid="u12_prev", contract_sha=q_gb.contract_sha, job_id="trial_fast12", primary_inode=999999, primary_attempt="dead"))
    c_gb = q_gb.control / "cancel_u12_prev.json"
    d_gb = q_gb.control / "done_u12_prev.json"
    write_json(c_gb, {"cancelled": True})
    write_json(d_gb, {"complete": False})
    os.utime(c_gb, (t12, t12))
    os.utime(d_gb, (t12, t12))
    with pytest.raises(InterruptedError, match="Primary aborted before generation barrier"):
        pipeline.generation_barrier(q_gb, 1, 2, timeout=5)

    import io
    import tarfile
    import zstandard as zstd

    tbuf2 = io.BytesIO()
    with tarfile.open(fileobj=tbuf2, mode="w") as tf2:
        p2 = b'{"ok": true}\n'
        ti2 = tarfile.TarInfo(name="manifest.json")
        ti2.size = len(p2)
        tf2.addfile(ti2, io.BytesIO(p2))
    real_zst = zstd.ZstdCompressor().compress(tbuf2.getvalue())

    corrupt_root = tmp_path / "corrupt_arch"
    (corrupt_root / "mg12").mkdir(parents=True)
    empty_a = corrupt_root / "mg12" / "Stack_D1.tar.zst"
    empty_a.write_bytes(b"")
    assert assemble_packs.archive_dir_covers(corrupt_root, missing_mg_tasks=("Stack_D1",), require_files=True) is False
    empty_a.write_bytes(b"not_zstd_magic")
    assert assemble_packs.archive_dir_covers(corrupt_root, missing_mg_tasks=("Stack_D1",), require_files=True) is False
    empty_a.write_bytes(b"\x28\xb5\x2f\xfd" + b"good_but_truncated_frame")
    assert assemble_packs.archive_dir_covers(corrupt_root, missing_mg_tasks=("Stack_D1",), require_files=True) is False
    empty_a.write_bytes(real_zst)
    (corrupt_root / "mg12" / "Stack_D1.sha256.json").write_text("{}", encoding="utf-8")
    assert assemble_packs.archive_dir_covers(corrupt_root, missing_mg_tasks=("Stack_D1",), require_files=True) is False
    (corrupt_root / "mg12" / "Stack_D1.sha256.json").write_text(json.dumps({"archive_sha256": "0" * 64}), encoding="utf-8")
    assert assemble_packs.archive_dir_covers(corrupt_root, missing_mg_tasks=("Stack_D1",), require_files=True) is False
    (corrupt_root / "mg12" / "Stack_D1.sha256.json").write_text(
        json.dumps({"archive_sha256": assemble_packs._sha256(empty_a)}), encoding="utf-8"
    )
    assert assemble_packs.archive_dir_covers(corrupt_root, missing_mg_tasks=("Stack_D1",), require_files=True) is True

    monkeypatch.setenv("CAF_RELAUNCH_GRACE_S", "1.5")
    q_fresh12 = _make_queue(tmp_path / "gb_fresh_claim12", ["0"], run_uuid="old_local")
    q_fresh12.control.mkdir(parents=True, exist_ok=True)
    p_claim_fresh = q_fresh12.control / "primary.claim"
    p_claim_fresh.write_text("live_token", encoding="ascii")
    write_json(
        q_fresh12.control / "launch.json",
        dict(run_uuid="u12_fresh", contract_sha=q_fresh12.contract_sha, job_id="trial_fast12", primary_inode=p_claim_fresh.stat().st_ino, primary_attempt="live_token"),
    )
    c_f12 = q_fresh12.control / "cancel_u12_fresh.json"
    write_json(c_f12, {"cancelled": True})
    os.utime(c_f12, (t12, t12))

    def _relaunch_fast12():
        time.sleep(0.2)
        write_json(
            q_fresh12.control / "launch.json",
            dict(run_uuid="u12_restarted", contract_sha=q_fresh12.contract_sha, job_id="trial_fast12", primary_inode=1, primary_attempt="new"),
        )
        j1 = q_fresh12.control / "join_1.json"
        dl_f = time.monotonic() + 4.0
        while not j1.is_file() and time.monotonic() < dl_f:
            time.sleep(0.05)
        jd = read_json(j1)
        write_json(
            q_fresh12.control / "ready.json",
            dict(run_uuid="u12_restarted", contract_sha=q_fresh12.contract_sha, assets_verified=True, participants={"1": jd["nonce"]}),
        )

    th_f12 = threading.Thread(target=_relaunch_fast12, daemon=True)
    th_f12.start()
    pipeline.generation_barrier(q_fresh12, 1, 2, timeout=6)
    th_f12.join(timeout=3)
    assert q_fresh12.run_uuid == "u12_restarted"


def test_r34_codex_r33_blockers_regression(tmp_path, monkeypatch):
    import io
    import tarfile
    import numpy as np
    import torch
    import zstandard as zstd
    from caf_vla import geometry as geom
    from caf_vla import train_stage1_slow as slow_mod
    from scripts import assemble_packs

    rng_empty = tmp_path / "random_states_empty.pkl"
    snap_bad = slow_mod._snapshot_rng_state()
    snap_bad["torch_cuda_manual_seed"] = []
    torch.save(snap_bad, rng_empty)
    with pytest.raises(ValueError, match="Invalid or empty torch_cuda_manual_seed"):
        slow_mod._verify_rng_pkl(rng_empty, require_cuda=True)

    snap_bad_dt = slow_mod._snapshot_rng_state()
    snap_bad_dt["torch_cuda_manual_seed"] = [torch.ones(4, dtype=torch.float32)]
    rng_bad_dt = tmp_path / "random_states_baddt.pkl"
    torch.save(snap_bad_dt, rng_bad_dt)
    with pytest.raises(ValueError, match="Invalid or empty torch_cuda_manual_seed"):
        slow_mod._verify_rng_pkl(rng_bad_dt, require_cuda=True)

    sched_float = tmp_path / "custom_checkpoint_0.pkl"
    torch.save({"last_epoch": 2000.5, "base_lrs": [1e-4]}, sched_float)
    with pytest.raises(ValueError, match="Non-integer LR scheduler last_epoch"):
        slow_mod._verify_scheduler_pkl(sched_float, expected_step=2000)

    p0 = torch.ones(4, dtype=torch.float32)
    p1 = torch.ones(4, dtype=torch.float32) * 2.0
    b0 = p0.to(torch.bfloat16)
    b1 = p1.to(torch.bfloat16)
    st_dir = tmp_path / "missing_step_second_param"
    st_dir.mkdir()
    torch.save(slow_mod._snapshot_rng_state(), st_dir / "random_states_0.pkl")
    opt_ms_base = SimpleNamespace(
        param_groups=[dict(name="g0", weight_decay=0.01, params=[p0, p1])],
        state={
            p0: dict(step=1, exp_avg=torch.zeros(4), exp_avg_sq=torch.ones(4)),
            p1: dict(exp_avg=torch.zeros(4), exp_avg_sq=torch.ones(4)),
        },
    )
    inner_ms = SimpleNamespace(optimizer=opt_ms_base, single_partition_of_fp32_groups=[torch.cat([p0, p1])], bf16_partitioned_groups=[[b0, b1]])
    opt_ms = SimpleNamespace(optimizer=inner_ms, param_groups=[dict(name="g0", weight_decay=0.01, lr=0.09)])
    sched_ms = SimpleNamespace(last_epoch=1, get_last_lr=lambda: [0.09], base_lrs=[0.1], lr_lambdas=[lambda s: 0.9**s])
    with pytest.raises(RuntimeError, match="missing step"):
        slow_mod._verify_restored_training_state(
            SimpleNamespace(), st_dir, {"successful_steps": 1}, SimpleNamespace(named_parameters=lambda: [("w", torch.ones(2))]),
            opt_ms, sched_ms, 1, 0, False, expected_base_lrs=[0.1],
        )

    arch_dir = tmp_path / "arch_r34"
    (arch_dir / "mg12").mkdir(parents=True)
    tbuf = io.BytesIO()
    with tarfile.open(fileobj=tbuf, mode="w") as tf:
        d1 = b'{"ok": true}\n'
        ti1 = tarfile.TarInfo("manifest.json")
        ti1.size = len(d1)
        tf.addfile(ti1, io.BytesIO(d1))
        d2 = b"B" * 4096
        ti2 = tarfile.TarInfo("payload.bin")
        ti2.size = len(d2)
        tf.addfile(ti2, io.BytesIO(d2))
    full_tar = tbuf.getvalue()
    good_zst = zstd.ZstdCompressor().compress(full_tar)
    trunc2_zst = zstd.ZstdCompressor().compress(full_tar[: 512 + 512 + 512 + 100])
    a_p = arch_dir / "mg12" / "Stack_D1.tar.zst"
    s_p = arch_dir / "mg12" / "Stack_D1.sha256.json"
    a_p.write_bytes(good_zst)
    assert assemble_packs.archive_dir_covers(arch_dir, missing_mg_tasks=("Stack_D1",), require_files=True) is False
    a_p.write_bytes(trunc2_zst)
    s_p.write_text(json.dumps({"archive_sha256": assemble_packs._sha256(a_p)}), encoding="utf-8")
    assert assemble_packs.archive_dir_covers(arch_dir, missing_mg_tasks=("Stack_D1",), require_files=True) is False
    a_p.write_bytes(good_zst)
    s_p.write_text(json.dumps({"archive_sha256": assemble_packs._sha256(a_p)}), encoding="utf-8")
    assert assemble_packs.archive_dir_covers(arch_dir, missing_mg_tasks=("Stack_D1",), require_files=True) is True

    dm_root = tmp_path / "dm_no_contract"
    out_f = dm_root / "slow" / "Stack_D1" / "motion_42" / "checkpoints" / "steps_10_pytorch_model.pt"
    out_f.parent.mkdir(parents=True)
    out_f.write_bytes(b"ABCD")
    dm_p = dm_root / "cluster_queue" / "slow_2" / "Stack_D1_motion_42.done"
    write_json(
        dm_p,
        {
            "contract_sha": "c0",
            "outputs": cluster.output_sizes(dm_root, [out_f]),
            "output_sha256": cluster.output_shas(dm_root, [out_f]),
        },
    )
    assert pipeline._valid_done_marker(dm_p, root=dm_root, expected_contract=None) is True
    out_f.write_bytes(b"ABCE")
    assert pipeline._valid_done_marker(dm_p, root=dm_root, expected_contract=None) is False

    norm_root = tmp_path / "slow_norm_check"
    r_n = pipeline.Recipe(norm_root, norm_root / "raw", "Stack_D1", 100, "7d", 2, "Panda")
    msha = "a" * 64
    write_json(r_n.pack / "manifest.json", {"manifest_sha256": msha})
    u6 = geom.ZScoreNormalizer.fit(np.zeros((8, 6), dtype=np.float32)).to_dict()
    dm6 = geom.ZScoreNormalizer.fit(np.ones((8, 6), dtype=np.float32)).to_dict()
    ep3 = geom.ZScoreNormalizer.fit(np.zeros((8, 3), dtype=np.float32)).to_dict()
    g2 = geom.ZScoreNormalizer.fit(np.zeros((8, 2), dtype=np.float32)).to_dict()
    stats_doc = {
        "schema_version": 63,
        "manifest_sha256": msha,
        "robot_names": ["Panda"],
        "include_robot_id": True,
        "state_dim": 12,
        "u6_norm": u6,
        "dm6_norm": dm6,
        "eef_pos_norm": ep3,
        "grip_norm_by_robot": {"Panda": g2},
    }
    stats_doc["normalizer_sha256"] = geom.compute_normalizer_sha256(stats_doc)
    write_json(r_n.pack / "fit_stats_singletask.json", stats_doc)
    ckpt_n = r_n.ckpt("motion", 42)
    ckpt_n.parent.mkdir(parents=True, exist_ok=True)
    ckpt_n.write_bytes(b"slow_weights")
    slot_keep = r_n.slow_dir("motion", 42) / ".resume-keep"
    slot_keep.mkdir(parents=True, exist_ok=True)
    (slot_keep / "resume_meta.json").write_text(json.dumps({"world_size": 2}), encoding="utf-8")
    write_json(
        r_n.slow_dir("motion", 42) / "TRAINING_COMPLETE.json",
        {
            "successful_steps": 100,
            "max_steps": 100,
            "seed": 42,
            "target_type": "motion",
            "allow_tf32": False,
            "use_csdw_weights": False,
            "smoke_run": False,
            "manifest_sha256": msha,
            "normalizer_sha256": "0" * 64,
            "final_ckpt_sha256": cluster.sha256_file(ckpt_n),
        },
    )
    sync_n = cluster.HuggingFaceResultsSync(norm_root, "norm", enabled=False, primary=True, warn_only_space=True)
    with pytest.raises(ValueError, match="normalizer_sha256 mismatch"):
        pipeline.train_slow(r_n, "motion", 42, sync_n, lambda c: pytest.fail("Should not retrain"))
    assert slot_keep.is_dir()

    write_json(r_n.pack / "manifest.json", {"tasks": ["Stack_D1"]})
    with pytest.raises(ValueError, match="missing manifest_sha256"):
        pipeline.train_slow(r_n, "motion", 42, sync_n, lambda c: pytest.fail("Should not retrain"))

    for k in ("CAF_RELAUNCH_GRACE_S", "CAF_ATTEMPT_ID", "ARNOLD_JOB_ID", "BYTED_JOB_ID", "MLP_TASK_ID", "SLURM_JOB_ID", "VOLCANO_JOB_NAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ARNOLD_TRIAL_ID", "trial_arnold_600")
    q_v = _make_queue(tmp_path / "arnold_virtual_600", ["0"], run_uuid="old_local")
    q_v.control.mkdir(parents=True, exist_ok=True)
    p_cl = q_v.control / "primary.claim"
    p_cl.write_text("old_tok", encoding="ascii")
    t_now = [10000.0]
    os.utime(p_cl, (t_now[0] - 12.0, t_now[0] - 12.0))
    write_json(
        q_v.control / "launch.json",
        dict(run_uuid="u_old12", contract_sha=q_v.contract_sha, job_id="trial_arnold_600", primary_inode=p_cl.stat().st_ino, primary_attempt="old_tok"),
    )
    c_old12 = q_v.control / "cancel_u_old12.json"
    write_json(c_old12, {"cancelled": True})
    os.utime(c_old12, (t_now[0] - 12.0, t_now[0] - 12.0))
    orig_time = time.time
    orig_mono = time.monotonic
    monkeypatch.setattr(pipeline.time, "time", lambda: t_now[0])
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: t_now[0])
    step_i = {"n": 0}
    orig_wait = q_v.stop.wait

    def _virt_wait(dt=1):
        step_i["n"] += 1
        t_now[0] += 50.0
        if step_i["n"] == 12:
            p_cl.unlink(missing_ok=True)
            write_json(
                q_v.control / "launch.json",
                dict(run_uuid="u_new600", contract_sha=q_v.contract_sha, job_id="trial_arnold_600", primary_inode=1, primary_attempt="new_tok"),
            )
        j1 = q_v.control / "join_1.json"
        if j1.is_file():
            jd = read_json(j1)
            if jd.get("run_uuid") == "u_new600":
                write_json(
                    q_v.control / "ready.json",
                    dict(run_uuid="u_new600", contract_sha=q_v.contract_sha, assets_verified=True, participants={"1": jd["nonce"]}),
                )
        return False

    monkeypatch.setattr(q_v.stop, "wait", _virt_wait)
    try:
        pipeline.generation_barrier(q_v, 1, 2, timeout=14400)
    finally:
        monkeypatch.setattr(q_v.stop, "wait", orig_wait)
        monkeypatch.setattr(pipeline.time, "time", orig_time)
        monkeypatch.setattr(pipeline.time, "monotonic", orig_mono)
    assert q_v.run_uuid == "u_new600"

    import contextlib
    monkeypatch.setattr(cluster, "check_cli", lambda *a: None)
    r_fd, w_fd = os.pipe()
    r_fh = os.fdopen(r_fd, "r", encoding="utf-8", errors="replace")

    class _RealPipeProc:
        pid = 999999

        def __init__(self):
            self.stdout = r_fh

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(cluster.subprocess, "Popen", lambda *a, **kw: _RealPipeProc())
    t_rs0 = time.monotonic()
    try:
        cluster.run_streaming(
            cluster.Command("mg", "dummy_mod", [], 1),
            {},
            tmp_path / "leaked_stdout_real_pipe.log",
            threading.Event(),
        )
        elapsed_rs = time.monotonic() - t_rs0
    finally:
        with contextlib.suppress(OSError):
            os.close(w_fd)
    assert 4.5 <= elapsed_rs < 8.0

    rng_1b_cpu = tmp_path / "rng_1b_cpu.pkl"
    snap_1b_cpu = slow_mod._snapshot_rng_state()
    snap_1b_cpu["torch_manual_seed"] = torch.tensor([1], dtype=torch.uint8)
    torch.save(snap_1b_cpu, rng_1b_cpu)
    with pytest.raises(ValueError, match="Unusable torch_manual_seed"):
        slow_mod._verify_rng_pkl(rng_1b_cpu, require_cuda=False)

    rng_1b_cuda = tmp_path / "rng_1b_cuda.pkl"
    snap_1b_cuda = slow_mod._snapshot_rng_state()
    snap_1b_cuda["torch_cuda_manual_seed"] = [torch.tensor([1], dtype=torch.uint8)]
    torch.save(snap_1b_cuda, rng_1b_cuda)
    with pytest.raises(ValueError, match="Invalid or empty torch_cuda_manual_seed"):
        slow_mod._verify_rng_pkl(rng_1b_cuda, require_cuda=False)

    opt_nondict_base = SimpleNamespace(
        param_groups=[dict(name="g0", weight_decay=0.01, params=[p0, p1])],
        state={
            p0: dict(step=1, exp_avg=torch.zeros(4), exp_avg_sq=torch.ones(4)),
            p1: [],
        },
    )
    inner_nd = SimpleNamespace(optimizer=opt_nondict_base, single_partition_of_fp32_groups=[torch.cat([p0, p1])], bf16_partitioned_groups=[[b0, b1]])
    opt_nd = SimpleNamespace(optimizer=inner_nd, param_groups=[dict(name="g0", weight_decay=0.01, lr=0.09)])
    with pytest.raises(RuntimeError, match="not a dict"):
        slow_mod._verify_restored_training_state(
            SimpleNamespace(), st_dir, {"successful_steps": 1}, SimpleNamespace(named_parameters=lambda: [("w", torch.ones(2))]),
            opt_nd, sched_ms, 1, 0, False, expected_base_lrs=[0.1],
        )

    trunc_hdr_zst = zstd.ZstdCompressor().compress(full_tar[: 1024 + 100])
    a_p.write_bytes(trunc_hdr_zst)
    s_p.write_text(json.dumps({"archive_sha256": assemble_packs._sha256(a_p)}), encoding="utf-8")
    assert assemble_packs.archive_dir_covers(arch_dir, missing_mg_tasks=("Stack_D1",), require_files=True) is False

    write_json(r_n.pack / "manifest.json", {"manifest_sha256": msha})
    (r_n.pack / "fit_stats_singletask.json").unlink()
    with pytest.raises(FileNotFoundError, match="Missing pack stats"):
        pipeline.train_slow(r_n, "motion", 42, sync_n, lambda c: pytest.fail("Should not retrain"))
    assert slot_keep.is_dir()
    (r_n.pack / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="Missing pack manifest"):
        pipeline.train_slow(r_n, "motion", 42, sync_n, lambda c: pytest.fail("Should not retrain"))
    assert slot_keep.is_dir()


def test_resume_prebuilt_requires_saved_input_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_RESUME_INPUTS", "1")
    assert not pipeline._resume_prebuilt_inputs(tmp_path, True)
    p = tmp_path / "assets_provenance.json"
    for value in (False, "true", 1, True):
        p.write_text(json.dumps({"prebuilt_inputs": value}))
        assert pipeline._resume_prebuilt_inputs(tmp_path, True) == (value is True)
        assert not pipeline._resume_prebuilt_inputs(tmp_path, False)
    monkeypatch.delenv("CAF_RESUME_INPUTS")
    assert not pipeline._resume_prebuilt_inputs(tmp_path, True)


def test_csdw_spare_slot_backfilled_once_then_pair_drains(tmp_path, monkeypatch):
    monkeypatch.setattr(cluster, "slot_env", lambda ids, slot, base=None: {})
    q = _make_queue(tmp_path, ["0", "1"])
    filled = threading.Event()
    ordered = []

    def action(key):
        def work(run):
            if key == "head":
                assert filled.wait(10)
                time.sleep(0.2)
            ordered.append(key)
            if key == "backfill":
                filled.set()
            return [_touch_out(tmp_path, f"out/{key}.pt")]
        return work

    q.run_mixed([
        MixedJob(stage="kitchen_train", key="head", width=1, action=action("head")),
        MixedJob(stage="slow_csdw_2", key="pair", width=2, action=action("pair")),
        MixedJob(stage="kitchen_train", key="backfill", width=1, action=action("backfill")),
        MixedJob(stage="kitchen_train", key="tail", width=1, action=action("tail")),
    ])
    assert ordered == ["backfill", "head", "pair", "tail"]


def test_two_nodes_stage2_overlaps_csdw_without_relaunch(tmp_path, monkeypatch):
    monkeypatch.setattr(cluster, "slot_env", lambda ids, slot, base=None: {})
    nodes = [_make_queue(tmp_path, list("01234567")) for _ in range(2)]
    active = threading.Barrier(3, timeout=15)
    started = threading.Event()
    calls = []
    errors = []

    def work(key):
        def action(run):
            calls.append(key)
            if key == "rc":
                started.set()
            active.wait()
            return [_touch_out(tmp_path, f"out/{key}.pt")]
        return action

    items = pipeline._interleave_csdw(
        [MixedJob(stage="kitchen_train", key="fast", width=1, action=work("fast"))],
        [MixedJob(stage="slow_csdw_8", key="rc", width=8, action=work("rc")),
         MixedJob(stage="slow_csdw_2", key="mg", width=2, action=work("mg"))],
    )

    def run(node):
        try:
            node.run_mixed(items)
        except BaseException as exc:
            errors.append(exc)

    workers = [threading.Thread(target=run, args=(node,)) for node in nodes]
    workers[0].start()
    assert started.wait(10)
    workers[1].start()
    for thread in workers:
        thread.join(25)
        assert not thread.is_alive()
    assert not errors
    _make_queue(tmp_path, list("01234567"), run_uuid="restart").run_mixed(items)
    assert sorted(calls) == ["fast", "mg", "rc"]


def test_missing_shared_init_protects_unpublished_slots(tmp_path):
    recipe = pipeline.Recipe(tmp_path, tmp_path / "raw", "Stack_D1", 6000, "7d", 2, "Panda")
    path = recipe.init_path(42)
    pipeline._check_missing_initialization(recipe, path)
    stranded = recipe.slow_dir("motion", 42) / ".unpublished-orphan"
    stranded.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="recoverable or unknown"):
        pipeline._check_missing_initialization(recipe, path)
    assert stranded.exists() and not path.exists()
    _touch_out(tmp_path, "slow/Stack_D1/cmd_42/TRAINING_COMPLETE.json")
    with pytest.raises(FileNotFoundError, match="Missing shared initialization"):
        pipeline._check_missing_initialization(recipe, path)
    assert not path.exists()
