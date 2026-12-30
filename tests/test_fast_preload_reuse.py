import json
from collections import Counter

import h5py
import numpy as np
import pytest
import torch

from caf_vla import cache_builder as cache
from caf_vla import train_stage2_fast as train
from caf_vla.data_pack import Stage2CachedFastDataset
from caf_vla.geometry import ResidualScale6D, compute_split_sha256
from test_caf_core import _synthetic_pack


@pytest.mark.parametrize(("target", "modes"), [
    ("cmd", ("cmd_pred",)),
    ("motion", ("r_pred", "r_gt")),
])
def test_calibration_and_preload_share_plan_payload(tmp_path, monkeypatch, target, modes):
    slow = _synthetic_pack(tmp_path)
    if target == "cmd":
        # Exercise a 7D pack with no mobile-base field, and the 12D path in both motion modes.
        manifest_path = tmp_path / "manifest.json"
        stats_path = tmp_path / "fit_stats.json"
        manifest = json.loads(manifest_path.read_text())
        stats = json.loads(stats_path.read_text())
        manifest.pop("manifest_sha256")
        manifest["action_dim"] = 7
        digest = compute_split_sha256(manifest)
        manifest["manifest_sha256"] = stats["manifest_sha256"] = slow.checkpoint_identity["manifest_sha256"] = digest
        manifest_path.write_text(json.dumps(manifest))
        stats_path.write_text(json.dumps(stats))
        with h5py.File(tmp_path / "fit_256.hdf5", "r+") as hp:
            for grp in hp["episodes"].values():
                del grp["base_action"]
    else:
        with h5py.File(tmp_path / "fit_256.hdf5", "r+") as hp:
            hp["episodes/b/base_action"][1, 4] = 1.0
    slow.checkpoint_identity["target_type"] = target
    anchor = tmp_path / "anchor.h5"
    wrist = tmp_path / "wrist.npy"
    cache.build_anchor_cache_and_run_c1_audit(
        slow, tmp_path, target, anchor, None, run_c1_audit=False, slow_ckpt_sha256="slow",
    )
    cache.build_deepstack_wrist_cache(slow, tmp_path, wrist, device="cpu", slow_ckpt_sha256="slow")
    readings = Counter()
    read = h5py.Dataset.__getitem__

    def count_reads(dataset, key):
        name = dataset.name.rsplit("/", 1)[-1]
        if name in ("pred_norm_chunks", "actions_motion_7d", "actions_cmd_7d", "state_11d", "z_star", "base_action"):
            readings[name] += 1
        return read(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", count_reads)

    def load(mode, reuse):
        readings.clear()
        calibration = train.collect_training_measure_calibration_residuals(
            tmp_path, anchor, mode, train_horizon=3, clamp_tail_anchor=True, n_samples=73,
            sampling_alpha=0.35, return_full_metadata=True, preload_plan_chunks=reuse, preload_episodes=reuse,
        )
        plans = calibration.pop("preloaded_plan_chunks", None)
        ds = Stage2CachedFastDataset(
            tmp_path, anchor, wrist, mode, "fresh", ResidualScale6D(np.ones(6, dtype=np.float32)),
            train_horizon=3, clamp_tail_anchor=True, sampling_alpha=0.35, use_wrist_vis=False,
            fit_stats_file="fit_stats.json", preloaded_episodes=calibration.pop("preloaded_episodes", None),
        )
        ds.preload_caches_to_ram(preloaded_plan_chunks=plans)
        if reuse and mode != "r_gt":
            assert plans[1] is ds._ram_chunks and plans[1].shape[-1] == 7
        else:
            assert plans is None
        rng = np.random.default_rng(119)
        batch = ds.get_batch_from_ram(np.array([2, 3, 0, 2, 7]), "cpu", rng=rng)
        fields = (ds.ep_u_cmd, ds.ep_g_demo, ds.ep_dm_mot, ds.ep_state_11d, ds.ep_z_star, ds.ep_arm_active)
        return calibration, batch, readings.copy(), fields, rng.bit_generator.state

    for mode in modes:
        before, before_batch, before_reads, old_fields, old_state = load(mode, False)
        after, after_batch, after_reads, new_fields, new_state = load(mode, True)
        assert old_state == new_state
        for old, new in zip(old_fields, new_fields, strict=True):
            for a, b in zip(old, new, strict=True):
                assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])
        for name, value in before_batch.items():
            if value is None:
                assert after_batch[name] is None
            else:
                torch.testing.assert_close(value, after_batch[name], rtol=0, atol=0)
        assert after_reads["pred_norm_chunks"] == 1
        assert before_reads["pred_norm_chunks"] == (1 if mode == "r_gt" else 2)
        for field in ("actions_cmd_7d", "actions_motion_7d", "state_11d", "z_star", "base_action"):
            if target == "cmd" and field == "base_action":
                assert not before_reads[field] and not after_reads[field]
                continue
            assert after_reads[field] == 2
            assert before_reads[field] == (2 if field == "state_11d" else 4)

    if target == "cmd":
        import shutil
        plans = train.collect_training_measure_calibration_residuals(
            tmp_path, anchor, "cmd_pred", train_horizon=3, clamp_tail_anchor=True, n_samples=73,
            sampling_alpha=0.35, return_full_metadata=True, preload_plan_chunks=True,
        )["preloaded_plan_chunks"]
        replacement = tmp_path / "next.h5"
        shutil.copy2(anchor, replacement)
        replacement.replace(anchor)
        ds = Stage2CachedFastDataset(
            tmp_path, anchor, wrist, "cmd_pred", "fresh", ResidualScale6D(np.ones(6, dtype=np.float32)),
            train_horizon=3, clamp_tail_anchor=True, sampling_alpha=0.35, use_wrist_vis=False,
            fit_stats_file="fit_stats.json",
        )
        with pytest.raises(ValueError, match="do not match"):
            ds.preload_caches_to_ram(preloaded_plan_chunks=plans)

    fit = tmp_path / "fit_256.hdf5"
    episodes = train.collect_training_measure_calibration_residuals(
        tmp_path, anchor, modes[0], train_horizon=3, n_samples=73,
        return_full_metadata=True, preload_episodes=True,
    )["preloaded_episodes"]
    with h5py.File(fit, "r+") as hp:
        hp.attrs["replaced"] = "changed fit pack"
    with pytest.raises(ValueError, match="do not match the fit pack"):
        Stage2CachedFastDataset(
            tmp_path, anchor, wrist, modes[0], "fresh", ResidualScale6D(np.ones(6, dtype=np.float32)),
            use_wrist_vis=False, fit_stats_file="fit_stats.json", preloaded_episodes=episodes,
        )
