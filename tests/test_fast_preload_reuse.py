from collections import Counter

import h5py
import numpy as np
import pytest
import torch

from caf_vla import cache_builder as cache
from caf_vla import train_stage2_fast as train
from caf_vla.data_pack import Stage2CachedFastDataset
from caf_vla.geometry import ResidualScale6D
from test_caf_core import _synthetic_pack


@pytest.mark.parametrize(("target", "modes"), [
    ("cmd", ("cmd_pred",)),
    ("motion", ("r_pred", "r_gt")),
])
def test_calibration_and_preload_share_plan_payload(tmp_path, monkeypatch, target, modes):
    slow = _synthetic_pack(tmp_path)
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
        if name in ("pred_norm_chunks", "actions_motion_7d"):
            readings[name] += 1
        return read(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", count_reads)

    def load(mode, reuse):
        readings.clear()
        calibration = train.collect_training_measure_calibration_residuals(
            tmp_path, anchor, mode, train_horizon=3, clamp_tail_anchor=True, n_samples=73,
            sampling_alpha=0.35, return_full_metadata=True, preload_plan_chunks=reuse,
        )
        plans = calibration.pop("preloaded_plan_chunks", None)
        ds = Stage2CachedFastDataset(
            tmp_path, anchor, wrist, mode, "fresh", ResidualScale6D(np.ones(6, dtype=np.float32)),
            train_horizon=3, clamp_tail_anchor=True, sampling_alpha=0.35, use_wrist_vis=False,
            fit_stats_file="fit_stats.json",
        )
        ds.preload_caches_to_ram(preloaded_plan_chunks=plans)
        if reuse and mode != "r_gt":
            assert plans[1] is ds._ram_chunks and plans[1].shape[-1] == 7
        else:
            assert plans is None
        batch = ds.get_batch_from_ram(np.array([2, 3, 0, 2, 7]), "cpu", rng=np.random.default_rng(119))
        return calibration, batch, readings.copy()

    for mode in modes:
        before, before_batch, before_reads = load(mode, False)
        after, after_batch, after_reads = load(mode, True)
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])
        for name, value in before_batch.items():
            if value is None:
                assert after_batch[name] is None
            else:
                torch.testing.assert_close(value, after_batch[name], rtol=0, atol=0)
        assert after_reads["pred_norm_chunks"] == 1
        if mode == "r_gt":
            assert after_reads == before_reads
        else:
            assert before_reads["pred_norm_chunks"] == 2
            assert 2 * after_reads["actions_motion_7d"] == before_reads["actions_motion_7d"]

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
