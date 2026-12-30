from __future__ import annotations
import argparse
import errno
import gc
import json
import math
import os
import random
import sys
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Tuple, Union
import h5py
import numpy as np
import torch
import torch.multiprocessing as tmp_mp
from torch.utils.data import DataLoader, WeightedRandomSampler

try:
    tmp_mp.set_sharing_strategy("file_system")
except Exception:
    pass
from caf_vla.visual_identity import same_visual
from caf_vla.precision import enforce_strict_fp32_no_tf32, peak10_milestones
from caf_vla.ckpt_io import prepared_fast_input, stage_ckpt_for_load
from caf_vla.data_pack import (
    context_rows,
    resident_context,
    PreloadedEpisodes,
    _file_identity,
    Stage2CachedFastDataset,
    _read_fast_episode,
    _anchor_identity,
    validate_c1_provenance,
    build_power_law_sample_weights,
    resolve_b1_by_task,
    resolve_robot_by_task,
    resolve_stats_path,
)
from caf_vla.fast_compensator import (
    FastCompensator,
    FastCompensatorConfig,
    ModelEMA,
    _validate_fast_loss,
    compute_stage2_fast_loss,
)
from caf_vla.geometry import (
    NominalMapB1,
    PerRobotResidualScale6D,
    ResidualScale6D,
    ResidualScaleLike,
    ZScoreNormalizer,
    residual_scale_from_dict,
    resolve_robot_id,
    resolve_stats_bundle,
    weighted_quantile_nd,
)

enforce_strict_fp32_no_tf32()


def _mapped_wrist_prefetch_depth() -> int:
    depth = os.environ.get("CAF_FAST_MMAP_PREFETCH", "2").strip()
    if depth not in ("0", "1", "2", "3", "4"):
        raise ValueError("CAF_FAST_MMAP_PREFETCH must be between 0 and 4")
    return int(depth)


def _prefetch_ram_batches(load, indices, batch_size, batches, depth):
    def batch_at(index):
        return indices[index * batch_size : (index + 1) * batch_size]

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = deque(pool.submit(load, batch_at(index)) for index in range(min(depth, batches)))
        try:
            for index in range(batches):
                batch = pending.popleft().result()
                if index + depth < batches:
                    pending.append(pool.submit(load, batch_at(index + depth)))
                yield batch
        finally:
            for future in pending:
                future.cancel()


def _transfer_mapped_wrist_batch(batch, device, *, host_steps=False):
    def transfer_wrist(value):
        if value is not None:
            return value.to(device=device, dtype=torch.float32, non_blocking=True)
        return None

    live = batch["vis_tokens"]
    anchor = batch["vis_anchor_tokens"]
    moved = {
        name: value if value is None or (host_steps and name in ("step_h", "obs_step_h"))
        else value.to(device=device, non_blocking=True)
        for name, value in batch.items()
        if name not in ("vis_tokens", "vis_anchor_tokens", "_wrist_pair")
    }
    if "_wrist_pair" in batch:
        pair = transfer_wrist(batch["_wrist_pair"])
        moved["vis_tokens"], moved["vis_anchor_tokens"] = pair.chunk(2)
    else:
        moved["vis_tokens"] = transfer_wrist(live)
        moved["vis_anchor_tokens"] = moved["vis_tokens"] if anchor is live else transfer_wrist(anchor)
    return moved


def stage2_schedule(steps_per_epoch, epochs, min_steps, max_steps=None, stop_at_epoch=None):
    if steps_per_epoch < 1 or epochs < 1 or min_steps < 0:
        raise ValueError("Invalid Stage-2 schedule")
    if max_steps is not None and (max_steps < 1 or min_steps > max_steps):
        raise ValueError("Step cap must be positive and at least min_steps")
    epochs = max(epochs, math.ceil(min_steps / steps_per_epoch))
    if stop_at_epoch is not None:
        if not 1 <= stop_at_epoch <= epochs or stop_at_epoch * steps_per_epoch < min_steps:
            raise ValueError("stop_at_epoch conflicts with the training budget")
        epochs = stop_at_epoch
    total = epochs * steps_per_epoch
    if max_steps is not None:
        total = min(total, max_steps)
    return epochs, total


def _validate_cache_identity(anchor, wrist, dataset):
    from caf_vla.data_pack import open_wrist_cache

    with h5py.File(anchor, "r") as ha, open_wrist_cache(wrist) as hw:
        for key in (
            "seed", "normalizer_sha256", "manifest_sha256", "slow_ckpt_sha256", "target_type",
            "use_csdw_weights", "smoke_run",
        ):
            if key not in ha.attrs or ha.attrs[key] != hw.attrs.get(key):
                raise RuntimeError(f"Cache identity mismatch for {key}")
        if not isinstance(hw.attrs.get("smoke_run"), (bool, np.bool_)):
            raise ValueError("Expected boolean wrist smoke_run attribute")
        if bool(ha.attrs["use_csdw_weights"]):
            raise RuntimeError("Stage-2 requires unweighted anchor inputs")
        if ha.attrs["normalizer_sha256"] != dataset.normalizer_sha256:
            raise RuntimeError("Cache normalizer mismatch")
        for src in (ha, hw):
            if src.attrs.get("checkpoint_format") != "raw_bf16" or bool(src.attrs.get("ema_applied", True)):
                raise RuntimeError("Expected raw BF16 cache inputs")
        if dataset.anchor_allow_tf32 is not False or dataset.wrist_allow_tf32 is not False:
            raise RuntimeError("Stage-2 requires non-TF32 input caches")
        if (
            dataset.anchor_action_param_dtype != "torch.bfloat16"
            or ha.attrs.get("euler_accum_dtype") != "torch.float32"
        ):
            raise RuntimeError("Expected BF16 slow weights and FP32 Euler rollout")
        return int(ha.attrs["seed"])


def _save_atomic(payload, path):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def _ema_soup(snapshots, buffers):
    if len(snapshots) != 3:
        raise ValueError("Three EMA snapshots are required")
    return {
        name: (
            torch.stack([sd[name].float() for sd in snapshots]).mean(0)
            if tensor.is_floating_point() and name not in buffers
            else tensor.clone()
        )
        for name, tensor in snapshots[-1].items()
    }


def _load_reference_fast_scale(ref_path: str, lock_free_bound: bool = True):
    import hashlib

    p = stage_ckpt_for_load(ref_path)
    raw_bytes = p.read_bytes()
    ref_sha = hashlib.sha256(raw_bytes).hexdigest()
    import io
    ref = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    scale = residual_scale_from_dict(ref["residual_scale"])
    raw_b = None
    if lock_free_bound and ref.get("free_bound_raw_cmd") is not None:
        raw_b = np.asarray(ref["free_bound_raw_cmd"], dtype=np.float64)
    meta = {
        "path": str(p.resolve()),
        "sha256": ref_sha,
        "epoch": int(ref.get("epoch", -1)),
        "lock_free_bound": bool(lock_free_bound),
    }
    return (ref, meta, scale, raw_b)


def _seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def evaluate_c1_insample_collapse(
    in_sample_errors_6d: np.ndarray,
    holdout_errors_6d: np.ndarray,
    in_sample_z_star: np.ndarray,
    holdout_z_star: np.ndarray,
    threshold: float = 0.8,
) -> dict:
    err_in = np.asarray(in_sample_errors_6d, dtype=np.float64)
    err_out = np.asarray(holdout_errors_6d, dtype=np.float64)
    z_in = np.asarray(in_sample_z_star, dtype=np.float64)
    z_out = np.asarray(holdout_z_star, dtype=np.float64)
    assert np.isfinite(err_in).all() and np.isfinite(err_out).all(), "Non-finite errors in C1 check!"
    rms_in_all = float(np.sqrt(np.mean(err_in**2)))
    rms_out_all = float(np.sqrt(np.mean(err_out**2))) + 1e-12
    ratio_all = rms_in_all / rms_out_all
    hi_in = z_in > 0.5
    hi_out = z_out > 0.5
    n_hi_in = int(hi_in.sum())
    n_hi_out = int(hi_out.sum())
    assert n_hi_in > 0 and n_hi_out > 0, f"Empty high-comp subset in C1 check (in={n_hi_in}, out={n_hi_out})!"
    rms_in_hi = float(np.sqrt(np.mean(err_in[hi_in] ** 2)))
    rms_out_hi = float(np.sqrt(np.mean(err_out[hi_out] ** 2))) + 1e-12
    ratio_hi = rms_in_hi / rms_out_hi
    passed = ratio_all >= threshold and ratio_hi >= threshold
    return {
        "rms_in_all": round(rms_in_all, 5),
        "rms_out_all": round(rms_out_all, 5),
        "ratio_all": round(ratio_all, 4),
        "ratio_all_raw": float(ratio_all),
        "rms_in_high_comp": round(rms_in_hi, 5),
        "rms_out_high_comp": round(rms_out_hi, 5),
        "ratio_high_comp": round(ratio_hi, 4),
        "ratio_high_comp_raw": float(ratio_hi),
        "n_high_comp_in": n_hi_in,
        "n_high_comp_out": n_hi_out,
        "threshold": threshold,
        "c1_pass_two_stage_direct": bool(passed),
        "recommended_action": "PASS_DIRECT_TWO_STAGE" if passed else "TRIGGER_SYMMETRIC_2FOLD_OOF_PLAN",
    }


def compute_exact_target_frame_weights(
    anc_arr: np.ndarray,
    anc_probs: np.ndarray,
    total_frames: int,
    train_horizon: int,
    clamp_tail_anchor: bool = False,
) -> np.ndarray:
    t0 = anc_arr[:, 0]
    nv = anc_arr[:, 1]
    ep_start = anc_arr[:, 2]
    H = int(train_horizon)
    eff_h = np.minimum(H, nv) if clamp_tail_anchor else np.minimum(H, nv - t0)
    assert np.all(eff_h >= 1)
    w_per_h = anc_probs / eff_h.astype(np.float64)
    w_trans = np.zeros((int(total_frames),), dtype=np.float64)
    for h in range(H):
        active = h < eff_h
        if not np.any(active):
            continue
        t0_a = t0[active]
        nv_a = nv[active]
        ep_a = ep_start[active]
        t0_eff = np.minimum(t0_a, nv_a - 1 - h) if clamp_tail_anchor else t0_a
        g_t = ep_a + t0_eff + h
        np.add.at(w_trans, g_t, w_per_h[active])
    w_sum = float(w_trans.sum())
    assert abs(w_sum - 1.0) < 1e-06, f"Exact target frame weights did not sum to 1.0: got {w_sum}"
    return w_trans / w_sum


def collect_training_measure_calibration_residuals(
    pack_dir: str,
    anchor_cache_h5: str,
    residual_target_mode: Literal["r_gt", "r_pred", "cmd_pred"],
    train_horizon: int = 8,
    clamp_tail_anchor: bool = False,
    n_samples: int = 262144,
    cal_seed: int = 20261213,
    fit_stats_file: str = "fit_stats.json",
    sampling_alpha: float = 0.0,
    return_full_metadata: bool = False,
    *,
    preload_plan_chunks: bool = False,
    preload_episodes: bool = False,
):
    pdir = Path(pack_dir)
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    stats = json.loads(resolve_stats_path(pdir, fit_stats_file).read_text(encoding="utf-8"))
    sb = resolve_stats_bundle(stats, expected_manifest_sha256=manifest["manifest_sha256"])
    robot_names = tuple(sb["robot_names"])
    robot_by_task = resolve_robot_by_task(manifest)
    b1 = NominalMapB1.from_dict(stats["b1"])
    b1_by_task = resolve_b1_by_task(stats, manifest)
    u_norm = sb["u_norm"]
    dm_norm = sb["dm_norm"]
    expected_sha = manifest["manifest_sha256"]
    expected_norm_sha = str(sb["normalizer_sha256"])
    expected_target = "cmd" if residual_target_mode == "cmd_pred" else "motion"
    ep_keys = manifest["fit_episode_keys"]
    ep_tasks = manifest["fit_episode_tasks"]
    ep_lens = manifest["fit_episode_lengths"]
    uniq_tasks = list(manifest["tasks"])
    t2id = {t: i for i, t in enumerate(uniq_tasks)}
    b1_A_by_tid = np.stack([b1_by_task.get(t, b1).A for t in uniq_tasks], axis=0).astype(np.float64)
    b1_b_by_tid = np.stack([b1_by_task.get(t, b1).b for t in uniq_tasks], axis=0).astype(np.float64)
    anchors = []
    anc_tids = []
    anc_rids = []
    task_to_idx: Dict[str, list] = {}
    ep_start_g = 0
    for ep_i, (task, T) in enumerate(zip(ep_tasks, ep_lens)):
        nv = max(0, int(T) - 1)
        tid = t2id[task]
        rid = resolve_robot_id(robot_by_task.get(task, "Panda"), robot_names=robot_names)
        for t0 in range(nv):
            a_idx = len(anchors)
            anchors.append((t0, nv, ep_start_g))
            anc_tids.append(tid)
            anc_rids.append(rid)
            task_to_idx.setdefault(task, []).append(a_idx)
        ep_start_g += nv
    anc_arr = np.asarray(anchors, dtype=np.int64)
    anc_tids_arr = np.asarray(anc_tids, dtype=np.int64)
    anc_rids_arr = np.asarray(anc_rids, dtype=np.int64)
    probs = build_power_law_sample_weights(task_to_idx, len(anc_arr), sampling_alpha=sampling_alpha)
    del anchors, anc_tids, anc_rids, task_to_idx
    reuse_plans = preload_plan_chunks and return_full_metadata and residual_target_mode != "r_gt"
    u_list, b1_gt_list, z_list, rid_list, arm_list = ([], [], [], [], [])
    is_12d = int(manifest.get("action_dim", 7)) == 12
    episodes = None
    original_fit = pdir / "fit_256.hdf5"
    fit_path = Path(prepared_fast_input(original_fit))
    with h5py.File(fit_path, "r") as hp:
        if preload_episodes and return_full_metadata:
            source = _anchor_identity(hp)
            pack_source = source if fit_path == original_fit else _file_identity(original_fit.stat())
            episodes = PreloadedEpisodes(fit_path, pack_source, source, expected_sha, tuple(ep_keys), [])
        for ep_i, (ek, task, T) in enumerate(zip(ep_keys, ep_tasks, ep_lens)):
            nv = max(0, int(T) - 1)
            grp = hp["episodes"][ek]
            if episodes is not None:
                episode = _read_fast_episode(grp, is_12d, ek)
                episodes.rows.append(episode)
                u_ep, dm_source, z_ep = episode.cmd[:, :6], episode.motion, episode.z_star
            else:
                u_ep = grp["actions_cmd_7d"][:, :6].astype(np.float32)
                dm_source = grp["actions_motion_7d"]
                z_ep = grp["z_star"][:].astype(np.float32)
            assert (
                len(u_ep) == len(dm_source) == len(z_ep) == nv
            ), f"Calibration episode {ep_i} ({ek}) length mismatch: expected {nv}, got u={len(u_ep)}, dm={len(dm_source)}, z={len(z_ep)}"
            rid = resolve_robot_id(robot_by_task.get(task, "Panda"), robot_names=robot_names)
            u_list.append(u_ep)
            if not reuse_plans:
                dm_ep = dm_source if episodes is not None else dm_source[:, :6].astype(np.float32)
                b1_gt_list.append(b1_by_task.get(task, b1).predict_np(dm_ep))
            z_list.append(z_ep)
            rid_list.append(np.full((nv,), rid, dtype=np.int64))
            if is_12d:
                b1_diag = stats.get("b1_diagnostics") or {}
                req_robs = set(manifest.get("robot_names") or sb.get("robot_names") or ())
                if (
                    int(sb["schema_version"]) < 63
                    or (not b1_diag)
                    or (not req_robs.issubset(set(b1_diag.keys())))
                    or (not all(isinstance(d, dict) and d.get("b1_arm_active_only") is True for d in b1_diag.values()))
                ):
                    raise ValueError("12D calibration requires schema_version>=63 with b1_arm_active_only=True")
            if episodes is not None:
                arm_list.append(episode.arm_active.astype(bool))
            elif is_12d:
                if "base_action" not in grp:
                    raise ValueError(f"12D calibration episode {ek} missing required base_action dataset")
                ba = grp["base_action"][:]
                if ba.shape != (nv, 5) or (not np.isfinite(ba).all()):
                    raise ValueError(f"12D calibration episode {ek} has invalid base_action shape/values: {ba.shape}")
                arm_list.append((ba[:, 4] <= 0.0).astype(bool))
            else:
                arm_list.append(np.ones((nv,), dtype=bool))
    flat_u = np.concatenate(u_list, axis=0)
    flat_b1_gt = np.concatenate(b1_gt_list, axis=0) if not reuse_plans else None
    flat_z = np.concatenate(z_list, axis=0)
    flat_rid = np.concatenate(rid_list, axis=0)
    flat_arm_active = np.concatenate(arm_list, axis=0)
    del u_list, b1_gt_list, z_list, rid_list, arm_list
    with h5py.File(anchor_cache_h5, "r") as ha:
        assert bool(ha.attrs.get("complete", False)) is True, "Incomplete anchor_cache_h5 in calibration!"
        assert (
            str(ha.attrs.get("manifest_sha256", "")) == expected_sha
        ), "Manifest SHA mismatch in calibration!"
        anc_norm_sha = str(ha.attrs.get("normalizer_sha256", ""))
        if anc_norm_sha:
            assert (
                anc_norm_sha == expected_norm_sha
            ), f"Normalizer SHA mismatch in calibration: cache={anc_norm_sha[:12]} vs stats={expected_norm_sha[:12]}"
        got_target = str(ha.attrs.get("target_type", ""))
        assert (
            got_target == expected_target
        ), f"Target mismatch: '{residual_target_mode}' expects '{expected_target}', got '{got_target}'"
        assert ha["pred_norm_chunks"].shape[0] == len(
            anc_arr
        ), f"Calibration anchor row mismatch: cache={ha['pred_norm_chunks'].shape[0]} vs manifest={len(anc_arr)}"
        plans = ha["pred_norm_chunks"]
        K = int(plans.shape[1])
        chunks_all = None
        if residual_target_mode != "r_gt":
            if reuse_plans:
                plan_source = _anchor_identity(ha)
            chunks_all = plans[:] if reuse_plans else plans[..., :6]
    if return_full_metadata and residual_target_mode == "r_gt":
        w_trans = compute_exact_target_frame_weights(
            anc_arr=anc_arr,
            anc_probs=probs,
            total_frames=len(flat_u),
            train_horizon=train_horizon,
            clamp_tail_anchor=clamp_tail_anchor,
        )
        if not np.all(flat_arm_active):
            w_trans = np.where(flat_arm_active, w_trans, 0.0)
            w_sum = float(w_trans.sum())
            if w_sum <= 0.0:
                raise ValueError("No arm-active frames in Stage-2 residual calibration")
            w_trans = w_trans / w_sum
        r_all = (flat_u - flat_b1_gt).astype(np.float32)
        metadata = {
            "residuals": r_all,
            "z_star": flat_z.astype(np.float32),
            "robot_ids": flat_rid,
            "weights": w_trans,
            "robot_names": robot_names,
            "stats_schema_version": int(sb["schema_version"]),
            "exact_analytical": True,
        }
        if episodes is not None:
            metadata["preloaded_episodes"] = episodes
        return metadata
    rng = np.random.default_rng(int(cal_seed))
    idx = rng.choice(len(anc_arr), size=int(n_samples), replace=True, p=probs)
    t0 = anc_arr[idx, 0]
    nv = anc_arr[idx, 1]
    ep_start = anc_arr[idx, 2]
    eff_h = (
        np.minimum(int(train_horizon), nv) if clamp_tail_anchor else np.minimum(int(train_horizon), nv - t0)
    )
    h = np.floor(rng.random(int(n_samples)) * eff_h).astype(np.int64)
    k = rng.integers(0, K, size=int(n_samples), dtype=np.int64)
    t0_eff = np.minimum(t0, nv - 1 - h) if clamp_tail_anchor else t0
    g_t0 = ep_start + t0_eff
    g_t = g_t0 + h
    u_sel = flat_u[g_t]
    z_sel = flat_z[g_t]
    rid_sel = anc_rids_arr[idx]
    if residual_target_mode == "r_gt":
        r_cal = u_sel - flat_b1_gt[g_t]
    else:
        assert chunks_all is not None
        p_sel = chunks_all[g_t0, k, h, :6].astype(np.float32, copy=False)
        if residual_target_mode == "cmd_pred":
            b_sel = u_norm.unnormalize(p_sel)
        else:
            dm_sel = dm_norm.unnormalize(p_sel).astype(np.float64)
            tids_sel = anc_tids_arr[idx]
            b_sel = (np.einsum("bj,bij->bi", dm_sel, b1_A_by_tid[tids_sel]) + b1_b_by_tid[tids_sel]).astype(
                np.float32
            )
        r_cal = u_sel - b_sel
    if not np.all(flat_arm_active):
        arm_sel = flat_arm_active[g_t]
        if not np.any(arm_sel):
            raise ValueError("No arm-active frames in sampled Stage-2 residual calibration")
        r_cal = r_cal[arm_sel]
        z_sel = z_sel[arm_sel]
        rid_sel = rid_sel[arm_sel]
    if return_full_metadata:
        metadata = {
            "residuals": r_cal.astype(np.float32),
            "z_star": z_sel.astype(np.float32),
            "robot_ids": rid_sel,
            "weights": None,
            "robot_names": robot_names,
            "stats_schema_version": int(sb["schema_version"]),
            "exact_analytical": False,
        }
        if episodes is not None:
            metadata["preloaded_episodes"] = episodes
        if reuse_plans:
            metadata["preloaded_plan_chunks"] = (plan_source, chunks_all)
        return metadata
    return (r_cal.astype(np.float32), z_sel.astype(np.float32))


def fit_stage2_residual_scale(
    pack_dir: str,
    anchor_cache_h5: str,
    residual_target_mode: Literal["r_gt", "r_pred", "cmd_pred"],
    action_horizon: int = 16,
    clamp_tail_anchor: bool = False,
    fit_stats_file: str = "fit_stats.json",
    sampling_alpha: float = 0.0,
    per_robot: bool = False,
) -> ResidualScaleLike:
    cal = collect_training_measure_calibration_residuals(
        pack_dir=pack_dir,
        anchor_cache_h5=anchor_cache_h5,
        residual_target_mode=residual_target_mode,
        train_horizon=action_horizon,
        clamp_tail_anchor=clamp_tail_anchor,
        fit_stats_file=fit_stats_file,
        sampling_alpha=sampling_alpha,
        return_full_metadata=True,
    )
    if per_robot:
        return PerRobotResidualScale6D.fit_weighted(
            residuals=cal["residuals"],
            robot_ids=cal["robot_ids"],
            sample_weights=cal["weights"],
            robot_names=cal["robot_names"],
        )
    w = cal["weights"]
    if w is None:
        return ResidualScale6D.fit(cal["residuals"])
    arr = np.asarray(cal["residuals"], dtype=np.float64)
    rms = np.sqrt(np.sum(w[:, None] * (arr * arr), axis=0) / float(w.sum()))
    return ResidualScale6D(sigma=np.maximum(rms, 0.001).astype(np.float32))


def fit_free_regime_bound_raw(
    pack_dir: str,
    anchor_cache_h5: str,
    residual_target_mode: Literal["r_gt", "r_pred", "cmd_pred"],
    action_horizon: int = 8,
    clamp_tail_anchor: bool = False,
    z_free_thresh: float = 0.2,
    quantile: float = 0.95,
    fit_stats_file: str = "fit_stats.json",
    sampling_alpha: float = 0.0,
    per_robot: bool = False,
) -> np.ndarray:
    cal = collect_training_measure_calibration_residuals(
        pack_dir=pack_dir,
        anchor_cache_h5=anchor_cache_h5,
        residual_target_mode=residual_target_mode,
        train_horizon=action_horizon,
        clamp_tail_anchor=clamp_tail_anchor,
        fit_stats_file=fit_stats_file,
        sampling_alpha=sampling_alpha,
        return_full_metadata=True,
    )
    return _calibrate_tau0_raw_from_cal(
        cal, z_free_thresh=z_free_thresh, quantile=quantile, per_robot=per_robot
    )


def _calibrate_tau0_raw_from_cal(
    cal: dict, z_free_thresh: float = 0.2, quantile: float = 0.95, per_robot: bool = False
) -> np.ndarray:
    r_cal = cal["residuals"]
    z_cal = cal["z_star"]
    w_cal = cal["weights"]
    rid_cal = cal["robot_ids"]
    robot_names = cal["robot_names"]
    fmask = z_cal < float(z_free_thresh)
    if w_cal is not None:
        fmask = fmask & (w_cal > 0.0)
    assert bool(np.any(fmask)), f"No calibration samples with z_star < {z_free_thresh}!"
    global_tau = np.maximum(
        weighted_quantile_nd(
            np.abs(r_cal[fmask]), None if w_cal is None else w_cal[fmask], float(quantile)
        ).astype(np.float64),
        0.001,
    )
    if not per_robot:
        return global_tau
    R = len(robot_names)
    tau_by_rob = np.zeros((R, 6), dtype=np.float64)
    for r_idx in range(R):
        rmask = fmask & (rid_cal == r_idx)
        if not np.any(rmask):
            tau_by_rob[r_idx] = global_tau
        else:
            tau_by_rob[r_idx] = np.maximum(
                weighted_quantile_nd(
                    np.abs(r_cal[rmask]), None if w_cal is None else w_cal[rmask], float(quantile)
                ).astype(np.float64),
                0.001,
            )
    return tau_by_rob


def _backward_fast(model, optimizer, loss, checks, training_step):
    try:
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
        valid = torch.stack([*checks, torch.isfinite(norm)]).tolist()
        finite_grad = valid.pop()
        _validate_fast_loss(valid, training_step)
        if not finite_grad:
            raise RuntimeError("Stage-2 gradient norm is non-finite")
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        raise


def _add_grad_stats(stats, paired_params, plan_params):
    paired = [p.grad for p in paired_params if p.grad is not None]
    plan = [p.grad for p in plan_params if p.grad is not None]
    if paired or plan:
        norms = torch._foreach_norm(paired + plan, 2.0)
        if paired:
            stats[5] += torch.stack(norms[:len(paired)]).mean()
        if plan:
            stats[6] += torch.stack(norms[len(paired):]).mean()


def _apply_history_noise(cond, normalizer, dm_hist_noise_std, zero_pad_n):
    cond = cond.clone()
    hist_4x6 = cond[:, 9:33].view(-1, 4, 6)
    if zero_pad_n is None:
        zero_pad_n = torch.as_tensor(
            normalizer.normalize(np.zeros((1, 1, 6), dtype=np.float32)),
            device=cond.device,
            dtype=hist_4x6.dtype,
        )
    valid_hist = ((hist_4x6 - zero_pad_n).abs().sum(dim=-1, keepdim=True) > 1e-06).to(
        hist_4x6.dtype
    )
    hist_4x6 = hist_4x6 + torch.randn_like(hist_4x6) * float(dm_hist_noise_std) * valid_hist
    cond[:, 9:33] = hist_4x6.view(-1, 24)
    return cond, zero_pad_n


def apply_training_plan_noise(
    cond: torch.Tensor,
    pchunk: Optional[torch.Tensor],
    sh: torch.Tensor,
    plan_noise_std: float,
    train_horizon: int,
    use_plan_kv: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    sigma = float(plan_noise_std)
    assert math.isfinite(sigma) and sigma >= 0.0, f"plan_noise_std must be finite >= 0, got {plan_noise_std}!"
    if sigma == 0.0:
        return (cond, pchunk)
    denom = float(max(int(train_horizon) - 1, 1))
    if use_plan_kv:
        assert pchunk is not None, "apply_training_plan_noise with use_plan_kv=True requires non-None pchunk!"
        B, H, _ = pchunk.shape
        h_grid = (0.5 + 0.5 * (torch.arange(H, device=pchunk.device, dtype=pchunk.dtype) / denom)).clamp(
            max=1.0
        )
        h_grid = h_grid.view(1, H, 1)
        chunk_eps = torch.randn((B, 1, 6), device=pchunk.device, dtype=pchunk.dtype)
        step_eps = torch.randn((B, H, 6), device=pchunk.device, dtype=pchunk.dtype)
        corr_eps = (chunk_eps + step_eps) * (math.sqrt(0.5) * sigma)
        pchunk_out = pchunk.clone()
        pchunk_out[:, :, :6] = pchunk_out[:, :, :6] + corr_eps * h_grid
        cond_out = cond.clone()
        b_idx = torch.arange(B, device=cond.device)
        cond_out[:, :6] = pchunk_out[b_idx, sh.long(), :6]
        return (cond_out, pchunk_out)
    h_scale = (0.5 + 0.5 * (sh.float() / denom)).clamp(max=1.0).unsqueeze(1)
    cond_out = cond.clone()
    cond_out[:, :6] = cond_out[:, :6] + torch.randn_like(cond[:, :6]) * (sigma * h_scale)
    return (cond_out, pchunk)


def _append_jsonl_resilient(path: Path, rec: dict, pending: list, *, max_pending: int = 200) -> None:
    line = json.dumps(rec) + "\n"
    first_record = int(pending[:1] == ["\n"])
    if len(pending) - first_record >= max_pending:
        del pending[first_record : len(pending) - max_pending + 1]
    pending.append(line)
    payload = "".join(pending)
    fh = None
    try:
        fh = open(path, "a", encoding="utf-8")
    except OSError as exc:
        print(f"[LOG WARN] Transient error opening {path.name} (training continues): {exc}", file=sys.stderr, flush=True)
        return
    try:
        if fh.write(payload) != len(payload):
            raise OSError(errno.EIO, "Short training log write")
        fh.flush()
        fh.close()
        fh = None
        pending.clear()
    except OSError as exc:
        pending[:] = ["\n"]
        print(f"[LOG WARN] Transient error writing {path.name} (training continues): {exc}", file=sys.stderr, flush=True)
    finally:
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass


def train_fast_compensator(
    pack_dir: str,
    anchor_cache_h5: str,
    deepstack_cache_h5: str,
    output_dir: str,
    tier: Literal["S+", "M-4L", "L-4L"] = "M-4L",
    mode: Literal[
        "dual_gated", "dual_gated_e2e", "ungated", "single_contact_gated", "linear_same_input", "proprio_only"
    ] = "ungated",
    residual_target_mode: Literal["r_gt", "r_pred", "cmd_pred"] = "r_gt",
    feedback_mode: Literal["fresh", "stale"] = "fresh",
    use_wrist_vis: bool = True,
    train_horizon: int = 8,
    clamp_tail_anchor: bool = False,
    p_ctx_drop: float = 0.0,
    p_proprio_drop: float = 0.0,
    p_vis_tok_drop: float = 0.0,
    attn_drop: float = 0.1,
    ffn_drop: float = 0.1,
    zero_dm_hist: bool = False,
    zero_c_vis: bool = False,
    zero_vlm_ctx: bool = False,
    use_plan_kv: bool = False,
    plan_kv_mode: Literal["legacy_full", "bounded_local_delta", "bounded_local_raw"] = "legacy_full",
    plan_window_back: int = 1,
    plan_window_fwd: int = 2,
    plan_kv_beta_init: float = 0.05,
    p_plan_drop: float = 0.0,
    p_live_delta_drop: float = 0.0,
    ema_warmup: bool = False,
    use_gripper_head: bool = False,
    gripper_kappa: float = 2.5,
    lambda_g: float = 0.0,
    vis_bottleneck_rank: int = 0,
    visual_readout_mode: Literal[
        "live_kv", "anchor_kv", "rcwr_contrast", "riper_paired", "regime_split_gated"
    ] = "live_kv",
    role_attn_mask: bool = False,
    bounded_free_head: bool = False,
    free_bound_quantile: float = 0.95,
    free_bound_raw_override: Optional[Tuple[float, ...]] = None,
    detach_gate_in_mix: bool = False,
    lambda_branch: float = 0.0,
    cross_attn_drop: Optional[float] = None,
    plan_noise_std: float = 0.0,
    paired_gain_init: float = 0.09975048911968513,
    paired_gain_lr_mult: float = 1.0,
    soft_rms_delta_ca: bool = False,
    soft_rms_eps: float = 0.1,
    dynamic_alpha_tanh: bool = False,
    additive_plan_kv: bool = False,
    reference_fast: Optional[str] = None,
    reference_lock_bounds: bool = True,
    dynamic_alpha_sigmoid: bool = False,
    dynamic_alpha_rank: int = 8,
    use_motion_shortfall: bool = False,
    shortfall_mode: Optional[Literal["motion_delta", "cmd_prev_plan"]] = None,
    num_r1_queries: int = 1,
    use_fourier_pos: bool = False,
    use_cond_resmlp: bool = False,
    use_final_adaln: bool = False,
    lambda_z_weight: float = 0.0,
    max_steps: Optional[int] = None,
    min_steps: int = 0,
    save_peak10_milestones: bool = False,
    dm_hist_noise_std: float = 0.0,
    k4_empirical_plan_noise: float = 0.0,
    allow_cross_layer_visual_cache: bool = False,
    save_swa_soup: bool = False,
    fit_stats_file: str = "fit_stats.json",
    sampling_alpha: float = 0.0,
    ctx_direct_proj: bool = False,
    per_robot_scale: Optional[bool] = None,
    include_robot_id: Optional[bool] = None,
    expected_deepstack_idx: Optional[int] = None,
    expected_num_rollouts_k: Optional[int] = None,
    expected_anchor_num_inference_timesteps: Optional[int] = None,
    expected_anchor_action_param_dtype: Optional[str] = None,
    allow_single_pass_c1_logged: bool = False,
    ignore_c1_for_debug: bool = False,
    smoke: bool = False,
    vlm_dim: int = 2560,
    d_cond: int = 128,
    epochs: int = 25,
    stop_at_epoch: Optional[int] = None,
    batch_size: int = 256,
    lr: float = 0.0003,
    weight_decay: float = 0.05,
    lambda_q: float = 0.05,
    ema_decay: float = 0.999,
    seed: int = 42,
    save_epochs: Tuple[int, ...] = (),
    num_workers: int = 0,
    preload_ram: bool = False,
    shared_ds_u16_t: Optional[torch.Tensor] = None,
    device: str = "cuda",
) -> Path:
    enforce_strict_fp32_no_tf32()
    if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
        raise RuntimeError("Stage-2 requires FP32 with autocast disabled")
    if smoke:
        if save_peak10_milestones or save_swa_soup:
            raise ValueError("Smoke training does not select checkpoints")
        max_steps = min_steps = 2
        batch_size = min(2, batch_size)
    if save_peak10_milestones and seed != 42:
        raise ValueError("Companion checkpoints are reserved for seed 42")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if float(plan_noise_std) > 0.0 and residual_target_mode != "r_gt":
        raise ValueError(
            f"Guard: plan_noise_std={plan_noise_std} > 0 requires residual_target_mode='r_gt' (unsynced label guard for '{residual_target_mode}')!"
        )
    if float(k4_empirical_plan_noise) > 0.0 and residual_target_mode != "r_gt":
        raise ValueError(
            f"Guard: k4_empirical_plan_noise={k4_empirical_plan_noise} > 0 requires residual_target_mode='r_gt'!"
        )
    eff_shortfall_mode = (
        shortfall_mode
        if shortfall_mode is not None
        else "cmd_prev_plan" if residual_target_mode == "cmd_pred" else "motion_delta"
    )
    if use_motion_shortfall and residual_target_mode == "cmd_pred":
        assert (
            eff_shortfall_mode == "cmd_prev_plan"
        ), "Guard: cmd_pred slow plan lives in u_norm, NEVER subtract dm_norm - u_norm! Use shortfall_mode='cmd_prev_plan'."
    if use_gripper_head:
        assert (
            float(lambda_g) > 0.0
        ), "use_gripper_head=True requires lambda_g > 0.0 (otherwise head_g receives zero supervision)!"
    if detach_gate_in_mix and mode in ("dual_gated_e2e", "single_contact_gated"):
        assert float(lambda_q) > 0.0, "detach_gate_in_mix=True requires lambda_q > 0.0!"
    if visual_readout_mode == "rcwr_contrast":
        assert mode in (
            "dual_gated_e2e",
            "dual_gated",
            "single_contact_gated",
        ), f"rcwr_contrast only modulates gate q_t and requires a gated mode, got '{mode}'!"
        assert float(lambda_q) > 0.0, "rcwr_contrast requires lambda_q > 0.0!"
    loading_start = time.perf_counter()
    anchor_cache_h5 = str(prepared_fast_input(anchor_cache_h5))
    cal = collect_training_measure_calibration_residuals(
        pack_dir=pack_dir,
        anchor_cache_h5=anchor_cache_h5,
        residual_target_mode=residual_target_mode,
        train_horizon=train_horizon,
        clamp_tail_anchor=clamp_tail_anchor,
        fit_stats_file=fit_stats_file,
        sampling_alpha=sampling_alpha,
        return_full_metadata=True,
        preload_plan_chunks=preload_ram,
        preload_episodes=preload_ram,
    )
    print(f"[PERF] phase=fast_calibrated elapsed_s={time.perf_counter() - loading_start:.2f}", flush=True)
    preloaded_plan_chunks = cal.pop("preloaded_plan_chunks", None)
    ref_meta_info: Optional[dict] = None
    ref_ckpt_obj: Optional[dict] = None
    if reference_fast is not None:
        ref_ckpt_obj, ref_meta_info, ref_scale_obj, ref_bound_raw = _load_reference_fast_scale(
            reference_fast, lock_free_bound=reference_lock_bounds
        )
        res_scale = ref_scale_obj
        use_per_robot = isinstance(res_scale, PerRobotResidualScale6D)
        if ref_bound_raw is not None and free_bound_raw_override is None and bounded_free_head:
            free_bound_raw_override = (
                tuple((tuple((float(x) for x in row)) for row in ref_bound_raw))
                if ref_bound_raw.ndim == 2
                else tuple((float(x) for x in ref_bound_raw))
            )
    else:
        use_per_robot = (
            int(cal["stats_schema_version"]) >= 61 if per_robot_scale is None else bool(per_robot_scale)
        )
        if use_per_robot:
            res_scale = PerRobotResidualScale6D.fit_weighted(
                residuals=cal["residuals"],
                robot_ids=cal["robot_ids"],
                sample_weights=cal["weights"],
                robot_names=cal["robot_names"],
            )
        else:
            w_cal = cal["weights"]
            if w_cal is None:
                res_scale = ResidualScale6D.fit(cal["residuals"])
            else:
                arr = np.asarray(cal["residuals"], dtype=np.float64)
                rms = np.sqrt(np.sum(w_cal[:, None] * (arr * arr), axis=0) / float(w_cal.sum()))
                res_scale = ResidualScale6D(sigma=np.maximum(rms, 0.001).astype(np.float32))
    (out_path / "residual_scale.json").write_text(json.dumps(res_scale.to_dict(), indent=2), encoding="utf-8")
    free_bound_raw_np: Optional[np.ndarray] = None
    free_bound_std_tuple: Optional[Union[Tuple[float, ...], Tuple[Tuple[float, ...], ...]]] = None
    if bounded_free_head or free_bound_raw_override is not None:
        if free_bound_raw_override is not None:
            free_bound_raw_np = np.asarray(free_bound_raw_override, dtype=np.float64)
            if use_per_robot and free_bound_raw_np.ndim == 1:
                assert free_bound_raw_np.shape == (6,) and np.all(free_bound_raw_np > 0.0)
                free_bound_raw_np = np.broadcast_to(
                    free_bound_raw_np[None, :], (len(cal["robot_names"]), 6)
                ).copy()
            else:
                assert (
                    free_bound_raw_np.shape == (6,) or free_bound_raw_np.shape == (len(cal["robot_names"]), 6)
                ) and np.all(free_bound_raw_np > 0.0)
        else:
            free_bound_raw_np = _calibrate_tau0_raw_from_cal(
                cal, z_free_thresh=0.2, quantile=float(free_bound_quantile), per_robot=use_per_robot
            )
        if isinstance(res_scale, PerRobotResidualScale6D):
            assert free_bound_raw_np.shape == res_scale.sigma_by_robot.shape
            free_bound_std_np = free_bound_raw_np / np.asarray(res_scale.sigma_by_robot, dtype=np.float64)
            free_bound_std_tuple = tuple((tuple((float(x) for x in row)) for row in free_bound_std_np))
        else:
            free_bound_std_np = free_bound_raw_np / np.asarray(res_scale.sigma, dtype=np.float64)
            free_bound_std_tuple = tuple((float(x) for x in free_bound_std_np))
        (out_path / "free_bound_calibration.json").write_text(
            json.dumps(
                {
                    "quantile": float(free_bound_quantile),
                    "override_used": free_bound_raw_override is not None,
                    "per_robot": use_per_robot,
                    "exact_analytical": bool(cal["exact_analytical"]),
                    "sampling_alpha": float(sampling_alpha),
                    "robot_names": list(cal["robot_names"]),
                    "tau0_raw_cmd": np.round(free_bound_raw_np, 6).tolist(),
                    "tau0_std": np.round(free_bound_std_np, 6).tolist(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    eff_use_wrist = bool(use_wrist_vis and mode != "proprio_only")
    if not eff_use_wrist and visual_readout_mode in ("rcwr_contrast", "riper_paired"):
        visual_readout_mode = "live_kv"
    ds = Stage2CachedFastDataset(
        pack_dir=pack_dir,
        anchor_cache_h5=anchor_cache_h5,
        deepstack_cache_h5=deepstack_cache_h5,
        residual_target_mode=residual_target_mode,
        feedback_mode=feedback_mode,
        residual_scale=res_scale,
        action_horizon=16,
        train_horizon=train_horizon,
        clamp_tail_anchor=clamp_tail_anchor,
        expected_deepstack_idx=expected_deepstack_idx,
        fit_stats_file=fit_stats_file,
        sampling_alpha=sampling_alpha,
        use_wrist_vis=eff_use_wrist,
        visual_readout_mode=visual_readout_mode,
        include_robot_id=include_robot_id,
        allow_cross_layer_visual_cache=allow_cross_layer_visual_cache,
        k4_empirical_plan_noise=k4_empirical_plan_noise,
        preloaded_episodes=cal.pop("preloaded_episodes", None),
    )
    slow_seed = _validate_cache_identity(anchor_cache_h5, deepstack_cache_h5, ds)
    if ds.smoke_run is not smoke:
        raise ValueError("Cache and Stage-2 smoke identities disagree")
    if num_workers == 0:
        ds.sample_generator = torch.Generator().manual_seed(seed + 10007)
    if expected_num_rollouts_k is not None:
        assert ds.num_rollouts_k == int(
            expected_num_rollouts_k
        ), f"Anchor cache K mismatch: got K={ds.num_rollouts_k}, expected K={int(expected_num_rollouts_k)}!"
    if expected_anchor_num_inference_timesteps is not None:
        assert ds.anchor_num_inference_timesteps == int(
            expected_anchor_num_inference_timesteps
        ), f"Anchor cache ODE step mismatch: got {ds.anchor_num_inference_timesteps}, expected {expected_anchor_num_inference_timesteps}!"
    if expected_anchor_action_param_dtype is not None:
        if ds.anchor_action_param_dtype != str(expected_anchor_action_param_dtype):
            raise RuntimeError(
                f"Anchor cache ActionModel dtype mismatch: got {ds.anchor_action_param_dtype}, expected {expected_anchor_action_param_dtype}!"
            )
    if not smoke and allow_single_pass_c1_logged:
        validate_c1_provenance(
            ds.manifest["num_views"], ds.has_holdout, ds.anchor_c1_evaluated, ds.anchor_c1_reason
        )
    if allow_single_pass_c1_logged and (not ignore_c1_for_debug):
        assert (
            not ds.anchor_oof_2fold
        ), "Protocol guard: 2-Fold OOF anchor caches are permanently banned in single-pass formal training!"
    if not ignore_c1_for_debug and (not allow_single_pass_c1_logged):
        assert (
            ds.anchor_c1_passed or ds.anchor_oof_2fold
        ), "C1 gate: anchor_cache_h5 did NOT pass C1 check and is NOT 2-fold OOF stitched! Run symmetric 2-fold OOF stitching before Stage-2 training (or pass --allow_single_pass_c1_logged under the mainstream 1-pass protocol, or --ignore_c1_for_debug ONLY for smoke tests)."
    sample_weights = ds.build_task_balanced_sample_weights(sampling_alpha=sampling_alpha)
    sample_probs_np = (sample_weights.numpy() / float(sample_weights.sum().item())).astype(np.float64)
    steps_per_epoch = len(ds) // batch_size
    assert steps_per_epoch > 0, f"Dataset ({len(ds)}) smaller than batch_size ({batch_size})!"
    loader = None
    mmap_prefetch = 0
    if preload_ram:
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        ds.preload_caches_to_ram(
            shared_ds_u16_t=shared_ds_u16_t, preloaded_plan_chunks=preloaded_plan_chunks, zero_vlm_ctx=zero_vlm_ctx
        )
        del preloaded_plan_chunks
        print(f"[PERF] phase=fast_ram_ready elapsed_s={time.perf_counter() - loading_start:.2f}", flush=True)
        if device.startswith("cuda"):
            cache_bytes = ds.promote_wrist_cache_to_cuda(torch.device(device))
            if ds._mapped_wrist is not None:
                mmap_prefetch = _mapped_wrist_prefetch_depth()
            if cache_bytes:
                gc.collect()
                print(
                    f"[Stage-2 VRAM] Promoted single-task wrist cache ({cache_bytes / 1000000000.0:.1f} GB) directly to {device} HBM",
                    flush=True,
                )
    else:
        gen = torch.Generator().manual_seed(seed)
        worker_gen = torch.Generator().manual_seed(seed + 10007)
        sampler = WeightedRandomSampler(
            weights=sample_weights, num_samples=len(ds), replacement=True, generator=gen
        )
        raw_pf = os.environ.get("CAF_PREFETCH_FACTOR", "").strip()
        fast_prefetch = int(raw_pf or "8") if num_workers > 0 else None
        if fast_prefetch is not None and fast_prefetch <= 0:
            raise ValueError("CAF_PREFETCH_FACTOR must be positive")
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            generator=worker_gen,
            num_workers=num_workers,
            pin_memory=device.startswith("cuda"),
            persistent_workers=num_workers > 0,
            prefetch_factor=fast_prefetch,
            worker_init_fn=_seed_worker,
            drop_last=True,
        )
        assert len(loader) > 0, f"Stage-2 DataLoader is empty (len(ds)={len(ds)} < batch_size={batch_size})!"
    cfg = FastCompensatorConfig(
        tier=tier,
        mode=mode,
        use_wrist_vis=use_wrist_vis,
        vlm_dim=vlm_dim,
        vis_dim=ds.vis_dim,
        num_vis_tokens=ds.num_vis_tokens,
        cond_in_dim=ds.cond_in_dim,
        ctx_direct_proj=ctx_direct_proj,
        d_cond=d_cond,
        p_ctx_drop=p_ctx_drop,
        p_proprio_drop=p_proprio_drop,
        p_vis_tok_drop=p_vis_tok_drop,
        attn_drop=attn_drop,
        ffn_drop=ffn_drop,
        zero_dm_hist=zero_dm_hist,
        zero_c_vis=zero_c_vis,
        zero_vlm_ctx=zero_vlm_ctx,
        use_plan_kv=use_plan_kv,
        plan_kv_mode=plan_kv_mode,
        plan_window_back=plan_window_back,
        plan_window_fwd=plan_window_fwd,
        plan_kv_beta_init=plan_kv_beta_init,
        p_plan_drop=p_plan_drop,
        p_live_delta_drop=p_live_delta_drop,
        use_gripper_head=use_gripper_head,
        gripper_kappa=gripper_kappa,
        vis_bottleneck_rank=vis_bottleneck_rank,
        visual_readout_mode=visual_readout_mode,
        role_attn_mask=role_attn_mask,
        free_bound_std=free_bound_std_tuple,
        detach_gate_in_mix=detach_gate_in_mix,
        cross_attn_drop=cross_attn_drop,
        paired_gain_init=paired_gain_init,
        paired_gain_lr_mult=paired_gain_lr_mult,
        soft_rms_delta_ca=soft_rms_delta_ca,
        soft_rms_eps=soft_rms_eps,
        dynamic_alpha_tanh=dynamic_alpha_tanh,
        dynamic_alpha_sigmoid=dynamic_alpha_sigmoid,
        dynamic_alpha_rank=dynamic_alpha_rank,
        additive_plan_kv=additive_plan_kv,
        use_motion_shortfall=use_motion_shortfall,
        shortfall_mode=eff_shortfall_mode,
        num_r1_queries=num_r1_queries,
        use_fourier_pos=use_fourier_pos,
        use_cond_resmlp=use_cond_resmlp,
        use_final_adaln=use_final_adaln,
    )
    if ref_ckpt_obj is not None:
        req_ref_keys = ("manifest_sha256", "normalizer_sha256", "slow_ckpt_sha256")
        if not allow_cross_layer_visual_cache and not same_visual(
            ref_ckpt_obj.get("visual_source_v1"), ref_ckpt_obj.get("deepstack_visual_sha256"),
            ds.visual_source_v1, ds.deepstack_visual_sha256,
        ):
            raise ValueError("reference_fast visual identity mismatch")
        for req_k in req_ref_keys:
            exp_v = ds.manifest["manifest_sha256"] if req_k == "manifest_sha256" else getattr(ds, req_k)
            assert str(ref_ckpt_obj.get(req_k)) == str(exp_v), f"reference_fast mismatch on {req_k}!"
    model = FastCompensator(cfg).to(device=device, dtype=torch.float32)
    _use_diag_cache = os.environ.get("CAF_FAST_DIAG_CACHE", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    _diag_has_blocks = hasattr(model, "blocks") and len(model.blocks) > 0
    _diag_paired_params = (
        tuple(p for b in model.blocks for n_p, p in b.named_parameters() if "paired_gain" in n_p)
        if (_use_diag_cache and _diag_has_blocks)
        else ()
    )
    _diag_plan_params = (
        tuple(p for b in model.blocks for n_p, p in b.named_parameters() if "plan_gain" in n_p)
        if (_use_diag_cache and _diag_has_blocks)
        else ()
    )
    _diag_alpha_params = ()
    if _use_diag_cache and _diag_has_blocks:
        if hasattr(model.blocks[0], "paired_gain_logit"):
            _diag_alpha_params = tuple(b.paired_gain_logit for b in model.blocks)
        elif hasattr(model.blocks[0], "paired_gain_bias"):
            _diag_alpha_params = tuple(b.paired_gain_bias for b in model.blocks)
    _jsonl_pending = []
    n_params = sum((p.numel() for p in model.parameters()))
    print(
        f"[Stage-2] tier={tier} mode={mode} target={residual_target_mode} fb={feedback_mode} train_H={train_horizon} alpha={sampling_alpha} vis=({ds.num_vis_tokens}x{ds.vis_dim},tap={ds.visual_tap}) cond={ds.cond_in_dim} ctx_direct={ctx_direct_proj} per_robot={use_per_robot} fast(vis_rank={vis_bottleneck_rank},vis_mode={visual_readout_mode},role_mask={role_attn_mask},bound_r0={free_bound_std_tuple is not None},detach_q={detach_gate_in_mix},l_br={lambda_branch},lq={lambda_q}) params={n_params:,} steps/ep={steps_per_epoch} preload_ram={preload_ram}",
        flush=True,
    )
    model.eval()
    with torch.no_grad():
        probe_idxs = []
        seen_robots = set()
        for t_name, idxs in ds.task_to_indices.items():
            rname = ds.robot_by_task.get(t_name, "Panda")
            if rname not in seen_robots and idxs:
                probe_idxs.extend(idxs[:2])
                seen_robots.add(rname)
        while len(probe_idxs) < min(4, len(ds)):
            probe_idxs.append(len(probe_idxs))
        probe_idxs_np = np.asarray(probe_idxs[: max(4, len(seen_robots) * 2)], dtype=np.int64)
        if preload_ram:
            b0 = ds.get_batch_from_ram(probe_idxs_np, device=device, rng=np.random.default_rng(seed + 9999))
            vis0, vis_a0, ct0, cv0, c39_0, pc0, sh0, obs_sh0, ridx0, bt0 = (
                b0["vis_tokens"],
                b0["vis_anchor_tokens"],
                b0["c_text"],
                b0["c_vis"],
                b0["cond_39d"],
                b0["plan_chunk_norm"],
                b0["step_h"],
                b0["obs_step_h"],
                b0["robot_idx"],
                b0["b_t"],
            )
        else:
            probe_items = [ds[int(i)] for i in probe_idxs_np]
            vis0 = (
                torch.stack([it["vis_tokens"] for it in probe_items]).to(device)
                if ds.use_wrist_vis and ds.visual_readout_mode != "anchor_kv"
                else None
            )
            vis_a0 = (
                torch.stack([it["vis_anchor_tokens"] for it in probe_items]).to(device)
                if ds.use_wrist_vis and ds.visual_readout_mode != "live_kv"
                else None
            )
            ct0 = torch.stack([it["c_text"] for it in probe_items]).to(device)
            cv0 = torch.stack([it["c_vis"] for it in probe_items]).to(device)
            c39_0 = torch.stack([it["cond_39d"] for it in probe_items]).to(device)
            pc0 = torch.stack([it["plan_chunk_norm"] for it in probe_items]).to(device)
            sh0 = torch.stack([it["step_h"] for it in probe_items]).to(device)
            obs_sh0 = torch.stack([it["obs_step_h"] for it in probe_items]).to(device)
            ridx0 = torch.stack([it["robot_idx"] for it in probe_items]).to(device)
            bt0 = torch.stack([it["b_t"] for it in probe_items]).to(device)
        out0 = model(
            vis_tokens=vis0,
            c_text=ct0,
            c_vis=cv0,
            cond_39d=c39_0,
            step_h=sh0,
            plan_chunk_norm=pc0,
            vis_anchor_tokens=vis_a0,
            robot_idx=ridx0,
            obs_step_h=obs_sh0,
        )
        if isinstance(res_scale, PerRobotResidualScale6D):
            sigma_t = torch.as_tensor(
                res_scale.sigma_for_robot_ids(ridx0.cpu().numpy()), device=device, dtype=torch.float32
            )
        else:
            sigma_t = torch.as_tensor(res_scale.sigma, device=device, dtype=torch.float32)
        u0_unclipped = model.compose_command(bt0, out0, sigma_t, clip_bounds=False)
        max_init_err = float((u0_unclipped - bt0).abs().max().item())
        assert max_init_err == 0.0, f"Step-0 residual != 0.0 (got {max_init_err})!"
        if cfg.use_gripper_head:
            assert torch.equal(
                out0["delta_g_logit"], torch.zeros_like(out0["delta_g_logit"])
            ), "Step-0 delta_g_logit != 0.0!"
            assert torch.equal(
                c39_0[:, 6] >= 0.0, out0["g_logit"] >= 0.0
            ), "Step-0 gripper sign differs from open-loop slow gripper!"
    if ds._h5_anc is not None:
        ds._h5_anc.close()
        ds._h5_anc = None
    if ds._h5_ds is not None:
        ds._h5_ds.close()
        ds._h5_ds = None
    model.train()
    optimizer = torch.optim.AdamW(
        model.param_groups_decoupled_wd(lr=lr, weight_decay=weight_decay),
        betas=(0.9, 0.95),
        eps=1e-08,
        fused=bool(device.startswith("cuda") and torch.cuda.is_available()),
    )
    epochs, total_steps = stage2_schedule(steps_per_epoch, epochs, min_steps, max_steps, stop_at_epoch)
    peak_indices = (
        {step: j for j, step in enumerate(peak10_milestones(total_steps))} if save_peak10_milestones else {}
    )
    print(
        f"[Stage-2] min_steps={min_steps} total_steps={total_steps} zero_vlm_ctx={zero_vlm_ctx}", flush=True
    )
    warmup_steps = max(1, int(0.05 * total_steps))
    swa_steps = (
        {max(1, total_steps // 2), max(1, 3 * total_steps // 4), total_steps} if save_swa_soup else set()
    )
    if save_swa_soup and len(swa_steps) != 3:
        raise ValueError("Training budget too small for three distinct EMA snapshots")
    swa_snapshots: list[Dict[str, torch.Tensor]] = []

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=ema_decay, use_warmup=ema_warmup, fixed_fast=True)
    global_step = 0
    t0 = time.perf_counter()
    eff_stop_epoch = math.ceil(total_steps / steps_per_epoch)
    final_ckpt = out_path / "fast_final.pt"
    target_type = "cmd" if residual_target_mode == "cmd_pred" else "motion"
    np_rng = np.random.default_rng(seed)
    hk_rng = np.random.default_rng(seed + 10007)
    stage2_run_uuid = uuid.uuid4().hex
    saved_ckpts_manifest: Dict[str, str] = {}
    ckpt_schema = (
        7
        if use_per_robot or ds.stats_schema_version >= 61 or ds.visual_tap == "pre_merger" or ctx_direct_proj
        else 6
    )

    def save_checkpoint(name, ep, **extra):
        payload = {
            "schema_version": ckpt_schema,
            "stage2_run_uuid": stage2_run_uuid,
            "reference_fast": ref_meta_info,
            "epoch": ep,
            "global_step": int(global_step),
            "scheduler_total_steps": int(total_steps),
            "scheduler_total_epochs": int(epochs),
            "cfg": cfg.__dict__,
            "loss_cfg": {
                "lambda_q": float(lambda_q),
                "lambda_branch": float(lambda_branch),
                "lambda_g": float(lambda_g),
                "lambda_z_weight": float(lambda_z_weight),
            },
            "free_bound_raw_cmd": free_bound_raw_np.tolist() if free_bound_raw_np is not None else None,
            "train_cfg": {
                "seed": int(seed),
                "min_steps": min_steps,
                "zero_vlm_ctx": bool(zero_vlm_ctx),
                "slow_seed": slow_seed,
                "batch_size": int(batch_size),
                "num_rollouts_k": int(ds.num_rollouts_k),
                "steps_per_epoch": int(steps_per_epoch),
                "max_steps": int(max_steps) if max_steps is not None else None,
                "total_steps": int(total_steps),
                "ema_decay": float(ema_decay),
                "ema_warmup": bool(ema_warmup),
                "bounded_free_head": bool(bounded_free_head),
                "free_bound_quantile": float(free_bound_quantile),
                "free_bound_raw_override_used": free_bound_raw_override is not None,
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "sampling_alpha": float(sampling_alpha),
                "plan_noise_std": float(plan_noise_std),
                "dm_hist_noise_std": float(dm_hist_noise_std),
                "k4_empirical_plan_noise": float(k4_empirical_plan_noise),
            },
            "manifest_sha256": ds.manifest["manifest_sha256"],
            "normalizer_sha256": ds.normalizer_sha256,
            "fit_stats_file": fit_stats_file,
            "robot_names": list(ds.robot_names),
            "per_robot_scale": bool(use_per_robot),
            "include_robot_id": bool(ds.include_robot_id),
            "slow_ckpt_sha256": ds.slow_ckpt_sha256,
            "anchor_num_rollouts_k": int(ds.num_rollouts_k),
            "anchor_num_inference_timesteps": ds.anchor_num_inference_timesteps,
            "anchor_action_param_dtype": ds.anchor_action_param_dtype,
            "anchor_allow_tf32": ds.anchor_allow_tf32,
            "wrist_allow_tf32": ds.wrist_allow_tf32,
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32),
            "deepstack_idx": ds.deepstack_idx,
            "visual_tap": ds.visual_tap,
            "token_layout": ds.token_layout,
            "deepstack_visual_sha256": ds.deepstack_visual_sha256,
            "visual_source_v1": ds.visual_source_v1,
            "target_type": target_type,
            "residual_target_mode": residual_target_mode,
            "feedback_mode": feedback_mode,
            "train_horizon": int(train_horizon),
            "clamp_tail_anchor": bool(clamp_tail_anchor),
            "oof_2fold_stitched": bool(ds.anchor_oof_2fold),
            "anchor_c1_passed": bool(ds.anchor_c1_passed),
            "smoke_run": smoke,
            "num_views": ds.manifest["num_views"],
            "has_holdout": ds.has_holdout,
            "c1_reason": ds.anchor_c1_reason,
            "c1_evaluated": ds.anchor_c1_evaluated,
            "c1_passed": ds.anchor_c1_passed,
            "single_pass_allowed": bool(allow_single_pass_c1_logged),
            "single_pass_c1_logged": bool(allow_single_pass_c1_logged and ds.anchor_c1_evaluated),
            "ignore_c1_for_debug": bool(ignore_c1_for_debug),
            "residual_scale": res_scale.to_dict(),
            "ema_state_dict": {k: v.cpu() for k, v in ema.shadow.state_dict().items()},
            "n_params": n_params,
        }
        payload.update(extra)
        _save_atomic(payload, out_path / name)
        saved_ckpts_manifest[name] = name

    from scripts.cluster import OptionalWandbRun
    import re as _re_sl

    _clean_out = _re_sl.sub(r"^\.[0-9a-f]{16,}\.", "", out_path.name)
    _task_lbl = Path(pack_dir).name
    wb = OptionalWandbRun(
        project="caf_stage2",
        name=f"{_task_lbl}_{_clean_out}",
        log_dir=out_path,
        config={"tier": tier, "mode": mode, "seed": seed, "total_steps": total_steps, "lr": lr},
        enabled=not smoke,
    )
    zero_ctx = None
    ctx_tables = None
    if preload_ram and zero_vlm_ctx:
        zero_ctx = torch.zeros((batch_size, ds._ram_ct.shape[1]), device=device, dtype=torch.float32)
    elif preload_ram and not smoke:
        ctx_tables = resident_context(device, ds._ram_ct, ds._ram_cv)
    reached_max_steps = False
    zero_pad_n = None
    ram_batches = None
    try:
        for ep in range(1, eff_stop_epoch + 1):
            if reached_max_steps:
                break
            model.train()
            epoch_stats = torch.zeros(9, device=device, dtype=torch.float64)
            n_b = ep_r0_sat_n = 0
            if preload_ram:
                ep_idx = np_rng.choice(
                    len(ds), size=steps_per_epoch * batch_size, replace=True, p=sample_probs_np
                )
                load_batch = partial(
                    ds.get_batch_from_ram, device="cpu" if mmap_prefetch else device, rng=hk_rng,
                    include_bt=False, pin_mapped_wrist=bool(mmap_prefetch), host_steps=True,
                    defer_context=ctx_tables is not None or zero_ctx is not None,
                )
                batch_count = min(steps_per_epoch, total_steps - global_step) if mmap_prefetch else steps_per_epoch
                ram_batches = _prefetch_ram_batches(load_batch, ep_idx, batch_size, batch_count, mmap_prefetch or 1)
                batch_iter = ram_batches
            else:
                assert loader is not None
                batch_iter = iter(loader)
            batch_wait_sec = 0.0
            batch_wait_start = time.perf_counter()
            for batch in batch_iter:
                if mmap_prefetch:
                    batch = _transfer_mapped_wrist_batch(batch, device, host_steps=True)
                batch_wait_sec += time.perf_counter() - batch_wait_start
                if preload_ram:
                    vis = batch["vis_tokens"]
                    vis_a = batch["vis_anchor_tokens"]
                    if zero_ctx is not None:
                        ct = cv = zero_ctx
                    elif ctx_tables is not None:
                        ct, cv = context_rows(ctx_tables, batch["_context_rows"])
                    else:
                        ct, cv = batch["c_text"], batch["c_vis"]
                    cond = batch["cond_39d"]
                    pchunk = batch["plan_chunk_norm"]
                    sh = batch["step_h"]
                    obs_sh = batch["obs_step_h"]
                    ridx = batch["robot_idx"]
                    r_tar = batch["r_target_std"]
                    z_s = batch["z_star"]
                    g_d = batch["g_demo"]
                    g_v = batch["g_valid"]
                    w_v = batch["w_valid"]
                else:
                    vis = (
                        batch["vis_tokens"].to(device, non_blocking=True)
                        if ds.use_wrist_vis and ds.visual_readout_mode != "anchor_kv"
                        else None
                    )
                    vis_a = (
                        batch["vis_anchor_tokens"].to(device, non_blocking=True)
                        if ds.use_wrist_vis and ds.visual_readout_mode != "live_kv"
                        else None
                    )
                    ct = batch["c_text"].to(device, non_blocking=True)
                    cv = batch["c_vis"].to(device, non_blocking=True)
                    cond = batch["cond_39d"].to(device, non_blocking=True)
                    pchunk = batch["plan_chunk_norm"].to(device, non_blocking=True)
                    sh = batch["step_h"].to(device, non_blocking=True)
                    obs_sh = batch["obs_step_h"].to(device, non_blocking=True)
                    ridx = batch["robot_idx"].to(device, non_blocking=True)
                    r_tar = batch["r_target_std"].to(device, non_blocking=True)
                    z_s = batch["z_star"].to(device, non_blocking=True)
                    g_d = batch["g_demo"].to(device, non_blocking=True)
                    g_v = batch["g_valid"].to(device, non_blocking=True)
                    w_v = batch["w_valid"].to(device, non_blocking=True)
                if float(plan_noise_std) > 0.0:
                    cond, pchunk = apply_training_plan_noise(
                        cond=cond,
                        pchunk=pchunk,
                        sh=sh.to(device=cond.device, non_blocking=True),
                        plan_noise_std=float(plan_noise_std),
                        train_horizon=int(train_horizon),
                        use_plan_kv=bool(use_plan_kv or use_motion_shortfall),
                    )
                if float(dm_hist_noise_std) > 0.0:
                    cond, zero_pad_n = _apply_history_noise(
                        cond, ds.dm_hist_norm, dm_hist_noise_std, zero_pad_n
                    )
                optimizer.zero_grad(set_to_none=True)
                out = model(
                    vis,
                    ct,
                    cv,
                    cond,
                    sh,
                    plan_chunk_norm=pchunk,
                    vis_anchor_tokens=vis_a,
                    robot_idx=ridx,
                    obs_step_h=obs_sh,
                )
                checks = []
                training_step = (ep, global_step)
                losses = compute_stage2_fast_loss(
                    out,
                    r_tar,
                    z_s,
                    w_v,
                    mode=mode,
                    lambda_q=lambda_q,
                    lambda_branch=lambda_branch,
                    g_demo=g_d,
                    g_valid=g_v,
                    lambda_g=lambda_g,
                    lambda_z_weight=lambda_z_weight,
                    training_step=training_step,
                    _training_checks=checks,
                )
                _backward_fast(model, optimizer, losses["loss"], checks, training_step)
                _prev_alpha = None
                if _use_diag_cache:
                    if _diag_has_blocks:
                        _add_grad_stats(epoch_stats, _diag_paired_params, _diag_plan_params)
                        if _diag_alpha_params:
                            _prev_alpha = torch.stack([p.detach() for p in _diag_alpha_params])
                elif hasattr(model, "blocks") and len(model.blocks) > 0:
                    _ga = [
                        p.grad.detach().norm()
                        for b in model.blocks
                        for n_p, p in b.named_parameters()
                        if "paired_gain" in n_p and p.grad is not None
                    ]
                    _gb = [
                        p.grad.detach().norm()
                        for b in model.blocks
                        for n_p, p in b.named_parameters()
                        if "plan_gain" in n_p and p.grad is not None
                    ]
                    if _ga:
                        epoch_stats[5] += torch.stack(_ga).mean()
                    if _gb:
                        epoch_stats[6] += torch.stack(_gb).mean()
                    if hasattr(model.blocks[0], "paired_gain_logit"):
                        _prev_alpha = torch.stack([b.paired_gain_logit.detach().clone() for b in model.blocks])
                    elif hasattr(model.blocks[0], "paired_gain_bias"):
                        _prev_alpha = torch.stack([b.paired_gain_bias.detach().clone() for b in model.blocks])
                _cur_lr_a = float(
                    optimizer.param_groups[-1]["lr"]
                    if paired_gain_lr_mult != 1.0
                    else optimizer.param_groups[0]["lr"]
                )
                optimizer.step()
                if _prev_alpha is not None and _cur_lr_a > 0.0:
                    if _use_diag_cache:
                        _new_alpha = torch.stack([p.detach() for p in _diag_alpha_params])
                    elif hasattr(model.blocks[0], "paired_gain_logit"):
                        _new_alpha = torch.stack([b.paired_gain_logit.detach() for b in model.blocks])
                    else:
                        _new_alpha = torch.stack([b.paired_gain_bias.detach() for b in model.blocks])
                    epoch_stats[7] += (_new_alpha - _prev_alpha).abs().mean() / _cur_lr_a
                if getattr(model, "free_bound_std_t", None) is not None and "r0_std" in out:
                    _tau = (
                        model.free_bound_std_t.view(1, 6)
                        if model.free_bound_std_t.ndim == 1
                        else model.free_bound_std_t.index_select(0, ridx.long())
                    )
                    _sat95 = (out["r0_std"].detach().abs() / _tau.clamp(min=1e-06) > 0.95).float().mean()
                    epoch_stats[8] += _sat95
                    ep_r0_sat_n += 1
                scheduler.step()
                ema.update(model)
                epoch_stats[:5] += torch.stack([
                    losses[key].detach() for key in ("loss", "loss_res", "loss_branch", "loss_gate", "loss_grip")
                ])
                n_b += 1
                global_step += 1
                if global_step == 1:
                    print(f"[PERF] phase=fast_step1 elapsed_s={time.perf_counter() - loading_start:.2f}", flush=True)
                if global_step in swa_steps:
                    swa_snapshots.append(
                        {k: v.detach().cpu().clone() for k, v in ema.shadow.state_dict().items()}
                    )
                if global_step in peak_indices and global_step < total_steps:
                    index = peak_indices[global_step]
                    save_checkpoint(f"fast_peak_{index}.pt", ep, milestone_index=index)
                if global_step >= total_steps:
                    reached_max_steps = True
                    break
                batch_wait_start = time.perf_counter()
            if ram_batches is not None:
                ram_batches.close()
                ram_batches = None
            (
                ep_loss, ep_res, ep_br, ep_gate, ep_grip, ep_grad_alpha_sum,
                ep_grad_beta_sum, ep_disp_alpha_sum, ep_r0_sat_sum,
            ) = epoch_stats.tolist()
            wrist_rows = getattr(ds, "_wrist_rows", None)
            if wrist_rows is not None:
                print(f"[PERF] phase=wrist_rows epoch={ep} hits={wrist_rows.hits} "
                      f"source_reads={wrist_rows.misses}", flush=True)
            rec = {
                "epoch": ep,
                "step": global_step,
                "loss": round(ep_loss / max(n_b, 1), 6),
                "loss_res": round(ep_res / max(n_b, 1), 6),
                "loss_branch": round(ep_br / max(n_b, 1), 6),
                "loss_gate": round(ep_gate / max(n_b, 1), 6),
                "loss_grip": round(ep_grip / max(n_b, 1), 6),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "batch_wait_sec": round(batch_wait_sec, 4),
            }
            if hasattr(model, "rcwr_gamma"):
                rec["rcwr_gamma"] = round(float(model.rcwr_gamma.detach().item()), 5)
                rec["ema_rcwr_gamma"] = round(float(ema.shadow.rcwr_gamma.detach().item()), 5)
            if eff_use_wrist and visual_readout_mode == "riper_paired":
                rec["paired_gain_mean"] = round(
                    float(torch.stack([b.paired_gain.detach().mean() for b in model.blocks]).mean().item()), 5
                )
            elif eff_use_wrist and visual_readout_mode == "regime_split_gated":
                if dynamic_alpha_tanh:
                    rec["regime_alpha_bias_tanh"] = [
                        round(float(torch.tanh(b.paired_gain_cond.bias.detach()).mean().item()), 5)
                        for b in ema.shadow.blocks
                    ]
                elif dynamic_alpha_sigmoid:
                    rec["regime_alpha_bias_sig"] = [
                        round(float(torch.sigmoid(b.paired_gain_bias.detach()).mean().item()), 5)
                        for b in ema.shadow.blocks
                    ]
                    rec["regime_alpha_w2_frob"] = [
                        round(float(b.paired_gain_up.weight.detach().norm().item()), 5) for b in ema.shadow.blocks
                    ]
                    with torch.no_grad():
                        _ema_m = ema.shadow
                        _c_emb = _ema_m._build_cond_emb(
                            cond_f=cond.float(),
                            h_idx=sh.long().to(device=cond.device, non_blocking=True),
                            plan_f=pchunk.float() if pchunk is not None else None,
                            obs_step_h=obs_sh.to(device=cond.device, non_blocking=True),
                            keep_prop_mask=None,
                        )
                        _alphas_all = []
                        for _blk in _ema_m.blocks:
                            _dd = _blk.paired_gain_up(torch.nn.functional.silu(_blk.paired_gain_down(_c_emb)))
                            _al = torch.sigmoid(_blk.paired_gain_bias.view(1, -1) + _dd)
                            _alphas_all.append(_al.mean(dim=-1))
                        _a_samp = torch.stack(_alphas_all, dim=0).mean(dim=0)
                        rec["regime_alpha_mean"] = round(float(_a_samp.mean().item()), 5)
                        rec["regime_alpha_std"] = round(float(_a_samp.std(unbiased=False).item()), 5)
                        rec["regime_alpha_p10_p90"] = [
                            round(float(torch.quantile(_a_samp, 0.1).item()), 5),
                            round(float(torch.quantile(_a_samp, 0.9).item()), 5),
                        ]
                        if torch.any(z_s >= 0.5):
                            rec["regime_alpha_high_z"] = round(float(_a_samp[z_s >= 0.5].mean().item()), 5)
                        if torch.any(z_s < 0.2):
                            rec["regime_alpha_low_z"] = round(float(_a_samp[z_s < 0.2].mean().item()), 5)
                else:
                    rec["regime_alpha_mean"] = round(
                        float(
                            torch.stack(
                                [torch.sigmoid(b.paired_gain_logit.detach()).mean() for b in model.blocks]
                            )
                            .mean()
                            .item()
                        ),
                        5,
                    )
                    rec["ema_alpha_layers"] = [
                        round(float(torch.sigmoid(b.paired_gain_logit.detach()).mean().item()), 5)
                        for b in ema.shadow.blocks
                    ]
            if getattr(model, "is_bounded_plan_kv", False):
                _bfn = torch.tanh if additive_plan_kv else torch.sigmoid
                rec["plan_kv_beta_mean"] = round(
                    float(
                        torch.stack([_bfn(b.plan_gain_logit.detach()).mean() for b in model.blocks]).mean().item()
                    ),
                    5,
                )
                rec["ema_beta_layers"] = [
                    round(float(_bfn(b.plan_gain_logit.detach()).mean().item()), 5) for b in ema.shadow.blocks
                ]
            if n_b > 0:
                rec["grad_norm_alpha"] = round(ep_grad_alpha_sum / n_b, 8)
                rec["grad_norm_beta"] = round(ep_grad_beta_sum / n_b, 8)
                rec["disp_ratio_alpha"] = round(ep_disp_alpha_sum / n_b, 5)
            if ep_r0_sat_n > 0:
                rec["r0_sat_95_frac"] = round(ep_r0_sat_sum / ep_r0_sat_n, 5)
            print(f"[Stage-2] {json.dumps(rec)}", flush=True)
            _append_jsonl_resilient(out_path / "fast_train_log.jsonl", rec, _jsonl_pending)
            wb.log(rec, step=global_step)
            if ep in save_epochs and not reached_max_steps:
                save_checkpoint(f"fast_ep{ep}_ema.pt", ep)
    finally:
        if ram_batches is not None:
            ram_batches.close()
        wrist_rows = getattr(ds, "_wrist_rows", None)
        if wrist_rows is not None:
            wrist_rows.close()
        wb.finish()
    assert global_step == total_steps, f"Incomplete training: {global_step} of {total_steps} steps"
    save_checkpoint(
        final_ckpt.name,
        ep,
        milestone_index=peak_indices.get(total_steps),
        model_state_dict={k: v.cpu() for k, v in model.state_dict().items()},
    )
    if save_swa_soup:
        soup = _ema_soup(swa_snapshots, {k for k, _ in model.named_buffers()})
        save_checkpoint(
            "fast_soup.pt",
            ep,
            ema_state_dict=soup,
            soup_source="ema_shadow",
            swa_soup_steps=sorted(swa_steps),
        )
    comp_tmp = out_path / f".STAGE2_COMPLETE.{stage2_run_uuid[:8]}.tmp"
    comp_tmp.write_text(
        json.dumps(
            {
                "stage2_run_uuid": stage2_run_uuid,
                "smoke_run": smoke,
                "num_views": ds.manifest["num_views"],
                "has_holdout": ds.has_holdout,
                "c1_reason": ds.anchor_c1_reason,
                "c1_evaluated": ds.anchor_c1_evaluated,
                "c1_passed": ds.anchor_c1_passed,
                "single_pass_allowed": bool(allow_single_pass_c1_logged),
                "final_ckpt": final_ckpt.name,
                "saved_ckpts": saved_ckpts_manifest,
                "visual_source_v1": ds.visual_source_v1,
                "epochs": int(eff_stop_epoch),
                "global_step": int(global_step),
                "manifest_sha256": ds.manifest["manifest_sha256"],
                "normalizer_sha256": ds.normalizer_sha256,
                "slow_ckpt_sha256": ds.slow_ckpt_sha256,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(comp_tmp, out_path / "STAGE2_COMPLETE.json")
    return final_ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default=None)
    parser.add_argument("--pack_dir", type=str, required=True)
    parser.add_argument("--anchor_cache_h5", type=str, required=True)
    parser.add_argument("--deepstack_cache_h5", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--tier", type=str, default=None, choices=["S+", "M-4L", "L-4L"])
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=[
            "dual_gated",
            "dual_gated_e2e",
            "ungated",
            "single_contact_gated",
            "linear_same_input",
            "proprio_only",
        ],
    )
    parser.add_argument(
        "--residual_target_mode", type=str, default="r_gt", choices=["r_gt", "r_pred", "cmd_pred"]
    )
    parser.add_argument("--feedback_mode", type=str, default="fresh", choices=["fresh", "stale"])
    parser.add_argument("--no_wrist_vis", action="store_true")
    parser.add_argument("--train_horizon", type=int, default=None)
    parser.add_argument("--clamp_tail_anchor", action="store_true")
    parser.add_argument("--p_ctx_drop", type=float, default=None)
    parser.add_argument("--p_proprio_drop", type=float, default=None)
    parser.add_argument("--p_vis_tok_drop", type=float, default=None)
    parser.add_argument("--attn_drop", type=float, default=None)
    parser.add_argument("--ffn_drop", type=float, default=None)
    parser.add_argument("--zero_dm_hist", action="store_true")
    parser.add_argument("--zero_vlm_ctx", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--min_steps", type=int, default=0)
    parser.add_argument("--save_peak10_milestones", action="store_true")
    parser.add_argument("--zero_c_vis", action="store_true")
    parser.add_argument("--use_plan_kv", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--plan_kv_mode",
        type=str,
        default=None,
        choices=["legacy_full", "bounded_local_delta", "bounded_local_raw"],
    )
    parser.add_argument("--plan_window_back", type=int, default=None)
    parser.add_argument("--plan_window_fwd", type=int, default=None)
    parser.add_argument("--plan_kv_beta_init", type=float, default=None)
    parser.add_argument("--p_plan_drop", type=float, default=None)
    parser.add_argument("--p_live_delta_drop", type=float, default=None)
    parser.add_argument("--ema_warmup", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use_gripper_head", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gripper_kappa", type=float, default=None)
    parser.add_argument("--lambda_g", type=float, default=None)
    parser.add_argument("--lambda_q", type=float, default=None)
    parser.add_argument("--vis_bottleneck_rank", type=int, default=None)
    parser.add_argument(
        "--visual_readout_mode",
        type=str,
        default=None,
        choices=["live_kv", "anchor_kv", "rcwr_contrast", "riper_paired", "regime_split_gated"],
    )
    parser.add_argument("--plan_noise_std", type=float, default=None)
    parser.add_argument("--role_attn_mask", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--bounded_free_head", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--free_bound_quantile", type=float, default=None)
    parser.add_argument("--free_bound_raw_override", type=str, default=None)
    parser.add_argument("--detach_gate_in_mix", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--lambda_branch", type=float, default=None)
    parser.add_argument("--cross_attn_drop", type=float, default=None)
    parser.add_argument("--fit_stats_file", type=str, default=None)
    parser.add_argument("--sampling_alpha", type=float, default=None)
    parser.add_argument("--ctx_direct_proj", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--per_robot_scale", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--include_robot_id", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--stop_at_epoch", type=int, default=None)
    parser.add_argument("--save_epochs_override", type=str, default=None)
    parser.add_argument("--allow_single_pass_c1_logged", action="store_true")
    parser.add_argument("--ignore_c1_for_debug", action="store_true")
    parser.add_argument("--vlm_dim", type=int, default=None)
    parser.add_argument("--d_cond", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--preload_ram", action="store_true")
    parser.add_argument("--paired_gain_init", type=float, default=None)
    parser.add_argument("--paired_gain_lr_mult", type=float, default=None)
    parser.add_argument("--soft_rms_delta_ca", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--soft_rms_eps", type=float, default=None)
    parser.add_argument("--dynamic_alpha_tanh", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--additive_plan_kv", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--reference_fast", type=str, default=None)
    parser.add_argument("--reference_lock_bounds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dynamic_alpha_sigmoid", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dynamic_alpha_rank", type=int, default=None)
    parser.add_argument("--use_motion_shortfall", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--shortfall_mode", type=str, default=None, choices=["motion_delta", "cmd_prev_plan"])
    parser.add_argument("--num_r1_queries", type=int, default=None)
    parser.add_argument("--use_fourier_pos", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use_cond_resmlp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use_final_adaln", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--lambda_z_weight", type=float, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--dm_hist_noise_std", type=float, default=None)
    parser.add_argument("--k4_empirical_plan_noise", type=float, default=None)
    parser.add_argument("--allow_cross_layer_visual_cache", action="store_true")
    parser.add_argument("--expected_deepstack_idx_override", type=int, default=None)
    parser.add_argument("--save_swa_soup", action="store_true")
    parser.add_argument("--force_no_tf32", action="store_true")
    args = parser.parse_args()
    s2 = {}
    vlm_dim_default = 2560
    ds_idx_default: Optional[int] = None
    fit_stats_default = "fit_stats.json"
    alpha_default = 0.0
    exp_anc_n_steps: Optional[int] = None
    exp_anc_act_dtype: Optional[str] = None
    if args.config_yaml is not None:
        from omegaconf import OmegaConf

        cfg_y = OmegaConf.load(args.config_yaml)
        s2 = dict(cfg_y.get("stage2_fast", {}))
        vlm_dim_default = int(cfg_y.framework.qwenvl.get("vl_hidden_dim", 2560))
        ds_idx_default = int(cfg_y.framework.get("deepstack_idx", 0))
        fit_stats_default = str(cfg_y.datasets.vla_data.get("fit_stats_file", "fit_stats.json"))
        alpha_default = float(cfg_y.datasets.vla_data.get("sampling_alpha", 0.0))
        exp_anc_n_steps = int(cfg_y.framework.action_model.get("num_inference_timesteps", 4))
        exp_anc_act_dtype = "torch.bfloat16"
    enforce_strict_fp32_no_tf32()

    def _resolve(name: str, default):
        val = getattr(args, name, None)
        return s2.get(name, default) if val is None else val

    raw_ov = _resolve("free_bound_raw_override", None)
    if isinstance(raw_ov, str):
        raw_ov_tuple = tuple((float(x.strip()) for x in raw_ov.split(",")))
    elif raw_ov is not None:
        raw_ov_tuple = tuple((float(x) for x in raw_ov))
    else:
        raw_ov_tuple = None
    ca_drop_val = _resolve("cross_attn_drop", None)
    train_fast_compensator(
        smoke=args.smoke,
        min_steps=args.min_steps,
        save_peak10_milestones=args.save_peak10_milestones,
        zero_vlm_ctx=bool(args.zero_vlm_ctx or s2.get("zero_vlm_ctx", False)),
        pack_dir=args.pack_dir,
        anchor_cache_h5=args.anchor_cache_h5,
        deepstack_cache_h5=args.deepstack_cache_h5,
        output_dir=args.output_dir,
        tier=args.tier or str(s2.get("tier", "M-4L")),
        mode=args.mode or str(s2.get("mode", "ungated")),
        residual_target_mode=args.residual_target_mode,
        feedback_mode=args.feedback_mode,
        use_wrist_vis=not args.no_wrist_vis,
        train_horizon=int(
            args.train_horizon if args.train_horizon is not None else s2.get("train_horizon", 8)
        ),
        clamp_tail_anchor=bool(args.clamp_tail_anchor or s2.get("clamp_tail_anchor", False)),
        p_ctx_drop=float(args.p_ctx_drop if args.p_ctx_drop is not None else s2.get("p_ctx_drop", 0.0)),
        p_proprio_drop=float(
            args.p_proprio_drop if args.p_proprio_drop is not None else s2.get("p_proprio_drop", 0.0)
        ),
        p_vis_tok_drop=float(
            args.p_vis_tok_drop if args.p_vis_tok_drop is not None else s2.get("p_vis_tok_drop", 0.0)
        ),
        attn_drop=float(args.attn_drop if args.attn_drop is not None else s2.get("attn_drop", 0.1)),
        ffn_drop=float(args.ffn_drop if args.ffn_drop is not None else s2.get("ffn_drop", 0.1)),
        zero_dm_hist=bool(args.zero_dm_hist or s2.get("zero_dm_hist", False)),
        zero_c_vis=bool(args.zero_c_vis or s2.get("zero_c_vis", False)),
        use_plan_kv=bool(_resolve("use_plan_kv", False)),
        plan_kv_mode=str(_resolve("plan_kv_mode", "legacy_full")),
        plan_window_back=int(_resolve("plan_window_back", 1)),
        plan_window_fwd=int(_resolve("plan_window_fwd", 2)),
        plan_kv_beta_init=float(_resolve("plan_kv_beta_init", 0.05)),
        p_plan_drop=float(_resolve("p_plan_drop", 0.0)),
        p_live_delta_drop=float(_resolve("p_live_delta_drop", 0.0)),
        ema_warmup=bool(_resolve("ema_warmup", False)),
        use_gripper_head=bool(_resolve("use_gripper_head", False)),
        gripper_kappa=float(_resolve("gripper_kappa", 2.5)),
        lambda_g=float(_resolve("lambda_g", 0.0)),
        vis_bottleneck_rank=int(_resolve("vis_bottleneck_rank", 0)),
        visual_readout_mode=str(_resolve("visual_readout_mode", "live_kv")),
        role_attn_mask=bool(_resolve("role_attn_mask", False)),
        bounded_free_head=bool(_resolve("bounded_free_head", False)),
        free_bound_quantile=float(_resolve("free_bound_quantile", 0.95)),
        free_bound_raw_override=raw_ov_tuple,
        detach_gate_in_mix=bool(_resolve("detach_gate_in_mix", False)),
        lambda_branch=float(_resolve("lambda_branch", 0.0)),
        cross_attn_drop=None if ca_drop_val is None else float(ca_drop_val),
        plan_noise_std=float(_resolve("plan_noise_std", 0.0)),
        fit_stats_file=str(
            args.fit_stats_file
            if args.fit_stats_file is not None
            else s2.get("fit_stats_file", fit_stats_default)
        ),
        sampling_alpha=float(
            args.sampling_alpha
            if args.sampling_alpha is not None
            else s2.get("sampling_alpha", alpha_default)
        ),
        ctx_direct_proj=bool(_resolve("ctx_direct_proj", False)),
        per_robot_scale=_resolve("per_robot_scale", None),
        include_robot_id=_resolve("include_robot_id", None),
        expected_deepstack_idx=(
            int(args.expected_deepstack_idx_override)
            if args.expected_deepstack_idx_override is not None
            else ds_idx_default
        ),
        expected_num_rollouts_k=int(s2["num_cached_rollouts_k"]) if "num_cached_rollouts_k" in s2 else None,
        expected_anchor_num_inference_timesteps=exp_anc_n_steps,
        expected_anchor_action_param_dtype=exp_anc_act_dtype,
        allow_single_pass_c1_logged=args.allow_single_pass_c1_logged,
        ignore_c1_for_debug=args.ignore_c1_for_debug,
        vlm_dim=int(args.vlm_dim if args.vlm_dim is not None else vlm_dim_default),
        d_cond=int(args.d_cond if args.d_cond is not None else s2.get("d_cond", 128)),
        epochs=int(args.epochs if args.epochs is not None else s2.get("epochs", 25)),
        stop_at_epoch=args.stop_at_epoch,
        batch_size=int(args.batch_size if args.batch_size is not None else s2.get("batch_size", 256)),
        lr=float(args.lr if args.lr is not None else s2.get("lr", 0.0003)),
        weight_decay=float(s2.get("weight_decay", 0.05)),
        lambda_q=float(args.lambda_q if args.lambda_q is not None else s2.get("lambda_q", 0.05)),
        ema_decay=float(s2.get("ema_decay", 0.999)),
        save_epochs=(
            tuple((int(x.strip()) for x in args.save_epochs_override.split(",") if x.strip()))
            if args.save_epochs_override is not None
            else ()
        ),
        seed=args.seed,
        num_workers=args.num_workers,
        preload_ram=args.preload_ram,
        paired_gain_init=float(_resolve("paired_gain_init", 0.09975048911968513)),
        paired_gain_lr_mult=float(_resolve("paired_gain_lr_mult", 1.0)),
        soft_rms_delta_ca=bool(_resolve("soft_rms_delta_ca", False)),
        soft_rms_eps=float(_resolve("soft_rms_eps", 0.1)),
        dynamic_alpha_tanh=bool(_resolve("dynamic_alpha_tanh", False)),
        additive_plan_kv=bool(_resolve("additive_plan_kv", False)),
        reference_fast=args.reference_fast,
        reference_lock_bounds=bool(args.reference_lock_bounds),
        dynamic_alpha_sigmoid=bool(_resolve("dynamic_alpha_sigmoid", False)),
        dynamic_alpha_rank=int(_resolve("dynamic_alpha_rank", 8)),
        use_motion_shortfall=bool(_resolve("use_motion_shortfall", False)),
        shortfall_mode=args.shortfall_mode,
        num_r1_queries=int(_resolve("num_r1_queries", 1)),
        use_fourier_pos=bool(_resolve("use_fourier_pos", False)),
        use_cond_resmlp=bool(_resolve("use_cond_resmlp", False)),
        use_final_adaln=bool(_resolve("use_final_adaln", False)),
        lambda_z_weight=float(_resolve("lambda_z_weight", 0.0)),
        max_steps=args.max_steps,
        dm_hist_noise_std=float(_resolve("dm_hist_noise_std", 0.0)),
        k4_empirical_plan_noise=float(_resolve("k4_empirical_plan_noise", 0.0)),
        allow_cross_layer_visual_cache=bool(args.allow_cross_layer_visual_cache),
        save_swa_soup=bool(args.save_swa_soup),
    )


if __name__ == "__main__":
    main()
