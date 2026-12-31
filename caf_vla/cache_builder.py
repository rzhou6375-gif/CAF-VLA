from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import h5py
import numpy as np
import torch
from contextlib import contextmanager, nullcontext
from caf_vla.visual_identity import visual_metadata
from caf_vla.precision import enforce_strict_fp32_no_tf32
from caf_vla.ckpt_io import prepared_fast_input, _pid_is_alive, stage_ckpt_for_load
from caf_vla.data_pack import resolve_robot_by_task, resolve_stats_path, load_rgb_frames, read_manifest
from caf_vla.geometry import resolve_stats_bundle
from caf_vla.starvla_slow import QwenGR00TCAFSlow, _load_cpu_weights, get_vlm_hidden_size, resolve_vision_train_mode
from caf_vla.train_stage2_fast import evaluate_c1_insample_collapse
from scripts.cluster import job_fence, slow_checkpoint_sha

enforce_strict_fp32_no_tf32()


def rollout_seed(base_seed: int, global_frame_idx: int, k: int) -> int:
    if min(base_seed, global_frame_idx, k) < 0:
        raise ValueError("Negative RNG coordinate")
    key = f"{base_seed}/{global_frame_idx}/{k}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % (1 << 63)


def _anchor_batch(wrapper, frames, state, encoder, robot, lang, frame_start, count, base_seed):
    if not isinstance(lang, str) or not lang.strip():
        raise ValueError("Episode language is required")
    examples = [
        {"image": image, "lang": lang, "state": encoder.encode_state(x, robot)[None, :]}
        for image, x in zip(frames, state, strict=True)
    ]
    seeds = [
        [rollout_seed(base_seed, frame_start + i, k) for k in range(count)] for i in range(len(examples))
    ]
    return wrapper.extract_slow_anchor_bundle(examples, num_rollouts_k=count, rollout_seeds=seeds)


def _read_rgb_batch(frames, start, end, wrist_only):
    rgb = frames[start:end, -1] if wrist_only else frames[start:end]
    if isinstance(rgb, np.memmap) or not rgb.flags.writeable:
        return np.array(rgb, copy=True, order="C")
    return np.ascontiguousarray(rgb)


def _rgb_batches(prefetch, frames, frame_start, count, batch_size, *, wrist_only=False):
    pending = None
    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        if pending is None:
            rgb = _read_rgb_batch(frames, frame_start + start, frame_start + end, wrist_only)
        else:
            rgb = pending.result()
        if end < count:
            pending = prefetch.submit(
                _read_rgb_batch, frames, frame_start + end, frame_start + min(end + batch_size, count), wrist_only
            )
        yield start, end, rgb


def _anchor_chunk_rows(total_rows, *row_widths):
    rows = int(os.environ.get("CAF_ANCHOR_CHUNK_ROWS", "32"))
    if rows not in (32, 64, 128, 256):
        raise ValueError("Anchor chunk rows must be 32, 64, 128 or 256")
    bytes_per_row = np.dtype("float32").itemsize * max(row_widths)
    return max(1, min(total_rows, rows, (rows << 14) // bytes_per_row))


@contextmanager
def _write_wrist(out, shape, attrs):
    from scripts.cluster import claim

    out.parent.mkdir(parents=True, exist_ok=True)
    managed = bool(os.environ.get("CAF_JOB_LEASE"))
    with (nullcontext(True) if managed else claim(out.with_name(f".{out.name}.lock"))) as acquired:
        if not acquired:
            raise RuntimeError(f"Wrist cache writer already active for {out}")
        prefix = f".{out.name}."
        for path in (() if managed else out.parent.iterdir()):
            if path.name.startswith(prefix) and path.suffix in (".tmp", ".json"):
                pid = path.stem[len(prefix) :].partition(".")[0]
                if pid.isdecimal() and not _pid_is_alive(int(pid)):
                    path.unlink(missing_ok=True)
        tmp = out.with_name(f"{prefix}{os.getpid()}.{uuid.uuid4().hex}.tmp")
        meta_tmp = tmp.with_suffix(".json")
        try:
            if out.suffix == ".npy":
                meta = out.with_suffix(".json")
                mmap = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=shape)
                try:
                    yield mmap
                    mmap.flush()
                finally:
                    mmap._mmap.close()
                meta_tmp.write_text(
                    json.dumps({**attrs, "shape": list(shape), "complete": True}), encoding="utf-8"
                )
                with job_fence():
                    meta.unlink(missing_ok=True)
                    os.replace(tmp, out)
                    os.replace(meta_tmp, meta)
            else:
                with h5py.File(tmp, "w") as h5:
                    h5.attrs.update(attrs)
                    yield h5.create_dataset(
                        "deepstack_wrist", shape=shape, dtype="uint16", chunks=(1, *shape[1:])
                    )
                    h5.attrs["complete"] = True
                with job_fence():
                    os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
            meta_tmp.unlink(missing_ok=True)


@contextmanager
def _anchor_output(out, report=None):
    suffix = uuid.uuid4().hex
    tmp = out.with_name(f".{out.name}.{suffix}.tmp")
    dest = Path(report) if report else None
    sidecar = dest.with_name(f".{dest.name}.{suffix}.tmp") if dest else None
    try:
        yield tmp, sidecar
        with job_fence():
            os.replace(tmp, out)
            if sidecar is not None:
                os.replace(sidecar, dest)
    finally:
        tmp.unlink(missing_ok=True)
        if sidecar is not None:
            sidecar.unlink(missing_ok=True)


def compute_file_sha256(path: str, chunk_mb: int = 8) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_mb * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def encode_bf16_to_uint16_np(t: torch.Tensor) -> np.ndarray:
    t_bf16 = t.detach().to(dtype=torch.bfloat16).contiguous()
    assert torch.isfinite(t_bf16).all(), "Non-finite value detected before uint16 bfloat16 cache write!"
    return t_bf16.view(torch.uint16).cpu().numpy()


@torch.inference_mode()
def build_deepstack_wrist_cache(
    slow_wrapper: QwenGR00TCAFSlow,
    pack_dir: str,
    out_h5_path: str,
    batch_size: int = 64,
    device: str = "cuda",
    slow_ckpt_sha256: str = "",
) -> None:
    enforce_strict_fp32_no_tf32()
    slow_wrapper.eval()
    pdir = Path(pack_dir)
    manifest = read_manifest(pdir)
    frames, offsets = load_rgb_frames(pdir, manifest, fit_only=True)
    total = int(offsets[len(manifest["fit_episode_lengths"])])
    extractor = slow_wrapper.deepstack
    shape = (total, int(extractor.num_tokens_256), int(extractor.out_dim))
    attrs = {
        "manifest_sha256": manifest["manifest_sha256"],
        "deepstack_idx": int(extractor.deepstack_idx),
        "visual_tap": str(extractor.visual_tap),
        "token_layout": str(extractor.token_layout),
        **visual_metadata(extractor, slow_ckpt_sha256, os.environ.get("CAF_FEATURE_ORIGIN", out_h5_path), anchor=False),
        "slow_ckpt_sha256": str(slow_ckpt_sha256),
        "storage_dtype": "bfloat16_as_uint16",
        "allow_tf32": False,
        **slow_wrapper.checkpoint_identity,
    }
    if batch_size <= 0 or total <= 0:
        raise ValueError("Empty or invalid wrist cache request")
    with _write_wrist(Path(out_h5_path), shape, attrs) as ds, ThreadPoolExecutor(max_workers=1) as prefetch:
        for start, end, rgb in _rgb_batches(prefetch, frames, 0, total, batch_size, wrist_only=True):
            wrist = torch.from_numpy(rgb).to(device=device, non_blocking=True)
            feats = extractor(wrist)
            if feats.shape != (end - start, *shape[1:]):
                raise ValueError(f"Unexpected wrist feature shape {feats.shape}")
            ds[start:end] = encode_bf16_to_uint16_np(feats)
    print(f"[cache] Wrote wrist features {shape} to {out_h5_path}", flush=True)


@torch.inference_mode()
def build_anchor_cache_and_run_c1_audit(
    slow_wrapper: QwenGR00TCAFSlow,
    pack_dir: str,
    target_type: str,
    out_anchor_h5: str,
    out_c1_json: str,
    slow_ckpt_sha256: str = "",
    fold_tag: str = "full",
    fold_train_episode_ids: Optional[Sequence[int]] = None,
    num_rollouts_k: int = 4,
    batch_size: int = 32,
    rng_seed: int = 1234,
    c1_fit_ep_per_task: int = 50,
    run_c1_audit: bool = True,
    fit_stats_file: str = "fit_stats.json",
) -> Optional[dict]:
    slow_wrapper.eval()
    pdir = Path(pack_dir)
    manifest = read_manifest(pdir)
    enforce_strict_fp32_no_tf32()
    frames, offsets = load_rgb_frames(pdir, manifest, fit_only=not run_c1_audit)
    if batch_size <= 0 or num_rollouts_k <= 0:
        raise ValueError("Expected positive cache batch size and rollout count")
    has_holdout = bool(manifest.get("holdout_episode_keys"))
    if run_c1_audit and not has_holdout:
        raise ValueError("No diagnostic split available. Use --skip_c1 for fit-only data.")
    robot_by_task = resolve_robot_by_task(manifest)
    stats = json.loads(resolve_stats_path(pdir, fit_stats_file).read_text(encoding="utf-8"))
    sb = resolve_stats_bundle(stats, expected_manifest_sha256=manifest["manifest_sha256"])
    if int(manifest.get("action_dim", 7)) == 12:
        b1_diag = stats.get("b1_diagnostics") or {}
        req_robs = set(manifest.get("robot_names") or sb.get("robot_names") or ())
        if (
            int(sb.get("schema_version", 0)) < 63
            or (not b1_diag)
            or (not req_robs.issubset(set(b1_diag.keys())))
            or (not all(isinstance(d, dict) and d.get("b1_arm_active_only") is True for d in b1_diag.values()))
        ):
            raise ValueError("12D cache requires schema_version>=63 with b1_arm_active_only=True")
    state_encoder = sb["state_encoder"]
    act_norm = sb["u_norm"] if target_type == "cmd" else sb["dm_norm"]
    normalizer_sha = str(sb["normalizer_sha256"])
    assert (
        state_encoder.state_dim == slow_wrapper.expected_state_dim
    ), f"State dim mismatch in anchor cache: stats={state_encoder.state_dim} vs model={slow_wrapper.expected_state_dim}!"
    ep_keys = manifest["fit_episode_keys"]
    ep_tasks = manifest["fit_episode_tasks"]
    ep_lens = manifest["fit_episode_lengths"]
    total_frames = sum((max(0, T - 1) for T in ep_lens))
    d_vlm = get_vlm_hidden_size(slow_wrapper.base.qwen_vl_interface.model)
    in_errs_by_task: Dict[str, List[np.ndarray]] = {}
    in_zs_by_task: Dict[str, List[np.ndarray]] = {}
    fit_ep_count_by_task: Dict[str, int] = {}
    out_p = Path(out_anchor_h5)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with (
        _anchor_output(out_p, out_c1_json) as (tmp_p, tmp_report),
        h5py.File(prepared_fast_input(pdir / "fit_256.hdf5"), "r") as h5_in,
        h5py.File(tmp_p, "w") as h5_out,
        ThreadPoolExecutor(max_workers=1) as prefetch,
    ):
        chunk_rows = _anchor_chunk_rows(total_frames, num_rollouts_k * 16 * 7, d_vlm)
        ds_chunks = h5_out.create_dataset(
            "pred_norm_chunks",
            shape=(total_frames, num_rollouts_k, 16, 7),
            dtype="float32",
            chunks=(chunk_rows, num_rollouts_k, 16, 7),
        )
        ds_ct = h5_out.create_dataset(
            "c_text", shape=(total_frames, d_vlm), dtype="float32", chunks=(chunk_rows, d_vlm)
        )
        ds_cv = h5_out.create_dataset(
            "c_vis", shape=(total_frames, d_vlm), dtype="float32", chunks=(chunk_rows, d_vlm)
        )
        h5_out.attrs.update(slow_wrapper.checkpoint_identity)
        h5_out.attrs["rng_seed"] = int(rng_seed)
        h5_out.attrs["complete"] = False
        h5_out.attrs["manifest_sha256"] = manifest["manifest_sha256"]
        h5_out.attrs["normalizer_sha256"] = normalizer_sha
        h5_out.attrs["fit_stats_file"] = str(fit_stats_file)
        h5_out.attrs["target_type"] = target_type
        h5_out.attrs["slow_ckpt_sha256"] = slow_ckpt_sha256
        h5_out.attrs["visual_tap"] = str(slow_wrapper.deepstack.visual_tap)
        origin = os.environ.get("CAF_FEATURE_ORIGIN", out_p)
        h5_out.attrs.update(visual_metadata(slow_wrapper.deepstack, slow_ckpt_sha256, origin, anchor=True))
        am_ref = slow_wrapper.base.action_model
        h5_out.attrs["num_inference_timesteps"] = int(am_ref.num_inference_timesteps)
        h5_out.attrs["action_param_dtype"] = str(next(am_ref.parameters()).dtype)
        h5_out.attrs["euler_accum_dtype"] = "torch.float32"
        h5_out.attrs["hidden_state_source"] = "inner_last_hidden_post_rmsnorm"
        h5_out.attrs["allow_tf32"] = bool(
            torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
        )
        h5_out.attrs["fold_tag"] = fold_tag
        if fold_train_episode_ids is not None:
            h5_out.attrs["fold_train_episode_ids_json"] = json.dumps([int(x) for x in fold_train_episode_ids])
        h5_out.attrs["c1_passed"] = False
        if run_c1_audit and fold_tag != "full":
            print(
                f"[C1 Check] Skipping direct C1 certification on non-full fold cache (fold_tag='{fold_tag}').",
                flush=True,
            )
            run_c1_audit = False
        c1_reason = "evaluated" if run_c1_audit else "skipped" if has_holdout else "fit_only"
        if fold_tag != "full":
            c1_reason = "fold_subset"
        h5_out.attrs["has_holdout"] = has_holdout
        h5_out.attrs["c1_reason"] = c1_reason
        h5_out.attrs["c1_evaluated"] = False
        offset = 0
        for ep_i, (ep_key, task) in enumerate(zip(ep_keys, ep_tasks, strict=True)):
            rname = robot_by_task.get(task, "Panda")
            grp = h5_in["episodes"][ep_key]
            frame_start = int(offsets[ep_i])
            lang = manifest["fit_episode_langs"][ep_i]
            st11 = grp["state_11d"][:]
            n = len(st11)
            assert n == int(offsets[ep_i + 1]) - frame_start
            t_cnt = fit_ep_count_by_task.get(task, 0)
            include_in_c1 = run_c1_audit and t_cnt < c1_fit_ep_per_task
            fit_ep_count_by_task[task] = t_cnt + 1
            gt_act = grp["actions_cmd_7d" if target_type == "cmd" else "actions_motion_7d"][:, :6] if include_in_c1 else None
            z_ep = grp["z_star"][:] if include_in_c1 else None
            for s, e, rgb in _rgb_batches(prefetch, frames, frame_start, n, batch_size):
                bundle = _anchor_batch(
                    slow_wrapper,
                    rgb,
                    st11[s:e],
                    state_encoder,
                    rname,
                    lang,
                    frame_start + s,
                    num_rollouts_k,
                    rng_seed,
                )
                preds = bundle["pred_norm_chunks"][..., :7].float().cpu().numpy()
                ct_np = bundle["c_text"].float().cpu().numpy()
                cv_np = bundle["c_vis"].float().cpu().numpy()
                assert np.isfinite(preds).all(), "Non-finite slow rollout prediction!"
                assert np.isfinite(ct_np).all() and np.isfinite(cv_np).all(), "Non-finite [c_text, c_vis]!"
                ds_chunks[offset + s : offset + e] = preds
                ds_ct[offset + s : offset + e] = ct_np
                ds_cv[offset + s : offset + e] = cv_np
                if include_in_c1:
                    for bi, t0 in enumerate(range(s, e)):
                        if t0 + 8 <= n:
                            gt_std = act_norm.normalize(gt_act[t0 : t0 + 8])
                            in_errs_by_task.setdefault(task, []).append(gt_std - preds[bi, 0, :8, :6])
                            in_zs_by_task.setdefault(task, []).append(z_ep[t0 : t0 + 8])
            offset += n
        assert offset == total_frames
        c1_report: Optional[dict] = None
        if run_c1_audit:
            ho_errs_by_task: Dict[str, List[np.ndarray]] = {}
            ho_zs_by_task: Dict[str, List[np.ndarray]] = {}
            ho_keys = manifest["holdout_episode_keys"]
            ho_tasks = manifest["holdout_episode_tasks"]
            with h5py.File(pdir / "holdout_256.hdf5", "r") as h5_ho:
                for ep_i, (ep_key, task) in enumerate(zip(ho_keys, ho_tasks)):
                    rname = robot_by_task.get(task, "Panda")
                    grp = h5_ho["episodes"][ep_key]
                    frame_start = int(offsets[len(ep_keys) + ep_i])
                    lang = manifest["holdout_episode_langs"][ep_i]
                    st11 = grp["state_11d"][:]
                    gt_act = grp["actions_cmd_7d" if target_type == "cmd" else "actions_motion_7d"][:, :6]
                    z_ep = grp["z_star"][:]
                    n = len(st11)
                    assert n == int(offsets[len(ep_keys) + ep_i + 1]) - frame_start
                    for s, e, rgb in _rgb_batches(prefetch, frames, frame_start, n, batch_size):
                        bundle = _anchor_batch(
                            slow_wrapper,
                            rgb,
                            st11[s:e],
                            state_encoder,
                            rname,
                            lang,
                            frame_start + s,
                            1,
                            rng_seed,
                        )
                        preds = bundle["pred_norm_chunks"].float().cpu().numpy()[:, 0, :8, :6]
                        for bi, t0 in enumerate(range(s, e)):
                            if t0 + 8 <= n:
                                gt_std = act_norm.normalize(gt_act[t0 : t0 + 8])
                                ho_errs_by_task.setdefault(task, []).append(gt_std - preds[bi])
                                ho_zs_by_task.setdefault(task, []).append(z_ep[t0 : t0 + 8])
            c1_report = compute_stratified_c1_report(
                in_errs_by_task, ho_errs_by_task, in_zs_by_task, ho_zs_by_task
            )
            c1_report.update(
                evaluated=True,
                c1_evaluated=True,
                has_holdout=has_holdout,
                c1_reason=c1_reason,
                c1_passed=bool(c1_report["c1_pass_two_stage_direct"]),
                euler_accum_dtype="torch.float32",
            )
            c1_report["manifest_sha256"] = manifest["manifest_sha256"]
            c1_report["normalizer_sha256"] = normalizer_sha
            c1_report["slow_ckpt_sha256"] = slow_ckpt_sha256
            c1_report["target_type"] = target_type
            c1_report["num_inference_timesteps"] = int(am_ref.num_inference_timesteps)
            c1_report["action_param_dtype"] = str(next(am_ref.parameters()).dtype)
            c1_report["allow_tf32"] = bool(
                torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            )
            if tmp_report is not None:
                tmp_report.write_text(json.dumps(c1_report, indent=2), encoding="utf-8")
            h5_out.attrs["c1_evaluated"] = True
            h5_out.attrs["c1_passed"] = bool(c1_report["c1_pass_two_stage_direct"])
            print(f"[C1 Check ({target_type})] {json.dumps(c1_report)}", flush=True)
        elif tmp_report is not None:
            tmp_report.write_text(
                json.dumps(
                    {
                        "evaluated": False,
                        "c1_evaluated": False,
                        "c1_passed": False,
                        "normalizer_sha256": normalizer_sha,
                        "slow_ckpt_sha256": slow_ckpt_sha256,
                        "has_holdout": has_holdout,
                        "c1_reason": c1_reason,
                        "reason": c1_reason,
                        "manifest_sha256": manifest["manifest_sha256"],
                        "target_type": target_type,
                    }
                ),
                encoding="utf-8",
            )
        h5_out.attrs["complete"] = True
    print(f"[cache] Atomically saved anchor cache: {out_p}", flush=True)
    return c1_report


def compute_stratified_c1_report(
    in_errs_by_task: Dict[str, List[np.ndarray]],
    ho_errs_by_task: Dict[str, List[np.ndarray]],
    in_zs_by_task: Dict[str, List[np.ndarray]],
    ho_zs_by_task: Dict[str, List[np.ndarray]],
    threshold: float = 0.8,
) -> dict:
    tasks = sorted(set(in_errs_by_task.keys()) | set(ho_errs_by_task.keys()))
    assert len(tasks) > 0 and set(in_errs_by_task.keys()) == set(
        ho_errs_by_task.keys()
    ), f"C1 task mismatch! fit={sorted(in_errs_by_task.keys())} vs holdout={sorted(ho_errs_by_task.keys())}"
    per_task = {}
    for task in tasks:
        ie = np.stack(in_errs_by_task[task], axis=0)
        he = np.stack(ho_errs_by_task[task], axis=0)
        iz = np.stack(in_zs_by_task[task], axis=0)
        hz = np.stack(ho_zs_by_task[task], axis=0)
        per_task[task] = evaluate_c1_insample_collapse(ie, he, iz, hz, threshold=threshold)
    ratio_all_eq = float(np.mean([per_task[t].get("ratio_all_raw", per_task[t]["ratio_all"]) for t in tasks]))
    ratio_hi_eq = float(
        np.mean([per_task[t].get("ratio_high_comp_raw", per_task[t]["ratio_high_comp"]) for t in tasks])
    )
    min_task_all = float(np.min([per_task[t].get("ratio_all_raw", per_task[t]["ratio_all"]) for t in tasks]))
    min_task_hi = float(
        np.min([per_task[t].get("ratio_high_comp_raw", per_task[t]["ratio_high_comp"]) for t in tasks])
    )
    passed = (
        ratio_all_eq >= threshold
        and ratio_hi_eq >= threshold
        and (min_task_all >= threshold - 0.05)
        and (min_task_hi >= threshold - 0.05)
    )
    return {
        "ratio_all_task_equal": round(ratio_all_eq, 4),
        "ratio_high_comp_task_equal": round(ratio_hi_eq, 4),
        "min_task_ratio_all": round(min_task_all, 4),
        "min_task_ratio_high_comp": round(min_task_hi, 4),
        "threshold": threshold,
        "c1_pass_two_stage_direct": bool(passed),
        "recommended_action": "PASS_DIRECT_TWO_STAGE" if passed else "SINGLE_PASS_C1_LOGGED",
        "per_task": per_task,
    }


def build_stratified_2fold_episode_splits(manifest: dict, seed: int = 42) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    by_task: Dict[str, List[int]] = {}
    for ep_i, task in enumerate(manifest["fit_episode_tasks"]):
        by_task.setdefault(task, []).append(ep_i)
    fold_a, fold_b = ([], [])
    for task in sorted(by_task.keys()):
        idxs = np.array(by_task[task], dtype=np.int64)
        rng.shuffle(idxs)
        mid = len(idxs) // 2
        fold_a.extend(idxs[:mid].tolist())
        fold_b.extend(idxs[mid:].tolist())
    fold_a.sort()
    fold_b.sort()
    assert set(fold_a).isdisjoint(set(fold_b))
    assert len(fold_a) + len(fold_b) == len(manifest["fit_episode_keys"])
    return (fold_a, fold_b)


def episode_indices_to_frame_mask(manifest: dict, ep_indices: Sequence[int]) -> np.ndarray:
    ep_set = set((int(i) for i in ep_indices))
    ep_lens = manifest["fit_episode_lengths"]
    total_frames = sum((max(0, T - 1) for T in ep_lens))
    mask = np.zeros((total_frames,), dtype=bool)
    offset = 0
    for ep_i, T in enumerate(ep_lens):
        n_valid = max(0, T - 1)
        if ep_i in ep_set:
            mask[offset : offset + n_valid] = True
        offset += n_valid
    assert offset == total_frames
    return mask


def _stitch_fold_rows(model_a, model_b, name, fold_a):
    a, b = model_a[name], model_b[name]
    if a.shape != b.shape or a.shape[0] != len(fold_a):
        raise ValueError(f"OOF row mismatch: {name}")
    result = np.empty(a.shape, dtype=a.dtype)
    start = 0
    for end in np.append(np.flatnonzero(fold_a[1:] != fold_a[:-1]) + 1, len(fold_a)):
        if start < end:
            source = b if fold_a[start] else a
            result[start:end] = source[start:end]
        start = end
    return result


def stitch_2fold_oof_plan_with_full_context(
    full_anchor_h5: str,
    model_trained_on_fold_a_h5: str,
    model_trained_on_fold_b_h5: str,
    is_fold_a_frame_mask: np.ndarray,
    out_stitched_h5: str,
    manifest: Optional[dict] = None,
) -> None:
    out_p = Path(out_stitched_h5)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with (
        _anchor_output(out_p) as (tmp_p, _),
        h5py.File(full_anchor_h5, "r") as hf_full,
        h5py.File(model_trained_on_fold_a_h5, "r") as hf_model_a,
        h5py.File(model_trained_on_fold_b_h5, "r") as hf_model_b,
        h5py.File(tmp_p, "w") as hf_out,
    ):
        for tag, hf in (("full", hf_full), ("model_A", hf_model_a), ("model_B", hf_model_b)):
            assert bool(hf.attrs.get("complete", False)) is True, f"Incomplete cache '{tag}'!"
        sha_full = str(hf_full.attrs["manifest_sha256"])
        tar_full = str(hf_full.attrs["target_type"])
        ckpt_full = str(hf_full.attrs.get("slow_ckpt_sha256", ""))
        ckpt_a = str(hf_model_a.attrs.get("slow_ckpt_sha256", ""))
        ckpt_b = str(hf_model_b.attrs.get("slow_ckpt_sha256", ""))
        assert os.path.abspath(model_trained_on_fold_a_h5) != os.path.abspath(
            model_trained_on_fold_b_h5
        ), "model_A and model_B caches must be distinct files!"
        if ckpt_a and ckpt_b:
            assert ckpt_a != ckpt_b, "Fold A and Fold B caches came from the identical slow checkpoint!"
        if ckpt_full and ckpt_a:
            assert (
                ckpt_a != ckpt_full and ckpt_b != ckpt_full
            ), "Full checkpoint cannot spoof a 2-fold OOF model!"
        for tag, hf in (("model_A", hf_model_a), ("model_B", hf_model_b)):
            assert str(hf.attrs.get("manifest_sha256", "")) == sha_full, f"SHA mismatch in {tag}!"
            assert str(hf.attrs.get("target_type", "")) == tar_full, f"target_type mismatch in {tag}!"
            for key in (
                "normalizer_sha256", "checkpoint_format", "ema_applied", "allow_tf32",
                "action_param_dtype", "euler_accum_dtype", "num_inference_timesteps", "rng_seed",
                "visual_tap", "hidden_state_source", "smoke_run", "use_csdw_weights",
            ):
                if key not in hf_full.attrs or hf.attrs.get(key) != hf_full.attrs[key]:
                    raise ValueError(f"OOF metadata mismatch: {key} in {tag}")
            for name in ("pred_norm_chunks", "c_text", "c_vis"):
                if hf[name].shape != hf_full[name].shape or hf[name].dtype != hf_full[name].dtype:
                    raise ValueError(f"OOF dataset mismatch: {name} in {tag}")
        expected_shape = hf_full["pred_norm_chunks"].shape
        mask_1d = np.asarray(is_fold_a_frame_mask, dtype=bool)
        assert mask_1d.shape == (expected_shape[0],)
        has_ids = (
            "fold_train_episode_ids_json" in hf_model_a.attrs
            and "fold_train_episode_ids_json" in hf_model_b.attrs
        )
        if manifest is not None:
            assert (
                has_ids
            ), "Strict OOF stitching requires fold_train_episode_ids_json on BOTH model_A and model_B!"
        if has_ids:
            ids_a = sorted(json.loads(str(hf_model_a.attrs["fold_train_episode_ids_json"])))
            ids_b = sorted(json.loads(str(hf_model_b.attrs["fold_train_episode_ids_json"])))
            assert len(ids_a) > 0 and len(ids_b) > 0, "Empty fold_train_episode_ids!"
            assert set(ids_a).isdisjoint(
                set(ids_b)
            ), f"Fold A and Fold B training episodes overlap ({len(set(ids_a) & set(ids_b))})!"
            if manifest is not None:
                rec_mask_a = episode_indices_to_frame_mask(manifest, ids_a)
                rec_mask_b = episode_indices_to_frame_mask(manifest, ids_b)
                assert np.array_equal(
                    rec_mask_a, mask_1d
                ), "OOF POLARITY SWAP DETECTED: model_A fold_train_episode_ids do NOT match is_fold_a_frame_mask!"
                assert np.array_equal(
                    rec_mask_b, ~mask_1d
                ), "OOF COVERAGE/POLARITY ERROR: model_B fold_train_episode_ids do NOT cover ~is_fold_a_frame_mask!"
        stitched_chunks = _stitch_fold_rows(hf_model_a, hf_model_b, "pred_norm_chunks", mask_1d)
        stitched_ct = _stitch_fold_rows(hf_model_a, hf_model_b, "c_text", mask_1d)
        stitched_cv = _stitch_fold_rows(hf_model_a, hf_model_b, "c_vis", mask_1d)
        chunk_rows = _anchor_chunk_rows(
            expected_shape[0], int(np.prod(expected_shape[1:])), stitched_ct.shape[1], stitched_cv.shape[1]
        )
        hf_out.create_dataset(
            "pred_norm_chunks", data=stitched_chunks, dtype="float32", chunks=(chunk_rows, *expected_shape[1:])
        )
        hf_out.create_dataset("c_text", data=stitched_ct, dtype="float32", chunks=(chunk_rows, stitched_ct.shape[1]))
        hf_out.create_dataset("c_vis", data=stitched_cv, dtype="float32", chunks=(chunk_rows, stitched_cv.shape[1]))
        for k, v in hf_full.attrs.items():
            hf_out.attrs[k] = v
        hf_out.attrs["oof_2fold_stitched"] = True
        hf_out.attrs["oof_context_stitched"] = True
        hf_out.attrs["fold_a_ckpt_sha256"] = ckpt_a
        hf_out.attrs["fold_b_ckpt_sha256"] = ckpt_b
        hf_out.attrs["complete"] = True
    print(f"[cache] Atomically stitched strict OOF 2-fold anchor cache -> {out_p}", flush=True)


def validate_slow_checkpoint(
    raw,
    *,
    expected_seed,
    expected_target_type,
    expected_manifest_sha256,
    expected_normalizer_sha256,
    expected_num_inference_timesteps=4,
    fold_tag="full",
    expected_use_csdw_weights: bool = False,
    forbid_smoke: Optional[bool] = None,
):
    if not isinstance(raw, dict):
        raise RuntimeError("Missing checkpoint metadata")
    if (
        expected_target_type not in {"motion", "cmd"}
        or not expected_manifest_sha256
        or not expected_normalizer_sha256
    ):
        raise ValueError("Checkpoint validation requires target, manifest and normalizer identities")
    if type(raw.get("smoke_run")) is not bool:
        raise RuntimeError("Missing smoke_run identity")
    if forbid_smoke is not None and raw["smoke_run"] is not (not forbid_smoke):
        raise PermissionError("Slow checkpoint smoke identity mismatch")
    if expected_use_csdw_weights and expected_target_type != "cmd":
        raise ValueError("CSDW requires a Cmd checkpoint")
    if expected_num_inference_timesteps not in (4, 8):
        raise ValueError("Invalid Euler step count")
    required = {
        "checkpoint_format": "raw_bf16",
        "smoke_run": raw["smoke_run"],
        "use_csdw_weights": expected_use_csdw_weights,
        "ema_applied": False,
        "allow_tf32": False,
        "load_vlact_pretrained_ditb": False,
        "action_hidden_dim": 1024,
        "state_dim": 11,
        "vision_train_mode": "full",
        "unfreeze_vit_last_n": 0,
        "seed": int(expected_seed),
        "target_type": expected_target_type,
        "manifest_sha256": expected_manifest_sha256,
        "normalizer_sha256": expected_normalizer_sha256,
        "num_inference_timesteps": int(expected_num_inference_timesteps),
        "fold_tag": fold_tag,
    }
    for key, expected in required.items():
        if type(raw.get(key)) is not type(expected) or raw[key] != expected:
            raise RuntimeError(f"Checkpoint identity mismatch for {key}")
    if (
        type(raw.get("step")) is not int
        or raw["step"] <= 0
        or type(raw.get("scheduler_total_steps")) is not int
        or raw["scheduler_total_steps"] != raw["step"]
    ):
        raise RuntimeError("Expected the completed slow schedule")
    if fold_tag == "full" and raw.get("fold_train_episode_ids") is not None:
        raise RuntimeError("Unexpected subset checkpoint")
    state = raw.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError("Empty slow checkpoint")
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or (
            tensor.is_floating_point() and tensor.dtype != torch.bfloat16
        ):
            raise RuntimeError(f"Expected raw BF16 model weights at {key}")
    return required


def load_slow_wrapper_from_ckpt(
    config_yaml: str,
    ckpt_path: Optional[str],
    starvla_root: str,
    device: str = "cuda",
    expected_target_type: Optional[str] = None,
    expected_manifest_sha256: Optional[str] = None,
    expected_normalizer_sha256: Optional[str] = None,
    visual_tap: Optional[str] = None,
    num_inference_timesteps_override: Optional[int] = None,
    deepstack_idx_override: Optional[int] = None,
    expected_seed: int = 42,
    fold_tag: str = "full",
    expected_use_csdw_weights: bool = False,
    forbid_smoke: Optional[bool] = None,
) -> QwenGR00TCAFSlow:
    if starvla_root not in sys.path:
        sys.path.insert(0, starvla_root)
    from omegaconf import OmegaConf
    from starVLA.model.framework.base_framework import build_framework
    from starVLA.model.framework.share_tools import apply_config_compat

    cfg = apply_config_compat(OmegaConf.load(config_yaml))
    enforce_strict_fp32_no_tf32()
    if ckpt_path is None:
        raise ValueError("A trained slow checkpoint is required")
    source = stage_ckpt_for_load(ckpt_path)
    cfg.framework.qwenvl.base_vlm = str(
        stage_ckpt_for_load(os.environ.get("CAF_BASE_VLM") or cfg.framework.qwenvl.base_vlm)
    )
    configured_steps = int(cfg.framework.action_model.num_inference_timesteps)
    if num_inference_timesteps_override is not None:
        if num_inference_timesteps_override not in (4, 8):
            raise ValueError("Only 4 or 8 Euler steps are supported")
        cfg.framework.action_model.num_inference_timesteps = int(num_inference_timesteps_override)
    unfreeze_vit_last_n = int(cfg.trainer.get("unfreeze_vit_last_n", 0))
    vision_train_mode = resolve_vision_train_mode(
        vision_train_mode=cfg.trainer.get("vision_train_mode"), unfreeze_vit_last_n=unfreeze_vit_last_n
    )
    resolved_tap = str(
        visual_tap if visual_tap is not None else cfg.framework.get("visual_tap", "pre_merger")
    )
    if bool(cfg.get("eval", {}).get("action_expert_fp32", False)):
        raise ValueError("Raw BF16 action weights are required")
    raw = _load_cpu_weights(source, weights_only=False, phase="slow_export")
    identity = validate_slow_checkpoint(
        raw,
        expected_seed=expected_seed,
        expected_target_type=expected_target_type,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_normalizer_sha256=expected_normalizer_sha256,
        expected_num_inference_timesteps=configured_steps,
        expected_use_csdw_weights=expected_use_csdw_weights,
        forbid_smoke=forbid_smoke,
        fold_tag=fold_tag,
    )
    qwen_groot = build_framework(cfg)
    qwen_groot.load_state_dict(raw["model_state_dict"], strict=True)
    fold_ids = raw.get("fold_train_episode_ids")
    del raw
    qwen_groot = qwen_groot.to(device=device, dtype=torch.bfloat16)
    if int(qwen_groot.action_model.num_inference_timesteps) != int(
        cfg.framework.action_model.num_inference_timesteps
    ):
        raise RuntimeError("Action model Euler schedule mismatch")
    wrapper = QwenGR00TCAFSlow(
        qwen_groot=qwen_groot,
        expected_action_horizon=int(cfg.framework.action_model.action_horizon),
        expected_action_dim=int(cfg.framework.action_model.action_dim),
        expected_state_dim=int(cfg.framework.action_model.state_dim),
        expected_num_views=int(cfg.datasets.vla_data.get("num_views", 2)),
        deepstack_idx=int(
            deepstack_idx_override
            if deepstack_idx_override is not None
            else cfg.framework.get("deepstack_idx", 0)
        ),
        unfreeze_vit_last_n=unfreeze_vit_last_n,
        vision_train_mode=vision_train_mode,
        visual_tap=resolved_tap,
    ).to(device)
    wrapper.checkpoint_identity = identity
    wrapper.fold_train_episode_ids = fold_ids
    wrapper.eval()
    enforce_strict_fp32_no_tf32()
    return wrapper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected_seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["deepstack", "anchor_c1", "make_2fold_splits", "stitch_2fold"],
    )
    parser.add_argument("--pack_dir", type=str, required=True)
    parser.add_argument("--config_yaml", type=str, default=None)
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--target_type", type=str, choices=["cmd", "motion"], default=None)
    parser.add_argument("--fit_stats_file", type=str, default=None)
    parser.add_argument("--visual_tap", type=str, default=None, choices=["deepstack", "pre_merger"])
    parser.add_argument("--deepstack_idx", type=int, default=None)
    parser.add_argument("--fold_tag", type=str, default="full")
    parser.add_argument("--out_h5", type=str, default=None)
    parser.add_argument("--out_c1_json", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_rollouts_k", type=int, default=4)
    parser.add_argument("--num_inference_timesteps", type=int, default=None)
    parser.add_argument("--c1_fit_ep_per_task", type=int, default=50)
    parser.add_argument("--skip_c1", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--full_anchor_h5", type=str, default=None)
    parser.add_argument("--model_a_h5", type=str, default=None)
    parser.add_argument("--model_b_h5", type=str, default=None)
    parser.add_argument("--fold_a_json", type=str, default=None)
    parser.add_argument(
        "--starvla_root", type=str, default=os.environ.get("STARVLA_ROOT", "third_party/starVLA")
    )
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    manifest = read_manifest(args.pack_dir)
    if args.mode == "make_2fold_splits":
        assert args.out_dir is not None
        fa, fb = build_stratified_2fold_episode_splits(manifest, seed=args.seed)
        out_p = Path(args.out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "fold_a_episodes.json").write_text(json.dumps(fa), encoding="utf-8")
        (out_p / "fold_b_episodes.json").write_text(json.dumps(fb), encoding="utf-8")
        print(
            f"[cache] Saved stratified 2-fold splits: fold_a={len(fa)} eps, fold_b={len(fb)} eps", flush=True
        )
        return
    if args.mode == "stitch_2fold":
        assert all(
            (
                x is not None
                for x in (
                    args.full_anchor_h5,
                    args.model_a_h5,
                    args.model_b_h5,
                    args.fold_a_json,
                    args.out_h5,
                )
            )
        )
        fold_a_eps = json.loads(Path(args.fold_a_json).read_text(encoding="utf-8"))
        mask_a = episode_indices_to_frame_mask(manifest, fold_a_eps)
        stitch_2fold_oof_plan_with_full_context(
            full_anchor_h5=args.full_anchor_h5,
            model_trained_on_fold_a_h5=args.model_a_h5,
            model_trained_on_fold_b_h5=args.model_b_h5,
            is_fold_a_frame_mask=mask_a,
            out_stitched_h5=args.out_h5,
            manifest=manifest,
        )
        return
    assert args.config_yaml is not None and args.out_h5 is not None
    from omegaconf import OmegaConf

    cfg_cli = OmegaConf.load(args.config_yaml)
    fit_stats_file = str(
        args.fit_stats_file
        if args.fit_stats_file is not None
        else cfg_cli.datasets.vla_data.get("fit_stats_file", "fit_stats.json")
    )
    stats_cli = json.loads(
        resolve_stats_path(Path(args.pack_dir), fit_stats_file).read_text(encoding="utf-8")
    )
    expected_norm_sha = str(
        resolve_stats_bundle(stats_cli, expected_manifest_sha256=manifest["manifest_sha256"])[
            "normalizer_sha256"
        ]
    )
    if not args.ckpt_path or not args.target_type:
        parser.error("Both --ckpt_path and --target_type are required for trained caches")
    wrapper = load_slow_wrapper_from_ckpt(
        config_yaml=args.config_yaml,
        ckpt_path=args.ckpt_path,
        starvla_root=args.starvla_root,
        device=args.device,
        expected_target_type=args.target_type,
        expected_seed=args.expected_seed,
        forbid_smoke=not args.smoke,
        fold_tag=args.fold_tag,
        expected_manifest_sha256=manifest["manifest_sha256"] if args.ckpt_path else None,
        expected_normalizer_sha256=expected_norm_sha if args.ckpt_path else None,
        visual_tap=args.visual_tap,
        num_inference_timesteps_override=args.num_inference_timesteps,
        deepstack_idx_override=args.deepstack_idx,
    )
    if wrapper.expected_action_dim != int(manifest["action_dim"]) or wrapper.expected_num_views != int(
        manifest["num_views"]
    ):
        raise ValueError("Slow configuration does not match the pack layout")
    if args.mode == "deepstack":
        ckpt_sha_ds = slow_checkpoint_sha(args.ckpt_path)
        build_deepstack_wrist_cache(
            slow_wrapper=wrapper,
            pack_dir=args.pack_dir,
            out_h5_path=args.out_h5,
            batch_size=args.batch_size,
            device=args.device,
            slow_ckpt_sha256=ckpt_sha_ds,
        )
    elif args.mode == "anchor_c1":
        assert args.ckpt_path is not None
        ckpt_sha = slow_checkpoint_sha(args.ckpt_path)
        fold_ep_ids = wrapper.fold_train_episode_ids
        build_anchor_cache_and_run_c1_audit(
            slow_wrapper=wrapper,
            pack_dir=args.pack_dir,
            target_type=args.target_type,
            out_anchor_h5=args.out_h5,
            out_c1_json=args.out_c1_json or str(Path(args.out_h5).with_suffix(".c1.json")),
            slow_ckpt_sha256=ckpt_sha,
            fold_tag=args.fold_tag,
            fold_train_episode_ids=fold_ep_ids,
            num_rollouts_k=args.num_rollouts_k,
            batch_size=args.batch_size,
            rng_seed=args.seed,
            c1_fit_ep_per_task=args.c1_fit_ep_per_task,
            run_c1_audit=not args.skip_c1,
            fit_stats_file=fit_stats_file,
        )


if __name__ == "__main__":
    main()
