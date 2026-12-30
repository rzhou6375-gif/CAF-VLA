from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import h5py
import numpy as np
import torch

from caf_vla.visual_identity import require_online_visual
from caf_vla.cache_builder import load_slow_wrapper_from_ckpt, rollout_seed
from scripts.cluster import slow_checkpoint_sha
from caf_vla.ckpt_io import prepared_fast_input, stage_ckpt_for_load
from caf_vla.precision import enforce_strict_fp32_no_tf32
from caf_vla.data_pack import (
    read_manifest,
    load_rgb_frames,
    open_wrist_cache,
    build_causal_dm_history,
    resolve_b1_by_task,
    resolve_robot_by_task,
    resolve_stats_path,
)
from caf_vla.fast_compensator import FastCompensator, FastCompensatorConfig
from caf_vla.geometry import (
    PerRobotResidualScale6D,
    encode_robot_onehot,
    residual_scale_from_dict,
    resolve_robot_id,
    resolve_stats_bundle,
)


def compute_em_and_zstar_provenance(pack_dir: Path, fit_stats_file: str) -> dict:
    stats_p = resolve_stats_path(pack_dir, fit_stats_file)
    stats = json.loads(stats_p.read_text(encoding="utf-8"))
    em_payload = {
        "offline_em_b2": stats.get("offline_em_b2"),
        "offline_em_b2_by_robot": stats.get("offline_em_b2_by_robot"),
    }
    em_raw = json.dumps(em_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    em_sha = hashlib.sha256(em_raw).hexdigest()
    man = read_manifest(pack_dir)
    h_fit = hashlib.sha256()
    with h5py.File(prepared_fast_input(pack_dir / "fit_256.hdf5"), "r") as hf:
        for ek in man["fit_episode_keys"]:
            arr = np.ascontiguousarray(hf["episodes"][ek]["z_star"][:], dtype=np.float32)
            h_fit.update(ek.encode("utf-8"))
            h_fit.update(arr.tobytes())
    return {
        "em_b2_sha256": em_sha,
        "normalizer_sha256": stats["normalizer_sha256"],
        "fit_z_star_sha256": h_fit.hexdigest(),
        "manifest_sha256": man["manifest_sha256"],
    }


@torch.inference_mode()
def run_b64_vs_b1_parity(
    pack_dir: Path,
    config_yaml: str,
    slow_ckpt: str,
    fast_ckpt: str,
    anchor_h5: str,
    wrist_h5: str,
    task: str,
    starvla_root: str = "",
    n_samples: int = 64,
    fit_stats_file: str = "fit_stats_singletask.json",
    device: str = "cuda:0",
    slow_seed: int = 42,
) -> dict:
    enforce_strict_fp32_no_tf32()
    if n_samples < 1:
        raise ValueError("A positive sample count is required")
    man = read_manifest(pack_dir)
    stats = json.loads(resolve_stats_path(pack_dir, fit_stats_file).read_text(encoding="utf-8"))
    sb = resolve_stats_bundle(stats, expected_manifest_sha256=man["manifest_sha256"])
    task_key = man["tasks"][0] if task == "all" else task
    b1 = resolve_b1_by_task(stats, man)[task_key]
    robot_name = resolve_robot_by_task(man).get(task_key, "Panda")
    robot_names = tuple(sb["robot_names"])
    robot_id = resolve_robot_id(robot_name, robot_names=robot_names)
    robot_oh = encode_robot_onehot(robot_name, robot_names=robot_names)
    state_encoder = sb["state_encoder"]
    dm_norm = sb["dm_norm"]
    act_norm = dm_norm
    slow_sha = slow_checkpoint_sha(slow_ckpt)
    slow_ckpt = stage_ckpt_for_load(slow_ckpt)
    expected = {
        "manifest_sha256": man["manifest_sha256"],
        "normalizer_sha256": sb["normalizer_sha256"],
        "slow_ckpt_sha256": slow_sha,
        "target_type": "motion",
        "allow_tf32": False,
    }
    fckpt = torch.load(stage_ckpt_for_load(fast_ckpt), map_location="cpu", weights_only=False)
    if any(fckpt.get(k) != v for k, v in expected.items()) or fckpt.get("feedback_mode") != "fresh":
        raise ValueError("Fast model does not match the fresh motion protocol")
    if fckpt["train_cfg"]["slow_seed"] != slow_seed:
        raise ValueError("Slow seed mismatch")
    starvla_root = starvla_root or os.environ.get("STARVLA_ROOT", "third_party/starVLA")
    slow = load_slow_wrapper_from_ckpt(
        config_yaml=config_yaml,
        ckpt_path=slow_ckpt,
        starvla_root=starvla_root,
        device=device,
        expected_target_type="motion",
        expected_seed=slow_seed,
        expected_manifest_sha256=man["manifest_sha256"],
        expected_normalizer_sha256=str(sb["normalizer_sha256"]),
    )
    slow.eval()
    fcfg = FastCompensatorConfig(**fckpt["cfg"])
    fast = FastCompensator(fcfg).to(device=device, dtype=torch.float32)
    fast.load_state_dict(fckpt["ema_state_dict"], strict=True)
    fast.eval()
    res_scale = residual_scale_from_dict(fckpt["residual_scale"])
    sigma_t = (
        torch.as_tensor(res_scale.sigma_for_robot_id(robot_id), device=device, dtype=torch.float32)
        if isinstance(res_scale, PerRobotResidualScale6D)
        else torch.as_tensor(res_scale.sigma, device=device, dtype=torch.float32)
    )
    inc_rob = int(fcfg.cond_in_dim) == 39 + len(robot_names)
    ridx_t = torch.tensor([robot_id], device=device, dtype=torch.long)
    with (
        h5py.File(prepared_fast_input(pack_dir / "fit_256.hdf5"), "r") as hfit,
        h5py.File(prepared_fast_input(anchor_h5), "r") as hanc,
        open_wrist_cache(wrist_h5) as hw,
    ):
        expected.update(seed=slow_seed, checkpoint_format="raw_bf16", ema_applied=False, complete=True)
        for f in (hanc, hw):
            if any(f.attrs.get(k) != v for k, v in expected.items()):
                raise ValueError("Cache identity does not match the motion model")
        require_online_visual(
            slow.deepstack, slow_sha,
            (hw.attrs, "deepstack_visual_sha256"),
            (hanc.attrs, "visual_prefix_sha256"),
            (fckpt, "deepstack_visual_sha256"),
        )
        rng_seed = int(hanc.attrs["rng_seed"])
        rgb, offsets = load_rgb_frames(pack_dir, man, fit_only=True)
        wrist = hw["deepstack_wrist"]
        flat_items = []
        for ep_i, (ek, ep_task) in enumerate(
            zip(man["fit_episode_keys"], man["fit_episode_tasks"], strict=True)
        ):
            if task != "all" and ep_task != task:
                continue
            g = hfit["episodes"][ek]
            T = int(g["z_star"].shape[0])
            cur_off = int(offsets[ep_i])
            lang = man["fit_episode_langs"][ep_i]
            z_arr = g["z_star"][:]
            cands = [0, max(0, T - 8)]
            hi = np.flatnonzero(z_arr > 0.5)
            lo = np.flatnonzero(z_arr < 0.2)
            if len(hi) > 0:
                cands.append(int(hi[len(hi) // 2]))
            if len(lo) > 0:
                cands.append(int(lo[len(lo) // 2]))
            for t0 in sorted(set(cands)):
                h = min(3, max(0, T - 1 - t0))
                flat_items.append((ek, cur_off, t0, h, lang))
        if not flat_items:
            raise ValueError("No matching fit episodes")
        rng = np.random.default_rng(2026)
        sel_idx = rng.choice(len(flat_items), size=min(n_samples, len(flat_items)), replace=False)
        selected = [flat_items[int(i)] for i in sorted(sel_idx)]
        cos_ct, rel_ct, cos_cv, rel_cv, cos_w, rel_w = ([], [], [], [], [], [])
        dq_l, dr0_l, dr1_l, du_pre_l, du_post_l = ([], [], [], [], [])
        sat_flip = 0
        batch_examples, batch_seeds, singles, plan_errors = [], [], [], []
        for ek, off, t0, h, lang in selected:
            g = hfit["episodes"][ek]
            g_idx0 = off + t0
            g_idxt = off + t0 + h
            wr_img0 = rgb[g_idx0, -1]
            wr_imgt = rgb[g_idxt, -1]
            st11_0 = g["state_11d"][t0].astype(np.float32)
            st11_t = g["state_11d"][t0 + h].astype(np.float32)
            dm_all = g["actions_motion_7d"][:, :6].astype(np.float32)
            ct_c = torch.from_numpy(hanc["c_text"][g_idx0].astype(np.float32)).to(device).unsqueeze(0)
            cv_c = torch.from_numpy(hanc["c_vis"][g_idx0].astype(np.float32)).to(device).unsqueeze(0)
            pchunk_c = (
                torch.from_numpy(hanc["pred_norm_chunks"][g_idx0, 0].astype(np.float32))
                .to(device)
                .unsqueeze(0)
            )
            w0_c = torch.from_numpy(wrist[g_idx0].copy()).view(torch.bfloat16).to(device).float().unsqueeze(0)
            wt_c = torch.from_numpy(wrist[g_idxt].copy()).view(torch.bfloat16).to(device).float().unsqueeze(0)
            st_norm = state_encoder.encode_state(st11_0, robot_name)[None, :]
            ex_item = {"image": rgb[g_idx0], "lang": lang, "state": st_norm}
            seeds = [rollout_seed(rng_seed, g_idx0, 0)]
            b_on = slow.extract_slow_anchor_bundle([ex_item], num_rollouts_k=1, rollout_seeds=[seeds])
            batch_examples.append(ex_item)
            batch_seeds.append(seeds)
            singles.append(b_on["pred_norm_chunks"][0, 0].float().cpu())
            plan_errors.append(float((pchunk_c[0].cpu() - singles[-1][:, :7]).abs().max().item()))
            ct_o = b_on["c_text"].float()
            cv_o = b_on["c_vis"].float()
            w0_o = (
                slow.deepstack(torch.from_numpy(wr_img0[None].copy()).to(device)).to(torch.bfloat16).float()
            )
            wt_o = (
                slow.deepstack(torch.from_numpy(wr_imgt[None].copy()).to(device)).to(torch.bfloat16).float()
            )
            cos_ct.append(float(torch.nn.functional.cosine_similarity(ct_c, ct_o, dim=-1).item()))
            rel_ct.append(float(((ct_c - ct_o).norm() / ct_c.norm().clamp(min=1e-06)).item()))
            cos_cv.append(float(torch.nn.functional.cosine_similarity(cv_c, cv_o, dim=-1).item()))
            rel_cv.append(float(((cv_c - cv_o).norm() / cv_c.norm().clamp(min=1e-06)).item()))
            cos_w.append(
                float(torch.nn.functional.cosine_similarity(wt_c.flatten(1), wt_o.flatten(1), dim=-1).item())
            )
            rel_w.append(float(((wt_c - wt_o).norm() / wt_c.norm().clamp(min=1e-06)).item()))
            grip_n = state_encoder.normalize_grip(st11_t[9:11], robot_name)
            rot6d_t = st11_t[3:9]
            hist_raw = build_causal_dm_history(dm_all, t0 + h, hist_len=4).reshape(4, 6)
            dm_hist_n = dm_norm.normalize(hist_raw).reshape(24)
            p_h = pchunk_c[0, h].cpu().numpy()
            cparts = [p_h[:6], np.array([p_h[6]], dtype=np.float32), grip_n, dm_hist_n, rot6d_t]
            if inc_rob:
                cparts.append(robot_oh)
            cond_t = torch.from_numpy(np.concatenate(cparts, axis=0)[None]).to(
                device=device, dtype=torch.float32
            )
            sh_t = torch.tensor([h], device=device, dtype=torch.long)
            out_c = fast(
                wt_c,
                ct_c,
                cv_c,
                cond_t,
                sh_t,
                plan_chunk_norm=pchunk_c,
                vis_anchor_tokens=w0_c,
                robot_idx=ridx_t,
            )
            out_o = fast(
                wt_o,
                ct_o,
                cv_o,
                cond_t,
                sh_t,
                plan_chunk_norm=pchunk_c,
                vis_anchor_tokens=w0_o,
                robot_idx=ridx_t,
            )
            dm_h_phys = act_norm.unnormalize(p_h[:6][None])
            b_t = torch.from_numpy(b1.predict_np(dm_h_phys)).to(device=device, dtype=torch.float32)
            u_pre_c = fast.compose_command(b_t, out_c, sigma_t, clip_bounds=False)[0]
            u_pre_o = fast.compose_command(b_t, out_o, sigma_t, clip_bounds=False)[0]
            u_post_c = u_pre_c.clamp(-1.0, 1.0)
            u_post_o = u_pre_o.clamp(-1.0, 1.0)
            dq_l.append(float((out_c["q_prob"] - out_o["q_prob"]).abs().item()))
            dr0_l.append(float((out_c["r0_std"] - out_o["r0_std"]).abs().mean().item()))
            dr1_l.append(float((out_c["r1_std"] - out_o["r1_std"]).abs().mean().item()))
            du_pre_l.append(float((u_pre_c - u_pre_o).abs().mean().item()))
            du_post_l.append(float((u_post_c - u_post_o).abs().mean().item()))
            sat_flip += int(bool(((u_pre_c.abs() >= 1.0) != (u_pre_o.abs() >= 1.0)).any().item()))
        batch = slow.extract_slow_anchor_bundle(batch_examples, num_rollouts_k=1, rollout_seeds=batch_seeds)
        batched = batch["pred_norm_chunks"][:, 0].float().cpu()
        single = torch.stack(singles)
        diff = (batched - single).abs()
        grip_flips = ((batched[..., 6] >= 0.0) != (single[..., 6] >= 0.0)).float()
    return {
        "n_samples": len(selected),
        "c_text_cos_min": round(float(np.min(cos_ct)), 6),
        "c_text_rel_mean": round(float(np.mean(rel_ct)), 6),
        "c_vis_cos_min": round(float(np.min(cos_cv)), 6),
        "c_vis_rel_mean": round(float(np.mean(rel_cv)), 6),
        "wrist_cos_min": round(float(np.min(cos_w)), 6),
        "wrist_rel_mean": round(float(np.mean(rel_w)), 6),
        "fast_dq_mean": round(float(np.mean(dq_l)), 6),
        "fast_dq_max": round(float(np.max(dq_l)), 6),
        "fast_dr0_mean": round(float(np.mean(dr0_l)), 6),
        "fast_dr1_mean": round(float(np.mean(dr1_l)), 6),
        "fast_du_pre_mean": round(float(np.mean(du_pre_l)), 6),
        "fast_du_post_mean": round(float(np.mean(du_post_l)), 6),
        "fast_du_post_max": round(float(np.max(du_post_l)), 6),
        "sat_flip_rate": round(sat_flip / max(len(selected), 1), 4),
        "plan_cache_max_abs": max(plan_errors),
        "matched_batch_max_abs": float(diff.max()),
        "matched_batch_mean_abs": float(diff.mean()),
        "matched_batch_grip_flip_rate": float(grip_flips.mean()),
    }


def _read_c1(path, target, manifest_sha, slow_ckpt_sha256, normalizer_sha256):
    if path is None:
        return None
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {
        "manifest_sha256": manifest_sha,
        "target_type": target,
        "slow_ckpt_sha256": slow_ckpt_sha256,
        "normalizer_sha256": normalizer_sha256,
        "evaluated": True,
        "c1_evaluated": True,
        "num_inference_timesteps": 4,
        "action_param_dtype": "torch.bfloat16",
        "euler_accum_dtype": "torch.float32",
        "allow_tf32": False,
    }
    if not slow_ckpt_sha256 or not normalizer_sha256:
        raise ValueError("Missing diagnostic checkpoint or normalizer identity")
    for name, value in expected.items():
        if type(record.get(name)) is not type(value) or record[name] != value:
            raise ValueError(f"Diagnostic report mismatch: {name}")
    return record


def main() -> None:
    enforce_strict_fp32_no_tf32()
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--pack_dir", required=True)
    p.add_argument("--config_yaml", required=True)
    p.add_argument("--slow_ckpt", required=True)
    p.add_argument("--fast_ckpt", required=True)
    p.add_argument("--anchor_h5", required=True)
    p.add_argument("--wrist_h5", required=True)
    p.add_argument("--c1_motion_json")
    p.add_argument("--c1_cmd_json")
    p.add_argument("--cmd_slow_ckpt")
    p.add_argument("--slow_seed", type=int, default=42)
    p.add_argument("--out_json", required=True)
    p.add_argument("--n_samples", type=int, default=64)
    args = p.parse_args()
    if args.c1_cmd_json and not args.cmd_slow_ckpt:
        p.error("--c1_cmd_json requires --cmd_slow_ckpt")
    pack_dir = Path(args.pack_dir)
    prov = compute_em_and_zstar_provenance(pack_dir, "fit_stats_singletask.json")
    parity = run_b64_vs_b1_parity(
        pack_dir=pack_dir,
        config_yaml=args.config_yaml,
        slow_ckpt=args.slow_ckpt,
        fast_ckpt=args.fast_ckpt,
        anchor_h5=args.anchor_h5,
        wrist_h5=args.wrist_h5,
        task=args.task,
        n_samples=args.n_samples,
        slow_seed=args.slow_seed,
    )
    def report(path, target, ckpt):
        if path is None:
            return None
        return _read_c1(
            path, target, prov["manifest_sha256"], slow_checkpoint_sha(ckpt),
            prov["normalizer_sha256"],
        )

    c1_m = report(args.c1_motion_json, "motion", args.slow_ckpt)
    c1_c = report(args.c1_cmd_json, "cmd", args.cmd_slow_ckpt)
    out = {
        "task": args.task,
        "provenance": prov,
        "b64_vs_b1_parity": parity,
        "c1_symmetry": {"motion": c1_m, "cmd": c1_c},
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[diag_parity] {args.task} DONE: du_post_mean={parity['fast_du_post_mean']} dq_mean={parity['fast_dq_mean']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
