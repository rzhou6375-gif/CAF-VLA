from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("highest")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from caf_vla.visual_identity import same_visual
from caf_vla.ckpt_io import prepared_fast_input, stage_ckpt_for_load
from caf_vla.precision import enforce_strict_fp32_no_tf32
from caf_vla.train_stage2_fast import _validate_cache_identity
from caf_vla.data_pack import Stage2CachedFastDataset
from caf_vla.fast_compensator import FastCompensator, FastCompensatorConfig
from caf_vla.geometry import PerRobotResidualScale6D, residual_scale_from_dict


def _qfixed_wrist_pair(ds, obs_rows, anchor_rows, device):
    def read_wrist(rows):
        if ds._mapped_wrist is not None:
            selected = torch.from_numpy(ds._mapped_wrist[rows])
            if selected.dtype == torch.uint16:
                selected = selected.view(torch.bfloat16)
        else:
            source = ds._ram_ds_u16_t
            if source.dtype == torch.uint16:
                source = source.view(torch.bfloat16)
            selected = torch.index_select(source, 0, torch.from_numpy(rows).to(source.device))
        return selected.to(device).float()

    live = read_wrist(obs_rows)
    if ds.feedback_mode == "stale":
        return live, live
    lookup = np.searchsorted(obs_rows, anchor_rows)
    if np.any(lookup == len(obs_rows)) or not np.array_equal(obs_rows[lookup], anchor_rows):
        return live, read_wrist(anchor_rows)
    indices = torch.from_numpy(lookup).to(device=device, non_blocking=True)
    return live, torch.index_select(live, 0, indices)


def main() -> None:
    enforce_strict_fp32_no_tf32()
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--pack_dir", required=True)
    ap.add_argument("--anchor_h5", required=True)
    ap.add_argument("--wrist_h5", required=True)
    ap.add_argument("--fast_ckpt", required=True)
    ap.add_argument("--fit_stats_file", default="fit_stats_singletask.json")
    ap.add_argument("--exec_horizon", type=int, default=8)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()
    args.anchor_h5 = str(prepared_fast_input(args.anchor_h5))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(stage_ckpt_for_load(args.fast_ckpt), map_location="cpu", weights_only=False)
    if args.exec_horizon != 8 or ckpt.get("target_type") != "motion" or ckpt.get("allow_tf32") is not False:
        raise ValueError("Expected the strict eight-step motion protocol")
    cfg = FastCompensatorConfig(**ckpt["cfg"])
    model = FastCompensator(cfg).to(device=device, dtype=torch.float32).eval()
    model.load_state_dict(ckpt["ema_state_dict"], strict=True)
    rs_d = ckpt["residual_scale"]
    res_scale = residual_scale_from_dict(rs_d)
    ds = Stage2CachedFastDataset(
        pack_dir=args.pack_dir,
        anchor_cache_h5=args.anchor_h5,
        deepstack_cache_h5=args.wrist_h5,
        residual_target_mode=str(ckpt.get("residual_target_mode", "r_gt")),
        feedback_mode=str(ckpt.get("feedback_mode", "fresh")),
        residual_scale=res_scale,
        action_horizon=16,
        train_horizon=int(ckpt.get("train_horizon", 8)),
        expected_deepstack_idx=int(ckpt.get("deepstack_idx", 0)),
        fit_stats_file=args.fit_stats_file,
        use_wrist_vis=bool(cfg.use_wrist_vis),
        visual_readout_mode=str(cfg.visual_readout_mode),
        include_robot_id=bool(ckpt.get("include_robot_id", False)),
        allow_cross_layer_visual_cache=int(ckpt.get("deepstack_idx", 0)) != 0,
    )
    assert str(ckpt.get("manifest_sha256", "")) == str(
        ds.manifest["manifest_sha256"]
    ), f"fast_ckpt manifest_sha256 mismatch: {ckpt.get('manifest_sha256')} != {ds.manifest['manifest_sha256']}"
    assert str(ckpt.get("normalizer_sha256", "")) == str(
        ds.normalizer_sha256
    ), f"fast_ckpt normalizer_sha256 mismatch: {ckpt.get('normalizer_sha256')} != {ds.normalizer_sha256}"
    assert str(ckpt.get("slow_ckpt_sha256", "")) == str(
        ds.slow_ckpt_sha256
    ), f"fast_ckpt slow_ckpt_sha256 mismatch: {ckpt.get('slow_ckpt_sha256')} != {ds.slow_ckpt_sha256}"
    if cfg.use_wrist_vis:
        if not same_visual(
            ckpt.get("visual_source_v1"), ckpt.get("deepstack_visual_sha256", ""),
            ds.visual_source_v1, ds.deepstack_visual_sha256,
        ):
            raise ValueError("Fast checkpoint visual identity mismatch")
    if ckpt.get("robot_names") is not None:
        assert tuple(ckpt["robot_names"]) == tuple(
            ds.robot_names
        ), f"fast_ckpt robot_names mismatch: {ckpt['robot_names']} != {ds.robot_names}"
    slow_seed = _validate_cache_identity(args.anchor_h5, args.wrist_h5, ds)
    if ckpt["train_cfg"]["slow_seed"] != slow_seed or (args.task != "all" and args.task not in ds.manifest["tasks"]):
        raise ValueError("Mismatched slow seed or task")
    ds.preload_caches_to_ram()
    H_exec = int(args.exec_horizon)
    b_t_all, u_demo_all, r0_all, r1_all, rmix_all, q_all, z_all, ep_all, er_all, arm_all = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    with torch.no_grad():
        ep_start = 0
        for ep_i, ep_len in enumerate(ds.ep_lengths):
            n_valid = max(0, int(ep_len) - 1)
            ep_task = ds.ep_tasks[ep_i]
            if args.task != "all" and ep_task != args.task:
                ep_start += n_valid
                continue
            t0_list = list(range(0, n_valid, H_exec))
            g_t0_list, h_list = ([], [])
            for t0 in t0_list:
                for h in range(min(H_exec, n_valid - t0)):
                    g_t0_list.append(ep_start + t0)
                    h_list.append(h)
            ep_start += n_valid
            if not g_t0_list:
                continue
            g_t0 = np.asarray(g_t0_list, dtype=np.int64)
            h_arr = np.asarray(h_list, dtype=np.int64)
            g_t = g_t0 + h_arr
            g_obs = g_t0 if ds.feedback_mode == "stale" else g_t
            obs_h_arr = np.zeros_like(h_arr) if ds.feedback_mode == "stale" else h_arr
            N = len(g_t0)
            for s in range(0, N, 256):
                sl = slice(s, min(N, s + 256))
                gt0_b, gt_b, gobs_b, hb, obsh_b = (g_t0[sl], g_t[sl], g_obs[sl], h_arr[sl], obs_h_arr[sl])
                Bn = len(gt0_b)
                plan_c = np.asarray(ds._ram_chunks[gt0_b, 0, :, :], dtype=np.float32)
                pred_h = plan_c[np.arange(Bn), hb]
                u_demo = ds._flat_u_cmd[gt_b]
                dm_slow = ds.dm_norm.unnormalize(pred_h[:, :6])
                b1_ep = ds.b1_by_task.get(ep_task, ds.b1)
                b_t = b1_ep.predict_np(dm_slow)
                b1_gt = ds._flat_b1_dm_gt[gt_b]
                cond_parts = [
                    pred_h[:, :6],
                    pred_h[:, 6:7],
                    ds._flat_grip_n[gobs_b],
                    ds._flat_dm_hist_n[gobs_b],
                    ds._flat_rot6d[gobs_b],
                ]
                if ds.include_robot_id:
                    cond_parts.append(ds._flat_robot_oh[gobs_b])
                cond_t = torch.from_numpy(np.concatenate(cond_parts, axis=1).astype(np.float32)).to(device)
                ct_t = torch.from_numpy(np.ascontiguousarray(ds._ram_ct[gt0_b])).to(device)
                cv_t = torch.from_numpy(np.ascontiguousarray(ds._ram_cv[gt0_b])).to(device)
                pc_t = torch.from_numpy(np.ascontiguousarray(plan_c)).to(device)
                sh_t = torch.from_numpy(hb).to(device)
                obsh_t = torch.from_numpy(obsh_b).to(device)
                rids_np = (
                    np.asarray(ds._anc_robot_id[gt0_b], dtype=np.int64)
                    if ds._anc_robot_id is not None
                    else np.zeros((Bn,), dtype=np.int64)
                )
                ridx_t = torch.from_numpy(rids_np).to(device)
                vis_t = vis_a_t = None
                if cfg.use_wrist_vis:
                    vis_t, vis_a_t = _qfixed_wrist_pair(ds, gobs_b, gt0_b, device)
                out = model(
                    vis_t,
                    ct_t,
                    cv_t,
                    cond_t,
                    sh_t,
                    plan_chunk_norm=pc_t,
                    vis_anchor_tokens=vis_a_t,
                    robot_idx=ridx_t,
                    obs_step_h=obsh_t,
                )
                if isinstance(res_scale, PerRobotResidualScale6D):
                    sig = np.asarray(res_scale.sigma_for_robot_ids(rids_np), dtype=np.float32)
                else:
                    sig = np.asarray(res_scale.sigma, dtype=np.float32)[None, :]
                r0_phys = out["r0_std"].cpu().numpy() * sig
                r1_phys = out["r1_std"].cpu().numpy() * sig
                rmix_phys = out["r_mix_std"].cpu().numpy() * sig
                q_np = out["q_prob"].cpu().numpy()
                z_np = ds._flat_z_star[gt_b]
                r_gt_phys = u_demo - b1_gt
                e_p = b_t - b1_gt
                e_r = rmix_phys - r_gt_phys
                b_t_all.append(b_t)
                u_demo_all.append(u_demo)
                r0_all.append(r0_phys)
                r1_all.append(r1_phys)
                rmix_all.append(rmix_phys)
                q_all.append(q_np)
                z_all.append(z_np)
                ep_all.append(e_p)
                er_all.append(e_r)
                arm_all.append(ds._flat_arm_active[gt_b] > 0.5)
    B_t = np.concatenate(b_t_all, axis=0)
    U_d = np.concatenate(u_demo_all, axis=0)
    R0 = np.concatenate(r0_all, axis=0)
    R1 = np.concatenate(r1_all, axis=0)
    Rmix = np.concatenate(rmix_all, axis=0)
    Q = np.concatenate(q_all, axis=0)
    Z = np.concatenate(z_all, axis=0)
    Ep = np.concatenate(ep_all, axis=0)
    Er = np.concatenate(er_all, axis=0)
    arm_mask = np.concatenate(arm_all, axis=0)
    expected_n = sum(
        (
            max(0, int(n) - 1)
            for n, task in zip(ds.ep_lengths, ds.ep_tasks, strict=True)
            if args.task == "all" or task == args.task
        )
    )
    assert (
        len(Q) == expected_n and expected_n > 0
    ), f"Incomplete fit frames: got {len(Q)}, expected {expected_n}"
    if int(ds.manifest.get("action_dim", 7)) == 12:
        assert np.any(arm_mask), f"No arm-active frames in 12D task {args.task}"
        B_t = B_t[arm_mask]
        U_d = U_d[arm_mask]
        R0 = R0[arm_mask]
        R1 = R1[arm_mask]
        Rmix = Rmix[arm_mask]
        Q = Q[arm_mask]
        Z = Z[arm_mask]
        Ep = Ep[arm_mask]
        Er = Er[arm_mask]
    for arr_name, arr in (
        ("B_t", B_t),
        ("U_d", U_d),
        ("R0", R0),
        ("R1", R1),
        ("Rmix", Rmix),
        ("Q", Q),
        ("Z", Z),
        ("Ep", Ep),
        ("Er", Er),
    ):
        assert np.isfinite(arr).all(), f"Non-finite values detected in {arr_name} during fit_qfixed!"
    best_q = None
    best_mse = float("inf")
    for qi in range(101):
        qv = qi / 100.0
        u_hat = np.clip(B_t + (1.0 - qv) * R0 + qv * R1, -1.0, 1.0)
        mse = float(np.mean((u_hat - U_d) ** 2))
        assert np.isfinite(mse), f"Non-finite MSE at q={qv:.2f}!"
        if mse < best_mse - 1e-12:
            best_mse = mse
            best_q = qv
    assert best_q is not None and np.isfinite(
        best_mse
    ), f"q_fixed grid search failed: best_q={best_q}, best_mse={best_mse}"
    u_dyn_clip = np.clip(B_t + Rmix, -1.0, 1.0)
    u_dyn_raw = B_t + Rmix
    mse_dyn_clip = float(np.mean((u_dyn_clip - U_d) ** 2))
    mse_dyn_raw = float(np.mean((u_dyn_raw - U_d) ** 2))
    E_p = float(np.mean(np.sum(Ep**2, axis=-1)))
    E_r = float(np.mean(np.sum(Er**2, axis=-1)))
    E_x = float(2.0 * np.mean(np.sum(Ep * Er, axis=-1)))
    np.testing.assert_allclose(E_p + E_r + E_x, 6.0 * mse_dyn_raw, rtol=0.0001, atol=1e-06)
    diff_r = R1 - R0
    r_gt = U_d - (B_t - Ep)
    num = np.sum((r_gt - R0) * diff_r, axis=-1)
    den = np.sum(diff_r**2, axis=-1) + 1e-08
    q_oracle = np.clip(num / den, 0.0, 1.0)
    u_oracle = np.clip(B_t + (1.0 - q_oracle[:, None]) * R0 + q_oracle[:, None] * R1, -1.0, 1.0)
    mse_residual_oracle_clip = float(np.mean((u_oracle - U_d) ** 2))
    res = {
        "task": args.task,
        "manifest_sha256": ds.manifest["manifest_sha256"],
        "normalizer_sha256": ds.normalizer_sha256,
        "slow_ckpt_sha256": ds.slow_ckpt_sha256,
        "fast_ckpt": str(args.fast_ckpt),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32),
        "n_frames_fit": int(len(Q)),
        "q_fixed": round(float(best_q), 2),
        "mse_q_fixed_clip": round(best_mse, 6),
        "mse_dyn_clip": round(mse_dyn_clip, 6),
        "mse_dyn_unclipped": round(mse_dyn_raw, 6),
        "mse_residual_oracle_clip": round(mse_residual_oracle_clip, 6),
        "mean_q_dyn": round(float(np.mean(Q)), 5),
        "mean_z_star": round(float(np.mean(Z)), 5),
        "error_decomp": {
            "E_p": round(E_p, 6),
            "E_r": round(E_r, 6),
            "E_x": round(E_x, 6),
            "E_total_check": round(E_p + E_r + E_x, 6),
            "E_p_high_z": (
                round(float(np.mean(np.sum(Ep[Z >= 0.5] ** 2, axis=-1))), 6) if np.any(Z >= 0.5) else None
            ),
            "E_r_high_z": (
                round(float(np.mean(np.sum(Er[Z >= 0.5] ** 2, axis=-1))), 6) if np.any(Z >= 0.5) else None
            ),
            "E_x_high_z": (
                round(float(2.0 * np.mean(np.sum(Ep[Z >= 0.5] * Er[Z >= 0.5], axis=-1))), 6)
                if np.any(Z >= 0.5)
                else None
            ),
        },
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[fit_qfixed] {args.task}: q_fixed={res['q_fixed']:.2f} | mse_dyn={mse_dyn_clip:.5f} vs qfix={best_mse:.5f} | E_p={E_p:.4f} E_r={E_r:.4f} E_x={E_x:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
