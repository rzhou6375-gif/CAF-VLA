from __future__ import annotations
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from caf_vla.geometry import NominalMapB1, mat_to_rot6d_np, quat_xyzw_to_mat_np, so3_exp_np, so3_log_np


class SPACEAdapter:

    def __init__(
        self,
        W0: np.ndarray,
        b0: np.ndarray,
        output_max: Optional[np.ndarray] = None,
        mu: float = 0.2,
        eps: float = 1e-06,
        use_nlms: bool = False,
    ) -> None:
        self.W0 = np.asarray(W0, dtype=np.float64).copy()
        self.b0 = np.asarray(b0, dtype=np.float64).copy()
        assert self.W0.shape == (6, 6) and self.b0.shape == (6,)
        self.scale = (
            np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5], dtype=np.float64)
            if output_max is None
            else np.asarray(output_max, dtype=np.float64).copy()
        )
        assert (
            self.scale.shape == (6,) and np.isfinite(self.scale).all() and np.all(self.scale > 0.0)
        ), f"Invalid SPACE output_max scale: {self.scale}"
        self.mu = float(mu)
        self.eps = float(eps)
        self.use_nlms = bool(use_nlms)
        self.W = self.W0.copy()
        self.b = self.b0.copy()
        self._last_cmd: Optional[np.ndarray] = None
        self._last_pos: Optional[np.ndarray] = None
        self._last_R: Optional[np.ndarray] = None

    @classmethod
    def fit_from_unloaded_calibration(
        cls,
        env_factory,
        output_max: np.ndarray,
        num_trajs: int = 10,
        steps_per_traj: int = 50,
        persist_steps: int = 10,
        mu: float = 0.2,
        seed: int = 2026,
        use_nlms: bool = False,
    ) -> Tuple["SPACEAdapter", dict]:
        scale = np.asarray(output_max, dtype=np.float64)
        assert (
            scale.shape == (6,) and np.isfinite(scale).all() and np.all(scale > 0.0)
        ), f"Invalid scale: {scale}"
        rng = np.random.default_rng(seed)
        env = env_factory()
        dm_scaled_list: List[np.ndarray] = []
        u_list: List[np.ndarray] = []
        response_ratios: List[float] = []
        min_eef_z = float("inf")
        stall_steps = 0
        try:
            for m in range(num_trajs):
                ep_seed = seed + m
                random.seed(ep_seed)
                np.random.seed(ep_seed)
                obs = env.reset()
                for _ in range(12):
                    obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
                pos_prev = obs["robot0_eef_pos"].astype(np.float64)
                R_prev = quat_xyzw_to_mat_np(obs["robot0_eef_quat"])
                safe_z_floor = float(pos_prev[2]) - 0.06

                def _sample_dir_and_cmd(prev_d_pos, prev_d_rot):
                    raw_p = (
                        rng.normal(size=(3,))
                        if prev_d_pos is None
                        else 0.7 * prev_d_pos + 0.3 * rng.normal(size=(3,))
                    )
                    raw_r = (
                        rng.normal(size=(3,))
                        if prev_d_rot is None
                        else 0.7 * prev_d_rot + 0.3 * rng.normal(size=(3,))
                    )
                    dp_dir = raw_p / max(float(np.linalg.norm(raw_p)), 1e-08)
                    dr_dir = raw_r / max(float(np.linalg.norm(raw_r)), 1e-08)
                    amp_p = float(rng.uniform(0.002, 0.01))
                    amp_r = float(rng.uniform(0.005, 0.02))
                    return (dp_dir, dr_dir, amp_p, amp_r)

                dp_dir, dr_dir, amp_p, amp_r = _sample_dir_and_cmd(None, None)
                for k in range(steps_per_traj):
                    if k > 0 and k % persist_steps == 0:
                        dp_dir, dr_dir, amp_p, amp_r = _sample_dir_and_cmd(dp_dir, dr_dir)
                    phys_cmd = np.concatenate([dp_dir * amp_p, dr_dir * amp_r], axis=0)
                    u6 = np.clip(phys_cmd / scale, -0.95, 0.95)
                    if pos_prev[2] < safe_z_floor and u6[2] < 0.0:
                        u6[2] = abs(u6[2])
                    act = np.concatenate([u6, np.array([-1.0])], axis=0)
                    obs_next, _, done, _ = env.step(act)
                    pos_next = obs_next["robot0_eef_pos"].astype(np.float64)
                    R_next = quat_xyzw_to_mat_np(obs_next["robot0_eef_quat"])
                    min_eef_z = min(min_eef_z, float(pos_next[2]))
                    dp = pos_next - pos_prev
                    dw = so3_log_np(R_next @ R_prev.T)
                    cmd_dp_norm = float(np.linalg.norm(u6[:3] * scale[:3]))
                    if cmd_dp_norm > 1e-06:
                        ratio_p = float(np.linalg.norm(dp)) / cmd_dp_norm
                        response_ratios.append(ratio_p)
                        if ratio_p < 0.1:
                            stall_steps += 1
                    dm_s = np.concatenate([dp, dw], axis=0) / scale
                    dm_scaled_list.append(dm_s)
                    u_list.append(u6)
                    pos_prev, R_prev = (pos_next, R_next)
                    if done:
                        break
        finally:
            env.close()
        DM_s = np.asarray(dm_scaled_list, dtype=np.float64)
        U = np.asarray(u_list, dtype=np.float64)
        X1 = np.concatenate([DM_s, np.ones((DM_s.shape[0], 1), dtype=np.float64)], axis=1)
        Theta, _, ols_rank, ols_svals = np.linalg.lstsq(X1, U, rcond=None)
        if ols_rank != 7 or not np.isfinite(Theta).all():
            raise ValueError("Unidentifiable unloaded SPACE calibration")
        W0 = Theta[:6].T.copy()
        b0 = Theta[6].copy()
        ols_cond = (
            float(ols_svals[0] / max(float(ols_svals[-1]), 1e-12)) if len(ols_svals) > 0 else float("inf")
        )
        rr_arr = (
            np.asarray(response_ratios, dtype=np.float64)
            if response_ratios
            else np.zeros((1,), dtype=np.float64)
        )
        meta = {
            "num_trajs": num_trajs,
            "steps_per_traj": steps_per_traj,
            "persist_steps": persist_steps,
            "n_samples": int(DM_s.shape[0]),
            "ols_rank": int(ols_rank),
            "ols_cond": round(ols_cond, 4),
            "min_eef_z": round(float(min_eef_z), 4),
            "stall_frac": round(float(stall_steps) / max(len(response_ratios), 1), 4),
            "response_ratio_p10": round(float(np.percentile(rr_arr, 10)), 4),
            "response_ratio_p50": round(float(np.percentile(rr_arr, 50)), 4),
            "response_ratio_p90": round(float(np.percentile(rr_arr, 90)), 4),
            "update_coordinate_system": "scaled_nlms" if use_nlms else "physical_equivalent_lms",
            "mu": mu,
            "use_nlms": use_nlms,
            "seed": seed,
            "output_max": scale.tolist(),
            "W0": W0.tolist(),
            "b0": b0.tolist(),
        }
        return (cls(W0=W0, b0=b0, output_max=scale, mu=mu, use_nlms=use_nlms), meta)

    @classmethod
    def from_nominal_b1(
        cls,
        b1: NominalMapB1,
        output_max: np.ndarray,
        mu: float = 0.2,
        use_nlms: bool = False,
    ) -> Tuple["SPACEAdapter", dict]:
        scale = np.asarray(output_max, dtype=np.float64)
        assert (
            scale.shape == (6,) and np.isfinite(scale).all() and np.all(scale > 0.0)
        ), f"Invalid scale: {scale}"
        A = np.asarray(b1.A, dtype=np.float64)
        b0 = np.asarray(b1.b, dtype=np.float64).copy()
        W0 = (A * scale[None, :]).copy()
        if W0.shape != (6, 6) or b0.shape != (6,) or not (np.isfinite(W0).all() and np.isfinite(b0).all()):
            raise ValueError("Invalid NominalMapB1 for offline SPACE initialization")
        meta = {
            "calibration_mode": "offline_b1",
            "update_coordinate_system": "scaled_nlms" if use_nlms else "physical_equivalent_lms",
            "mu": float(mu),
            "use_nlms": bool(use_nlms),
            "output_max": scale.tolist(),
            "W0": W0.tolist(),
            "b0": b0.tolist(),
        }
        return (cls(W0=W0, b0=b0, output_max=scale, mu=mu, use_nlms=use_nlms), meta)

    def reset(self) -> None:
        self.W = self.W0.copy()
        self.b = self.b0.copy()
        self._last_cmd = None
        self._last_pos = None
        self._last_R = None

    def reanchor_only(self, cur_pos: np.ndarray, cur_quat_xyzw: np.ndarray) -> None:
        self._last_pos = np.asarray(cur_pos, dtype=np.float64)
        self._last_R = quat_xyzw_to_mat_np(cur_quat_xyzw)
        self._last_cmd = None

    def observe_and_update_causal(self, cur_pos: np.ndarray, cur_quat_xyzw: np.ndarray) -> None:
        pos = np.asarray(cur_pos, dtype=np.float64)
        R = quat_xyzw_to_mat_np(cur_quat_xyzw)
        if self._last_cmd is not None and self._last_pos is not None and (self._last_R is not None):
            dp = pos - self._last_pos
            dw = so3_log_np(R @ self._last_R.T)
            dm_phys = np.concatenate([dp, dw], axis=0)
            dm_s = dm_phys / self.scale
            u_pred = self.W @ dm_s + self.b
            err = self._last_cmd - u_pred
            if self.use_nlms:
                denom = float(np.dot(dm_s, dm_s)) + 1.0 + self.eps
                step = self.mu / denom
                self.W = self.W + step * np.outer(err, dm_s)
                self.b = self.b + step * err
            else:
                self.W = self.W + self.mu * np.outer(err, dm_s) * self.scale[None, :] ** 2
                self.b = self.b + self.mu * err
        self._last_pos = pos
        self._last_R = R

    def predict(self, dm_target: np.ndarray) -> np.ndarray:
        dm_arr = np.asarray(dm_target, dtype=np.float64)
        if not np.isfinite(dm_arr).all():
            raise FloatingPointError(f"Non-finite SPACE dm_target: {dm_arr}")
        dm_s = dm_arr / self.scale
        u_raw = self.W @ dm_s + self.b
        if not np.isfinite(u_raw).all():
            raise FloatingPointError(f"Non-finite pre-clip SPACE command: {u_raw}")
        u6 = np.clip(u_raw, -1.0, 1.0)
        self._last_cmd = u6.copy()
        return u6.astype(np.float32)


def reconstruct_world_virtual_command_path(
    pos: np.ndarray,
    quat_xyzw: np.ndarray,
    actions_u6: np.ndarray,
    output_max: np.ndarray,
    *,
    zero_rot_hold: bool = True,
    control_mode: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(pos, dtype=np.float64)
    u6 = np.clip(np.asarray(actions_u6, dtype=np.float64), -1.0, 1.0)
    scale = np.asarray(output_max, dtype=np.float64)
    assert scale.shape == (6,), f"Expected 6D output_max from env_args, got {scale.shape}"
    R = quat_xyzw_to_mat_np(quat_xyzw)
    T = len(pos)
    dp_cmd = u6[:, :3] * scale[None, :3]
    rot_cmd = u6[:, 3:6] * scale[None, 3:6]
    dR_all = so3_exp_np(rot_cmd)
    if zero_rot_hold and control_mode is None:
        p_goal = pos + dp_cmd
        R_goal = np.empty_like(R)
        prev_goal_R = R[0].copy()
        rot_norms = np.linalg.norm(rot_cmd, axis=-1)
        for t in range(T):
            if rot_norms[t] > 1e-08:
                prev_goal_R = dR_all[t] @ R[t]
            R_goal[t] = prev_goal_R
    else:
        mode = np.full((T,), -1.0, dtype=np.float64) if control_mode is None else np.asarray(control_mode, dtype=np.float64)
        if mode.shape != (T,) or not np.isfinite(mode).all():
            raise ValueError(f"Expected finite control_mode shape ({T},), got {mode.shape}")
        p_goal = np.empty_like(pos)
        R_goal = np.empty_like(R)
        prev_goal_p = pos[0].copy()
        prev_goal_R = R[0].copy()
        for t in range(T):
            if mode[t] > 0.0:
                prev_goal_p = pos[t].copy()
                prev_goal_R = R[t].copy()
                p_goal[t] = prev_goal_p
                R_goal[t] = prev_goal_R
            else:
                prev_goal_p = pos[t] + dp_cmd[t]
                prev_goal_R = dR_all[t] @ R[t]
                p_goal[t] = prev_goal_p
                R_goal[t] = prev_goal_R
    state_9d = np.concatenate([pos, mat_to_rot6d_np(R, dtype=np.float64)], axis=-1)
    cmd_9d = np.concatenate([p_goal, mat_to_rot6d_np(R_goal, dtype=np.float64)], axis=-1)
    return (state_9d, cmd_9d)


def compute_csdw_weights_for_episodes(
    episodes: List[dict],
    output_max: np.ndarray,
    gamma: float = 0.37,
    fps: float = 20.0,
    action_horizon: int = 16,
    action_stride: int = 1,
    official_compute_weights_fn=None,
    require_official: bool = True,
    zero_rot_hold: bool = True,
) -> Tuple[np.ndarray, dict]:
    scale = np.asarray(output_max, dtype=np.float64)
    assert scale.shape == (6,) and np.all(scale > 0.0)
    state_list, cmd_list, ep_ids, ep_lengths, cm_list = ([], [], [], [], [])
    used_control_mode = False
    for ep_idx, ep in enumerate(episodes):
        cm = ep.get("control_mode")
        if cm is not None:
            used_control_mode = True
        s9, c9 = reconstruct_world_virtual_command_path(
            ep["eef_pos"],
            ep["eef_quat"],
            ep["actions"][:, :6],
            scale,
            zero_rot_hold=zero_rot_hold,
            control_mode=cm,
        )
        state_list.append(s9)
        cmd_list.append(c9)
        ep_ids.append(np.full((len(s9),), ep_idx, dtype=np.int64))
        ep_lengths.append(len(s9))
        cm_list.append(np.full((len(s9),), -1.0, dtype=np.float64) if cm is None else np.asarray(cm, dtype=np.float64))
    all_s = np.concatenate(state_list, axis=0)
    all_c = np.concatenate(cmd_list, axis=0)
    all_ep = np.concatenate(ep_ids, axis=0)
    all_cm = np.concatenate(cm_list, axis=0)
    if not require_official:
        raise ValueError("CSDW requires official scoring")
    if official_compute_weights_fn is None:
        from csdw.scoring import compute_weights as official_compute_weights_fn
    ch_names = ("eef_x", "eef_y", "eef_z", "rot_r00", "rot_r10", "rot_r20", "rot_r01", "rot_r11", "rot_r21")
    channels = [
        {"name": name, "action_index": i, "state_index": i, "group": "pos" if i < 3 else "rot"}
        for i, name in enumerate(ch_names)
    ]
    _, weights = official_compute_weights_fn(
        all_c,
        all_s,
        all_ep,
        channels,
        fps=float(fps),
        gamma=float(gamma),
        action_horizon=int(action_horizon),
        action_stride=int(action_stride),
    )
    all_w = np.asarray(weights, dtype=np.float32).copy()
    if used_control_mode:
        all_w[all_cm > 0.0] = 1.0
    assert all_w.shape == (len(all_s),), f"Invalid CSDW weight shape {all_w.shape} != ({len(all_s)},)"
    assert np.isfinite(all_w).all(), "Non-finite CSDW weights detected!"
    assert np.all(all_w >= 0.0), "Negative CSDW weights detected!"
    meta = {
        "used_official_csdw": True,
        "official_fn_qualname": getattr(official_compute_weights_fn, "__module__", "")
        + "."
        + getattr(official_compute_weights_fn, "__name__", ""),
        "gamma": float(gamma),
        "fps": float(fps),
        "action_horizon": int(action_horizon),
        "action_stride": int(action_stride),
        "zero_rot_hold": bool(zero_rot_hold),
        "used_control_mode": bool(used_control_mode),
        "output_max": scale.tolist(),
        "total_frames": int(len(all_w)),
        "ep_lengths_sha256": hashlib.sha256(json.dumps(ep_lengths).encode("utf-8")).hexdigest(),
        "weights_sha256": hashlib.sha256(all_w.tobytes()).hexdigest(),
        "weight_mean": float(np.mean(all_w)),
        "weight_p95": float(np.percentile(all_w, 95.0)),
    }
    return (all_w, meta)


def _check_csdw_weights(weights, meta, manifest_sha256, num_frames, trajectory_sha256):
    if not manifest_sha256 or meta.get("manifest_sha256") != manifest_sha256:
        raise ValueError("CSDW manifest SHA mismatch")
    if (
        not isinstance(trajectory_sha256, str)
        or len(trajectory_sha256) != 64
        or any(c not in "0123456789abcdef" for c in trajectory_sha256)
        or meta.get("trajectory_sha256") != trajectory_sha256
    ):
        raise ValueError("CSDW trajectory SHA mismatch")
    contract = dict(gamma=0.37, fps=20.0, action_horizon=16, action_stride=1)
    if meta.get("used_official_csdw") is not True or any(meta.get(k) != v for k, v in contract.items()):
        raise ValueError("CSDW scoring parameters mismatch")
    if (
        weights.dtype != np.float32
        or weights.shape != (num_frames,)
        or meta.get("total_frames") != num_frames
    ):
        raise ValueError("CSDW frame count or dtype mismatch")
    if not np.isfinite(weights).all() or weights.min() < 1 or weights.max() > 1.370001:
        raise ValueError("Invalid CSDW weights")
    if hashlib.sha256(weights.tobytes()).hexdigest() != meta.get("weights_sha256"):
        raise ValueError("CSDW weights SHA mismatch")


def save_csdw_weights(path, weights, meta, *, trajectory_sha256):
    path = Path(path)
    weights = np.asarray(weights, dtype=np.float32)
    meta = dict(meta)
    meta.setdefault("weights_sha256", hashlib.sha256(weights.tobytes()).hexdigest())
    meta.setdefault("total_frames", len(weights))
    _check_csdw_weights(weights, meta, meta["manifest_sha256"], len(weights), trajectory_sha256)
    import uuid
    from scripts.cluster import job_fence

    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp.npz")
    try:
        np.savez(tmp, weights=weights, meta_json=json.dumps(meta, sort_keys=True))
        with job_fence():
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_csdw_weights(path, manifest_sha256, num_frames, *, trajectory_sha256):
    with np.load(path, allow_pickle=False) as payload:
        meta = json.loads(str(payload["meta_json"]))
        weights = payload["weights"]
    _check_csdw_weights(weights, meta, manifest_sha256, num_frames, trajectory_sha256)
    return weights


class PassiveSE3Tracker:

    def __init__(
        self,
        b1: NominalMapB1,
        beta: float = 0.35,
        max_pos_err_m: float = 0.02,
        max_rot_err_rad: float = 0.15,
        context_tag: str = "pilot1_diagnostic",
    ) -> None:
        if "4cell" in context_tag.lower() or "stale" in context_tag.lower() or "caf" in context_tag.lower():
            raise RuntimeError(f"PassiveSE3Tracker is strictly forbidden in '{context_tag}'!")
        self.b1 = b1
        self.beta = float(beta)
        self.max_pos_err_m = float(max_pos_err_m)
        self.max_rot_err_rad = float(max_rot_err_rad)
        self.p_ref: Optional[np.ndarray] = None
        self.R_ref: Optional[np.ndarray] = None

    def reset_anchor(self, pos: np.ndarray, quat_xyzw: np.ndarray) -> None:
        self.p_ref = np.asarray(pos, dtype=np.float64).copy()
        self.R_ref = quat_xyzw_to_mat_np(quat_xyzw).copy()

    def step_command(self, cur_pos: np.ndarray, cur_quat_xyzw: np.ndarray, dm_step: np.ndarray) -> np.ndarray:
        assert self.p_ref is not None and self.R_ref is not None
        dm = np.asarray(dm_step, dtype=np.float64)
        cur_p = np.asarray(cur_pos, dtype=np.float64)
        cur_R = quat_xyzw_to_mat_np(cur_quat_xyzw)
        e_p = self.p_ref - cur_p
        ep_n = float(np.linalg.norm(e_p))
        if ep_n > self.max_pos_err_m:
            e_p = e_p * (self.max_pos_err_m / ep_n)
        e_w = so3_log_np(self.R_ref @ cur_R.T)
        ew_n = float(np.linalg.norm(e_w))
        if ew_n > self.max_rot_err_rad:
            e_w = e_w * (self.max_rot_err_rad / ew_n)
        self.p_ref = self.p_ref + dm[:3]
        self.R_ref = so3_exp_np(dm[3:6]) @ self.R_ref
        dm_corr = dm + self.beta * np.concatenate([e_p, e_w], axis=0)
        return np.clip(self.b1.predict_np(dm_corr), -1.0, 1.0).astype(np.float32)
