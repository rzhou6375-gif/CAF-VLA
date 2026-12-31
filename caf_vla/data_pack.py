from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Dict, List, Literal, NamedTuple, Optional, Sequence, Tuple
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from caf_vla.ckpt_io import prepared_fast_input
from caf_vla.visual_identity import cache_visual_source, same_visual
from caf_vla.geometry import (
    compute_split_sha256,
    NominalMapB1,
    fit_b1_clean,
    PerRobotResidualScale6D,
    ResidualScaleLike,
    compute_left_action_delta_m,
    encode_robot_onehot,
    quat_xyzw_to_rot6d_np,
    resolve_robot_id,
    resolve_stats_bundle,
)

MIMICGEN_CLEAN_INSTRUCTIONS: Dict[str, str] = {
    "Square_D2": "Pick up the square nut and insert it onto the square peg.",
    "MugCleanup_D1": "Open the drawer, put the mug inside the drawer, and close the drawer.",
    "Threading_D2": "Pick up the needle and thread it through the tripod hole.",
    "ThreePieceAssembly_D2": "Pick up the first piece and insert it into the base, then pick up the second piece and insert it onto the first piece.",
    "NutAssembly_D0": "Pick up the nuts and insert them onto their matching pegs.",
    "Coffee_D2": "Pick up the coffee pod, insert it into the coffee machine, and close the lid.",
    "CoffeePreparation_D1": "Place the mug upright on the coffee machine, open the lid and drawer, retrieve the coffee pod from the drawer, insert the coffee pod into the holder, and close the lid.",
    "HammerCleanup_D1": "Open the drawer, put the hammer inside the drawer, and close the drawer.",
    "Kitchen_D1": "Turn on the stove, place the pot on the stove, put the bread into the pot, place the pot in the serving area, and turn off the stove.",
    "PickPlace_D0": "Pick up the milk, bread, cereal, and can and place each item into its corresponding bin.",
    "StackThree_D1": "Stack the three cubes vertically on top of one another.",
    "Stack_D1": "Pick up the red cube and stack it on top of the green cube.",
}


def resolve_robot_by_task(manifest: dict) -> Dict[str, str]:
    if "robot_by_task" in manifest and isinstance(manifest["robot_by_task"], dict):
        return {str(k): str(v) for k, v in manifest["robot_by_task"].items()}
    out: Dict[str, str] = {}
    env_by_task = manifest.get("env_args_by_task", {})
    for task in manifest.get("tasks", []):
        ea = env_by_task.get(task, {})
        robots = ea.get("env_kwargs", {}).get("robots", ["Panda"])
        rname = robots[0] if isinstance(robots, list) and robots else str(robots)
        out[str(task)] = str(rname)
    return out


def resolve_b1_by_task(stats: dict, manifest: dict) -> Dict[str, NominalMapB1]:
    b1_default = NominalMapB1.from_dict(stats["b1"])
    b1_by_robot_raw = stats.get("b1_by_robot")
    tasks = list(manifest.get("tasks", []))
    robot_by_task = resolve_robot_by_task(manifest)
    assert set(tasks).issubset(
        set(robot_by_task.keys())
    ), f"Missing robot mapping for tasks: {sorted(set(tasks) - set(robot_by_task.keys()))}"
    unique_robots = {robot_by_task[t] for t in tasks}
    if len(unique_robots) > 1:
        assert isinstance(b1_by_robot_raw, dict) and unique_robots.issubset(
            set(b1_by_robot_raw.keys())
        ), f"Multi-robot pack ({sorted(unique_robots)}) requires per-robot b1_by_robot in fit_stats.json! Found keys: {(sorted(b1_by_robot_raw.keys()) if isinstance(b1_by_robot_raw, dict) else None)}"
    out: Dict[str, NominalMapB1] = {}
    for task in tasks:
        rname = robot_by_task[task]
        if isinstance(b1_by_robot_raw, dict) and rname in b1_by_robot_raw:
            out[task] = NominalMapB1.from_dict(b1_by_robot_raw[rname])
        else:
            out[task] = b1_default
    return out


def screen_hdf5_cmd_state_gap(hdf5_path: str, max_demos: int = 100) -> dict:
    with h5py.File(hdf5_path, "r") as f:
        demos = sorted(list(f["data"].keys()), key=lambda s: int(s.split("_")[-1]))
        env_args = json.loads(f["data"].attrs["env_args"])
        env_name = str(env_args.get("env_name", Path(hdf5_path).stem))
        ctrl = env_args.get("env_kwargs", {}).get("controller_configs", {})
        output_max = np.asarray(ctrl.get("output_max", [0.05, 0.05, 0.05, 0.5, 0.5, 0.5]), dtype=np.float64)
        dm_list, dm_prev_list, u_list, lens = ([], [], [], [])
        for d in demos[:max_demos]:
            grp = f["data"][d]
            act = grp["actions"][:].astype(np.float64)
            pos = grp["obs"]["robot0_eef_pos"][:].astype(np.float64)
            quat = grp["obs"]["robot0_eef_quat"][:].astype(np.float64)
            T = act.shape[0]
            lens.append(T)
            if T < 3:
                continue
            dm = compute_left_action_delta_m(pos, quat).astype(np.float64)
            dm_prev = np.concatenate([np.zeros((1, 6), dtype=np.float64), dm[:-1]], axis=0)
            dm_list.append(dm)
            dm_prev_list.append(dm_prev)
            u_list.append(act[:-1, :6])
    DM = np.concatenate(dm_list, axis=0)
    DM_prev = np.concatenate(dm_prev_list, axis=0)
    U = np.concatenate(u_list, axis=0)
    ids = np.repeat(np.arange(len(dm_list)), [len(x) for x in dm_list])
    b1, em_model, _, _ = fit_b1_clean(DM, DM_prev, U, ids)
    R = U - b1.predict_np(DM).astype(np.float64)
    r_norm = np.linalg.norm(R, axis=-1)
    u_norm = np.linalg.norm(U, axis=-1)
    active = u_norm > 0.1
    rel_gap_med = float(np.median(r_norm[active] / (u_norm[active] + 1e-06)))
    big_r50_pct = float(np.mean(r_norm > 0.5) * 100.0)
    stall_push_pct = float(
        np.mean((np.linalg.norm(U[:, :3], axis=-1) > 0.25) & (np.linalg.norm(DM[:, :3], axis=-1) < 0.002))
        * 100.0
    )
    ss_res = np.sum(R**2, axis=0)
    ss_tot = np.sum((U - U.mean(axis=0)) ** 2, axis=0) + 1e-12
    r2_pos = float(np.mean(1.0 - ss_res[:3] / ss_tot[:3]))
    r2_rot = float(np.mean(1.0 - ss_res[3:] / ss_tot[3:]))
    passes_gap = (big_r50_pct >= 14.0 or stall_push_pct >= 5.0 or rel_gap_med >= 0.4) and (
        not em_model.degenerate
    )
    return {
        "env_name": env_name,
        "ctrl_type": ctrl.get("type"),
        "control_delta": ctrl.get("control_delta"),
        "output_max": output_max.tolist(),
        "kp": ctrl.get("kp"),
        "n_total_demos": len(demos),
        "med_len": float(np.median(lens)),
        "r2_pos": round(r2_pos, 3),
        "r2_rot": round(r2_rot, 3),
        "rel_gap_med": round(rel_gap_med, 3),
        "big_r50_pct": round(big_r50_pct, 1),
        "stall_push_pct": round(stall_push_pct, 1),
        "em_sep": round(em_model.sep, 3),
        "passes_gap_gate": bool(passes_gap),
    }


def build_causal_dm_history(dm_traj: np.ndarray, t: int, hist_len: int = 4) -> np.ndarray:
    out = np.zeros((hist_len, 6), dtype=np.float32)
    for i in range(hist_len):
        k = t - hist_len + i
        if 0 <= k < len(dm_traj):
            out[i] = dm_traj[k]
    return out.reshape(-1)


def extract_11d_static_state(pos_t: np.ndarray, quat_t: np.ndarray, grip_qpos_t: np.ndarray) -> np.ndarray:
    p = np.asarray(pos_t, dtype=np.float32).reshape(3)
    r6 = quat_xyzw_to_rot6d_np(np.asarray(quat_t, dtype=np.float64)).reshape(6).astype(np.float32)
    g2 = np.asarray(grip_qpos_t, dtype=np.float32).reshape(2)
    return np.concatenate([p, r6, g2], axis=0)


def slice_action_chunk_with_mask(
    traj_actions_7d: np.ndarray, t0: int, horizon: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    T = len(traj_actions_7d)
    chunk = np.zeros((horizon, 7), dtype=np.float32)
    valid = np.zeros((horizon,), dtype=np.float32)
    end = min(t0 + horizon, T)
    n = max(0, end - t0)
    if n > 0:
        chunk[:n] = traj_actions_7d[t0:end]
        valid[:n] = 1.0
        if n < horizon:
            chunk[n:, 6] = chunk[n - 1, 6]
    return (chunk, valid)


def slice_csdw_weight_chunk(ep_weights_1d: np.ndarray, t0: int, horizon: int = 16) -> np.ndarray:
    T = len(ep_weights_1d)
    w_chunk = np.ones((horizon,), dtype=np.float32)
    end = min(t0 + horizon, T)
    n = max(0, end - t0)
    if n > 0:
        w_chunk[:n] = ep_weights_1d[t0:end]
    return w_chunk


def verify_disjoint_demo_splits(fit_ids: Sequence[str], holdout_ids: Sequence[str]) -> None:
    overlap = set(fit_ids).intersection(set(holdout_ids))
    assert len(overlap) == 0, f"overlapping demos between fit and holdout: {sorted(overlap)[:5]}"


def decode_uint16_bf16_to_fp32_torch(arr_u16: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr_u16)).view(torch.bfloat16).float()


def resolve_stats_path(pack_dir: Path, fit_stats_file: str = "fit_stats_singletask.json") -> Path:
    p = Path(fit_stats_file)
    return p if p.is_absolute() else pack_dir / fit_stats_file


def build_power_law_sample_weights(
    task_to_indices: Dict[str, List[int]], total_len: int, sampling_alpha: float = 0.0
) -> np.ndarray:
    alpha = float(sampling_alpha)
    assert 0.0 <= alpha <= 1.0, f"sampling_alpha must lie in [0.0, 1.0], got {alpha}"
    weights = np.zeros(int(total_len), dtype=np.float64)
    for idxs in task_to_indices.values():
        n_t = max(len(idxs), 1)
        weights[idxs] = float(n_t) ** (alpha - 1.0)
    w_sum = float(weights.sum())
    assert w_sum > 0.0, "Empty task_to_indices produced zero total weight!"
    return weights / w_sum


class _RGBSelection:

    def __init__(self, frames, rows):
        self.frames = frames
        self.rows = rows
        self.dtype = frames.dtype
        self.shape = (len(rows), *frames.shape[1:])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        key = item if isinstance(item, tuple) else (item,)
        return self.frames[(self.rows[key[0]], *key[1:])]


def load_rgb_frames(pack_dir, manifest, fit_only=False):
    directory = Path(pack_dir)
    frames = np.load(directory / "rgb.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(directory / "episode_offsets.npy", mmap_mode="r", allow_pickle=False)
    views = int(manifest["num_views"])
    lengths = manifest["fit_episode_lengths"] + manifest.get("holdout_episode_lengths", [])
    sizes = np.asarray(lengths, dtype=np.int64) - 1
    expected = np.cumsum(np.r_[0, sizes])
    if (
        views not in (2, 3)
        or frames.dtype != np.uint8
        or frames.shape[1:] != (views, 256, 256, 3)
        or offsets.shape != expected.shape
        or not np.issubdtype(offsets.dtype, np.integer)
        or np.any(sizes < 1)
        or offsets[-1] != len(frames)
    ):
        raise ValueError("Invalid RGB memmap or episode offsets")
    limit = len(manifest["fit_episode_lengths"]) if fit_only else len(lengths)
    if manifest.get("shared_rgb"):
        if np.any(offsets < 0) or np.any(np.diff(offsets) < sizes):
            raise ValueError("Bad shared RGB episode offsets")
        rows = np.concatenate([np.arange(i, i + n) for i, n in zip(offsets[:limit], sizes[:limit])])
        frames = _RGBSelection(frames, rows)
    else:
        if not np.array_equal(offsets, expected):
            raise ValueError("RGB episode offsets do not match the manifest")
        frames = frames[: expected[limit]]
    return frames, expected[: limit + 1]


class _WristMemmap:

    def __init__(self, path):
        self.attrs = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        self.array = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.array.ndim != 3 or self.array.dtype != np.uint16:
            raise ValueError("Invalid BF16 wrist feature cache")

    def __getitem__(self, key):
        if key != "deepstack_wrist":
            raise KeyError(key)
        return self.array

    def __enter__(self):
        return self

    def close(self):
        self.array = None

    def __exit__(self, *exc):
        self.close()


def open_wrist_cache(path):
    return _WristMemmap(path) if Path(path).suffix == ".npy" else h5py.File(path, "r")


def _prebuilt_training_inputs():
    return (os.environ.get("CAF_LOCAL_FAST_TRAIN") == "1"
            and os.environ.get("CAF_FRESH_INPUTS") == "1")


def _csdw_trajectory_digest(fit_path, manifest):
    from caf_vla.build_pack import verified_trajectory_sha256

    if _prebuilt_training_inputs():
        return manifest["trajectory_sha256"]
    if (os.environ.get("CAF_LOCAL_FAST_TRAIN") == "1"
            and os.environ.get("CAF_RESUME_PREBUILT") == "1"
            and os.environ.get("CAF_RESUME_INPUTS") == "1"
            and torch.distributed.is_initialized() and torch.distributed.get_rank() != 0):
        return manifest["trajectory_sha256"]
    return verified_trajectory_sha256(fit_path.parent, manifest)


def read_manifest(pack_dir):
    manifest = json.loads((Path(pack_dir) / "manifest.json").read_text(encoding="utf-8"))
    if not _prebuilt_training_inputs() and (
        compute_split_sha256({k: v for k, v in manifest.items() if k != "manifest_sha256"})
        != manifest["manifest_sha256"]
    ):
        raise ValueError("Invalid pack manifest digest")
    if (
        (
            manifest.get("hardware_egl_verified") is False
            or ("hardware_egl_verified" in manifest and manifest.get("hardware_egl_verified") is not True)
        )
        and os.environ.get("CAF_ALLOW_SOFTWARE_EGL", "0") != "1"
    ):
        raise ValueError("Pack was rendered with software EGL and cannot be used for formal training/eval")
    return manifest


class MimicGenStage1Dataset(Dataset):

    def __init__(
        self,
        pack_dir: str,
        target_type: Literal["cmd", "motion"] = "cmd",
        split: Literal["fit", "holdout"] = "fit",
        action_horizon: int = 16,
        use_csdw_weights: bool = False,
        csdw_weights_path: Optional[str] = None,
        fold_keep_indices: Optional[np.ndarray] = None,
        fit_stats_file: str = "fit_stats_singletask.json",
        sampling_alpha: float = 0.0,
        augment_train: bool = False,
        aug_pad_agentview: int = 0,
        aug_pad_wrist: int = 0,
        aug_p_crop: float = 0.0,
        aug_p_color: float = 0.0,
    ) -> None:
        super().__init__()
        self.pack_dir = Path(pack_dir)
        self.target_type = target_type
        self.split = split
        self.action_horizon = int(action_horizon)
        self.use_csdw_weights = bool(use_csdw_weights)
        self.fit_stats_file = str(fit_stats_file)
        self.sampling_alpha = float(sampling_alpha)
        if any((augment_train, aug_pad_agentview, aug_pad_wrist, aug_p_crop, aug_p_color)):
            raise ValueError("Input augmentation is disabled")
        self._rgb = None
        self._rgb_offsets = None
        self.manifest = read_manifest(self.pack_dir)
        assert int(self.manifest["image_size"]) == 256
        assert int(self.manifest["action_horizon"]) == self.action_horizon
        self.robot_by_task: Dict[str, str] = resolve_robot_by_task(self.manifest)
        stats_path = resolve_stats_path(self.pack_dir, self.fit_stats_file)
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        sb = resolve_stats_bundle(stats, expected_manifest_sha256=self.manifest["manifest_sha256"],
                                  prebuilt=_prebuilt_training_inputs())
        self.stats_schema_version: int = int(sb["schema_version"])
        if int(self.manifest.get("action_dim", 7)) == 12:
            b1_diag = stats.get("b1_diagnostics") or {}
            req_robs = set(self.manifest.get("robot_names") or sb.get("robot_names") or ())
            if (
                self.stats_schema_version < 63
                or (not b1_diag)
                or (not req_robs.issubset(set(b1_diag.keys())))
                or (not all(isinstance(d, dict) and d.get("b1_arm_active_only") is True for d in b1_diag.values()))
            ):
                raise ValueError("12D pack requires schema_version>=63 with b1_arm_active_only=True")
        self.state_dim: int = int(sb["state_dim"])
        self.robot_names: Tuple[str, ...] = tuple(sb["robot_names"])
        self.normalizer_sha256: str = str(sb["normalizer_sha256"])
        self.u_norm = sb["u_norm"]
        self.dm_norm = sb["dm_norm"]
        self.state_encoder = sb["state_encoder"]
        self.state_norm = self.state_encoder.legacy_state11_norm
        self.b1 = NominalMapB1.from_dict(stats["b1"])
        self.h5_path = str(self.pack_dir / f"{split}_256.hdf5")
        if split == "fit" and (_prebuilt_training_inputs() or (
            os.environ.get("CAF_RESUME_PREBUILT") == "1"
            and os.environ.get("CAF_RESUME_INPUTS") == "1"
        )):
            self.h5_path = str(prepared_fast_input(self.h5_path))
        self._h5: Optional[h5py.File] = None
        self._h5_pid: Optional[int] = None
        self._lowdim_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None
        self._lowdim_cache_key: Optional[tuple] = None
        self._enable_lowdim_cache: bool = (
            os.environ.get("CAF_SLOW_LOWDIM_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")
        )
        self.ep_keys: List[str] = list(self.manifest[f"{split}_episode_keys"])
        self.ep_tasks: List[str] = list(self.manifest[f"{split}_episode_tasks"])
        self.ep_lengths: List[int] = list(self.manifest[f"{split}_episode_lengths"])
        assert len(self.ep_keys) == len(self.ep_tasks) == len(self.ep_lengths)
        self.langs = self.manifest[f"{split}_episode_langs"]
        self.action_dim = int(self.manifest["action_dim"])
        self.num_views = int(self.manifest["num_views"])
        if len(self.langs) != len(self.ep_keys) or self.action_dim not in (7, 12):
            raise ValueError("Invalid episode metadata")
        allowed_eps = (
            set(range(len(self.ep_keys)))
            if fold_keep_indices is None
            else set((int(i) for i in fold_keep_indices))
        )
        self.ep_offsets: List[Tuple[int, int]] = []
        self.index_map: List[Tuple[int, int]] = []
        self.task_to_indices: Dict[str, List[int]] = {}
        g_idx = 0
        for ep_i, (task, T) in enumerate(zip(self.ep_tasks, self.ep_lengths)):
            n_valid = max(0, T - 1)
            self.ep_offsets.append((g_idx, n_valid))
            if ep_i in allowed_eps:
                for t0 in range(n_valid):
                    ds_idx = len(self.index_map)
                    self.index_map.append((ep_i, t0))
                    self.task_to_indices.setdefault(task, []).append(ds_idx)
            g_idx += n_valid
        self.csdw_weights: Optional[np.ndarray] = None
        if self.use_csdw_weights:
            assert self.target_type == "cmd", "CSDW baseline strictly applies to target_type='cmd'!"
            from caf_vla.baselines import load_csdw_weights

            if self.split != "fit":
                raise ValueError("CSDW is restricted to fit episodes")
            path = csdw_weights_path or self.pack_dir / "csdw_weights_gamma0p37.npz"
            self.csdw_weights = load_csdw_weights(
                path, self.manifest["manifest_sha256"], g_idx,
                trajectory_sha256=_csdw_trajectory_digest(Path(self.h5_path), self.manifest),
            )

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_h5"] = state["_h5_pid"] = state["_rgb"] = state["_rgb_offsets"] = None
        state["_lowdim_cache"] = state["_lowdim_cache_key"] = None
        return state

    def _ensure_open(self) -> h5py.File:
        cur_pid = os.getpid()
        if self._h5 is None or self._h5_pid != cur_pid:
            self._h5 = h5py.File(self.h5_path, "r")
            self._h5_pid = cur_pid
        return self._h5

    def preload_worker_columns(self):
        if self._enable_lowdim_cache:
            with h5py.File(self.h5_path, "r") as handle:
                self._ensure_lowdim_cache(handle)

    def _ensure_lowdim_cache(self, h5: h5py.File) -> Dict[str, Dict[str, np.ndarray]]:
        try:
            vfd = h5.id.get_vfd_handle()
            st = os.fstat(int(vfd)) if isinstance(vfd, int) and vfd >= 0 else os.stat(self.h5_path)
        except (OSError, TypeError, ValueError, AttributeError):
            st = os.stat(self.h5_path)
        cache_key = (
            self.h5_path,
            self.target_type,
            int(self.action_dim),
            str(self.manifest["manifest_sha256"]),
            self.split,
            int(st.st_dev),
            int(st.st_ino),
            int(st.st_size),
            int(st.st_mtime_ns),
        )
        if (
            self._lowdim_cache is not None
            and self._lowdim_cache_key == cache_key
        ):
            return self._lowdim_cache
        fields = ("state_11d", f"actions_{self.target_type}_7d") + (
            ("base_action",) if self.action_dim == 12 else ()
        )
        eps_grp = h5["episodes"]
        used_keys = {self.ep_keys[ep_i] for ep_i, _ in self.index_map}
        built: Dict[str, Dict[str, np.ndarray]] = {}
        for ep_key in sorted(used_keys):
            g_ep = eps_grp[ep_key]
            ep_arrays: Dict[str, np.ndarray] = {}
            for field in fields:
                arr = g_ep[field][:]
                arr.setflags(write=False)
                ep_arrays[field] = arr
            built[ep_key] = ep_arrays
        self._lowdim_cache = built
        self._lowdim_cache_key = cache_key
        return built

    def build_task_balanced_sample_weights(
        self, sampling_alpha: Optional[float] = None
    ) -> torch.DoubleTensor:
        alpha = self.sampling_alpha if sampling_alpha is None else float(sampling_alpha)
        weights = build_power_law_sample_weights(
            self.task_to_indices, len(self.index_map), sampling_alpha=alpha
        )
        return torch.from_numpy(weights)

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> dict:
        h5 = self._ensure_open()
        ep_i, t0 = self.index_map[idx]
        ep_key = self.ep_keys[ep_i]
        task = self.ep_tasks[ep_i]
        robot_name = self.robot_by_task.get(task, "Panda")
        grp = self._ensure_lowdim_cache(h5)[ep_key] if self._enable_lowdim_cache else h5["episodes"][ep_key]
        if self._rgb is None:
            self._rgb, self._rgb_offsets = load_rgb_frames(self.pack_dir, self.manifest)
        offset_index = ep_i + (len(self.manifest["fit_episode_keys"]) if self.split == "holdout" else 0)
        image = self._rgb[int(self._rgb_offsets[offset_index]) + t0]
        state_raw = grp["state_11d"][t0].astype(np.float32)
        state_norm = self.state_encoder.encode_state(state_raw, robot_name)[None, :]
        base_padded = None
        if self.target_type == "cmd":
            raw_traj = grp["actions_cmd_7d"][t0 : t0 + self.action_horizon]
            chunk, valid = slice_action_chunk_with_mask(raw_traj, 0, self.action_horizon)
            chunk[:, :6] = self.u_norm.normalize(chunk[:, :6])
        elif self.target_type == "motion":
            raw_traj = grp["actions_motion_7d"][t0 : t0 + self.action_horizon]
            chunk, valid = slice_action_chunk_with_mask(raw_traj, 0, self.action_horizon)
            if self.action_dim == 12:
                base = grp["base_action"][t0 : t0 + self.action_horizon]
                if base.shape != (int(valid.sum()), 5) or (not np.isfinite(base).all()):
                    raise ValueError(
                        "Base action rows do not match the arm trajectory or contain non-finite values"
                    )
                base_padded = np.pad(base, ((0, self.action_horizon - len(base)), (0, 0)), mode="edge")
                base_drive = base_padded[:, 4] > 0.0
                if np.any(base_drive):
                    chunk = chunk.copy()
                    chunk[base_drive, :6] = 0.0
            chunk[:, :6] = self.dm_norm.normalize(chunk[:, :6])
        else:
            raise ValueError(f"Unknown target_type: {self.target_type}")
        if self.action_dim == 12:
            if base_padded is None:
                base = grp["base_action"][t0 : t0 + self.action_horizon]
                if base.shape != (int(valid.sum()), 5) or (not np.isfinite(base).all()):
                    raise ValueError(
                        "Base action rows do not match the arm trajectory or contain non-finite values"
                    )
                base_padded = np.pad(base, ((0, self.action_horizon - len(base)), (0, 0)), mode="edge")
            chunk = np.column_stack((chunk, base_padded))
        item = {
            "image": image,
            "lang": self.langs[ep_i],
            "action": chunk,
            "action_valid_mask": valid,
            "state": state_norm,
            "ep_idx": ep_i,
            "t0": t0,
            "task": task,
        }
        if self.csdw_weights is not None:
            ep_start, n_valid = self.ep_offsets[ep_i]
            ep_w = self.csdw_weights[ep_start : ep_start + n_valid]
            item["csdw_weight_chunk"] = slice_csdw_weight_chunk(ep_w, t0, self.action_horizon)
        return item


def validate_c1_provenance(num_views, has_holdout, evaluated, reason):
    if evaluated is True:
        return
    if evaluated is False and num_views == 3 and has_holdout is False and reason == "fit_only":
        return
    raise PermissionError("Formal single-pass training and blind evaluation require an evaluated C1")


_WRIST_PROMOTION_CHUNK_BYTES = 64 * 1024**2


def _anchor_identity(handle):
    st = os.fstat(handle.id.get_vfd_handle()) if handle.driver == "sec2" else os.stat(handle.filename)
    return _file_identity(st)


def _file_identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


class FastEpisode(NamedTuple):
    cmd: np.ndarray
    motion: np.ndarray
    state: np.ndarray
    z_star: np.ndarray
    arm_active: np.ndarray


class PreloadedEpisodes(NamedTuple):
    path: Path
    pack_source: Tuple[int, ...]
    source: Tuple[int, ...]
    manifest_sha256: str
    keys: Tuple[str, ...]
    rows: List[FastEpisode]


def _read_fast_episode(g, is_12d, ep_key):
    act7 = g["actions_cmd_7d"][:].astype(np.float32)
    motion = g["actions_motion_7d"][:, :6].astype(np.float32)
    state = g["state_11d"][:].astype(np.float32)
    z_star = g["z_star"][:].astype(np.float32)
    if is_12d:
        if "base_action" not in g:
            raise ValueError(f"12D episode {ep_key} missing required base_action dataset")
        ba = g["base_action"][:]
        if ba.shape != (len(act7), 5) or (not np.isfinite(ba).all()):
            raise ValueError(f"12D episode {ep_key} has invalid base_action shape/values: {ba.shape}")
        arm_active = (ba[:, 4] <= 0.0).astype(np.float32)
    else:
        arm_active = np.ones((len(act7),), dtype=np.float32)
    return FastEpisode(act7, motion, state, z_star, arm_active)


def resident_context(device, *tables):
    if (torch.device(device).type != "cuda" or os.environ.get("CAF_LOCAL_FAST_TRAIN") != "1"
            or os.environ.get("CAF_GPU_SHARED") == "1"):
        return None
    tensors = tuple(t if torch.is_tensor(t) else torch.from_numpy(t) for t in tables)
    size = sum(t.numel() * t.element_size() for t in tensors)
    if size > 8 * 1024**3 or torch.cuda.mem_get_info(device)[0] < size + 24 * 1024**3:
        return None
    try:
        result = tuple(t.to(device=device) for t in tensors)
    except torch.cuda.OutOfMemoryError:
        return None
    print(f"[PERF] phase=context_resident bytes={size}", flush=True)
    return result


def context_rows(tables, indices):
    rows = indices.to(device=tables[0].device, non_blocking=True)
    return tuple(t.index_select(0, rows) for t in tables)


def _gather_wrist_rows(source, rows, *, pinned, cache=None):
    target = torch.empty((len(rows), *source.shape[1:]), dtype=torch.uint16, pin_memory=pinned)
    out = target.numpy()
    previous = None
    for slot in np.argsort(rows):
        row = rows[slot]
        if previous is not None and row == rows[previous]:
            out[slot] = out[previous]
        elif cache is not None:
            cache.read(source, row, out[slot])
        else:
            out[slot] = source[row]
        previous = slot
    return target.view(torch.bfloat16)


def _cache_identity(attrs):
    return {key: attrs[key] for key in (
        "seed", "normalizer_sha256", "manifest_sha256", "slow_ckpt_sha256", "target_type",
        "use_csdw_weights", "smoke_run", "checkpoint_format", "ema_applied", "euler_accum_dtype",
    ) if key in attrs}


class Stage2CachedFastDataset(Dataset):

    def __init__(
        self,
        pack_dir: str,
        anchor_cache_h5: str,
        deepstack_cache_h5: str,
        residual_target_mode: Literal["r_gt", "r_pred", "cmd_pred"],
        feedback_mode: Literal["fresh", "stale"],
        residual_scale: ResidualScaleLike,
        action_horizon: int = 16,
        train_horizon: Optional[int] = None,
        clamp_tail_anchor: bool = False,
        expected_deepstack_idx: Optional[int] = None,
        deterministic_h: Optional[int] = None,
        fit_stats_file: str = "fit_stats_singletask.json",
        sampling_alpha: float = 0.0,
        use_wrist_vis: bool = True,
        visual_readout_mode: str = "live_kv",
        include_robot_id: Optional[bool] = None,
        allow_cross_layer_visual_cache: bool = False,
        k4_empirical_plan_noise: float = 0.0,
        preloaded_episodes: Optional[PreloadedEpisodes] = None,
    ) -> None:
        super().__init__()
        self.pack_dir = Path(pack_dir)
        self.anchor_cache_path = str(anchor_cache_h5)
        self.deepstack_cache_path = str(deepstack_cache_h5)
        self.residual_target_mode = residual_target_mode
        self.feedback_mode = feedback_mode
        self.residual_scale = residual_scale
        self.is_per_robot_scale = isinstance(residual_scale, PerRobotResidualScale6D)
        self.action_horizon = int(action_horizon)
        self.train_horizon = int(train_horizon) if train_horizon is not None else int(action_horizon)
        assert 1 <= self.train_horizon <= self.action_horizon
        self.clamp_tail_anchor = bool(clamp_tail_anchor)
        self.deterministic_h = deterministic_h
        self.fit_stats_file = str(fit_stats_file)
        self.sampling_alpha = float(sampling_alpha)
        self.use_wrist_vis = bool(use_wrist_vis)
        self.visual_readout_mode = str(visual_readout_mode)
        self.allow_cross_layer_visual_cache = bool(allow_cross_layer_visual_cache)
        self.k4_empirical_plan_noise = float(k4_empirical_plan_noise)
        self._k4_aug_rng = np.random.default_rng(20011)
        if self.k4_empirical_plan_noise > 0.0:
            assert (
                self.residual_target_mode == "r_gt"
            ), "k4_empirical_plan_noise > 0 requires residual_target_mode='r_gt' (unsynced target guard)!"
        stats_path = resolve_stats_path(self.pack_dir, self.fit_stats_file)
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.manifest = read_manifest(self.pack_dir)
        sb = resolve_stats_bundle(stats, expected_manifest_sha256=self.manifest["manifest_sha256"],
                                  prebuilt=_prebuilt_training_inputs())
        self.stats_schema_version: int = int(sb["schema_version"])
        if int(self.manifest.get("action_dim", 7)) == 12:
            b1_diag = stats.get("b1_diagnostics") or {}
            req_robs = set(self.manifest.get("robot_names") or sb.get("robot_names") or ())
            if (
                self.stats_schema_version < 63
                or (not b1_diag)
                or (not req_robs.issubset(set(b1_diag.keys())))
                or (not all(isinstance(d, dict) and d.get("b1_arm_active_only") is True for d in b1_diag.values()))
            ):
                raise ValueError("12D pack requires schema_version>=63 with b1_arm_active_only=True")
        self.normalizer_sha256: str = str(sb["normalizer_sha256"])
        self.robot_names: Tuple[str, ...] = tuple(sb["robot_names"])
        self.robot_by_task: Dict[str, str] = resolve_robot_by_task(self.manifest)
        self.include_robot_id: bool = (
            bool(sb.get("include_robot_id", self.stats_schema_version >= 61))
            if include_robot_id is None
            else bool(include_robot_id)
        )
        self.cond_in_dim: int = 39 + (len(self.robot_names) if self.include_robot_id else 0)
        self.b1 = NominalMapB1.from_dict(stats["b1"])
        self.b1_by_task: Dict[str, NominalMapB1] = resolve_b1_by_task(stats, self.manifest)
        self.u_norm = sb["u_norm"]
        self.dm_norm = sb["dm_norm"]
        self.state_encoder = sb["state_encoder"]
        self.grip_norm = self.state_encoder.legacy_grip2_norm
        self.dm_hist_norm = self.dm_norm
        expected_sha = self.manifest["manifest_sha256"]
        expected_target = "cmd" if residual_target_mode == "cmd_pred" else "motion"
        with h5py.File(self.anchor_cache_path, "r") as ha:
            assert (
                bool(ha.attrs.get("complete", False)) is True
            ), "Incomplete/interrupted anchor_cache_h5 detected (missing attrs['complete']=True)!"
            assert (
                str(ha.attrs.get("manifest_sha256", "")) == expected_sha
            ), "Manifest SHA mismatch between pack_dir and anchor_cache_h5!"
            got_target = str(ha.attrs.get("target_type", ""))
            assert (
                got_target == expected_target
            ), f"Target mismatch! residual_target_mode='{residual_target_mode}' requires anchor_cache target_type='{expected_target}', got '{got_target}'!"
            anc_norm_sha = str(ha.attrs.get("normalizer_sha256", ""))
            if self.stats_schema_version >= 61:
                assert (
                    anc_norm_sha == self.normalizer_sha256
                ), f"requires non-empty matching normalizer_sha256 on anchor_cache! got='{anc_norm_sha[:12]}' vs '{self.normalizer_sha256[:12]}'"
            elif anc_norm_sha:
                assert (
                    anc_norm_sha == self.normalizer_sha256
                ), f"Normalizer SHA mismatch! anchor_cache ({anc_norm_sha[:12]}) != {self.fit_stats_file} ({self.normalizer_sha256[:12]})!"
            chunk_shape = ha["pred_norm_chunks"].shape
            text_shape = ha["c_text"].shape
            vis_shape = ha["c_vis"].shape
            self.num_rollouts_k = int(chunk_shape[1])
            self.slow_ckpt_sha256 = str(ha.attrs.get("slow_ckpt_sha256", ""))
            self.anchor_identity = _cache_identity(ha.attrs)
            self.anchor_visual_source = cache_visual_source(ha.attrs)
            self.anchor_visual_prefix_sha256 = str(ha.attrs.get("visual_prefix_sha256", ""))
            for key in ("has_holdout", "c1_evaluated", "c1_passed", "smoke_run"):
                if not isinstance(ha.attrs.get(key), (bool, np.bool_)):
                    raise ValueError(f"Expected boolean anchor attribute {key}")
            self.has_holdout = bool(ha.attrs["has_holdout"])
            if self.has_holdout != bool(self.manifest.get("holdout_episode_keys")):
                raise ValueError("Anchor holdout identity does not match pack")
            self.anchor_c1_reason = str(ha.attrs["c1_reason"])
            self.anchor_c1_evaluated = bool(ha.attrs["c1_evaluated"])
            self.anchor_c1_passed = bool(ha.attrs["c1_passed"])
            self.smoke_run = bool(ha.attrs["smoke_run"])
            if self.anchor_c1_passed and not self.anchor_c1_evaluated:
                raise ValueError("Unevaluated C1 cannot pass")
            self.anchor_oof_2fold = bool(ha.attrs.get("oof_2fold_stitched", False))
            self.anchor_num_inference_timesteps: Optional[int] = (
                int(ha.attrs["num_inference_timesteps"]) if "num_inference_timesteps" in ha.attrs else None
            )
            self.anchor_action_param_dtype: Optional[str] = (
                str(ha.attrs["action_param_dtype"]) if "action_param_dtype" in ha.attrs else None
            )
            self.anchor_allow_tf32: Optional[bool] = (
                bool(ha.attrs["allow_tf32"]) if "allow_tf32" in ha.attrs else None
            )
        with open_wrist_cache(self.deepstack_cache_path) as hd:
            assert (
                bool(hd.attrs.get("complete", False)) is True
            ), "Incomplete/interrupted deepstack_cache_h5 detected (missing attrs['complete']=True)!"
            assert (
                str(hd.attrs.get("manifest_sha256", "")) == expected_sha
            ), "Manifest SHA mismatch between pack_dir and deepstack_cache_h5!"
            self.deepstack_idx = int(hd.attrs.get("deepstack_idx", 0))
            self.visual_tap = str(hd.attrs.get("visual_tap", "deepstack"))
            self.token_layout = str(hd.attrs.get("token_layout", "merged_grid"))
            self.wrist_identity = _cache_identity(hd.attrs)
            self.visual_source_v1 = cache_visual_source(hd.attrs)
            self.deepstack_visual_sha256 = str(hd.attrs.get("deepstack_visual_sha256", ""))
            self.wrist_allow_tf32: Optional[bool] = (
                bool(hd.attrs["allow_tf32"]) if "allow_tf32" in hd.attrs else None
            )
            if self.anchor_allow_tf32 is not False or self.wrist_allow_tf32 is not False:
                raise ValueError("Feature caches require strict FP32 settings")
            if expected_deepstack_idx is not None:
                assert self.deepstack_idx == int(
                    expected_deepstack_idx
                ), f"DeepStack layer mismatch! Cache has deepstack_idx={self.deepstack_idx}, expected {expected_deepstack_idx}!"
            if self.stats_schema_version >= 61 or self.anchor_visual_source or self.visual_source_v1 or (
                self.anchor_visual_prefix_sha256 and self.deepstack_visual_sha256
            ):
                if not ((self.anchor_visual_source or self.anchor_visual_prefix_sha256)
                        and (self.visual_source_v1 or self.deepstack_visual_sha256)):
                    raise ValueError("Missing visual cache identity")
                if self.allow_cross_layer_visual_cache or self.anchor_visual_source or self.visual_source_v1:
                    if not self.slow_ckpt_sha256 or hd.attrs.get("slow_ckpt_sha256") != self.slow_ckpt_sha256:
                        raise ValueError("Cross-layer visual cache slow_ckpt_sha256 mismatch")
                if not self.allow_cross_layer_visual_cache and not same_visual(
                    self.anchor_visual_source, self.anchor_visual_prefix_sha256,
                    self.visual_source_v1, self.deepstack_visual_sha256,
                ):
                    raise ValueError("Visual prefix mismatch between anchor and wrist caches")
            self._expected_ds_shape = tuple(hd["deepstack_wrist"].shape)
        self.ep_keys: List[str] = list(self.manifest["fit_episode_keys"])
        self.ep_tasks: List[str] = list(self.manifest["fit_episode_tasks"])
        self.ep_lengths: List[int] = list(self.manifest["fit_episode_lengths"])
        self.ep_u_cmd: List[np.ndarray] = []
        self.ep_g_demo: List[np.ndarray] = []
        self.ep_dm_mot: List[np.ndarray] = []
        self.ep_state_11d: List[np.ndarray] = []
        self.ep_z_star: List[np.ndarray] = []
        self.ep_arm_active: List[np.ndarray] = []
        is_12d = int(self.manifest.get("action_dim", 7)) == 12
        if preloaded_episodes is not None:
            if (
                preloaded_episodes.source != _file_identity(preloaded_episodes.path.stat())
                or (preloaded_episodes.path != self.pack_dir / "fit_256.hdf5"
                    and preloaded_episodes.pack_source != _file_identity((self.pack_dir / "fit_256.hdf5").stat()))
                or preloaded_episodes.manifest_sha256 != self.manifest["manifest_sha256"]
                or preloaded_episodes.keys != tuple(self.ep_keys)
                or len(preloaded_episodes.rows) != len(self.ep_keys)
            ):
                raise ValueError("Preloaded episodes do not match the fit pack")
            rows = preloaded_episodes.rows
        else:
            with h5py.File(prepared_fast_input(self.pack_dir / "fit_256.hdf5"), "r") as hp:
                rows = [_read_fast_episode(hp["episodes"][key], is_12d, key) for key in self.ep_keys]
        for ep in rows:
            self.ep_u_cmd.append(ep.cmd[:, :6])
            self.ep_g_demo.append(ep.cmd[:, 6])
            self.ep_dm_mot.append(ep.motion)
            self.ep_state_11d.append(ep.state)
            self.ep_z_star.append(ep.z_star)
            self.ep_arm_active.append(ep.arm_active)
        del rows
        self.anchors: List[Tuple[int, int, int, int]] = []
        self.task_to_indices: Dict[str, List[int]] = {}
        ep_start_g = 0
        for ep_i, (task, T) in enumerate(zip(self.ep_tasks, self.ep_lengths)):
            n_valid = max(0, T - 1)
            for t0 in range(n_valid):
                a_idx = len(self.anchors)
                self.anchors.append((ep_i, t0, n_valid, ep_start_g))
                self.task_to_indices.setdefault(task, []).append(a_idx)
            ep_start_g += n_valid
        n_anchors = len(self.anchors)
        assert chunk_shape == (
            n_anchors,
            self.num_rollouts_k,
            self.action_horizon,
            7,
        ), f"Anchor chunk shape mismatch: {chunk_shape} vs {(n_anchors, self.num_rollouts_k, self.action_horizon, 7)}"
        assert text_shape[0] == n_anchors and vis_shape == text_shape
        assert (
            self._expected_ds_shape[0] == n_anchors
        ), f"DeepStack cache row mismatch: {self._expected_ds_shape[0]} vs {n_anchors} anchors!"
        self.num_vis_tokens = int(self._expected_ds_shape[1])
        self.vis_dim = int(self._expected_ds_shape[2])
        self._h5_anc: Optional[h5py.File] = None
        self._h5_ds: Optional[h5py.File] = None
        self._ram_loaded: bool = False
        self._ram_chunks: Optional[np.ndarray] = None
        self._ram_ct: Optional[np.ndarray] = None
        self._ram_cv: Optional[np.ndarray] = None
        self._ram_ds_u16_t: Optional[torch.Tensor] = None
        self._mapped_wrist = None
        self._flat_u_cmd: Optional[np.ndarray] = None
        self._flat_g_demo: Optional[np.ndarray] = None
        self._flat_b1_dm_gt: Optional[np.ndarray] = None
        self._flat_grip_n: Optional[np.ndarray] = None
        self._flat_dm_hist_n: Optional[np.ndarray] = None
        self._flat_rot6d: Optional[np.ndarray] = None
        self._flat_robot_oh: Optional[np.ndarray] = None
        self._flat_z_star: Optional[np.ndarray] = None
        self._flat_arm_active: Optional[np.ndarray] = None
        self._anc_t0: Optional[np.ndarray] = None
        self._anc_n_valid: Optional[np.ndarray] = None
        self._anc_ep_start: Optional[np.ndarray] = None
        self._anc_task_id: Optional[np.ndarray] = None
        self._anc_robot_id: Optional[np.ndarray] = None
        self._b1_A_by_tid: Optional[np.ndarray] = None
        self._b1_b_by_tid: Optional[np.ndarray] = None

    def preload_caches_to_ram(
        self, shared_ds_u16_t: Optional[torch.Tensor] = None, *,
        preloaded_plan_chunks: Optional[Tuple[Tuple[int, ...], np.ndarray]] = None,
        zero_vlm_ctx: bool = False,
    ) -> None:
        if self._ram_loaded:
            return
        with h5py.File(self.anchor_cache_path, "r") as ha:
            plans = ha["pred_norm_chunks"]
            if preloaded_plan_chunks is None:
                chunks = plans[:]
            else:
                source, chunks = preloaded_plan_chunks
                if source != _anchor_identity(ha) or chunks.shape != plans.shape or chunks.dtype != plans.dtype:
                    raise ValueError("Preloaded plan chunks do not match the anchor cache")
            self._ram_chunks = chunks
            if zero_vlm_ctx:
                self._ram_ct = self._ram_cv = np.broadcast_to(np.float32(0), ha["c_text"].shape)
            else:
                self._ram_ct = ha["c_text"][:]
                self._ram_cv = ha["c_vis"][:]
        if not self.use_wrist_vis and shared_ds_u16_t is None:
            self._ram_ds_u16_t = None
        elif shared_ds_u16_t is not None:
            if not (
                isinstance(shared_ds_u16_t, tuple)
                and len(shared_ds_u16_t) == 2
                and isinstance(shared_ds_u16_t[1], dict)
            ):
                raise RuntimeError(
                    "shared_ds_u16_t MUST be a provenance-bound (tensor, meta_dict) bundle from verified deepstack_cache_h5!"
                )
            ds_tensor, ds_meta = shared_ds_u16_t
            if not isinstance(ds_tensor, torch.Tensor) or tuple(ds_tensor.shape) != self._expected_ds_shape:
                raise RuntimeError(
                    f"shared_ds_u16_t shape {(tuple(ds_tensor.shape) if isinstance(ds_tensor, torch.Tensor) else type(ds_tensor))} != cache shape {self._expected_ds_shape}!"
                )
            if (
                ds_meta.get("complete") is not True
                or str(ds_meta.get("manifest_sha256", "")) != str(self.manifest["manifest_sha256"])
                or not same_visual(
                    ds_meta.get("visual_source_v1"), ds_meta.get("deepstack_visual_sha256", ""),
                    self.visual_source_v1, self.deepstack_visual_sha256,
                )
                or (int(ds_meta.get("deepstack_idx", -999)) != int(self.deepstack_idx))
                or (ds_meta.get("allow_tf32") != self.wrist_allow_tf32)
            ):
                raise RuntimeError(
                    f"Shared RAM wrist cache provenance mismatch! bundle={ds_meta} vs dataset=(manifest={self.manifest['manifest_sha256'][:12]}, vis={self.deepstack_visual_sha256[:12]}, idx={self.deepstack_idx}, allow_tf32={self.wrist_allow_tf32})"
                )
            self._ram_ds_u16_t = ds_tensor
        elif Path(self.deepstack_cache_path).suffix == ".npy":
            ds_bytes = int(np.prod(self._expected_ds_shape)) * 2
            wrist_input = self.deepstack_cache_path
            if ds_bytes <= 40 << 30 or not (
                os.environ.get("CAF_PREPARED_WRIST") or os.environ.get("CAF_WRIST_BACKING")
            ):
                wrist_input = prepared_fast_input(wrist_input)
            within_cg = True
            for cg_p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
                if os.path.exists(cg_p):
                    raw_lim = Path(cg_p).read_text(encoding="utf-8").strip()
                    if raw_lim.isdigit():
                        lim_bytes = int(raw_lim)
                        if 0 < lim_bytes < 1 << 60 and ds_bytes > int(0.85 * lim_bytes):
                            within_cg = False
                    break
            if ds_bytes <= 12 * (1 << 30) and within_cg:
                arr = np.load(wrist_input, mmap_mode="c", allow_pickle=False)
                self._ram_ds_u16_t = torch.from_numpy(np.ascontiguousarray(arr))
                self._mapped_wrist = None
            else:
                from caf_vla.local_features import mapped_wrist
                self._mapped_wrist, self._wrist_rows = mapped_wrist(wrist_input)
        else:
            ds_bytes = int(np.prod(self._expected_ds_shape)) * 2
            for cg_p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
                if os.path.exists(cg_p):
                    raw_lim = Path(cg_p).read_text(encoding="utf-8").strip()
                    if raw_lim.isdigit():
                        lim_bytes = int(raw_lim)
                        if 0 < lim_bytes < 1 << 60 and ds_bytes > int(0.85 * lim_bytes):
                            raise MemoryError(
                                f"Refusing --preload_ram: deepstack cache ({ds_bytes / 1000000000.0:.1f} GB) exceeds 85% of container cgroup limit ({lim_bytes / 1000000000.0:.1f} GB)! Use streaming HDF5 (preload_ram=False)."
                            )
                    break
            with open_wrist_cache(self.deepstack_cache_path) as hd:
                arr = hd["deepstack_wrist"][:]
                self._ram_ds_u16_t = torch.from_numpy(np.ascontiguousarray(arr))
        u_list, g_demo_list, b1_gt_list, grip_list, hist_list, r6_list, rob_oh_list, z_list = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for ep_i in range(len(self.ep_u_cmd)):
            u_ep = self.ep_u_cmd[ep_i]
            gd_ep = self.ep_g_demo[ep_i]
            dm_ep = self.ep_dm_mot[ep_i]
            st_ep = self.ep_state_11d[ep_i]
            z_ep = self.ep_z_star[ep_i]
            n = max(0, int(self.ep_lengths[ep_i]) - 1)
            assert (
                len(u_ep) == len(gd_ep) == len(dm_ep) == len(st_ep) == len(z_ep) == n
            ), f"episode {ep_i} length mismatch: expected {n}, got u={len(u_ep)}, g={len(gd_ep)}, dm={len(dm_ep)}, st={len(st_ep)}, z={len(z_ep)}"
            task = self.ep_tasks[ep_i]
            rname = self.robot_by_task.get(task, "Panda")
            u_list.append(u_ep)
            g_demo_list.append(gd_ep)
            ep_b1 = self.b1_by_task.get(task, self.b1)
            b1_gt_list.append(ep_b1.predict_np(dm_ep))
            grip_list.append(self.state_encoder.normalize_grip(st_ep[:, 9:11], rname))
            r6_list.append(st_ep[:, 3:9])
            rob_oh = encode_robot_onehot(rname, robot_names=self.robot_names)
            rob_oh_list.append(np.broadcast_to(rob_oh[None, :], (n, len(self.robot_names))).copy())
            z_list.append(z_ep)
            dm_norm_pad = np.concatenate(
                [
                    self.dm_hist_norm.normalize(np.zeros((4, 6), dtype=np.float32)),
                    self.dm_hist_norm.normalize(dm_ep),
                ],
                axis=0,
            )
            hist_ep = np.concatenate([dm_norm_pad[i : i + n] for i in range(4)], axis=1).astype(np.float32)
            hist_list.append(hist_ep)
        self._flat_u_cmd = np.concatenate(u_list, axis=0)
        self._flat_g_demo = np.concatenate(g_demo_list, axis=0)
        self._flat_b1_dm_gt = np.concatenate(b1_gt_list, axis=0)
        self._flat_grip_n = np.concatenate(grip_list, axis=0)
        self._flat_dm_hist_n = np.concatenate(hist_list, axis=0)
        self._flat_rot6d = np.concatenate(r6_list, axis=0)
        self._flat_robot_oh = np.concatenate(rob_oh_list, axis=0)
        self._flat_z_star = np.concatenate(z_list, axis=0)
        self._flat_arm_active = np.concatenate(self.ep_arm_active, axis=0).astype(np.float32)
        anc_np = np.asarray(self.anchors, dtype=np.int64)
        self._anc_t0 = anc_np[:, 1]
        self._anc_n_valid = anc_np[:, 2]
        self._anc_ep_start = anc_np[:, 3]
        uniq_tasks = list(self.manifest["tasks"])
        t2id = {t: i for i, t in enumerate(uniq_tasks)}
        self._b1_A_by_tid = np.stack([self.b1_by_task.get(t, self.b1).A for t in uniq_tasks], axis=0).astype(
            np.float64
        )
        self._b1_b_by_tid = np.stack([self.b1_by_task.get(t, self.b1).b for t in uniq_tasks], axis=0).astype(
            np.float64
        )
        self._anc_task_id = np.asarray(
            [t2id[self.ep_tasks[int(ep_i)]] for ep_i in anc_np[:, 0]], dtype=np.int64
        )
        self._anc_robot_id = np.asarray(
            [
                resolve_robot_id(self.robot_by_task.get(self.ep_tasks[int(ep_i)], "Panda"), self.robot_names)
                for ep_i in anc_np[:, 0]
            ],
            dtype=np.int64,
        )
        self._ram_loaded = True
        ds_msg = (
            f"{tuple(self._ram_ds_u16_t.shape)} ({self._ram_ds_u16_t.numel() * self._ram_ds_u16_t.element_size() / 1000000000.0:.1f} GB)"
            if self._ram_ds_u16_t is not None
            else "SKIPPED (use_wrist_vis=False)"
        )
        if self._mapped_wrist is not None:
            ds_msg = f"{self._mapped_wrist.shape} (memory mapped)"
        print(
            f"[Stage-2 RAM] Vectorized preload ready: chunks={self._ram_chunks.shape}, deepstack={ds_msg}",
            flush=True,
        )

    def promote_wrist_cache_to_cuda(self, device: torch.device) -> int:
        mapped = self._mapped_wrist
        ram = self._ram_ds_u16_t
        if mapped is not None:
            cache_bytes = mapped.nbytes
        elif ram is not None and ram.device.type == "cpu":
            cache_bytes = ram.numel() * ram.element_size()
        else:
            return 0
        shared = os.environ.get("CAF_GPU_SHARED") == "1"
        if cache_bytes > (24 if shared else 40) * 1024**3:
            return 0
        free_vram, total_vram = torch.cuda.mem_get_info(device)
        if shared and (total_vram < 70 * 1024**3 or 2 * cache_bytes + (24 << 30) > free_vram):
            return 0
        if free_vram < cache_bytes + (36 if shared else 16) * 1024**3:
            return 0
        try:
            if mapped is not None:
                promoted = torch.empty(mapped.shape, dtype=torch.uint16, device=device)
                rows_per_chunk = max(1, _WRIST_PROMOTION_CHUNK_BYTES // mapped[0:1].nbytes)
                for start in range(0, len(mapped), rows_per_chunk):
                    stop = min(start + rows_per_chunk, len(mapped))
                    chunk = np.array(mapped[start:stop], copy=True, order="C")
                    promoted[start:stop].copy_(torch.from_numpy(chunk))
            else:
                promoted = ram.to(device=device)
        except torch.cuda.OutOfMemoryError:
            print("[Stage-2 VRAM] Wrist cache promotion ran out of VRAM, keeping host cache", flush=True)
            return 0
        self._ram_ds_u16_t = promoted
        self._mapped_wrist = None
        return cache_bytes

    def get_batch_from_ram(
        self,
        anchor_indices: np.ndarray,
        device: str,
        rng: Optional[np.random.Generator] = None,
        *,
        include_bt: bool = True,
        pin_mapped_wrist: bool = False,
        host_steps: bool = False,
        defer_context: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        assert self._ram_loaded and self._ram_chunks is not None
        assert self._ram_ct is not None and self._ram_cv is not None
        assert self._anc_t0 is not None and self._anc_n_valid is not None and (self._anc_ep_start is not None)
        assert self._anc_robot_id is not None and self._flat_robot_oh is not None
        assert (
            self._flat_u_cmd is not None
            and self._flat_g_demo is not None
            and (self._flat_b1_dm_gt is not None)
        )
        assert (
            self._flat_grip_n is not None
            and self._flat_dm_hist_n is not None
            and (self._flat_rot6d is not None)
            and (self._flat_z_star is not None)
        )
        idx = np.asarray(anchor_indices, dtype=np.int64)
        B = len(idx)
        t0 = self._anc_t0[idx]
        n_valid = self._anc_n_valid[idx]
        ep_start = self._anc_ep_start[idx]
        rids = self._anc_robot_id[idx]
        if self.clamp_tail_anchor:
            eff_H = np.minimum(self.train_horizon, n_valid)
        else:
            eff_H = np.minimum(self.train_horizon, n_valid - t0)
        assert np.all(eff_H >= 1), f"Invalid eff_H < 1 detected in RAM batch: min={int(eff_H.min())}"
        if self.deterministic_h is not None:
            h = np.minimum(int(self.deterministic_h), eff_H - 1).astype(np.int64)
            k_sel = np.zeros(B, dtype=np.int64)
        elif rng is not None:
            u_h = rng.random(B)
            h = np.floor(u_h * eff_H).astype(np.int64)
            k_sel = rng.integers(0, self.num_rollouts_k, size=B, dtype=np.int64)
        else:
            u_h = torch.rand(B).numpy()
            h = np.floor(u_h * eff_H).astype(np.int64)
            k_sel = torch.randint(0, self.num_rollouts_k, (B,)).numpy().astype(np.int64)
        t0_eff = np.minimum(t0, n_valid - 1 - h) if self.clamp_tail_anchor else t0
        g_t0 = ep_start + t0_eff
        g_t = g_t0 + h
        g_obs = g_t0 if self.feedback_mode == "stale" else g_t
        plan_chunk = np.asarray(self._ram_chunks[g_t0, k_sel, :, :], dtype=np.float32)
        if self.k4_empirical_plan_noise > 0.0 and self.num_rollouts_k >= 3 and (self.deterministic_h is None):
            r_emp = self._k4_aug_rng
            o1 = r_emp.integers(1, self.num_rollouts_k, size=B, dtype=np.int64)
            o2 = r_emp.integers(1, self.num_rollouts_k - 1, size=B, dtype=np.int64)
            o2 = o2 + (o2 >= o1).astype(np.int64)
            k2 = (k_sel + o1) % self.num_rollouts_k
            k3 = (k_sel + o2) % self.num_rollouts_k
            p2 = np.asarray(self._ram_chunks[g_t0, k2, :, :], dtype=np.float32)
            p3 = np.asarray(self._ram_chunks[g_t0, k3, :, :], dtype=np.float32)
            g_sel = plan_chunk[:, : self.train_horizon, 6] >= 0.0
            g_p2 = p2[:, : self.train_horizon, 6] >= 0.0
            g_p3 = p3[:, : self.train_horizon, 6] >= 0.0
            g_agree = np.all((g_sel == g_p2) & (g_p2 == g_p3), axis=1)
            delta_k = np.clip(p2[:, :, :6] - p3[:, :, :6], -0.5, 0.5)
            lam_k = np.clip(
                r_emp.normal(0.0, self.k4_empirical_plan_noise, size=(B, 1, 1)), -1.0, 1.0
            ).astype(np.float32)
            plan_chunk[:, :, :6] = plan_chunk[:, :, :6] + lam_k * delta_k * g_agree[:, None, None].astype(
                np.float32
            )
        pred_norm_h = plan_chunk[np.arange(B), h]
        u_demo_t = self._flat_u_cmd[g_t]
        g_demo_t = self._flat_g_demo[g_t].astype(np.float32)
        g_valid_t = np.isfinite(g_demo_t).astype(np.float32)
        if self.residual_target_mode == "cmd_pred":
            b_t = self.u_norm.unnormalize(pred_norm_h[:, :6])
            r_raw = u_demo_t - b_t
        else:
            if include_bt or self.residual_target_mode == "r_pred":
                dm_slow_h = self.dm_norm.unnormalize(pred_norm_h[:, :6])
                assert (
                    self._anc_task_id is not None
                    and self._b1_A_by_tid is not None
                    and (self._b1_b_by_tid is not None)
                )
                tids = self._anc_task_id[idx]
                A_b = self._b1_A_by_tid[tids]
                b_b = self._b1_b_by_tid[tids]
                b_t = (np.einsum("bj,bij->bi", dm_slow_h.astype(np.float64), A_b) + b_b).astype(np.float32)
            if self.residual_target_mode == "r_gt":
                r_raw = u_demo_t - self._flat_b1_dm_gt[g_t]
            elif self.residual_target_mode == "r_pred":
                r_raw = u_demo_t - b_t
            else:
                raise ValueError(f"Unsupported residual_target_mode: {self.residual_target_mode}")
        cond_parts = [
            pred_norm_h[:, :6],
            pred_norm_h[:, 6:7],
            self._flat_grip_n[g_obs],
            self._flat_dm_hist_n[g_obs],
            self._flat_rot6d[g_obs],
        ]
        if self.include_robot_id:
            cond_parts.append(self._flat_robot_oh[g_obs])
        cond_arr = np.concatenate(cond_parts, axis=1).astype(np.float32, copy=False)
        if self.is_per_robot_scale:
            assert isinstance(self.residual_scale, PerRobotResidualScale6D)
            r_tar_arr = self.residual_scale.normalize_for_robot(r_raw, rids)
        else:
            r_tar_arr = self.residual_scale.normalize(r_raw)
        z_arr = self._flat_z_star[g_t]
        vis_t: Optional[torch.Tensor] = None
        vis_anc_t: Optional[torch.Tensor] = None
        mapped_pair = None
        if self.use_wrist_vis:
            assert self._ram_ds_u16_t is not None or self._mapped_wrist is not None

            def _fetch_ds(g_indices: np.ndarray) -> torch.Tensor:
                if self._mapped_wrist is not None:
                    view = _gather_wrist_rows(
                        self._mapped_wrist, g_indices, pinned=pin_mapped_wrist, cache=getattr(self, "_wrist_rows", None)
                    )
                    return view if pin_mapped_wrist else view.to(device=device, dtype=torch.float32, non_blocking=True)
                idx_t = torch.from_numpy(g_indices).to(device=self._ram_ds_u16_t.device, non_blocking=True)
                source = self._ram_ds_u16_t
                if source.dtype == torch.uint16:
                    sel = torch.index_select(source.view(torch.bfloat16), 0, idx_t)
                    return sel.to(device=device, non_blocking=True).float()
                return torch.index_select(source, 0, idx_t).to(device=device, dtype=torch.float32, non_blocking=True)

            if self.visual_readout_mode == "live_kv":
                vis_t = _fetch_ds(g_obs)
            elif self.visual_readout_mode == "anchor_kv":
                vis_anc_t = _fetch_ds(g_t0)
            elif self.feedback_mode == "stale":
                vis_t = vis_anc_t = _fetch_ds(g_obs)
            else:
                pair = _fetch_ds(np.concatenate((g_obs, g_t0)))
                vis_t, vis_anc_t = pair[:B], pair[B:]
                if pin_mapped_wrist and self._mapped_wrist is not None:
                    mapped_pair = pair
        step_h_t = torch.from_numpy(h).to(device="cpu" if host_steps else device, non_blocking=True)
        obs_step_h_t = torch.zeros_like(step_h_t) if self.feedback_mode == "stale" else step_h_t
        out_batch: Dict[str, Optional[torch.Tensor]] = {
            "vis_tokens": vis_t,
            "vis_anchor_tokens": vis_anc_t,
            "cond_39d": torch.from_numpy(cond_arr).to(device=device, non_blocking=True),
            "plan_chunk_norm": torch.from_numpy(np.ascontiguousarray(plan_chunk)).to(
                device=device, non_blocking=True
            ),
            "step_h": step_h_t,
            "obs_step_h": obs_step_h_t,
            "robot_idx": torch.from_numpy(rids).to(device=device, non_blocking=True),
            "r_target_std": torch.from_numpy(r_tar_arr).to(device=device, non_blocking=True),
            "z_star": torch.from_numpy(z_arr).to(device=device, non_blocking=True),
            "g_demo": torch.from_numpy(g_demo_t).to(device=device, non_blocking=True),
            "g_valid": torch.from_numpy(g_valid_t).to(device=device, non_blocking=True),
            "w_valid": torch.from_numpy(self._flat_arm_active[g_t]).to(device=device, non_blocking=True),
        }
        if defer_context:
            out_batch["_context_rows"] = torch.from_numpy(g_t0)
        else:
            out_batch["c_text"] = torch.from_numpy(np.ascontiguousarray(self._ram_ct[g_t0])).to(
                device=device, non_blocking=True
            )
            out_batch["c_vis"] = torch.from_numpy(np.ascontiguousarray(self._ram_cv[g_t0])).to(
                device=device, non_blocking=True
            )
        if mapped_pair is not None:
            out_batch["_wrist_pair"] = mapped_pair
        if include_bt:
            out_batch["b_t"] = torch.from_numpy(b_t).to(device=device, non_blocking=True)
        return out_batch

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        for k in (
            "_mapped_wrist",
            "_wrist_rows",
            "_h5_anc",
            "_h5_ds",
            "_ram_chunks",
            "_ram_ct",
            "_ram_cv",
            "_ram_ds_u16_t",
            "_flat_u_cmd",
            "_flat_g_demo",
            "_flat_b1_dm_gt",
            "_flat_grip_n",
            "_flat_dm_hist_n",
            "_flat_rot6d",
            "_flat_robot_oh",
            "_flat_z_star",
            "_flat_arm_active",
            "_anc_t0",
            "_anc_n_valid",
            "_anc_ep_start",
            "_anc_task_id",
            "_anc_robot_id",
            "_b1_A_by_tid",
            "_b1_b_by_tid",
        ):
            state[k] = None
        state["_ram_loaded"] = False
        return state

    def _open_caches(self) -> Tuple[h5py.File, h5py.File]:
        if self._h5_anc is None:
            self._h5_anc = h5py.File(self.anchor_cache_path, "r")
            self._h5_ds = open_wrist_cache(self.deepstack_cache_path)
        return (self._h5_anc, self._h5_ds)

    def build_task_balanced_sample_weights(
        self, sampling_alpha: Optional[float] = None
    ) -> torch.DoubleTensor:
        alpha = self.sampling_alpha if sampling_alpha is None else float(sampling_alpha)
        weights = build_power_law_sample_weights(
            self.task_to_indices, len(self.anchors), sampling_alpha=alpha
        )
        return torch.from_numpy(weights)

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, idx: int) -> dict:
        if self.k4_empirical_plan_noise > 0.0:
            raise NotImplementedError(
                "k4_empirical_plan_noise > 0 requires --preload_ram (non-RAM __getitem__ unsupported)!"
            )
        h5_a, h5_d = self._open_caches()
        ep_i, t0, n_valid, ep_start_g = self.anchors[idx]
        task = self.ep_tasks[ep_i]
        robot_name = self.robot_by_task.get(task, "Panda")
        robot_id = resolve_robot_id(robot_name, self.robot_names)
        if self.clamp_tail_anchor:
            eff_H = min(self.train_horizon, n_valid)
        else:
            eff_H = min(self.train_horizon, n_valid - t0)
        if self.deterministic_h is not None:
            h = min(int(self.deterministic_h), eff_H - 1)
            k_sel = 0
        else:
            h = int(torch.randint(0, eff_H, (1,), generator=getattr(self, "sample_generator", None)).item())
            k_sel = int(
                torch.randint(
                    0, self.num_rollouts_k, (1,), generator=getattr(self, "sample_generator", None)
                ).item()
            )
        t0_eff = min(t0, n_valid - 1 - h) if self.clamp_tail_anchor else t0
        g_t0 = ep_start_g + t0_eff
        t = t0_eff + h
        obs_idx = t0_eff if self.feedback_mode == "stale" else t
        g_obs = ep_start_g + obs_idx
        plan_chunk = h5_a["pred_norm_chunks"][g_t0, k_sel, :, :].astype(np.float32)
        pred_norm_h = plan_chunk[h]
        c_text = h5_a["c_text"][g_t0].astype(np.float32)
        c_vis = h5_a["c_vis"][g_t0].astype(np.float32)

        def _read_ds_row(g_row: int) -> torch.Tensor:
            raw = h5_d["deepstack_wrist"][g_row]
            if raw.dtype == np.uint16:
                return decode_uint16_bf16_to_fp32_torch(raw.copy())
            return torch.from_numpy(raw.astype(np.float32))

        if not self.use_wrist_vis:
            vis_tokens = torch.empty((0,), dtype=torch.float32)
            vis_anchor_tokens = vis_tokens
        elif self.visual_readout_mode == "live_kv":
            vis_tokens = _read_ds_row(g_obs)
            vis_anchor_tokens = torch.empty((0,), dtype=torch.float32)
        elif self.visual_readout_mode == "anchor_kv":
            vis_anchor_tokens = _read_ds_row(g_t0)
            vis_tokens = torch.empty((0,), dtype=torch.float32)
        else:
            vis_tokens = _read_ds_row(g_obs)
            vis_anchor_tokens = vis_tokens if g_obs == g_t0 else _read_ds_row(g_t0)
        u_demo_t = self.ep_u_cmd[ep_i][t]
        if self.residual_target_mode == "cmd_pred":
            b_t = self.u_norm.unnormalize(pred_norm_h[:6])
            plan_step_6d = pred_norm_h[:6]
            r_tar_raw = u_demo_t - b_t
        else:
            dm_slow_h = self.dm_norm.unnormalize(pred_norm_h[:6])
            plan_step_6d = pred_norm_h[:6]
            ep_b1 = self.b1_by_task.get(task, self.b1)
            b_t = ep_b1.predict_np(dm_slow_h)
            if self.residual_target_mode == "r_gt":
                dm_gt_t = self.ep_dm_mot[ep_i][t]
                r_tar_raw = u_demo_t - ep_b1.predict_np(dm_gt_t)
            elif self.residual_target_mode == "r_pred":
                r_tar_raw = u_demo_t - b_t
            else:
                raise ValueError(f"Unsupported residual_target_mode: {self.residual_target_mode}")
        g_hat_h = np.array([pred_norm_h[6]], dtype=np.float32)
        state_11d_obs = self.ep_state_11d[ep_i][obs_idx]
        rot6d_obs = state_11d_obs[3:9]
        grip_qpos_obs = self.state_encoder.normalize_grip(state_11d_obs[9:11], robot_name)
        dm_hist_raw = build_causal_dm_history(self.ep_dm_mot[ep_i], obs_idx, hist_len=4).reshape(4, 6)
        dm_hist_norm = self.dm_hist_norm.normalize(dm_hist_raw).reshape(24)
        cond_parts = [plan_step_6d, g_hat_h, grip_qpos_obs, dm_hist_norm, rot6d_obs]
        if self.include_robot_id:
            cond_parts.append(encode_robot_onehot(robot_name, robot_names=self.robot_names))
        cond_vec = np.concatenate(cond_parts, axis=0).astype(np.float32)
        assert cond_vec.shape == (self.cond_in_dim,)
        if self.is_per_robot_scale:
            assert isinstance(self.residual_scale, PerRobotResidualScale6D)
            r_tar_std = self.residual_scale.normalize_for_robot(r_tar_raw, robot_id)
        else:
            r_tar_std = self.residual_scale.normalize(r_tar_raw)
        z_star = float(self.ep_z_star[ep_i][t])
        g_demo_t = float(self.ep_g_demo[ep_i][t])
        g_valid_t = 1.0 if np.isfinite(g_demo_t) else 0.0
        return {
            "vis_tokens": vis_tokens,
            "vis_anchor_tokens": vis_anchor_tokens,
            "c_text": torch.from_numpy(c_text),
            "c_vis": torch.from_numpy(c_vis),
            "cond_39d": torch.from_numpy(cond_vec),
            "plan_chunk_norm": torch.from_numpy(plan_chunk),
            "step_h": torch.tensor(h, dtype=torch.long),
            "obs_step_h": torch.tensor(0 if self.feedback_mode == "stale" else h, dtype=torch.long),
            "robot_idx": torch.tensor(robot_id, dtype=torch.long),
            "r_target_std": torch.from_numpy(r_tar_std),
            "z_star": torch.tensor(z_star, dtype=torch.float32),
            "g_demo": torch.tensor(g_demo_t, dtype=torch.float32),
            "g_valid": torch.tensor(g_valid_t, dtype=torch.float32),
            "w_valid": torch.tensor(float(self.ep_arm_active[ep_i][t]), dtype=torch.float32),
            "b_t": torch.from_numpy(b_t),
        }
