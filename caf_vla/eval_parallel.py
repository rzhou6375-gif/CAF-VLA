from __future__ import annotations
import argparse
import hashlib
import io
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import random
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from PIL import Image
from caf_vla.visual_identity import require_online_visual
from caf_vla.baselines import PassiveSE3Tracker, SPACEAdapter
from caf_vla.data_pack import (
    read_manifest,
    validate_c1_provenance,
    MIMICGEN_CLEAN_INSTRUCTIONS,
    build_causal_dm_history,
    extract_11d_static_state,
    resolve_b1_by_task,
    resolve_robot_by_task,
    resolve_stats_path,
)
from caf_vla.fast_compensator import FastCompensator, FastCompensatorConfig
from caf_vla.geometry import (
    NominalMapB1,
    Normalizer1D,
    PerRobotResidualScale6D,
    ResidualScale6D,
    ResidualScaleLike,
    StateEncoderSpec,
    ZScoreNormalizer,
    encode_robot_onehot,
    quat_xyzw_to_mat_np,
    residual_scale_from_dict,
    resolve_robot_id,
    resolve_stats_bundle,
    so3_log_np,
)
from caf_vla.starvla_slow import QwenGR00TCAFSlow
from caf_vla.ckpt_io import _stat_sig, stage_ckpt_for_load
from caf_vla.precision import enforce_strict_fp32_no_tf32
from caf_vla.robocasa_adapter import (
    RC_CAMERAS,
    RC_HORIZONS,
    adapt_action,
    create_eval_env,
    episode_language,
    local_observation,
)

SEED_POOLS = {
    "smoke": (800000, 800099),
    "dev": (10000, 10099),
    "pilot": (20000, 20099),
    "pilot2b": (30000, 39999),
    "mg12_dev50": (40000, 40049),
    "mg12_ablation50": (50000, 50049),
    "mg12_confirm50": (50050, 50099),
    "mg12_locked_blind50": (100100, 100149),
    "rc24_dev50": (240000, 240049),
    "rc24_confirm50": (250050, 250099),
    "rc24_locked_blind50": (300100, 300149),
}
LOCKED_TEST_POOLS = ("mg12_locked_blind50", "rc24_locked_blind50")
POLICY_KINDS = (
    "vla_cmd",
    "vla_motion",
    "vla_motion_track",
    "space_style",
    "caf_vla",
    "caf_stale",
    "cmd_fresh",
    "cmd_stale",
    "a2c2",
    "spindle",
)


def validate_protocol(
    pool, kind, horizon, seed, unlock_test_pool, num_episodes, custom_seeds=False,
    *, smoke=False, expect_csdw=False, eval_seed=None,
):
    if smoke is not (pool == "smoke") or (smoke and unlock_test_pool):
        raise PermissionError("Smoke evaluation requires the isolated smoke pool without blind access")
    if expect_csdw and kind != "vla_cmd":
        raise ValueError("CSDW requires the weighted vla_cmd policy")
    if kind not in POLICY_KINDS or pool not in SEED_POOLS:
        raise ValueError("Unsupported policy or seed pool")
    if seed not in ((42, 43, 44) if kind == "caf_vla" else (42,)):
        raise ValueError("Invalid model seed")
    if eval_seed is not None and int(eval_seed) not in (42, 43, 44):
        raise ValueError("Invalid eval seed")
    if pool in LOCKED_TEST_POOLS and (
        not unlock_test_pool
        or horizon != 8
        or num_episodes != 50
        or custom_seeds
    ):
        raise PermissionError("Blind evaluation requires an explicit unlock, all 50 locked seeds and m=8")


def validate_fast_precision(checkpoint):
    for field in ("allow_tf32", "anchor_allow_tf32", "wrist_allow_tf32"):
        if checkpoint.get(field) is not False:
            raise ValueError(f"Invalid training precision: {field}")


def validate_compensation_checkpoint(checkpoint, pool, kind, manifest=None):
    if checkpoint.get("smoke_run") is not (pool == "smoke"):
        raise PermissionError("Smoke checkpoint identity does not match evaluation pool")
    if kind in ("a2c2", "spindle"):
        if pool in LOCKED_TEST_POOLS and checkpoint.get("final") is not True:
            raise PermissionError("Blind evaluation requires final baseline weights")
    else:
        validate_fast_precision(checkpoint)
        if pool in LOCKED_TEST_POOLS:
            views = checkpoint.get("num_views")
            has_holdout = checkpoint.get("has_holdout")
            if manifest is not None:
                views = manifest["num_views"]
                has_holdout = bool(manifest.get("holdout_episode_keys"))
                if (checkpoint.get("num_views", views) != views
                        or checkpoint.get("has_holdout", has_holdout) is not has_holdout):
                    raise PermissionError("C1 pack identity mismatch")
            validate_c1_provenance(
                views if pool.startswith("rc24_") else 2, has_holdout,
                checkpoint.get("c1_evaluated"), checkpoint.get("c1_reason"),
            )


def validate_euler_steps(pool, steps):
    if pool in LOCKED_TEST_POOLS and (type(steps) is not int or steps != 4):
        raise PermissionError("Locked protocol requires four Euler steps")


def resolve_worker_protocol(records, pool, smoke):
    if not records or any(r.get("actual_smoke_run") is not smoke for r in records):
        raise PermissionError("Worker smoke provenance mismatch")
    steps = records[0]["actual_num_inference_timesteps"]
    if any(type(r["actual_num_inference_timesteps"]) is not int
           or r["actual_num_inference_timesteps"] != steps for r in records):
        raise RuntimeError("Mismatched worker Euler steps")
    validate_euler_steps(pool, steps)
    return steps, records[0]["actual_smoke_run"]


def verify_simulator(manifest):
    import mujoco

    expected = "3.2.6" if int(manifest.get("num_views", 2)) == 3 else "2.3.2"
    if mujoco.__version__ != expected:
        raise RuntimeError(f"Expected mujoco=={expected}, got {mujoco.__version__}")


class LocalRobotEnv:
    def __init__(self, env):
        self.env = env

    @property
    def rng(self):
        return self.env.rng

    @rng.setter
    def rng(self, value):
        self.env.rng = value

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _get_observations(self, *args, **kwargs):
        return local_observation(self.env._get_observations(*args, **kwargs), self.env)

    def reset(self):
        return local_observation(self.env.reset(), self.env)

    def step(self, action):
        a = adapt_action(action, "7d" if len(action) == 7 else "12d")
        obs, r, done, info = self.env.step(a)
        return local_observation(obs, self.env), r, done, info


PILOT3_DEV_TASKS = frozenset({"Square_D2", "MugCleanup_D1", "Stack_D1"})
MIMICGEN_EVAL_MAX_STEPS: Dict[str, int] = {
    "Square_D2": 400,
    "MugCleanup_D1": 500,
    "Threading_D2": 400,
    "ThreePieceAssembly_D2": 500,
    "NutAssembly_D0": 500,
    "Coffee_D2": 400,
    "CoffeePreparation_D1": 800,
    "HammerCleanup_D1": 500,
    "Kitchen_D1": 800,
    "PickPlace_D0": 1000,
    "StackThree_D1": 400,
    "Stack_D1": 400,
}
MIMICGEN_OFFICIAL_EVAL_MAX_STEPS: Dict[str, int] = {**MIMICGEN_EVAL_MAX_STEPS, "Stack_D1": 400}
TASK_PRIMARY_OBJECT_BODY: Dict[str, str] = {
    "Square_D2": "SquareNut_main",
    "MugCleanup_D1": "cleanup_object_main",
    "Threading_D2": "needle_obj_root",
    "ThreePieceAssembly_D2": "piece_1_root",
    "NutAssembly_D0": "SquareNut_main",
    "Coffee_D2": "coffee_pod_main",
    "CoffeePreparation_D1": "coffee_pod_main",
    "HammerCleanup_D1": "hammer_root",
    "Kitchen_D1": "cube_bread_main",
    "PickPlace_D0": "Milk_main",
    "StackThree_D1": "cubeA_main",
    "Stack_D1": "cubeA_main",
}
TASK_ALL_OBJECT_BODIES: Dict[str, Tuple[str, ...]] = {
    "Square_D2": ("SquareNut_main",),
    "MugCleanup_D1": ("cleanup_object_main", "mug_main"),
    "Threading_D2": ("needle_obj_root",),
    "ThreePieceAssembly_D2": ("piece_1_root", "piece_2_root"),
    "NutAssembly_D0": ("SquareNut_main", "RoundNut_main"),
    "Coffee_D2": ("coffee_pod_main",),
    "CoffeePreparation_D1": ("coffee_pod_main", "mug_main"),
    "HammerCleanup_D1": ("hammer_root",),
    "Kitchen_D1": ("cube_bread_main", "pot_main"),
    "PickPlace_D0": ("Milk_main", "Bread_main", "Cereal_main", "Can_main"),
    "StackThree_D1": ("cubeA_main", "cubeB_main", "cubeC_main"),
    "Stack_D1": ("cubeA_main",),
}


def get_disjoint_seed_pool(
    pool_name: str, num_episodes: int = 50, unlock_test_pool: bool = False
) -> List[int]:
    if pool_name in LOCKED_TEST_POOLS and (not unlock_test_pool or num_episodes != 50):
        raise PermissionError(
            f"Pool '{pool_name}' ({SEED_POOLS[pool_name][0]}..{SEED_POOLS[pool_name][1]}) is LOCKED by default! Pass unlock_test_pool=True ONLY after all configs, tasks, and step budgets K* are permanently frozen."
        )
    lo, hi = SEED_POOLS[pool_name]
    if not 0 < num_episodes <= hi - lo + 1:
        raise ValueError(f"Invalid episode count for {pool_name}")
    return list(range(lo, lo + num_episodes))


def validate_custom_seeds_for_pool(
    seeds: Sequence[int], pool_name: str, unlock_test_pool: bool = False
) -> List[int]:
    if pool_name in LOCKED_TEST_POOLS:
        raise PermissionError("Custom blind seeds are not permitted")
    s_list = [int(x) for x in seeds]
    if not s_list or len(set(s_list)) != len(s_list):
        raise ValueError("Expected non-empty distinct custom seeds")
    for tp in LOCKED_TEST_POOLS:
        tlo, thi = SEED_POOLS[tp]
        if any((tlo <= s <= thi for s in s_list)) and (not unlock_test_pool):
            raise PermissionError(
                f"Custom seeds touch locked pool '{tp}' ({tlo}..{thi}) without --unlock_test_pool!"
            )
    lo, hi = SEED_POOLS[pool_name]
    out_of_pool = [s for s in s_list if not lo <= s <= hi]
    if out_of_pool:
        raise ValueError(f"Custom seeds outside {pool_name}")
    return s_list


def verify_seed_pools_disjoint() -> None:
    seen = set()
    for name, (lo, hi) in SEED_POOLS.items():
        s = set(range(lo, hi + 1))
        assert seen.isdisjoint(s), f"Seed pool overlap detected on {name}!"
        seen.update(s)


def _seed_env_deterministic(env, ep_seed: int) -> None:
    random.seed(ep_seed)
    np.random.seed(ep_seed)
    if hasattr(env, "rng") and env.rng is not None:
        try:
            env.rng = np.random.default_rng(ep_seed)
        except Exception:
            pass


def grasp_rate(task, records):
    if task not in TASK_ALL_OBJECT_BODIES or not records:
        return None
    return round(float(np.mean([row["substages"]["grasped"] for row in records])), 4)


class SubStageBookkeeper:

    def __init__(self, task_name: str) -> None:
        self.task_name = task_name
        self.flags: Dict[str, bool] = {"grasped": False, "aligned_or_opened": False, "succeeded": False}
        self.first_step: Dict[str, Optional[int]] = {
            "grasped": None,
            "aligned_or_opened": None,
            "succeeded": None,
        }
        self.stage_supported: Dict[str, bool] = {
            "grasped": task_name in TASK_ALL_OBJECT_BODIES,
            "aligned_or_opened": task_name in ("Square_D2", "MugCleanup_D1"),
            "succeeded": True,
        }
        self._init_obj_z: Optional[float] = None
        self._init_obj_z_by_body: Dict[str, float] = {}

    def initialize_from_env(self, env) -> None:
        try:
            sim = env.sim
            cands = TASK_ALL_OBJECT_BODIES.get(self.task_name, ())
            if not cands:
                primary = TASK_PRIMARY_OBJECT_BODY.get(self.task_name, "")
                cands = (primary,) if primary else ()
            for cand in cands:
                pos = self._find_body_pos(sim, (cand,))
                if pos is not None:
                    self._init_obj_z_by_body[cand] = float(pos[2])
                    if self._init_obj_z is None:
                        self._init_obj_z = float(pos[2])
        except Exception:
            pass

    def _find_body_pos(self, sim, candidates: Sequence[str]) -> Optional[np.ndarray]:
        for name in candidates:
            try:
                bid = sim.model.body_name2id(name)
                return sim.data.body_xpos[bid].copy()
            except Exception:
                continue
        for bname in sim.model.body_names:
            low = bname.lower()
            for cand in candidates:
                if cand.lower() in low:
                    bid = sim.model.body_name2id(bname)
                    return sim.data.body_xpos[bid].copy()
        return None

    def update(self, env, info: dict, success: bool, step_idx: Optional[int] = None) -> None:
        prev_flags = dict(self.flags)
        if success:
            self.flags["succeeded"] = True
            if self.first_step["succeeded"] is None:
                self.first_step["succeeded"] = step_idx
            if self.stage_supported["grasped"]:
                self.flags["grasped"] = True
            if self.stage_supported["aligned_or_opened"]:
                self.flags["aligned_or_opened"] = True
            return
        try:
            sim = env.sim
            if self.task_name == "Square_D2":
                nut_p = self._find_body_pos(sim, ("SquareNut_main", "squarenut"))
                peg_p = self._find_body_pos(sim, ("peg1",))
                if nut_p is not None:
                    if self._init_obj_z is None:
                        self._init_obj_z = float(nut_p[2])
                    if float(nut_p[2]) > self._init_obj_z + 0.04:
                        self.flags["grasped"] = True
                    if (
                        self.flags["grasped"]
                        and peg_p is not None
                        and (float(np.linalg.norm(nut_p[:2] - peg_p[:2])) < 0.025)
                    ):
                        self.flags["aligned_or_opened"] = True
            elif self.task_name == "MugCleanup_D1":
                for jname in sim.model.joint_names:
                    if "drawer" in jname.lower():
                        qval = float(sim.data.get_joint_qpos(jname))
                        if abs(qval) > 0.08:
                            self.flags["aligned_or_opened"] = True
                        break
                mug_p = self._find_body_pos(sim, ("cleanup_object_main", "mug_main", "mug"))
                if mug_p is not None:
                    if self._init_obj_z is None:
                        self._init_obj_z = float(mug_p[2])
                    if float(mug_p[2]) > self._init_obj_z + 0.04:
                        self.flags["grasped"] = True
            else:
                cands = TASK_ALL_OBJECT_BODIES.get(self.task_name, ())
                if not cands:
                    primary = TASK_PRIMARY_OBJECT_BODY.get(self.task_name, "")
                    cands = (primary,) if primary else ()
                for cand in cands:
                    obj_p = self._find_body_pos(sim, (cand,))
                    if obj_p is not None:
                        z0 = self._init_obj_z_by_body.get(cand)
                        if z0 is None:
                            z0 = float(obj_p[2])
                            self._init_obj_z_by_body[cand] = z0
                        if float(obj_p[2]) > z0 + 0.04:
                            self.flags["grasped"] = True
                            break
        except Exception:
            pass
        for k, v in self.flags.items():
            if v and (not prev_flags[k]) and (self.first_step[k] is None):
                self.first_step[k] = step_idx


def prescreen_pilot2b_border_seeds(
    env, task_name: str, n_scan: int = 400, n_select_each: int = 50
) -> Dict[str, List[int]]:
    seeds = get_disjoint_seed_pool("pilot2b", num_episodes=n_scan)
    body_cand = TASK_PRIMARY_OBJECT_BODY[task_name]
    coords: List[Tuple[int, np.ndarray]] = []
    for s in seeds:
        _seed_env_deterministic(env, s)
        env.reset()
        env.sim.forward()
        bid = None
        try:
            bid = env.sim.model.body_name2id(body_cand)
        except Exception:
            for bn in env.sim.model.body_names:
                if body_cand.split("_")[0].lower() in bn.lower():
                    bid = env.sim.model.body_name2id(bn)
                    break
        assert bid is not None, f"Could not locate primary object body '{body_cand}' in {task_name}"
        coords.append((s, env.sim.data.body_xpos[bid][:2].copy()))
    xy = np.stack([c[1] for c in coords], axis=0)
    center = np.median(xy, axis=0)
    cov_scale = np.std(xy, axis=0) + 1e-06
    radial = np.linalg.norm((xy - center[None, :]) / cov_scale[None, :], axis=-1)
    order = np.argsort(radial)
    interior_seeds = [int(coords[i][0]) for i in order[:n_select_each]]
    border_seeds = [int(coords[i][0]) for i in order[-n_select_each:]]
    return {"interior_seeds": interior_seeds, "border_seeds": border_seeds}


@dataclass
class EvalPolicySpec:
    policy_kind: str
    exec_horizon: int = 8
    action_horizon: int = 16
    model_seed: int = 42
    eval_seed: Optional[int] = None
    force_slow_gripper: bool = False
    override_q_value: Optional[float] = None
    force_anchor_wrist: bool = False
    disable_rcwr_delta: bool = False
    disable_plan_kv_delta: bool = False
    fast_obs_delay_steps: int = 0
    force_anchor_proprio: bool = False
    override_paired_gain: Optional[float] = None
    env_perturb: Optional[dict] = None
    gripper_hysteresis: float = 0.0
    rc_action_mode: str = "7d"


def _apply_env_perturb_post_reset(env, perturb: Optional[dict]) -> Optional[dict]:
    if not perturb:
        return None
    import mujoco as _mj

    osc = env.robots[0].controller
    raw_m = getattr(env.sim.model, "_model", env.sim.model)
    raw_d = getattr(env.sim.data, "_data", env.sim.data)
    if getattr(env.sim, "_caf_orig_model_ref", None) is not raw_m:
        env.sim._caf_orig_model_ref = raw_m
        env.sim._caf_orig_geom_friction = np.array(raw_m.geom_friction, dtype=np.float64, copy=True)
        env.sim._caf_orig_body_mass = np.array(raw_m.body_mass, dtype=np.float64, copy=True)
        env.sim._caf_orig_body_inertia = np.array(raw_m.body_inertia, dtype=np.float64, copy=True)
    fric_scale = float(perturb.get("friction_scale", 1.0))
    n_fric_geoms = 0
    if abs(fric_scale - 1.0) > 1e-09:
        for gi in range(int(raw_m.ngeom)):
            gname = _mj.mj_id2name(raw_m, _mj.mjtObj.mjOBJ_GEOM, gi) or ""
            bname = _mj.mj_id2name(raw_m, _mj.mjtObj.mjOBJ_BODY, int(raw_m.geom_bodyid[gi])) or ""
            if gname.startswith(("robot0_", "gripper0_", "mount0_")) or bname.startswith(
                ("robot0_", "gripper0_", "mount0_")
            ):
                continue
            if gname == "floor" or (
                int(raw_m.geom_contype[gi]) == 0 and int(raw_m.geom_conaffinity[gi]) == 0
            ):
                continue
            raw_m.geom_friction[gi, 0] = float(env.sim._caf_orig_geom_friction[gi, 0]) * fric_scale
            n_fric_geoms += 1
        assert n_fric_geoms > 0, f"friction_scale={fric_scale} matched 0 non-robot geoms!"
    mass_scale = float(perturb.get("mass_scale", 1.0))
    n_mass_bodies = 0
    scaled_body_names: List[str] = []
    if abs(mass_scale - 1.0) > 1e-09:
        qpos_before = np.array(raw_d.qpos, dtype=np.float64, copy=True)
        qvel_before = np.array(raw_d.qvel, dtype=np.float64, copy=True)
        time_before = float(raw_d.time)
        free_roots = set()
        for bi in range(1, int(raw_m.nbody)):
            bname = _mj.mj_id2name(raw_m, _mj.mjtObj.mjOBJ_BODY, bi) or ""
            if bname.startswith(("robot0_", "gripper0_", "mount0_")):
                continue
            if int(raw_m.body_jntnum[bi]) == 1 and int(raw_m.jnt_type[int(raw_m.body_jntadr[bi])]) == int(
                _mj.mjtJoint.mjJNT_FREE
            ):
                free_roots.add(bi)
        target_bodies = set(free_roots)
        for bi in range(1, int(raw_m.nbody)):
            cur = bi
            while cur > 0:
                if cur in free_roots:
                    target_bodies.add(bi)
                    break
                cur = int(raw_m.body_parentid[cur])
        for bi in sorted(target_bodies):
            raw_m.body_mass[bi] = float(env.sim._caf_orig_body_mass[bi]) * mass_scale
            raw_m.body_inertia[bi] = env.sim._caf_orig_body_inertia[bi] * mass_scale
            n_mass_bodies += 1
            scaled_body_names.append(_mj.mj_id2name(raw_m, _mj.mjtObj.mjOBJ_BODY, bi) or str(bi))
        assert n_mass_bodies > 0, f"mass_scale={mass_scale} matched 0 non-robot free bodies!"
        scratch_d = _mj.MjData(raw_m)
        _mj.mj_setConst(raw_m, scratch_d)
        env.sim.forward()
        np.testing.assert_array_equal(raw_d.qpos, qpos_before)
        np.testing.assert_array_equal(raw_d.qvel, qvel_before)
        assert (
            float(raw_d.time) == time_before
        ), f"mj_setConst mutated sim time: {raw_d.time} != {time_before}"
    else:
        env.sim.forward()
    actual_kp = np.asarray(osc.kp, dtype=np.float64)
    actual_kd = np.asarray(osc.kd, dtype=np.float64)
    exp_kp = getattr(env, "_caf_expected_kp", None)
    if exp_kp is not None:
        exp_arr = np.broadcast_to(np.asarray(exp_kp, dtype=np.float64), actual_kp.shape)
        np.testing.assert_allclose(actual_kp, exp_arr, rtol=0.0001, atol=0.0001)
    exp_dr = getattr(env, "_caf_expected_damping_ratio", None)
    if exp_dr is not None:
        exp_kd = (
            2.0 * np.sqrt(actual_kp) * np.broadcast_to(np.asarray(exp_dr, dtype=np.float64), actual_kd.shape)
        )
        np.testing.assert_allclose(actual_kd, exp_kd, rtol=0.001, atol=0.001)
    return {
        "kp_scale": float(perturb.get("kp_scale", 1.0)),
        "kd_scale": float(perturb.get("kd_scale", 1.0)),
        "friction_scale": fric_scale,
        "mass_scale": mass_scale,
        "actual_kp": [round(float(x), 4) for x in actual_kp],
        "actual_kd": [round(float(x), 4) for x in actual_kd],
        "n_fric_geoms_scaled": int(n_fric_geoms),
        "n_mass_bodies_scaled": int(n_mass_bodies),
        "scaled_body_names": scaled_body_names[:20],
    }


@torch.inference_mode()
def run_single_episode_lockstep(
    env,
    task_name: str,
    ep_seed: int,
    max_steps: int,
    spec: EvalPolicySpec,
    slow_wrapper: QwenGR00TCAFSlow,
    state_norm: Optional[Normalizer1D],
    act_norm: Normalizer1D,
    grip_norm: Optional[Normalizer1D],
    dm_hist_norm: Normalizer1D,
    b1: Optional[NominalMapB1] = None,
    fast_model: Optional[FastCompensator] = None,
    residual_scale: Optional[ResidualScaleLike] = None,
    space_adapter: Optional[SPACEAdapter] = None,
    motion_tracker: Optional[PassiveSE3Tracker] = None,
    device: str = "cuda",
    profile_latency: bool = False,
    state_encoder: Optional[StateEncoderSpec] = None,
    robot_name: str = "Panda",
    robot_names: Tuple[str, ...] = ("Panda", "Sawyer"),
    swap_b1: Optional[NominalMapB1] = None,
    swap_s_ctrl: Optional[np.ndarray] = None,
    swap_b_old_cal: Optional[np.ndarray] = None,
    swap_b_new_cal: Optional[np.ndarray] = None,
    save_failed_dir: Optional[str] = None,
    baseline=None,
    calibration_rows=None,
    reference=None,
) -> dict:
    if spec.env_perturb and (task_name in RC_HORIZONS or robot_name == "PandaOmron"):
        raise ValueError("RoboCasa perturbation calibration is unavailable")
    if spec.policy_kind not in POLICY_KINDS:
        raise ValueError("Unknown evaluation policy")
    assert 1 <= spec.exec_horizon <= spec.action_horizon
    enforce_strict_fp32_no_tf32()
    if spec.policy_kind == "spindle":
        baseline.reset()
    if calibration_rows is not None and (spec.policy_kind != "vla_cmd" or spec.env_perturb):
        raise ValueError("Calibration needs clean frozen command rollouts")
    slow_wrapper.eval()
    if fast_model is not None:
        fast_model.eval()
    _seed_env_deterministic(env, ep_seed)
    obs = env.reset() if reference is None else reference.reset(env)
    perturb_verified = _apply_env_perturb_post_reset(env, spec.env_perturb)
    env.sim.forward()
    if robot_name != "PandaOmron" and hasattr(env, "_post_process"):
        env._post_process()
    if perturb_verified is not None and hasattr(env, "_get_observations"):
        obs = env._get_observations(force_update=True)
    if space_adapter is not None:
        space_adapter.reset()
    bookkeeper = SubStageBookkeeper(task_name)
    bookkeeper.initialize_from_env(env)
    rc = robot_name == "PandaOmron"
    cameras = RC_CAMERAS if rc else ("agentview", "robot0_eye_in_hand")
    lang = episode_language(env) if rc else MIMICGEN_CLEAN_INSTRUCTIONS[task_name]
    robot_id = resolve_robot_id(robot_name, robot_names=robot_names)
    robot_oh = encode_robot_onehot(robot_name, robot_names=robot_names)
    include_robot_id_fast = fast_model is not None and int(fast_model.cfg.cond_in_dim) == 39 + len(
        robot_names
    )
    robot_idx_tensor = torch.tensor([robot_id], device=device, dtype=torch.long)
    dm_realized_list: List[np.ndarray] = []
    prev_pos: Optional[np.ndarray] = None
    prev_R: Optional[np.ndarray] = None
    assert (
        1 <= int(spec.exec_horizon) <= int(spec.action_horizon)
    ), f"exec_horizon={spec.exec_horizon} outside [1, {spec.action_horizon}]!"
    assert max_steps > 0, f"Invalid max_steps={max_steps}"
    if fast_model is not None:
        assert not fast_model.training, "fast_model MUST be in eval() mode during rollout!"
    pred_chunk_norm: Optional[np.ndarray] = None
    base_chunk = None
    plan_chunk_anchor: Optional[torch.Tensor] = None
    b_chunk_raw: Optional[np.ndarray] = None
    c_text_anchor: Optional[torch.Tensor] = None
    c_vis_anchor: Optional[torch.Tensor] = None
    vis_anchor: Optional[torch.Tensor] = None
    stale_vis_anchor: Optional[torch.Tensor] = None
    stale_grip_anchor: Optional[np.ndarray] = None
    stale_rot6d_anchor: Optional[np.ndarray] = None
    stale_dm_hist_anchor: Optional[np.ndarray] = None
    fast_obs_history: List[Tuple[Optional[torch.Tensor], np.ndarray, np.ndarray, np.ndarray, int]] = []
    chunk_anchor_hist_idx: int = 0
    delay_d = int(getattr(spec, "fast_obs_delay_steps", 0))
    assert delay_d >= 0, f"fast_obs_delay_steps must be >= 0, got {delay_d}"
    if delay_d > 0:
        assert spec.policy_kind in (
            "caf_vla",
            "cmd_fresh",
        ), f"fast_obs_delay_steps={delay_d} strictly applies to fresh fast policies (caf_vla/cmd_fresh), got {spec.policy_kind}!"
    slow_lat_ms: List[float] = []
    fast_lat_ms: List[float] = []
    replan_step_ms: List[float] = []
    normal_step_ms: List[float] = []
    grip_cmd_hist: List[float] = []
    action_trace_rows: List[np.ndarray] = []
    record_fail = bool(save_failed_dir)
    fail_trace_steps: List[dict] = []
    fail_keyframes: List[Tuple[int, np.ndarray, np.ndarray]] = []
    fail_kf_stride = 1
    last_q_prob: Optional[float] = None
    last_r_norm: Optional[float] = None
    _rec_q_t = None
    _rec_r_t = None
    grip_overrides = 0
    replan_idx = 0
    succeeded = False
    if residual_scale is None:
        sigma_t = None
    elif isinstance(residual_scale, PerRobotResidualScale6D):
        sigma_t = torch.as_tensor(
            residual_scale.sigma_for_robot_id(robot_id), device=device, dtype=torch.float32
        )
    else:
        sigma_t = torch.as_tensor(residual_scale.sigma, device=device, dtype=torch.float32)
    fast_uses_wrist = fast_model is not None and bool(
        getattr(fast_model, "use_wrist_vis", fast_model.mode != "proprio_only")
    )
    wrist_reader = slow_wrapper.deepstack if fast_uses_wrist else None
    if wrist_reader is not None and hasattr(wrist_reader, "rollout_reader"):
        wrist_reader = wrist_reader.rollout_reader()
    step_indices = torch.arange(spec.exec_horizon, device=device, dtype=torch.long).split(1) if fast_model is not None else ()
    needs_live_vis = fast_uses_wrist and getattr(fast_model, "visual_readout_mode", "live_kv") != "anchor_kv"
    cuda_avail = torch.cuda.is_available() and device.startswith("cuda")

    def _encode_slow_state(st11_raw: np.ndarray) -> np.ndarray:
        if state_encoder is not None:
            return state_encoder.encode_state(st11_raw, robot_name)[None, :]
        assert state_norm is not None
        return state_norm.normalize(st11_raw)[None, :]

    def _encode_grip(g2_raw: np.ndarray) -> np.ndarray:
        if state_encoder is not None:
            return state_encoder.normalize_grip(g2_raw, robot_name)
        assert grip_norm is not None
        return grip_norm.normalize(g2_raw)

    if spec.override_q_value is not None:
        assert fast_model is not None and fast_model.mode in (
            "dual_gated",
            "dual_gated_e2e",
            "single_contact_gated",
            "proprio_only",
        ), f"override_q_value invalid for mode={getattr(fast_model, 'mode', None)}!"
        assert np.isfinite(spec.override_q_value) and 0.0 <= float(spec.override_q_value) <= 1.0
    if spec.disable_rcwr_delta:
        assert (
            fast_model is not None and getattr(fast_model, "visual_readout_mode", None) == "rcwr_contrast"
        ), "disable_rcwr_delta requires visual_readout_mode=='rcwr_contrast'!"
    if spec.force_anchor_wrist:
        assert (
            fast_model is not None and fast_uses_wrist and (spec.policy_kind in ("caf_vla", "cmd_fresh"))
        ), "force_anchor_wrist requires fresh wrist-enabled policy!"
    if spec.force_anchor_proprio:
        assert (
            fast_model is not None and spec.policy_kind in ("caf_vla", "cmd_fresh") and (delay_d == 0)
        ), "force_anchor_proprio requires fresh fast policy with fast_obs_delay_steps==0!"
    if spec.override_paired_gain is not None:
        assert fast_model is not None and np.isfinite(
            float(spec.override_paired_gain)
        ), "override_paired_gain requires finite float and fast_model!"
    swap_s_ctrl_t = (
        torch.as_tensor(swap_s_ctrl, device=device, dtype=torch.float32) if swap_s_ctrl is not None else None
    )
    prev_step_base_drive = False
    for step in range(max_steps):
        if profile_latency and cuda_avail:
            torch.cuda.synchronize()
        t_step_start = time.perf_counter()
        cur_pos = obs["robot0_eef_pos"].astype(np.float64)
        cur_quat = obs["robot0_eef_quat"].astype(np.float64)
        cur_grip = obs["robot0_gripper_qpos"].astype(np.float32)
        cur_R = quat_xyzw_to_mat_np(cur_quat)
        if prev_pos is not None and prev_R is not None:
            dp = cur_pos - prev_pos
            dw = so3_log_np(cur_R @ prev_R.T)
            dm_realized_list.append(np.concatenate([dp, dw], axis=0).astype(np.float32))
        if space_adapter is not None:
            if prev_step_base_drive:
                space_adapter.reanchor_only(cur_pos, cur_quat)
            else:
                space_adapter.observe_and_update_causal(cur_pos, cur_quat)
        if prev_step_base_drive and motion_tracker is not None:
            motion_tracker.reset_anchor(cur_pos, cur_quat)
        h = step % spec.exec_horizon
        need_replan = h == 0 or pred_chunk_norm is None
        need_fresh_wrist = (
            spec.policy_kind in ("caf_vla", "cmd_fresh") and needs_live_vis and (not spec.force_anchor_wrist)
        )
        ag_img = None
        wr_img = None
        if need_replan or spec.policy_kind == "a2c2":
            rgb = [env.sim.render(width=256, height=256, camera_name=c)[::-1].copy() for c in cameras]
            ag_img, wr_img = rgb[0], rgb[-1]
        elif need_fresh_wrist:
            wr_img = env.sim.render(width=256, height=256, camera_name=cameras[-1])[::-1].copy()
        if need_replan:
            assert ag_img is not None and wr_img is not None
            if profile_latency and cuda_avail:
                torch.cuda.synchronize()
            t_s0 = time.perf_counter()
            st11_raw = extract_11d_static_state(cur_pos, cur_quat, cur_grip)
            st_norm = _encode_slow_state(st11_raw)
            eff_eval_seed = spec.model_seed if spec.eval_seed is None else int(spec.eval_seed)
            det_seed = eff_eval_seed * 1000003 + ep_seed * 997 + replan_idx & 2147483647
            bundle = slow_wrapper.extract_slow_anchor_bundle(
                [{"image": [Image.fromarray(image) for image in rgb], "lang": lang, "state": st_norm}],
                num_rollouts_k=1,
                rng_seed=det_seed,
            )
            if profile_latency and cuda_avail:
                torch.cuda.synchronize()
                slow_lat_ms.append((time.perf_counter() - t_s0) * 1000.0)
            full_plan = bundle["pred_norm_chunks"][0, 0].detach().to(device=device, dtype=torch.float32)
            if reference is not None:
                full_plan = torch.as_tensor(reference.plan(step, act_norm), device=device)
            if full_plan.shape != (16, 12 if rc and spec.rc_action_mode == "12d" else 7):
                raise ValueError("Action mode differs from loaded slow policy")
            plan_chunk_anchor = full_plan[None, :, :7]
            pred_chunk_norm = plan_chunk_anchor[0].cpu().numpy()
            if rc and spec.rc_action_mode == "12d":
                base_chunk = full_plan[:, 7:].cpu().numpy()
            if not np.isfinite(pred_chunk_norm).all():
                raise FloatingPointError(
                    f"Non-finite slow plan chunk on {task_name} seed={ep_seed} step={step}!"
                )
            c_text_anchor = bundle["c_text"].float()
            c_vis_anchor = bundle["c_vis"].float()
            replan_idx += 1
            if spec.policy_kind in ("vla_cmd", "cmd_fresh", "cmd_stale", "spindle", "a2c2"):
                b_chunk_raw = act_norm.unnormalize(pred_chunk_norm[:, :6])
            elif spec.policy_kind == "space_style":
                b_chunk_raw = None
            else:
                dm_chunk_phys = act_norm.unnormalize(pred_chunk_norm[:, :6])
                use_affine_id_swap = (
                    swap_s_ctrl is not None and swap_b_old_cal is not None and (swap_b_new_cal is not None)
                )
                eff_b1 = b1 if use_affine_id_swap else swap_b1 if swap_b1 is not None else b1
                assert eff_b1 is not None, f"policy_kind='{spec.policy_kind}' requires NominalMapB1!"
                b_chunk_raw = eff_b1.predict_np(dm_chunk_phys)
                if motion_tracker is not None:
                    if reference is None:
                        motion_tracker.reset_anchor(cur_pos, cur_quat)
                    else:
                        motion_tracker.reset_anchor(reference.pos[step], reference.quat[step])
            if b_chunk_raw is not None and (not np.isfinite(b_chunk_raw).all()):
                raise FloatingPointError(
                    f"Non-finite unnormalized nominal anchor chunk on {task_name} seed={ep_seed} step={step}!"
                )
            if fast_uses_wrist:
                wr_t0 = torch.from_numpy(wr_img[None]).to(device=device)
                raw_vis0 = wrist_reader(wr_t0)
                vis_anchor = raw_vis0.to(dtype=torch.bfloat16).float() if cuda_avail else raw_vis0.float()
            else:
                vis_anchor = None
            if spec.policy_kind in ("caf_stale", "cmd_stale") or spec.force_anchor_proprio:
                stale_vis_anchor = vis_anchor
                stale_grip_anchor = _encode_grip(cur_grip)
                stale_rot6d_anchor = st11_raw[3:9].copy()
                dm_arr = (
                    np.asarray(dm_realized_list[-4:], dtype=np.float32)
                    if dm_realized_list
                    else np.zeros((0, 6), np.float32)
                )
                hist_raw = build_causal_dm_history(dm_arr, len(dm_arr), hist_len=4).reshape(4, 6)
                stale_dm_hist_anchor = dm_hist_norm.normalize(hist_raw).reshape(24)
        assert pred_chunk_norm is not None
        hyst = float(getattr(spec, "gripper_hysteresis", 0.0))
        prev_g_exec = grip_cmd_hist[-1] if grip_cmd_hist else None
        s_g_slow = float(pred_chunk_norm[h, 6])
        if hyst > 0.0 and prev_g_exec is not None:
            g_cmd_slow = 1.0 if s_g_slow >= hyst else -1.0 if s_g_slow <= -hyst else float(prev_g_exec)
        else:
            g_cmd_slow = 1.0 if s_g_slow >= 0.0 else -1.0
        if reference is not None:
            g_cmd_slow = s_g_slow
        g_cmd = g_cmd_slow
        is_base_drive = bool(base_chunk is not None and float(base_chunk[h, 4]) > 0.0)
        if spec.policy_kind == "spindle":
            if profile_latency and cuda_avail:
                torch.cuda.synchronize()
            t_f0 = time.perf_counter()
            current = extract_11d_static_state(cur_pos, cur_quat, cur_grip)
            sp_cmd = (
                np.r_[b_chunk_raw[h], g_cmd_slow, np.clip(base_chunk[h], -1.0, 1.0)]
                if (rc and spec.rc_action_mode == "12d")
                else np.r_[b_chunk_raw[h], g_cmd_slow]
            )
            issued = baseline.issue(current, sp_cmd, replan=need_replan)
            u6 = issued[:6]
            if profile_latency and cuda_avail:
                torch.cuda.synchronize()
                fast_lat_ms.append((time.perf_counter() - t_f0) * 1000.0)
        elif spec.policy_kind == "a2c2":
            if profile_latency and cuda_avail:
                torch.cuda.synchronize()
            t_f0 = time.perf_counter()
            policy, encoder = baseline
            current = extract_11d_static_state(cur_pos, cur_quat, cur_grip)
            issued = policy.issue(
                encoder, rgb, current, pred_chunk_norm, act_norm, c_text_anchor, c_vis_anchor, h, lang
            )
            u6, g_cmd = issued[:6], float(issued[6])
            if is_base_drive:
                u6 = np.clip(b_chunk_raw[h], -1.0, 1.0)
                g_cmd = g_cmd_slow
            if profile_latency and cuda_avail:
                torch.cuda.synchronize()
                fast_lat_ms.append((time.perf_counter() - t_f0) * 1000.0)
        elif spec.policy_kind in ("vla_cmd", "vla_motion"):
            assert b_chunk_raw is not None
            if spec.policy_kind == "vla_motion" and is_base_drive:
                u6 = np.zeros(6, dtype=np.float32)
            else:
                u6_pre_np = b_chunk_raw[h]
                if (
                    spec.policy_kind == "vla_motion"
                    and swap_s_ctrl is not None
                    and (swap_b_old_cal is not None)
                    and (swap_b_new_cal is not None)
                    and (
                        not (
                            np.array_equal(swap_b_new_cal, swap_b_old_cal)
                            and np.allclose(swap_s_ctrl, np.eye(6), atol=1e-12, rtol=0.0)
                        )
                    )
                ):
                    u6_pre_np = swap_b_new_cal + swap_s_ctrl @ (u6_pre_np - swap_b_old_cal)
                u6 = np.clip(u6_pre_np, -1.0, 1.0)
        elif spec.policy_kind == "vla_motion_track":
            assert motion_tracker is not None
            if is_base_drive:
                u6 = np.zeros(6, dtype=np.float32)
                motion_tracker.reset_anchor(cur_pos, cur_quat)
            else:
                dm_h = act_norm.unnormalize(pred_chunk_norm[h : h + 1, :6])[0]
                u6 = motion_tracker.step_command(cur_pos, cur_quat, dm_h)
        elif spec.policy_kind == "space_style":
            assert space_adapter is not None
            dm_h = act_norm.unnormalize(pred_chunk_norm[h : h + 1, :6])[0]
            if is_base_drive:
                u6 = np.zeros(6, dtype=np.float32)
                space_adapter._last_cmd = None
            else:
                u6 = space_adapter.predict(dm_h)
        else:
            assert fast_model is not None and sigma_t is not None and (b_chunk_raw is not None)
            if profile_latency and cuda_avail:
                torch.cuda.synchronize()
            t_f0 = time.perf_counter()
            is_stale = spec.policy_kind in ("caf_stale", "cmd_stale")
            if is_stale:
                vis_tok = stale_vis_anchor
                grip_n = stale_grip_anchor
                rot6d_cur = stale_rot6d_anchor
                dm_hist_n = stale_dm_hist_anchor
                obs_h_val = 0
            else:
                if fast_uses_wrist:
                    if need_replan or spec.force_anchor_wrist or (not needs_live_vis):
                        vis_tok = vis_anchor
                    else:
                        assert wr_img is not None
                        wr_t = torch.from_numpy(wr_img[None]).to(device=device)
                        raw_vis = wrist_reader(wr_t)
                        vis_tok = raw_vis.to(dtype=torch.bfloat16).float() if cuda_avail else raw_vis.float()
                else:
                    vis_tok = None
                if spec.force_anchor_proprio:
                    grip_n = stale_grip_anchor
                    rot6d_cur = stale_rot6d_anchor
                    dm_hist_n = stale_dm_hist_anchor
                    obs_h_val = 0
                else:
                    grip_n = _encode_grip(cur_grip)
                    rot6d_cur = extract_11d_static_state(cur_pos, cur_quat, cur_grip)[3:9]
                    dm_arr = (
                        np.asarray(dm_realized_list[-4:], dtype=np.float32)
                        if dm_realized_list
                        else np.zeros((0, 6), np.float32)
                    )
                    hist_raw = build_causal_dm_history(dm_arr, len(dm_arr), hist_len=4).reshape(4, 6)
                    dm_hist_n = dm_hist_norm.normalize(hist_raw).reshape(24)
                    obs_h_val = h
                if delay_d > 0:
                    if need_replan:
                        fast_obs_history.clear()
                        chunk_anchor_hist_idx = 0
                    fast_obs_history.append(
                        (vis_tok, grip_n.copy(), rot6d_cur.copy(), dm_hist_n.copy(), int(obs_h_val))
                    )
                    d_idx = max(chunk_anchor_hist_idx, len(fast_obs_history) - 1 - delay_d)
                    vis_tok, grip_n, rot6d_cur, dm_hist_n, obs_h_val = fast_obs_history[d_idx]
            plan_6d = pred_chunk_norm[h, :6]
            g_hat_1d = np.array([pred_chunk_norm[h, 6]], dtype=np.float32)
            assert grip_n is not None and dm_hist_n is not None and (rot6d_cur is not None)
            cond_parts = [plan_6d, g_hat_1d, grip_n, dm_hist_n, rot6d_cur]
            if include_robot_id_fast:
                cond_parts.append(robot_oh)
            cond_vec = np.concatenate(cond_parts, axis=0).astype(np.float32)
            with torch.no_grad():
                out = fast_model(
                    vis_tokens=vis_tok,
                    c_text=c_text_anchor,
                    c_vis=c_vis_anchor,
                    cond_39d=torch.from_numpy(cond_vec[None]).to(device=device, dtype=torch.float32),
                    step_h=step_indices[h],
                    plan_chunk_norm=plan_chunk_anchor,
                    vis_anchor_tokens=vis_anchor,
                    override_q_value=spec.override_q_value,
                    disable_rcwr_delta=spec.disable_rcwr_delta,
                    disable_plan_kv_delta=spec.disable_plan_kv_delta,
                    robot_idx=robot_idx_tensor,
                    override_paired_gain=spec.override_paired_gain,
                    obs_step_h=step_indices[obs_h_val],
                )
                if not torch.isfinite(out["r_mix_std"]).all():
                    raise FloatingPointError(
                        f"Non-finite Fast residual on {task_name} seed={ep_seed} step={step}!"
                    )
                b_t_tensor = torch.from_numpy(b_chunk_raw[h : h + 1]).to(device=device, dtype=torch.float32)
                if swap_s_ctrl_t is not None and swap_b_old_cal is not None and (swap_b_new_cal is not None):
                    u_nom_pre = fast_model.compose_command(b_t_tensor, out, sigma_t, clip_bounds=False)[0]
                    if np.array_equal(swap_b_new_cal, swap_b_old_cal) and np.allclose(
                        swap_s_ctrl, np.eye(6), atol=1e-12, rtol=0.0
                    ):
                        u6_unclipped = u_nom_pre
                    else:
                        b_old_t = torch.as_tensor(swap_b_old_cal, device=device, dtype=torch.float32)
                        b_new_t = torch.as_tensor(swap_b_new_cal, device=device, dtype=torch.float32)
                        u6_unclipped = b_new_t + torch.matmul(swap_s_ctrl_t, u_nom_pre - b_old_t)
                elif swap_s_ctrl_t is not None:
                    s_vec = sigma_t.view(1, 6) if sigma_t.ndim == 1 else sigma_t
                    delta_old = (out["r_mix_std"].float() * s_vec)[0]
                    u6_unclipped = b_t_tensor[0] + torch.matmul(swap_s_ctrl_t, delta_old)
                else:
                    u6_unclipped = fast_model.compose_command(b_t_tensor, out, sigma_t, clip_bounds=False)[0]
                if is_base_drive:
                    if spec.policy_kind in ("cmd_fresh", "cmd_stale"):
                        u6_unclipped = b_t_tensor[0]
                    else:
                        u6_unclipped = torch.zeros(6, device=device, dtype=torch.float32)
                if not torch.isfinite(u6_unclipped).all():
                    raise FloatingPointError(
                        f"Non-finite pre-clip composed command on {task_name} seed={ep_seed} step={step}!"
                    )
                u6 = torch.clamp(u6_unclipped, -1.0, 1.0).cpu().numpy()
                if (
                    (not is_base_drive)
                    and fast_model.cfg.use_gripper_head
                    and (not bool(getattr(spec, "force_slow_gripper", False)))
                ):
                    if not torch.isfinite(out["g_logit"]).all():
                        raise FloatingPointError(
                            f"Non-finite Fast gripper logit on {task_name} seed={ep_seed} step={step}!"
                        )
                    kappa_g = max(float(fast_model.cfg.gripper_kappa), 1e-06)
                    s_g_fast = float(out["g_logit"][0].item()) / kappa_g
                    if hyst > 0.0 and prev_g_exec is not None:
                        g_cmd = 1.0 if s_g_fast >= hyst else -1.0 if s_g_fast <= -hyst else float(prev_g_exec)
                    else:
                        g_cmd = 1.0 if s_g_fast >= 0.0 else -1.0
                    if g_cmd != g_cmd_slow:
                        grip_overrides += 1
            if profile_latency and cuda_avail:
                torch.cuda.synchronize()
                fast_lat_ms.append((time.perf_counter() - t_f0) * 1000.0)
        if profile_latency and cuda_avail:
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t_step_start) * 1000.0
            if need_replan:
                replan_step_ms.append(step_ms)
            else:
                normal_step_ms.append(step_ms)
        if record_fail:
            if need_replan and ag_img is not None and (wr_img is not None):
                rp_id = replan_idx - 1
                if rp_id == 0 or rp_id % fail_kf_stride == 0:
                    fail_keyframes.append((int(step), ag_img.copy(), wr_img.copy()))
                    if len(fail_keyframes) > 32:
                        fail_keyframes = [fail_keyframes[0]] + fail_keyframes[2::2]
                        fail_kf_stride *= 2
            if fast_model is not None and spec.policy_kind in (
                "caf_vla",
                "caf_stale",
                "cmd_fresh",
                "cmd_stale",
            ):
                _rec_q_t = (
                    out["q_prob"][0].detach() if "q_prob" in out and out["q_prob"] is not None else None
                )
                _rec_r_t = out["r_mix_std"][0].detach()
        grip_cmd_hist.append(g_cmd)
        act_7d = np.concatenate([u6.astype(np.float32), np.array([g_cmd], dtype=np.float32)], axis=0)
        if not np.isfinite(act_7d).all():
            raise FloatingPointError(
                f"Non-finite 7D control action on {task_name} seed={ep_seed} step={step}: {act_7d}"
            )
        if rc and spec.rc_action_mode == "12d":
            act_7d = np.concatenate((act_7d, np.clip(base_chunk[h], -1.0, 1.0)))
        issued_action = adapt_action(act_7d, spec.rc_action_mode) if rc else act_7d
        action_trace_rows.append(issued_action)
        if record_fail:
            if _rec_r_t is not None:
                last_q_prob = float(_rec_q_t.item()) if _rec_q_t is not None else None
                last_r_norm = float(_rec_r_t.norm().item())
                _rec_q_t = None
                _rec_r_t = None
            dm_last = dm_realized_list[-1] if dm_realized_list else np.zeros((6,), dtype=np.float32)
            fail_trace_steps.append(
                {
                    "step": int(step),
                    "h": int(h),
                    "eef_pos": [round(float(x), 4) for x in cur_pos],
                    "grip_qpos": [round(float(x), 4) for x in cur_grip],
                    "act_7d": [round(float(x), 4) for x in issued_action[:7]],
                    "issued_action": [round(float(x), 4) for x in issued_action],
                    "dm_6d": [round(float(x), 5) for x in dm_last],
                    "q_prob": round(last_q_prob, 4) if last_q_prob is not None else None,
                    "r_norm": round(last_r_norm, 4) if last_r_norm is not None else None,
                }
            )
        prev_pos, prev_R = (cur_pos, cur_R)
        prev_step_base_drive = is_base_drive
        obs, _, done, info = env.step(issued_action)
        if calibration_rows is not None:
            if rc and spec.rc_action_mode == "12d" and float(issued_action[11]) > 0.0:
                if calibration_rows and calibration_rows[-1] is not None:
                    calibration_rows.append(None)
            else:
                x = extract_11d_static_state(cur_pos, cur_quat, cur_grip)
                y = extract_11d_static_state(
                    obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]
                )
                calibration_rows.append(np.concatenate((x, act_7d[:7], y)).astype(np.float32))
        succ_raw = env._check_success()
        if isinstance(succ_raw, dict):
            if "task" not in succ_raw:
                raise RuntimeError(
                    f"Missing 'task' key in env._check_success() dict on {task_name}: {succ_raw}"
                )
            succ_raw = succ_raw["task"]
        if not isinstance(succ_raw, (bool, np.bool_)):
            raise TypeError(f"Unexpected _check_success() return type on {task_name}: {type(succ_raw)}")
        ep_success = bool(succ_raw)
        bookkeeper.update(env, info, ep_success, step_idx=step)
        if ep_success:
            succeeded = True
            break
        if done:
            break
    g_sign = np.sign(np.asarray(grip_cmd_hist, dtype=np.float64)).astype(np.int8)
    grip_flips = int(np.count_nonzero(g_sign[1:] != g_sign[:-1])) if len(g_sign) > 1 else 0
    grip_chatter = (
        int(np.count_nonzero((g_sign[2:] == g_sign[:-2]) & (g_sign[2:] != g_sign[1:-1])))
        if len(g_sign) > 2
        else 0
    )
    grip_zero_count = int(np.count_nonzero(g_sign == 0))
    import hashlib

    act_arr_f32 = (
        np.ascontiguousarray(np.stack(action_trace_rows, axis=0), dtype=np.float32)
        if action_trace_rows
        else np.zeros((0, 7), dtype=np.float32)
    )
    action_trace_sha256 = hashlib.sha256(act_arr_f32.tobytes()).hexdigest()
    failed_extra: Dict[str, Optional[str]] = {}
    if record_fail:
        failed_trace_rel: Optional[str] = None
        failed_keyframe_rel: Optional[str] = None
        if not succeeded:
            fdir = Path(save_failed_dir)
            base_tag = f"{spec.policy_kind}_{task_name}_seed{ep_seed}"
            dir_ready = False
            try:
                fdir.mkdir(parents=True, exist_ok=True)
                dir_ready = True
            except Exception as _dir_exc:
                print(
                    f"[eval] Failed dir creation warning ({base_tag}): {type(_dir_exc).__name__}", flush=True
                )
            if dir_ready:
                try:
                    ag_end = env.sim.render(width=256, height=256, camera_name=cameras[0])[::-1].copy()
                    wr_end = env.sim.render(width=256, height=256, camera_name="robot0_eye_in_hand")[
                        ::-1
                    ].copy()
                    if fail_keyframes:
                        first_kf = fail_keyframes[0]
                        target_mid = float(step) * 0.5
                        mid_kf = min(fail_keyframes, key=lambda x: abs(float(x[0]) - target_mid))
                        tri = [first_kf, mid_kf, (int(step), ag_end, wr_end)]
                    else:
                        tri = [(int(step), ag_end, wr_end)]
                    cols = [np.concatenate([a, w], axis=0) for _, a, w in tri]
                    strip = np.concatenate(cols, axis=1)
                    kf_name = f"{base_tag}_keyframes.png"
                    kf_tmp = fdir / f".{kf_name}.{os.getpid()}.tmp.png"
                    Image.fromarray(strip).save(kf_tmp, format="PNG")
                    os.replace(kf_tmp, fdir / kf_name)
                    failed_keyframe_rel = kf_name
                except Exception as _kf_exc:
                    print(
                        f"[eval] Failed keyframe save warning ({base_tag}): {type(_kf_exc).__name__}",
                        flush=True,
                    )
                    failed_keyframe_rel = None
                try:
                    tr_name = f"{base_tag}_trace.json"
                    tr_tmp = fdir / f".{tr_name}.{os.getpid()}.tmp"
                    tr_tmp.write_text(
                        json.dumps(
                            {
                                "policy_kind": spec.policy_kind,
                                "task": task_name,
                                "ep_seed": int(ep_seed),
                                "steps": int(step + 1),
                                "substages": dict(bookkeeper.flags),
                                "first_stage_steps": dict(bookkeeper.first_step),
                                "gripper_flips": int(grip_flips),
                                "gripper_chatter_aba": int(grip_chatter),
                                "keyframe_file": failed_keyframe_rel,
                                "trajectory": fail_trace_steps,
                            }
                        ),
                        encoding="utf-8",
                    )
                    os.replace(tr_tmp, fdir / tr_name)
                    failed_trace_rel = tr_name
                except Exception as _tr_exc:
                    print(
                        f"[eval] Failed trace save warning ({base_tag}): {type(_tr_exc).__name__}", flush=True
                    )
                    failed_trace_rel = None
        failed_extra = {"failed_trace_file": failed_trace_rel, "failed_keyframe_file": failed_keyframe_rel}
    return {
        **failed_extra,
        "task": task_name,
        "ep_seed": ep_seed,
        "success": succeeded,
        "steps": step + 1,
        "replan_count": replan_idx,
        "action_trace_sha256": action_trace_sha256,
        "substages": dict(bookkeeper.flags),
        "first_stage_steps": dict(bookkeeper.first_step),
        "gripper_flips": int(grip_flips),
        "gripper_overrides": int(grip_overrides),
        "gripper_chatter_aba": int(grip_chatter),
        "gripper_zero_count": int(grip_zero_count),
        "slow_ms_p50": float(np.median(slow_lat_ms)) if slow_lat_ms else None,
        "fast_ms_p50": float(np.median(fast_lat_ms)) if fast_lat_ms else None,
        "replan_step_ms": [round(x, 3) for x in replan_step_ms] if profile_latency else None,
        "normal_step_ms": [round(x, 3) for x in normal_step_ms] if profile_latency else None,
        "perturb_verified": perturb_verified,
    }


def _make_eval_env_from_manifest(
    manifest: dict,
    task_name: str,
    image_size: int = 256,
    max_steps: Optional[int] = None,
    offscreen: bool = True,
    env_perturb: Optional[dict] = None,
    seed=42,
    purpose: str = "evaluation",
    defer_offscreen: bool = False,
):
    if task_name in RC_HORIZONS:
        if env_perturb:
            raise ValueError("RoboCasa perturbation calibration is unavailable")
        env = create_eval_env(
            task_name, seed, image_size=image_size, offscreen=offscreen and not defer_offscreen, purpose=purpose
        )
        if defer_offscreen and offscreen:
            env.has_offscreen_renderer = True
        return LocalRobotEnv(env)
    import copy
    import robosuite
    import mimicgen

    env_args = manifest["env_args_by_task"][task_name]
    env_kwargs = copy.deepcopy(env_args["env_kwargs"])
    env_kwargs["has_renderer"] = False
    env_kwargs["has_offscreen_renderer"] = bool(offscreen)
    env_kwargs["use_camera_obs"] = False
    env_kwargs["camera_names"] = ["agentview", "robot0_eye_in_hand"]
    env_kwargs["camera_heights"] = image_size
    env_kwargs["camera_widths"] = image_size
    env_kwargs["camera_depths"] = False
    env_kwargs["render_gpu_device_id"] = -1
    env_kwargs["hard_reset"] = True
    if max_steps is not None:
        env_kwargs["horizon"] = max(int(env_kwargs.get("horizon", 0)), int(max_steps))
    exp_kp_val = None
    exp_dr_val = None
    if env_perturb and (
        abs(float(env_perturb.get("kp_scale", 1.0)) - 1.0) > 1e-09
        or abs(float(env_perturb.get("kd_scale", 1.0)) - 1.0) > 1e-09
    ):
        kp_s = float(env_perturb.get("kp_scale", 1.0))
        kd_s = float(env_perturb.get("kd_scale", 1.0))
        cc = env_kwargs.get("controller_configs")

        def _scale_cc(cdict):
            nonlocal exp_kp_val, exp_dr_val
            if isinstance(cdict, dict):
                if abs(kp_s - 1.0) > 1e-09 and "kp" in cdict:
                    kpv = cdict["kp"]
                    cdict["kp"] = (
                        [float(x) * kp_s for x in kpv]
                        if isinstance(kpv, (list, tuple))
                        else float(kpv) * kp_s
                    )
                    exp_kp_val = cdict["kp"]
                if abs(kd_s - 1.0) > 1e-09:
                    drv = cdict.get("damping_ratio", 1.0)
                    cdict["damping_ratio"] = (
                        [float(x) * kd_s for x in drv]
                        if isinstance(drv, (list, tuple))
                        else float(drv) * kd_s
                    )
                    exp_dr_val = cdict["damping_ratio"]
                if "body_parts" in cdict and isinstance(cdict["body_parts"], dict):
                    for sub in cdict["body_parts"].values():
                        _scale_cc(sub)

        if isinstance(cc, list):
            for item in cc:
                _scale_cc(item)
        else:
            _scale_cc(cc)
    env = robosuite.make(env_args["env_name"], **env_kwargs)
    env._caf_expected_kp = exp_kp_val
    env._caf_expected_damping_ratio = exp_dr_val
    return env


@contextmanager
def _slow_load_slot(worker_id, limit_file=Path("/sys/fs/cgroup/memory.max"), lock_root=Path("/tmp")):
    if not sys.platform.startswith("linux") or not limit_file.is_file():
        yield
        return
    raw = limit_file.read_text().strip()
    if raw == "max" or not 0 < int(raw) <= 160 * 1024**3:
        yield
        return
    from caf_vla.ckpt_io import _key_lock

    lane = int(worker_id) % 2
    path = lock_root / f"caf_vla_{os.geteuid()}_slow_load_{lane}.lock"
    start = time.monotonic()
    with _key_lock(path):
        print(
            f"[slow load] worker={worker_id} lane={lane} limit={raw} wait={time.monotonic() - start:.2f}s",
            flush=True,
        )
        yield
    print(f"[slow load] released worker={worker_id} lane={lane}", flush=True)


def _set_egl_device(gpu_id):
    from scripts.cluster import configure_egl_env, resolve_gpu_indices

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible:
        indices = resolve_gpu_indices(visible)
        if "GPU-" in visible:
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(indices)
        target_id = indices[gpu_id]
    else:
        target_id = str(gpu_id)
    configure_egl_env(target_id, os.environ, install_hook=True)


def _eval_slow_identity(path):
    from caf_vla.ckpt_io import saved_result_sha
    from scripts.cluster import sha256_file

    path = Path(path)
    signature = list(_stat_sig(path))
    digest = saved_result_sha(path, signature) or sha256_file(path)
    if signature != list(_stat_sig(path)):
        raise ValueError("Slow checkpoint changed during evaluation")
    return digest, signature


def _worker_slow_identity(job):
    path = Path(job["slow_ckpt"])
    signature = job.get("slow_source_stat")
    if signature is not None and os.environ.get("CAF_FAST_VERIFY", "1") == "1":
        if list(_stat_sig(path)) != signature:
            raise ValueError("Slow checkpoint changed during evaluation")
        return job["slow_ckpt_sha256"]
    from caf_vla.cache_builder import compute_file_sha256

    return compute_file_sha256(str(stage_ckpt_for_load(path)))


def _read_eval_weight(path, expected):
    raw = Path(stage_ckpt_for_load(path)).read_bytes()
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Baseline checkpoint changed during evaluation")
    return raw


def _parallel_eval_worker(job: dict) -> List[dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    torch.set_num_threads(2)
    gpu_id = int(job["gpu_id"])
    _set_egl_device(gpu_id)
    if not job.get("smoke", False):
        from caf_vla.build_pack import _verify_hardware_renderer

        _verify_hardware_renderer(active_context=False)
    enforce_strict_fp32_no_tf32()
    from caf_vla.cache_builder import load_slow_wrapper_from_ckpt

    pack_dir = Path(job["pack_dir"])
    manifest = read_manifest(str(pack_dir))
    if not job.get("allow_non_official_mujoco", False) or job["pool"] in LOCKED_TEST_POOLS:
        verify_simulator(manifest)
    validate_protocol(
        job["pool"],
        job["policy_kind"],
        job["exec_horizon"],
        job["model_seed"],
        job["unlock_test_pool"],
        job["num_episodes"],
        smoke=job.get("smoke", False),
        expect_csdw=job.get("expect_csdw", False),
        eval_seed=job.get("eval_seed", job["model_seed"]),
    )
    lo, hi = SEED_POOLS[job["pool"]]
    if any(t not in manifest["tasks"] or not lo <= s <= hi for t, s in job["episodes"]):
        raise PermissionError("Worker episode outside registered pool")
    fit_stats_file = str(job.get("fit_stats_file") or "fit_stats_singletask.json")
    stats = json.loads(resolve_stats_path(pack_dir, fit_stats_file).read_text(encoding="utf-8"))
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
            raise ValueError("12D eval requires schema_version>=63 with b1_arm_active_only=True")
    normalizer_sha = str(sb["normalizer_sha256"])
    state_encoder = sb["state_encoder"]
    robot_names = tuple(sb["robot_names"])
    policy_kind = job["policy_kind"]
    uses_cmd_slow = policy_kind in ("vla_cmd", "cmd_fresh", "cmd_stale", "spindle", "a2c2")
    expected_slow_target = "cmd" if uses_cmd_slow else "motion"
    slow_ckpt_sha = _worker_slow_identity(job)
    if job.get("slow_ckpt_sha256") != slow_ckpt_sha:
        raise ValueError("Slow checkpoint changed during evaluation")
    eff_eval_seed = int(job.get("eval_seed", job.get("model_seed", 42)))
    torch.manual_seed(eff_eval_seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        local_idx = 0 if job.get("isolated_single_gpu", False) else gpu_id
        torch.cuda.set_device(local_idx)
        device = f"cuda:{local_idx}"
    else:
        device = "cpu"
    with _slow_load_slot(job.get("worker_id", 0)):
        slow_wrapper = load_slow_wrapper_from_ckpt(
            config_yaml=job["config_yaml"],
            ckpt_path=job["slow_ckpt"],
            starvla_root=job["starvla_root"],
            device=device,
            expected_target_type=expected_slow_target,
            expected_use_csdw_weights=job.get("expect_csdw", False),
            forbid_smoke=job["pool"] != "smoke",
            expected_seed=job["slow_seed"],
            expected_manifest_sha256=manifest["manifest_sha256"],
            expected_normalizer_sha256=normalizer_sha,
            num_inference_timesteps_override=job.get("num_inference_timesteps", None),
        )
    worker_actual_n_steps = slow_wrapper.base.action_model.num_inference_timesteps
    validate_euler_steps(job["pool"], worker_actual_n_steps)
    actual_smoke = slow_wrapper.checkpoint_identity.get("smoke_run")
    if actual_smoke is not (job["pool"] == "smoke"):
        raise PermissionError("Slow checkpoint smoke identity mismatch")
    enforce_strict_fp32_no_tf32()
    if bool(job.get("force_no_tf32", False)):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        assert not torch.backends.cuda.matmul.allow_tf32 and (
            not torch.backends.cudnn.allow_tf32
        ), "--force_no_tf32 failed to disable TF32 after slow wrapper load!"
    state_norm = state_encoder.legacy_state11_norm
    act_norm = sb["u_norm"] if uses_cmd_slow else sb["dm_norm"]
    grip_norm = state_encoder.legacy_grip2_norm
    dm_hist_norm = sb["dm_norm"]
    b1_default = NominalMapB1.from_dict(stats["b1"])
    b1_by_task = resolve_b1_by_task(stats, manifest)
    robot_by_task = resolve_robot_by_task(manifest)
    fast_model: Optional[FastCompensator] = None
    res_scale: Optional[ResidualScaleLike] = None
    if policy_kind in ("caf_vla", "caf_stale", "cmd_fresh", "cmd_stale"):
        assert job["fast_ckpt"] is not None, f"Policy {policy_kind} requires --fast_ckpt"
        raw_fast_bytes = _read_eval_weight(job["fast_ckpt"], job.get("fast_ckpt_sha256"))
        f_ckpt = torch.load(io.BytesIO(raw_fast_bytes), map_location="cpu", weights_only=False)
        del raw_fast_bytes
        validate_compensation_checkpoint(f_ckpt, job["pool"], policy_kind, manifest)
        if (
            f_ckpt.get("train_cfg", {}).get("seed") != job["model_seed"]
            or f_ckpt.get("train_cfg", {}).get("slow_seed") != job["slow_seed"]
        ):
            raise ValueError("Fast seed provenance mismatch")
        if job["pool"] in LOCKED_TEST_POOLS and (
            f_ckpt.get("global_step") != f_ckpt["scheduler_total_steps"] or "model_state_dict" not in f_ckpt
        ):
            raise PermissionError("Blind evaluation requires the final fast checkpoint")
        assert "ema_state_dict" in f_ckpt, "Stage-2 checkpoint MUST provide ema_state_dict!"
        if "manifest_sha256" in f_ckpt:
            assert (
                f_ckpt["manifest_sha256"] == manifest["manifest_sha256"]
            ), "Fast ckpt manifest SHA mismatch!"
        if f_ckpt.get("normalizer_sha256"):
            assert (
                f_ckpt["normalizer_sha256"] == normalizer_sha
            ), f"Fast ckpt normalizer_sha256 ({f_ckpt['normalizer_sha256'][:12]}) != {fit_stats_file} ({normalizer_sha[:12]})!"
        if "target_type" in f_ckpt:
            assert (
                f_ckpt["target_type"] == expected_slow_target
            ), f"Fast ckpt target_type='{f_ckpt['target_type']}' != expected '{expected_slow_target}'!"
        expected_fb = "stale" if policy_kind in ("caf_stale", "cmd_stale") else "fresh"
        if "feedback_mode" in f_ckpt:
            assert (
                f_ckpt["feedback_mode"] == expected_fb
            ), f"Fast ckpt feedback_mode='{f_ckpt['feedback_mode']}' != expected '{expected_fb}' for {policy_kind}!"
        if (
            "deepstack_idx" in f_ckpt
            and int(f_ckpt["deepstack_idx"]) != int(slow_wrapper.deepstack.deepstack_idx)
            or (
                f_ckpt.get("visual_tap")
                and str(f_ckpt["visual_tap"]) != str(slow_wrapper.deepstack.visual_tap)
            )
        ):
            from caf_vla.fast_compensator import DeepStackWristExtractor

            slow_wrapper.deepstack = DeepStackWristExtractor(
                slow_wrapper._vis_module,
                image_mean=tuple(slow_wrapper.deepstack.img_mean.flatten().tolist()),
                image_std=tuple(slow_wrapper.deepstack.img_std.flatten().tolist()),
                deepstack_idx=int(f_ckpt.get("deepstack_idx", slow_wrapper.deepstack.deepstack_idx)),
                freeze_all_visual=slow_wrapper.vision_train_mode == "frozen",
                manage_freeze=slow_wrapper.vision_train_mode != "full",
                visual_tap=str(f_ckpt.get("visual_tap", slow_wrapper.deepstack.visual_tap)),
            ).to(device)
        if "deepstack_idx" in f_ckpt:
            assert int(f_ckpt["deepstack_idx"]) == int(
                slow_wrapper.deepstack.deepstack_idx
            ), f"Fast ckpt deepstack_idx={f_ckpt['deepstack_idx']} != online {slow_wrapper.deepstack.deepstack_idx}!"
        if f_ckpt.get("visual_tap"):
            assert str(f_ckpt["visual_tap"]) == str(
                slow_wrapper.deepstack.visual_tap
            ), f"Fast ckpt visual_tap='{f_ckpt['visual_tap']}' != online '{slow_wrapper.deepstack.visual_tap}'!"
        if f_ckpt.get("visual_source_v1") or f_ckpt.get("deepstack_visual_sha256"):
            require_online_visual(
                slow_wrapper.deepstack, slow_ckpt_sha, (f_ckpt, "deepstack_visual_sha256"),
            )
        if job.get("pool") in LOCKED_TEST_POOLS:
            assert not bool(
                f_ckpt.get("ignore_c1_for_debug", False)
            ), "Refusing to evaluate ignore_c1_for_debug=True checkpoint on locked final test pool!"
            assert not bool(
                f_ckpt.get("oof_2fold_stitched", False)
            ), "Refusing to evaluate banned 2-Fold OOF checkpoint on locked final test pool!"
            assert bool(
                f_ckpt.get("slow_ckpt_sha256", "")
            ), "Locked final test pool requires non-empty slow_ckpt_sha256 binding in fast checkpoint!"
        if "train_horizon" in f_ckpt:
            assert int(job["exec_horizon"]) <= int(
                f_ckpt["train_horizon"]
            ), f"exec_horizon={job['exec_horizon']} exceeds fast ckpt train_horizon={f_ckpt['train_horizon']}!"
        if f_ckpt.get("slow_ckpt_sha256"):
            assert (
                f_ckpt["slow_ckpt_sha256"] == slow_ckpt_sha
            ), "Fast ckpt slow_ckpt_sha256 mismatch -- fast head paired with wrong slow backbone checkpoint!"
        online_n_steps = int(slow_wrapper.base.action_model.num_inference_timesteps)
        online_act_dtype = str(next(slow_wrapper.base.action_model.parameters()).dtype)
        ev_cfg_online = slow_wrapper.base.config.get("eval", None)
        require_fp32_proto = (
            bool(ev_cfg_online.get("action_expert_fp32", False)) if ev_cfg_online is not None else False
        )
        if require_fp32_proto:
            if (
                f_ckpt.get("anchor_num_inference_timesteps") is None
                or f_ckpt.get("anchor_action_param_dtype") is None
            ):
                raise RuntimeError(
                    "action_expert_fp32=True requires non-null anchor_num_inference_timesteps & anchor_action_param_dtype in Fast checkpoint!"
                )
        if f_ckpt.get("anchor_num_inference_timesteps") is not None:
            assert (
                int(f_ckpt["anchor_num_inference_timesteps"]) == online_n_steps
            ), f"Anchor/Eval ODE step mismatch! Fast ckpt trained on N={f_ckpt['anchor_num_inference_timesteps']}, online slow model running N={online_n_steps}!"
        if f_ckpt.get("anchor_action_param_dtype") is not None and device.startswith("cuda"):
            assert (
                str(f_ckpt["anchor_action_param_dtype"]) == online_act_dtype
            ), f"Anchor/Eval ActionModel dtype mismatch! Fast ckpt trained on {f_ckpt['anchor_action_param_dtype']}, online slow model loaded as {online_act_dtype}!"
        if "residual_target_mode" in f_ckpt:
            rmode = f_ckpt["residual_target_mode"]
            if uses_cmd_slow:
                assert (
                    rmode == "cmd_pred"
                ), f"{policy_kind} requires residual_target_mode='cmd_pred', got '{rmode}'"
            else:
                assert rmode in ("r_gt", "r_pred"), f"{policy_kind} requires r_gt/r_pred, got '{rmode}'"
        if int(f_ckpt.get("schema_version", 0)) >= 6:
            for req_k in (
                "manifest_sha256",
                "target_type",
                "feedback_mode",
                "train_horizon",
                "deepstack_idx",
            ):
                assert req_k in f_ckpt, f"schema_version>=6 checkpoint missing required key '{req_k}'!"
        if int(f_ckpt.get("schema_version", 0)) >= 7:
            for req_k in ("normalizer_sha256", "visual_tap", "robot_names"):
                assert req_k in f_ckpt, f"schema_version>=7 checkpoint missing required key '{req_k}'!"
        f_cfg = FastCompensatorConfig(**f_ckpt["cfg"])
        fast_model = FastCompensator(f_cfg)
        sd_ema = f_ckpt["ema_state_dict"]
        for bname in ("role_sa_mask", "free_bound_std_t"):
            expected_buf = getattr(fast_model, bname, None)
            if expected_buf is not None:
                assert bname in sd_ema, f"checkpoint missing persistent buffer '{bname}'!"
                assert torch.equal(
                    expected_buf.cpu(), sd_ema[bname].cpu()
                ), f"Checkpoint/config buffer mismatch on '{bname}'!"
        fast_model.load_state_dict(sd_ema, strict=True)
        fast_model = fast_model.to(device=device, dtype=torch.float32)
        fast_model.eval()
        res_scale = residual_scale_from_dict(f_ckpt["residual_scale"])
        tau_raw = f_ckpt.get("free_bound_raw_cmd")
        if tau_raw is not None:
            assert fast_model.free_bound_std_t is not None
            sig_np = (
                np.asarray(res_scale.sigma_by_robot, dtype=np.float64)
                if isinstance(res_scale, PerRobotResidualScale6D)
                else np.asarray(res_scale.sigma, dtype=np.float64)
            )
            assert np.all(np.isfinite(sig_np) & (sig_np > 0.0))
            np.testing.assert_allclose(
                fast_model.free_bound_std_t.detach().cpu().numpy() * sig_np,
                np.asarray(tau_raw, dtype=np.float64),
                rtol=1e-05,
                atol=1e-06,
            )
    expected_mujoco = "3.2.6" if int(manifest["num_views"]) == 3 else "2.3.2"
    space_adapter_by_robot: Dict[str, SPACEAdapter] = {}
    space_adapter_default: Optional[SPACEAdapter] = None
    space_calib_robot_tag: Optional[str] = None
    if policy_kind == "space_style":
        import hashlib

        assert job["space_calib_json"] is not None, "space_style requires --space_calib_json!"
        raw_sp_bytes = Path(job["space_calib_json"]).read_bytes()
        actual_sp_sha_w = hashlib.sha256(raw_sp_bytes).hexdigest()
        if job.get("space_calib_sha256"):
            assert (
                actual_sp_sha_w == job["space_calib_sha256"]
            ), f"Concurrent space_calib_json modification detected! worker={actual_sp_sha_w[:12]} vs main={str(job['space_calib_sha256'])[:12]}"
        sp_meta = json.loads(raw_sp_bytes.decode("utf-8"))
        assert "manifest_sha256" in sp_meta and str(sp_meta["manifest_sha256"]) == str(
            manifest["manifest_sha256"]
        ), f"SPACE calib missing or mismatched manifest_sha256: {sp_meta.get('manifest_sha256')} != {manifest['manifest_sha256']}!"
        if not bool(job.get("allow_non_official_mujoco", False)):
            if sp_meta.get("mujoco_version") != expected_mujoco:
                raise ValueError("SPACE calibration simulator version mismatch")
        if "by_robot" in sp_meta and isinstance(sp_meta["by_robot"], dict):
            for rname, rmeta in sp_meta["by_robot"].items():
                if manifest.get("num_views") == 3 and rmeta.get("calibration_split") != "A":
                    raise ValueError("SPACE RoboCasa calibration must use split A")
                space_adapter_by_robot[str(rname)] = SPACEAdapter(
                    W0=np.asarray(rmeta["W0"], dtype=np.float64),
                    b0=np.asarray(rmeta["b0"], dtype=np.float64),
                    output_max=np.asarray(rmeta["output_max"], dtype=np.float64),
                    mu=float(job["space_mu"] if job["space_mu"] is not None else rmeta.get("mu", 0.2)),
                    use_nlms=job["space_use_nlms"],
                )
        else:
            if manifest.get("num_views") == 3 and sp_meta.get("calibration_split") != "A":
                raise ValueError("SPACE RoboCasa calibration must use split A")
            space_calib_robot_tag = sp_meta.get("robot", None)
            space_adapter_default = SPACEAdapter(
                W0=np.asarray(sp_meta["W0"], dtype=np.float64),
                b0=np.asarray(sp_meta["b0"], dtype=np.float64),
                output_max=np.asarray(sp_meta["output_max"], dtype=np.float64),
                mu=float(job["space_mu"] if job["space_mu"] is not None else sp_meta.get("mu", 0.2)),
                use_nlms=job["space_use_nlms"],
            )
    horizon_map = (
        MIMICGEN_OFFICIAL_EVAL_MAX_STEPS
        if job.get("use_official_horizons", False)
        or len(manifest.get("tasks", [])) > 3
        or int(manifest.get("n_fit_per_task", 0)) == 100
        else MIMICGEN_EVAL_MAX_STEPS
    )
    if manifest.get("num_views") == 3:
        horizon_map = RC_HORIZONS
    spec = EvalPolicySpec(
        policy_kind=policy_kind,
        rc_action_mode=job["rc_action_mode"],
        exec_horizon=int(job["exec_horizon"]),
        action_horizon=16,
        model_seed=int(job["model_seed"]),
        eval_seed=eff_eval_seed,
        force_slow_gripper=bool(job.get("force_slow_gripper", False)),
        override_q_value=job.get("override_q_value", None),
        force_anchor_wrist=bool(job.get("force_anchor_wrist", False)),
        disable_rcwr_delta=bool(job.get("disable_rcwr_delta", False)),
        disable_plan_kv_delta=bool(job.get("disable_plan_kv_delta", False)),
        fast_obs_delay_steps=int(job.get("fast_obs_delay_steps", 0)),
        force_anchor_proprio=bool(job.get("force_anchor_proprio", False)),
        override_paired_gain=job.get("override_paired_gain", None),
        env_perturb=job.get("env_perturb", None),
        gripper_hysteresis=float(job.get("gripper_hysteresis", 0.0)),
    )
    swap_b1_meta = (
        json.loads(Path(job["swap_b1_json"]).read_text(encoding="utf-8")) if job.get("swap_b1_json") else None
    )
    swap_b1_nom_meta = (
        json.loads(Path(job["swap_b1_nominal_json"]).read_text(encoding="utf-8"))
        if job.get("swap_b1_nominal_json")
        else None
    )
    results = []
    by_task: Dict[str, List[int]] = {}
    for tname, ep_s in job["episodes"]:
        by_task.setdefault(tname, []).append(ep_s)
    if policy_kind == "space_style":
        for task_name in by_task:
            task_robot = robot_by_task.get(task_name, "Panda")
            if space_adapter_by_robot:
                assert (
                    task_robot in space_adapter_by_robot
                ), f"SPACE calibration missing robot '{task_robot}' for task '{task_name}'!"
            elif space_calib_robot_tag is not None:
                assert (
                    space_calib_robot_tag == task_robot
                ), f"Single-robot SPACE calibration for '{space_calib_robot_tag}' cannot be silently reused on '{task_robot}' ({task_name})!"
    worker_actual_act_dtype = str(next(slow_wrapper.base.action_model.parameters()).dtype)
    worker_actual_allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32)
    worker_actual_matmul_prec = (
        str(torch.get_float32_matmul_precision())
        if hasattr(torch, "get_float32_matmul_precision")
        else "highest"
    )
    wid = int(job.get("worker_id", 0))
    total_assigned = len(job["episodes"])
    worker_gl_renderer: Optional[str] = None
    baseline_bytes = None
    for task_name, ep_seeds in by_task.items():
        assert (
            task_name in horizon_map
        ), f"Guard: Unknown task '{task_name}' missing from official horizon_map!"
        max_steps = int(horizon_map[task_name])
        env = None
        task_b1 = b1_by_task.get(task_name, b1_default)
        task_robot = robot_by_task.get(task_name, "Panda")
        task_swap_b1 = None
        task_swap_s_ctrl = None
        task_swap_b_old_cal = None
        task_swap_b_new_cal = None
        if swap_b1_meta is not None:
            assert policy_kind in (
                "caf_vla",
                "caf_stale",
                "vla_motion",
            ), f"swap_b1_json invalid for policy_kind={policy_kind}"
            assert str(swap_b1_meta.get("manifest_sha256")) == str(
                manifest["manifest_sha256"]
            ), "swap_b1 manifest mismatch!"
            if not bool(job.get("allow_non_official_mujoco", False)):
                assert (
                    swap_b1_meta.get("mujoco_version") == expected_mujoco
                ), f"swap_b1 bad mujoco_version={swap_b1_meta.get('mujoco_version')}"
            assert swap_b1_meta.get("robot") in (
                None,
                task_robot,
            ), f"swap_b1 robot mismatch: {swap_b1_meta.get('robot')} != {task_robot}"
            _allowed_cal_tasks = set(manifest.get("tasks", [task_name])) | {task_name}
            if swap_b1_meta.get("calib_task") is not None:
                assert (
                    swap_b1_meta["calib_task"] in _allowed_cal_tasks
                ), f"swap_b1 calib_task mismatch: {swap_b1_meta.get('calib_task')} not in {_allowed_cal_tasks}"
            if swap_b1_meta.get("kp_scale") is not None:
                _env_kp = float((spec.env_perturb or {}).get("kp_scale", 1.0))
                assert (
                    abs(float(swap_b1_meta["kp_scale"]) - _env_kp) < 1e-06
                ), f"swap_b1 kp_scale mismatch: calib={swap_b1_meta['kp_scale']} vs env_perturb={_env_kp}"
            assert (
                int(swap_b1_meta.get("ols_rank", 0)) == 7
            ), f"Invalid swap_b1 ols_rank: {swap_b1_meta.get('ols_rank')}"
            W_new = np.asarray(swap_b1_meta["W0"], dtype=np.float64)
            b_new = np.asarray(swap_b1_meta["b0"], dtype=np.float64)
            sc_new = np.asarray(swap_b1_meta["output_max"], dtype=np.float64)
            assert np.linalg.cond(W_new) < 1000.0, f"Ill-conditioned new W_new: cond={np.linalg.cond(W_new)}"
            A_new = W_new / sc_new[None, :]
            task_swap_b1 = NominalMapB1(A=A_new, b=b_new)
            if swap_b1_nom_meta is not None:
                assert str(swap_b1_nom_meta.get("manifest_sha256")) == str(
                    manifest["manifest_sha256"]
                ), "swap_b1_nominal manifest mismatch!"
                nom_entry = (
                    swap_b1_nom_meta["by_robot"][task_robot]
                    if "by_robot" in swap_b1_nom_meta
                    else swap_b1_nom_meta
                )
                assert nom_entry.get("robot") in (
                    None,
                    task_robot,
                ), f"swap_b1_nom robot mismatch: {nom_entry.get('robot')} != {task_robot}"
                if not bool(job.get("allow_non_official_mujoco", False)):
                    assert (
                        nom_entry.get("mujoco_version", swap_b1_nom_meta.get("mujoco_version")) == expected_mujoco
                    ), "swap_b1_nom mujoco mismatch!"
                np.testing.assert_allclose(
                    sc_new, np.asarray(nom_entry["output_max"], dtype=np.float64), rtol=1e-06, atol=1e-08
                )
                W_old = np.asarray(nom_entry["W0"], dtype=np.float64)
                b_old = np.asarray(nom_entry["b0"], dtype=np.float64)
                assert (
                    np.linalg.cond(W_old) < 1000.0
                ), f"Ill-conditioned nominal W_old: cond={np.linalg.cond(W_old)}"
                if np.array_equal(W_new, W_old) and np.array_equal(b_new, b_old):
                    task_swap_b1 = None
                    task_swap_s_ctrl = None
                    task_swap_b_old_cal = None
                    task_swap_b_new_cal = None
                else:
                    task_swap_s_ctrl = W_new @ np.linalg.inv(W_old)
                    task_swap_b_old_cal = b_old.astype(np.float32)
                    task_swap_b_new_cal = b_new.astype(np.float32)
            else:
                assert task_b1 is not None, "swap_b1_json requires swap_b1_nominal_json or base NominalMapB1!"
                A_old = np.asarray(task_b1.A, dtype=np.float64)
                assert (
                    np.linalg.cond(A_old) < 10000.0
                ), f"Ill-conditioned base B1 A_old: cond={np.linalg.cond(A_old)}"
                task_swap_s_ctrl = A_new @ np.linalg.inv(A_old)
            if task_swap_s_ctrl is not None:
                assert np.isfinite(
                    task_swap_s_ctrl
                ).all(), "Non-finite Swap-B1 stiffness ratio matrix S_ctrl!"
        task_space = (
            space_adapter_by_robot[task_robot]
            if policy_kind == "space_style" and task_robot in space_adapter_by_robot
            else space_adapter_default
        )
        task_tracker = (
            PassiveSE3Tracker(b1=task_b1, context_tag="pilot1_diagnostic")
            if policy_kind == "vla_motion_track"
            else None
        )
        baseline = None
        if policy_kind in ("spindle", "a2c2"):
            if baseline_bytes is None:
                baseline_bytes = _read_eval_weight(job["fast_ckpt"], job["fast_ckpt_sha256"])
            path = io.BytesIO(baseline_bytes)
            if policy_kind == "spindle":
                from caf_vla.spindle import Spindle

                req_sp_mode = str(job.get("spindle_expected_mode") or "auto")
                if req_sp_mode == "auto":
                    exp_sp_mode = "offline_pack" if (Path(job["fast_ckpt"]).parent.name == "offline") else "online_split_a"
                else:
                    exp_sp_mode = req_sp_mode
                baseline = Spindle.load(
                    path,
                    task_robot,
                    slow_ckpt_sha,
                    device,
                    forbid_smoke=job["pool"] != "smoke",
                    expected_mode=exp_sp_mode,
                )
            else:
                from caf_vla.a2c2_adapter import A2C2Adapter, frozen_encoder

                baseline = (
                    A2C2Adapter.load(
                        path, manifest["manifest_sha256"], slow_ckpt_sha, device,
                        num_inference_timesteps=worker_actual_n_steps,
                        forbid_smoke=job["pool"] != "smoke",
                        require_final=job["pool"] in LOCKED_TEST_POOLS,
                    ),
                    frozen_encoder(device),
                )
        try:
            if task_name not in RC_HORIZONS:
                env = _make_eval_env_from_manifest(
                    manifest,
                    task_name,
                    image_size=256,
                    max_steps=max_steps,
                    offscreen=True,
                    env_perturb=spec.env_perturb,
                )
            for ep_s in ep_seeds:
                if task_name in RC_HORIZONS:
                    if env is not None:
                        env.close()
                        env = None
                    env = _make_eval_env_from_manifest(
                        manifest, task_name, max_steps=max_steps, seed=ep_s, env_perturb=spec.env_perturb,
                        defer_offscreen=True,
                    )
                res = run_single_episode_lockstep(
                    env=env,
                    task_name=task_name,
                    ep_seed=ep_s,
                    max_steps=max_steps,
                    spec=spec,
                    slow_wrapper=slow_wrapper,
                    state_norm=state_norm,
                    act_norm=act_norm,
                    grip_norm=grip_norm,
                    dm_hist_norm=dm_hist_norm,
                    b1=task_b1,
                    fast_model=fast_model,
                    residual_scale=res_scale,
                    space_adapter=task_space,
                    motion_tracker=task_tracker,
                    device=device,
                    profile_latency=bool(job["profile_latency"]),
                    state_encoder=state_encoder,
                    robot_name=task_robot,
                    robot_names=robot_names,
                    swap_b1=task_swap_b1,
                    swap_s_ctrl=task_swap_s_ctrl,
                    swap_b_old_cal=task_swap_b_old_cal,
                    swap_b_new_cal=task_swap_b_new_cal,
                    save_failed_dir=job.get("save_failed_dir"),
                    baseline=baseline,
                )
                res["actual_smoke_run"] = actual_smoke
                res["actual_num_inference_timesteps"] = worker_actual_n_steps
                res["actual_action_param_dtype"] = worker_actual_act_dtype
                res["actual_allow_tf32"] = worker_actual_allow_tf32
                res["actual_float32_matmul_precision"] = worker_actual_matmul_prec
                if (worker_gl_renderer is None or task_name in RC_HORIZONS) and (
                    not job.get("smoke", False)
                ) and hasattr(env, "sim"):
                    from caf_vla.build_pack import _verify_hardware_renderer

                    _, worker_gl_renderer = _verify_hardware_renderer(active_context=True)
                if worker_gl_renderer is not None:
                    res["actual_gl_renderer"] = worker_gl_renderer
                results.append(res)
                if wid == 0 and (len(results) % 10 == 0 or len(results) == total_assigned):
                    sr_so_far = float(np.mean([r["success"] for r in results])) * 100.0
                    print(
                        f"[eval w0] {len(results)}/{total_assigned} eps ({task_name}) running_sr={sr_so_far:.1f}%",
                        flush=True,
                    )
        finally:
            if env is not None:
                env.close()
    return results


def _eval_worker_timeout():
    raw = os.environ.get("CAF_EVAL_WORKER_TIMEOUT_SEC", "").strip()
    seconds = float(raw or 0)
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("CAF_EVAL_WORKER_TIMEOUT_SEC must be finite and non-negative")
    return max(60.0, seconds) if seconds else None


def _wait_for_eval_workers(procs, timeout_sec):
    deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
    remaining = {wi: (gpu, proc) for wi, gpu, proc in procs}
    while remaining:
        failed = []
        for wi, (gpu, proc) in list(remaining.items()):
            rc = proc.poll()
            if rc is not None:
                remaining.pop(wi)
                if rc != 0:
                    failed.append((wi, gpu, rc))
        if failed:
            return failed
        if remaining and deadline is not None and time.monotonic() > deadline:
            return [(wi, gpu, "timeout") for wi, (gpu, _) in remaining.items()]
        if remaining:
            time.sleep(0.5)
    return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default=None)
    parser.add_argument("--pack_dir", type=str, required=True)
    parser.add_argument("--slow_ckpt", type=str, default=None)
    parser.add_argument("--fast_ckpt", type=str, default=None)
    parser.add_argument("--space_calib_json", type=str, default=None)
    parser.add_argument("--space_mu", type=float, default=None)
    parser.add_argument("--space_use_nlms", action="store_true")
    parser.add_argument("--space_offline_b1_init", action="store_true")
    parser.add_argument("--slow_seed", type=int)
    parser.add_argument("--rc_action_mode", default="12d", choices=("7d", "12d"))
    parser.add_argument("--prescreen_pilot2b_out_dir", type=str, default=None)
    parser.add_argument("--pilot2b_scan", type=int, default=400)
    parser.add_argument("--pilot2b_select", type=int, default=50)
    parser.add_argument("--policy_kind", type=str, default="caf_vla", choices=POLICY_KINDS)
    parser.add_argument("--exec_horizon", type=int, default=8)
    parser.add_argument("--pool", type=str, choices=tuple(SEED_POOLS), default="dev")
    parser.add_argument("--use_official_horizons", action="store_true")
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--custom_seeds_json", type=str, default=None)
    parser.add_argument("--unlock_test_pool", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--expect_csdw", action="store_true")
    parser.add_argument("--tasks", type=str, nargs="*", default=None)
    parser.add_argument("--gpus", type=str, default="0,1")
    parser.add_argument("--workers_per_gpu", type=int, default=2)
    parser.add_argument("--model_seed", type=int, default=42)
    parser.add_argument("--eval_seed", type=int, default=None)
    parser.add_argument("--force_slow_gripper", action="store_true")
    parser.add_argument("--override_q_value", type=float, default=None)
    parser.add_argument("--force_anchor_wrist", action="store_true")
    parser.add_argument("--disable_rcwr_delta", action="store_true")
    parser.add_argument("--disable_plan_kv_delta", action="store_true")
    parser.add_argument("--fast_obs_delay_steps", type=int, default=0)
    parser.add_argument("--force_anchor_proprio", action="store_true")
    parser.add_argument("--override_paired_gain", type=float, default=None)
    parser.add_argument("--perturb_kp_scale", type=float, default=1.0)
    parser.add_argument("--perturb_kd_scale", type=float, default=1.0)
    parser.add_argument("--perturb_friction_scale", type=float, default=1.0)
    parser.add_argument("--perturb_mass_scale", type=float, default=1.0)
    parser.add_argument("--swap_b1_json", type=str, default=None)
    parser.add_argument("--swap_b1_nominal_json", type=str, default=None)
    parser.add_argument("--gripper_hysteresis", type=float, default=0.0)
    parser.add_argument("--allow_non_official_mujoco", action="store_true")
    parser.add_argument("--fit_stats_file", type=str, default=None)
    parser.add_argument("--num_inference_timesteps", type=int, default=None)
    parser.add_argument("--profile_latency", action="store_true")
    parser.add_argument("--force_no_tf32", action="store_true")
    parser.add_argument(
        "--spindle_expected_mode",
        type=str,
        choices=("auto", "online_split_a", "offline_pack"),
        default="auto",
    )
    parser.add_argument("--out_json", type=str, default=None)
    parser.add_argument("--save_failed_dir", type=str, default=None)
    parser.add_argument("--_worker_job_json", type=str, default=None)
    parser.add_argument("--_worker_out_json", type=str, default=None)
    parser.add_argument(
        "--starvla_root", type=str, default=os.environ.get("STARVLA_ROOT", "third_party/starVLA")
    )
    args = parser.parse_args()
    if args._worker_job_json is not None:
        assert args._worker_out_json is not None
        job = json.loads(Path(args._worker_job_json).read_text(encoding="utf-8"))
        recs = _parallel_eval_worker(job)
        Path(args._worker_out_json).write_text(json.dumps(recs), encoding="utf-8")
        return
    args.eval_seed = int(args.model_seed if args.eval_seed is None else args.eval_seed)
    verify_seed_pools_disjoint()
    validate_protocol(
        args.pool,
        args.policy_kind,
        args.exec_horizon,
        args.model_seed,
        args.unlock_test_pool,
        args.num_episodes,
        bool(args.custom_seeds_json),
        smoke=args.smoke,
        expect_csdw=args.expect_csdw,
        eval_seed=args.eval_seed,
    )
    args.slow_seed = args.model_seed if args.slow_seed is None else args.slow_seed
    if args.slow_seed not in ((42, 43, 44) if args.policy_kind == "caf_vla" else (42,)):
        raise ValueError("Invalid slow seed")
    _set_egl_device(int(args.gpus.split(",")[0]))
    enforce_strict_fp32_no_tf32()
    manifest = read_manifest(args.pack_dir)
    if not args.allow_non_official_mujoco or args.pool in LOCKED_TEST_POOLS:
        verify_simulator(manifest)
    is_rc_pack = int(manifest.get("num_views", 2)) == 3
    eff_rc_action_mode = args.rc_action_mode if is_rc_pack else "7d"
    if int(manifest["action_dim"]) != (int(eff_rc_action_mode[:-1]) if is_rc_pack else 7):
        raise ValueError("Pack action width does not match evaluation action mode")
    args.rc_action_mode = eff_rc_action_mode
    if args.pool.startswith(("mg12_", "rc24_")) and args.pool.startswith("rc24_") != (
        manifest.get("num_views") == 3
    ):
        raise ValueError("Pool and benchmark disagree")
    if args.pool in LOCKED_TEST_POOLS and (
        args.num_inference_timesteps not in (None, 4) or args.allow_non_official_mujoco
    ):
        raise PermissionError("Locked protocol requires the official simulator and four Euler steps")
    tasks = args.tasks if args.tasks else list(manifest["tasks"])
    assert args.num_episodes > 0, "--num_episodes must be > 0!"
    assert len(tasks) == len(set(tasks)), f"Duplicate tasks detected: {tasks}"
    if not tasks or not set(tasks).issubset(manifest["tasks"]):
        raise ValueError("Expected non-empty task subset from supplied manifest")
    if args.num_inference_timesteps is not None:
        assert (
            int(args.num_inference_timesteps) > 0
        ), f"--num_inference_timesteps must be > 0, got {args.num_inference_timesteps}!"
    if args.prescreen_pilot2b_out_dir is not None:
        out_2b = Path(args.prescreen_pilot2b_out_dir)
        out_2b.mkdir(parents=True, exist_ok=True)
        interior_map, border_map = ({}, {})
        for t in tasks:
            env = _make_eval_env_from_manifest(manifest, t, image_size=256)
            try:
                res_2b = prescreen_pilot2b_border_seeds(
                    env, t, n_scan=args.pilot2b_scan, n_select_each=args.pilot2b_select
                )
                interior_map[t] = res_2b["interior_seeds"]
                border_map[t] = res_2b["border_seeds"]
            finally:
                env.close()
        (out_2b / "pilot2b_interior.json").write_text(json.dumps(interior_map, indent=2), encoding="utf-8")
        (out_2b / "pilot2b_border.json").write_text(json.dumps(border_map, indent=2), encoding="utf-8")
        print(f"[eval] Saved Pilot 2B seed maps for {tasks} -> {out_2b}", flush=True)
        return
    assert (
        args.config_yaml is not None and args.slow_ckpt is not None and (args.out_json is not None)
    ), "--config_yaml, --slow_ckpt, and --out_json are required for evaluation!"
    from omegaconf import OmegaConf

    cfg_eval_yaml = OmegaConf.load(args.config_yaml)
    resolved_fit_stats = str(
        args.fit_stats_file
        if args.fit_stats_file is not None
        else cfg_eval_yaml.datasets.vla_data.get("fit_stats_file", "fit_stats.json")
    )
    robot_by_task = resolve_robot_by_task(manifest)
    stats_main = json.loads(
        resolve_stats_path(Path(args.pack_dir), resolved_fit_stats).read_text(encoding="utf-8")
    )
    space_calib_path = args.space_calib_json
    space_calibration_mode = None
    space_calib_sha = None
    if args.policy_kind == "space_style":
        if space_calib_path is None:
            space_calib_path = str(Path(args.out_json).with_suffix(".space_calib.json"))
        if os.path.exists(space_calib_path):
            sp_bytes = Path(space_calib_path).read_bytes()
            existing_sp = json.loads(sp_bytes.decode("utf-8"))
            space_calibration_mode = existing_sp.get("calibration_mode", "online_unloaded")
            if args.space_offline_b1_init and space_calibration_mode != "offline_b1":
                raise ValueError("Existing SPACE calibration file does not match --space_offline_b1_init")
            if (not args.space_offline_b1_init) and space_calibration_mode != "online_unloaded":
                raise ValueError("Existing SPACE calibration file does not match online_unloaded mode")
            space_calib_sha = hashlib.sha256(sp_bytes).hexdigest()
        if not os.path.exists(space_calib_path):
            omax = np.asarray(manifest["output_max"], dtype=np.float64)
            mu_val = float(args.space_mu if args.space_mu is not None else 0.2)
            manifest_tasks = list(manifest["tasks"])
            uniq_robots = sorted({robot_by_task[t] for t in manifest_tasks})
            try:
                import mujoco as _mj_sp

                _mj_sp_v = getattr(_mj_sp, "__version__", None)
            except Exception:
                _mj_sp_v = None
            if args.space_offline_b1_init:
                b1_by_task_sp = resolve_b1_by_task(stats_main, manifest)
                space_calibration_mode = "offline_b1"
                if len(uniq_robots) == 1:
                    calib_task = manifest_tasks[0]
                    _, sp_meta = SPACEAdapter.from_nominal_b1(
                        b1_by_task_sp[calib_task],
                        output_max=omax,
                        mu=mu_val,
                        use_nlms=args.space_use_nlms,
                    )
                    sp_meta["robot"] = uniq_robots[0]
                    sp_meta["calib_task"] = calib_task
                    sp_meta["calibration_split"] = "A" if calib_task in RC_HORIZONS else "mg"
                    sp_meta["manifest_sha256"] = manifest["manifest_sha256"]
                    sp_meta["mujoco_version"] = _mj_sp_v
                else:
                    by_rob = {}
                    for rname in uniq_robots:
                        calib_task = next((t for t in manifest_tasks if robot_by_task[t] == rname))
                        _, rmeta = SPACEAdapter.from_nominal_b1(
                            b1_by_task_sp[calib_task],
                            output_max=omax,
                            mu=mu_val,
                            use_nlms=args.space_use_nlms,
                        )
                        rmeta["robot"] = rname
                        rmeta["calib_task"] = calib_task
                        rmeta["calibration_split"] = "A" if calib_task in RC_HORIZONS else "mg"
                        by_rob[rname] = rmeta
                    sp_meta = {
                        "calibration_mode": "offline_b1",
                        "by_robot": by_rob,
                        "mu": mu_val,
                        "robots": uniq_robots,
                        "manifest_sha256": manifest["manifest_sha256"],
                        "mujoco_version": _mj_sp_v,
                    }
            elif len(uniq_robots) == 1:
                space_calibration_mode = "online_unloaded"
                calib_task = manifest_tasks[0]
                _, sp_meta = SPACEAdapter.fit_from_unloaded_calibration(
                    env_factory=lambda ct=calib_task: _make_eval_env_from_manifest(
                        manifest, ct, image_size=256, offscreen=False, purpose="calibration"
                    ),
                    output_max=omax,
                    mu=mu_val,
                    use_nlms=args.space_use_nlms,
                    seed=2026,
                )
                sp_meta["calibration_mode"] = "online_unloaded"
                sp_meta["robot"] = uniq_robots[0]
                sp_meta["calib_task"] = calib_task
                sp_meta["calibration_split"] = "A" if calib_task in RC_HORIZONS else "mg"
                sp_meta["manifest_sha256"] = manifest["manifest_sha256"]
                sp_meta["mujoco_version"] = _mj_sp_v
            else:
                space_calibration_mode = "online_unloaded"
                by_rob = {}
                for r_idx, rname in enumerate(uniq_robots):
                    calib_task = next((t for t in manifest_tasks if robot_by_task[t] == rname))
                    _, rmeta = SPACEAdapter.fit_from_unloaded_calibration(
                        env_factory=lambda ct=calib_task: _make_eval_env_from_manifest(
                            manifest, ct, image_size=256, offscreen=False, purpose="calibration"
                        ),
                        output_max=omax,
                        mu=mu_val,
                        use_nlms=args.space_use_nlms,
                        seed=2026 + 100 * r_idx,
                    )
                    rmeta["calibration_mode"] = "online_unloaded"
                    rmeta["robot"] = rname
                    rmeta["calib_task"] = calib_task
                    rmeta["calibration_split"] = "A" if calib_task in RC_HORIZONS else "mg"
                    by_rob[rname] = rmeta
                sp_meta = {
                    "calibration_mode": "online_unloaded",
                    "by_robot": by_rob,
                    "mu": mu_val,
                    "robots": uniq_robots,
                    "manifest_sha256": manifest["manifest_sha256"],
                    "mujoco_version": _mj_sp_v,
                }
            Path(space_calib_path).parent.mkdir(parents=True, exist_ok=True)
            Path(space_calib_path).write_text(json.dumps(sp_meta, indent=2), encoding="utf-8")
            print(
                f"[eval] Calibrated & saved SPACE ({space_calibration_mode}, {uniq_robots}) -> {space_calib_path}",
                flush=True,
            )
    all_ep_pairs: List[Tuple[str, int]] = []
    if args.custom_seeds_json:
        seed_map = json.loads(Path(args.custom_seeds_json).read_text(encoding="utf-8"))
        for t in tasks:
            valid_seeds = validate_custom_seeds_for_pool(
                seed_map[t], pool_name=args.pool, unlock_test_pool=args.unlock_test_pool
            )
            for s in valid_seeds:
                all_ep_pairs.append((t, s))
    else:
        seeds = get_disjoint_seed_pool(
            args.pool, num_episodes=args.num_episodes, unlock_test_pool=args.unlock_test_pool
        )
        for t in tasks:
            for s in seeds:
                all_ep_pairs.append((t, s))
    slow_ckpt_sha, slow_source_stat = _eval_slow_identity(args.slow_ckpt)
    fast_ckpt_sha = None
    resolved_fast_cfg = None
    fast_ckpt_train_cfg = None
    fast_ckpt_c1_provenance = None
    if (
        args.policy_kind in ("a2c2", "spindle", "caf_vla", "caf_stale", "cmd_fresh", "cmd_stale")
        and not args.fast_ckpt
    ):
        raise ValueError("Missing compensation checkpoint")
    if args.fast_ckpt:
        raw_fc_main = Path(stage_ckpt_for_load(args.fast_ckpt)).read_bytes()
        fast_ckpt_sha = hashlib.sha256(raw_fc_main).hexdigest()
        _fc_meta = torch.load(io.BytesIO(raw_fc_main), map_location="cpu", weights_only=False)
        del raw_fc_main
        validate_compensation_checkpoint(_fc_meta, args.pool, args.policy_kind, manifest)
        resolved_fast_cfg = _fc_meta.get("cfg")
        fast_ckpt_train_cfg = {
            **(_fc_meta.get("train_cfg") or {}),
            "train_horizon": _fc_meta.get("train_horizon"),
            "residual_target_mode": _fc_meta.get("residual_target_mode"),
            "feedback_mode": _fc_meta.get("feedback_mode"),
            "normalizer_sha256": _fc_meta.get("normalizer_sha256"),
        }
        fast_ckpt_c1_provenance = {
            "num_views": _fc_meta.get("num_views"),
            "has_holdout": _fc_meta.get("has_holdout"),
            "c1_reason": _fc_meta.get("c1_reason"),
            "c1_evaluated": _fc_meta.get("c1_evaluated"),
            "c1_passed": _fc_meta.get("c1_passed"),
            "single_pass_allowed": _fc_meta.get("single_pass_allowed"),
            "anchor_c1_passed": _fc_meta.get("anchor_c1_passed"),
            "oof_2fold_stitched": _fc_meta.get("oof_2fold_stitched"),
            "single_pass_c1_logged": _fc_meta.get("single_pass_c1_logged"),
            "ignore_c1_for_debug": _fc_meta.get("ignore_c1_for_debug"),
        }
        del _fc_meta
    if args.policy_kind == "space_style" and space_calib_path and space_calib_sha is None:
        space_calib_sha = hashlib.sha256(Path(space_calib_path).read_bytes()).hexdigest()
    main_sb = resolve_stats_bundle(stats_main, expected_manifest_sha256=manifest["manifest_sha256"])
    if int(manifest.get("action_dim", 7)) == 12:
        b1_diag_m = stats_main.get("b1_diagnostics") or {}
        req_robs_m = set(manifest.get("robot_names") or main_sb.get("robot_names") or ())
        if (
            int(main_sb.get("schema_version", 0)) < 63
            or (not b1_diag_m)
            or (not req_robs_m.issubset(set(b1_diag_m.keys())))
            or (not all(isinstance(d, dict) and d.get("b1_arm_active_only") is True for d in b1_diag_m.values()))
        ):
            raise ValueError("12D eval requires schema_version>=63 with b1_arm_active_only=True")
    main_normalizer_sha = str(main_sb["normalizer_sha256"])
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    total_workers = max(1, len(gpu_list) * args.workers_per_gpu)
    shards: List[List[Tuple[str, int]]] = [[] for _ in range(total_workers)]
    for i, pair in enumerate(all_ep_pairs):
        shards[i % total_workers].append(pair)
    env_perturb_cfg = None
    if any(
        (
            abs(float(x) - 1.0) > 1e-09
            for x in (
                args.perturb_kp_scale,
                args.perturb_kd_scale,
                args.perturb_friction_scale,
                args.perturb_mass_scale,
            )
        )
    ):
        if int(manifest["num_views"]) == 3:
            raise ValueError("RoboCasa perturbation calibration is unavailable")
        env_perturb_cfg = {
            "kp_scale": float(args.perturb_kp_scale),
            "kd_scale": float(args.perturb_kd_scale),
            "friction_scale": float(args.perturb_friction_scale),
            "mass_scale": float(args.perturb_mass_scale),
        }
    jobs = []
    for wi, sh in enumerate(shards):
        if not sh:
            continue
        jobs.append(
            {
                "worker_id": wi,
                "gpu_id": gpu_list[wi % len(gpu_list)],
                "pack_dir": args.pack_dir,
                "config_yaml": args.config_yaml,
                "slow_ckpt": args.slow_ckpt,
                "slow_source_stat": slow_source_stat,
                "slow_ckpt_sha256": slow_ckpt_sha,
                "fast_ckpt": args.fast_ckpt,
                "fast_ckpt_sha256": fast_ckpt_sha,
                "spindle_expected_mode": args.spindle_expected_mode,
                "space_calib_json": space_calib_path,
                "space_calib_sha256": space_calib_sha,
                "space_mu": args.space_mu,
                "policy_kind": args.policy_kind,
                "pool": args.pool,
                "exec_horizon": args.exec_horizon,
                "model_seed": args.model_seed,
                "eval_seed": args.eval_seed,
                "force_slow_gripper": bool(args.force_slow_gripper),
                "override_q_value": args.override_q_value,
                "force_anchor_wrist": bool(args.force_anchor_wrist),
                "force_anchor_proprio": bool(args.force_anchor_proprio),
                "override_paired_gain": args.override_paired_gain,
                "env_perturb": env_perturb_cfg,
                "swap_b1_json": args.swap_b1_json,
                "swap_b1_nominal_json": args.swap_b1_nominal_json,
                "gripper_hysteresis": float(args.gripper_hysteresis),
                "disable_rcwr_delta": bool(args.disable_rcwr_delta),
                "disable_plan_kv_delta": bool(args.disable_plan_kv_delta),
                "fast_obs_delay_steps": int(args.fast_obs_delay_steps),
                "allow_non_official_mujoco": bool(args.allow_non_official_mujoco),
                "fit_stats_file": resolved_fit_stats,
                "num_inference_timesteps": args.num_inference_timesteps,
                "use_official_horizons": bool(args.use_official_horizons or args.pool.startswith("mg12_")),
                "profile_latency": args.profile_latency,
                "force_no_tf32": bool(args.force_no_tf32),
                "save_failed_dir": args.save_failed_dir,
                "starvla_root": args.starvla_root,
                "episodes": sh,
            }
        )
    for job in jobs:
        job.update(
            space_use_nlms=args.space_use_nlms,
            slow_seed=args.slow_seed,
            rc_action_mode=args.rc_action_mode,
            num_episodes=args.num_episodes,
            unlock_test_pool=args.unlock_test_pool,
            smoke=args.smoke,
            expect_csdw=args.expect_csdw,
        )
    t0 = time.perf_counter()
    if len(jobs) == 1:
        nested = [_parallel_eval_worker(jobs[0])]
    else:
        parent_cvd = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
        nested = []
        timeout_sec = _eval_worker_timeout()
        with tempfile.TemporaryDirectory(prefix="caf_eval_shards_") as tmp_dir:
            procs = []
            out_files = []
            try:
                for wi, job in enumerate(jobs):
                    g_logical = int(job["gpu_id"])
                    phys_gpu = (
                        parent_cvd[g_logical] if parent_cvd and g_logical < len(parent_cvd) else str(g_logical)
                    )
                    job["isolated_single_gpu"] = True
                    job["gpu_id"] = 0
                    jf = Path(tmp_dir) / f"job_{wi}.json"
                    of = Path(tmp_dir) / f"out_{wi}.json"
                    jf.write_text(json.dumps(job), encoding="utf-8")
                    from scripts.cluster import configure_egl_env

                    w_env = os.environ.copy()
                    w_env["CUDA_VISIBLE_DEVICES"] = phys_gpu
                    configure_egl_env(phys_gpu, w_env)
                    cmd = [
                        sys.executable,
                        "-u",
                        "-m",
                        "caf_vla.eval_parallel",
                        "--pack_dir",
                        args.pack_dir,
                        "--_worker_job_json",
                        str(jf),
                        "--_worker_out_json",
                        str(of),
                    ]
                    procs.append((wi, phys_gpu, subprocess.Popen(cmd, env=w_env)))
                    out_files.append(of)
                    if wi + 1 < len(jobs):
                        time.sleep(1.5)
                failed = _wait_for_eval_workers(procs, timeout_sec)
            finally:
                for _, _, p in procs:
                    if p.poll() is None:
                        try:
                            p.terminate()
                        except OSError:
                            pass
                grace_end = time.monotonic() + 5.0
                for _, _, p in procs:
                    if p.poll() is None:
                        wait_left = max(0.0, grace_end - time.monotonic())
                        try:
                            p.wait(timeout=wait_left)
                        except subprocess.TimeoutExpired:
                            try:
                                p.kill()
                            except OSError:
                                pass
                            try:
                                p.wait(timeout=5.0)
                            except subprocess.TimeoutExpired:
                                pass
            if failed:
                raise RuntimeError(f"Isolated eval subprocess worker(s) failed: {failed}")
            for of in out_files:
                nested.append(json.loads(of.read_text(encoding="utf-8")))
    records = [r for sub in nested for r in sub]
    expected_pairs = set(all_ep_pairs)
    actual_pairs = {(r["task"], int(r["ep_seed"])) for r in records}
    assert actual_pairs == expected_pairs and len(records) == len(
        expected_pairs
    ), f"Episode record mismatch! expected={len(expected_pairs)}, got={len(records)}"
    per_task_summary = {}
    sr_exact_by_task: Dict[str, float] = {}
    for t in tasks:
        tr = [r for r in records if r["task"] == t]
        sr = float(np.mean([r["success"] for r in tr])) if tr else 0.0
        sr_exact_by_task[t] = sr
        al_supported = t in ("Square_D2", "MugCleanup_D1")
        al = (
            round(float(np.mean([r["substages"]["aligned_or_opened"] for r in tr])), 4)
            if tr and al_supported
            else None
        )
        per_task_summary[t] = {
            "n_episodes": len(tr),
            "n_success": int(sum((int(bool(r["success"])) for r in tr))),
            "sr": round(sr, 4),
            "sr_exact": sr,
            "grasp_rate": grasp_rate(t, tr),
            "align_or_open_rate": al,
            "mean_steps": round(float(np.mean([r["steps"] for r in tr])), 1) if tr else 0.0,
        }
    pooled_sr = float(np.mean([sr_exact_by_task[t] for t in tasks])) if tasks else 0.0
    panda_tasks = [t for t in tasks if robot_by_task.get(t, "Panda") == "Panda"]
    sawyer_tasks = [t for t in tasks if robot_by_task.get(t, "Panda") == "Sawyer"]
    unseen9_tasks = [t for t in tasks if t not in PILOT3_DEV_TASKS]
    subgroup_srs = {
        "all_tasks_sr": round(pooled_sr, 4),
        "all_tasks_sr_exact": pooled_sr,
        "panda_tasks_sr": (
            round(float(np.mean([sr_exact_by_task[t] for t in panda_tasks])), 4) if panda_tasks else None
        ),
        "sawyer_tasks_sr": (
            round(float(np.mean([sr_exact_by_task[t] for t in sawyer_tasks])), 4) if sawyer_tasks else None
        ),
        "non_pilot3_sr": (
            round(float(np.mean([sr_exact_by_task[t] for t in unseen9_tasks])), 4) if unseen9_tasks else None
        ),
        "n_panda_tasks": len(panda_tasks),
        "n_sawyer_tasks": len(sawyer_tasks),
        "n_non_pilot3_tasks": len(unseen9_tasks),
    }
    slow_lats = [r["slow_ms_p50"] for r in records if r["slow_ms_p50"] is not None]
    fast_lats = [r["fast_ms_p50"] for r in records if r["fast_ms_p50"] is not None]
    all_norm_ms = [x for r in records if r.get("normal_step_ms") for x in r["normal_step_ms"]]
    all_rep_ms = [x for r in records if r.get("replan_step_ms") for x in r["replan_step_ms"]]

    def _lat_stats(vals: List[float]) -> Optional[dict]:
        if not vals:
            return None
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "max": round(float(np.max(arr)), 2),
            "miss_50ms_frac": round(float(np.mean(arr > 50.0)), 4),
        }

    req_rt_keys = (
        "actual_num_inference_timesteps",
        "actual_action_param_dtype",
        "actual_allow_tf32",
        "actual_float32_matmul_precision",
    )
    if not records or not all((all((k in r for k in req_rt_keys)) for r in records)):
        raise RuntimeError(
            "One or more eval episode records are missing mandatory worker runtime precision fields!"
        )
    resolved_infer_steps, resolved_smoke = resolve_worker_protocol(records, args.pool, args.smoke)
    worker_dt_set = {str(r["actual_action_param_dtype"]) for r in records}
    worker_tf32_set = {bool(r["actual_allow_tf32"]) for r in records}
    worker_prec_set = {str(r["actual_float32_matmul_precision"]) for r in records}
    if not (
        len(worker_dt_set) == 1
        and (len(worker_tf32_set) == 1)
        and (len(worker_prec_set) == 1)
    ):
        raise RuntimeError(
            f"Mismatched or missing worker inference runtime! N={resolved_infer_steps}, dtype={worker_dt_set}, tf32={worker_tf32_set}, prec={worker_prec_set}"
        )
    resolved_act_dtype = next(iter(worker_dt_set))
    resolved_allow_tf32 = next(iter(worker_tf32_set))
    resolved_matmul_prec = next(iter(worker_prec_set))
    if resolved_allow_tf32 is not False or resolved_matmul_prec != "highest":
        raise RuntimeError(
            f"--force_no_tf32 expected allow_tf32=False & precision='highest', got allow_tf32={resolved_allow_tf32}, precision={resolved_matmul_prec}!"
        )
    try:
        import mujoco as _mj_ver

        _mujoco_ver = getattr(_mj_ver, "__version__", None)
    except Exception:
        _mujoco_ver = None
    try:
        import robosuite as _rs_ver

        _robosuite_ver = getattr(_rs_ver, "__version__", None)
    except Exception:
        _robosuite_ver = None
    try:
        import robomimic as _rm_ver

        _robomimic_ver = getattr(_rm_ver, "__version__", None)
    except Exception:
        _robomimic_ver = None
    try:
        import mimicgen as _mg_ver

        _mimicgen_ver = getattr(_mg_ver, "__version__", None)
    except Exception:
        _mimicgen_ver = None
    resolved_gl_renderers = sorted({str(r["actual_gl_renderer"]) for r in records if r.get("actual_gl_renderer")})
    report = {
        "policy_kind": args.policy_kind,
        "gl_renderer": resolved_gl_renderers[0] if len(resolved_gl_renderers) == 1 else (resolved_gl_renderers or None),
        "use_csdw_weights": args.expect_csdw,
        "smoke_run": resolved_smoke,
        "exec_horizon": args.exec_horizon,
        "num_inference_timesteps": resolved_infer_steps,
        "num_inference_timesteps_override": args.num_inference_timesteps,
        "action_param_dtype": resolved_act_dtype,
        "allow_tf32": resolved_allow_tf32,
        "float32_matmul_precision": resolved_matmul_prec,
        "mujoco_version": _mujoco_ver,
        "robosuite_version": _robosuite_ver,
        "robomimic_version": _robomimic_ver,
        "mimicgen_version": _mimicgen_ver,
        "pool": args.pool,
        "model_seed": args.model_seed,
        "eval_seed": args.eval_seed,
        "manifest_sha256": manifest["manifest_sha256"],
        "normalizer_sha256": main_normalizer_sha,
        "slow_ckpt": args.slow_ckpt,
        "slow_ckpt_sha256": slow_ckpt_sha,
        "fast_ckpt": args.fast_ckpt,
        "fast_ckpt_sha256": fast_ckpt_sha,
        "space_calib_json": space_calib_path if args.policy_kind == "space_style" else None,
        "space_calib_sha256": space_calib_sha if args.policy_kind == "space_style" else None,
        "space_mu": (
            (float(args.space_mu) if args.space_mu is not None else 0.2)
            if args.policy_kind == "space_style"
            else None
        ),
        "use_official_horizons": bool(
            args.use_official_horizons
            or args.pool.startswith("mg12_")
            or len(manifest.get("tasks", [])) > 3
            or (int(manifest.get("n_fit_per_task", 0)) == 100)
        ),
        "resolved_fast_cfg": resolved_fast_cfg,
        "fast_ckpt_train_cfg": fast_ckpt_train_cfg,
        "fast_ckpt_c1_provenance": fast_ckpt_c1_provenance,
        "interventions": {
            "force_slow_gripper": bool(args.force_slow_gripper),
            "override_q_value": args.override_q_value,
            "force_anchor_wrist": bool(args.force_anchor_wrist),
            "force_anchor_proprio": bool(args.force_anchor_proprio),
            "override_paired_gain": args.override_paired_gain,
            "disable_rcwr_delta": bool(args.disable_rcwr_delta),
            "disable_plan_kv_delta": bool(args.disable_plan_kv_delta),
            "fast_obs_delay_steps": int(args.fast_obs_delay_steps),
            "env_perturb": env_perturb_cfg,
            "swap_b1_json": args.swap_b1_json,
            "swap_b1_nominal_json": args.swap_b1_nominal_json,
            "gripper_hysteresis": float(args.gripper_hysteresis),
        },
        "perturb_verified_all_match": (
            len({json.dumps(r.get("perturb_verified"), sort_keys=True) for r in records}) == 1
            if records and env_perturb_cfg
            else None
        ),
        "perturb_verified_sample": records[0].get("perturb_verified") if records else None,
        "pooled_sr": round(pooled_sr, 4),
        "subgroup_srs": subgroup_srs,
        "per_task": per_task_summary,
        "slow_ms_p50": round(float(np.median(slow_lats)), 2) if slow_lats else None,
        "fast_ms_p50": round(float(np.median(fast_lats)), 2) if fast_lats else None,
        "normal_step_latency": _lat_stats(all_norm_ms),
        "replan_step_latency": _lat_stats(all_rep_ms),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "episodes": records,
    }
    report.update(
        space_use_nlms=args.space_use_nlms,
        space_offline_b1_init=bool(args.space_offline_b1_init),
        space_calibration_mode=space_calibration_mode if args.policy_kind == "space_style" else None,
        slow_seed=args.slow_seed,
        rc_action_mode=args.rc_action_mode,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        from scripts.cluster import OptionalWandbRun

        clean_stem = Path(re.sub(r"^\.[0-9a-f]{16,}\.", "", out_p.name)).stem
        wb = OptionalWandbRun(
            project="caf_eval",
            name=f"{Path(args.pack_dir).name}_{args.policy_kind}_{clean_stem}",
            log_dir=out_p.parent,
            config={
                "pack": Path(args.pack_dir).name,
                "policy_kind": args.policy_kind,
                "pool": args.pool,
                "rc_action_mode": args.rc_action_mode,
                "model_seed": int(args.model_seed),
                "eval_seed": int(args.eval_seed),
                "space_offline_b1_init": bool(args.space_offline_b1_init),
                "space_calibration_mode": str(space_calibration_mode or ""),
            },
            enabled=not bool(args.smoke),
        )
        try:
            wb_metrics = {
                "pooled_sr": float(report["pooled_sr"]),
                "wall_sec": float(report["wall_sec"]),
            }
            if report.get("slow_ms_p50") is not None:
                wb_metrics["slow_ms_p50"] = float(report["slow_ms_p50"])
            if report.get("fast_ms_p50") is not None:
                wb_metrics["fast_ms_p50"] = float(report["fast_ms_p50"])
            for sg_k, sg_v in (report.get("subgroup_srs") or {}).items():
                if isinstance(sg_v, (int, float)):
                    wb_metrics[f"subgroup/{sg_k}"] = float(sg_v)
            for pt_k, pt_v in (report.get("per_task") or {}).items():
                if isinstance(pt_v, dict) and isinstance(pt_v.get("sr"), (int, float)):
                    wb_metrics[f"task/{pt_k}"] = float(pt_v["sr"])
            wb.log_summary(wb_metrics)
        finally:
            wb.finish()
    except Exception:
        pass
    print(
        f"[eval] {args.policy_kind} m={args.exec_horizon} pool={args.pool} pooled_sr={pooled_sr:.4f} wall={report['wall_sec']}s -> {out_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
