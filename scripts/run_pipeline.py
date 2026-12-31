from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import errno
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from scripts.cluster import (
    ROOT,
    RESULTS,
    ArtifactMismatch,
    PrivacyError,
    Command,
    HuggingFaceResultsSync,
    MixedJob,
    Queue,
    _aux_job_lease,
    _checkpoint_staging_enabled,
    _job_lease,
    _is_transient_control_io,
    _lease_guard,
    _owns_inode,
    _resolve_results_repo,
    _relocated_output,
    matches_resume_data,
    _result_digest,
    _resumed_weights,
    _retry_control_io,
    check_cli,
    claim,
    current_stop_event,
    detect_cluster,
    job_fence,
    prune_slow,
    require_space,
    read_json,
    redact,
    sha256_file,
    slow_checkpoint_sha,
    valid_device_id,
    verify_archived_slow_receipt,
    verify_job_outputs,
    write_json,
)
from scripts.download_assets import (
    QWEN,
    RESNET,
    RUA,
    VLACT,
    build_assets_provenance,
    check_training_asset_snapshot,
    dataset_root,
    resolve_raw_dir,
    unpack_kitchen,
    verified_training_assets,
)

MG12 = (
    "CoffeePreparation_D1",
    "PickPlace_D0",
    "Kitchen_D1",
    "NutAssembly_D0",
    "ThreePieceAssembly_D2",
    "MugCleanup_D1",
    "HammerCleanup_D1",
    "StackThree_D1",
    "Threading_D2",
    "Coffee_D2",
    "Square_D2",
    "Stack_D1",
)
CORE6_FAST = (
    "Threading_D2",
    "Kitchen_D1",
    "Square_D2",
    "NutAssembly_D0",
    "CoffeePreparation_D1",
    "MugCleanup_D1",
)
CANDIDATES = {
    "Base": (),
    "Dynamic": (
        "--soft_rms_delta_ca",
        "--soft_rms_eps",
        "0.10",
        "--dynamic_alpha_sigmoid",
        "--dynamic_alpha_rank",
        "8",
        "--paired_gain_init",
        "0.35",
        "--paired_gain_lr_mult",
        "5.0",
    ),
    "DynamicV5": (
        "--soft_rms_delta_ca",
        "--soft_rms_eps",
        "0.10",
        "--dynamic_alpha_sigmoid",
        "--dynamic_alpha_rank",
        "8",
        "--paired_gain_init",
        "0.35",
        "--paired_gain_lr_mult",
        "5.0",
        "--use_motion_shortfall",
        "--shortfall_mode",
        "motion_delta",
    ),
    "V5": ("--use_motion_shortfall", "--shortfall_mode", "motion_delta"),
}
PORTFOLIO_CANDIDATES = ("Dynamic", "DynamicV5", "Base", "V5")
PREFERENCE = ("Dynamic", "DynamicV5", "Base", "V5")
SEEDS = (42, 43, 44)


def parse_candidates_spec(spec, single_candidate=None):
    raw = (spec or "").strip()
    if (not raw or raw.lower() == "all") and single_candidate:
        raw = str(single_candidate).strip()
    if not raw or raw.lower() == "all":
        return PORTFOLIO_CANDIDATES
    items = tuple(dict.fromkeys(x.strip() for x in raw.split(",") if x.strip()))
    if not items or any(name not in CANDIDATES for name in items):
        raise ValueError(f"Unsupported candidate list: {spec!r}")
    return items


def _norm_portfolio(portfolio):
    if isinstance(portfolio, str):
        return parse_candidates_spec(portfolio)
    items = tuple(dict.fromkeys(portfolio))
    if not items or any(name not in CANDIDATES for name in items):
        raise ValueError(f"Unsupported candidate list: {portfolio!r}")
    return items


def primary_candidate_for(portfolio):
    portfolio = _norm_portfolio(portfolio)
    for name in PREFERENCE:
        if name in portfolio:
            return name
    return portfolio[0]


def select_champion(scores):
    if set(scores) != set(CANDIDATES):
        raise ValueError("Pilot requires all candidates")
    for table in scores.values():
        if set(table) != set(CORE6_FAST) or any(
            type(x) is not int or not 0 <= x <= 50 for x in table.values()
        ):
            raise ValueError("Pilot requires six complete Dev-50 success counts")
    totals = {name: sum(scores[name].values()) for name in PREFERENCE}
    best = max(PREFERENCE, key=totals.get)
    for name in PREFERENCE:
        preserved = sum(scores[name][task] >= scores[best][task] for task in CORE6_FAST)
        if totals[best] - totals[name] <= 6 and preserved >= 4:
            return name
    raise RuntimeError("No eligible candidate")


def mg_steps(frames):
    if frames <= 0:
        raise ValueError("Empty training pack")
    return min(16000, max(6000, math.ceil(24 * frames / 64)))


def slow_schedule(tasks, include_csdw):
    for task in tasks:
        rc = task not in MG12
        yield task, "motion", 42
        yield task, "cmd", 42
        if not rc or include_csdw:
            yield task, "csdw", 42


def command(venv, module, *args, ranks=1):
    return Command(venv, module, tuple(map(str, args)), ranks)


def action_head(config, seed, path):
    return command(
        "train", "scripts.init_action_head", "--config_yaml", config, "--seed", seed, "--out_pt", path
    )


def replay_audit(raw, output):
    return command(
        "rc",
        "scripts.audit_robocasa_base",
        "--raw_dir",
        raw / "robocasa_v02_human_raw",
        "--rc-mode",
        "rc24",
        "--out_json",
        output,
    )


def calibration(recipes, *, offline_pack_only=False):
    first = recipes[0]
    out_dir = first.spindle / "offline" if offline_pack_only else first.spindle
    return command(
        "train" if offline_pack_only else first.venv,
        "caf_vla.spindle",
        "--pack_dir",
        *(r.pack for r in recipes),
        "--slow_ckpt",
        *(r.ckpt("cmd") for r in recipes),
        "--config_yaml",
        first.config,
        "--output_dir",
        out_dir,
        "--rc_action_mode",
        first.mode,
        *(("--offline_pack_only",) if offline_pack_only else ()),
        *(("--smoke",) if first.smoke else ()),
    )


@dataclass(frozen=True)
class Recipe:
    root: Path
    raw: Path
    task: str
    steps: int
    mode: str
    width: int
    robot: str
    smoke: bool = False
    fast_steps: int = 120000

    @property
    def rc(self):
        return self.task not in MG12

    @property
    def config(self):
        return f"configs/caf_robocasa_{self.mode}.yaml" if self.rc else "configs/caf_singletask_100d.yaml"

    @property
    def venv(self):
        return "rc" if self.rc else "mg"

    @property
    def pack(self):
        return self.root / "packs" / self.task

    @property
    def out(self):
        return self.root / "results" / self.task

    @property
    def spindle(self):
        return self.root / "spindle" / self.venv

    def prepare(self):
        if self.rc:
            args = (
                "--raw_dir",
                self.raw / "robocasa_v02_human_raw",
                "--rc-task" if self.smoke else "--rc-mode",
                self.task,
                "--rc-action-mode",
                self.mode,
            )
        else:
            args = ("--raw_dir", self.raw / "mimicgen_120d", "--tasks", self.task)
        yield command(
            self.venv,
            "scripts.materialize_packs",
            "--out_root",
            self.pack.parent,
            "--render_rgb",
            "--defer_csdw",
            *args,
        )
        yield command("train", "scripts.materialize_packs", "--score_pack", self.pack)

    def init_path(self, seed):
        return self.root / "init" / f"{self.venv}_{self.mode}_{seed}.pt"

    def slow_dir(self, kind, seed=42):
        return self.root / "slow" / self.task / f"{kind}_{seed}"

    def ckpt(self, kind, seed=42):
        return self.slow_dir(kind, seed) / "checkpoints" / f"steps_{self.steps}_pytorch_model.pt"

    def slow(self, kind, seed=42):
        extra = [] if self.rc else ["--task_override", self.task]
        if self.smoke:
            extra.extend(["--smoke", "--no_deepspeed"])
            per_dev_bs, grad_accum = 1, 1
        else:
            if self.width not in (1, 2, 4, 8):
                raise ValueError(f"Unsupported Stage-1 width: {self.width}")
            per_dev_bs = 64 // self.width if self.width >= 8 else 16
            grad_accum = 64 // (self.width * per_dev_bs)
            if self.width * per_dev_bs * grad_accum != 64:
                raise ValueError(f"Stage-1 width={self.width} does not satisfy GBS=64")
        if kind == "csdw":
            extra.extend(
                ["--use_csdw_weights", "--csdw_weights_path", self.pack / "csdw_weights_gamma0p37.npz"]
            )
        rc24_schedule = not self.smoke and self.task == "rc24" and self.mode == "12d" and self.steps == 75000
        resume_run = os.environ.get("CAF_RESUME_INPUTS") == "1"
        resume_save_steps = 1 if self.smoke else 2000
        if rc24_schedule:
            extra.extend(["--resume_first_save_steps", 5000])
            default_interval = 10000 if resume_run else 5000
            resume_save_steps = int(os.environ.get("CAF_RESUME_SAVE_EVERY_STEPS") or default_interval)
        elif resume_run and not self.smoke and not self.rc and self.mode == "7d" and 6000 <= self.steps <= 16000:
            extra.extend(["--resume_first_save_steps", 2000])
            resume_save_steps = 4000
        return command(
            "train",
            "caf_vla.train_stage1_slow",
            "--config_yaml",
            self.config,
            "--pack_dir",
            self.pack,
            "--target_type",
            "motion" if kind == "motion" else "cmd",
            "--output_dir",
            self.slow_dir(kind, seed),
            "--seed",
            seed,
            "--per_device_batch_size",
            per_dev_bs,
            "--grad_accum",
            grad_accum,
            "--max_steps_override",
            self.steps,
            "--warmup_steps_override",
            round(self.steps / 20),
            "--init_action_head_ckpt",
            self.init_path(seed),
            "--resume_save_every_steps",
            resume_save_steps,
            *extra,
            ranks=self.width,
        )

    def shared_seed(self, seed):
        return 42

    def cache_dir(self, kind, seed):
        return self.root / "features" / self.task / f"{kind}_{seed}"

    def caches(self, kind, seed=42, *, wrist=True):
        folder = self.cache_dir(kind, seed)
        common = (
            "--config_yaml",
            self.config,
            "--pack_dir",
            self.pack,
            "--ckpt_path",
            self.ckpt(kind, seed),
            "--target_type",
            kind,
            "--expected_seed",
            seed,
            "--seed",
            42,
            "--visual_tap",
            "pre_merger",
            "--num_inference_timesteps",
            4,
            *(("--batch_size", 1, "--smoke") if self.smoke else ()),
        )
        yield command(
            "train",
            "caf_vla.cache_builder",
            *common,
            "--mode",
            "anchor_c1",
            "--num_rollouts_k",
            4,
            "--out_h5",
            folder / "anchor.h5",
            *(("--skip_c1",) if self.rc else ()),
        )
        if wrist:
            yield command(
                "train",
                "caf_vla.cache_builder",
                *common,
                "--mode",
                "deepstack",
                "--out_h5",
                folder / "wrist.npy",
            )

    def fast(
        self,
        variant,
        seed,
        folder,
        peak=False,
        soup=False,
        zero=False,
        no_wrist=False,
        ungated=False,
        kind="motion",
        feedback_mode="fresh",
        train_horizon=8,
        mode=None,
        visual_readout_mode="regime_split_gated",
        residual_target_mode=None,
        reference_fast=None,
        use_gripper_head=False,
        lambda_g=0.0,
    ):
        if kind not in ("motion", "cmd"):
            raise ValueError(f"Unsupported fast slow kind: {kind}")
        slow_seed = self.shared_seed(seed) if kind == "motion" else 42
        cache = self.cache_dir(kind, slow_seed)
        extra = list(CANDIDATES[variant])
        eff_res_mode = residual_target_mode or ("cmd_pred" if kind == "cmd" else None)
        if eff_res_mode:
            extra.extend(["--residual_target_mode", eff_res_mode])
        if kind == "cmd" and "--shortfall_mode" in extra:
            idx_sm = extra.index("--shortfall_mode")
            extra[idx_sm + 1] = "cmd_prev_plan"
        if reference_fast is not None:
            extra.extend(["--reference_fast", str(reference_fast), "--reference_lock_bounds"])
        if use_gripper_head:
            extra.extend(["--use_gripper_head", "--lambda_g", str(float(lambda_g))])
        rc_steps = int(self.fast_steps)
        if self.smoke:
            extra.extend(["--max_steps", 2])
        elif self.rc:
            extra.extend(["--max_steps", rc_steps])
        else:
            extra.extend(["--max_steps", 15000])
        extra.append("--preload_ram")
        if self.smoke:
            extra.append("--smoke")
        if peak:
            if seed != 42 or zero or kind != "motion":
                raise ValueError("Only the primary run may save the companion series")
            extra.append("--save_peak10_milestones")
        if soup:
            extra.append("--save_swa_soup")
        if zero:
            extra.append("--zero_vlm_ctx")
        if no_wrist:
            extra.append("--no_wrist_vis")
        eff_mode = "ungated" if ungated else (mode or "dual_gated_e2e")
        return command(
            "train",
            "caf_vla.train_stage2_fast",
            "--config_yaml",
            self.config,
            "--pack_dir",
            self.pack,
            "--anchor_cache_h5",
            cache / "anchor.h5",
            "--deepstack_cache_h5",
            cache / "wrist.npy",
            "--output_dir",
            folder,
            "--epochs",
            25,
            "--min_steps",
            2 if self.smoke else rc_steps if self.rc else 6000,
            "--seed",
            seed,
            "--num_workers",
            0,
            "--train_horizon",
            int(train_horizon),
            "--mode",
            eff_mode,
            "--feedback_mode",
            str(feedback_mode),
            "--visual_readout_mode",
            str(visual_readout_mode),
            "--use_plan_kv",
            "--plan_kv_mode",
            "bounded_local_delta",
            "--no-bounded_free_head" if eff_mode in ("ungated", "single_contact_gated") else "--bounded_free_head",
            "--allow_single_pass_c1_logged",
            "--force_no_tf32",
            *extra,
        )

    def qfixed(self, fast_ckpt, output=None):
        cache = self.cache_dir("motion", 42)
        return command(
            "train",
            "scripts.fit_qfixed",
            "--task",
            "all" if self.rc else self.task,
            "--pack_dir",
            self.pack,
            "--anchor_h5",
            cache / "anchor.h5",
            "--wrist_h5",
            cache / "wrist.npy",
            "--fast_ckpt",
            fast_ckpt,
            "--exec_horizon",
            8,
            "--out_json",
            output or (self.out / "qfixed.json"),
        )

    def diag_parity(self, fast_ckpt, output=None):
        cache = self.cache_dir("motion", 42)
        extra = () if self.rc else ("--c1_motion_json", cache / "anchor.c1.json")
        return command(
            "train",
            "scripts.diag_parity",
            "--task",
            "all" if self.rc else self.task,
            "--pack_dir",
            self.pack,
            "--config_yaml",
            self.config,
            "--slow_ckpt",
            self.ckpt("motion", 42),
            "--fast_ckpt",
            fast_ckpt,
            "--anchor_h5",
            cache / "anchor.h5",
            "--wrist_h5",
            cache / "wrist.npy",
            *extra,
            "--out_json",
            output or (self.out / "diag_parity.json"),
        )

    def a2c2(self, peak=False):
        return command(
            "train",
            "caf_vla.a2c2_adapter",
            "--pack_dir",
            self.pack,
            "--anchor_cache_h5",
            self.cache_dir("cmd", 42) / "anchor.h5",
            "--output_dir",
            self.out / "a2c2",
            *(("--smoke",) if self.smoke else ("--steps", 200000) if self.rc else ()),
            *(("--save_peak10_milestones",) if peak and not self.smoke else ()),
        )

    def evaluate(
        self,
        kind,
        output,
        split="locked_blind50",
        seed=42,
        weights=None,
        slow=None,
        gpus="0",
        exec_horizon=8,
        force_anchor_wrist=False,
        force_anchor_proprio=False,
        space_offline_b1_init=False,
        spindle_expected_mode=None,
        eval_seed=None,
    ):
        if self.smoke and split != "smoke":
            raise PermissionError("Smoke runs require an isolated evaluation pool")
        if not self.smoke and split not in ("dev50", "confirm50", "locked_blind50"):
            raise ValueError("Unknown evaluation pool")
        if split == "locked_blind50" and weights and "peak_" in Path(weights).name:
            raise ValueError("Companion checkpoints are excluded from Blind")
        slow = slow or ("cmd" if kind in ("vla_cmd", "a2c2", "spindle", "cmd_fresh", "cmd_stale") else "motion")
        model_seed = int(seed) if kind == "caf_vla" else 42
        slow_seed = 42
        eff_eval_seed = int(seed if eval_seed is None else eval_seed)
        pool = ("rc24_" if self.rc else "mg12_") + split
        extra = ["--unlock_test_pool"] if split == "locked_blind50" else []
        if self.smoke:
            pool = "smoke"
            extra.append("--smoke")
        if slow == "csdw":
            if kind != "vla_cmd":
                raise ValueError("Only the weighted command baseline may use CSDW")
            extra.append("--expect_csdw")
        if weights:
            extra.extend(["--fast_ckpt", weights])
        if force_anchor_wrist:
            extra.append("--force_anchor_wrist")
        if force_anchor_proprio:
            extra.append("--force_anchor_proprio")
        if space_offline_b1_init:
            extra.append("--space_offline_b1_init")
        if spindle_expected_mode:
            extra.extend(["--spindle_expected_mode", str(spindle_expected_mode)])
        if self.rc:
            extra.extend(["--rc_action_mode", self.mode])
        else:
            extra.append("--use_official_horizons")
        return command(
            self.venv,
            "caf_vla.eval_parallel",
            "--config_yaml",
            self.config,
            "--pack_dir",
            self.pack,
            "--policy_kind",
            kind,
            "--exec_horizon",
            exec_horizon,
            "--pool",
            pool,
            "--num_episodes",
            1 if self.smoke else 50,
            "--slow_ckpt",
            self.ckpt(slow, slow_seed),
            "--model_seed",
            model_seed,
            "--slow_seed",
            slow_seed,
            "--eval_seed",
            eff_eval_seed,
            "--gpus",
            str(gpus),
            "--workers_per_gpu",
            1,
            "--force_no_tf32",
            "--out_json",
            output,
            "--save_failed_dir",
            output.with_suffix(".failures"),
            *extra,
        )

    def pilot(self, name):
        folder = self.out / "pilot" / name
        yield self.fast(name, 42, folder)
        yield self.evaluate(
            "caf_vla", self.out / "pilot" / f"{name}.json", "dev50", weights=folder / "fast_final.pt"
        )

    def gt(self, fast):
        from caf_vla.build_pack import TASK_TO_HDF5

        return command(
            "mg",
            "scripts.gt_state_action_diag",
            "--pack_dir",
            self.pack,
            "--config_yaml",
            self.config,
            "--slow_ckpt",
            self.ckpt("motion"),
            "--fast_ckpt",
            fast,
            "--raw_h5",
            self.raw / "mimicgen_120d" / TASK_TO_HDF5[self.task],
            "--out_json",
            self.out / "gt.json",
        )

    def track(self, data):
        if self.smoke:
            raise PermissionError("Track C uses the locked pool")
        return command(
            "rua",
            "caf_vla.rua_adapter",
            "--config_yaml",
            self.config,
            "--pack_dir",
            self.pack,
            "--slow_ckpt",
            self.ckpt("motion"),
            "--fast_ckpt",
            self.out / "zero_ctx" / "fast_final.pt",
            "--out_json",
            self.out / "track_c.json",
            "--rua_ckpt",
            data / RUA,
            "--sam3_ckpt",
            data / "sam3" / "sam3.pt",
            "--pool",
            "rc24_locked_blind50",
            "--unlock_test_pool",
            "--num_episodes",
            50,
        )


def _eval_suite_tasks(recipe):
    if recipe.rc:
        from caf_vla.robocasa_adapter import tasks_for_mode

        return tasks_for_mode(recipe.task)
    return (recipe.task,)


def _validate_and_score_trial(path, tasks, pool, kind, seed=42):
    row = read_json(path)
    validate_trials(row, tasks, pool, kind, seed)
    episodes = row["episodes"]
    return sum(bool(ep["success"]) for ep in episodes) / len(episodes), row


def _companion_paths(kind, folder):
    return (
        [*(folder / f"fast_peak_{j}.pt" for j in range(9)), folder / "fast_final.pt"]
        if kind == "caf_vla"
        else [*(folder / f"peak_{j}.pt" for j in range(9)), folder / "final.pt"]
    )


def _fast_ckpt_sha256(path):
    p = Path(path)
    return slow_checkpoint_sha(p) if p.parent.name == "checkpoints" else _result_digest(p)


def _weight_sha_or_archived(path):
    p = Path(path)
    try:
        return _fast_ckpt_sha256(p)
    except FileNotFoundError:
        arch = p.with_suffix(".archived.json")
        if arch.is_file():
            return read_json(arch)["sha256"]
        raise


def _resolve_selected_winner(root, winner=None):
    if winner is not None:
        return winner
    lock = Path(root) / "champion.json"
    if lock.is_file():
        try:
            return read_json(lock).get("candidate")
        except (OSError, ValueError):
            return None
    return None


def _kitchen_weight_paths(r_rc, include_csdw, track=False, portfolio=PORTFOLIO_CANDIDATES):
    portfolio = _norm_portfolio(portfolio)
    primary_cand = primary_candidate_for(portfolio)
    paths = [
        r_rc.spindle / (r_rc.robot + ".pt"),
        r_rc.out / "a2c2" / "final.pt",
        r_rc.out / "cmd_fresh" / "fast_final.pt",
        r_rc.out / "cmd_stale_trained" / "fast_final.pt",
        *(r_rc.out / "cand" / name / "fast_final.pt" for name in portfolio),
        *(r_rc.out / "cand" / f"{primary_cand}_s{s}" / "fast_final.pt" for s in (43, 44)),
        r_rc.out / "caf_stale_trained" / "fast_final.pt",
        r_rc.out / "no_wrist" / "fast_final.pt",
        r_rc.out / "ungated" / "fast_final.pt",
        r_rc.out / "zero_ctx" / "fast_final.pt",
    ]
    for _, skind, sseed in slow_schedule((r_rc.task,), include_csdw):
        paths.append(r_rc.ckpt(skind, sseed))
    return paths


def _soft_require_space(root, rec_gib, *, primary=True, hard_floor_gib=30, warn_only=False):
    if not primary or os.environ.get("CAF_SKIP_DISK_CHECK", "").strip() == "1":
        return
    floor_gib = min(int(rec_gib), int(hard_floor_gib))
    explicit_enforce = os.environ.get("CAF_SKIP_DISK_CHECK", "").strip() == "0"
    if (not warn_only) or explicit_enforce:
        require_space(root, floor_gib)
    try:
        free_gb = shutil.disk_usage(root).free / (1024**3)
        if free_gb < float(rec_gib):
            print(
                f"[WARN] Free disk {free_gb:.1f} GiB < recommended {rec_gib} GiB for {root}; continuing.",
                file=sys.stderr,
                flush=True,
            )
    except OSError:
        pass


def _deferred_trained_ready(cmd):
    if cmd.module not in ("caf_vla.a2c2_adapter", "caf_vla.train_stage2_fast"):
        return False
    out = Path(cmd.args[cmd.args.index("--output_dir") + 1])
    try:
        if cmd.module == "caf_vla.a2c2_adapter":
            f = out / "final.pt"
            return f.is_file() and f.stat().st_size > 0
        f = out / "fast_final.pt"
        record = read_json(out / "STAGE2_COMPLETE.json")
        return (
            f.is_file()
            and f.stat().st_size > 0
            and isinstance(record, dict)
            and record.get("final_ckpt") == f.name
            and record.get("smoke_run") is False
        )
    except (OSError, ValueError, TypeError):
        return False


def _require_deferred_files(commands, task):
    missing = [
        str(cmd.args[cmd.args.index("--output_dir") + 1])
        for cmd in commands
        if not _deferred_trained_ready(cmd)
    ]
    if missing:
        raise FileNotFoundError(f"Deferred evaluation for {task} has missing/invalid artifacts: {missing}")


def _motion_train_keys(portfolio):
    primary = primary_candidate_for(portfolio)
    return (
        *(f"cand_{name}" for name in portfolio),
        f"cand_{primary}_s43", f"cand_{primary}_s44",
        "no_wrist", "ungated", "zero_ctx", "grip_head", "caf_stale_trained", "tr16", "single_qr1", "live_kv",
    )


def _dormant_main_stems(portfolio, eval_non_primary_pool="dev50"):
    portfolio = _norm_portfolio(portfolio)
    if str(eval_non_primary_pool) != "dev50" or len(portfolio) <= 1:
        return set()
    primary_cand = primary_candidate_for(portfolio)
    return {f"cand_{cname}_s{s}" for cname in portfolio if cname != primary_cand for s in SEEDS}


def _kitchen_full_digest(
    root, r_rc, include_csdw, track=False, portfolio=PORTFOLIO_CANDIDATES, eval_non_primary_pool="dev50"
):
    portfolio = _norm_portfolio(portfolio)
    dormant = _dormant_main_stems(portfolio, eval_non_primary_pool)
    entries = [
        ("portfolio", ",".join(portfolio)),
        ("eval_non_primary_pool", str(eval_non_primary_pool)),
    ]
    for p in sorted(_kitchen_weight_paths(r_rc, include_csdw, track=track, portfolio=portfolio)):
        entries.append((p.relative_to(root).as_posix(), _weight_sha_or_archived(p)))
    json_paths = []
    parts = (
        ("main", "dev_cand", "a2c2", "cmd_fresh", "no_wrist", "ungated")
        if (str(eval_non_primary_pool) == "dev50" and len(portfolio) > 1)
        else ("main", "a2c2", "cmd_fresh", "no_wrist", "ungated")
    )
    for part in parts:
        d = r_rc.out / part
        if d.is_dir():
            json_paths.extend(
                p
                for p in d.glob("*.json")
                if not p.name.startswith(".") and not (part == "main" and p.stem in dormant)
            )
    for name in portfolio:
        d = r_rc.out / "cand" / name
        if d.is_dir():
            json_paths.extend(p for p in d.glob("*.json") if not p.name.startswith("."))
    for p in sorted(json_paths):
        entries.append((p.relative_to(root).as_posix(), sha256_file(p)))
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def _track_inputs_digest(data, recipe):
    sam3_p = Path(data) / "sam3" / "sam3.pt"
    s_sha = sha256_file(sam3_p) if sam3_p.is_file() else ""
    z_p = recipe.out / "zero_ctx" / "fast_final.pt"
    z_sha = sha256_file(z_p) if z_p.is_file() else ""
    try:
        m_sha = _weight_sha_or_archived(recipe.ckpt("motion", 42))
    except FileNotFoundError:
        m_sha = ""
    return hashlib.sha256(f"{s_sha}:{z_sha}:{m_sha}".encode()).hexdigest()


def finalize_companion(recipe, kind, folder, run, *, gpus="0"):
    paths = _companion_paths(kind, folder)
    tasks = _eval_suite_tasks(recipe)
    prefix = "rc24_" if recipe.rc else "mg12_"
    scores = []
    dev_shas = []
    for j in range(10):
        sc, dev_row = _validate_and_score_trial(folder / f"dev_{j}.json", tasks, prefix + "dev50", kind, 42)
        scores.append(sc)
        dev_shas.append(dev_row.get("fast_ckpt_sha256"))
    best = max(range(10), key=scores.__getitem__)
    confirm = folder / "confirm.json"
    run(recipe.evaluate(kind, confirm, "confirm50", weights=paths[best], gpus=gpus))
    peak_confirm, conf_row = _validate_and_score_trial(confirm, tasks, prefix + "confirm50", kind, 42)
    conf_sha = str(conf_row.get("fast_ckpt_sha256") or "")
    dev_best_sha = str(dev_shas[best] or "")
    if not re.fullmatch("[a-f0-9]{64}", conf_sha) or conf_sha != dev_best_sha:
        raise ValueError(f"Confirm checkpoint SHA mismatch against winning dev_{best}")
    if not paths[best].is_file() or sha256_file(paths[best]) != conf_sha:
        raise ValueError(f"Confirm checkpoint SHA mismatch against disk weight {paths[best].name}")
    companion_json = folder / "companion.json"
    doc = {
        "dev": scores,
        "peak_index": best,
        "peak_confirm": peak_confirm,
        "last_three_dev_avg": sum(scores[-3:]) / 3,
        "peak_ckpt_sha256": conf_sha,
    }
    write_json(companion_json, doc)
    return [confirm, companion_json]


def companion(recipe, kind, folder, run, *, gpus="0"):
    paths = _companion_paths(kind, folder)
    for j, path in enumerate(paths):
        output = folder / f"dev_{j}.json"
        run(recipe.evaluate(kind, output, "dev50", weights=path, gpus=gpus))
    return finalize_companion(recipe, kind, folder, run, gpus=gpus)


def preflight_cli(recipe, data):
    if recipe.smoke:
        commands = [*recipe.prepare(), action_head(recipe.config, 42, recipe.init_path(42)),
                    *smoke_commands(recipe)]
        for cmd in commands:
            check_cli(cmd)
        return len(commands)
    commands = [
        *recipe.prepare(),
        replay_audit(recipe.raw, recipe.out / "base.json"),
        action_head(recipe.config, 42, recipe.init_path(42)),
        calibration([recipe]),
        calibration([recipe], offline_pack_only=True),
        recipe.a2c2(),
        recipe.a2c2(peak=True),
        recipe.fast("Base", 42, recipe.out, peak=True, soup=True),
        recipe.fast("Base", 42, recipe.out, no_wrist=True),
        recipe.fast("Base", 42, recipe.out, ungated=True),
        recipe.fast("Base", 42, recipe.out, kind="cmd"),
        recipe.fast("DynamicV5", 42, recipe.out, kind="cmd"),
        recipe.fast("Dynamic", 42, recipe.out, kind="cmd", feedback_mode="stale"),
        recipe.fast("Dynamic", 42, recipe.out, feedback_mode="stale"),
        recipe.fast("Dynamic", 42, recipe.out, train_horizon=16),
        recipe.fast("Dynamic", 42, recipe.out, mode="single_contact_gated"),
        recipe.fast("Dynamic", 42, recipe.out, visual_readout_mode="live_kv"),
        recipe.fast("Dynamic", 42, recipe.out, residual_target_mode="r_pred", reference_fast=recipe.out / "fast_final.pt"),
        recipe.fast("Dynamic", 42, recipe.out, zero=True),
        recipe.fast("Dynamic", 42, recipe.out, use_gripper_head=True, lambda_g=0.05),
        recipe.qfixed(recipe.out / "fast_final.pt"),
        recipe.diag_parity(recipe.out / "fast_final.pt"),
    ]
    for kind in ("cmd", "motion", "csdw"):
        commands.append(recipe.slow(kind))
    for kind in ("cmd", "motion"):
        commands.extend(recipe.caches(kind))
    for variant in CANDIDATES:
        commands.extend(recipe.pilot(variant))
    for kind in ("vla_cmd", "vla_motion", "vla_motion_track", "space_style", "spindle", "a2c2", "caf_vla"):
        weights = recipe.out / "model.pt" if kind in ("spindle", "a2c2", "caf_vla") else None
        commands.append(recipe.evaluate(kind, recipe.out / "metric.json", weights=weights))
    commands.append(recipe.evaluate("vla_cmd", recipe.out / "csdw.json", slow="csdw"))
    commands.append(
        recipe.evaluate(
            "cmd_fresh",
            recipe.out / "cmd_fresh.json",
            slow="cmd",
            weights=recipe.out / "model.pt",
            exec_horizon=8,
        )
    )
    commands.append(
        recipe.evaluate(
            "cmd_fresh",
            recipe.out / "cmd_stale_full.json",
            slow="cmd",
            weights=recipe.out / "model.pt",
            exec_horizon=8,
            force_anchor_wrist=True,
            force_anchor_proprio=True,
        )
    )
    commands.append(
        recipe.evaluate(
            "caf_vla",
            recipe.out / "caf_stale.json",
            weights=recipe.out / "model.pt",
            force_anchor_wrist=True,
        )
    )
    commands.append(
        recipe.evaluate(
            "caf_vla",
            recipe.out / "caf_stale_full.json",
            weights=recipe.out / "model.pt",
            force_anchor_wrist=True,
            force_anchor_proprio=True,
        )
    )
    commands.append(
        recipe.evaluate(
            "space_style",
            recipe.out / "space_offline_b1.json",
            space_offline_b1_init=True,
        )
    )
    if recipe.rc:
        commands.extend([recipe.track(data), recipe.fast("Base", 42, recipe.out, zero=True)])
    else:
        commands.append(recipe.gt("fast_final.pt"))
    for cmd in commands:
        check_cli(cmd)
    return len(commands)


def command_artifacts(cmd, robot=None):
    args = cmd.args

    def get(flag):
        return Path(args[args.index(flag) + 1])

    if "--out_json" in args:
        out = get("--out_json")
        yield out
        if "space_style" in args and "--space_calib_json" not in args:
            yield out.with_suffix(".space_calib.json")
    elif "--out_h5" in args:
        artifact = get("--out_h5")
        yield artifact
        if artifact.suffix == ".npy":
            yield artifact.with_suffix(".json")
        elif "anchor_c1" in args:
            yield artifact.with_suffix(".c1.json")
    elif cmd.module == "caf_vla.spindle" and robot:
        yield get("--output_dir") / (robot + ".pt")
    elif cmd.module == "caf_vla.train_stage2_fast":
        folder = get("--output_dir")
        yield folder / "STAGE2_COMPLETE.json"
        yield folder / "fast_final.pt"
        if "--save_peak10_milestones" in args:
            yield from (folder / f"fast_peak_{j}.pt" for j in range(9))
        if "--save_swa_soup" in args:
            yield folder / "fast_soup.pt"
    elif cmd.module == "caf_vla.a2c2_adapter":
        folder = get("--output_dir")
        yield folder / "final.pt"
        if "--save_peak10_milestones" in args and "--smoke" not in args:
            yield from (folder / f"peak_{j}.pt" for j in range(9))
    else:
        raise ValueError(f"Untracked command {cmd.module}")


class CompletedCommands:
    def __init__(self, recipe, execute):
        self.recipe = recipe
        self.root = recipe.root
        self.robot = recipe.robot
        self.execute = execute

    def _rel_key(self, path):
        p = Path(path)
        try:
            return "<ROOT>/" + p.relative_to(self.root).as_posix()
        except ValueError:
            return p.as_posix()

    def stamp(self, cmd):
        norm_args = []
        for a in cmd.args:
            s = str(a)
            try:
                norm_args.append("<ROOT>/" + Path(s).relative_to(self.root).as_posix())
            except ValueError:
                norm_args.append(s)
        key = (cmd.venv, cmd.module, tuple(norm_args), int(cmd.ranks))
        digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        return self.root / "cluster_queue" / "completed" / (digest + ".json")

    def snapshot(self, cmd, reuse=None):
        artifacts_list = list(command_artifacts(cmd, self.robot))
        inputs_list = []
        optional_inputs = []
        producer_slows = []
        args_l = list(cmd.args)
        i = 0
        while i < len(args_l):
            flag = args_l[i]
            if flag in (
                "--fast_ckpt",
                "--slow_ckpt",
                "--ckpt_path",
                "--csdw_weights_path",
                "--space_calib_json",
                "--init_action_head_ckpt",
                "--reference_fast",
            ):
                j = i + 1
                while j < len(args_l) and not str(args_l[j]).startswith("--"):
                    inputs_list.append(Path(args_l[j]))
                    j += 1
                i = j
            elif flag == "--pack_dir" and i + 1 < len(args_l):
                pdir = Path(args_l[i + 1])
                optional_inputs.extend([pdir / "manifest.json", pdir / "fit_stats_singletask.json"])
                i += 2
            elif flag in ("--anchor_cache_h5", "--deepstack_cache_h5", "--anchor_h5", "--wrist_h5") and i + 1 < len(args_l):
                cpath = Path(args_l[i + 1])
                parts = cpath.parent.name.rsplit("_", 1)
                if len(parts) == 2 and parts[0] in ("cmd", "motion", "csdw") and parts[1].isdigit():
                    producer_slows.append((parts[0], int(parts[1])))
                i += 2
            else:
                i += 1
        result = {}
        for path in artifacts_list:
            if not path.is_file() or path.is_symlink():
                return None
            info = path.stat()
            if not info.st_size:
                return None
            rk = self._rel_key(path)
            if reuse is not None and path.suffix in (".npy", ".h5") and _relocated_output(path):
                prior = reuse[0].get(rk)
                if isinstance(prior, list) and len(prior) == 2 and prior[0] == info.st_size and type(prior[1]) is int:
                    result[rk] = prior
                    continue
            if reuse is not None and path.suffix == ".pt":
                saved, published, pending = reuse
                prior = saved.get(rk)
                if (isinstance(prior, list) and len(prior) == 2 and prior[0] == info.st_size
                        and isinstance(prior[1], str) and re.fullmatch("[a-f0-9]{64}", prior[1])
                        and (_relocated_output(path) or max(info.st_mtime_ns, info.st_ctime_ns) <= published)):
                    pending[path] = ((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns), prior[1])
                    result[rk] = prior
                    continue
            if path.suffix in (".json", ".jsonl", ".pt"):
                result[rk] = [info.st_size, _fast_ckpt_sha256(path)]
            else:
                result[rk] = [info.st_size, info.st_mtime_ns]
        for path in inputs_list:
            if not path.is_file() or path.is_symlink():
                return None
            info = path.stat()
            if not info.st_size:
                return None
            result[self._rel_key(path)] = [info.st_size, _fast_ckpt_sha256(path)]
        for path in optional_inputs:
            if path.is_file() and not path.is_symlink():
                info = path.stat()
                if info.st_size:
                    result["opt:" + self._rel_key(path)] = [info.st_size, sha256_file(path)]
        for skind, sseed in sorted(set(producer_slows)):
            sck = self.recipe.ckpt(skind, sseed)
            try:
                result[f"producer_slow:{skind}_{sseed}"] = _weight_sha_or_archived(sck)
            except FileNotFoundError:
                return None
        return result

    def ready(self, cmd):
        stamp = self.stamp(cmd)
        moved = _relocated_output(self.root)
        if cmd.module not in ("caf_vla.train_stage2_fast", "caf_vla.a2c2_adapter") and not (
            moved and cmd.module == "caf_vla.cache_builder"
        ):
            return stamp.is_file() and (record := self.snapshot(cmd)) is not None and record == read_json(stamp)
        previous = _resumed_weights.get()
        if previous is None and moved:
            previous = {}
        try:
            saved = read_json(stamp)
            if not isinstance(saved, dict):
                return False
            published = stamp.stat().st_mtime_ns if previous is not None else None
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return False
        if previous is None:
            return saved == self.snapshot(cmd)
        pending = {}
        if saved != self.snapshot(cmd, (saved, published, pending)):
            return False
        previous.update(pending)
        return True

    def __call__(self, cmd):
        if self.ready(cmd):
            return
        check_cli(cmd)
        self.execute(cmd)
        self._record(cmd)

    def fast_variants(self, commands):
        variants = getattr(self.execute, "fast_variants", None)
        if variants is None:
            for cmd in commands:
                self(cmd)
            return
        pending = []
        for cmd in commands:
            if not self.ready(cmd):
                check_cli(cmd)
                pending.append(cmd)
        if pending:
            variants(pending, self._record)

    def _record(self, cmd):
        record = self.snapshot(cmd)
        if not record:
            raise RuntimeError(f"Missing artifacts from {cmd.module}")
        write_json(self.stamp(cmd), record)


def cleanup_features(recipe, kind, seed):
    folder = recipe.cache_dir(kind, seed)
    paths = [folder / "anchor.h5", folder / "wrist.npy", folder / "wrist.json"]
    if kind == "cmd":
        paths.append(recipe.out / "a2c2" / "layer4.npy")
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(recipe.root.resolve()):
            raise ValueError("Unsafe feature path")
        with job_fence():
            path.unlink(missing_ok=True)


def _prebuilt_pack_ids(recipes):
    result = {}
    for task, recipe in recipes.items():
        stats = read_json(recipe.pack / "fit_stats_singletask.json")
        result[task] = [stats["manifest_sha256"], stats["normalizer_sha256"]]
    return result


def _contract_provenance_sha(prov):
    core = {
        "vlact_sha256": prov.get("vlact_sha256", ""),
        "resnet_sha256": prov.get("resnet_sha256", prov.get("resnet_expected_sha256", "")),
        "models": prov.get("models", {}),
    }
    if "verification" in prov:
        core["verification"] = prov["verification"]
        core["weight_file_sizes"] = prov["weight_file_sizes"]
    if prov.get("prebuilt_inputs"):
        core["prebuilt_inputs"] = True
        core["pack_ids"] = prov.get("pack_ids", {})
        core["models"] = {k: {**v, "small_file_sha256": {}} for k, v in core["models"].items()}
    elif "packs_manifest_sha256" in prov:
        core["packs_manifest_sha256"] = prov["packs_manifest_sha256"]
    else:
        core["raw_manifest_sha256"] = prov.get("raw_manifest_sha256", "")
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def _merge_and_check_provenance(old_prov, new_prov):
    if old_prov.get("verification") != new_prov.get("verification"):
        raise ValueError("Asset verification mode differs. Use the original verification mode or choose a new run tag.")
    if "resnet_sha256" in old_prov and "resnet_expected_sha256" in new_prov:
        old_prov = dict(old_prov)
        old_prov["resnet_expected_sha256"] = old_prov.pop("resnet_sha256")
    if "resnet_expected_sha256" in old_prov and "resnet_sha256" in new_prov:
        new_prov = dict(new_prov)
        new_prov["resnet_expected_sha256"] = new_prov.pop("resnet_sha256")
    if old_prov.get("prebuilt_inputs"):
        if old_prov.get("pack_ids") != new_prov.get("pack_ids"):
            raise ValueError("Pack split or normalization differs from training")
        new_prov = dict(new_prov, prebuilt_inputs=True)
        models = dict(old_prov["models"])
        for repo, model in models.items():
            if not model.get("small_file_sha256"):
                small = new_prov["models"].get(repo, {}).get("small_file_sha256", {})
                models[repo] = {**model, "small_file_sha256": small}
        old_prov = dict(old_prov, models=models)
    elif new_prov.get("prebuilt_inputs"):
        raise ValueError("Cannot replace an existing asset record with unverified inputs")
    for key in ("vlact_sha256", "resnet_sha256", "resnet_expected_sha256", "models", "weight_file_sizes"):
        if old_prov.get(key) != new_prov.get(key):
            raise ValueError("Asset provenance differs. Choose a new run tag.")
    old_raw = str(old_prov.get("raw_manifest_sha256") or "")
    new_raw = str(new_prov.get("raw_manifest_sha256") or "")
    if old_raw and new_raw and old_raw != new_raw:
        raise ValueError("Asset provenance differs. Choose a new run tag.")
    old_packs = old_prov.get("packs_manifest_sha256")
    new_packs = new_prov.get("packs_manifest_sha256")
    if old_packs is not None and new_packs is not None:
        if set(old_packs) != set(new_packs):
            raise ValueError("Asset provenance differs. Choose a new run tag.")
        merged_packs = {}
        for pk_t in sorted(old_packs):
            o_raw = old_packs[pk_t]
            n_raw = new_packs[pk_t]
            if isinstance(o_raw, dict) and isinstance(n_raw, dict):
                for req_k in ("manifest", "fit_stats"):
                    if o_raw.get(req_k) != n_raw.get(req_k):
                        raise ValueError("Asset provenance differs. Choose a new run tag.")
                if "csdw" in o_raw and "csdw" in n_raw and o_raw["csdw"] != n_raw["csdw"]:
                    raise ValueError("Asset provenance differs. Choose a new run tag.")
                m_ent = dict(o_raw)
                m_ent.update(n_raw)
                merged_packs[pk_t] = m_ent
            elif o_raw != n_raw:
                raise ValueError("Asset provenance differs. Choose a new run tag.")
            else:
                merged_packs[pk_t] = n_raw
        new_prov = {**new_prov, "packs_manifest_sha256": merged_packs}
    merged = dict(new_prov)
    if (not new_raw) and old_raw:
        merged["raw_manifest_sha256"] = old_raw
    if new_packs is None and old_packs is not None:
        merged["packs_manifest_sha256"] = old_packs
    return merged


def _validate_pack_12d_stats(pack_dir, manifest):
    if int(manifest.get("action_dim", 7)) != 12:
        return
    stats_p = Path(pack_dir) / "fit_stats_singletask.json"
    if not stats_p.is_file():
        raise FileNotFoundError(f"Missing 12D pack stats: {stats_p}")
    stats = read_json(stats_p)
    b1_diag = stats.get("b1_diagnostics") or {}
    req_robs = set(manifest.get("robot_names") or ())
    if (
        int(stats.get("schema_version", 0)) < 63
        or (not b1_diag)
        or (not req_robs.issubset(set(b1_diag.keys())))
        or (not all(isinstance(d, dict) and d.get("b1_arm_active_only") is True for d in b1_diag.values()))
    ):
        raise ValueError("Legacy 12D pack lacks base-drive masking (schema_version>=63); rebuild packs under a new run tag.")


def prepare_pack(r, run):
    build, score = r.prepare()
    if not (r.pack / "manifest.json").is_file():
        if not r.smoke:
            require_space(r.root, 240 if r.rc else 34)
        run(build)
    manifest = read_json(r.pack / "manifest.json")
    if not re.fullmatch("[a-f0-9]{64}", manifest.get("trajectory_sha256", "")):
        raise ValueError("Pack lacks trajectory provenance. Rebuild under a new run tag.")
    if manifest["action_dim"] != int(r.mode[:-1]) or manifest["num_views"] != (3 if r.rc else 2):
        raise ValueError("Pack schema mismatch")
    if (not r.rc or r.smoke) and manifest["tasks"] != [r.task]:
        raise ValueError("Wrong task")
    if not (r.pack / "rgb.npy").is_file() or not (r.pack / "episode_offsets.npy").is_file():
        raise ValueError("Missing RGB pack")
    _validate_pack_12d_stats(r.pack, manifest)
    if not (r.pack / "csdw_weights_gamma0p37.npz").is_file():
        run(score)
    return [r.pack / name for name in ("manifest.json", "rgb.npy", "episode_offsets.npy", "fit_256.hdf5",
                                      "holdout_256.hdf5", "fit_stats_singletask.json", "csdw_weights_gamma0p37.npz")]


def smoke_slow_commands(recipe, kind):
    cmd = recipe.slow(kind)
    yield dataclasses.replace(cmd, args=(*cmd.args, "--stop_at_step", "1"))
    yield dataclasses.replace(cmd, args=(*cmd.args, "--resume_from_state_dir",
                                         str(recipe.slow_dir(kind) / "resume_state")))


def smoke_commands(recipe):
    for kind in ("motion", "cmd"):
        yield from smoke_slow_commands(recipe, kind)
    yield calibration([recipe])
    yield from recipe.caches("motion")
    yield recipe.fast("Base", 42, recipe.out / "caf_42")
    yield from recipe.caches("cmd", wrist=False)
    yield recipe.a2c2()
    for kind, path in (("caf_vla", recipe.out / "caf_42/fast_final.pt"),
                       ("spindle", recipe.spindle / (recipe.robot + ".pt")),
                       ("a2c2", recipe.out / "a2c2/final.pt")):
        yield recipe.evaluate(kind, recipe.out / f"{kind}.json", "smoke", weights=path)


def restore_slow(path, root, tag=None, remote_prefix="", results_repo=""):
    from huggingface_hub import HfApi

    repo_id = _resolve_results_repo(results_repo)
    eff_prefix = (remote_prefix or f"runs/{tag or root.name}").strip("/")
    _, receipt = verify_archived_slow_receipt(
        root,
        path,
        repo_id=repo_id,
        remote_prefix=eff_prefix,
        check_remote_identity=True,
    )
    api = HfApi(token=os.environ["HF_TOKEN"])
    if api.dataset_info(repo_id).private is not True:
        raise PrivacyError("Cannot restore from a public dataset")
    temp = path.with_suffix(f".{uuid.uuid4().hex}.restore.tmp")
    try:
        with tempfile.TemporaryDirectory(prefix="caf_hf_restore_") as td:
            try:
                source = api.hf_hub_download(
                    repo_id, receipt["remote"], repo_type="dataset", force_download=True, cache_dir=td
                )
            except TypeError:
                source = api.hf_hub_download(repo_id, receipt["remote"], repo_type="dataset", force_download=True)
            shutil.copyfile(source, temp)
        if sha256_file(temp) != receipt["sha256"]:
            raise ArtifactMismatch("Restored checkpoint differs from verified archive")
        with job_fence():
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _read_control_json(path):
    return _retry_control_io(lambda: read_json(path))


def _stat_if_present(path):
    try:
        return path.stat()
    except FileNotFoundError:
        return None


def _control_stat(path):
    return _retry_control_io(lambda: _stat_if_present(path))


@contextlib.contextmanager
def _prepare_slow_launch(cmd, folder, width):
    if os.environ.get("CAF_STAGE_RESUME", "0").strip() != "1":
        yield cmd
        return

    from caf_vla import ckpt_io
    from caf_vla.train_stage1_slow import (
        _managed_resume_target, _validate_resume_for_load, discover_resume_state,
    )

    def check_source():
        with job_fence():
            if _managed_resume_target(folder / "resume_state") != source:
                raise RuntimeError("Active resume slot changed during pre-launch staging")

    started = time.monotonic()
    interval = int(cmd.args[cmd.args.index("--resume_save_every_steps") + 1])
    first_save = int(cmd.args[cmd.args.index("--resume_first_save_steps") + 1]) if "--resume_first_save_steps" in cmd.args else interval
    with job_fence():
        source = discover_resume_state(
            folder, resume_save_every_steps=interval, resume_first_save_steps=first_save,
            expected_world_size=width, no_deepspeed=False, verify_payloads=False,
        )
    if source is None:
        fresh = dataclasses.replace(cmd, args=(*cmd.args, "--expect_no_resume"))
        check_cli(fresh)
        yield fresh
        return
    if not ckpt_io.is_nas_path(source):
        yield cmd
        return
    max_steps = int(cmd.args[cmd.args.index("--max_steps_override") + 1])
    target = cmd.args[cmd.args.index("--target_type") + 1]
    seed = int(cmd.args[cmd.args.index("--seed") + 1])
    expected = dict(world_size=width, max_steps=max_steps, seed=seed, target_type=target)
    print(f"[PERF] phase=prelaunch_resume task={folder.name} width={width}", flush=True)
    for attempt in range(2):
        check_source()
        staged = ckpt_io.stage_ckpt_for_load(source, force=True, allow_direct_fallback=False, stop=current_stop_event())
        if staged == source or ckpt_io.is_nas_path(staged):
            raise RuntimeError("Refusing to launch all ranks against an unstaged NAS checkpoint")
        try:
            check_source()
            try:
                ckpt_io.pin_prepared_resume(source, staged, owner_pid=os.getpid())
                meta = _validate_resume_for_load(
                    staged, source, expected, world_size=width, no_deepspeed=False, rank_filter=None,
                    stop_at_step=max_steps, prelaunch=True,
                )
            except (ValueError, RuntimeError, FileNotFoundError, EOFError, KeyError, pickle.UnpicklingError) as exc:
                if attempt:
                    raise
                check_source()
                _retry_control_io(lambda: ckpt_io.confirm_prepared_source(source, staged), stop=current_stop_event())
                _validate_resume_for_load(
                    source, source, expected, world_size=width, no_deepspeed=False, rank_filter=None,
                    stop_at_step=max_steps, prelaunch=True,
                )
                check_source()
                ckpt_io.reject_staged_resume(staged, source)
                print(f"[WARN] Rebuilding invalid local resume once ({type(exc).__name__})", flush=True)
                continue
            _retry_control_io(lambda: ckpt_io.confirm_prepared_source(source, staged), stop=current_stop_event())
            check_source()
            print(
                f"[PERF] phase=prelaunch_ready task={folder.name} step={meta['successful_steps']} "
                f"duration_s={time.monotonic() - started:.2f}",
                flush=True,
            )
            prepared = dataclasses.replace(cmd, args=(*cmd.args,
                "--prepared_resume_source", str(source), "--prepared_resume_local", str(staged),
                "--prepared_resume_parent", str(os.getpid()),
            ))
            check_cli(prepared)
            yield prepared
            return
        finally:
            ckpt_io.unpin_ckpt_for_pid(staged)


def train_slow(r, kind, seed, sync, run):
    if os.environ.get("CAF_FRESH_INPUTS") == "1" and _job_lease.get() is not None:
        return _run_slow(r, kind, seed, sync, run)
    slow_lock = r.root / "cluster_queue" / "slow_locks" / f"{r.task}_{kind}_{seed}.lock"
    stop_ev = current_stop_event()
    with claim(
        slow_lock,
        acquire_stop=stop_ev if stop_ev is not None else threading.Event(),
    ) as slow_lease:
        if not slow_lease:
            raise RuntimeError(f"Conflicting concurrent slow training lock held for {r.task}/{kind}_{seed}")
        aux_scope = _aux_job_lease.set(slow_lease)
        try:
            return _run_slow(r, kind, seed, sync, run)
        finally:
            _aux_job_lease.reset(aux_scope)


def _run_slow(r, kind, seed, sync, run):
    folder = r.slow_dir(kind, seed)
    path = r.ckpt(kind, seed)
    rm_chk = folder / "resume_state" / "resume_meta.json"
    try:
        has_rm_chk = _control_stat(rm_chk) is not None
    except OSError as exc:
        raise RuntimeError(f"Cannot inspect resume_meta.json for {r.task}/{kind}_{seed}: {exc}") from exc
    if has_rm_chk and (not r.smoke):
        rm_doc = _read_control_json(rm_chk)
        ws_saved = rm_doc.get("world_size") if isinstance(rm_doc, dict) else None
        if isinstance(ws_saved, int) and (not isinstance(ws_saved, bool)) and ws_saved != int(r.width):
            raise ValueError(
                f"Active resume_state in {folder} requires world_size={ws_saved}, refusing slow training with width={r.width}"
            )
    complete_path = folder / "TRAINING_COMPLETE.json"
    if _control_stat(complete_path) is not None:
        try:
            existing_rcpt = _read_control_json(complete_path)
        except OSError as exc:
            raise RuntimeError(f"Cannot read existing TRAINING_COMPLETE.json inside slow lock for {r.task}/{kind}_{seed}: {exc}") from exc
        if not r.smoke:
            if not isinstance(existing_rcpt, dict):
                raise ValueError(f"Invalid existing TRAINING_COMPLETE.json in {folder}")
            pack_man = r.pack / "manifest.json"
            if not _retry_control_io(pack_man.is_file):
                raise FileNotFoundError(
                    f"Missing pack manifest {pack_man} while validating existing slow completion in {folder}"
                )
            cur_man = _read_control_json(pack_man)
            cur_msha = cur_man.get("manifest_sha256") if isinstance(cur_man, dict) else None
            if (not isinstance(cur_msha, str)) or (not cur_msha):
                raise ValueError(f"Pack manifest missing manifest_sha256 at {pack_man}")
            if existing_rcpt.get("manifest_sha256") != cur_msha:
                raise ValueError(
                    f"Existing slow TRAINING_COMPLETE.json manifest_sha256 mismatch in {folder}: "
                    f"{existing_rcpt.get('manifest_sha256')!r} != {cur_msha!r}"
                )
            stats_p = r.pack / "fit_stats_singletask.json"
            if not _retry_control_io(stats_p.is_file):
                raise FileNotFoundError(
                    f"Missing pack stats {stats_p} while validating existing slow completion in {folder}"
                )
            from caf_vla.data_pack import resolve_stats_bundle

            cur_stats = _read_control_json(stats_p)
            sb = resolve_stats_bundle(cur_stats, expected_manifest_sha256=cur_msha)
            cur_nsha = str(sb["normalizer_sha256"])
            if existing_rcpt.get("normalizer_sha256") != cur_nsha:
                raise ValueError(
                    f"Existing slow TRAINING_COMPLETE.json normalizer_sha256 mismatch in {folder}: "
                    f"{existing_rcpt.get('normalizer_sha256')!r} != {cur_nsha!r}"
                )
    if not _retry_control_io(path.exists) and _retry_control_io(path.with_suffix(".archived.json").is_file):
        if not getattr(sync, "enabled", False):
            raise FileNotFoundError(
                f"Slow checkpoint {path} was archived and removed locally, and remote restore is disabled in local/offline mode."
            )
        restore_slow(path, r.root, tag=sync.tag, remote_prefix=sync.remote_prefix, results_repo=sync.repo_id)
    if _control_stat(complete_path) is None:
        if r.smoke:
            start, resume = smoke_slow_commands(r, kind)
            if not (folder / "resume_state").is_dir():
                run(start)
            if not (folder / "resume_state").is_dir():
                raise RuntimeError("Smoke run failed to publish a resume slot")
            run(resume)
        else:
            _soft_require_space(
                r.root,
                132,
                primary=True,
                hard_floor_gib=20,
                warn_only=bool(getattr(sync, "warn_only_space", False)),
            )
            cmd = r.slow(kind, seed)
            with _prepare_slow_launch(cmd, folder, int(r.width)) as prepared:
                run(prepared)
    if not _retry_control_io(complete_path.is_file) or not _retry_control_io(path.is_file):
        raise RuntimeError(f"Missing final slow export in {folder}")
    from caf_vla.train_stage1_slow import discard_resume, retire_interrupted_saves

    receipt = _read_control_json(complete_path)
    if (
        receipt["successful_steps"] != r.steps
        or receipt["max_steps"] != r.steps
        or receipt["seed"] != seed
        or receipt["target_type"] != ("motion" if kind == "motion" else "cmd")
        or receipt["allow_tf32"] is not False
        or receipt.get("use_csdw_weights") is not (kind == "csdw")
        or receipt.get("smoke_run") is not r.smoke
        or receipt.get("final_ckpt_sha256") != _retry_control_io(lambda: slow_checkpoint_sha(path, receipt))
        or not _retry_control_io(path.stat).st_size
    ):
        raise ValueError("Unexpected slow completion metadata")
    with job_fence():
        discard_resume(folder, after_completion=True)
        retire_interrupted_saves(folder, after_completion=True)
    return [folder / "TRAINING_COMPLETE.json", path]


def pilot_train(r, sync, run):
    run = CompletedCommands(r, run)
    fast_cmds = [r.fast(name, 42, r.out / "pilot" / name) for name in CANDIDATES]
    if not all(run.ready(cmd) for cmd in fast_cmds):
        for cmd in r.caches("motion"):
            run(cmd)
    outs = []
    for cmd in fast_cmds:
        run(cmd)
        outs.extend(command_artifacts(cmd, r.robot))
    sync.archive(r.out / "pilot")
    return outs


def pilot_task(r, sync, run):
    run = CompletedCommands(r, run)
    fast_cmds = [r.fast(name, 42, r.out / "pilot" / name) for name in CANDIDATES]
    if not all(run.ready(cmd) for cmd in fast_cmds):
        for cmd in r.caches("motion"):
            run(cmd)
    for name in CANDIDATES:
        for cmd in r.pilot(name):
            run(cmd)
    sync.archive(r.out / "pilot")
    return list(result_files(r.out / "pilot"))


def result_files(folder):
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix in (".pt", ".json", ".jsonl") and not any(
            part.startswith(".") or part.endswith(".failures") or part in ("server_logs", "wandb", "swanlog")
            for part in path.relative_to(folder).parts
        ):
            yield path


def report_digest(root, paths):
    entries = [(p.relative_to(root).as_posix(), sha256_file(p)) for p in sorted(paths)]
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def pilot_digest(root):
    return report_digest(root, (root / "results" / task / "pilot" / f"{candidate}.json"
                                for task in CORE6_FAST for candidate in CANDIDATES))


def summary_digest(root, tasks, portfolio=PORTFOLIO_CANDIDATES, eval_non_primary_pool="dev50", *, include_offline_calib=False):
    portfolio = _norm_portfolio(portfolio)
    primary_cand = primary_candidate_for(portfolio)
    dormant = _dormant_main_stems(portfolio, eval_non_primary_pool)
    parts = (
        ("main", "dev_cand", "a2c2", "cmd_fresh", "cmd_stale_trained", "caf_stale_trained", "no_wrist", "ungated")
        if (str(eval_non_primary_pool) == "dev50" and len(portfolio) > 1)
        else ("main", "a2c2", "cmd_fresh", "cmd_stale_trained", "caf_stale_trained", "no_wrist", "ungated")
    )
    if include_offline_calib:
        parts = (*parts, "calib_ablation")
    paths = []
    for task in tasks:
        folder = root / "results" / task
        for part in parts:
            if (folder / part).is_dir():
                paths.extend(
                    p
                    for p in (folder / part).glob("*.json")
                    if not p.name.startswith(".") and not (part == "main" and p.stem in dormant)
                )
        for name in (*portfolio, f"{primary_cand}_s43", f"{primary_cand}_s44"):
            cd = folder / "cand" / name
            if cd.is_dir():
                paths.extend(p for p in cd.glob("*.json") if not p.name.startswith("."))
    entries = [(p.relative_to(root).as_posix(), sha256_file(p)) for p in sorted(set(paths))]
    entries.append(("portfolio", ",".join(portfolio)))
    entries.append(("include_offline_calib", str(bool(include_offline_calib))))
    entries.append(("eval_non_primary_pool", str(eval_non_primary_pool)))
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def lock_winner(root):
    scores = {}
    for candidate in CANDIDATES:
        scores[candidate] = {}
        for task in CORE6_FAST:
            report = read_json(root / "results" / task / "pilot" / f"{candidate}.json")
            episodes = report["episodes"]
            validate_trials(report, (task,), "mg12_dev50", "caf_vla", 42)
            scores[candidate][task] = sum(bool(ep["success"]) for ep in episodes)
    doc = {"candidate": select_champion(scores), "successes": scores, "priority": list(PREFERENCE)}
    lock = root / "champion.json"
    if lock.exists() and read_json(lock) != doc:
        raise RuntimeError("Locked candidate changed")
    write_json(lock, doc)


def _run_feature_pair(recipe, kind, run, *, wrist=True):
    from caf_vla.ckpt_io import temporary_checkpoint_inputs

    outputs = []
    with temporary_checkpoint_inputs():
        for cmd in recipe.caches(kind, 42, wrist=wrist):
            run(cmd)
            outputs.extend(command_artifacts(cmd, recipe.robot))
    return outputs


def benchmark_train(r, portfolio, include_csdw, track, sync, run):
    from caf_vla.ckpt_io import temporary_checkpoint_inputs

    portfolio = _norm_portfolio(portfolio)
    _soft_require_space(
        r.root,
        420 if r.rc else 100,
        primary=getattr(sync, "primary", True),
        hard_floor_gib=30,
        warn_only=bool(getattr(sync, "warn_only_space", False)),
    )
    run = CompletedCommands(r, run)
    primary_cand = primary_candidate_for(portfolio)
    a2_cmd = r.a2c2(peak=True)
    cmd_fresh_train = r.fast(primary_cand, 42, r.out / "cmd_fresh", kind="cmd")
    cmd_stale_train = r.fast(primary_cand, 42, r.out / "cmd_stale_trained", kind="cmd", feedback_mode="stale")
    need_a2 = not run.ready(a2_cmd)
    pending_cmd = [cmd for cmd in (cmd_fresh_train, cmd_stale_train) if not run.ready(cmd)]
    if need_a2 or pending_cmd:
        _run_feature_pair(r, "cmd", run, wrist=bool(pending_cmd))
    if need_a2:
        run(a2_cmd)
    run.fast_variants(pending_cmd)
    sync.archive(r.out / "a2c2")
    sync.archive(r.out / "cmd_fresh")
    sync.archive(r.out / "cmd_stale_trained")
    cleanup_features(r, "cmd", 42)
    outs = [
        *command_artifacts(a2_cmd, r.robot),
        *command_artifacts(cmd_fresh_train, r.robot),
        *command_artifacts(cmd_stale_train, r.robot),
    ]
    ordered_cands = [primary_cand] + [name for name in portfolio if name != primary_cand]
    motion_cmds = [
        r.fast(
            name,
            42,
            r.out / "cand" / name,
            peak=(name == primary_cand),
            soup=(name == primary_cand),
        )
        for name in ordered_cands
    ]
    motion_cmds.extend(
        [
            r.fast(primary_cand, s_extra, r.out / "cand" / f"{primary_cand}_s{s_extra}")
            for s_extra in (43, 44)
        ]
    )
    motion_cmds.extend(
        [
            r.fast(primary_cand, 42, r.out / "no_wrist", no_wrist=True),
            r.fast(primary_cand, 42, r.out / "ungated", ungated=True),
            r.fast(primary_cand, 42, r.out / "grip_head", use_gripper_head=True, lambda_g=0.05),
            r.fast(primary_cand, 42, r.out / "caf_stale_trained", feedback_mode="stale"),
            r.fast(primary_cand, 42, r.out / "tr16", train_horizon=16),
            r.fast(primary_cand, 42, r.out / "single_qr1", mode="single_contact_gated"),
            r.fast(primary_cand, 42, r.out / "live_kv", visual_readout_mode="live_kv"),
        ]
    )
    if r.rc:
        motion_cmds.append(r.fast(primary_cand, 42, r.out / "zero_ctx", zero=True))
    primary_fast = r.out / "cand" / primary_cand / "fast_final.pt"
    post_cmds = [
        r.fast(
            primary_cand,
            42,
            r.out / "motion_rpred",
            residual_target_mode="r_pred",
            reference_fast=primary_fast,
        ),
        r.qfixed(primary_fast),
        r.diag_parity(primary_fast),
    ]
    if not all(run.ready(cmd) for cmd in (*motion_cmds, *post_cmds)):
        _run_feature_pair(r, "motion", run)
    run.fast_variants(motion_cmds)
    for cmd in motion_cmds:
        outs.extend(command_artifacts(cmd, r.robot))
    with temporary_checkpoint_inputs():
        for cmd in post_cmds:
            run(cmd)
            outs.extend(command_artifacts(cmd, r.robot))
    archive_subs = ("cand", "no_wrist", "ungated", "grip_head", "caf_stale_trained", "tr16", "single_qr1", "live_kv", "motion_rpred")
    if r.rc:
        archive_subs = (*archive_subs, "zero_ctx")
    for sub in archive_subs:
        sync.archive(r.out / sub)
    diag_paths = [p for p in (r.out / "qfixed.json", r.out / "diag_parity.json") if p.is_file()]
    if diag_paths and getattr(sync, "primary", True) and hasattr(sync, "send_many"):
        sync.send_many(diag_paths)
    cleanup_features(r, "motion", 42)
    return outs


def _deferred_main_commands(r, portfolio):
    primary_cand = primary_candidate_for(portfolio)
    cmd_fresh_train = r.fast(primary_cand, 42, r.out / "cmd_fresh", kind="cmd")
    cmd_stale_train = r.fast(primary_cand, 42, r.out / "cmd_stale_trained", kind="cmd", feedback_mode="stale")
    motion_cmds = [r.fast(name, 42, r.out / "cand" / name, peak=False) for name in portfolio]
    motion_cmds.extend(
        r.fast(primary_cand, s_extra, r.out / "cand" / f"{primary_cand}_s{s_extra}") for s_extra in (43, 44)
    )
    motion_cmds.append(r.fast(primary_cand, 42, r.out / "caf_stale_trained", feedback_mode="stale"))
    motion_cmds.append(r.fast(primary_cand, 42, r.out / "no_wrist", no_wrist=True))
    motion_cmds.append(r.fast(primary_cand, 42, r.out / "ungated", ungated=True))
    if r.rc:
        motion_cmds.append(r.fast(primary_cand, 42, r.out / "zero_ctx", zero=True))
    return [r.a2c2(), cmd_fresh_train, cmd_stale_train, *motion_cmds]


def benchmark(r, portfolio, include_csdw, track, sync, run, *, eval_deferred=False, eval_non_primary_pool="dev50"):
    portfolio = _norm_portfolio(portfolio)
    _soft_require_space(r.root, 20 if eval_deferred else (420 if r.rc else 100), primary=getattr(sync, "primary", True), hard_floor_gib=20 if eval_deferred else 40)
    run = CompletedCommands(r, run)
    primary_cand = primary_candidate_for(portfolio)
    _, cmd_fresh_train, cmd_stale_train, *motion_cmds = _deferred_main_commands(r, portfolio)
    if eval_deferred:
        _require_deferred_files([r.a2c2(), cmd_fresh_train, cmd_stale_train, *motion_cmds], r.task)
    a2_ready = run.ready(r.a2c2()) or (eval_deferred and _deferred_trained_ready(r.a2c2()))
    cf_ready = run.ready(cmd_fresh_train) or (eval_deferred and _deferred_trained_ready(cmd_fresh_train))
    cs_ready = run.ready(cmd_stale_train) or (eval_deferred and _deferred_trained_ready(cmd_stale_train))
    pending_motion = [cmd for cmd in motion_cmds if not (run.ready(cmd) or (eval_deferred and _deferred_trained_ready(cmd)))]
    if eval_deferred and (pending_motion or not (a2_ready and cf_ready and cs_ready)):
        raise RuntimeError("Deferred evaluation cannot schedule training")
    final = r.out / "main"
    final.mkdir(parents=True, exist_ok=True)
    for kind in ("vla_motion", "vla_motion_track", "space_style", "vla_cmd", "spindle"):
        fast = r.spindle / (r.robot + ".pt") if kind == "spindle" else None
        sp_mode = "online_split_a" if kind == "spindle" else None
        run(r.evaluate(kind, final / f"{kind}.json", weights=fast, spindle_expected_mode=sp_mode, eval_seed=42))
    if not r.rc or include_csdw:
        run(r.evaluate("vla_cmd", final / "csdw.json", slow="csdw", eval_seed=42))
    if not (a2_ready and cf_ready and cs_ready):
        for cmd in r.caches("cmd", 42, wrist=not (cf_ready and cs_ready)):
            run(cmd)
    if not a2_ready:
        run(r.a2c2())
    if not cf_ready:
        run(cmd_fresh_train)
    if not cs_ready:
        run(cmd_stale_train)
    run(r.evaluate("a2c2", final / "a2c2.json", weights=r.out / "a2c2" / "final.pt", eval_seed=42))
    run(
        r.evaluate(
            "cmd_fresh",
            final / "cmd_fresh.json",
            seed=42,
            slow="cmd",
            weights=r.out / "cmd_fresh" / "fast_final.pt",
            exec_horizon=8,
            eval_seed=42,
        )
    )
    run(
        r.evaluate(
            "cmd_fresh",
            final / "cmd_stale_full.json",
            seed=42,
            slow="cmd",
            weights=r.out / "cmd_fresh" / "fast_final.pt",
            exec_horizon=8,
            force_anchor_wrist=True,
            force_anchor_proprio=True,
            eval_seed=42,
        )
    )
    run(
        r.evaluate(
            "cmd_stale",
            final / "cmd_stale_trained.json",
            seed=42,
            slow="cmd",
            weights=r.out / "cmd_stale_trained" / "fast_final.pt",
            exec_horizon=8,
            eval_seed=42,
        )
    )
    sync.archive(r.out / "a2c2")
    sync.archive(r.out / "cmd_fresh")
    sync.archive(r.out / "cmd_stale_trained")
    cleanup_features(r, "cmd", 42)
    if pending_motion:
        for cmd in r.caches("motion", 42):
            run(cmd)
        for cmd in pending_motion:
            run(cmd)
    blind_cands = portfolio if eval_non_primary_pool == "blind50" else (primary_cand,)
    for name in blind_cands:
        for eval_seed in SEEDS:
            if name == primary_cand and eval_seed != 42:
                fast_w = r.out / "cand" / f"{name}_s{eval_seed}" / "fast_final.pt"
                m_seed = eval_seed
            else:
                fast_w = r.out / "cand" / name / "fast_final.pt"
                m_seed = 42
            run(r.evaluate("caf_vla", final / f"cand_{name}_s{eval_seed}.json", seed=m_seed, weights=fast_w, eval_seed=eval_seed))
    if eval_non_primary_pool == "dev50" and len(portfolio) > 1:
        dev_cand_dir = r.out / "dev_cand"
        dev_cand_dir.mkdir(parents=True, exist_ok=True)
        for name in portfolio:
            fast_w = r.out / "cand" / name / "fast_final.pt"
            run(r.evaluate("caf_vla", dev_cand_dir / f"cand_{name}_s42.json", split="dev50", seed=42, weights=fast_w, eval_seed=42))
    primary_fast = r.out / "cand" / primary_cand / "fast_final.pt"
    run(r.evaluate("caf_vla", final / "caf_stale.json", seed=42, weights=primary_fast, force_anchor_wrist=True, eval_seed=42))
    run(
        r.evaluate(
            "caf_vla",
            final / "caf_stale_full.json",
            seed=42,
            weights=primary_fast,
            force_anchor_wrist=True,
            force_anchor_proprio=True,
            eval_seed=42,
        )
    )
    run(
        r.evaluate(
            "caf_stale",
            final / "caf_stale_trained.json",
            seed=42,
            weights=r.out / "caf_stale_trained" / "fast_final.pt",
            eval_seed=42,
        )
    )
    run(r.evaluate("caf_vla", final / "no_wrist.json", seed=42, weights=r.out / "no_wrist" / "fast_final.pt", eval_seed=42))
    run(r.evaluate("caf_vla", final / "ungated.json", seed=42, weights=r.out / "ungated" / "fast_final.pt", eval_seed=42))
    if not r.rc:
        from caf_vla.build_pack import TASK_TO_HDF5

        gt_raw = r.raw / "mimicgen_120d" / TASK_TO_HDF5[r.task]
        if eval_deferred and not gt_raw.is_file():
            print(f"[WARN] Skipping gt_state_action_diag for {r.task} (raw HDF5 absent in deferred eval: {gt_raw})", file=sys.stderr, flush=True)
        else:
            run(r.gt(primary_fast))
    cleanup_features(r, "motion", 42)
    sync.archive(r.out)
    return list(result_files(r.out))


def validate_trials(row, tasks, pool, kind, seed, name=None, winner=None, eval_seed=None):
    from caf_vla.eval_parallel import LOCKED_TEST_POOLS, SEED_POOLS

    first, last = SEED_POOLS[pool]
    if row.get("use_csdw_weights") is not (name == "csdw"):
        raise ValueError("CSDW identity mismatch")
    if row.get("smoke_run") is not False or pool == "smoke":
        raise ValueError("Smoke results are ineligible")
    steps = row.get("num_inference_timesteps")
    if pool in LOCKED_TEST_POOLS and (type(steps) is not int or steps != 4):
        raise ValueError("Locked protocol requires four Euler steps")
    expected_horizon = 8
    exp_eval_seed = seed if eval_seed is None else int(eval_seed)
    actual_eval_seed = row.get("eval_seed", row.get("model_seed"))
    if (
        row["pool"] != pool
        or row["model_seed"] != seed
        or actual_eval_seed != exp_eval_seed
        or row["exec_horizon"] != expected_horizon
        or row["allow_tf32"] is not False
        or row["policy_kind"] != kind
        or set(row["per_task"]) != set(tasks)
    ):
        raise ValueError("Ineligible evaluation metadata")
    if name == "caf_stale":
        iv = row.get("interventions") or {}
        if not bool(iv.get("force_anchor_wrist", False)):
            raise ValueError("Frozen wrist ablation requires force_anchor_wrist")
        if bool(iv.get("force_anchor_proprio", False)):
            raise ValueError("caf_stale must preserve live proprioception")
    elif name in ("caf_stale_full", "cmd_stale_full"):
        iv = row.get("interventions") or {}
        if not (bool(iv.get("force_anchor_wrist", False)) and bool(iv.get("force_anchor_proprio", False))):
            raise ValueError("Full stale ablation requires both force_anchor_wrist and force_anchor_proprio")
    elif isinstance(row.get("interventions"), dict) and (
        row["interventions"].get("force_anchor_wrist") or row["interventions"].get("force_anchor_proprio")
    ):
        raise ValueError("Unexpected force_anchor_wrist or force_anchor_proprio intervention")
    if kind in ("cmd_fresh", "cmd_stale") or name in ("cmd_fresh", "cmd_stale_full", "cmd_stale_trained"):
        cfg_cf = row.get("resolved_fast_cfg")
        if not isinstance(cfg_cf, dict):
            raise ValueError(f"Missing resolved_fast_cfg for {name or kind}")
        if (
            cfg_cf.get("use_wrist_vis") is not True
            or cfg_cf.get("mode") != "dual_gated_e2e"
            or cfg_cf.get("visual_readout_mode") != "regime_split_gated"
            or cfg_cf.get("free_bound_std") is None
        ):
            raise ValueError(f"{name or kind} report does not match primary dual_gated_e2e config")
        if winner in ("V5", "DynamicV5"):
            if cfg_cf.get("use_motion_shortfall") is not True:
                raise ValueError(f"{name or kind} report missing V5 shortfall flag")
            if cfg_cf.get("shortfall_mode") not in (None, "cmd_prev_plan"):
                raise ValueError(f"{name or kind} V5 must use shortfall_mode=cmd_prev_plan")
        tcfg_cf = row.get("fast_ckpt_train_cfg")
        if isinstance(tcfg_cf, dict):
            if tcfg_cf.get("residual_target_mode") not in (None, "cmd_pred"):
                raise ValueError(f"{name or kind} must use residual_target_mode=cmd_pred")
            want_fb = "stale" if (kind == "cmd_stale" or name == "cmd_stale_trained") else "fresh"
            if tcfg_cf.get("feedback_mode") not in (None, want_fb):
                raise ValueError(f"{name or kind} must use feedback_mode={want_fb}")
    is_cand_report = isinstance(name, str) and name.startswith("cand_")
    if kind in ("caf_vla", "caf_stale") and (
        is_cand_report
        or name in ("no_wrist", "ungated", "no_shortfall", "caf_stale", "caf_stale_full", "caf_stale_trained", "caf_42", "caf_43", "caf_44")
    ):
        cfg = row.get("resolved_fast_cfg")
        if not isinstance(cfg, dict):
            raise ValueError(f"Missing resolved_fast_cfg for {name}")
        if name == "no_wrist":
            if (
                cfg.get("use_wrist_vis") is not False
                or cfg.get("mode") != "dual_gated_e2e"
                or cfg.get("visual_readout_mode") != "regime_split_gated"
                or cfg.get("free_bound_std") is None
            ):
                raise ValueError("no_wrist report does not match frozen-wrist-removed dual_gated_e2e config")
        elif name == "ungated":
            if (
                cfg.get("use_wrist_vis") is not True
                or cfg.get("mode") != "ungated"
                or cfg.get("free_bound_std") is not None
            ):
                raise ValueError("ungated report does not match ungated ablation config")
        elif name == "no_shortfall":
            if (
                cfg.get("use_wrist_vis") is not True
                or cfg.get("mode") != "dual_gated_e2e"
                or cfg.get("use_motion_shortfall") is not False
            ):
                raise ValueError("no_shortfall report does not match Base ablation config")
        else:
            if (
                cfg.get("use_wrist_vis") is not True
                or cfg.get("mode") != "dual_gated_e2e"
                or cfg.get("visual_readout_mode") != "regime_split_gated"
                or cfg.get("free_bound_std") is None
            ):
                raise ValueError(f"{name} report does not match primary dual_gated_e2e config")
            cand_tag = winner
            if is_cand_report:
                cand_tag = name.removeprefix("cand_").rsplit("_s", 1)[0]
            if cand_tag in ("V5", "DynamicV5") and cfg.get("use_motion_shortfall") is not True:
                raise ValueError(f"{name} report missing V5 motion shortfall flag")
    required = {(task, value) for task in tasks for value in range(first, last + 1)}
    seen = {(ep["task"], ep["ep_seed"]) for ep in row["episodes"]}
    if (
        seen != required
        or len(row["episodes"]) != len(required)
        or any(type(ep["success"]) is not bool for ep in row["episodes"])
    ):
        raise ValueError("Incomplete or mismatched episode roster")


def summarize(
    root,
    tasks,
    portfolio,
    include_csdw,
    *,
    require_companions=False,
    eval_non_primary_pool="dev50",
    include_offline_calib=False,
):
    import numpy as np
    from caf_vla.robocasa_adapter import tasks_for_mode

    portfolio = _norm_portfolio(portfolio)
    primary_cand = primary_candidate_for(portfolio)
    blind_cands = portfolio if eval_non_primary_pool == "blind50" else (primary_cand,)
    dormant_main = _dormant_main_stems(portfolio, eval_non_primary_pool)
    tables = {}
    dev_tables = {}
    calib_tables = {}
    for task in tasks:
        mg = task in MG12
        suite = "mg12" if mg else task
        names = (task,) if mg else tasks_for_mode(task)
        pool = ("mg12" if mg else "rc24") + "_locked_blind50"
        expected = {
            "vla_motion",
            "vla_motion_track",
            "space_style",
            "vla_cmd",
            "spindle",
            "a2c2",
            "caf_stale",
            "caf_stale_full",
            "caf_stale_trained",
            "cmd_fresh",
            "cmd_stale_full",
            "cmd_stale_trained",
            "no_wrist",
            "ungated",
        }
        for cname in blind_cands:
            for s in SEEDS:
                expected.add(f"cand_{cname}_s{s}")
        if mg or include_csdw:
            expected.add("csdw")
        files = {
            p.stem: p
            for p in (root / "results" / task / "main").glob("*.json")
            if not p.name.startswith(".")
            and p.name != "space_style.space_calib.json"
            and p.stem not in dormant_main
        }
        if set(files) != expected:
            raise ValueError(f"Incomplete or unexpected method roster for {task}")
        for name, path in sorted(files.items()):
            row = read_json(path)
            if name.startswith("cand_"):
                cname, s_str = name.removeprefix("cand_").rsplit("_s", 1)
                ev_seed = int(s_str)
                exp_model_seed = ev_seed if cname == primary_cand else 42
                kind = "caf_vla"
                sub_dir = f"{cname}_s{ev_seed}" if (cname == primary_cand and ev_seed != 42) else cname
                expected_ckpt = root / "results" / task / "cand" / sub_dir / "fast_final.pt"
            else:
                ev_seed = 42
                exp_model_seed = 42
                kind = (
                    "caf_vla"
                    if name in ("caf_stale", "caf_stale_full", "no_wrist", "ungated")
                    else "caf_stale" if name == "caf_stale_trained"
                    else "cmd_fresh" if name == "cmd_stale_full"
                    else "cmd_stale" if name == "cmd_stale_trained"
                    else "vla_cmd" if name == "csdw"
                    else name
                )
                task_root = root / "results" / task
                if name == "a2c2":
                    expected_ckpt = task_root / "a2c2" / "final.pt"
                elif name in ("cmd_fresh", "cmd_stale_full"):
                    expected_ckpt = task_root / "cmd_fresh" / "fast_final.pt"
                elif name == "cmd_stale_trained":
                    expected_ckpt = task_root / "cmd_stale_trained" / "fast_final.pt"
                elif name in ("caf_stale", "caf_stale_full"):
                    expected_ckpt = task_root / "cand" / primary_cand / "fast_final.pt"
                elif name == "caf_stale_trained":
                    expected_ckpt = task_root / "caf_stale_trained" / "fast_final.pt"
                elif name in ("no_wrist", "ungated"):
                    expected_ckpt = task_root / name / "fast_final.pt"
                else:
                    expected_ckpt = None
            validate_trials(row, names, pool, kind, exp_model_seed, name, winner=primary_cand, eval_seed=ev_seed)
            if expected_ckpt is not None and expected_ckpt.is_file():
                row_sha = str(row.get("fast_ckpt_sha256") or "")
                if not re.fullmatch("[a-f0-9]{64}", row_sha) or row_sha != _fast_ckpt_sha256(expected_ckpt):
                    raise ValueError(f"Fast checkpoint SHA mismatch for {task}/{name}")
            method = tables.setdefault(suite, {}).setdefault(name, {})
            for episode in row["episodes"]:
                method.setdefault(episode["task"], {})[episode["ep_seed"]] = int(episode["success"])
        cal_dir = root / "results" / task / "calib_ablation"
        if include_offline_calib or (cal_dir.is_dir() and any(cal_dir.glob("*.json"))):
            for cal_name, cal_kind in (("spindle_offline", "spindle"), ("space_offline_b1", "space_style")):
                cal_p = cal_dir / f"{cal_name}.json"
                if not cal_p.is_file():
                    if include_offline_calib:
                        raise ValueError(f"Missing offline calib ablation report for {task}/{cal_name}")
                    continue
                cal_row = read_json(cal_p)
                validate_trials(cal_row, names, pool, cal_kind, 42, cal_name, winner=primary_cand, eval_seed=42)
                cm = calib_tables.setdefault(suite, {}).setdefault(cal_name, {})
                for episode in cal_row["episodes"]:
                    cm.setdefault(episode["task"], {})[episode["ep_seed"]] = int(episode["success"])
        if eval_non_primary_pool == "dev50" and len(portfolio) > 1:
            dev_pool = ("mg12" if mg else "rc24") + "_dev50"
            dev_dir = root / "results" / task / "dev_cand"
            dev_expected = {f"cand_{cname}_s42" for cname in portfolio}
            dev_files = {
                p.stem: p
                for p in (dev_dir.glob("*.json") if dev_dir.is_dir() else ())
                if not p.name.startswith(".")
            }
            if set(dev_files) != dev_expected:
                raise ValueError(f"Incomplete or unexpected dev50 candidate roster for {task}")
            for name, path in sorted(dev_files.items()):
                row = read_json(path)
                cname = name.removeprefix("cand_").rsplit("_s", 1)[0]
                expected_ckpt = root / "results" / task / "cand" / cname / "fast_final.pt"
                validate_trials(row, names, dev_pool, "caf_vla", 42, name, winner=primary_cand, eval_seed=42)
                if expected_ckpt.is_file():
                    row_sha = str(row.get("fast_ckpt_sha256") or "")
                    if not re.fullmatch("[a-f0-9]{64}", row_sha) or row_sha != _fast_ckpt_sha256(expected_ckpt):
                        raise ValueError(f"Fast checkpoint SHA mismatch for {task}/dev_cand/{name}")
                d_method = dev_tables.setdefault(suite, {}).setdefault(cname, {})
                for episode in row["episodes"]:
                    d_method.setdefault(episode["task"], {})[episode["ep_seed"]] = int(episode["success"])
    summary = {}
    for suite, methods in tables.items():
        ref_key = f"cand_{primary_cand}_s42"
        ref = methods[ref_key]
        rows = {}
        for method, trials in methods.items():
            if set(trials) != set(ref) or any(
                len(v) != 50 or set(v) != set(ref[t]) for t, v in trials.items()
            ):
                raise ValueError("Unpaired evaluation")
            by_task = {t: sum(values.values()) / 50 for t, values in trials.items()}
            diffs = np.array([[ref[t][k] - trial[k] for k in sorted(trial)] for t, trial in trials.items()])
            mean3_diffs = np.array(
                [
                    [
                        (
                            methods[f"cand_{primary_cand}_s42"][t][k]
                            + methods[f"cand_{primary_cand}_s43"][t][k]
                            + methods[f"cand_{primary_cand}_s44"][t][k]
                        )
                        / 3.0
                        - trial[k]
                        for k in sorted(trial)
                    ]
                    for t, trial in trials.items()
                ]
            )
            rng = np.random.default_rng(42)
            boot = [
                float(np.take_along_axis(diffs, rng.integers(50, size=diffs.shape), axis=1).mean())
                for _ in range(2000)
            ]
            rng_m = np.random.default_rng(42)
            boot_m = [
                float(np.take_along_axis(mean3_diffs, rng_m.integers(50, size=mean3_diffs.shape), axis=1).mean())
                for _ in range(2000)
            ]
            p95 = np.quantile(boot, [0.025, 0.975]).tolist()
            p95_m = np.quantile(boot_m, [0.025, 0.975]).tolist()
            rows[method] = {
                "by_task": by_task,
                "macro": float(np.mean(list(by_task.values()))),
                "caf_42_minus_method": float(diffs.mean()),
                "paired_95": p95,
                "paired_95_caf42_minus_method": p95,
                "paired_95_fixed_models_seedmean_minus_method": p95_m,
            }
        cand_summary = {}
        for cname in blind_cands:
            c_macros = [rows[f"cand_{cname}_s{s}"]["macro"] for s in SEEDS]
            cand_summary[cname] = {
                "mean": float(np.mean(c_macros)),
                "std": float(np.std(c_macros, ddof=1)),
                "by_eval_seed": {str(s): float(rows[f"cand_{cname}_s{s}"]["macro"]) for s in SEEDS},
            }
        dev_cand_summary = {}
        if suite in dev_tables:
            for cname, d_trials in dev_tables[suite].items():
                d_by_task = {t: sum(v.values()) / 50 for t, v in d_trials.items()}
                dev_cand_summary[cname] = {
                    "by_task": d_by_task,
                    "macro": float(np.mean(list(d_by_task.values()))),
                }
        primary_macros = [rows[f"cand_{primary_cand}_s{s}"]["macro"] for s in SEEDS]
        calib_summary = {}
        if suite in calib_tables:
            for cname_cal, c_trials in calib_tables[suite].items():
                if set(c_trials) != set(ref) or any(
                    len(v) != 50 or set(v) != set(ref[t]) for t, v in c_trials.items()
                ):
                    raise ValueError(f"Unpaired calib_ablation evaluation for {cname_cal}")
                c_by_task = {t: sum(v.values()) / 50 for t, v in c_trials.items()}
                c_diffs = np.array([[ref[t][k] - trial[k] for k in sorted(trial)] for t, trial in c_trials.items()])
                rng_c = np.random.default_rng(42)
                c_boot = [
                    float(np.take_along_axis(c_diffs, rng_c.integers(50, size=c_diffs.shape), axis=1).mean())
                    for _ in range(2000)
                ]
                calib_summary[cname_cal] = {
                    "by_task": c_by_task,
                    "macro": float(np.mean(list(c_by_task.values()))),
                    "caf_42_minus_method": float(c_diffs.mean()),
                    "paired_95": np.quantile(c_boot, [0.025, 0.975]).tolist(),
                }
        suite_doc = {
            "final": rows,
            "candidates": cand_summary,
            "dev_candidates": dev_cand_summary,
            "primary_candidate": primary_cand,
            "selection_protocol": (
                "prespecified_primary_blind50_non_primary_dev50"
                if eval_non_primary_pool == "dev50" and len(portfolio) > 1
                else "prespecified_primary_no_blind50_selection"
            ),
            "caf_mean": float(np.mean(primary_macros)),
            "caf_std": float(np.std(primary_macros, ddof=1)),
            "multi_train_seed": {
                "mean": float(np.mean(primary_macros)),
                "std": float(np.std(primary_macros, ddof=1)),
                "by_seed": {str(s): float(rows[f"cand_{primary_cand}_s{s}"]["macro"]) for s in SEEDS},
            },
            "seed_scope": "primary_3train_3eval_seeds_nonprimary_seed42",
            "stale_ablation_scope": "both_ood_interventions_and_trained_stale_2x2",
        }
        if calib_summary:
            suite_doc["calib_ablation"] = calib_summary
        summary[suite] = suite_doc
    write_json(root / "summary.json", summary)


def _log_summary_wandb(root, summary, winner, include_csdw):
    try:
        from scripts.cluster import OptionalWandbRun

        wb = OptionalWandbRun(
            project="caf_summary",
            name=f"{root.name}_summary",
            log_dir=root,
            config={"winner": str(winner), "rc_include_csdw": bool(include_csdw)},
            enabled=True,
        )
        try:
            flat_m = {}
            rows_tbl = []
            for s_k, s_doc in summary.items():
                if isinstance(s_doc, dict):
                    if isinstance(s_doc.get("caf_mean"), (int, float)):
                        flat_m[f"{s_k}/caf_mean"] = float(s_doc["caf_mean"])
                    if isinstance(s_doc.get("caf_std"), (int, float)):
                        flat_m[f"{s_k}/caf_std"] = float(s_doc["caf_std"])
                    for m_k, m_doc in (s_doc.get("final") or {}).items():
                        if isinstance(m_doc, dict) and isinstance(m_doc.get("macro"), (int, float)):
                            flat_m[f"{s_k}/{m_k}_macro"] = float(m_doc["macro"])
                            rows_tbl.append([s_k, m_k, float(m_doc["macro"]), float(m_doc.get("caf_42_minus_method", 0.0))])
            wb.log_summary(flat_m)
            wb.log_table("summary_table", ["suite", "method", "macro_sr", "caf42_minus_method"], rows_tbl)
        finally:
            wb.finish()
    except Exception:
        pass


def heartbeat(queue, sync, event, prune):
    if not getattr(sync, "enabled", False):
        return
    while not event.is_set():
        try:
            sync.request_sweep(queue, prune)
        except PermissionError as exc:
            sync.fatal = exc
            if queue is not None:
                queue.cancel()
            return
        except Exception as exc:
            print(f"[HEARTBEAT WARN] Transient sweep failure (training continues): {exc}", file=sys.stderr, flush=True)
        event.wait(900)


def _fast_resume_hint(control, tasks):
    try:
        if (control / "benchmark_train").is_dir():
            return True
        done = {p.name for width in (2, 4, 8) for p in (control / f"slow_{width}").glob("*.done")}
    except OSError:
        return False
    return bool(tasks) and all(
        f"{t}_{kind}_{seed}.done" in done for t, kind, seed in slow_schedule(tasks, False) if kind != "csdw"
    )


@contextlib.contextmanager
def _local_slow_models(queue, provenance, *, tasks=()):
    from contextvars import copy_context
    from caf_vla.ckpt_io import is_nas_path, temporary_checkpoint_inputs, wave_input_key

    original = queue.env
    wave = copy_context()
    inputs = contextlib.ExitStack()
    temporary = original.get("CAF_LOCAL_FAST_TRAIN") == "1"
    try:
        if temporary:
            wave.run(inputs.enter_context, temporary_checkpoint_inputs())
        child = _prepare_local_models(queue, provenance, wave, tasks)
        queue.env = child

        def enter_fast():
            path = Path(child["CAF_VLACT_CKPT"])
            if temporary and not child.get("CAF_VERIFIED_BACKBONE") and not is_nas_path(path):
                source = original["CAF_VLACT_CKPT"]
                key = wave_input_key(source, path)
                if key:
                    child["CAF_VLACT_CKPT"] = source
                    child["CAF_RELOAD_VLACT"] = key
            wave.run(inputs.close)

        yield enter_fast
    finally:
        queue.env = original
        wave.run(inputs.close)


def _prepare_local_models(queue, provenance, wave, tasks):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from caf_vla.ckpt_io import is_nas_path, stage_ckpt_for_load, wave_input_key
    from scripts.prepare_slow_backbone import verified_bundle

    original = queue.env
    qwen = Path(original["CAF_BASE_VLM"])
    vlact = Path(original["CAF_VLACT_CKPT"])
    required = os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1"

    def prepare(source):
        return str(stage_ckpt_for_load(source, allow_direct_fallback=not required, stop=queue.stop))

    bundle = None
    if (original.get("CAF_LOCAL_FAST_TRAIN") == "1"
            and (original.get("CAF_FRESH_INPUTS") == "1" or original.get("CAF_RESUME_INPUTS") == "1")
            and qwen.name == QWEN and vlact == qwen.parent / VLACT):
        bundle = (verified_bundle(qwen.parent, relocated=True) if original.get("_CAF_RELOCATED_RUN")
                  else verified_bundle(qwen.parent))
    defer = (original.get("CAF_RESUME_PREBUILT") == "1"
             and original.get("CAF_LOCAL_FAST_TRAIN") == "1"
             and _checkpoint_staging_enabled(original) and _fast_resume_hint(queue.control, tasks))
    if defer:
        source = bundle[0] if bundle is not None else qwen
        child = dict(original, CAF_BASE_VLM=str(source), CAF_SOURCE_VLM=str(qwen),
                     CAF_SOURCE_VLACT=str(vlact), CAF_DEFER_VLM="1")
        child.pop("CAF_VERIFIED_BACKBONE", None)
        child.pop("CAF_RELOAD_VLACT", None)
        if bundle is not None:
            child["CAF_VERIFIED_BACKBONE"] = str(source)
        elif is_nas_path(vlact):
            child["CAF_RELOAD_VLACT"] = wave_input_key(vlact, vlact.resolve())
        print("[PERF] phase=vlm_deferred reason=resume_stage2", flush=True)
        return child
    if bundle is not None:
        path, cert = bundle
        local = {"CAF_BASE_VLM": prepare(path)}
        sizes = {name: meta[0] for name, meta in cert["files"].items()}
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = {pool.submit(prepare, qwen): "CAF_BASE_VLM",
                       pool.submit(wave.run, prepare, vlact): "CAF_VLACT_CKPT"}
            try:
                local = {pending[f]: f.result() for f in as_completed(pending)}
            except BaseException:
                queue.stop.set()
                raise
        sizes = provenance.get("models", {}).get("Qwen/" + QWEN, {}).get("file_sizes", {})
        vlact_size = provenance.get("weight_file_sizes", {}).get(VLACT)
        if vlact_size is not None and Path(local.get("CAF_VLACT_CKPT", vlact)).stat().st_size != vlact_size:
            raise ValueError("Local VLAct size differs from primary")
    for name, size in sizes.items():
        if (Path(local["CAF_BASE_VLM"]) / name).stat().st_size != size:
            raise ValueError(f"Local Qwen size differs from primary: {name}")
    child = dict(original, **local, CAF_SOURCE_VLM=str(qwen), CAF_SOURCE_VLACT=str(vlact))
    child.pop("CAF_VERIFIED_BACKBONE", None)
    if bundle is not None:
        child["CAF_VERIFIED_BACKBONE"] = local["CAF_BASE_VLM"]
    direct = [path for path in local.values() if is_nas_path(path)]
    if direct:
        child["CAF_DIRECT_INPUTS"] = json.dumps(direct)
    child.pop("CAF_RELOAD_VLACT", None)
    child.pop("CAF_DEFER_VLM", None)
    print(f"[PERF] phase=local_models_ready prepared={int(bundle is not None)} qwen={local['CAF_BASE_VLM']}", flush=True)
    return child


def _stage_slow_models(args, queue, local_fast):
    mode = os.environ.get("CAF_STAGE_CKPT", "0").strip().lower()
    return local_fast or (
        mode not in ("0", "off", "false", "no")
        and not args.smoke
        and "CAF_BASE_VLM" in queue.env
        and "CAF_VLACT_CKPT" in queue.env
    )


def _local_fast_train(args):
    return (
        bool(getattr(args, "train_only", False))
        and bool(getattr(args, "local_only", False))
        and bool(getattr(args, "offline_assets", False))
        and not (getattr(args, "smoke", False) or getattr(args, "eval_deferred", False) or getattr(args, "track_c", False))
        and os.environ.get("CAF_FAST_VERIFY", "1").strip() == "1"
    )


def init_context(args, root, data):
    interpreter = ROOT / ".venv_rua/bin/python"
    if not os.environ.get("CAF_RUA_SERVER_PYTHON") and interpreter.is_file() and os.access(interpreter, os.X_OK):
        os.environ["CAF_RUA_SERVER_PYTHON"] = str(interpreter)
    env = os.environ.copy()
    env.setdefault("SWANLAB_LOG_DIR", str(root / "swanlog"))
    env.setdefault("CAF_FAST_VERIFY", "1")
    if bool(getattr(args, "train_only", False)):
        env["CAF_SKIP_EGL_ENV"] = "1"
        env.setdefault("CAF_FAST_PER_GPU", "2")
    env["CAF_LOCAL_FAST_TRAIN"] = "1" if _local_fast_train(args) else "0"
    env.update(
        CAF_BASE_VLM=str(data / QWEN),
        CAF_VLACT_CKPT=str(data / VLACT),
        CAF_RESNET18_CKPT=str(data / RESNET),
        STARVLA_ROOT=str(ROOT / "third_party/starVLA"),
        CAF_RUA_ROOT=str(ROOT / "third_party/Fast-RUA"),
    )
    rank, nodes = detect_cluster()
    import torch

    count = torch.cuda.device_count()
    ids = [s.strip() for s in (env.get("CUDA_VISIBLE_DEVICES") or ",".join(map(str, range(count)))).split(",")]
    allow_non8 = os.environ.get("ALLOW_NON_8GPU", "0").strip() == "1"
    if (
        count == 0
        or len(ids) != count
        or len(set(ids)) != count
        or not all(map(valid_device_id, ids))
        or args.gpus % count
        or (nodes is not None and nodes * count != args.gpus)
        or rank >= args.gpus // count
        or (
            count != 1
            if args.smoke
            else (
                count < 1
                if bool(getattr(args, "eval_deferred", False))
                else ((count < 2 or count % 2 != 0) if (allow_non8 and bool(getattr(args, "train_only", False))) else count % 8)
            )
        )
    ):
        raise ValueError("Check the local CUDA devices, cluster size and node rank")
    if os.environ.get("CAF_FRESH_INPUTS") == "1":
        root.mkdir(parents=True, exist_ok=True)
        return rank, Queue(root, ids, env)
    if not args.smoke and not bool(getattr(args, "eval_deferred", False)):
        shm_bytes = shutil.disk_usage("/dev/shm").total
        if shm_bytes < 1 << 30:
            raise RuntimeError("Shared memory must be at least 1 GiB")
        if shm_bytes < 16 << 30:
            print(
                f"[WARN] /dev/shm is {shm_bytes / (1 << 30):.1f} GiB (<16 GiB recommended); file_system sharing strategy active.",
                file=sys.stderr,
                flush=True,
            )
    if (
        not args.smoke
        and not bool(getattr(args, "eval_deferred", False))
        and os.environ.get("CAF_ALLOW_LOW_VRAM", "0") != "1"
        and torch.cuda.is_available()
        and hasattr(torch.cuda, "get_device_properties")
    ):
        try:
            min_vram_gb = min(torch.cuda.get_device_properties(i).total_memory for i in range(count)) / (1 << 30)
            if min_vram_gb < 40.0:
                raise RuntimeError(
                    f"2-GPU ZeRO-2 full-parameter Stage 1 requires >=40 GiB VRAM per GPU (detected {min_vram_gb:.1f} GiB)"
                )
        except AttributeError:
            pass
    root.mkdir(parents=True, exist_ok=True)
    return rank, Queue(root, ids, env)


def consumer_markers(recipe, queue, track, kind, seed, *, include_offline_calib=False):
    task = recipe.task
    stages = [("kitchen" if recipe.rc else "benchmark", task)]
    if kind == "cmd":
        stages.append(("spindle", recipe.robot))
        if include_offline_calib:
            stages.append(("spindle_offline", recipe.robot))
    if include_offline_calib and seed == 42 and kind in ("cmd", "motion"):
        stages.append(("calib_ablation", task))
    if kind == "motion" and seed == 42 and recipe.rc and track:
        stages.append(("track", task))
    return sorted(queue.control / stage / (key + ".done") for stage, key in stages)


def _calib_ablation_inputs_digest(root, recipe):
    sp_off = recipe.spindle / "offline" / (recipe.robot + ".pt")
    paths = [sp_off, recipe.ckpt("cmd", 42), recipe.ckpt("motion", 42)]
    entries = [(p.relative_to(root).as_posix(), _weight_sha_or_archived(p)) for p in sorted(set(paths))]
    for fn in ("manifest.json", "fit_stats_singletask.json"):
        fp = recipe.pack / fn
        if fp.is_file():
            entries.append((fp.relative_to(root).as_posix(), sha256_file(fp)))
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def _spindle_inputs_digest(root, grp, *, include_pack_stats=False):
    entries = [
        (r.ckpt("cmd", 42).relative_to(root).as_posix(), _weight_sha_or_archived(r.ckpt("cmd", 42)))
        for r in sorted(grp, key=lambda x: x.task)
    ]
    if include_pack_stats:
        for r in sorted(grp, key=lambda x: x.task):
            for fn in ("manifest.json", "fit_stats_singletask.json"):
                fp = r.pack / fn
                if fp.is_file():
                    entries.append((fp.relative_to(root).as_posix(), sha256_file(fp)))
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def _mg12_inputs_digest(root, r_mg, portfolio=PORTFOLIO_CANDIDATES, eval_non_primary_pool="dev50"):
    portfolio = _norm_portfolio(portfolio)
    paths = [r_mg.spindle / (r_mg.robot + ".pt")]
    for _, skind, sseed in slow_schedule((r_mg.task,), False):
        paths.append(r_mg.ckpt(skind, sseed))
    entries = [
        ("portfolio", ",".join(portfolio)),
        ("eval_non_primary_pool", str(eval_non_primary_pool)),
        *((p.relative_to(root).as_posix(), _weight_sha_or_archived(p)) for p in sorted(set(paths))),
    ]
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def _mg12_train_inputs_digest(root, r_mg, portfolio=PORTFOLIO_CANDIDATES):
    portfolio = _norm_portfolio(portfolio)
    paths = [
        r_mg.ckpt(skind, sseed)
        for _, skind, sseed in slow_schedule((r_mg.task,), False)
        if skind != "csdw"
    ]
    entries = [
        ("portfolio", ",".join(portfolio)),
        ("stage2_schema", "v2_grip_head"),
        *((p.relative_to(root).as_posix(), _weight_sha_or_archived(p)) for p in sorted(set(paths))),
    ]
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def consumers_finished(
    recipe,
    queue,
    track,
    kind,
    seed,
    include_csdw=False,
    data=None,
    recipes=None,
    *,
    include_offline_calib=False,
    portfolio=PORTFOLIO_CANDIDATES,
    eval_non_primary_pool="dev50",
):
    if not queue.contract_sha:
        return False
    for done in consumer_markers(recipe, queue, track, kind, seed, include_offline_calib=include_offline_calib):
        if done.with_suffix(".lock").exists():
            return False
        inputs_sha = None
        if done.parent.name == "kitchen" and recipe.rc:
            try:
                rec = read_json(done)
            except (OSError, ValueError):
                return False
            if "inputs_sha" in rec or (queue.control / "kitchen_eval").is_dir():
                try:
                    inputs_sha = _kitchen_full_digest(
                        queue.root,
                        recipe,
                        include_csdw,
                        track=track,
                        portfolio=portfolio,
                        eval_non_primary_pool=eval_non_primary_pool,
                    )
                except (OSError, ValueError, KeyError):
                    return False
        elif done.parent.name == "track" and recipe.rc and track and data is not None:
            try:
                rec = read_json(done)
            except (OSError, ValueError):
                return False
            if "inputs_sha" in rec or (queue.root / "track_c_provenance.json").is_file():
                try:
                    inputs_sha = _track_inputs_digest(data, recipe)
                except (OSError, ValueError, KeyError):
                    return False
        elif done.parent.name in ("spindle", "spindle_offline") and recipes is not None:
            try:
                grp = [r for r in recipes.values() if r.robot == recipe.robot]
                inputs_sha = _spindle_inputs_digest(
                    queue.root, grp, include_pack_stats=(done.parent.name == "spindle_offline")
                )
            except (OSError, ValueError, KeyError):
                return False
        elif done.parent.name == "calib_ablation":
            try:
                if recipes is not None:
                    spo_done = queue.control / "spindle_offline" / (recipe.robot + ".done")
                    grp = [r for r in recipes.values() if r.robot == recipe.robot]
                    if not verify_job_outputs(
                        spo_done, queue.contract_sha, _spindle_inputs_digest(queue.root, grp, include_pack_stats=True)
                    ):
                        return False
                inputs_sha = _calib_ablation_inputs_digest(queue.root, recipe)
            except (OSError, ValueError, KeyError):
                return False
        elif done.parent.name == "benchmark" and not recipe.rc:
            try:
                if recipes is not None:
                    sp_done = queue.control / "spindle" / (recipe.robot + ".done")
                    grp = [r for r in recipes.values() if r.robot == recipe.robot]
                    if not verify_job_outputs(sp_done, queue.contract_sha, _spindle_inputs_digest(queue.root, grp)):
                        return False
                inputs_sha = _mg12_inputs_digest(
                    queue.root, recipe, portfolio=portfolio, eval_non_primary_pool=eval_non_primary_pool
                )
            except (OSError, ValueError, KeyError):
                return False
        if not verify_job_outputs(done, queue.contract_sha, inputs_sha):
            return False
    return True


def prune_finished(args, recipes, queue, sync, task=None, data=None):
    if not args.prune_archived_slow or args.smoke:
        return
    portfolio = parse_candidates_spec(getattr(args, "candidates", "all"), getattr(args, "champion", None))
    eval_pool = str(getattr(args, "eval_non_primary_pool", "dev50"))
    for name, kind, seed in slow_schedule([task] if task else recipes, args.rc_include_csdw):
        r = recipes[name]
        if not consumers_finished(
            r,
            queue,
            args.track_c,
            kind,
            seed,
            args.rc_include_csdw,
            data=data,
            recipes=recipes,
            include_offline_calib=bool(getattr(args, "include_offline_calib_ablation", False)),
            portfolio=portfolio,
            eval_non_primary_pool=eval_pool,
        ):
            continue
        path = r.ckpt(kind, seed)
        stamp = queue.control / "verified" / (path.relative_to(r.root).as_posix() + ".json")
        if not path.is_file() or not stamp.is_file():
            continue
        with sync.serialized() as upload:
            if not path.is_file():
                continue

            @contextlib.contextmanager
            def commit_guard():
                inc_off = bool(getattr(args, "include_offline_calib_ablation", False))
                with contextlib.ExitStack() as stack:
                    stack.enter_context(upload.fence())
                    for done in consumer_markers(r, queue, args.track_c, kind, seed, include_offline_calib=inc_off):
                        stack.enter_context(_lease_guard(done))
                    yield (
                        _check_cancel_state(queue.control, queue.run_uuid, stop_ev=queue.stop) == "clear"
                        and consumers_finished(
                            r,
                            queue,
                            args.track_c,
                            kind,
                            seed,
                            args.rc_include_csdw,
                            data=data,
                            recipes=recipes,
                            include_offline_calib=inc_off,
                            portfolio=portfolio,
                            eval_non_primary_pool=eval_pool,
                        )
                    )

            try:
                prune_slow(
                    path, r.root, True, commit_guard=commit_guard,
                    tag=sync.tag, remote_prefix=sync.remote_prefix, results_repo=sync.repo_id,
                )
            except (PrivacyError, ArtifactMismatch):
                raise
            except Exception as exc:
                print(redact(f"Pruning deferred for {path.name}: {exc}"), file=sys.stderr)


def smoke_task(r, sync, run):
    for kind in ("motion", "cmd"):
        train_slow(r, kind, 42, sync, run)
    run = CompletedCommands(r, run)
    for cmd in smoke_commands(r):
        if cmd.module == "caf_vla.train_stage1_slow":
            continue
        if cmd.module == "caf_vla.cache_builder":
            kind = cmd.args[cmd.args.index("--target_type") + 1]
            downstream = r.a2c2() if kind == "cmd" else r.fast("Base", 42, r.out / "caf_42")
            if run.ready(downstream):
                continue
        run(cmd)
        if cmd.module == "caf_vla.eval_parallel":
            report = read_json(Path(cmd.args[cmd.args.index("--out_json") + 1]))
            if (report["pool"] != "smoke" or report["smoke_run"] is not True
                    or len(report["episodes"]) != 1 or report["episodes"][0]["task"] != r.task):
                raise ValueError("Unexpected smoke report")
    sync.archive(r.out)
    for kind in ("motion", "cmd"):
        cleanup_features(r, kind, 42)
    return [*result_files(r.out), r.spindle / (r.robot + ".pt")]


def _fast_schedule_env_enabled():
    return os.environ.get("CAF_FAST_SCHEDULE", "1").strip().lower() not in ("0", "false", "off", "no")


def _valid_done_marker(path, *, root=None, expected_contract=None):
    try:
        if not path.is_file():
            return False
        doc = read_json(path)
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(doc, dict):
        return False
    if expected_contract is not None and doc.get("contract_sha") != expected_contract:
        return False
    outputs = doc.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        return False
    if root is not None:
        base_root = root
    else:
        parents = path.parents
        base_root = parents[2] if (len(parents) >= 3 and parents[1].name == "cluster_queue") else path.parent
    if (
        expected_contract is not None
        and len(path.parents) >= 3
        and path.parents[1].name == "cluster_queue"
        and path.parents[2] == base_root
    ):
        return verify_job_outputs(path, expected_contract)
    for rel, expected_size in outputs.items():
        if not isinstance(rel, str) or not rel:
            return False
        if type(expected_size) is not int or expected_size <= 0:
            return False
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            return False
        target = base_root / rel
        try:
            if not target.is_file():
                return False
            if isinstance(target, Path) and target.stat().st_size != expected_size:
                return False
            out_shas = doc.get("output_sha256")
            if isinstance(out_shas, dict) and rel in out_shas:
                exp_sha = out_shas.get(rel)
                if (not isinstance(exp_sha, str)) or sha256_file(target) != exp_sha:
                    return False
        except OSError:
            return False
    return True


def _largest_fitting_width(preferred, local_gpus):
    cap = min(int(preferred), int(local_gpus))
    for w_cand in (8, 4, 2, 1):
        if w_cand <= cap and (local_gpus % w_cand == 0):
            return w_cand
    return 1


def _resolve_train_only_schedule(
    args,
    root,
    recipes,
    local_gpus,
    *,
    adopt_launch=True,
    verified_launch=None,
    expected_run_uuid=None,
    expected_contract_sha=None,
    require_launch=False,
):
    ctrl = root / "cluster_queue"
    fast_env = _fast_schedule_env_enabled()
    launch_fast = None
    launch_widths = None
    launch_p = ctrl / "launch.json"
    ldoc = None
    if adopt_launch:
        if isinstance(verified_launch, dict):
            ldoc = verified_launch
        else:
            launch_present = False
            try:
                launch_present = _retry_control_io(launch_p.is_file)
            except OSError as exc:
                raise RuntimeError(f"Failed to stat cluster launch schedule at {launch_p}: {exc}") from exc
            if launch_present or require_launch:
                last_exc = None
                for attempt in range(5):
                    try:
                        raw_doc = read_json(launch_p)
                        if not isinstance(raw_doc, dict):
                            raise ValueError("launch.json must be a JSON object")
                        ldoc = raw_doc
                        break
                    except (OSError, ValueError, TypeError) as exc:
                        last_exc = exc
                        if attempt < 4:
                            time.sleep(0.1)
                if ldoc is None:
                    raise RuntimeError(
                        f"Failed to read verified cluster launch schedule from {launch_p}: {last_exc}"
                    ) from last_exc
        if ldoc is not None:
            if expected_run_uuid is not None and ldoc.get("run_uuid") != expected_run_uuid:
                raise RuntimeError(
                    f"Cluster launch.json run_uuid mismatch ({ldoc.get('run_uuid')!r} != {expected_run_uuid!r})"
                )
            if expected_contract_sha is not None and ldoc.get("contract_sha") not in (None, expected_contract_sha):
                raise RuntimeError("Cluster launch.json contract_sha mismatch")
            if isinstance(ldoc.get("fast_schedule"), bool):
                launch_fast = ldoc["fast_schedule"]
            elif require_launch:
                raise RuntimeError(f"Cluster launch.json missing boolean fast_schedule: {ldoc.get('fast_schedule')!r}")
            raw_w = ldoc.get("rc_job_widths")
            if isinstance(raw_w, dict) and all(
                k in raw_w and isinstance(raw_w[k], int) and (not isinstance(raw_w[k], bool)) and raw_w[k] in (2, 4, 8)
                for k in ("motion", "cmd", "csdw")
            ):
                launch_widths = {k: int(raw_w[k]) for k in ("motion", "cmd", "csdw")}
            elif require_launch and any(r.rc for r in recipes.values()) and (not args.smoke) and (not args.eval_deferred):
                raise RuntimeError(f"Cluster launch.json missing valid rc_job_widths: {raw_w!r}")
    topo_ok = bool(
        args.train_only
        and (not args.smoke)
        and (not args.eval_deferred)
        and (not args.mg_only)
        and args.gpus in (8, 16, 32)
        and local_gpus >= 8
        and (local_gpus % 8 == 0)
    )
    fast_schedule = bool(topo_ok and (launch_fast if launch_fast is not None else fast_env))
    rc_job_widths = {}
    rc_keys = [t for t, r in recipes.items() if r.rc]
    if rc_keys and (not args.smoke) and (not args.eval_deferred):
        rc_t = rc_keys[0]
        r_rc = recipes[rc_t]
        pinned = {}
        for k in ("motion", "cmd", "csdw"):
            sdir = r_rc.slow_dir(k, 42)
            rm_p = sdir / "resume_state" / "resume_meta.json"
            has_rm = False
            for _lk in range(3):
                try:
                    has_rm = _control_stat(rm_p) is not None
                    if has_rm:
                        break
                    if _lk < 2:
                        if sdir.is_dir():
                            os.listdir(str(sdir))
                        time.sleep(0.05)
                except FileNotFoundError:
                    if _lk < 2:
                        time.sleep(0.05)
                    continue
                except OSError as exc:
                    raise RuntimeError(f"Cannot inspect existing resume_meta.json for {rc_t}/{k}: {exc}") from exc
            if has_rm:
                rm_doc = None
                rm_exc = None
                for _att in range(5):
                    try:
                        cand_rm = read_json(rm_p)
                        if not isinstance(cand_rm, dict):
                            raise ValueError("resume_meta.json must be a JSON object")
                        rm_doc = cand_rm
                        break
                    except (OSError, ValueError, TypeError) as exc:
                        rm_exc = exc
                        if _att < 4:
                            time.sleep(0.1)
                if rm_doc is None:
                    raise RuntimeError(
                        f"Failed to read existing resume_meta.json for {rc_t}/{k} at {rm_p}: {rm_exc}"
                    ) from rm_exc
                ws = rm_doc.get("world_size")
                if not (isinstance(ws, int) and (not isinstance(ws, bool)) and ws in (2, 4, 8)):
                    raise ValueError(
                        f"Invalid world_size={ws!r} in existing resume_meta.json for {rc_t}/{k} at {rm_p}"
                    )
                if ws > local_gpus or (local_gpus % ws != 0):
                    raise ValueError(
                        f"Active resume_state for {rc_t}/{k} requires world_size={ws}, incompatible with local_gpus={local_gpus}"
                    )
                pinned[k] = int(ws)
        if launch_widths is not None:
            for k, ws in launch_widths.items():
                if ws > local_gpus or (local_gpus % ws != 0):
                    raise ValueError(
                        f"Cluster launch rc_job_widths[{k!r}]={ws} is incompatible with local_gpus={local_gpus}"
                    )
                if k in pinned and pinned[k] != ws:
                    raise ValueError(
                        f"Existing resume_state for {rc_t}/{k} requires world_size={pinned[k]}, "
                        f"conflicting with cluster launch rc_job_widths[{k!r}]={ws}"
                    )
            rc_job_widths = dict(launch_widths)
            recipes[rc_t] = dataclasses.replace(r_rc, width=rc_job_widths["motion"])
            return fast_schedule, rc_job_widths
        eff_done_contract = expected_contract_sha
        allow_unverified_done_scan = False
        if eff_done_contract is None:
            c_p = root / "contract.json"
            p_p = root / "assets_provenance.json"
            has_cp = False
            has_pp = False
            try:
                has_cp = _control_stat(c_p) is not None
                has_pp = _control_stat(p_p) is not None
            except OSError as exc:
                raise RuntimeError(f"Cannot inspect contract/provenance files in {root}: {exc}") from exc
            if (not has_cp) and (not has_pp):
                allow_unverified_done_scan = True
            elif has_cp and has_pp:
                try:
                    c_doc = _read_control_json(c_p)
                    p_doc = _read_control_json(p_p)
                except OSError as exc:
                    raise RuntimeError(f"Cannot read contract/provenance files in {root}: {exc}") from exc
                except (ValueError, TypeError):
                    c_doc = None
                    p_doc = None
                if isinstance(c_doc, dict) and isinstance(p_doc, dict):
                    base_c = hashlib.sha256(json.dumps(c_doc, sort_keys=True).encode()).hexdigest()
                    prov_c = _contract_provenance_sha(p_doc)
                    eff_done_contract = hashlib.sha256(f"{base_c}:{prov_c}".encode()).hexdigest()
        done_widths = {}
        if eff_done_contract is not None or allow_unverified_done_scan:
            for k in ("motion", "cmd", "csdw"):
                if k in pinned:
                    continue
                for w_cand in (8, 4, 2):
                    if w_cand > local_gpus or (local_gpus % w_cand != 0):
                        continue
                    if any(
                        _valid_done_marker(ctrl / st / f"{rc_t}_{k}_42.done", root=root, expected_contract=eff_done_contract)
                        for st in (f"slow_{w_cand}", f"slow_csdw_{w_cand}")
                    ):
                        done_widths[k] = w_cand
                        break
        has_slow8 = any(w == 8 for w in done_widths.values())
        has_slow4 = any(w == 4 for w in done_widths.values())
        if pinned:
            default_w = max(pinned.values())
        elif has_slow8 and local_gpus >= 8 and (local_gpus % 8 == 0):
            default_w = 8
        elif has_slow4 and local_gpus >= 4 and (local_gpus % 4 == 0):
            default_w = 4
        elif fast_schedule:
            default_w = 8
        else:
            default_w = _largest_fitting_width(r_rc.width, local_gpus)
        if default_w > local_gpus or (local_gpus % default_w != 0):
            default_w = _largest_fitting_width(r_rc.width, local_gpus)
        recipes[rc_t] = dataclasses.replace(r_rc, width=default_w)
        for k in ("motion", "cmd", "csdw"):
            rc_job_widths[k] = pinned.get(k, done_widths.get(k, default_w))
    return fast_schedule, rc_job_widths


def _check_missing_initialization(recipe, path):
    from caf_vla.train_stage1_slow import discover_resume_state

    for kind in ("cmd", "motion", "csdw"):
        folder = recipe.slow_dir(kind, 42)
        if _control_stat(folder) is None:
            continue
        if _control_stat(folder / "TRAINING_COMPLETE.json") or discover_resume_state(folder) is not None:
            raise FileNotFoundError(f"Missing shared initialization for resume: {path}")


def _interleave_csdw(stage2, csdw):
    items = [j for j in csdw if j.width >= 4]
    pairs = collections.deque(j for j in csdw if j.width < 4)
    for start in range(0, len(stage2), 4):
        items.extend(pairs.popleft() for _ in range(min(2, len(pairs))))
        items.extend(stage2[start:start + 4])
    items.extend(pairs)
    return items


def run_experiment(args, recipes, queue, sync, data, recipes_ready=None, verified_launch=None, enter_fast=None):
    from functools import partial

    root = queue.root
    raw = next(iter(recipes.values())).raw
    tasks = tuple(recipes)
    rc = args.rc_mode
    audit = root / "base_replay.json"
    if rc in tasks:
        if not args.train_only:
            rc_raw_dir = raw / "robocasa_v02_human_raw"
            if args.eval_deferred and args.offline_assets and not audit.is_file() and (
                not rc_raw_dir.is_dir() or len([p for p in rc_raw_dir.glob("*/demo.hdf5") if p.is_file() and p.stat().st_size]) != 24
            ):
                print(
                    f"[WARN] Skipping paired base replay audit in deferred offline eval (raw directory missing or incomplete: {rc_raw_dir})",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                if not (args.eval_deferred and audit.is_file()):
                    queue.run("replay", {"rc24": lambda run: run(replay_audit(raw, audit))}, outputs=lambda _: [audit])
                result = read_json(audit)
                if result["total"]["episodes"] != 1200:
                    raise ValueError("Incomplete paired base replay")
                if sync.primary:
                    sync.send(audit)
        recipes[rc] = dataclasses.replace(recipes[rc], mode=args.rc_action_mode)
    fresh_fast = os.environ.get("CAF_FRESH_INPUTS") == "1" and _local_fast_train(args)
    resume_prebuilt = getattr(queue, "env", {}).get("CAF_RESUME_PREBUILT") == "1"
    pack_manifests = {}
    if args.train_only or args.eval_deferred:
        req_files = (
            ("manifest.json", "fit_stats_singletask.json")
            if args.eval_deferred
            else (
                "manifest.json",
                "rgb.npy",
                "episode_offsets.npy",
                "fit_256.hdf5",
                "holdout_256.hdf5",
                "fit_stats_singletask.json",
                "csdw_weights_gamma0p37.npz",
            )
        )
        if (fresh_fast or resume_prebuilt) and verified_launch is not None:
            req_files = ()
        missing_packs = []
        for t_pk, r_pk in recipes.items():
            for req in req_files:
                if not (r_pk.pack / req).is_file():
                    missing_packs.append(f"{t_pk}/{req}")
        if missing_packs:
            mode_lbl = "Deferred evaluation" if args.eval_deferred else "Zero-EGL --train-only"
            raise FileNotFoundError(
                f"{mode_lbl} requires pre-materialized packs built on an EGL node; missing: "
                + ", ".join(missing_packs[:8])
            )
        for t_pk, r_pk in recipes.items():
            man_pk = read_json(r_pk.pack / "manifest.json")
            pack_manifests[t_pk] = man_pk
            if not re.fullmatch("[a-f0-9]{64}", man_pk.get("trajectory_sha256", "")):
                raise ValueError(f"Pack {t_pk} lacks trajectory provenance. Rebuild under a new run tag.")
            if man_pk["action_dim"] != int(r_pk.mode[:-1]) or man_pk["num_views"] != (3 if r_pk.rc else 2):
                raise ValueError(f"Pack {t_pk} schema mismatch")
            if (not r_pk.rc or r_pk.smoke) and man_pk["tasks"] != [r_pk.task]:
                raise ValueError(f"Pack {t_pk} wrong task")
            if r_pk.rc and not r_pk.smoke:
                from caf_vla.robocasa_adapter import tasks_for_mode

                if list(man_pk["tasks"]) != list(tasks_for_mode(r_pk.task)):
                    raise ValueError(f"Pack {t_pk} wrong kitchen task roster")
    else:
        queue.run("packs", {t: partial(prepare_pack, r) for t, r in recipes.items()})
    heads = {}
    resumed_heads = set()
    for t, r in recipes.items():
        manifest = pack_manifests[t] if t in pack_manifests else read_json(r.pack / "manifest.json")
        _validate_pack_12d_stats(r.pack, manifest)
        if (
            (
                manifest.get("hardware_egl_verified") is False
                or ("hardware_egl_verified" in manifest and manifest.get("hardware_egl_verified") is not True)
            )
            and os.environ.get("CAF_ALLOW_SOFTWARE_EGL", "0") != "1"
        ):
            raise ValueError(f"Pack {t} was rendered with software EGL and cannot be used for formal training/eval")
        steps = r.steps if r.rc or r.smoke else mg_steps(manifest["num_valid_transitions_by_task"][t])
        recipes[t] = dataclasses.replace(r, steps=steps, robot=manifest["robot_names"][0])
        path = r.init_path(42)
        if resume_prebuilt:
            if path in resumed_heads:
                continue
            info = _control_stat(path)
            if info is not None:
                if not stat.S_ISREG(info.st_mode) or not info.st_size:
                    raise ValueError(f"Invalid shared initialization: {path}")
                resumed_heads.add(path)
                continue
            _check_missing_initialization(r, path)
        heads[path.stem] = lambda run, c=action_head(r.config, 42, path): run(c)
    if recipes_ready is not None:
        recipes_ready.set()
    if fresh_fast:
        print("[PERF] phase=heads_inline source=slow", flush=True)
    elif heads and not args.eval_deferred:
        head_start = time.monotonic()
        print(f"[PERF] phase=heads jobs={len(heads)}", flush=True)
        queue.run("heads", heads, outputs=lambda key: [root / "init" / (key + ".pt")])
        print(f"[PERF] phase=heads_ready duration_s={time.monotonic() - head_start:.2f}", flush=True)
    if args.smoke:
        queue.run("smoke", {t: partial(smoke_task, r, sync) for t, r in recipes.items()})
        write_json(root / "summary.json", dict(smoke_run=True, tasks=list(recipes), pool="smoke"))
        return
    portfolio = parse_candidates_spec(getattr(args, "candidates", "all"), getattr(args, "champion", None))
    primary_cand = primary_candidate_for(portfolio)
    fast_schedule, rc_job_widths = _resolve_train_only_schedule(
        args,
        root,
        recipes,
        len(queue.ids),
        verified_launch=verified_launch,
        expected_run_uuid=queue.run_uuid,
        require_launch=(not sync.primary) or (verified_launch is not None),
    )
    if sync.primary and args.train_only and (not args.smoke):
        rc_w_log = recipes[rc].width if rc in recipes else None
        print(
            f"[SCHEDULE] fast_schedule={fast_schedule} gpus={args.gpus} local_gpus={len(queue.ids)} "
            f"nodes={max(1, args.gpus // max(1, len(queue.ids)))} rc_width={rc_w_log}",
            flush=True,
        )
    prune = partial(prune_finished, args, recipes, queue, sync, data=data)
    jobs = sorted(slow_schedule(tasks, args.rc_include_csdw), key=lambda j: -recipes[j[0]].steps)
    if args.eval_deferred:
        missing_slow = [
            f"{t}_{k}_{s}"
            for t, k, s in jobs
            if not (
                (recipes[t].slow_dir(k, s) / "TRAINING_COMPLETE.json").is_file()
                and (
                    recipes[t].ckpt(k, s).is_file()
                    or (
                        recipes[t].ckpt(k, s).with_suffix(".archived.json").is_file()
                        and consumers_finished(
                            recipes[t],
                            queue,
                            args.track_c,
                            k,
                            s,
                            args.rc_include_csdw,
                            data=data,
                            recipes=recipes,
                            include_offline_calib=bool(getattr(args, "include_offline_calib_ablation", False)),
                            portfolio=portfolio,
                            eval_non_primary_pool=args.eval_non_primary_pool,
                        )
                    )
                )
            )
        ]
        if missing_slow:
            raise FileNotFoundError(
                "Deferred evaluation requires pre-trained Stage-1 slow checkpoints; missing: "
                + ", ".join(missing_slow[:8])
            )
    else:
        wave1_jobs = [j for j in jobs if j[1] != "csdw"] if args.train_only else jobs
        if fast_schedule:
            wave1_items = []
            for task, kind, seed in wave1_jobs:
                r_job = recipes[task]
                w_eff = rc_job_widths.get(kind, r_job.width) if r_job.rc else r_job.width
                if (
                    r_job.ckpt(kind, seed).with_suffix(".archived.json").is_file()
                    and consumers_finished(
                        r_job,
                        queue,
                        args.track_c,
                        kind,
                        seed,
                        args.rc_include_csdw,
                        data=data,
                        recipes=recipes,
                        include_offline_calib=bool(getattr(args, "include_offline_calib_ablation", False)),
                        portfolio=portfolio,
                        eval_non_primary_pool=args.eval_non_primary_pool,
                    )
                ):
                    continue
                r_eff = dataclasses.replace(r_job, width=w_eff)
                wave1_items.append(
                    (
                        -w_eff,
                        -r_eff.steps,
                        MixedJob(
                            stage=f"slow_{w_eff}",
                            key=f"{task}_{kind}_{seed}",
                            action=partial(train_slow, r_eff, kind, seed, sync),
                            width=w_eff,
                            after=(lambda _: sync.request_sweep(queue, prune)) if sync.primary else None,
                        ),
                    )
                )
            if wave1_items:
                wave1_items.sort(key=lambda tup: (tup[0], tup[1]))
                print(f"[PERF] phase=slow_queue jobs={len(wave1_items)}", flush=True)
                queue.run_mixed([tup[2] for tup in wave1_items])
        else:
            for width in (8, 4, 2):
                work = {}
                for task, kind, seed in wave1_jobs:
                    r_job = recipes[task]
                    w_eff = rc_job_widths.get(kind, r_job.width) if r_job.rc else r_job.width
                    if w_eff != width:
                        continue
                    if (
                        r_job.ckpt(kind, seed).with_suffix(".archived.json").is_file()
                        and consumers_finished(
                            r_job,
                            queue,
                            args.track_c,
                            kind,
                            seed,
                            args.rc_include_csdw,
                            data=data,
                            recipes=recipes,
                            include_offline_calib=bool(getattr(args, "include_offline_calib_ablation", False)),
                            portfolio=portfolio,
                            eval_non_primary_pool=args.eval_non_primary_pool,
                        )
                    ):
                        continue
                    r_eff = dataclasses.replace(r_job, width=w_eff)
                    work[f"{task}_{kind}_{seed}"] = partial(train_slow, r_eff, kind, seed, sync)
                if work:
                    slots = min(args.gpus // width, len(work))
                    incomplete = sum(not (queue.control / f"slow_{width}" / (key + ".done")).exists() for key in work)
                    if incomplete:
                        reserve = min(incomplete, slots) * 60 + min(incomplete, args.gpus // 8) * 60 + 128
                        _soft_require_space(
                            root,
                            reserve,
                            primary=sync.primary,
                            hard_floor_gib=30,
                            warn_only=bool(args.train_only and not args.smoke),
                        )
                    queue.run(
                        f"slow_{width}",
                        work,
                        width,
                        after=(lambda _: sync.request_sweep(queue, prune)) if sync.primary else None,
                    )
    csdw_jobs = [j for j in jobs if j[1] == "csdw"] if args.train_only else []

    def csdw_items():
        wave2_items = []
        for task, kind, seed in csdw_jobs:
            r_job = recipes[task]
            w_eff = rc_job_widths.get(kind, r_job.width) if r_job.rc else r_job.width
            if (
                r_job.ckpt(kind, seed).with_suffix(".archived.json").is_file()
                and consumers_finished(
                    r_job,
                    queue,
                    args.track_c,
                    kind,
                    seed,
                    args.rc_include_csdw,
                    data=data,
                    recipes=recipes,
                    include_offline_calib=bool(getattr(args, "include_offline_calib_ablation", False)),
                    portfolio=portfolio,
                    eval_non_primary_pool=args.eval_non_primary_pool,
                )
            ):
                continue
            r_eff = dataclasses.replace(r_job, width=w_eff)
            wave2_items.append(
                (
                    -w_eff,
                    -r_eff.steps,
                    MixedJob(
                        stage=f"slow_csdw_{w_eff}",
                        key=f"{task}_{kind}_{seed}",
                        action=partial(train_slow, r_eff, kind, seed, sync),
                        width=w_eff,
                        after=(lambda _: sync.request_sweep(queue, prune)) if sync.primary else None,
                    ),
                )
            )
        wave2_items.sort(key=lambda tup: (tup[0], tup[1]))
        return [tup[2] for tup in wave2_items]

    mixed_csdw = bool(
        fast_schedule and rc in tasks and csdw_jobs and args.gpus == 16 and len(queue.ids) == 8
        and (verified_launch.get("coschedule_csdw") is True if verified_launch is not None
             else os.environ.get("CAF_COSCHEDULE_CSDW") == "1")
    )
    if args.train_only and enter_fast is not None and not mixed_csdw:
        enter_fast()
    if args.eval_deferred:
        missing = []
        for r in recipes.values():
            try:
                _require_deferred_files(_deferred_main_commands(r, portfolio), r.task)
            except FileNotFoundError as exc:
                missing.append(str(exc))
        if missing:
            raise FileNotFoundError("\n".join(missing))
    groups = collections.defaultdict(list)
    for recipe in recipes.values():
        groups[recipe.robot].append(recipe)
    mg_recipes = {t: r for t, r in recipes.items() if not r.rc}

    def mg_train_items():
        return [
            MixedJob(
                stage="benchmark_train",
                key=task,
                action=partial(benchmark_train, recipe, portfolio, args.rc_include_csdw, args.track_c, sync),
                width=1,
                after=prune,
                inputs_digest=(lambda r=recipe: _mg12_train_inputs_digest(root, r, portfolio)),
            )
            for task, recipe in sorted(mg_recipes.items(), key=lambda kv: -kv[1].steps)
        ]

    stage2_fast_handled = False
    if fast_schedule and rc in tasks:
        r_rc = recipes[rc]
        final_dir = r_rc.out / "main"
        final_dir.mkdir(parents=True, exist_ok=True)

        def _paths_digest_fast(paths, extra=()):
            def _calc():
                entries = [
                    *extra,
                    *((p.relative_to(root).as_posix(), _weight_sha_or_archived(p)) for p in sorted(set(paths))),
                ]
                return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()

            return _calc

        def _stage_jobs_verified_fast(stage_names, keys, digest_map):
            names_t = (stage_names,) if isinstance(stage_names, str) else tuple(stage_names)
            for k in keys:
                markers = [queue.control / name / f"{k}.done" for name in names_t]
                if not any(path.is_file() for path in markers):
                    return False
                d_fn = digest_map.get(k) if isinstance(digest_map, dict) else digest_map
                d_val = d_fn() if d_fn is not None else None
                ok_k = any(
                    verify_job_outputs(path, queue.contract_sha, d_val, reuse_fast=resume_prebuilt)
                    for path in markers
                )
                if not ok_k:
                    return False
            return True

        cmd_fresh_cmd = r_rc.fast(primary_cand, 42, r_rc.out / "cmd_fresh", kind="cmd")
        cmd_stale_cmd = r_rc.fast(
            primary_cand, 42, r_rc.out / "cmd_stale_trained", kind="cmd", feedback_mode="stale"
        )
        a2c2_cmd = r_rc.a2c2(peak=True)
        cmd_cmds_map = {"a2c2": a2c2_cmd, "cmd_fresh": cmd_fresh_cmd, "cmd_stale_trained": cmd_stale_cmd}
        cmd_train_jobs = {
            k: (lambda run, c=cmd_k: (CompletedCommands(r_rc, run)(c), list(command_artifacts(c, r_rc.robot)))[1])
            for k, cmd_k in cmd_cmds_map.items()
        }
        cmd_in_digests = {
            k: _paths_digest_fast(
                [r_rc.ckpt("cmd", 42)],
                extra=() if k == "a2c2" else [("candidate", str(primary_cand)), ("job", k)],
            )
            for k in cmd_cmds_map
        }
        ordered_cands_rc = [primary_cand] + [cname for cname in portfolio if cname != primary_cand]
        m42_cmds = {
            f"cand_{cname}": r_rc.fast(
                cname,
                42,
                r_rc.out / "cand" / cname,
                peak=(cname == primary_cand),
                soup=(cname == primary_cand),
            )
            for cname in ordered_cands_rc
        }
        for s_extra in (43, 44):
            m42_cmds[f"cand_{primary_cand}_s{s_extra}"] = r_rc.fast(
                primary_cand, s_extra, r_rc.out / "cand" / f"{primary_cand}_s{s_extra}"
            )
        m42_cmds["caf_stale_trained"] = r_rc.fast(
            primary_cand, 42, r_rc.out / "caf_stale_trained", feedback_mode="stale"
        )
        m42_cmds["no_wrist"] = r_rc.fast(primary_cand, 42, r_rc.out / "no_wrist", no_wrist=True)
        m42_cmds["ungated"] = r_rc.fast(primary_cand, 42, r_rc.out / "ungated", ungated=True)
        m42_cmds["zero_ctx"] = r_rc.fast(primary_cand, 42, r_rc.out / "zero_ctx", zero=True)
        m42_cmds["grip_head"] = r_rc.fast(
            primary_cand, 42, r_rc.out / "grip_head", use_gripper_head=True, lambda_g=0.05
        )
        m42_cmds["tr16"] = r_rc.fast(primary_cand, 42, r_rc.out / "tr16", train_horizon=16)
        m42_cmds["single_qr1"] = r_rc.fast(
            primary_cand, 42, r_rc.out / "single_qr1", mode="single_contact_gated"
        )
        m42_cmds["live_kv"] = r_rc.fast(
            primary_cand, 42, r_rc.out / "live_kv", visual_readout_mode="live_kv"
        )
        m42_jobs = {
            k: (lambda run, c=cmd_k: (CompletedCommands(r_rc, run)(c), list(command_artifacts(c, r_rc.robot)))[1])
            for k, cmd_k in m42_cmds.items()
        }
        m42_in_digests = {
            k: _paths_digest_fast(
                [r_rc.ckpt("motion", 42)],
                extra=[("candidate", k.removeprefix("cand_") if k.startswith("cand_") else str(primary_cand)), ("job", k)],
            )
            for k in m42_jobs
        }
        primary_rc_fast = r_rc.out / "cand" / primary_cand / "fast_final.pt"
        post_cmds_map = {
            "motion_rpred": r_rc.fast(
                primary_cand,
                42,
                r_rc.out / "motion_rpred",
                residual_target_mode="r_pred",
                reference_fast=primary_rc_fast,
            ),
            "diag_qfixed": r_rc.qfixed(primary_rc_fast),
            "diag_parity": r_rc.diag_parity(primary_rc_fast),
        }
        post_jobs = {
            k: (lambda run, c=cmd_k: (CompletedCommands(r_rc, run)(c), list(command_artifacts(c, r_rc.robot)))[1])
            for k, cmd_k in post_cmds_map.items()
        }
        post_in_digests = {
            k: _paths_digest_fast([r_rc.ckpt("motion", 42), primary_rc_fast], extra=[("job", k)])
            for k in post_cmds_map
        }

        def _build_cmd_cache_fast(run):
            cc = CompletedCommands(r_rc, run)
            need_any = any(not cc.ready(c) for c in cmd_cmds_map.values())
            need_wrist = any(not cc.ready(c) for k, c in cmd_cmds_map.items() if k != "a2c2")
            if need_any:
                return _run_feature_pair(r_rc, "cmd", cc, wrist=need_wrist)
            outs = []
            for c in cmd_cmds_map.values():
                outs.extend(command_artifacts(c, r_rc.robot))
            return outs

        def _build_m42_cache_fast(run):
            cc = CompletedCommands(r_rc, run)
            all_m42 = (*m42_cmds.values(), *post_cmds_map.values())
            if not all(cc.ready(c) for c in all_m42):
                return _run_feature_pair(r_rc, "motion", cc, wrist=True)
            outs = []
            for c in all_m42:
                outs.extend(command_artifacts(c, r_rc.robot))
            return outs

        need_cmd_stage = not _stage_jobs_verified_fast(("kitchen_train", "kitchen_cmd_train"), cmd_train_jobs, cmd_in_digests)
        need_m42_stage = not _stage_jobs_verified_fast(("kitchen_train", "kitchen_motion_42_train"), m42_jobs, m42_in_digests)
        need_post_stage = bool(post_jobs) and (
            need_m42_stage or (not _stage_jobs_verified_fast("kitchen_post_train", post_jobs, post_in_digests))
        )

        pack_fast = args.train_only
        stage2_items = []
        if need_m42_stage or need_post_stage:
            stage2_items.append(
                MixedJob(stage="kitchen_caches", key="motion_42", action=_build_m42_cache_fast, width=1, refresh=True)
            )
        if need_cmd_stage:
            stage2_items.append(
                MixedJob(stage="kitchen_caches", key="cmd_42", action=_build_cmd_cache_fast, width=1, refresh=True)
            )
        if args.include_offline_calib_ablation:
            for robot, group in groups.items():
                stage2_items.append(
                    MixedJob(
                        stage="spindle_offline",
                        key=robot,
                        action=(lambda run, cmd=calibration(group, offline_pack_only=True): run(cmd)),
                        width=1,
                        outputs=(lambda _k, grp=group, rob=robot: [grp[0].spindle / "offline" / (rob + ".pt")]),
                        inputs_digest=(lambda grp=group: _spindle_inputs_digest(root, grp, include_pack_stats=True)),
                    )
                )
        stage2_items.extend(mg_train_items())
        if need_cmd_stage:
            for k_c in ("a2c2", "cmd_fresh", "cmd_stale_trained"):
                stage2_items.append(
                    MixedJob(
                        stage="kitchen_train",
                        key=k_c,
                        share_fast_gpu=pack_fast and k_c in ("cmd_fresh", "cmd_stale_trained"),
                        action=cmd_train_jobs[k_c],
                        width=1,
                        inputs_digest=cmd_in_digests[k_c],
                        deps=(("kitchen_caches", "cmd_42"),),
                    )
                )
        motion_cache_deps = (("kitchen_caches", "motion_42"),)
        if need_m42_stage:
            for k_m, fn_m in m42_jobs.items():
                stage2_items.append(
                    MixedJob(
                        stage="kitchen_train",
                        key=k_m,
                        share_fast_gpu=pack_fast,
                        action=fn_m,
                        width=1,
                        inputs_digest=m42_in_digests[k_m],
                        deps=motion_cache_deps,
                    )
                )
        if need_post_stage:
            post_deps = motion_cache_deps
            if need_m42_stage:
                post_deps += (("kitchen_train", f"cand_{primary_cand}"),)
            for k_p, fn_p in post_jobs.items():
                stage2_items.append(
                    MixedJob(
                        stage="kitchen_post_train",
                        key=k_p,
                        share_fast_gpu=pack_fast and k_p == "motion_rpred",
                        action=fn_p,
                        width=1,
                        inputs_digest=post_in_digests[k_p],
                        deps=post_deps,
                    )
                )
        if resume_prebuilt and not mixed_csdw:
            priority = {("kitchen_train", f"cand_{primary_cand}"), ("kitchen_train", "a2c2"),
                        ("kitchen_train", "cmd_fresh"), ("kitchen_train", "cmd_stale_trained"),
                        ("kitchen_post_train", "motion_rpred")}
            stage2_items.sort(key=lambda it: 0 if it.stage == "kitchen_caches" else
                              1 if (it.stage, it.key) in priority else 2)
        if mixed_csdw:
            stage2_items = _interleave_csdw(stage2_items, csdw_items())
        if stage2_items:
            queue.run_mixed(stage2_items)
        if mixed_csdw and enter_fast is not None:
            enter_fast()
        if need_post_stage and sync.primary and hasattr(sync, "send_many"):
            rc_diags = [p for p in (r_rc.out / "qfixed.json", r_rc.out / "diag_parity.json") if p.is_file()]
            if rc_diags:
                sync.send_many(rc_diags)
        if sync.primary:
            with queue.rank_lease.fence() if queue.rank_lease else contextlib.nullcontext():
                cleanup_features(r_rc, "cmd", 42)
                cleanup_features(r_rc, "motion", 42)
        stage2_fast_handled = True

    if (not stage2_fast_handled) and args.train_only:
        if args.include_offline_calib_ablation:
            queue.run(
                "spindle_offline",
                {
                    robot: (lambda run, cmd=calibration(group, offline_pack_only=True): run(cmd))
                    for robot, group in groups.items()
                },
                outputs=lambda robot: [groups[robot][0].spindle / "offline" / (robot + ".pt")],
                inputs_digest={
                    robot: (lambda grp=group: _spindle_inputs_digest(root, grp, include_pack_stats=True))
                    for robot, group in groups.items()
                },
            )
    elif not stage2_fast_handled:
        queue.run(
            "spindle",
            {robot: (lambda run, cmd=calibration(group): run(cmd)) for robot, group in groups.items()},
            outputs=lambda robot: [groups[robot][0].spindle / (robot + ".pt")],
            inputs_digest={robot: (lambda grp=group: _spindle_inputs_digest(root, grp)) for robot, group in groups.items()},
        )
        if args.include_offline_calib_ablation:
            queue.run(
                "spindle_offline",
                {
                    robot: (lambda run, cmd=calibration(group, offline_pack_only=True): run(cmd))
                    for robot, group in groups.items()
                },
                outputs=lambda robot: [groups[robot][0].spindle / "offline" / (robot + ".pt")],
                inputs_digest={
                    robot: (lambda grp=group: _spindle_inputs_digest(root, grp, include_pack_stats=True))
                    for robot, group in groups.items()
                },
            )
    if (not stage2_fast_handled) and (not (queue.control / "summary/main.done").exists()):
        _soft_require_space(
            root,
            20 if args.eval_deferred else 420,
            primary=sync.primary,
            hard_floor_gib=20 if args.eval_deferred else 50,
            warn_only=bool(args.train_only and not args.smoke),
        )
    if (not stage2_fast_handled) and args.train_only:
        if (args.mg_only and len(queue.ids) >= 8 and _fast_schedule_env_enabled()
                and queue.env.get("CAF_FAST_PER_GPU") == "2"):
            queue.run_mixed(mg_train_items())
        else:
            queue.run(
                "benchmark_train",
                {t: partial(benchmark_train, r, portfolio, args.rc_include_csdw, args.track_c, sync) for t, r in mg_recipes.items()},
                after=prune,
                inputs_digest={t: (lambda r_mg=r: _mg12_train_inputs_digest(root, r_mg, portfolio)) for t, r in mg_recipes.items()},
            )
    elif not stage2_fast_handled:
        queue.run(
            "benchmark",
            {
                t: partial(
                    benchmark,
                    r,
                    portfolio,
                    args.rc_include_csdw,
                    args.track_c,
                    sync,
                    eval_deferred=args.eval_deferred,
                    eval_non_primary_pool=args.eval_non_primary_pool,
                )
                for t, r in mg_recipes.items()
            },
            after=prune,
            inputs_digest={
                t: (lambda r_mg=r: _mg12_inputs_digest(root, r_mg, portfolio, eval_non_primary_pool=args.eval_non_primary_pool))
                for t, r in mg_recipes.items()
            },
        )
    if (not stage2_fast_handled) and rc in tasks:
        r_rc = recipes[rc]
        eval_width = min(len(queue.ids), 8)
        eval_gpus = ",".join(str(i) for i in range(eval_width))
        final_dir = r_rc.out / "main"
        final_dir.mkdir(parents=True, exist_ok=True)

        def _kitchen_digest():
            return _kitchen_full_digest(
                root,
                r_rc,
                args.rc_include_csdw,
                track=args.track_c,
                portfolio=portfolio,
                eval_non_primary_pool=args.eval_non_primary_pool,
            )

        def _paths_digest(paths, extra=()):
            def _calc():
                entries = [
                    *extra,
                    *((p.relative_to(root).as_posix(), _weight_sha_or_archived(p)) for p in sorted(set(paths))),
                ]
                return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()

            return _calc

        def _stage_jobs_verified(stage_names, keys, digest_map, cmds_map=None):
            names_t = (stage_names,) if isinstance(stage_names, str) else tuple(stage_names)
            for k in keys:
                d_fn = digest_map.get(k) if isinstance(digest_map, dict) else digest_map
                d_val = d_fn() if d_fn is not None else None
                ok_k = any(
                    verify_job_outputs(queue.control / st_n / f"{k}.done", queue.contract_sha, d_val)
                    for st_n in names_t
                )
                if not ok_k and args.eval_deferred and cmds_map is not None and k in cmds_map:
                    ok_k = _deferred_trained_ready(cmds_map[k])
                if not ok_k:
                    return False
            return True

        kitchen_done = queue.control / "kitchen" / f"{rc}.done"
        kitchen_already_done = False
        if (not args.train_only) and kitchen_done.is_file():
            try:
                kitchen_already_done = verify_job_outputs(kitchen_done, queue.contract_sha, _kitchen_digest())
            except (OSError, ValueError, KeyError):
                kitchen_already_done = False
        if not kitchen_already_done:
            cmd_fresh_cmd = r_rc.fast(primary_cand, 42, r_rc.out / "cmd_fresh", kind="cmd")
            cmd_stale_cmd = r_rc.fast(
                primary_cand, 42, r_rc.out / "cmd_stale_trained", kind="cmd", feedback_mode="stale"
            )
            a2c2_cmd = r_rc.a2c2(peak=True)
            cmd_cmds_map = {"a2c2": a2c2_cmd, "cmd_fresh": cmd_fresh_cmd, "cmd_stale_trained": cmd_stale_cmd}
            cmd_train_jobs = {
                k: (lambda run, c=cmd_k: (CompletedCommands(r_rc, run)(c), list(command_artifacts(c, r_rc.robot)))[1])
                for k, cmd_k in cmd_cmds_map.items()
            }
            cmd_in_digests = {
                k: _paths_digest(
                    [r_rc.ckpt("cmd", 42)],
                    extra=() if k == "a2c2" else [("candidate", str(primary_cand)), ("job", k)],
                )
                for k in cmd_cmds_map
            }
            m42_cmds = {
                f"cand_{cname}": r_rc.fast(
                    cname,
                    42,
                    r_rc.out / "cand" / cname,
                    peak=(cname == primary_cand),
                    soup=(cname == primary_cand),
                )
                for cname in portfolio
            }
            for s_extra in (43, 44):
                m42_cmds[f"cand_{primary_cand}_s{s_extra}"] = r_rc.fast(
                    primary_cand, s_extra, r_rc.out / "cand" / f"{primary_cand}_s{s_extra}"
                )
            m42_cmds["caf_stale_trained"] = r_rc.fast(
                primary_cand, 42, r_rc.out / "caf_stale_trained", feedback_mode="stale"
            )
            m42_cmds["no_wrist"] = r_rc.fast(primary_cand, 42, r_rc.out / "no_wrist", no_wrist=True)
            m42_cmds["ungated"] = r_rc.fast(primary_cand, 42, r_rc.out / "ungated", ungated=True)
            m42_cmds["zero_ctx"] = r_rc.fast(primary_cand, 42, r_rc.out / "zero_ctx", zero=True)
            if args.train_only:
                m42_cmds["grip_head"] = r_rc.fast(
                    primary_cand, 42, r_rc.out / "grip_head", use_gripper_head=True, lambda_g=0.05
                )
                m42_cmds["tr16"] = r_rc.fast(primary_cand, 42, r_rc.out / "tr16", train_horizon=16)
                m42_cmds["single_qr1"] = r_rc.fast(
                    primary_cand, 42, r_rc.out / "single_qr1", mode="single_contact_gated"
                )
                m42_cmds["live_kv"] = r_rc.fast(
                    primary_cand, 42, r_rc.out / "live_kv", visual_readout_mode="live_kv"
                )
            m42_jobs = {
                k: (lambda run, c=cmd_k: (CompletedCommands(r_rc, run)(c), list(command_artifacts(c, r_rc.robot)))[1])
                for k, cmd_k in m42_cmds.items()
            }
            m42_in_digests = {
                k: _paths_digest(
                    [r_rc.ckpt("motion", 42)],
                    extra=[("candidate", k.removeprefix("cand_") if k.startswith("cand_") else str(primary_cand)), ("job", k)],
                )
                for k in m42_jobs
            }
            primary_rc_fast = r_rc.out / "cand" / primary_cand / "fast_final.pt"
            post_cmds_map = (
                {
                    "motion_rpred": r_rc.fast(
                        primary_cand,
                        42,
                        r_rc.out / "motion_rpred",
                        residual_target_mode="r_pred",
                        reference_fast=primary_rc_fast,
                    ),
                    "diag_qfixed": r_rc.qfixed(primary_rc_fast),
                    "diag_parity": r_rc.diag_parity(primary_rc_fast),
                }
                if args.train_only
                else {}
            )
            post_jobs = {
                k: (lambda run, c=cmd_k: (CompletedCommands(r_rc, run)(c), list(command_artifacts(c, r_rc.robot)))[1])
                for k, cmd_k in post_cmds_map.items()
            }
            post_in_digests = {
                k: _paths_digest([r_rc.ckpt("motion", 42), primary_rc_fast], extra=[("job", k)])
                for k in post_cmds_map
            }

            def _build_cmd_cache(run):
                cc = CompletedCommands(r_rc, run)
                need_any = any(not cc.ready(c) for c in cmd_cmds_map.values())
                need_wrist = any(not cc.ready(c) for k, c in cmd_cmds_map.items() if k != "a2c2")
                if need_any:
                    return _run_feature_pair(r_rc, "cmd", cc, wrist=need_wrist)
                outs = []
                for c in cmd_cmds_map.values():
                    outs.extend(command_artifacts(c, r_rc.robot))
                return outs

            def _build_m42_cache(run):
                cc = CompletedCommands(r_rc, run)
                all_m42 = (*m42_cmds.values(), *post_cmds_map.values())
                if not all(cc.ready(c) for c in all_m42):
                    return _run_feature_pair(r_rc, "motion", cc, wrist=True)
                outs = []
                for c in all_m42:
                    outs.extend(command_artifacts(c, r_rc.robot))
                return outs

            if args.eval_deferred:
                _require_deferred_files([*cmd_cmds_map.values(), *m42_cmds.values()], r_rc.task)
            need_cmd_stage = not _stage_jobs_verified(("kitchen_train", "kitchen_cmd_train"), cmd_train_jobs, cmd_in_digests, cmd_cmds_map)
            need_m42_stage = not _stage_jobs_verified(("kitchen_train", "kitchen_motion_42_train"), m42_jobs, m42_in_digests, m42_cmds)
            if args.eval_deferred and (need_cmd_stage or need_m42_stage):
                raise RuntimeError("Deferred evaluation cannot schedule kitchen training")
            need_post_stage = bool(post_jobs) and (
                need_m42_stage or (not _stage_jobs_verified("kitchen_post_train", post_jobs, post_in_digests, post_cmds_map))
            )
            if args.train_only:
                if need_cmd_stage or need_m42_stage or need_post_stage:
                    _soft_require_space(root, 360, primary=sync.primary, hard_floor_gib=30, warn_only=not args.smoke)
                    cache_jobs = {}
                    train_jobs = {}
                    train_digests = {}
                    if need_cmd_stage:
                        cache_jobs["cmd_42"] = _build_cmd_cache
                        train_jobs.update(cmd_train_jobs)
                        train_digests.update(cmd_in_digests)
                    if need_m42_stage or need_post_stage:
                        cache_jobs["motion_42"] = _build_m42_cache
                    if need_m42_stage:
                        train_jobs.update(m42_jobs)
                        train_digests.update(m42_in_digests)
                    queue.run("kitchen_caches", cache_jobs, 1, refresh=True)
                    if train_jobs:
                        queue.run("kitchen_train", train_jobs, 1, inputs_digest=train_digests)
                    if need_post_stage:
                        queue.run("kitchen_post_train", post_jobs, 1, inputs_digest=post_in_digests)
                        if sync.primary and hasattr(sync, "send_many"):
                            rc_diags = [p for p in (r_rc.out / "qfixed.json", r_rc.out / "diag_parity.json") if p.is_file()]
                            if rc_diags:
                                sync.send_many(rc_diags)
                if sync.primary:
                    with queue.rank_lease.fence() if queue.rank_lease else contextlib.nullcontext():
                        cleanup_features(r_rc, "cmd", 42)
                        cleanup_features(r_rc, "motion", 42)
            else:
                if need_cmd_stage:
                    _soft_require_space(root, 20 if args.eval_deferred else 360, primary=sync.primary, hard_floor_gib=20 if args.eval_deferred else 50)
                    queue.run("kitchen_cmd_cache", {"cmd_42": _build_cmd_cache}, 1, refresh=True)
                    queue.run("kitchen_cmd_train", cmd_train_jobs, 1, inputs_digest=cmd_in_digests)
                    if sync.primary:
                        with queue.rank_lease.fence() if queue.rank_lease else contextlib.nullcontext():
                            cleanup_features(r_rc, "cmd", 42)
                if need_m42_stage:
                    _soft_require_space(root, 20 if args.eval_deferred else 240, primary=sync.primary, hard_floor_gib=20 if args.eval_deferred else 50)
                    queue.run("kitchen_motion_42_cache", {"motion_42": _build_m42_cache}, 1, refresh=True)
                    queue.run("kitchen_motion_42_train", m42_jobs, 1, inputs_digest=m42_in_digests)
                    if sync.primary:
                        with queue.rank_lease.fence() if queue.rank_lease else contextlib.nullcontext():
                            cleanup_features(r_rc, "motion", 42)
            if not args.train_only:
                def _make_rc_eval(cmd):
                    def _job(run):
                        cc = CompletedCommands(r_rc, run)
                        cc(cmd)
                        return list(command_artifacts(cmd, r_rc.robot))

                    return _job

                eval_jobs = {}
                eval_digests = {}
                for kind in ("vla_motion", "vla_motion_track", "space_style", "vla_cmd", "spindle"):
                    fast_w = r_rc.spindle / (r_rc.robot + ".pt") if kind == "spindle" else None
                    slow_k = "motion" if kind in ("vla_motion", "vla_motion_track", "space_style") else "cmd"
                    eval_jobs[f"main_{kind}"] = _make_rc_eval(
                        r_rc.evaluate(
                            kind,
                            final_dir / f"{kind}.json",
                            weights=fast_w,
                            gpus=eval_gpus,
                            spindle_expected_mode=("online_split_a" if kind == "spindle" else None),
                            eval_seed=42,
                        )
                    )
                    w_list = [r_rc.ckpt(slow_k, 42)] + ([fast_w] if fast_w is not None else [])
                    eval_digests[f"main_{kind}"] = _paths_digest(w_list)
                cf_fast = r_rc.out / "cmd_fresh" / "fast_final.pt"
                eval_jobs["main_cmd_fresh"] = _make_rc_eval(
                    r_rc.evaluate(
                        "cmd_fresh",
                        final_dir / "cmd_fresh.json",
                        seed=42,
                        slow="cmd",
                        weights=cf_fast,
                        gpus=eval_gpus,
                        exec_horizon=8,
                        eval_seed=42,
                    )
                )
                eval_digests["main_cmd_fresh"] = _paths_digest([r_rc.ckpt("cmd", 42), cf_fast])
                eval_jobs["main_cmd_stale_full"] = _make_rc_eval(
                    r_rc.evaluate(
                        "cmd_fresh",
                        final_dir / "cmd_stale_full.json",
                        seed=42,
                        slow="cmd",
                        weights=cf_fast,
                        gpus=eval_gpus,
                        exec_horizon=8,
                        force_anchor_wrist=True,
                        force_anchor_proprio=True,
                        eval_seed=42,
                    )
                )
                eval_digests["main_cmd_stale_full"] = _paths_digest([r_rc.ckpt("cmd", 42), cf_fast])
                cs_fast = r_rc.out / "cmd_stale_trained" / "fast_final.pt"
                eval_jobs["main_cmd_stale_trained"] = _make_rc_eval(
                    r_rc.evaluate(
                        "cmd_stale",
                        final_dir / "cmd_stale_trained.json",
                        seed=42,
                        slow="cmd",
                        weights=cs_fast,
                        gpus=eval_gpus,
                        exec_horizon=8,
                        eval_seed=42,
                    )
                )
                eval_digests["main_cmd_stale_trained"] = _paths_digest([r_rc.ckpt("cmd", 42), cs_fast])
                if args.rc_include_csdw:
                    eval_jobs["main_csdw"] = _make_rc_eval(
                        r_rc.evaluate("vla_cmd", final_dir / "csdw.json", slow="csdw", gpus=eval_gpus, eval_seed=42)
                    )
                    eval_digests["main_csdw"] = _paths_digest([r_rc.ckpt("csdw", 42)])
                eval_jobs["main_a2c2"] = _make_rc_eval(
                    r_rc.evaluate("a2c2", final_dir / "a2c2.json", weights=r_rc.out / "a2c2" / "final.pt", gpus=eval_gpus, eval_seed=42)
                )
                eval_digests["main_a2c2"] = _paths_digest([r_rc.ckpt("cmd", 42), r_rc.out / "a2c2" / "final.pt"])
                rc_blind_cands = portfolio if args.eval_non_primary_pool == "blind50" else (primary_cand,)
                for cname in rc_blind_cands:
                    for eval_seed in SEEDS:
                        if cname == primary_cand and eval_seed != 42:
                            cand_fast = r_rc.out / "cand" / f"{cname}_s{eval_seed}" / "fast_final.pt"
                            m_seed = eval_seed
                        else:
                            cand_fast = r_rc.out / "cand" / cname / "fast_final.pt"
                            m_seed = 42
                        eval_jobs[f"main_cand_{cname}_s{eval_seed}"] = _make_rc_eval(
                            r_rc.evaluate(
                                "caf_vla",
                                final_dir / f"cand_{cname}_s{eval_seed}.json",
                                seed=m_seed,
                                weights=cand_fast,
                                gpus=eval_gpus,
                                eval_seed=eval_seed,
                            )
                        )
                        eval_digests[f"main_cand_{cname}_s{eval_seed}"] = _paths_digest([r_rc.ckpt("motion", 42), cand_fast])
                if args.eval_non_primary_pool == "dev50" and len(portfolio) > 1:
                    dev_cand_dir = r_rc.out / "dev_cand"
                    dev_cand_dir.mkdir(parents=True, exist_ok=True)
                    for cname in portfolio:
                        cand_fast = r_rc.out / "cand" / cname / "fast_final.pt"
                        eval_jobs[f"dev_cand_{cname}_s42"] = _make_rc_eval(
                            r_rc.evaluate(
                                "caf_vla",
                                dev_cand_dir / f"cand_{cname}_s42.json",
                                split="dev50",
                                seed=42,
                                weights=cand_fast,
                                gpus=eval_gpus,
                                eval_seed=42,
                            )
                        )
                        eval_digests[f"dev_cand_{cname}_s42"] = _paths_digest([r_rc.ckpt("motion", 42), cand_fast])
                primary_fast = r_rc.out / "cand" / primary_cand / "fast_final.pt"
                eval_jobs["main_caf_stale"] = _make_rc_eval(
                    r_rc.evaluate(
                        "caf_vla",
                        final_dir / "caf_stale.json",
                        seed=42,
                        weights=primary_fast,
                        gpus=eval_gpus,
                        force_anchor_wrist=True,
                        eval_seed=42,
                    )
                )
                eval_digests["main_caf_stale"] = _paths_digest([r_rc.ckpt("motion", 42), primary_fast])
                eval_jobs["main_caf_stale_full"] = _make_rc_eval(
                    r_rc.evaluate(
                        "caf_vla",
                        final_dir / "caf_stale_full.json",
                        seed=42,
                        weights=primary_fast,
                        gpus=eval_gpus,
                        force_anchor_wrist=True,
                        force_anchor_proprio=True,
                        eval_seed=42,
                    )
                )
                eval_digests["main_caf_stale_full"] = _paths_digest([r_rc.ckpt("motion", 42), primary_fast])
                caf_st_fast = r_rc.out / "caf_stale_trained" / "fast_final.pt"
                eval_jobs["main_caf_stale_trained"] = _make_rc_eval(
                    r_rc.evaluate(
                        "caf_stale",
                        final_dir / "caf_stale_trained.json",
                        seed=42,
                        weights=caf_st_fast,
                        gpus=eval_gpus,
                        eval_seed=42,
                    )
                )
                eval_digests["main_caf_stale_trained"] = _paths_digest([r_rc.ckpt("motion", 42), caf_st_fast])
                for abl_name in ("no_wrist", "ungated"):
                    abl_fast = r_rc.out / abl_name / "fast_final.pt"
                    eval_jobs[f"main_{abl_name}"] = _make_rc_eval(
                        r_rc.evaluate(
                            "caf_vla",
                            final_dir / f"{abl_name}.json",
                            seed=42,
                            weights=abl_fast,
                            gpus=eval_gpus,
                            eval_seed=42,
                        )
                    )
                    eval_digests[f"main_{abl_name}"] = _paths_digest([r_rc.ckpt("motion", 42), abl_fast])
                queue.run("kitchen_eval", eval_jobs, eval_width, inputs_digest=eval_digests)

                def _finalize_kitchen(run):
                    sync.archive(r_rc.out, defer=True)
                    return list(result_files(r_rc.out))

                queue.run("kitchen", {rc: _finalize_kitchen}, 1, after=prune, inputs_digest=_kitchen_digest)
    if (not args.train_only) and args.include_offline_calib_ablation:
        def _run_calib_ablation_for_recipe(r_cal, run, *, gpus="0"):
            runner = CompletedCommands(r_cal, run)
            cal_dir = r_cal.out / "calib_ablation"
            cal_dir.mkdir(parents=True, exist_ok=True)
            sp_off = r_cal.spindle / "offline" / (r_cal.robot + ".pt")
            c_sp = r_cal.evaluate(
                "spindle",
                cal_dir / "spindle_offline.json",
                weights=sp_off,
                gpus=gpus,
                spindle_expected_mode="offline_pack",
                eval_seed=42,
            )
            c_sp_b1 = r_cal.evaluate(
                "space_style",
                cal_dir / "space_offline_b1.json",
                gpus=gpus,
                space_offline_b1_init=True,
                eval_seed=42,
            )
            runner(c_sp)
            runner(c_sp_b1)
            sync.archive(cal_dir, defer=True)
            return [*command_artifacts(c_sp, r_cal.robot), *command_artifacts(c_sp_b1, r_cal.robot)]

        mg_cal = {t: r for t, r in recipes.items() if not r.rc}
        if mg_cal:
            queue.run(
                "calib_ablation",
                {t: partial(_run_calib_ablation_for_recipe, r, gpus="0") for t, r in mg_cal.items()},
                after=prune,
                inputs_digest={t: (lambda r_cal=r: _calib_ablation_inputs_digest(root, r_cal)) for t, r in mg_cal.items()},
            )
        if rc in recipes:
            rc_cal_w = min(len(queue.ids), 8)
            rc_cal_g = ",".join(str(i) for i in range(rc_cal_w))
            queue.run(
                "calib_ablation",
                {rc: partial(_run_calib_ablation_for_recipe, recipes[rc], gpus=rc_cal_g)},
                rc_cal_w,
                after=prune,
                inputs_digest={rc: (lambda r_cal=recipes[rc]: _calib_ablation_inputs_digest(root, r_cal))},
            )
    if args.train_only:
        if fast_schedule:
            if not mixed_csdw and csdw_jobs:
                remaining = csdw_items()
                if remaining:
                    queue.run_mixed(remaining)
        else:
            for width in (8, 4, 2):
                work_csdw = {}
                for task, kind, seed in csdw_jobs:
                    r_job = recipes[task]
                    w_eff = rc_job_widths.get(kind, r_job.width) if r_job.rc else r_job.width
                    if w_eff != width:
                        continue
                    if (
                        r_job.ckpt(kind, seed).with_suffix(".archived.json").is_file()
                        and consumers_finished(
                            r_job,
                            queue,
                            args.track_c,
                            kind,
                            seed,
                            args.rc_include_csdw,
                            data=data,
                            recipes=recipes,
                            include_offline_calib=bool(getattr(args, "include_offline_calib_ablation", False)),
                            portfolio=portfolio,
                            eval_non_primary_pool=args.eval_non_primary_pool,
                        )
                    ):
                        continue
                    r_eff = dataclasses.replace(r_job, width=w_eff)
                    work_csdw[f"{task}_{kind}_{seed}"] = partial(train_slow, r_eff, kind, seed, sync)
                if work_csdw:
                    slots = min(args.gpus // width, len(work_csdw))
                    incomplete = sum(not (queue.control / f"slow_csdw_{width}" / (key + ".done")).exists() for key in work_csdw)
                    if incomplete:
                        reserve = min(incomplete, slots) * 60 + min(incomplete, args.gpus // 8) * 60 + 128
                        _soft_require_space(
                            root,
                            reserve,
                            primary=sync.primary,
                            hard_floor_gib=30,
                            warn_only=bool(args.train_only and not args.smoke),
                        )
                    queue.run(
                        f"slow_csdw_{width}",
                        work_csdw,
                        width,
                        after=(lambda _: sync.request_sweep(queue, prune)) if sync.primary else None,
                    )
        if sync.primary:
            manifest_p = root / "train_only_manifest.json"
            tr_doc = {
                "mode": "train_only",
                "phase": "full_portfolio_train",
                "wave_order": "core_stage1_then_stage2_with_csdw" if mixed_csdw else "core_stage1_then_stage2_then_csdw",
                "fast_schedule": bool(fast_schedule),
                "rc_slow_width": int(recipes[rc].width) if rc in recipes else None,
                "rc_job_widths": {k: int(v) for k, v in rc_job_widths.items()} if rc_job_widths else {},
                "pilot_trained": False,
                "spindle_offline_trained": bool(args.include_offline_calib_ablation),
                "zero_ctx_trained": bool(rc in tasks),
                "ablations_trained": [
                    f"{primary_cand}_s43",
                    f"{primary_cand}_s44",
                    "cmd_stale_trained",
                    "caf_stale_trained",
                    "grip_head",
                    "tr16",
                    "single_qr1",
                    "live_kv",
                    "motion_rpred",
                    "qfixed",
                    "diag_parity",
                ],
                "candidates": list(portfolio),
                "primary_candidate": primary_cand,
                "train_seeds": list(SEEDS),
                "slow_train_seeds": [42],
                "fast_primary_train_seeds": list(SEEDS),
                "eval_seeds": list(SEEDS),
                "rc_action_mode": args.rc_action_mode,
                "mg_tasks": sorted(mg_recipes),
                "rc_mode": rc if rc in tasks else None,
                "rc_include_csdw": bool(args.rc_include_csdw),
            }
            write_json(manifest_p, tr_doc)
            sync.send(manifest_p)
            try:
                from scripts.cluster import OptionalWandbRun

                wb = OptionalWandbRun(
                    project="caf_summary",
                    name=f"{root.name}_train_only",
                    log_dir=root,
                    config=tr_doc,
                    enabled=True,
                )
                try:
                    wb.log_summary(
                        {
                            "train_only_complete": 1,
                            "n_slow_jobs": len(jobs),
                            "n_candidates": len(portfolio),
                            "spindle_offline_trained": int(bool(args.include_offline_calib_ablation)),
                            "zero_ctx_trained": 1,
                            "full_train": 1,
                        }
                    )
                finally:
                    wb.finish()
            except Exception:
                pass
        return jobs
    queue.run(
        "summary",
        {
            "main": lambda run: summarize(
                root,
                recipes,
                portfolio,
                args.rc_include_csdw,
                eval_non_primary_pool=args.eval_non_primary_pool,
                include_offline_calib=bool(args.include_offline_calib_ablation),
            )
        },
        outputs=lambda _: [root / "summary.json"],
        inputs_digest=lambda: summary_digest(
            root,
            recipes,
            portfolio,
            eval_non_primary_pool=args.eval_non_primary_pool,
            include_offline_calib=bool(args.include_offline_calib_ablation),
        ),
    )
    if sync.primary:
        sync.send(root / "summary.json")
        if (root / "summary.json").is_file():
            _log_summary_wandb(root, read_json(root / "summary.json"), ",".join(portfolio), args.rc_include_csdw)
    if args.track_c:
        from caf_vla.rua_adapter import server_python

        sam3_p = data / "sam3" / "sam3.pt"
        sam3_prov_p = root / "track_c_provenance.json"
        if sam3_prov_p.exists():
            if not sam3_p.is_file():
                raise FileNotFoundError("Track C SAM3 weights missing for previously locked run")
            if read_json(sam3_prov_p) != {"sam3_sha256": sha256_file(sam3_p)}:
                raise ValueError("Track C SAM3 provenance differs. Choose a new run tag.")

        def run_track(run):
            try:
                if not sam3_p.is_file():
                    raise FileNotFoundError("Track C requires authorized SAM3 weights")
                server_python()
            except (FileNotFoundError, RuntimeError) as exc:
                path = root / "track_status.json"
                write_json(path, {"state": "blocked", "reason": redact(str(exc)), "main_complete": True})
                if sync.primary:
                    sync.send(path)
                raise RuntimeError(
                    f"{exc}. Main results are retained. Resume with the same tag after provisioning."
                ) from None
            sam3_prov = {"sam3_sha256": sha256_file(sam3_p)}
            if sam3_prov_p.exists() and read_json(sam3_prov_p) != sam3_prov:
                raise ValueError("Track C SAM3 provenance differs. Choose a new run tag.")
            write_json(sam3_prov_p, sam3_prov)
            run(recipes[rc].track(data))
            write_json(root / "track_status.json", {"state": "complete", "main_complete": True})

        queue.run(
            "track",
            {rc: run_track},
            4,
            outputs=lambda _: [root / "track_status.json", root / "track_c_provenance.json", recipes[rc].out / "track_c.json"],
            after=prune,
            inputs_digest=lambda: _track_inputs_digest(data, recipes[rc]),
        )
        if sync.primary:
            sync.send_many([root / "track_status.json", root / "track_c_provenance.json"])
    return jobs


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, choices=(0, 1, 2, 4, 6, 8, 16, 32))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rc-steps", type=int, default=75000)
    parser.add_argument("--rc-fast-steps", type=int, default=120000)
    parser.add_argument("--rc-mode", choices=("rc24", "rc10"), default="rc24")
    parser.add_argument("--rc-action-mode", choices=("7d", "12d"), default="12d")
    parser.add_argument("--rc-include-csdw", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--include-offline-calib-ablation", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mg-only", action="store_true")
    parser.add_argument("--track-c", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work_gpu")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "DATA")
    parser.add_argument("--run-tag", default="main")
    parser.add_argument("--results-hf-repo", default=os.environ.get("RESULTS_HF_REPO", ""))
    parser.add_argument("--results-prefix", default=os.environ.get("CAF_RESULTS_PREFIX", ""))
    parser.add_argument("--prune-archived-slow", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--offline-assets", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-deferred", action="store_true")
    parser.add_argument("--champion", choices=PREFERENCE, default=None)
    parser.add_argument("--candidates", default="all")
    parser.add_argument("--eval-non-primary-pool", choices=("dev50", "blind50"), default="dev50")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.candidates = ",".join(parse_candidates_spec(args.candidates, args.champion))
    except ValueError as exc:
        parser.error(str(exc))
    if args.eval_deferred and (args.train_only or args.smoke):
        parser.error("--eval-deferred cannot be combined with --train-only or --smoke")
    if args.gpus is None:
        args.gpus = 1 if (args.smoke or args.eval_deferred) else 8
    allow_non8 = os.environ.get("ALLOW_NON_8GPU", "0").strip() == "1"
    if args.gpus == 0:
        if args.smoke:
            args.gpus = 1
        else:
            import torch

            local_n = torch.cuda.device_count() if torch.cuda.is_available() else 8
            _, cluster_nodes = detect_cluster()
            if args.eval_deferred:
                detected_total = max(1, local_n * (cluster_nodes or 1))
            elif allow_non8 and args.train_only:
                detected_total = max(2, local_n * (cluster_nodes or 1))
                if detected_total not in (2, 4, 6, 8, 16, 32):
                    parser.error(f"Auto-detected GPU count {detected_total} is not supported")
            else:
                detected_total = max(8, local_n * (cluster_nodes or 1))
                if detected_total not in (8, 16, 32):
                    parser.error(f"Auto-detected GPU count {detected_total} is not in (8, 16, 32)")
            args.gpus = detected_total
    valid_train_gpus = (2, 4, 6, 8, 16, 32) if (allow_non8 and args.train_only) else (8, 16, 32)
    if (
        args.rc_steps < 1
        or args.rc_fast_steps < 1
        or (args.smoke and args.gpus != 1)
        or ((args.gpus not in valid_train_gpus) and (not args.smoke) and (not args.eval_deferred))
    ):
        parser.error("Use 1/2/4/6 GPUs only for smoke (1 GPU) or --eval-deferred runs and a positive kitchen budget")
    if args.include_offline_calib_ablation is None:
        args.include_offline_calib_ablation = bool(args.train_only)
    if args.eval_deferred and args.track_c and (args.gpus < 4 or args.gpus % 4 != 0):
        parser.error("Track C requires a positive multiple of 4 GPUs")
    if args.smoke and (args.track_c or args.mg_only or args.rc_include_csdw is True or args.prune_archived_slow or args.train_only):
        parser.error("Smoke runs use only the isolated two-task protocol")
    if args.rc_include_csdw is None:
        args.rc_include_csdw = not args.smoke
    cuda_tag = os.getenv("CAF_TORCH_CUDA", "cu129")
    if not args.smoke and cuda_tag != "cu129":
        if cuda_tag in ("cu126", "cu128") and os.getenv("STRICT_CU129", "0").strip() != "1":
            print(f"[WARN] Non-cu129 CUDA tag {cuda_tag!r} active (set STRICT_CU129=1 to enforce cu129).", file=sys.stderr, flush=True)
        else:
            parser.error("Production requires cu129")
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", args.run_tag):
        parser.error("Invalid run tag")
    if args.offline_assets and (not _resolve_results_repo(args.results_hf_repo)) and (not os.environ.get("HF_TOKEN", "").strip()):
        args.local_only = True
    if (args.local_only and args.prune_archived_slow) or (args.mg_only and args.track_c):
        parser.error("Incompatible delivery or benchmark options")
    if args.prune_archived_slow and not _resolve_results_repo(args.results_hf_repo):
        parser.error("--prune-archived-slow requires --results-hf-repo")
    return args


def fingerprint(args):
    h = hashlib.sha256()
    h.update((ROOT / "pyproject.toml").read_bytes())
    for folder in ("caf_vla", "configs", "scripts"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".yaml", ".json", ".sh"):
                h.update(path.relative_to(ROOT).as_posix().encode())
                h.update(path.read_bytes())
    keys = (
        "smoke",
        "rc_steps",
        "rc_fast_steps",
        "rc_mode",
        "rc_action_mode",
        "rc_include_csdw",
        "mg_only",
        "track_c",
        "gpus",
        "data_dir",
        "local_only",
        "candidates",
    )
    resolved_repo = _resolve_results_repo(args.results_hf_repo) if not args.local_only else ""
    upload_enabled = (not args.local_only) and bool(resolved_repo)
    tag = ("smoke-" if args.smoke else "") + args.run_tag
    eff_prefix = (
        (args.results_prefix.strip() or os.environ.get("CAF_RESULTS_PREFIX", "").strip() or f"runs/{tag}").strip("/")
        if upload_enabled
        else ""
    )
    return {
        "code": h.hexdigest(),
        "cuda": os.getenv("CAF_TORCH_CUDA", "cu129"),
        "upload_enabled": str(upload_enabled),
        "results_hf_repo": resolved_repo if upload_enabled else "",
        "results_prefix": eff_prefix,
        **{key: str(getattr(args, key).resolve() if key == "data_dir" else getattr(args, key)) for key in keys},
    }


def _current_job_id():
    explicit = os.environ.get("CAF_ATTEMPT_ID", "").strip()
    if explicit:
        return explicit
    if os.environ.get("CAF_FRESH_INPUTS") == "1":
        shared = os.environ.get("ACTIONSKETCH_ATTEMPT_UUID", "").strip()
        if re.fullmatch("[a-f0-9]{32}", shared):
            return shared
    for k in (
        "ARNOLD_TRIAL_ID",
        "ARNOLD_JOB_ID",
        "BYTED_JOB_ID",
        "MLP_TASK_ID",
        "SLURM_JOB_ID",
        "VOLCANO_JOB_NAME",
    ):
        val = os.environ.get(k, "").strip()
        if val:
            if k == "SLURM_JOB_ID":
                rcnt = os.environ.get("SLURM_RESTART_COUNT", "").strip()
                if rcnt:
                    return f"{val}_r{rcnt}"
                return val
            for ak in ("ARNOLD_ATTEMPT_ID", "ARNOLD_RETRY_COUNT", "ARNOLD_RESTART_COUNT", "BYTED_RETRY_COUNT", "MLP_RETRY_COUNT"):
                aval = os.environ.get(ak, "").strip()
                if aval:
                    return f"{val}_a{aval}"
            return val
    return ""


def _check_cancel_state(control, run_uuid, *, stop_ev=None, retries=5, delay=0.2):
    if stop_ev is not None and stop_ev.is_set():
        return "cancelled"
    if not run_uuid:
        return "clear"
    p = control / f"cancel_{run_uuid}.json"
    for idx in range(max(1, int(retries))):
        try:
            return "cancelled" if p.exists() else "clear"
        except OSError:
            if idx + 1 < max(1, int(retries)):
                time.sleep(delay)
    return "unknown"


def _done_file_state(done_p, *, raise_on_io=False):
    try:
        if not done_p.is_file():
            return "missing", None
        doc = read_json(done_p)
    except FileNotFoundError:
        return "missing", None
    except OSError:
        if raise_on_io:
            raise
        return "io_error", None
    except (ValueError, TypeError):
        return "corrupt", None
    if not isinstance(doc, dict) or not isinstance(doc.get("complete"), bool):
        return "corrupt", None
    return ("complete" if doc["complete"] is True else "incomplete"), doc


def _read_primary_claim_dead(control, active):
    primary_claim = control / "primary.claim"
    holder = _stat_if_present(primary_claim)
    if holder is None or not stat.S_ISREG(holder.st_mode) or time.time() - holder.st_mtime > 600.0:
        return True
    inode = active.get("primary_inode")
    if not inode:
        return False
    if holder.st_ino != inode:
        return True
    try:
        return primary_claim.read_text(encoding="ascii") != active.get("primary_attempt")
    except (FileNotFoundError, UnicodeError):
        return True


def _primary_claim_is_dead(control, active):
    try:
        return _read_primary_claim_dead(control, active)
    except OSError:
        return True


def _wait_for_stale_rank_lock(
    control, lock, *, primary, rank, contract_sha, launch_mode=None, max_wait=660.0, poll=5.0
):
    try:
        if not lock.is_file():
            return None
    except OSError:
        pass
    wait_start = time.monotonic()
    wait_wall_start = time.time()
    last_mtime = None
    my_job = _current_job_id()
    while (time.monotonic() - wait_start) < max_wait:
        try:
            if not lock.is_file():
                break
            st = lock.stat()
        except FileNotFoundError:
            break
        except OSError:
            time.sleep(poll)
            continue
        if (time.time() - st.st_mtime) > 600.0:
            break
        cur_mtime = st.st_mtime_ns
        if last_mtime is not None and cur_mtime != last_mtime:
            raise RuntimeError("This node rank is already running")
        last_mtime = cur_mtime
        if not primary:
            try:
                if (control / "launch.json").is_file():
                    active = read_json(control / "launch.json")
                    if not isinstance(active, dict):
                        active = {}
                    cur_uid = active.get("run_uuid", "")
                    active_job = str(active.get("job_id", "") or "")
                    different_job = bool(my_job) and bool(active_job) and active_job != my_job
                    same_job = bool(my_job) and bool(active_job) and active_job == my_job
                    if (
                        cur_uid
                        and active.get("contract_sha") == contract_sha
                        and (launch_mode is None or active.get("launch_mode") == launch_mode)
                        and not different_job
                        and (same_job or not _read_primary_claim_dead(control, active))
                    ):
                        cs = control / f"cancel_{cur_uid}.json"
                        ds = control / f"done_{cur_uid}.json"
                        ds_state, _ = _done_file_state(ds)
                        cs_stat = _stat_if_present(cs)
                        if cs_stat is not None and stat.S_ISREG(cs_stat.st_mode):
                            c_mtime = cs_stat.st_mtime
                            if c_mtime >= (st.st_mtime - 5.0) and c_mtime > wait_wall_start:
                                raise InterruptedError("Primary cancelled before helper rejoin")
                        ready_p = control / "ready.json"
                        if ds_state in ("complete", "incomplete") and ready_p.is_file():
                            d_mtime = ds.stat().st_mtime
                            if d_mtime >= (st.st_mtime - 5.0) and d_mtime > wait_wall_start:
                                ready = read_json(ready_p)
                                if (
                                    isinstance(ready, dict)
                                    and ready.get("run_uuid") == cur_uid
                                    and ready.get("contract_sha") == contract_sha
                                    and str(rank) in (ready.get("participants") or {})
                                ):
                                    if ds_state == "complete":
                                        return "done"
                                    raise RuntimeError("Primary exited incomplete before helper rejoin")
            except (InterruptedError, RuntimeError):
                raise
            except Exception:
                pass
        time.sleep(poll)
    return None


def _is_barrier_json_read_transient(exc):
    return _is_transient_control_io(exc) or (
        os.name == "nt" and isinstance(exc, PermissionError) and exc.errno == errno.EACCES
    )


class _BarrierReadError(Exception):
    pass


class _BarrierStateUnknownError(TimeoutError):
    pass


def _startup_timeout():
    if os.environ.get("CAF_FRESH_INPUTS") != "1" and os.environ.get("CAF_RESUME_INPUTS") != "1":
        return None
    seconds = int(os.environ.get("CAF_STARTUP_TIMEOUT_S", "600"))
    if seconds <= 0:
        raise ValueError("CAF_STARTUP_TIMEOUT_S must be positive")
    return seconds


def generation_barrier(
    queue,
    rank,
    nodes,
    timeout=None,
    *,
    deadline=None,
    rank_lease=None,
    assets_provenance_sha="",
    launch_mode="full",
    selected_candidate=None,
    include_offline_calib=False,
    eval_non_primary_pool="dev50",
):
    control = queue.control
    if timeout is None:
        timeout = _startup_timeout() or 14400
    if deadline is None:
        deadline = time.monotonic() + timeout
    marker = control / "ready.json"
    launch = control / "launch.json"
    joined_dead_since = None

    def check_stop():
        if queue.stop.is_set():
            raise InterruptedError("Cluster aborted during generation barrier")

    def observe(operation, *args, is_transient=_is_transient_control_io, **kwargs):
        try:
            return operation(*args, **kwargs)
        except OSError as exc:
            if not is_transient(exc):
                raise
            raise _BarrierReadError from exc

    def poll(check, message):
        nonlocal joined_dead_since
        while True:
            check_stop()
            try:
                result = check()
                if result is not None:
                    check_stop()
                    return result
            except _BarrierReadError as exc:
                unknown = exc.__cause__
                joined_dead_since = None
            else:
                unknown = None
            remaining = deadline - time.monotonic()
            if remaining > 0:
                queue.stop.wait(min(1.0, remaining))
                check_stop()
                if time.monotonic() < deadline:
                    continue
                if queue.run_uuid:
                    try:
                        if cancel_stat(queue.run_uuid) is not None:
                            raise InterruptedError("Cluster aborted during generation barrier")
                    except _BarrierReadError as exc:
                        unknown = exc.__cause__
            if unknown is not None:
                raise _BarrierStateUnknownError(f"{message}: generation state could not be verified") from unknown
            raise TimeoutError(message)

    def _safe_read_dict(p):
        try:
            doc = observe(read_json, p, is_transient=_is_barrier_json_read_transient)
            return doc if isinstance(doc, dict) else None
        except (FileNotFoundError, ValueError, TypeError):
            return None

    def cancel_stat(run_uuid):
        return observe(_stat_if_present, control / f"cancel_{run_uuid}.json")

    unsettled = set()

    @contextlib.contextmanager
    def publish_fence(run_uuid):
        guard = _lease_guard(rank_lease.path) if rank_lease else job_fence()
        with guard:
            if rank_lease:
                rank_lease.check()
            check_stop()
            if cancel_stat(run_uuid) is not None:
                raise InterruptedError("Cluster aborted during generation barrier publication")
            if timeout > 0 and time.monotonic() >= deadline:
                raise TimeoutError("Waiting for generation barrier publication")
            yield

    def publish(path, payload):
        if path in unsettled:
            with publish_fence(payload["run_uuid"]):
                if _safe_read_dict(path) == payload:
                    unsettled.discard(path)
                    return
        try:
            write_json(path, payload, lease=rank_lease, fence=lambda: publish_fence(payload["run_uuid"]))
        except OSError as exc:
            if _is_transient_control_io(exc):
                unsettled.add(path)
            raise
        unsettled.discard(path)

    if rank == 0:
        participants = {}

        def collect_helpers():
            if cancel_stat(queue.run_uuid) is not None:
                raise InterruptedError("Cluster aborted during generation barrier")
            for i in range(1, nodes):
                request = control / f"join_{i}.json"
                row = _safe_read_dict(request)
                if row is not None and row.get("run_uuid") == queue.run_uuid:
                    if row.get("contract_sha") != queue.contract_sha:
                        raise ValueError("Cluster launch contract differs")
                    if row.get("launch_mode", "full") != launch_mode:
                        raise ValueError("Cluster launch execution mode differs across nodes")
                    if row.get("selected_candidate") != selected_candidate:
                        raise ValueError("Cluster launch candidate differs across nodes")
                    if bool(row.get("include_offline_calib", False)) != bool(include_offline_calib):
                        raise ValueError("Cluster offline calibration ablation flag differs across nodes")
                    if row.get("eval_non_primary_pool", "dev50") != str(eval_non_primary_pool):
                        raise ValueError("Cluster eval_non_primary_pool differs across nodes")
                    if row.get("nonce"):
                        participants[str(i)] = row["nonce"]
            if len(participants) < nodes - 1:
                return None
            check_stop()
            if cancel_stat(queue.run_uuid) is not None:
                raise InterruptedError("Cluster aborted during generation barrier")
            ready_doc = dict(
                run_uuid=queue.run_uuid,
                contract_sha=queue.contract_sha,
                launch_mode=launch_mode,
                selected_candidate=selected_candidate,
                include_offline_calib=bool(include_offline_calib),
                eval_non_primary_pool=str(eval_non_primary_pool),
                assets_verified=True,
                participants=participants,
            )
            if assets_provenance_sha:
                ready_doc["assets_provenance_sha"] = assets_provenance_sha
            observe(publish, marker, ready_doc)
            return participants

        poll(collect_helpers, "Waiting for helper nodes")
        try:
            return _safe_read_dict(launch)
        except _BarrierReadError:
            return None

    nonce = uuid.uuid4().hex
    barrier_start_wall = time.time()
    raw_grace_s = max(1.0, float(os.environ.get("CAF_RELAUNCH_GRACE_S", "660.0")))
    relaunch_grace_s = min(raw_grace_s, max(0.5, 0.4 * float(timeout)))
    same_job_cancel_seen = {}
    my_job = _current_job_id()

    def is_prior_cancel(active, current, active_job, c_mtime, done_p):
        if my_job and active_job:
            if current == queue.run_uuid or c_mtime >= barrier_start_wall - 2.0:
                return False
            first_seen = same_job_cancel_seen.setdefault(current, time.monotonic())
            if time.monotonic() - first_seen < relaunch_grace_s:
                return True
            primary_lock = control / "primary.claim"
            holder = observe(_stat_if_present, primary_lock) if active.get("primary_attempt") else None
            if (
                holder is None or not stat.S_ISREG(holder.st_mode)
                or holder.st_mtime < barrier_start_wall or time.time() - holder.st_mtime >= 600
            ):
                return False
            try:
                token = observe(primary_lock.read_text, encoding="ascii")
            except (FileNotFoundError, UnicodeError):
                return False
            return bool(re.fullmatch("[0-9a-f]{32}", token)) and token != active["primary_attempt"]
        if current == queue.run_uuid or not active.get("primary_inode"):
            return False
        if not observe(_read_primary_claim_dead, control, active):
            return False
        if c_mtime < barrier_start_wall:
            return True
        done_st, _ = observe(_done_file_state, done_p, raise_on_io=True)
        return done_st in ("complete", "incomplete")

    def verify_ready(active, ready, current, done_p, fresh_nonce):
        try:
            with _lease_guard(rank_lease.path):
                rank_lease.check()
                if _safe_read_dict(launch) != active or _safe_read_dict(marker) != ready:
                    return None
                if cancel_stat(current) is not None:
                    raise InterruptedError("Primary aborted before generation barrier")
                if not fresh_nonce:
                    done_st, _ = observe(_done_file_state, done_p, raise_on_io=True)
                    if done_st in ("complete", "incomplete"):
                        return None
                if (not fresh_nonce or active.get("primary_inode")) and observe(_read_primary_claim_dead, control, active):
                    return None
                return active
        except (FileNotFoundError, ValueError):
            return None
        except OSError as exc:
            if not _is_transient_control_io(exc):
                raise
            raise _BarrierReadError from exc

    reported_job_mismatch = False

    def join_primary():
        nonlocal joined_dead_since, reported_job_mismatch
        active = _safe_read_dict(launch)
        if active is None or not isinstance(active.get("run_uuid"), str) or not active["run_uuid"]:
            return None
        current = active["run_uuid"]
        active_job = str(active.get("job_id", "") or "")
        if my_job and active_job and active_job != my_job and current != queue.run_uuid:
            if not reported_job_mismatch:
                print(f"[PERF] rank={rank} phase=generation_barrier job_id_mismatch=1", flush=True)
                reported_job_mismatch = True
            return None
        cancelled = cancel_stat(current)
        done_p = control / f"done_{current}.json"
        if cancelled is not None:
            if not is_prior_cancel(active, current, active_job, cancelled.st_mtime, done_p):
                raise InterruptedError("Primary aborted before generation barrier")
            return None
        done_st, _ = observe(_done_file_state, done_p, raise_on_io=True)
        if done_st in ("complete", "incomplete"):
            if current == queue.run_uuid:
                raise RuntimeError("Primary finished before helper exited generation barrier")
            return None
        if current != queue.run_uuid:
            def abort(message):
                queue.run_uuid = current
                queue.cancel()
                raise ValueError(message)

            if active.get("launch_mode", "full") != launch_mode:
                abort("Cluster launch execution mode differs across nodes")
            if active.get("selected_candidate") != selected_candidate:
                abort("Cluster launch candidate differs across nodes")
            if bool(active.get("include_offline_calib", False)) != bool(include_offline_calib):
                abort("Cluster offline calibration ablation flag differs across nodes")
            if active.get("eval_non_primary_pool", "dev50") != str(eval_non_primary_pool):
                abort("Cluster eval_non_primary_pool differs across nodes")
            check_stop()
            observe(
                publish,
                control / f"join_{rank}.json",
                dict(
                    run_uuid=current,
                    nonce=nonce,
                    contract_sha=queue.contract_sha,
                    launch_mode=launch_mode,
                    selected_candidate=selected_candidate,
                    include_offline_calib=bool(include_offline_calib),
                    eval_non_primary_pool=str(eval_non_primary_pool),
                ),
            )
            queue.run_uuid = current
            joined_dead_since = None
        ready = _safe_read_dict(marker)
        if ready is not None:
            parts = ready.get("participants")
            if (
                ready.get("run_uuid") == current
                and ready.get("assets_verified") is True
                and ready.get("contract_sha") == queue.contract_sha
                and ready.get("launch_mode", "full") == launch_mode
                and ready.get("selected_candidate") == selected_candidate
                and bool(ready.get("include_offline_calib", False)) == bool(include_offline_calib)
                and ready.get("eval_non_primary_pool", "dev50") == str(eval_non_primary_pool)
                and isinstance(parts, dict)
            ):
                fresh_nonce = parts.get(str(rank)) == nonce
                if fresh_nonce and rank_lease is None:
                    return active
                if fresh_nonce or (
                    rank_lease and rank_lease.path == control / f"helper_{rank}.claim"
                    and active.get("contract_sha") == queue.contract_sha
                    and str(rank) in parts
                ):
                    verified = verify_ready(active, ready, current, done_p, fresh_nonce)
                    if verified is not None:
                        return verified
        if active.get("primary_inode"):
            if observe(_read_primary_claim_dead, control, active):
                if joined_dead_since is None:
                    joined_dead_since = time.monotonic()
                elif time.monotonic() - joined_dead_since > 120.0:
                    raise RuntimeError("Primary lease disappeared before generation barrier")
            else:
                joined_dead_since = None
        return None

    return poll(join_primary, "Waiting for the current primary asset check")


def watch_cancellation(queue, finished, *, is_helper=False):
    path = queue.control / f"cancel_{queue.run_uuid}.json"
    done_path = queue.control / f"done_{queue.run_uuid}.json"
    launch_path = queue.control / "launch.json"
    last_ok_mono = time.monotonic()
    while not finished.is_set():
        try:
            if path.exists():
                queue.stop.set()
                return
        except OSError:
            pass
        if is_helper:
            done_st_w, _ = _done_file_state(done_path)
            done_now = done_st_w == "complete"
            if not done_now:
                primary_ok = False
                try:
                    if launch_path.is_file():
                        active = read_json(launch_path)
                        if isinstance(active, dict) and active.get("run_uuid") == queue.run_uuid:
                            if not _primary_claim_is_dead(queue.control, active):
                                primary_ok = True
                except (OSError, ValueError, TypeError):
                    primary_ok = False
                if primary_ok:
                    last_ok_mono = time.monotonic()
                elif (time.monotonic() - last_ok_mono) > 600.0:
                    queue.stop.set()
                    return
        if finished.wait(1):
            return


def _find_packs_archive_dir(
    data,
    *,
    require_rc=True,
    require_mg=True,
    missing_mg_tasks=(),
    rc_mode="rc24",
    require_files=False,
):
    from scripts.assemble_packs import archive_dir_covers

    cands = []
    env_arch = os.environ.get("CAF_PACKS_ARCHIVE_DIR", "").strip()
    if env_arch:
        cands.append(Path(env_arch))
    ds_root = dataset_root(data)
    cands.extend(
        [
            data / "CAF-VLA-packs",
            data / "packs_v63",
            data / "benchmarks" / "packs_v63",
            data.parent / "CAF-VLA-packs",
            data.parent / "packs_v63",
            ds_root / "packs_v63",
            ds_root.parent / "packs_v63",
            ROOT / "DATA" / "CAF-VLA-packs",
        ]
    )
    partial_match = None
    seen = set()
    for cand in cands:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if not cand.is_dir():
            continue
        for sub in (cand, cand / "v63_hw_egl_256"):
            if archive_dir_covers(
                sub,
                missing_mg_tasks=missing_mg_tasks,
                need_rc=require_rc,
                rc_mode=rc_mode,
                require_mg=require_mg,
                require_files=require_files,
            ):
                return sub
            if (
                not require_rc
                and require_mg
                and partial_match is None
                and archive_dir_covers(
                    sub,
                    missing_mg_tasks=missing_mg_tasks,
                    need_rc=False,
                    rc_mode=rc_mode,
                    require_mg=True,
                    require_files=require_files,
                )
            ):
                partial_match = sub
    return None if (require_rc or not require_mg) else partial_match


def _all_packs_prematerialized(recipes, *, eval_deferred=False):
    reqs = (
        ("manifest.json", "fit_stats_singletask.json")
        if eval_deferred
        else (
            "manifest.json",
            "rgb.npy",
            "episode_offsets.npy",
            "fit_256.hdf5",
            "holdout_256.hdf5",
            "fit_stats_singletask.json",
            "csdw_weights_gamma0p37.npz",
        )
    )
    return all(all((r_pk.pack / req).is_file() for req in reqs) for r_pk in recipes.values())


def _training_pack_root(data):
    return data / "CAF-VLA" / "raw_datasets"


class _AssetStop:
    def __init__(self, queue):
        self.queue = queue
        self.abort = threading.Event()
        self.check_at = 0.0
        self.guard = threading.Lock()

    def is_set(self):
        if self.abort.is_set() or self.queue.stop.is_set():
            return True
        run = getattr(self.queue, "run_uuid", "")
        if run and time.monotonic() >= self.check_at and self.guard.acquire(blocking=False):
            try:
                self.check_at = time.monotonic() + 5.0
                if _check_cancel_state(self.queue.control, run, retries=1) == "cancelled" and self.queue.run_uuid == run:
                    self.abort.set()
            finally:
                self.guard.release()
        return self.abort.is_set() or self.queue.stop.is_set()

    def wait(self, seconds):
        return self.abort.wait(seconds) or self.is_set()


def _resume_prebuilt_inputs(root, local_fast):
    if not local_fast or os.environ.get("CAF_RESUME_INPUTS") != "1":
        return False
    path = root / "assets_provenance.json"
    if _control_stat(path) is None:
        return False
    return _read_control_json(path).get("prebuilt_inputs") is True


def _verify_local_training_assets(queue, data, contract_path, *, snapshot=None, fresh=False, resume_record=None):
    result = None
    stop = _AssetStop(queue)
    if fresh and os.environ.get("CAF_FAST_VERIFY", "1").strip() == "1":
        recorded = (resume_record or {}).get("models", {})
        check_small = any(m.get("small_file_sha256") for m in recorded.values())
        return verified_training_assets(
            data, prepare_links=False, stop=stop, snapshot=snapshot, prebuilt_inputs=True,
            verify_small_models=check_small,
        )

    def verify(_run):
        nonlocal result
        with job_fence():
            pass
        result = verified_training_assets(
            data, prepare_links=not fresh and os.environ.get("CAF_RESUME_INPUTS") != "1",
            stop=stop, snapshot=snapshot,
        )
        with job_fence():
            pass

    queue.run("assets", {"download": verify}, refresh=True, outputs=lambda _: [contract_path])
    if result is None:
        result = verified_training_assets(data, prepare_links=False, stop=stop, snapshot=snapshot)
    return result


def _join_with_asset_prefetch(queue, data, rank, total_nodes, *, prefetch, **kwargs):
    if not prefetch:
        return generation_barrier(queue, rank, total_nodes, **kwargs)
    from concurrent.futures import ThreadPoolExecutor

    stop = _AssetStop(queue)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(verified_training_assets, data, prepare_links=False, stop=stop)
        try:
            launch = generation_barrier(queue, rank, total_nodes, **kwargs)
        except BaseException:
            stop.abort.set()
            raise
        try:
            future.result()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if stop.is_set():
                raise InterruptedError("Asset verification cancelled") from exc
            print(f"[PERF] phase=asset_prefetch_retry reason={type(exc).__name__}", flush=True)
        return launch


def main(argv=None):
    os.environ.pop("_CAF_RELOCATED_RUN", None)
    args = parse_args(argv)
    fast_assets = args.offline_assets and os.environ.get("CAF_FAST_VERIFY", "1").strip() == "1"
    verification_options = {"fast_verify": True} if fast_assets else {}
    if args.results_hf_repo:
        os.environ["RESULTS_HF_REPO"] = args.results_hf_repo.strip()
    if args.results_prefix:
        os.environ["CAF_RESULTS_PREFIX"] = args.results_prefix.strip()
    data = args.data_dir.resolve()
    tag = ("smoke-" if args.smoke else "") + args.run_tag
    root = args.work_dir.resolve() / tag
    pack_training = args.train_only and not args.smoke
    raw = _training_pack_root(data) if pack_training else resolve_raw_dir(data, **verification_options)
    if args.smoke:
        recipes = {
            "Stack_D1": Recipe(root, raw, "Stack_D1", 2, "7d", 1, "Panda", True),
            "CloseDrawer": Recipe(root, raw, "CloseDrawer", 2, args.rc_action_mode or "12d", 1, "PandaOmron", True),
        }
        templates = list(recipes.values())
    else:
        recipes = {t: Recipe(root, raw, t, 6000, "7d", 2, "Panda") for t in MG12}
        rc = Recipe(
            root,
            raw,
            args.rc_mode,
            args.rc_steps,
            args.rc_action_mode or "12d",
            4 if args.gpus in (8, 16, 32) else 2,
            "PandaOmron",
            fast_steps=args.rc_fast_steps,
        )
        if not args.mg_only:
            recipes[rc.task] = rc
        templates = [recipes[MG12[0]], rc]
    fresh = os.environ.get("CAF_FRESH_INPUTS") == "1"
    local_fast = _local_fast_train(args)
    resume_prebuilt = not args.plan and _resume_prebuilt_inputs(root, local_fast)
    n = sum(preflight_cli(r, data) for r in templates) if args.plan or not (fresh or resume_prebuilt) else 0
    shared_inputs = (fresh or resume_prebuilt) and local_fast
    shared_helper = shared_inputs and not args.plan and detect_cluster()[0] != 0
    packs_prematerialized = bool(
        resume_prebuilt or shared_helper or (
            (args.train_only or args.eval_deferred)
            and _all_packs_prematerialized(recipes, eval_deferred=args.eval_deferred)
        )
    )
    offline_packs = bool(pack_training and args.offline_assets and packs_prematerialized and not args.track_c)
    if fresh and not offline_packs:
        raise ValueError("Fresh offline training requires complete input packs and offline training assets")
    asset_snapshot = {}
    missing_mg_tasks = [] if packs_prematerialized else [
        t_pk
        for t_pk, r_pk in recipes.items()
        if (not r_pk.rc) and (not _all_packs_prematerialized({t_pk: r_pk}, eval_deferred=False))
    ]
    need_mg_arch = bool(missing_mg_tasks)
    need_rc_arch = not packs_prematerialized and any(
        r_pk.rc and (not _all_packs_prematerialized({t_pk: r_pk}, eval_deferred=False))
        for t_pk, r_pk in recipes.items()
    )
    packs_archive_dir = (
        _find_packs_archive_dir(
            data,
            require_rc=need_rc_arch,
            require_mg=need_mg_arch,
            missing_mg_tasks=missing_mg_tasks,
            rc_mode=args.rc_mode,
            require_files=True,
        )
        if (args.train_only and (not args.smoke) and (not packs_prematerialized))
        else None
    )
    will_assemble_packs = packs_archive_dir is not None
    assets = ["--data-dir", data]
    if (not args.mg_only) and (not args.train_only):
        assets.extend(["--kitchen", ROOT / "third_party/robocasa/robocasa/models/assets"])
    if (packs_prematerialized or will_assemble_packs) and (
        args.train_only or (args.eval_deferred and (args.mg_only or (root / "base_replay.json").is_file() or args.offline_assets))
    ):
        assets.append("--skip-raw")
    if args.offline_assets:
        assets.append("--offline")
    assets.append("--include-sam3" if args.track_c else "--skip-rua")
    download = command("train", "scripts.download_assets", *assets)
    if n:
        check_cli(download)
    count = 4 if args.smoke else len(list(slow_schedule(recipes, args.rc_include_csdw)))
    print(f"Validated {n + 1} command templates. Slow jobs {count}" if n else f"Slow jobs {count}", flush=True)
    if args.plan:
        if args.smoke:
            print(f"Smoke on GPU 1, tasks {list(recipes)}, two updates with resume, smoke pool only")
        else:
            plan_cands = list(parse_candidates_spec(args.candidates, args.champion))
            try:
                import torch

                plan_local = torch.cuda.device_count() if torch.cuda.is_available() else min(args.gpus, 8)
            except Exception:
                plan_local = min(args.gpus, 8)
            if plan_local < 1 or plan_local > args.gpus:
                plan_local = min(args.gpus, 8)
            try:
                _, plan_rc_widths = _resolve_train_only_schedule(args, root, dict(recipes), plan_local)
                plan_rc_w = plan_rc_widths.get("motion", rc.width)
            except ValueError:
                plan_rc_w = rc.width
            print(f"GPUs {args.gpus}, MG12 width 2, kitchen width {plan_rc_w}, kitchen steps {rc.steps}, "
                  f"candidates {plan_cands}")
        return
    rank, queue = init_context(args, root, data)
    primary = rank == 0
    sync = HuggingFaceResultsSync(
        root,
        tag,
        enabled=(not args.local_only) and bool(_resolve_results_repo(args.results_hf_repo)),
        primary=primary,
        results_repo=args.results_hf_repo,
        remote_prefix=(args.results_prefix.strip() or f"runs/{tag}"),
        warn_only_space=bool(args.train_only and not args.smoke),
    )
    contract = fingerprint(args)
    contract_path = root / "contract.json"
    has_contract = _control_stat(contract_path) is not None
    if args.eval_deferred and not has_contract:
        raise FileNotFoundError(
            f"Deferred evaluation requires existing contract.json from --train-only at {contract_path}"
        )
    if has_contract:
        saved_c = _read_control_json(contract_path)
        strict_code = os.environ.get("STRICT_CODE_CONTRACT", "0").strip() == "1"
        check_keys = (
            "smoke",
            "rc_steps",
            "rc_fast_steps",
            "rc_mode",
            "rc_action_mode",
            "rc_include_csdw",
            "mg_only",
            "candidates",
            *(("code", "cuda") if strict_code else ()),
        )
        for ck in check_keys:
            if saved_c.get(ck) != contract.get(ck):
                msg = (
                    f"Deferred eval contract differs on {ck}. Choose a new run tag."
                    if args.eval_deferred
                    else f"Run contract differs on {ck}. Choose a new run tag."
                )
                raise ValueError(msg)
        contract = saved_c
        moved = str(data) != saved_c.get("data_dir")
        if moved and local_fast and os.environ.get("CAF_RESUME_INPUTS") == "1":
            if not matches_resume_data(saved_c, data) or not (root / "packs").is_dir():
                raise ValueError("Expected the original data directory or an explicitly relocated offline run with packs")
        if moved and resume_prebuilt and fast_assets:
            os.environ["_CAF_RELOCATED_RUN"] = str(root)
            queue.env["_CAF_RELOCATED_RUN"] = str(root)
            print("[RESUME] Reusing original completion records after storage migration", flush=True)
    base_contract_sha = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    queue.contract_sha = base_contract_sha
    control = queue.control
    finished = threading.Event()
    lock = control / ("primary.claim" if primary else f"helper_{rank}.claim")
    cur_launch_mode = "train_only" if args.train_only else ("eval_deferred" if args.eval_deferred else "full")
    startup_start = time.monotonic()

    def startup_phase(phase):
        print(f"[PERF] rank={rank} phase={phase} elapsed_s={time.monotonic() - startup_start:.2f}", flush=True)

    startup_phase("rank_claim")
    if _wait_for_stale_rank_lock(
        control, lock, primary=primary, rank=rank, contract_sha=base_contract_sha, launch_mode=cur_launch_mode
    ) == "done":
        return
    with claim(lock, on_lost=queue.stop.set, acquire_stop=queue.stop) as acquired:
        if not acquired:
            raise RuntimeError("This node rank is already running")
        queue.rank_lease = acquired
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, queue.request_interrupt)
        contract_path = root / "contract.json"
        if primary:
            has_contract = _control_stat(contract_path) is not None
            if has_contract and _read_control_json(contract_path) != contract:
                raise ValueError("Run contract differs. Choose a new run tag.")
            if not has_contract and not args.smoke:
                init_reserve = 20 if args.eval_deferred else (700 if packs_prematerialized else (1900 if args.gpus == 32 else 1450))
                _soft_require_space(
                    root,
                    init_reserve,
                    primary=True,
                    hard_floor_gib=20 if args.eval_deferred else 50,
                    warn_only=bool(args.train_only and not args.smoke),
                )
            write_json(contract_path, contract)
            queue.run_uuid = uuid.uuid4().hex
            cur_job = _current_job_id()
            launch_fast, launch_rc_widths = _resolve_train_only_schedule(
                args, root, dict(recipes), len(queue.ids), adopt_launch=False
            )
            launch_doc = dict(
                run_uuid=queue.run_uuid,
                contract_sha=queue.contract_sha,
                launch_mode=cur_launch_mode,
                fast_schedule=launch_fast,
                coschedule_csdw=launch_fast and os.environ.get("CAF_COSCHEDULE_CSDW") == "1",
                rc_job_widths={k: int(v) for k, v in launch_rc_widths.items()},
                selected_candidate=args.candidates,
                include_offline_calib=bool(args.include_offline_calib_ablation),
                eval_non_primary_pool=str(args.eval_non_primary_pool),
                job_id=cur_job,
                primary_inode=acquired.inode,
                primary_attempt=acquired.attempt_id,
                assets_verified=False,
            )
            write_json(control / "launch.json", launch_doc, lease=acquired)
        else:
            launch_doc = None
        from scripts.cluster import _job_stop_event, run_streaming, slot_env
        from concurrent.futures import ThreadPoolExecutor

        def probe(device):
            for suite in ("mg",) if args.mg_only else ("mg", "rc"):
                cmd = command(suite, "scripts.egl_preflight", "--suite", suite)
                log = root / "logs" / f"egl_{rank}_{device}_{suite}.log"
                token = _job_stop_event.set(queue.interrupt)
                try:
                    run_streaming(cmd, slot_env([device], device, queue.env), log, queue.stop)
                finally:
                    _job_stop_event.reset(token)
                write_json(log.with_suffix(".finished"), {"run_uuid": queue.run_uuid})

        recipes_ready = threading.Event()

        def prune():
            if recipes_ready.is_set():
                prune_finished(args, recipes, queue, sync, data=data)

        complete = False
        reporter = watcher = None
        unknown_grace_s = max(0.0, float(os.environ.get("CAF_CANCEL_UNKNOWN_GRACE_S", "30.0")))

        class _CancelStateUnknownError(OSError):
            pass

        def _check_cancel_with_grace(grace_s):
            st_c = _check_cancel_state(control, queue.run_uuid, stop_ev=queue.stop)
            if st_c == "unknown" and grace_s > 0.0:
                dl_c = time.monotonic() + grace_s
                while st_c == "unknown" and time.monotonic() < dl_c:
                    time.sleep(min(0.5, max(0.05, dl_c - time.monotonic())))
                    st_c = _check_cancel_state(control, queue.run_uuid, stop_ev=queue.stop, retries=2, delay=0.1)
            return st_c

        try:
            prov_path = root / "assets_provenance.json"
            prov_sha = ""
            total_nodes = args.gpus // len(queue.ids)
            if primary:
                startup_phase("assets")
                sync.preflight_verify()
                if sync.enabled:
                    reporter = threading.Thread(target=heartbeat, args=(queue, sync, finished, prune), daemon=True)
                    reporter.start()
                old_prov = _read_control_json(prov_path) if _control_stat(prov_path) is not None else None
                if (offline_packs and resume_prebuilt and old_prov and old_prov.get("prebuilt_inputs") is True
                        and os.environ.get("STRICT_MODEL_RECEIPT", "0").strip() != "1"):
                    prov = dict(old_prov)
                elif offline_packs:
                    prov = _verify_local_training_assets(
                        queue, data, contract_path, snapshot=asset_snapshot, fresh=shared_inputs,
                        resume_record=old_prov if resume_prebuilt else None,
                    )
                else:
                    queue.run("assets", {"download": lambda run: run(download)}, refresh=True,
                              outputs=lambda _: [contract_path])
                startup_phase("assets_ready")
                if will_assemble_packs and not _all_packs_prematerialized(recipes, eval_deferred=False):
                    asm_args = [
                        "--archive-root",
                        packs_archive_dir,
                        "--out-root",
                        root / "packs",
                        "--rc-mode",
                        args.rc_mode,
                        "--rc-action-mode",
                        args.rc_action_mode or "12d",
                    ]
                    if args.mg_only or (not need_rc_arch):
                        asm_args.append("--mg-only")
                    elif not need_mg_arch:
                        asm_args.append("--rc-only")
                    if missing_mg_tasks:
                        asm_args.extend(["--mg-tasks", ",".join(missing_mg_tasks)])
                    asm_cmd = command("train", "scripts.assemble_packs", *asm_args)
                    check_cli(asm_cmd)
                    queue.run(
                        "assemble_packs",
                        {"packs": lambda run: run(asm_cmd)},
                        refresh=True,
                        outputs=lambda _: [r_pk.pack / "manifest.json" for r_pk in recipes.values()],
                    )
                    packs_prematerialized = _all_packs_prematerialized(recipes, eval_deferred=False)
                raw = (_training_pack_root(data) if pack_training and packs_prematerialized
                       else resolve_raw_dir(data, **verification_options))
                allow_missing_rcpt = args.offline_assets and (os.environ.get("STRICT_MODEL_RECEIPT", "0").strip() != "1")
                startup_phase("primary_provenance")
                if not offline_packs:
                    prov = build_assets_provenance(
                        data,
                        raw,
                        skip_rua=not args.track_c,
                        strict=not args.smoke,
                        skip_raw=packs_prematerialized,
                        allow_missing_receipt=allow_missing_rcpt,
                        **verification_options,
                    )
                def _packs_prov_map():
                    out_pm = {}
                    for t_pk, r_pk in sorted(recipes.items()):
                        ent = {"manifest": sha256_file(r_pk.pack / "manifest.json")}
                        for k_f, fn_f in (("fit_stats", "fit_stats_singletask.json"), ("csdw", "csdw_weights_gamma0p37.npz")):
                            fp_f = r_pk.pack / fn_f
                            if fp_f.is_file():
                                ent[k_f] = sha256_file(fp_f)
                        out_pm[t_pk] = ent
                    return out_pm

                if prov.get("prebuilt_inputs") or (isinstance(old_prov, dict) and old_prov.get("prebuilt_inputs")):
                    prov["pack_ids"] = _prebuilt_pack_ids(recipes)
                if not resume_prebuilt and ((not prov.get("prebuilt_inputs") and packs_prematerialized) or (
                    isinstance(old_prov, dict) and "packs_manifest_sha256" in old_prov
                )):
                    prov["packs_manifest_sha256"] = _packs_prov_map()
                if old_prov is not None:
                    prov = _merge_and_check_provenance(old_prov, prov)
                write_json(prov_path, prov, lease=acquired)
                prov_sha = _contract_provenance_sha(prov)
            startup_phase("generation_barrier")
            startup_timeout = _startup_timeout()
            startup_deadline = time.monotonic() + startup_timeout if startup_timeout else None
            barrier_launch = _join_with_asset_prefetch(
                queue,
                data,
                rank,
                total_nodes,
                prefetch=offline_packs and not fast_assets and not primary,
                deadline=startup_deadline,
                rank_lease=acquired,
                assets_provenance_sha=prov_sha,
                launch_mode=cur_launch_mode,
                selected_candidate=args.candidates,
                include_offline_calib=bool(args.include_offline_calib_ablation),
                eval_non_primary_pool=str(args.eval_non_primary_pool),
            )
            verified_launch = launch_doc if primary else barrier_launch
            startup_phase("node_verification")
            if not packs_prematerialized and (args.train_only or args.eval_deferred):
                packs_prematerialized = _all_packs_prematerialized(recipes, eval_deferred=args.eval_deferred)
            raw = (_training_pack_root(data) if pack_training and packs_prematerialized
                   else resolve_raw_dir(data, **verification_options))
            recipes = {t: dataclasses.replace(r, raw=raw) for t, r in recipes.items()}
            if not primary and not args.mg_only and (not args.train_only):
                unpack_kitchen(raw, ROOT / "third_party/robocasa/robocasa/models/assets")

            def _read_dict_retry(p_in, label):
                last_e = None
                for attempt in range(6):
                    try:
                        doc = read_json(p_in)
                        if isinstance(doc, dict):
                            return doc
                        last_e = ValueError(f"{label} must be a JSON object")
                    except (OSError, ValueError, TypeError) as exc:
                        last_e = exc
                    if attempt < 5:
                        time.sleep(0.25)
                raise RuntimeError(f"Failed to read {label} at {p_in}: {last_e}") from last_e

            if _read_dict_retry(contract_path, "contract.json") != contract:
                raise ValueError("Cluster launch contract differs")
            saved_prov = _read_dict_retry(prov_path, "assets_provenance.json")
            queue.env.pop("CAF_RESUME_PREBUILT", None)
            if resume_prebuilt and saved_prov.get("prebuilt_inputs") is True:
                queue.env["CAF_RESUME_PREBUILT"] = "1"
            prov_sha = _contract_provenance_sha(saved_prov)
            if not primary:
                if shared_inputs:
                    if not saved_prov or not _retry_control_io(data.is_dir):
                        raise FileNotFoundError(f"Missing shared training inputs at {data}")
                else:
                    allow_missing_rcpt = args.offline_assets and (os.environ.get("STRICT_MODEL_RECEIPT", "0").strip() != "1")
                    if offline_packs:
                        local_prov = verified_training_assets(data, prepare_links=False, stop=_AssetStop(queue), snapshot=asset_snapshot)
                    else:
                        local_prov = build_assets_provenance(
                            data,
                            raw,
                            skip_rua=not args.track_c,
                            strict=not args.smoke,
                            skip_raw=packs_prematerialized,
                            allow_missing_receipt=allow_missing_rcpt,
                            **verification_options,
                        )
                    if saved_prov.get("prebuilt_inputs"):
                        local_prov["pack_ids"] = _prebuilt_pack_ids(recipes)
                    if packs_prematerialized or ("packs_manifest_sha256" in saved_prov):
                        loc_pm = {}
                        for t_pk, r_pk in sorted(recipes.items()):
                            ent = {"manifest": sha256_file(r_pk.pack / "manifest.json")}
                            for k_f, fn_f in (("fit_stats", "fit_stats_singletask.json"), ("csdw", "csdw_weights_gamma0p37.npz")):
                                fp_f = r_pk.pack / fn_f
                                if fp_f.is_file():
                                    ent[k_f] = sha256_file(fp_f)
                            loc_pm[t_pk] = ent
                        local_prov["packs_manifest_sha256"] = loc_pm
                    try:
                        merged_local = _merge_and_check_provenance(saved_prov, local_prov)
                    except ValueError as exc:
                        raise ValueError("Cluster asset provenance differs") from exc
                    if merged_local != saved_prov:
                        raise ValueError("Cluster asset provenance differs")
                write_json(
                    control / f"node_verified_{rank}.json",
                    {
                        "run_uuid": queue.run_uuid,
                        "assets_provenance_sha": prov_sha,
                        "helper_inode": acquired.inode,
                        "helper_attempt": acquired.attempt_id,
                    },
                    lease=acquired,
                )
                cluster_ver_p = control / f"cluster_verified_{queue.run_uuid}.json"
                cv_dl = startup_deadline or time.monotonic() + 3600
                cv_dead_since = None
                while True:
                    try:
                        if cluster_ver_p.is_file():
                            break
                    except OSError:
                        pass
                    cancel_hit = False
                    try:
                        cancel_hit = (control / f"cancel_{queue.run_uuid}.json").exists()
                    except OSError:
                        cancel_hit = False
                    if cancel_hit or queue.stop.is_set():
                        raise InterruptedError("Cluster aborted during asset provenance verification")
                    launch_p = control / "launch.json"
                    p_dead = False
                    try:
                        if not launch_p.is_file():
                            p_dead = True
                        else:
                            cur_l = read_json(launch_p)
                            p_dead = (not isinstance(cur_l, dict)) or cur_l.get("run_uuid") != queue.run_uuid or (
                                bool(cur_l.get("primary_inode")) and _primary_claim_is_dead(control, cur_l)
                            )
                    except (OSError, ValueError, TypeError):
                        p_dead = True
                    if p_dead:
                        if cv_dead_since is None:
                            cv_dead_since = time.monotonic()
                        elif time.monotonic() - cv_dead_since > 120.0:
                            raise RuntimeError("Primary lease disappeared during cluster asset verification")
                    else:
                        cv_dead_since = None
                    if time.monotonic() > cv_dl or queue.stop.wait(1):
                        raise TimeoutError("Waiting for cluster asset provenance confirmation")
                cv_doc = _read_dict_retry(cluster_ver_p, "cluster_verified")
                if cv_doc.get("run_uuid") != queue.run_uuid or cv_doc.get("assets_provenance_sha") != prov_sha:
                    raise ValueError("Cluster asset provenance confirmation mismatch")
                def _exists_retry(path_obj, retries=5):
                    for _ri in range(retries):
                        try:
                            return path_obj.exists()
                        except OSError:
                            if _ri + 1 < retries:
                                time.sleep(0.2)
                    return False

                if _exists_retry(control / f"cancel_{queue.run_uuid}.json") or queue.stop.is_set():
                    raise InterruptedError("Cluster aborted before starting work")
                launch_p = control / "launch.json"
                cur_l = _read_dict_retry(launch_p, "launch.json")
                p_dead_final = False
                if cur_l.get("run_uuid") != queue.run_uuid:
                    p_dead_final = True
                elif cur_l.get("primary_inode"):
                    p_dead_final = True
                    for _pi in range(5):
                        if not _primary_claim_is_dead(control, cur_l):
                            p_dead_final = False
                            break
                        if _pi < 4:
                            time.sleep(0.2)
                if p_dead_final:
                    raise RuntimeError("Primary lease disappeared before starting work")
            elif total_nodes > 1:
                verify_dl = startup_deadline or time.monotonic() + 3600
                verified_nodes = {}
                helper_dead_since = {}
                while len(verified_nodes) < total_nodes - 1:
                    cancel_hit = False
                    try:
                        cancel_hit = (control / f"cancel_{queue.run_uuid}.json").exists()
                    except OSError:
                        cancel_hit = False
                    if cancel_hit or queue.stop.is_set():
                        raise InterruptedError("Helper aborted during asset provenance verification")
                    for i in range(1, total_nodes):
                        hl = control / f"helper_{i}.claim"
                        try:
                            h_dead = (not hl.is_file()) or (time.time() - hl.stat().st_mtime > 600.0)
                        except OSError:
                            h_dead = True
                        if not h_dead and i in verified_nodes:
                            h_ino, h_att = verified_nodes[i]
                            try:
                                owns_h = _owns_inode(hl, h_ino, h_att)
                            except OSError:
                                owns_h = False
                            if not owns_h:
                                verified_nodes.pop(i, None)
                                h_dead = True
                        if h_dead:
                            helper_dead_since.setdefault(i, time.monotonic())
                            if time.monotonic() - helper_dead_since[i] > 120.0:
                                raise RuntimeError(f"Helper {i} lease disappeared during asset verification")
                        else:
                            helper_dead_since.pop(i, None)
                        if i in verified_nodes:
                            continue
                        nv = control / f"node_verified_{i}.json"
                        try:
                            nv_doc = read_json(nv) if nv.is_file() else None
                        except (OSError, ValueError, TypeError):
                            nv_doc = None
                        if isinstance(nv_doc, dict) and nv_doc.get("run_uuid") == queue.run_uuid:
                            if nv_doc.get("assets_provenance_sha") != prov_sha:
                                raise ValueError("Cluster asset provenance differs")
                            h_ino = nv_doc.get("helper_inode")
                            h_att = nv_doc.get("helper_attempt")
                            try:
                                owns_nv = bool(h_ino and h_att and _owns_inode(hl, h_ino, h_att))
                            except OSError:
                                owns_nv = False
                            if not owns_nv:
                                continue
                            verified_nodes[i] = (h_ino, h_att)
                    if len(verified_nodes) < total_nodes - 1 and (time.monotonic() > verify_dl or queue.stop.wait(1)):
                        raise TimeoutError("Waiting for helper asset verification")
                def _cancel_exists_safe():
                    for _ci in range(5):
                        try:
                            return (control / f"cancel_{queue.run_uuid}.json").exists()
                        except OSError:
                            if _ci < 4:
                                time.sleep(0.2)
                    return False

                if _cancel_exists_safe() or queue.stop.is_set():
                    raise InterruptedError("Helper aborted before releasing cluster asset verification")
                for i in range(1, total_nodes):
                    hl = control / f"helper_{i}.claim"
                    h_ino, h_att = verified_nodes[i]
                    hl_ok = False
                    for _hi in range(5):
                        try:
                            if hl.is_file() and (time.time() - hl.stat().st_mtime <= 600.0) and _owns_inode(hl, h_ino, h_att):
                                hl_ok = True
                                break
                        except OSError:
                            pass
                        if _hi < 4:
                            time.sleep(0.2)
                    if not hl_ok:
                        raise RuntimeError(f"Helper {i} lease changed or missing before releasing cluster asset verification")
                write_json(
                    control / f"cluster_verified_{queue.run_uuid}.json",
                    {"run_uuid": queue.run_uuid, "assets_provenance_sha": prov_sha},
                    lease=acquired,
                )
            queue.contract_sha = hashlib.sha256(f"{base_contract_sha}:{prov_sha}".encode()).hexdigest()
            startup_phase("cluster_verified")
            watcher = threading.Thread(
                target=watch_cancellation,
                args=(queue, finished),
                kwargs={"is_helper": not primary},
                daemon=True,
            )
            watcher.start()

            pre_cancel_st = _check_cancel_with_grace(min(unknown_grace_s, 15.0))
            if pre_cancel_st == "cancelled":
                raise InterruptedError("Cluster aborted before starting work")
            if pre_cancel_st == "unknown":
                raise _CancelStateUnknownError(errno.EIO, "Unable to verify cluster cancel state before starting work")
            if not args.train_only:
                with ThreadPoolExecutor(len(queue.ids)) as pool:
                    list(pool.map(probe, queue.ids))
            if offline_packs and not shared_inputs:
                check_training_asset_snapshot(asset_snapshot, stop=_AssetStop(queue))
            stage_models = _stage_slow_models(args, queue, local_fast)
            with (_local_slow_models(queue, saved_prov, tasks=recipes) if stage_models else contextlib.nullcontext()) as enter_fast:
                run_experiment(args, recipes, queue, sync, data, recipes_ready=recipes_ready,
                               verified_launch=verified_launch, enter_fast=enter_fast)
            post_cancel_st = _check_cancel_with_grace(unknown_grace_s)
            if post_cancel_st == "unknown":
                raise _CancelStateUnknownError(errno.EIO, "Unable to verify cluster cancel state after work")
            if post_cancel_st == "cancelled" or queue.stop.is_set():
                queue.cancel()
                raise InterruptedError("Cluster cancelled during execution")
            complete = True
        except BaseException as exc:
            if isinstance(exc, PermissionError):
                sync.fatal = exc
            if not isinstance(exc, (_CancelStateUnknownError, _BarrierStateUnknownError)):
                queue.cancel()
            raise
        finally:
            finished.set()
            for thread in (watcher, reporter):
                if thread:
                    thread.join()
            if primary:
                in_exception = sys.exc_info()[0] is not None
                delivery_ok = False

                def cancel_fn():
                    return _check_cancel_with_grace(unknown_grace_s) != "clear"

                final_ok = bool(complete and not in_exception and not cancel_fn() and sync.fatal is None)

                def _final_integrity():
                    if args.smoke or not recipes_ready.is_set():
                        return
                    def train_done(marker, digest=None, expected_paths=None):
                        if local_fast:
                            return _retry_control_io(lambda: verify_job_outputs(
                                marker, queue.contract_sha, raise_on_io=True, sizes_only=True, expected_paths=expected_paths,
                            ))
                        return verify_job_outputs(marker, queue.contract_sha, digest)

                    if local_fast:
                        manifest = _read_control_json(root / "train_only_manifest.json")
                        if manifest.get("phase") != "full_portfolio_train":
                            raise ArtifactMismatch("Missing full train-only manifest")
                        widths = manifest.get("rc_job_widths", {})
                    for t_s, k_s, s_s in slow_schedule(recipes, args.rc_include_csdw):
                        ck_s = recipes[t_s].ckpt(k_s, s_s)
                        tc_p = recipes[t_s].slow_dir(k_s, s_s) / "TRAINING_COMPLETE.json"
                        if not tc_p.is_file():
                            raise ArtifactMismatch(f"Slow TRAINING_COMPLETE missing before final delivery: {t_s}/{k_s}_{s_s}")
                        if local_fast:
                            recipe = recipes[t_s]
                            width = widths.get(k_s, recipe.width) if recipe.rc else recipe.width
                            stage = "slow_csdw" if k_s == "csdw" else "slow"
                            marker = control / f"{stage}_{width}" / f"{t_s}_{k_s}_{s_s}.done"
                            record = _read_control_json(tc_p)
                            if (
                                record.get("successful_steps") != recipe.steps or record.get("max_steps") != recipe.steps
                                or record.get("seed") != s_s or record.get("allow_tf32") is not False
                                or record.get("target_type") != ("motion" if k_s == "motion" else "cmd")
                                or record.get("use_csdw_weights") is not (k_s == "csdw")
                                or not train_done(marker, expected_paths=(tc_p, ck_s))
                            ):
                                raise ArtifactMismatch(f"Incomplete slow training: {t_s}/{k_s}_{s_s}")
                            continue
                        record = read_json(tc_p)
                        try:
                            ck_sha = slow_checkpoint_sha(ck_s, record)
                        except FileNotFoundError:
                            if not sync.enabled:
                                raise ArtifactMismatch(f"Required local slow checkpoint missing in offline mode: {t_s}/{k_s}_{s_s}")
                            ck_sha, _ = verify_archived_slow_receipt(
                                root,
                                ck_s,
                                repo_id=sync.repo_id,
                                remote_prefix=sync.remote_prefix,
                                check_remote_identity=True,
                            )
                        if record.get("final_ckpt_sha256") != ck_sha:
                            raise ArtifactMismatch(f"Slow TRAINING_COMPLETE mismatch before final delivery: {t_s}/{k_s}_{s_s}")
                    portfolio_fin = parse_candidates_spec(args.candidates, args.champion)
                    primary_fin = primary_candidate_for(portfolio_fin)
                    if args.train_only:
                        manifest_tr_p = root / "train_only_manifest.json"
                        if not manifest_tr_p.is_file():
                            raise ArtifactMismatch("train_only_manifest.json missing before train-only finish")
                        if args.include_offline_calib_ablation:
                            g_tr = collections.defaultdict(list)
                            for r_fin in recipes.values():
                                g_tr[r_fin.robot].append(r_fin)
                            for rob, grp in g_tr.items():
                                spo_m = control / "spindle_offline" / f"{rob}.done"
                                if not spo_m.is_file() or not train_done(
                                    spo_m, None if local_fast else _spindle_inputs_digest(root, grp, include_pack_stats=True)
                                ):
                                    raise ArtifactMismatch(f"Offline spindle artifact missing before train-only finish: {rob}")

                        def _fin_digest(paths, extra=()):
                            if local_fast:
                                return None
                            entries = [
                                *extra,
                                *((p.relative_to(root).as_posix(), _weight_sha_or_archived(p)) for p in sorted(set(paths))),
                            ]
                            return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()

                        for t_fin, r_fin in recipes.items():
                            if r_fin.rc:
                                primary_fin_fast = r_fin.out / "cand" / primary_fin / "fast_final.pt"
                                for stage_cands, st_label, key_digests in (
                                    (
                                        ("kitchen_train", "kitchen_cmd_train"),
                                        "kitchen_cmd_train",
                                        {
                                            "a2c2": _fin_digest([r_fin.ckpt("cmd", 42)]),
                                            "cmd_fresh": _fin_digest(
                                                [r_fin.ckpt("cmd", 42)],
                                                extra=[("candidate", str(primary_fin)), ("job", "cmd_fresh")],
                                            ),
                                            "cmd_stale_trained": _fin_digest(
                                                [r_fin.ckpt("cmd", 42)],
                                                extra=[("candidate", str(primary_fin)), ("job", "cmd_stale_trained")],
                                            ),
                                        },
                                    ),
                                    (
                                        ("kitchen_train", "kitchen_motion_42_train"),
                                        "kitchen_motion_42_train",
                                        {
                                            kp_k: _fin_digest(
                                                [r_fin.ckpt("motion", 42)],
                                                extra=[
                                                    ("candidate", kp_k.removeprefix("cand_") if kp_k.startswith("cand_") else str(primary_fin)),
                                                    ("job", kp_k),
                                                ],
                                            )
                                            for kp_k in _motion_train_keys(portfolio_fin)
                                        },
                                    ),
                                    (
                                        ("kitchen_post_train",),
                                        "kitchen_post_train",
                                        {
                                            kp_k: _fin_digest(
                                                [r_fin.ckpt("motion", 42), primary_fin_fast],
                                                extra=[("job", kp_k)],
                                            )
                                            for kp_k in ("motion_rpred", "diag_qfixed", "diag_parity")
                                        },
                                    ),
                                ):
                                    for kp_k, exp_in_sha in key_digests.items():
                                        ok_kp = any(
                                            (control / st_c / f"{kp_k}.done").is_file()
                                            and train_done(control / st_c / f"{kp_k}.done", exp_in_sha)
                                            for st_c in stage_cands
                                        )
                                        if not ok_kp:
                                            raise ArtifactMismatch(
                                                f"Kitchen train artifact missing before train-only finish: {st_label}/{kp_k}"
                                            )
                            else:
                                bt_m = control / "benchmark_train" / f"{t_fin}.done"
                                if not bt_m.is_file() or not train_done(
                                    bt_m, None if local_fast else _mg12_train_inputs_digest(root, r_fin, portfolio_fin)
                                ):
                                    raise ArtifactMismatch(f"Benchmark train artifact missing before train-only finish: {t_fin}")
                        return
                    groups_fin = collections.defaultdict(list)
                    for r_fin in recipes.values():
                        groups_fin[r_fin.robot].append(r_fin)
                    for rob, grp in groups_fin.items():
                        sp_m = control / "spindle" / f"{rob}.done"
                        if not sp_m.is_file() or not verify_job_outputs(sp_m, queue.contract_sha, _spindle_inputs_digest(root, grp)):
                            raise ArtifactMismatch(f"Spindle artifact missing or mismatched before final delivery: {rob}")
                        if args.include_offline_calib_ablation:
                            spo_m = control / "spindle_offline" / f"{rob}.done"
                            if not spo_m.is_file() or not verify_job_outputs(
                                spo_m, queue.contract_sha, _spindle_inputs_digest(root, grp, include_pack_stats=True)
                            ):
                                raise ArtifactMismatch(f"Offline spindle artifact missing or mismatched before final delivery: {rob}")
                    for t_fin, r_fin in recipes.items():
                        if r_fin.rc:
                            k_m = control / "kitchen" / f"{t_fin}.done"
                            if not k_m.is_file() or not verify_job_outputs(
                                k_m,
                                queue.contract_sha,
                                _kitchen_full_digest(
                                    root,
                                    r_fin,
                                    args.rc_include_csdw,
                                    track=args.track_c,
                                    portfolio=portfolio_fin,
                                    eval_non_primary_pool=args.eval_non_primary_pool,
                                ),
                            ):
                                raise ArtifactMismatch(f"Kitchen artifact missing or mismatched before final delivery: {t_fin}")
                            if args.track_c:
                                tr_m = control / "track" / f"{t_fin}.done"
                                if not tr_m.is_file() or not verify_job_outputs(
                                    tr_m, queue.contract_sha, _track_inputs_digest(data, r_fin)
                                ):
                                    raise ArtifactMismatch(f"Track C artifact missing or mismatched before final delivery: {t_fin}")
                        else:
                            b_m = control / "benchmark" / f"{t_fin}.done"
                            if not b_m.is_file() or not verify_job_outputs(
                                b_m,
                                queue.contract_sha,
                                _mg12_inputs_digest(
                                    root, r_fin, portfolio_fin, eval_non_primary_pool=args.eval_non_primary_pool
                                ),
                            ):
                                raise ArtifactMismatch(f"Benchmark artifact missing or mismatched before final delivery: {t_fin}")
                    if args.include_offline_calib_ablation:
                        for t_fin, r_fin in recipes.items():
                            ca_m = control / "calib_ablation" / f"{t_fin}.done"
                            if not ca_m.is_file() or not verify_job_outputs(
                                ca_m, queue.contract_sha, _calib_ablation_inputs_digest(root, r_fin)
                            ):
                                raise ArtifactMismatch(f"Offline calibration ablation artifact missing or mismatched before final delivery: {t_fin}")
                    sum_m = control / "summary" / "main.done"
                    if not sum_m.is_file() or not verify_job_outputs(
                        sum_m,
                        queue.contract_sha,
                        summary_digest(
                            root,
                            recipes,
                            portfolio_fin,
                            eval_non_primary_pool=args.eval_non_primary_pool,
                            include_offline_calib=bool(args.include_offline_calib_ablation),
                        ),
                    ):
                        raise ArtifactMismatch("Summary artifact missing or mismatched before final delivery")

                committed_complete = False
                done_err = None
                try:
                    receipt_complete = sync.finish(
                        final_ok,
                        cancel_check=cancel_fn,
                        pre_receipt_hook=prune if final_ok else None,
                        integrity_check=_final_integrity if final_ok else None,
                        **({"local_metadata_only": True} if local_fast else {}),
                        execution_mode="smoke" if args.smoke else ("train_only" if args.train_only else "full"),
                        lease=acquired,
                    )
                    committed_complete = bool(final_ok and receipt_complete and sync.fatal is None)
                    delivery_ok = True
                finally:
                    if queue.run_uuid:
                        try:
                            while True:
                                need_receipt_retract = False
                                with acquired.fence():
                                    final_done_ok = bool(
                                        committed_complete
                                        and delivery_ok
                                        and sync.fatal is None
                                        and (not queue.stop.is_set())
                                        and (not cancel_fn())
                                    )
                                    if committed_complete and (not final_done_ok):
                                        receipt_p = root / "DELIVERY_RECEIPT.json"
                                        if receipt_p.is_file():
                                            rep_cur = read_json(receipt_p)
                                            if isinstance(rep_cur, dict) and rep_cur.get("delivery_complete") is True:
                                                rep_cur.update(
                                                    complete=False,
                                                    slow_training_complete=False,
                                                    training_complete=False,
                                                    evaluation_complete=False,
                                                    benchmark_complete=False,
                                                    smoke_complete=False,
                                                    delivery_complete=False,
                                                    summary_sha256=None,
                                                )
                                                write_json(receipt_p, rep_cur, lease=acquired)
                                                need_receipt_retract = True
                                    if not final_done_ok:
                                        committed_complete = False
                                    pending_receipt = bool(sync.enabled and ("DELIVERY_RECEIPT.json" in sync.pending))
                                    if not ((need_receipt_retract and sync.enabled) or pending_receipt):
                                        write_json(
                                            control / f"done_{queue.run_uuid}.json",
                                            {"complete": final_done_ok, "finished": time.time()},
                                            lease=acquired,
                                        )
                                        break
                                sync.send(root / "DELIVERY_RECEIPT.json")
                                if "DELIVERY_RECEIPT.json" in sync.pending:
                                    raise RuntimeError(
                                        "Cancelled before final done; failed to deliver retracted DELIVERY_RECEIPT.json"
                                    )
                        except Exception as exc:
                            committed_complete = False
                            done_err = exc
                    if sync.fatal:
                        raise sync.fatal
                if done_err is not None and not in_exception:
                    raise done_err
                if not in_exception and not committed_complete:
                    raise InterruptedError("Cluster run did not commit complete")
            elif complete and queue.run_uuid:
                done_sig = control / f"done_{queue.run_uuid}.json"
                cancel_sig = control / f"cancel_{queue.run_uuid}.json"
                primary_claim = control / "primary.claim"
                launch_p = control / "launch.json"
                wait_dl = time.monotonic() + 7200
                primary_missing_since = None
                done_doc_final = None
                while not queue.stop.is_set() and time.monotonic() < wait_dl:
                    try:
                        if cancel_sig.is_file():
                            break
                    except OSError:
                        pass
                    ds_fin, d_doc_cand = _done_file_state(done_sig)
                    if ds_fin in ("complete", "incomplete"):
                        done_doc_final = d_doc_cand
                        break
                    primary_dead = False
                    try:
                        if not primary_claim.is_file():
                            primary_dead = True
                        elif time.time() - primary_claim.stat().st_mtime > 600.0:
                            primary_dead = True
                        elif launch_p.is_file():
                            cur_l = read_json(launch_p)
                            if (not isinstance(cur_l, dict)) or cur_l.get("run_uuid") != queue.run_uuid:
                                primary_dead = True
                            elif cur_l.get("primary_inode") and not _owns_inode(
                                primary_claim, cur_l.get("primary_inode"), cur_l.get("primary_attempt")
                            ):
                                primary_dead = True
                    except (OSError, ValueError, TypeError):
                        primary_dead = True
                    if primary_dead:
                        if primary_missing_since is None:
                            primary_missing_since = time.monotonic()
                        elif time.monotonic() - primary_missing_since > 120.0:
                            raise RuntimeError("Primary lease disappeared before finalization")
                    else:
                        primary_missing_since = None
                    queue.stop.wait(2)
                end_cancel_st = _check_cancel_with_grace(unknown_grace_s)
                if end_cancel_st == "cancelled":
                    raise InterruptedError("Primary cancelled before final exit")
                if end_cancel_st == "unknown":
                    raise _CancelStateUnknownError(errno.EIO, "Unable to verify cancel state before helper exit")
                if done_doc_final is None:
                    raise TimeoutError("Timed out waiting for primary finalization")
                if done_doc_final.get("complete") is not True:
                    raise RuntimeError("Primary exited incomplete before helper release")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(redact(str(exc))) from None
