from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from caf_vla.baselines import PassiveSE3Tracker, SPACEAdapter
from caf_vla.cache_builder import compute_file_sha256, load_slow_wrapper_from_ckpt
from caf_vla.ckpt_io import stage_ckpt_for_load
from caf_vla.data_pack import read_manifest, resolve_b1_by_task, resolve_stats_path
from caf_vla.eval_parallel import (
    EvalPolicySpec,
    _make_eval_env_from_manifest,
    run_single_episode_lockstep,
    validate_compensation_checkpoint,
    validate_euler_steps,
    verify_simulator,
)
from caf_vla.fast_compensator import FastCompensator, FastCompensatorConfig
from caf_vla.geometry import compute_left_action_delta_m, residual_scale_from_dict, resolve_stats_bundle
from caf_vla.precision import enforce_strict_fp32_no_tf32


DIAGNOSTICS = {
    "GT Cmd": "vla_cmd",
    "GT dm+B1": "vla_motion",
    "GT Pose+B1-Track": "vla_motion_track",
    "GT dm+SPACE": "space_style",
    "GT dm+CAF": "caf_vla",
}


class Reference:
    def __init__(self, group):
        self.xml = group.attrs["model_file"]
        if isinstance(self.xml, bytes):
            self.xml = self.xml.decode()
        self.initial = group["states"][0]
        self.cmd = group["actions"][:].astype(np.float32)
        self.pos = group["obs/robot0_eef_pos"][:]
        self.quat = group["obs/robot0_eef_quat"][:]
        self.motion = np.column_stack((compute_left_action_delta_m(self.pos, self.quat), self.cmd[:-1, 6]))
        self.use_cmd = False

    def reset(self, env):
        env.reset()
        xml = env.edit_model_xml(self.xml) if hasattr(env, "edit_model_xml") else self.xml
        env.reset_from_xml_string(xml)
        env.sim.reset()
        env.sim.set_state_from_flattened(self.initial)
        env.sim.forward()
        obs = env._get_observations(force_update=True)
        np.testing.assert_allclose(obs["robot0_eef_pos"], self.pos[0], atol=1e-4)
        return obs

    def plan(self, step, normalizer):
        rows = self.cmd if self.use_cmd else self.motion
        plan = rows[np.minimum(step + np.arange(16), len(rows) - 1)].copy()
        plan[:, :6] = normalizer.normalize(plan[:, :6])
        return plan


def load_models(args, manifest, sb, zero_context=False):
    slow_file = stage_ckpt_for_load(args.slow_ckpt)
    fast = torch.load(stage_ckpt_for_load(args.fast_ckpt), map_location="cpu", weights_only=False)
    pool = getattr(args, "pool", "dev")
    validate_compensation_checkpoint(fast, pool, "caf_vla", manifest)
    if (
        fast["slow_ckpt_sha256"] != compute_file_sha256(str(slow_file))
        or fast["manifest_sha256"] != manifest["manifest_sha256"]
    ):
        raise ValueError("Incompatible motion and compensation checkpoints")
    if (
        fast["normalizer_sha256"] != sb["normalizer_sha256"]
        or fast["global_step"] != fast["scheduler_total_steps"]
    ):
        raise ValueError("Expected final checkpoint with matching statistics")
    if fast["target_type"] != "motion" or fast["allow_tf32"] or fast["feedback_mode"] != "fresh":
        raise ValueError("Expected a fresh FP32 motion compensator")
    if fast["train_cfg"].get("seed") != 42 or not fast.get("model_state_dict"):
        raise ValueError("Diagnostics require the primary Final weights")
    if bool(fast["cfg"]["zero_vlm_ctx"]) != zero_context:
        raise ValueError("Compensator context mode mismatch")
    slow = load_slow_wrapper_from_ckpt(
        args.config_yaml,
        str(args.slow_ckpt),
        os.environ.get("STARVLA_ROOT", "third_party/starVLA"),
        expected_target_type="motion",
        expected_use_csdw_weights=False,
        forbid_smoke=True,
        expected_seed=42,
        expected_manifest_sha256=manifest["manifest_sha256"],
        expected_normalizer_sha256=sb["normalizer_sha256"],
        visual_tap=fast["visual_tap"],
        deepstack_idx_override=fast["deepstack_idx"],
    )
    validate_euler_steps(pool, slow.base.action_model.num_inference_timesteps)
    head = FastCompensator(FastCompensatorConfig(**fast["cfg"]))
    head.load_state_dict(fast["ema_state_dict"])
    return slow.eval(), head.float().cuda().eval(), residual_scale_from_dict(fast["residual_scale"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack_dir", type=Path, required=True)
    parser.add_argument("--config_yaml", required=True)
    parser.add_argument("--slow_ckpt", required=True)
    parser.add_argument("--fast_ckpt", required=True)
    parser.add_argument("--raw_h5", type=Path, required=True)
    parser.add_argument("--out_json", type=Path, required=True)
    args = parser.parse_args()
    enforce_strict_fp32_no_tf32()
    manifest = read_manifest(args.pack_dir)
    verify_simulator(manifest)
    (task,) = manifest["tasks"]
    if manifest["num_views"] != 2:
        raise ValueError("GT diagnostics require a MimicGen task")
    stats = json.loads(resolve_stats_path(args.pack_dir, "fit_stats_singletask.json").read_text())
    sb = resolve_stats_bundle(stats, expected_manifest_sha256=manifest["manifest_sha256"])
    b1 = resolve_b1_by_task(stats, manifest)[task]
    slow, fast, scale = load_models(args, manifest, sb)
    space, calibration = SPACEAdapter.fit_from_unloaded_calibration(
        lambda: _make_eval_env_from_manifest(manifest, task, offscreen=False),
        np.asarray(manifest["output_max"]),
    )
    report = {"task": task, "manifest_sha256": manifest["manifest_sha256"], "space": calibration}
    with h5py.File(args.raw_h5, "r") as source:
        data = source["data"]
        if json.loads(data.attrs["env_args"])["env_name"] != task:
            raise ValueError("Raw task does not match training pack")
        for split, ids in (("fit", range(100)), ("sealed", range(100, 120))):
            results = {}
            for idx in ids:
                key = f"demo_{idx}"
                bound_split = "fit" if split == "fit" else "holdout"
                if f"{task}__{key}" not in manifest[f"{bound_split}_episode_keys"]:
                    raise ValueError("Unexpected diagnostic partition")
                ref = Reference(data[key])
                results[key] = {}
                for label, kind in DIAGNOSTICS.items():
                    ref.use_cmd = kind == "vla_cmd"
                    steps = len(ref.cmd) if ref.use_cmd else len(ref.motion)
                    env = _make_eval_env_from_manifest(manifest, task, max_steps=steps)
                    try:
                        results[key][label] = run_single_episode_lockstep(
                            env,
                            task,
                            600000 + idx,
                            steps,
                            EvalPolicySpec(kind, force_slow_gripper=True),
                            slow,
                            None,
                            sb["u_norm" if ref.use_cmd else "dm_norm"],
                            None,
                            sb["dm_norm"],
                            b1=b1,
                            fast_model=fast if kind == "caf_vla" else None,
                            residual_scale=scale,
                            space_adapter=space if kind == "space_style" else None,
                            motion_tracker=PassiveSE3Tracker(b1) if kind == "vla_motion_track" else None,
                            state_encoder=sb["state_encoder"],
                            robot_name=manifest["robot_by_task"][task],
                            robot_names=tuple(sb["robot_names"]),
                            reference=ref,
                        )
                    finally:
                        env.close()
            report[split] = results
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
