from __future__ import annotations
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from caf_vla.baselines import SPACEAdapter
from caf_vla.data_pack import resolve_robot_by_task
from caf_vla.eval_parallel import _make_eval_env_from_manifest


def main() -> None:
    from caf_vla.precision import enforce_strict_fp32_no_tf32

    enforce_strict_fp32_no_tf32()
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--pack_dir", required=True)
    p.add_argument("--kp_scale", type=float, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_json", required=True)
    args = p.parse_args()
    pack_dir = Path(args.pack_dir)
    man = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    if int(man["num_views"]) == 3:
        raise ValueError("RoboCasa perturbation calibration is unavailable")
    if mj.__version__ != "2.3.2":
        raise RuntimeError(f"Expected mujoco==2.3.2, got {mj.__version__}")
    omax = np.asarray(man["output_max"], dtype=np.float64)
    robot = resolve_robot_by_task(man).get(args.task, "Panda")
    perturb = {"kp_scale": float(args.kp_scale)}
    probe_env = _make_eval_env_from_manifest(
        man, args.task, image_size=256, offscreen=False, env_perturb=perturb
    )
    try:
        probe_env.reset()
        actual_kp = [
            round(float(x), 4) for x in np.asarray(probe_env.robots[0].controller.kp, dtype=np.float64)
        ]
        actual_kd = [
            round(float(x), 4) for x in np.asarray(probe_env.robots[0].controller.kd, dtype=np.float64)
        ]
    finally:
        probe_env.close()
    _, meta = SPACEAdapter.fit_from_unloaded_calibration(
        env_factory=lambda: _make_eval_env_from_manifest(
            man, args.task, image_size=256, offscreen=False, env_perturb=perturb
        ),
        output_max=omax,
        num_trajs=10,
        steps_per_traj=50,
        persist_steps=10,
        mu=0.2,
        seed=int(args.seed),
        use_nlms=False,
    )
    assert (
        int(meta["ols_rank"]) == 7
    ), f"Rank-deficient unloaded recalib for {args.task} kp={args.kp_scale}: rank={meta['ols_rank']}"
    meta["robot"] = robot
    meta["calib_task"] = args.task
    meta["kp_scale"] = float(args.kp_scale)
    meta["actual_kp"] = actual_kp
    meta["actual_kd"] = actual_kd
    meta["manifest_sha256"] = man["manifest_sha256"]
    meta["mujoco_version"] = str(mj.__version__)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[stress_recalib] {args.task} kp={args.kp_scale} rank={meta['ols_rank']} cond={meta['ols_cond']} kp_actual={actual_kp[:2]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
