from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from caf_vla import robocasa_adapter as rc
from caf_vla.data_pack import (
    MIMICGEN_CLEAN_INSTRUCTIONS,
    extract_11d_static_state,
    verify_disjoint_demo_splits,
)
from caf_vla.geometry import (
    UnclippedQuantileNormalizer,
    ZScoreNormalizer,
    compute_left_action_delta_m,
    compute_normalizer_sha256,
    compute_split_sha256,
    fit_b1_clean,
)


PILOT3_TASKS = ["Square_D2", "MugCleanup_D1", "Stack_D1"]
PHASEB6_TASKS = [
    "Square_D2",
    "MugCleanup_D1",
    "Threading_D2",
    "ThreePieceAssembly_D2",
    "NutAssembly_D0",
    "StackThree_D1",
]
MG12_TASKS = [
    "Stack_D1",
    "StackThree_D1",
    "Square_D2",
    "Threading_D2",
    "Coffee_D2",
    "ThreePieceAssembly_D2",
    "HammerCleanup_D1",
    "MugCleanup_D1",
    "Kitchen_D1",
    "PickPlace_D0",
    "NutAssembly_D0",
    "CoffeePreparation_D1",
]
TASK_TO_HDF5 = {
    "Square_D2": "square_d2.hdf5",
    "MugCleanup_D1": "mug_cleanup_d1.hdf5",
    "Threading_D2": "threading_d2.hdf5",
    "ThreePieceAssembly_D2": "three_piece_assembly_d2.hdf5",
    "NutAssembly_D0": "nut_assembly_d0.hdf5",
    "Coffee_D2": "coffee_d2.hdf5",
    "CoffeePreparation_D1": "coffee_preparation_d1.hdf5",
    "HammerCleanup_D1": "hammer_cleanup_d1.hdf5",
    "Kitchen_D1": "kitchen_d1.hdf5",
    "PickPlace_D0": "pick_place_d0.hdf5",
    "StackThree_D1": "stack_three_d1.hdf5",
    "Stack_D1": "stack_d1.hdf5",
}


MG_CAMERAS = ("agentview", "robot0_eye_in_hand")


def _controller_limits(env_args, kitchen):
    kwargs = env_args["env_kwargs"]
    if float(kwargs.get("control_freq", 20)) != 20:
        raise ValueError("Expected 20 Hz control")
    controller = kwargs["controller_configs"]
    if kitchen:
        parts = controller.get("body_parts", {})
        controller = parts.get("right", parts.get("arms", {}).get("right", controller))
        if controller.get("input_ref_frame", "base") != "base":
            raise ValueError("Expected arm commands in base frame")
    if (
        controller.get("type") != "OSC_POSE"
        or not controller.get("control_delta", True)
        or controller.get("input_type", "delta") != "delta"
    ):
        raise ValueError("Expected delta OSC_POSE")
    limits = np.asarray(controller["output_max"], dtype=np.float64)
    if limits.shape != (6,) or not np.isfinite(limits).all() or (limits <= 0).any():
        raise ValueError("Invalid controller scaling")
    return limits.tolist()


def _make_manifest(raw_dir, tasks, kitchen, action_dim):
    manifest = {
        "schema_version": "caf_rgb_1",
        "image_size": 256,
        "action_horizon": 16,
        "action_dim": action_dim,
        "tasks": list(tasks),
        "num_views": 3 if kitchen else 2,
        "n_fit_per_task": 50 if kitchen else 100,
        "n_holdout_per_task": 0 if kitchen else 20,
        "robot_by_task": {},
        "env_args_by_task": {},
        "num_valid_transitions_by_task": {},
    }
    paths = {}
    for split in ("fit", "holdout"):
        for field in ("keys", "lengths", "tasks", "langs"):
            manifest[f"{split}_episode_{field}"] = []
    for task in tasks:
        path = raw_dir / task / "demo.hdf5" if kitchen else raw_dir / TASK_TO_HDF5[task]
        paths[task] = path
        with h5py.File(path, "r") as handle:
            data = handle["data"]
            args = json.loads(data.attrs["env_args"])
            if args["env_name"] != task:
                raise ValueError(f"Wrong environment in {path}")
            manifest["env_args_by_task"][task] = args
            limits = _controller_limits(args, kitchen)
            if manifest.setdefault("output_max", limits) != limits:
                raise ValueError("Inconsistent controller limits across tasks")
            robot = args["env_kwargs"]["robots"]
            robot = robot[0] if isinstance(robot, list) else robot
            if kitchen and robot not in ("PandaOmron", "PandaMobile"):
                raise ValueError(f"Unexpected mobile robot {robot}")
            manifest["robot_by_task"][task] = "PandaOmron" if kitchen else robot
            train = rc.human_demo_keys(handle) if kitchen else [f"demo_{i}" for i in range(100)]
            sealed = [] if kitchen else [f"demo_{i}" for i in range(100, 120)]
            manifest["num_valid_transitions_by_task"][task] = sum(len(data[k]["actions"]) - 1 for k in train)
            for split, keys in [("fit", train), ("holdout", sealed)]:
                for key in keys:
                    group = data[key]
                    count = len(group["actions"])
                    if count < 3 or count != len(group["states"]):
                        raise ValueError(f"Invalid episode length: {task}/{key}")
                    lang = rc.read_language(group) if kitchen else MIMICGEN_CLEAN_INSTRUCTIONS[task]
                    manifest[f"{split}_episode_keys"].append(f"{task}__{key}")
                    manifest[f"{split}_episode_lengths"].append(count)
                    manifest[f"{split}_episode_tasks"].append(task)
                    manifest[f"{split}_episode_langs"].append(lang)
    verify_disjoint_demo_splits(manifest["fit_episode_keys"], manifest["holdout_episode_keys"])
    manifest["robot_names"] = sorted(set(manifest["robot_by_task"].values()))
    return manifest, paths


def _make_mg_env(handle):
    import mimicgen
    import robosuite

    args = json.loads(handle["data"].attrs["env_args"])
    kwargs = dict(args["env_kwargs"])
    kwargs.update(
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        camera_names=list(MG_CAMERAS),
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        render_gpu_device_id=-1,
    )
    return robosuite.make(args["env_name"], **kwargs)


def _verify_hardware_renderer(*, active_context=False):
    allow_sw = os.environ.get("CAF_ALLOW_SOFTWARE_EGL", "0") == "1"
    if not allow_sw:
        if os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1" or os.environ.get("EGL_PLATFORM") == "surfaceless":
            raise RuntimeError("Formal RGB pack rendering forbids software Mesa/EGL renderer")
        vendor_env = os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "").lower()
        if "mesa" in vendor_env and "nvidia" not in vendor_env:
            raise RuntimeError("Formal RGB pack rendering forbids software Mesa EGL vendor")
    if not active_context:
        return (not allow_sw, "env_precheck")
    try:
        from OpenGL import GL

        raw_renderer = GL.glGetString(GL.GL_RENDERER)
        raw_vendor = GL.glGetString(GL.GL_VENDOR)
    except Exception as exc:
        if allow_sw:
            return (False, f"unverified:{type(exc).__name__}")
        raise RuntimeError(f"Hardware EGL renderer verification failed: {exc}") from exc
    if not raw_renderer:
        if allow_sw:
            return (False, "unknown")
        raise RuntimeError("Hardware EGL renderer verification returned empty GL_RENDERER")
    renderer = raw_renderer.decode("utf-8", errors="ignore") if isinstance(raw_renderer, (bytes, bytearray)) else str(raw_renderer)
    vendor = raw_vendor.decode("utf-8", errors="ignore") if isinstance(raw_vendor, (bytes, bytearray)) else str(raw_vendor or "")
    low = f"{vendor} {renderer}".lower()
    if any(tok in low for tok in ("llvmpipe", "softpipe", "swrast", "mesa")):
        if allow_sw:
            return (False, renderer)
        raise RuntimeError(f"Formal RGB pack rendering forbids software renderer: {vendor} / {renderer}")
    return (True, renderer)


def _mg_episode(env, group, rgb):
    if rgb is not None:
        xml = group.attrs["model_file"]
        if isinstance(xml, bytes):
            xml = xml.decode("utf-8")
        env.reset()
        env.reset_from_xml_string(env.edit_model_xml(xml) if hasattr(env, "edit_model_xml") else xml)
        env.sim.reset()
        for index, state in enumerate(group["states"][:-1]):
            env.sim.set_state_from_flattened(state)
            env.sim.forward()
            if hasattr(env, "_post_process"):
                env._post_process()
            for view, name in enumerate(MG_CAMERAS):
                rgb[index, view] = env.sim.render(width=256, height=256, camera_name=name)[::-1]
    return tuple(group["obs"][f"robot0_{field}"][:] for field in ("eef_pos", "eef_quat", "gripper_qpos"))


def _render_job(job):
    path, key, kitchen, map_path, start, stop, gpu = job
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from scripts.cluster import configure_egl_env, resolve_gpu_indices

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if visible[0]:
        if gpu >= len(visible):
            raise ValueError("EGL index exceeds visible devices")
        if any(device.strip().startswith("GPU-") for device in visible):
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        visible = resolve_gpu_indices([device.strip() for device in visible])
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(visible)
        target_id = visible[gpu]
    else:
        target_id = str(gpu)
    configure_egl_env(target_id, os.environ, install_hook=True)
    rgb = None if map_path is None else np.load(map_path, mmap_mode="r+", allow_pickle=False)[start:stop]
    with h5py.File(path, "r") as handle:
        group = handle["data"][key.split("__", 1)[1]]
        actions = group["actions"][:].astype(np.float32)
        if actions.shape != (stop - start + 1, 12 if kitchen else 7):
            raise ValueError(f"Unexpected actions at {key}")
        env = None
        hw_verified = None
        gl_renderer = None
        try:
            if rgb is not None:
                _verify_hardware_renderer(active_context=False)
            if kitchen:
                env = rc.replay_env(handle, 42, rgb is not None)
                pos, quat, grip = rc.render_episode(env, group, rgb)
            else:
                if rgb is not None:
                    env = _make_mg_env(handle)
                pos, quat, grip = _mg_episode(env, group, rgb)
            if rgb is not None:
                hw_verified, gl_renderer = _verify_hardware_renderer(active_context=True)
        finally:
            if env is not None:
                env.close()
        if not all(len(x) == len(actions) and np.isfinite(x).all() for x in (actions, pos, quat, grip)):
            raise ValueError(f"Invalid trajectory at {key}")
        motion = compute_left_action_delta_m(pos, quat)
        episode = {
            "actions_cmd_7d": actions[:-1, :7],
            "actions_motion_7d": np.column_stack((motion, actions[:-1, 6])),
            "state_11d": np.stack([extract_11d_static_state(p, q, g) for p, q, g in zip(pos, quat, grip)])[
                :-1
            ],
            "eef_pos": pos[:-1],
            "eef_quat": quat[:-1],
        }
        if kitchen:
            episode["base_action"] = actions[:-1, 7:]
        return key, episode, (hw_verified, gl_renderer)


def _previous(dm, arm_active=None):
    prev = np.vstack((np.zeros((1, 6), dtype=dm.dtype), dm[:-1]))
    if arm_active is not None and len(prev) > 1:
        prev[1:][~arm_active[:-1]] = 0.0
    return prev


def trajectory_sha256(directory, manifest):
    digest = hashlib.sha256()
    with h5py.File(Path(directory) / "fit_256.hdf5", "r") as data:
        for key in manifest["fit_episode_keys"]:
            digest.update(key.encode("utf-8"))
            group = data["episodes"][key]
            fields = ["eef_pos", "eef_quat", "actions_cmd_7d"]
            if "state_11d" in group:
                fields.append("state_11d")
            if "base_action" in group:
                fields.append("base_action")
            for name in fields:
                array = np.ascontiguousarray(group[name][:])
                digest.update(name.encode("ascii"))
                digest.update(str(array.shape).encode("ascii"))
                digest.update(array.dtype.str.encode("ascii"))
                digest.update(array.tobytes())
    return digest.hexdigest()


def bind_fit_trajectories(directory, manifest):
    manifest.pop("manifest_sha256", None)
    manifest["trajectory_sha256"] = trajectory_sha256(directory, manifest)
    manifest["manifest_sha256"] = compute_split_sha256(manifest)


def verified_trajectory_sha256(directory, manifest):
    actual = trajectory_sha256(directory, manifest)
    if manifest.get("trajectory_sha256") != actual:
        raise ValueError("CSDW trajectory SHA mismatch")
    return actual


def fit_pack_statistics(directory, manifest):
    robot_map = manifest["robot_by_task"]
    episodes = manifest["fit_episode_keys"]
    tasks = manifest["fit_episode_tasks"]
    robots = manifest["robot_names"]
    is_12d = int(manifest.get("action_dim", 7)) == 12
    with h5py.File(directory / "fit_256.hdf5", "r") as data:
        groups = [data["episodes"][key] for key in episodes]
        motions = [g["actions_motion_7d"][:, :6] for g in groups]
        arm_flags = []
        for ek, g, m in zip(episodes, groups, motions):
            if is_12d:
                if "base_action" not in g:
                    raise ValueError(f"12D episode {ek} missing required base_action dataset")
                ba = g["base_action"][:]
                if ba.shape != (len(m), 5) or (not np.isfinite(ba).all()):
                    raise ValueError(f"12D episode {ek} has invalid base_action shape/values: {ba.shape}")
                arm_flags.append(ba[:, 4] <= 0.0)
            else:
                arm_flags.append(np.ones(len(m), dtype=bool))
        commands = np.concatenate([g["actions_cmd_7d"][:, :6] for g in groups])
        states = np.concatenate([g["state_11d"][:] for g in groups])
    dm = np.concatenate(motions)
    arm_active = np.concatenate(arm_flags)
    previous = np.concatenate([_previous(x, af) for x, af in zip(motions, arm_flags)])
    ids = np.repeat(np.arange(len(episodes)), [len(x) for x in motions])
    b1, em, diagnostics, grip = {}, {}, {}, {}
    for robot in robots:
        mask = np.array([robot_map[t] == robot for t in tasks])[ids]
        arm_mask = mask & arm_active
        if not np.any(arm_mask):
            raise ValueError(f"No arm-active frames for {robot}")
        nominal, mixture, _, diag = fit_b1_clean(
            dm[arm_mask], previous[arm_mask], commands[arm_mask], ids[arm_mask], manifest["manifest_sha256"]
        )
        b1[robot], em[robot] = nominal, mixture
        diag["b1_arm_active_only"] = bool(is_12d)
        diag["norm_arm_active_only"] = bool(is_12d)
        diag["arm_active_frac"] = float(np.mean(arm_active[mask]))
        diagnostics[robot] = diag
        grip[robot] = UnclippedQuantileNormalizer.fit(states[mask, 9:11]).to_dict()
    cmd_fit = commands[arm_active] if is_12d else commands
    dm_fit = dm[arm_active] if is_12d else dm
    stats = {
        "schema_version": 63,
        "manifest_sha256": manifest["manifest_sha256"],
        "state_dim": 11,
        "robot_names": robots,
        "include_robot_id": False,
        "rot6d_raw": True,
        "b1": b1[robots[0]].to_dict(),
        "b1_by_robot": {r: m.to_dict() for r, m in b1.items()},
        "b1_diagnostics": diagnostics,
        "offline_em_b2": em[robots[0]].to_dict(),
        "offline_em_b2_by_robot": {r: m.to_dict() for r, m in em.items()},
        "u6_norm": UnclippedQuantileNormalizer.fit(cmd_fit).to_dict(),
        "dm6_norm": UnclippedQuantileNormalizer.fit(dm_fit).to_dict(),
        "eef_pos_norm": UnclippedQuantileNormalizer.fit(states[:, :3]).to_dict(),
        "grip_norm_by_robot": grip,
        "output_max": manifest["output_max"],
        "u6_zscore": ZScoreNormalizer.fit(cmd_fit).to_dict(),
        "dm6_zscore": ZScoreNormalizer.fit(dm_fit).to_dict(),
        "state11_zscore": ZScoreNormalizer.fit(states).to_dict(),
        "grip2_zscore": ZScoreNormalizer.fit(states[:, 9:11]).to_dict(),
    }
    stats["normalizer_sha256"] = compute_normalizer_sha256(stats)
    for split in ("fit", "holdout"):
        with h5py.File(directory / f"{split}_256.hdf5", "r+") as data:
            for key, task in zip(manifest[f"{split}_episode_keys"], manifest[f"{split}_episode_tasks"]):
                group = data["episodes"][key]
                x = group["actions_motion_7d"][:, :6]
                u = group["actions_cmd_7d"][:, :6]
                if is_12d:
                    if "base_action" not in group:
                        raise ValueError(f"12D {split} episode {key} missing required base_action dataset")
                    ba = group["base_action"][:]
                    if ba.shape != (len(x), 5) or (not np.isfinite(ba).all()):
                        raise ValueError(f"12D {split} episode {key} has invalid base_action shape/values: {ba.shape}")
                    af = ba[:, 4] <= 0.0
                else:
                    af = None
                z = em[robot_map[task]].posterior_offline_gt(x, _previous(x, af), u)
                if af is not None:
                    z = np.where(af, z, 0.0).astype(z.dtype)
                group.create_dataset("z_star", data=z)
    (directory / "fit_stats_singletask.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return stats


def score_pack(directory):
    from caf_vla.baselines import compute_csdw_weights_for_episodes, save_csdw_weights

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    sha = manifest.pop("manifest_sha256")
    if compute_split_sha256(manifest) != sha:
        raise ValueError("Pack manifest digest mismatch")
    digest = verified_trajectory_sha256(directory, manifest)
    kitchen = int(manifest.get("num_views", 2)) == 3
    with h5py.File(directory / "fit_256.hdf5", "r") as data:
        episodes = []
        for key in manifest["fit_episode_keys"]:
            group = data["episodes"][key]
            row = {
                "eef_pos": group["eef_pos"][:],
                "eef_quat": group["eef_quat"][:],
                "actions": group["actions_cmd_7d"][:],
            }
            if kitchen:
                if "base_action" not in group:
                    raise ValueError(f"Missing base_action in kitchen episode {key}")
                base_act = group["base_action"][:]
                if base_act.ndim != 2 or base_act.shape != (len(row["eef_pos"]), 5) or not np.isfinite(base_act).all():
                    raise ValueError(f"Invalid base_action in kitchen episode {key}")
                row["control_mode"] = base_act[:, 4]
            episodes.append(row)
    weights, meta = compute_csdw_weights_for_episodes(
        episodes,
        output_max=np.asarray(manifest["output_max"]),
        gamma=0.37,
        fps=20.0,
        action_horizon=16,
        action_stride=1,
        require_official=True,
        zero_rot_hold=not kitchen,
    )
    meta.update(manifest_sha256=sha, trajectory_sha256=digest, tasks=manifest["tasks"])
    save_csdw_weights(
        directory / "csdw_weights_gamma0p37.npz", weights, meta, trajectory_sha256=digest
    )


def build_pack(
    raw_dir,
    out_dir,
    tasks,
    *,
    kitchen=False,
    action_dim=7,
    workers=1,
    num_egl_gpus=1,
    render_rgb=True,
    defer_csdw=True,
):
    if not tasks or len(set(tasks)) != len(tasks) or workers < 1 or num_egl_gpus < 1:
        raise ValueError("Invalid pack request")
    if action_dim not in ((7, 12) if kitchen else (7,)):
        raise ValueError("Unsupported action dimension")
    dest = Path(out_dir)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    manifest, paths = _make_manifest(Path(raw_dir), tasks, kitchen, action_dim)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".pack-") as tmp:
        directory = Path(tmp) / dest.name
        directory.mkdir()
        lengths = manifest["fit_episode_lengths"] + manifest["holdout_episode_lengths"]
        offsets = np.cumsum([0] + [length - 1 for length in lengths])
        np.save(directory / "episode_offsets.npy", offsets)
        map_path = None
        if render_rgb:
            map_path = directory / "rgb.npy"
            rgb = np.lib.format.open_memmap(
                map_path,
                mode="w+",
                dtype=np.uint8,
                shape=(int(offsets[-1]), manifest["num_views"], 256, 256, 3),
            )
            rgb.flush()
            del rgb
        index = 0
        render_checks = []
        with mp.get_context("spawn").Pool(workers) as pool:
            for split in ("fit", "holdout"):
                jobs = []
                for key, task in zip(manifest[f"{split}_episode_keys"], manifest[f"{split}_episode_tasks"]):
                    jobs.append(
                        (
                            paths[task],
                            key,
                            kitchen,
                            map_path,
                            offsets[index],
                            offsets[index + 1],
                            index % num_egl_gpus,
                        )
                    )
                    index += 1
                with h5py.File(directory / f"{split}_256.hdf5", "w") as output:
                    episodes = output.create_group("episodes")
                    for key, arrays, rinfo in pool.imap_unordered(_render_job, jobs):
                        if rinfo[0] is not None:
                            render_checks.append(rinfo)
                        group = episodes.create_group(key)
                        for name, array in arrays.items():
                            group.create_dataset(name, data=array)
        if render_rgb and render_checks:
            manifest["hardware_egl_verified"] = all(bool(x[0]) for x in render_checks)
            manifest["gl_renderers"] = sorted({str(x[1]) for x in render_checks if x[1]})
        for filename in ("rgb.npy", "episode_offsets.npy"):
            path = directory / filename
            if path.is_file():
                path.chmod(0o444)
        bind_fit_trajectories(directory, manifest)
        stats = fit_pack_statistics(directory, manifest)
        if not defer_csdw:
            score_pack(directory)
        from scripts.cluster import job_fence

        with job_fence():
            os.rename(directory, dest)
    return {
        "tasks": list(tasks),
        "manifest_sha256": manifest["manifest_sha256"],
        "normalizer_sha256": stats["normalizer_sha256"],
        "fit_frames": sum(manifest["num_valid_transitions_by_task"].values()),
    }
