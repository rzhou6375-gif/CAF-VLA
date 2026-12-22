from __future__ import annotations

import json
import re
from pathlib import Path

import h5py
import numpy as np

from caf_vla.geometry import mat_to_quat_xyzw_np, transform_world_eef_to_base_local


RC_HORIZONS = {
    "PnPCounterToCab": 500,
    "PnPCabToCounter": 500,
    "PnPCounterToSink": 700,
    "PnPSinkToCounter": 500,
    "PnPCounterToMicrowave": 600,
    "PnPMicrowaveToCounter": 500,
    "PnPCounterToStove": 500,
    "PnPStoveToCounter": 500,
    "OpenSingleDoor": 500,
    "CloseSingleDoor": 500,
    "OpenDoubleDoor": 1000,
    "CloseDoubleDoor": 700,
    "OpenDrawer": 500,
    "CloseDrawer": 500,
    "TurnOnSinkFaucet": 500,
    "TurnOffSinkFaucet": 500,
    "TurnSinkSpout": 500,
    "TurnOnStove": 500,
    "TurnOffStove": 500,
    "CoffeeSetupMug": 600,
    "CoffeeServeMug": 600,
    "CoffeePressButton": 300,
    "TurnOnMicrowave": 500,
    "TurnOffMicrowave": 500,
}
RC24_TASKS = tuple(RC_HORIZONS)
RC10_TASKS = (
    "PnPCounterToCab",
    "PnPCounterToSink",
    "PnPCounterToMicrowave",
    "PnPCounterToStove",
    "OpenSingleDoor",
    "CloseDrawer",
    "TurnOnSinkFaucet",
    "TurnOnStove",
    "CoffeeSetupMug",
    "TurnOnMicrowave",
)
RC_CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
TEST_LAYOUTS = ((1, 1), (2, 2), (4, 4), (6, 9), (7, 10))
CALIBRATION_LAYOUTS = ((0, 0), (3, 3), (5, 5), (9, 7), (0, 8))
TASK_EXCLUDE_LAYOUTS = {
    "PnPCounterToMicrowave": (8,),
    "PnPMicrowaveToCounter": (8,),
    "TurnOnMicrowave": (8,),
    "TurnOffMicrowave": (8,),
}
FIXED_BASE = (0, 0, 0, 0, -1)


def tasks_for_mode(mode):
    return {"rc24": RC24_TASKS, "rc10": RC10_TASKS}[mode]


def human_demo_keys(handle):
    def decode(key):
        return key.decode("utf-8") if isinstance(key, bytes) else str(key)

    keys = [decode(key) for key in handle["mask/50_demos"][:]]
    if len(keys) != 50 or len(set(keys)) != 50 or not set(keys) <= set(handle["data"]):
        raise ValueError("Expected 50 unique training episodes in mask/50_demos")
    if "mask/valid" in handle and set(keys).intersection(map(decode, handle["mask/valid"][:])):
        raise ValueError("Validation episode in training mask")
    if any(re.fullmatch(r"demo_[0-9]+", key) is None for key in keys):
        raise ValueError("Expected demo_<integer> episode keys")
    return sorted(keys, key=lambda key: int(key[5:]))


def _language(meta):
    lang = meta.get("lang")
    if not isinstance(lang, str) or not lang.strip():
        raise ValueError("Missing episode instruction")
    return lang.strip()


def episode_language(env):
    return _language(env.get_ep_meta())


def read_language(group):
    return _language(json.loads(group.attrs["ep_meta"]))


def adapt_action(action, mode="7d", residual=None):
    cmd = np.asarray(action)
    if mode not in ("7d", "12d") or cmd.shape[-1:] != (int(mode[:-1]),) or not np.isfinite(cmd).all():
        raise ValueError("Expected finite actions with the selected action width")
    cmd = cmd.astype(np.result_type(cmd.dtype, np.float32), copy=True)
    if mode == "7d":
        fixed = np.broadcast_to(np.asarray(FIXED_BASE, dtype=cmd.dtype), cmd.shape[:-1] + (5,))
        cmd = np.concatenate((cmd, fixed), axis=-1)
    if residual is not None:
        residual = np.asarray(residual)
        if residual.shape != cmd.shape[:-1] + (6,) or not np.isfinite(residual).all():
            raise ValueError("Only six arm residuals are allowed")
        if mode == "12d":
            residual = residual * (cmd[..., 11:12] <= 0)
        cmd[..., :6] = np.clip(cmd[..., :6] + residual, -1, 1)
    return cmd


def osc_base_pose(env, *, certified_link0_fallback=False):
    sim = env.sim
    model = getattr(sim, "model", None)
    data = sim.data
    prefix = "robot0_"
    part_name = "right"
    robots = getattr(env, "robots", None)
    if robots:
        cc = getattr(robots[0], "composite_controller", None)
        if cc is not None and "right" in getattr(cc, "part_controllers", {}):
            osc = cc.part_controllers["right"]
            if getattr(osc, "input_ref_frame", "base") != "base":
                raise ValueError("Unexpected OSC reference frame")
            prefix = getattr(osc, "naming_prefix", prefix)
            part_name = getattr(osc, "part_name", part_name)
    site = f"{prefix}{part_name}_center"
    site_names = tuple(getattr(model, "site_names", ()) or ()) if model is not None else ()
    if site in site_names:
        sid = model.site_name2id(site)
        pos = np.asarray(data.site_xpos[sid], dtype=np.float64).copy()
        rot = np.asarray(data.site_xmat[sid], dtype=np.float64).reshape(3, 3).copy()
        return pos, mat_to_quat_xyzw_np(rot), site
    link = f"{prefix}link0"
    body_names = tuple(getattr(model, "body_names", ()) or ()) if model is not None else ()
    if (certified_link0_fallback or not site_names) and link in body_names:
        pos = np.asarray(data.get_body_xpos(link), dtype=np.float64).copy()
        if hasattr(data, "get_body_xmat"):
            rot = np.asarray(data.get_body_xmat(link), dtype=np.float64).reshape(3, 3).copy()
            quat = mat_to_quat_xyzw_np(rot)
        else:
            quat = np.asarray(data.get_body_xquat(link), dtype=np.float64)[[1, 2, 3, 0]]
        return pos, quat, link
    raise ValueError(f"Unverified OSC origin: {site}")


def mobile_chassis_body(env):
    model = getattr(env.sim, "model", None)
    if model is None:
        raise ValueError("Missing MuJoCo model for mobile chassis lookup")
    joint_names = tuple(getattr(model, "joint_names", ()) or ())
    suffixes = ("joint_mobile_forward", "joint_mobile_side", "joint_mobile_yaw")
    matched = []
    for suffix in suffixes:
        hits = [name for name in joint_names if name and (name == suffix or name.endswith("_" + suffix))]
        if len(hits) == 1:
            matched.append(hits[0])
        elif len(hits) > 1:
            raise ValueError(f"Ambiguous mobile joint: {suffix}")
    if len(matched) == len(suffixes):
        body_ids = {int(model.jnt_bodyid[model.joint_name2id(name)]) for name in matched}
        if len(body_ids) != 1:
            raise ValueError("Inconsistent chassis joint ownership")
        body = model.body_id2name(next(iter(body_ids)))
        if body is None or body == "robot0_base":
            raise ValueError("Invalid mobile chassis body")
        return body
    body_names = tuple(getattr(model, "body_names", ()) or ())
    if not matched and "mobilebase0_base" in body_names:
        return "mobilebase0_base"
    raise ValueError("Unverified mobile chassis body")


def local_observation(obs, env):
    base_pos, base_quat, _ = osc_base_pose(env)
    pos, quat = transform_world_eef_to_base_local(
        obs["robot0_eef_pos"],
        obs["robot0_eef_quat"],
        base_pos,
        base_quat,
    )
    return {**obs, "robot0_eef_pos": pos, "robot0_eef_quat": quat}


def create_eval_env(
    task,
    seed,
    image_size=256,
    *,
    offscreen=True,
    purpose="evaluation",
    obj_instance_split=None,
):
    import robocasa
    import robosuite
    from robosuite.controllers import load_composite_controller_config

    if task not in RC24_TASKS:
        raise ValueError(task)
    if purpose not in ("evaluation", "calibration"):
        raise ValueError(f"Unsupported environment purpose: {purpose}")
    eff_split = obj_instance_split if obj_instance_split is not None else ("A" if purpose == "calibration" else "B")
    layouts = CALIBRATION_LAYOUTS if purpose == "calibration" else TEST_LAYOUTS
    if purpose == "calibration":
        excluded = set(TASK_EXCLUDE_LAYOUTS.get(task, ()))
        try:
            from robosuite.environments.base import REGISTERED_ENVS

            cls = REGISTERED_ENVS.get(task)
            if cls is not None:
                excluded.update(int(x) for x in (getattr(cls, "EXCLUDE_LAYOUTS", ()) or ()))
        except Exception:
            pass
        layouts = tuple(pair for pair in layouts if int(pair[0]) not in excluded)
        if not layouts:
            raise ValueError(f"No eligible calibration layouts for task={task} seed={seed}")
    return robosuite.make(
        env_name=task,
        robots="PandaOmron",
        camera_names=list(RC_CAMERAS),
        camera_widths=image_size,
        camera_heights=image_size,
        seed=int(seed),
        layout_and_style_ids=[layouts[int(seed) % len(layouts)]],
        obj_instance_split=eff_split,
        controller_configs=load_composite_controller_config(controller=None, robot="PandaOmron"),
        has_renderer=False,
        has_offscreen_renderer=offscreen,
        ignore_done=True,
        use_object_obs=True,
        use_camera_obs=False,
        camera_depths=False,
        generative_textures=None,
        randomize_cameras=False,
        layout_ids=None,
        style_ids=None,
        translucent_robot=False,
    )


def replay_env(handle, seed, render):
    import robocasa
    import robosuite

    meta = json.loads(handle["data"].attrs["env_args"])
    kwargs = dict(meta["env_kwargs"])
    kwargs.update(
        env_name=meta["env_name"],
        has_renderer=False,
        has_offscreen_renderer=render,
        use_camera_obs=False,
        ignore_done=True,
        seed=int(seed),
        renderer="mjviewer",
        generative_textures=None,
        randomize_cameras=False,
        translucent_robot=False,
    )
    return robosuite.make(**kwargs)


def reset_episode(env, group):
    from robocasa.scripts.playback_dataset import reset_to

    xml = group.attrs["model_file"]
    if isinstance(xml, bytes):
        xml = xml.decode("utf-8")
    reset_to(env, {"model": xml, "ep_meta": group.attrs["ep_meta"], "states": group["states"][0]})


def render_episode(env, group, rgb):
    from robocasa.scripts.playback_dataset import reset_to

    reset_episode(env, group)
    pos, quat, grip = [], [], []
    for index, state in enumerate(group["states"][:]):
        if index != 0:
            reset_to(env, {"states": state})
        obs = local_observation(env._get_observations(force_update=True), env)
        pos.append(np.asarray(obs["robot0_eef_pos"]).copy())
        quat.append(np.asarray(obs["robot0_eef_quat"]).copy())
        grip.append(np.asarray(obs["robot0_gripper_qpos"]).copy())
        if rgb is not None and index < len(rgb):
            for v, name in enumerate(RC_CAMERAS):
                rgb[index, v] = env.sim.render(width=256, height=256, camera_name=name)[::-1]
    return np.stack(pos), np.stack(quat), np.stack(grip)


def task_success(env):
    result = env._check_success()
    if isinstance(result, dict):
        result = result["task"]
    if not isinstance(result, (bool, np.bool_)):
        raise TypeError("Expected a boolean task result")
    return bool(result)


def paired_replay(handle, group, seed):
    actions = group["actions"][:]
    if actions.shape != (len(group["states"]), 12) or not np.isfinite(actions).all():
        raise ValueError("Invalid recorded actions")
    record = {
        "episode": group.name,
        "seed": int(seed),
        "lang": read_language(group),
        "base_nonzero_frames": int(np.count_nonzero(np.abs(actions[:, 7:11]).max(axis=1) > 1e-6)),
        "drive_frames": int(np.count_nonzero(actions[:, 11] > 0)),
    }
    for mode, sequence in [("12d", actions), ("7d", adapt_action(actions[:, :7]))]:
        env = replay_env(handle, seed, False)
        try:
            reset_episode(env, group)
            data = env.sim.data
            chassis = mobile_chassis_body(env)
            start = np.array(data.get_body_xpos(chassis))
            rotation = np.array(data.get_body_xmat(chassis)).reshape(3, 3)
            torso = [name for name in env.sim.model.joint_names if name and "torso" in name.lower()]
            q0 = np.array([data.get_joint_qpos(name) for name in torso])
            success = False
            distance = xy = yaw = 0.0
            torso_delta = 0.0 if torso else None
            for command in sequence:
                env.step(command)
                success |= task_success(env)
                delta = data.get_body_xpos(chassis) - start
                distance = max(distance, float(np.linalg.norm(delta)))
                xy = max(xy, float(np.linalg.norm(delta[:2])))
                relative = rotation.T @ np.asarray(data.get_body_xmat(chassis)).reshape(3, 3)
                yaw = max(yaw, abs(float(np.arctan2(relative[1, 0], relative[0, 0]))))
                if torso:
                    q = np.asarray([data.get_joint_qpos(name) for name in torso])
                    torso_delta = max(torso_delta, float(np.max(np.abs(q - q0))))
            record[mode] = {
                "success": success,
                "chassis_body": chassis,
                "max_distance_m": distance,
                "max_xy_m": xy,
                "max_yaw_rad": yaw,
                "max_torso_delta": torso_delta,
            }
        finally:
            env.close()
    return record


def audit_task(raw_dir, task):
    with h5py.File(Path(raw_dir) / task / "demo.hdf5", "r") as handle:
        if json.loads(handle["data"].attrs["env_args"])["env_name"] != task:
            raise ValueError("Unexpected task in input file")
        return [
            paired_replay(handle, handle["data"][key], 42 + i)
            for i, key in enumerate(human_demo_keys(handle))
        ]
