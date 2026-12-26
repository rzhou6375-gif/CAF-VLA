from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from caf_vla.ckpt_io import stage_ckpt_for_load
from caf_vla.data_pack import read_manifest, build_causal_dm_history, resolve_b1_by_task, resolve_stats_path
from caf_vla.geometry import quat_xyzw_to_mat_np, mat_to_rot6d_np, resolve_stats_bundle, so3_log_np
from caf_vla.precision import enforce_strict_fp32_no_tf32
from caf_vla.robocasa_adapter import RC_CAMERAS, RC_HORIZONS, create_eval_env, local_observation, osc_base_pose, task_success


MODES = ("native", "b1", "caf")


def slot_devices(visible):
    from scripts.cluster import resolve_gpu_indices

    ids = resolve_gpu_indices(visible)
    if len(ids) != 4:
        raise ValueError("Track C needs two model GPUs, one dedicated SAM3 GPU and one simulation GPU")
    return ",".join(ids[:2]), ids[2], ids[3]


def waypoint_delta(previous, target, link_to_base):
    previous, target, r = (np.asarray(x) for x in (previous, target, link_to_base))
    if previous.shape != (4, 4) or target.shape != (4, 4) or r.shape != (3, 3):
        raise ValueError("Expected planned SE(3) waypoints and a frame rotation")
    dp = target[:3, 3] - previous[:3, 3]
    dw = so3_log_np(target[:3, :3] @ previous[:3, :3].T)
    result = np.concatenate((r @ dp, r @ dw)).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Invalid planned motion")
    return result


def build_plan_from_waypoints(planned_poses, planned_grips, link_to_base, motion, horizon=16):
    poses = tuple(planned_poses)
    grips = np.asarray(planned_grips, dtype=np.float32).reshape(-1)
    if horizon < 1 or len(poses) < 2 or not len(grips) or not np.isfinite(grips).all():
        raise ValueError("Expected a non-empty causal waypoint plan")
    deltas = np.zeros((horizon, 6), dtype=np.float32)
    for i, (previous, target) in enumerate(zip(poses[:horizon], poses[1:])):
        deltas[i] = waypoint_delta(previous, target, link_to_base)
    grip = grips[np.minimum(np.arange(horizon), len(grips) - 1)]
    plan = np.column_stack((motion.normalize(deltas), grip)).astype(np.float32)
    if not np.isfinite(plan).all():
        raise ValueError("Invalid normalized waypoint plan")
    return plan


class CausalArm:
    def __init__(self, b1, stats, slow, fast, scale):
        if not fast.cfg.zero_vlm_ctx:
            raise ValueError("Track C requires a compensator trained with zero_vlm_ctx")
        self.b1, self.stats, self.slow, self.fast = b1, stats, slow, fast
        self.scale = scale.sigma_for_robot_id(0) if hasattr(scale, "sigma_for_robot_id") else scale.sigma
        self.previous = None
        self.history = []
        self.plan = np.zeros((16, 7), dtype=np.float32)
        self.reset_plan()

    def reset_plan(self):
        self.phase = 0
        self.plan.fill(0)
        self.anchor = None

    def advance_plan(self, planned_poses, planned_grips, link_to_base, vis):
        h = self.phase % 8
        if h == 0:
            self.plan = build_plan_from_waypoints(
                planned_poses, planned_grips, link_to_base, self.stats["dm_norm"]
            )
            self.anchor = vis
        self.phase += 1
        return h, self.plan[h]

    @torch.inference_mode()
    def issue(self, env, planned_poses, planned_grips, link_to_base):
        obs = local_observation(env._get_observations(force_update=True), env)
        pos = obs["robot0_eef_pos"]
        rotation = quat_xyzw_to_mat_np(obs["robot0_eef_quat"])
        if self.previous is not None:
            p, r = self.previous
            self.history.append(np.r_[pos - p, so3_log_np(rotation @ r.T)])
        self.previous = (pos.copy(), rotation)
        hist = build_causal_dm_history(np.asarray(self.history).reshape(-1, 6), len(self.history), hist_len=4)
        motion = self.stats["dm_norm"]
        hist = motion.normalize(hist.reshape(4, 6)).ravel()
        qpos = self.stats["state_encoder"].normalize_grip(obs["robot0_gripper_qpos"], "PandaOmron")
        wrist = env.sim.render(width=256, height=256, camera_name=RC_CAMERAS[-1])[::-1].copy()
        vis = self.slow.deepstack(torch.tensor(wrist[None], device="cuda")).bfloat16().float()
        h, current = self.advance_plan(planned_poses, planned_grips, link_to_base, vis)
        dm = motion.unnormalize(current[:6])
        cond = np.concatenate((current, qpos, hist, mat_to_rot6d_np(rotation)))
        if self.fast.cfg.cond_in_dim == 40:
            cond = np.r_[cond, 1.0]
        ctx = torch.zeros((1, self.fast.cfg.vlm_dim), device="cuda")
        step = torch.tensor([h], device="cuda")
        out = self.fast(
            vis_tokens=vis,
            c_text=ctx,
            c_vis=ctx,
            cond_39d=torch.tensor(cond[None], device="cuda", dtype=torch.float32),
            step_h=step,
            plan_chunk_norm=torch.tensor(self.plan[None], device="cuda"),
            vis_anchor_tokens=self.anchor,
            robot_idx=torch.zeros_like(step),
            obs_step_h=step,
        )
        nominal = torch.tensor(self.b1.predict_np(dm)[None], device="cuda", dtype=torch.float32)
        scale = torch.as_tensor(self.scale, dtype=torch.float32, device="cuda")
        action = self.fast.compose_command(nominal, out, scale)[0]
        if not torch.isfinite(action).all():
            raise FloatingPointError("Non-finite arm command")
        return action.clamp(-1, 1).cpu().numpy()


def register_protocol():
    from rua_harness.benches.robocasa import protocol

    protocol.HORIZON.update(RC_HORIZONS)
    protocol.TASK_SET.update(dict.fromkeys(RC_HORIZONS, "atomic_seen"))
    protocol.SPLITS = ("B",)


def make_server(task_name, episode_seed, mode, b1, stats, policy):
    from rua_harness.benches.robocasa import control, server, sim

    class WaypointRobot(control.Robot):
        planned_path = ()
        planned_index = 0

        def follow(self, path, start, guard=True, strain=True):
            if arm is not None:
                arm.reset_plan()
            self.planned_path = tuple(path)
            self.planned_index = 0
            try:
                return super().follow(self.planned_path, start, guard=guard, strain=strain)
            finally:
                self.planned_path = ()

        def arm_command(self, previous, target, following):
            env = self.sim.env
            base_world = quat_xyzw_to_mat_np(osc_base_pose(env)[1])
            link_world = self.sim.data.xmat[self.sim.link0_id].reshape(3, 3)
            link_to_base = base_world.T @ link_world
            if np.array_equal(previous, target):
                _, previous = self.site_now()
                if arm is not None:
                    arm.reset_plan()
            if mode == "b1":
                return np.clip(b1.predict_np(waypoint_delta(previous, target, link_to_base)), -1, 1)
            poses = (previous, target, following)
            i = self.planned_index
            if i < len(self.planned_path) and self.planned_path[i] is target:
                poses += self.planned_path[i + 2 : i + 16]
                self.planned_index += 1
            return arm.issue(env, poses, self._grip_sign(), link_to_base)

    class SplitSimulator(sim.CasaSim):
        def __init__(self):
            self.task, self.size, self.split = task_name, 512, "B"
            self.horizon = RC_HORIZONS[task_name]
            self.env = create_eval_env(task_name, episode_seed, image_size=512)
            self.steps, self.success, self.drawn, self.facts = 0, False, False, {}

        def step(self, action):
            if self.over:
                return False
            act = np.asarray(action, dtype=np.float64).copy()
            robots = getattr(self.env, "robots", None)
            if robots and len(act) >= 10:
                cc = getattr(robots[0], "composite_controller", None)
                base_ctrl = getattr(cc, "part_controllers", {}).get("base") if cc is not None else None
                if type(base_ctrl).__name__ == "MobileBaseJointVelocityController":
                    act[7:9] = act[[8, 7]]
            self.env.step(act)
            self.steps += 1
            self.success = self.success or task_success(self.env)
            return not self.over

    class SplitServer(server.Server):
        def open(self, task, seed, size=512, split="B"):
            if (task, int(seed), int(size), split) != (task_name, episode_seed, 512, "B"):
                raise ValueError("Unexpected episode request")
            self.sim = SplitSimulator()
            result = super().open(task, seed, size, split)
            if mode != "native":
                self.robot = WaypointRobot(self.sim)
            return result

    arm = CausalArm(b1, stats, *policy) if mode == "caf" else None
    return SplitServer()


def episodes(args, manifest):
    from caf_vla.eval_parallel import get_disjoint_seed_pool

    seeds = get_disjoint_seed_pool(args.pool, args.num_episodes, args.unlock_test_pool)
    for task in manifest["tasks"]:
        for seed in seeds:
            for mode in MODES:
                yield task, seed, mode


def serve(args, manifest):
    from rua_harness.benches import armserver, wire
    from caf_vla.build_pack import _verify_hardware_renderer
    from caf_vla.eval_parallel import verify_simulator
    from scripts.gt_state_action_diag import load_models

    verify_simulator(manifest)
    _verify_hardware_renderer(active_context=False)
    register_protocol()
    stats = json.loads(resolve_stats_path(args.pack_dir, "fit_stats_singletask.json").read_text())
    sb = resolve_stats_bundle(stats, expected_manifest_sha256=manifest["manifest_sha256"])
    by_task = resolve_b1_by_task(stats, manifest)
    policy = load_models(args, manifest, sb, zero_context=True)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(args.server_socket)
        listener.listen(1)
        for task, seed, mode in episodes(args, manifest):
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(1800)
                if wire.recv(conn).get("op") != "hello":
                    raise ValueError("Unexpected simulator handshake")
                wire.send(conn, {"ok": True, "pid": os.getpid()})
                server = make_server(task, seed, mode, by_task[task], sb, policy)
                try:
                    if not armserver.serve(conn, server):
                        raise RuntimeError("Disconnected simulator client")
                finally:
                    if server.sim is not None:
                        server.op_close()


def validate_episode(result, perception):
    verdict = result.get("verdict")
    if (
        not perception
        or not isinstance(verdict, dict)
        or not verdict
        or verdict.get("failure")
        or result.get("infrastructure_valid") is False
        or result.get("errors")
        or result.get("end") not in {"episode_over", "turn_limit", "time_limit", "no_tool_call", "finish"}
        or type(result.get("step")) is not int
        or result["step"] < 0
        or type(result.get("success")) is not bool
        or result["success"] is not verdict.get("success")
    ):
        raise RuntimeError("Invalid simulator episode or unavailable perception service")


def client(args, manifest, root):
    from rua_harness.benches import run
    from rua_harness.runtime.episode import Episode, Settings

    class LocalSettings(Settings):
        def api_key(self):
            return str(os.getpid())

    register_protocol()
    default_rc = str(Path(__file__).resolve().parents[1] / ".venv_rc/bin/python")
    rc_python = os.environ.get("CAF_RC_PYTHON", default_rc)
    reports = []
    with tempfile.TemporaryDirectory(prefix="caf_sim_") as tmp:
        address = str(Path(tmp) / "sim.sock")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ["SIM_GPUS"])
        from scripts.cluster import configure_egl_env

        configure_egl_env(os.environ["EGL"], env)
        proc = subprocess.Popen(
            [rc_python, "-m", "caf_vla.rua_adapter", *sys.argv[1:], "--server_socket", address], env=env
        )
        try:
            deadline = time.monotonic() + 1200
            while not os.path.exists(address):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Simulator did not initialize")
                time.sleep(1)
            for task, seed, mode in episodes(args, manifest):
                if proc.poll() is not None:
                    raise RuntimeError("Simulator exited early")
                settings = LocalSettings.from_config(
                    {
                        **run.bench_defaults("robocasa", task),
                        **run.load_config(str(root / "harness/config/benches.yml")),
                        "api_base": os.environ["API_BASE"],
                        "model": os.environ["MODEL"],
                        "sam3_url": os.environ["SAM3_URL"],
                        "responses": False,
                        "stream": False,
                        "reasoning_effort": "",
                        "skills": False,
                        "depth": True,
                        "images_max": 20,
                        "images_low": 14,
                    }
                )
                session = run.make_session(
                    "robocasa", task, seed, python=rc_python, env_file=None, egl=os.environ["EGL"], split="B"
                )
                session.sim_socket = address
                with tempfile.TemporaryDirectory(dir=tmp, prefix=mode) as record_dir:
                    episode = Episode(session, settings, Path(record_dir))
                    episode.run()
                    result = json.loads((episode.rec.dir / "result.json").read_text())
                validate_episode(result, session.perception)
                reports.append(
                    dict(task=task, seed=seed, mode=mode, success=result["success"], steps=result["step"])
                )
            if proc.wait(timeout=60):
                raise RuntimeError("Simulator failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
    args.out_json.write_text(
        json.dumps({"pool": args.pool, "split": "B", "episodes": reports}, indent=2), encoding="utf-8"
    )


def server_python():
    value = os.environ.get("CAF_RUA_SERVER_PYTHON")
    if (
        not value
        or not Path(value).is_absolute()
        or not os.access(value, os.X_OK)
        or not Path(value).is_file()
    ):
        raise RuntimeError("Set CAF_RUA_SERVER_PYTHON to the Fast-RUA serving interpreter")
    probe = (
        "from importlib.util import find_spec\n"
        "if find_spec('vllm.tool_parsers') is not None:\n"
        "    from vllm.tool_parsers import ToolParserManager\n"
        "    ToolParserManager.get_tool_parser('qwen3_xml')\n"
        "else:\n"
        "    import re\n"
        "    from vllm.entrypoints.cli.serve import FlexibleArgumentParser, make_arg_parser\n"
        "    parser = make_arg_parser(FlexibleArgumentParser())\n"
        "    if not re.search(r'\\bqwen3_xml\\b', parser.format_help()):\n"
        "        raise RuntimeError('Missing qwen3_xml parser')"
    )
    try:
        subprocess.run([value, "-c", probe], check=True, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "Set CAF_RUA_SERVER_PYTHON to a Fast-RUA serving interpreter with vLLM qwen3_xml support"
        ) from exc
    return value


def launch(args, root):
    from scripts.cluster import configure_egl_env, find_free_port_block

    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    model_gpus, vision_gpu, sim_gpu = slot_devices(visible)
    if Path(args.rua_ckpt).name != "Fast-RUA-27B-SFT":
        raise ValueError("Expected frozen Fast-RUA-27B-SFT weights")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("RUA_HARNESS_")
        and not any(term in k.upper() for term in ("TOKEN", "KEY", "SECRET", "PASSWORD"))
    }
    if "GPU-" in visible:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    interpreter = server_python()
    model_path = stage_ckpt_for_load(args.rua_ckpt)
    sam_path = stage_ckpt_for_load(args.sam3_ckpt)
    port = find_free_port_block(width=3, max_port=65532)
    env.update(
        MASTER_PORT=str(port),
        VLLM_PORT=str(port),
        GW_PORT=str(port + 1),
        SAM3_PORT=str(port + 2),
        SAM3_URL=f"http://127.0.0.1:{port + 2}",
    )
    env.update(
        ROOT=str(root),
        HARNESS=str(root / "harness"),
        MODEL_PATH=str(model_path),
        SAM3_CHECKPOINT_PATH=str(sam_path),
        SAM3_PYTHON=sys.executable,
        CUDA_VISIBLE_DEVICES=",".join((model_gpus, vision_gpu, sim_gpu)),
        VLLM_GPUS=model_gpus,
        SIM_GPUS=sim_gpu,
        SAM3_GPU=vision_gpu,
        PYTHON=sys.executable,
        PYTHON_BIN=interpreter,
        SPEC_METHOD="none",
        OUT_DIR=str(args.out_json.parent.resolve()),
        PYTHONPATH=os.pathsep.join((str(root / "harness/src"), str(Path.cwd()), env.get("PYTHONPATH", ""))),
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    use_mesa = configure_egl_env(sim_gpu, env)
    env["EGL"] = "0" if use_mesa else sim_gpu
    script = """
set -euo pipefail
source "$ROOT/examples/eval/_common.sh"
if [[ -e "$ROOT/harness/logs/sam3_$(hostname -s)_$SAM3_PORT.pid" ]] || _http_ready "$SAM3_URL/health"; then
    echo "Occupied SAM3 port" >&2
    exit 73
fi
trap 'bash "$ROOT/harness/scripts/sam3_service.sh" stop "$SAM3_PORT"' EXIT
start_eval_backend_if_needed
trap '_eval_cleanup; bash "$ROOT/harness/scripts/sam3_service.sh" stop "$SAM3_PORT"' EXIT
export API_BASE MODEL SAM3_URL
_http_ready "$SAM3_URL/health"
"$PYTHON" -m caf_vla.rua_adapter "$@" --client
"""
    occupied = False
    try:
        subprocess.run(["bash", "-c", script, "caf", *sys.argv[1:]], env=env, check=True)
    except subprocess.CalledProcessError as exc:
        occupied = exc.returncode == 73
        raise
    finally:
        if not occupied:
            subprocess.run(
                ["bash", str(root / "harness/scripts/sam3_service.sh"), "stop", env["SAM3_PORT"]],
                env=env,
                check=False,
                timeout=60,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", required=True)
    parser.add_argument("--pack_dir", type=Path, required=True)
    parser.add_argument("--slow_ckpt", required=True)
    parser.add_argument("--fast_ckpt", required=True)
    parser.add_argument("--rua_ckpt", required=True)
    parser.add_argument("--sam3_ckpt", required=True)
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument(
        "--pool", choices=("rc24_dev50", "rc24_confirm50", "rc24_locked_blind50"), required=True
    )
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--unlock_test_pool", action="store_true")
    parser.add_argument("--server_socket")
    parser.add_argument("--client", action="store_true")
    args = parser.parse_args()
    enforce_strict_fp32_no_tf32()
    root = Path(os.environ.get("CAF_RUA_ROOT", "third_party/Fast-RUA")).resolve()
    manifest = read_manifest(args.pack_dir)
    next(episodes(args, manifest))
    if args.server_socket:
        serve(args, manifest)
    elif args.client:
        client(args, manifest, root)
    else:
        def terminate(signum, frame):
            raise SystemExit(128 + signum)

        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            launch(args, root)
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
