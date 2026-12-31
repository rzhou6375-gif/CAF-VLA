import hashlib
import sys

import numpy as np
import pytest
import torch
from PIL import Image
from caf_vla import a2c2_adapter as a2
from caf_vla import eval_parallel as evaluation
from caf_vla import spindle as sp
from caf_vla.baselines import (
    SPACEAdapter,
    compute_csdw_weights_for_episodes,
    load_csdw_weights,
    save_csdw_weights,
)
from caf_vla.data_pack import extract_11d_static_state, slice_csdw_weight_chunk
from caf_vla.geometry import UnclippedQuantileNormalizer, so3_exp_np
from caf_vla.robocasa_adapter import adapt_action, local_observation
from caf_vla.rua_adapter import slot_devices, waypoint_delta
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import shutil
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from scripts import cluster, download_assets, run_pipeline as pipeline
from caf_vla import ckpt_io


def unit_state():
    return np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], np.float32)


def quantiles():
    return UnclippedQuantileNormalizer(np.full(6, -0.3), np.full(6, 0.7))


@pytest.fixture(autouse=True)
def _default_results_repo(monkeypatch):
    monkeypatch.setenv("RESULTS_HF_REPO", "org/private-test-runs")


def test_setup_cuda_wheel_index_strategy():
    setup = (cluster.ROOT / "scripts/setup_uv.sh").read_text(encoding="utf-8")
    installs = [line for line in setup.splitlines() if "uv pip install" in line and "--extra-index-url" in line]
    assert len(installs) == 1 and "--index-strategy unsafe-best-match" in installs[0]
    assert "https://download.pytorch.org/whl/$" in installs[0]
    assert "CAF_RUA_SERVER_PYTHON" in setup and "qwen3_xml" in setup


def test_gpu_indices_reject_unknown_ambiguous_and_repeated_devices(monkeypatch):
    monkeypatch.setenv("CAF_GPU_UUID_MAP", json.dumps({"GPU-abc": 3, "GPU-abd": "2"}))
    assert cluster.resolve_gpu_indices("GPU-abd, 0,GPU-abc") == ["2", "0", "3"]
    for device in ("GPU-ab", "GPU-d"):
        with pytest.raises(ValueError, match="UUID"):
            cluster.slot_env([device], 0)
    with pytest.raises(ValueError, match="Duplicate"):
        cluster.resolve_gpu_indices(["GPU-abc", "3"])
    monkeypatch.delenv("CAF_GPU_UUID_MAP")

    def unavailable(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "check_output", unavailable)
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        slot_devices("GPU-a,GPU-b,GPU-c,GPU-d")


def test_rua_checks_parser_in_selected_interpreter(monkeypatch):
    from caf_vla import rua_adapter as rua

    monkeypatch.setenv("CAF_RUA_SERVER_PYTHON", sys.executable)
    import importlib.util

    available = {"qwen3_coder"}
    checked = []

    def probe(cmd, **kwargs):
        assert cmd[:2] == [sys.executable, "-c"]
        assert kwargs["check"] and kwargs["timeout"] > 0
        for modern in (True, False):
            def lookup(name):
                checked.append(name)
                if name not in available:
                    raise KeyError(name)

            def usage():
                checked.append("serve")
                return "--tool-call-parser {" + ",".join(available) + "}"

            with monkeypatch.context() as patch:
                patch.setattr(importlib.util, "find_spec", lambda name: True if modern else None)
                patch.setitem(sys.modules, "vllm.tool_parsers",
                              SimpleNamespace(ToolParserManager=SimpleNamespace(get_tool_parser=lookup)))
                patch.setitem(sys.modules, "vllm.entrypoints.cli.serve",
                              SimpleNamespace(FlexibleArgumentParser=object,
                                              make_arg_parser=lambda parser: SimpleNamespace(format_help=usage)))
                try:
                    exec(cmd[2], {})
                except (KeyError, RuntimeError):
                    raise subprocess.CalledProcessError(1, cmd) from None

    monkeypatch.setattr(subprocess, "run", probe)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(rua, "stage_ckpt_for_load", lambda _: pytest.fail("Staged weights before probe"))
    args = SimpleNamespace(rua_ckpt="Fast-RUA-27B-SFT", out_json=cluster.ROOT / "report.json")
    with pytest.raises(RuntimeError, match="CAF_RUA_SERVER_PYTHON.*qwen3_xml"):
        rua.launch(args, cluster.ROOT)
    available.add("qwen3_xml")
    assert rua.server_python() == sys.executable
    assert checked[-2:] == ["qwen3_xml", "serve"]


@pytest.mark.parametrize("code", [0, 1, 73])
def test_rua_numeric_service_devices_and_outer_cleanup(tmp_path, monkeypatch, code):
    from caf_vla import rua_adapter as rua

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b,GPU-c,GPU-d")
    monkeypatch.setenv("CAF_GPU_UUID_MAP", json.dumps({"GPU-a": 6, "GPU-b": 2, "GPU-c": 5, "GPU-d": 4}))
    monkeypatch.setattr(rua, "server_python", lambda: sys.executable)
    monkeypatch.setattr(rua, "stage_ckpt_for_load", lambda path: path)
    monkeypatch.setattr(cluster, "find_free_port_block", lambda **kwargs: 20000)
    monkeypatch.setattr(cluster, "_nvidia_egl_runtime_usable", lambda vendor, env: True)
    calls = []

    def run(cmd, env, check, **kwargs):
        calls.append(cmd)
        assert env["CUDA_VISIBLE_DEVICES"] == "6,2,5,4"
        assert env["VLLM_GPUS"] == "6,2" and env["SAM3_GPU"] == "5"
        assert env["SIM_GPUS"] == env["EGL"] == env["MUJOCO_EGL_DEVICE_ID"] == "4"
        if cmd[1] == "-c" and code:
            raise subprocess.CalledProcessError(code, cmd)

    monkeypatch.setattr(subprocess, "run", run)
    args = SimpleNamespace(rua_ckpt="Fast-RUA-27B-SFT", sam3_ckpt="sam3.pt", out_json=tmp_path / "eval.json")
    if code:
        with pytest.raises(subprocess.CalledProcessError) as error:
            rua.launch(args, tmp_path)
        assert error.value.returncode == code
    else:
        rua.launch(args, tmp_path)
    assert calls[0][:2] == ["bash", "-c"]
    if code == 73:
        assert len(calls) == 1
    else:
        assert calls[1:] == [["bash", str(tmp_path / "harness/scripts/sam3_service.sh"), "stop", "20002"]]


@pytest.mark.parametrize("mode", ["b1", "caf"])
def test_rua_new_follow_and_live_push_targets(monkeypatch, mode):
    from caf_vla import rua_adapter as rua

    current = np.eye(4)
    goal = np.eye(4)
    goal[0, 3] = 0.2
    model = SimpleNamespace(site_names=("robot0_right_center",), site_name2id=lambda name: 0)
    data = SimpleNamespace(
        site_xpos=np.zeros((1, 3)),
        site_xmat=np.eye(3).reshape(1, 9),
        xmat=[np.eye(3)],
    )
    env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data))
    norm = quantiles()
    fast = SimpleNamespace(cfg=SimpleNamespace(zero_vlm_ctx=True))
    policy = (None, fast, SimpleNamespace(sigma=np.ones(6)))
    arm = rua.CausalArm(None, {"dm_norm": norm}, *policy)
    arm.history.append(np.ones(6))
    arm.previous = (current[:3, 3], current[:3, :3])
    last = arm.previous

    def issue(env, poses, grip, basis):
        h, row = arm.advance_plan(poses, grip, basis, object())
        return norm.unnormalize(row[:6])

    monkeypatch.setattr(arm, "issue", issue)
    monkeypatch.setattr(rua, "CausalArm", lambda *args: arm)
    monkeypatch.setattr(rua, "create_eval_env", lambda *args, **kwargs: env)

    class Robot:
        def __init__(self, sim):
            self.sim = sim
            self.sim.link0_id = 0
            self.sim.data = data

        def _grip_sign(self):
            return 1

        def site_now(self):
            return None, current

        def follow(self, path, start, guard=True, strain=True):
            if mode == "caf":
                assert arm.phase == 0 and arm.anchor is None and not arm.plan.any()
            return self.arm_command(start, path[0], path[0])

    harness = SimpleNamespace(
        control=SimpleNamespace(Robot=Robot),
        server=SimpleNamespace(Server=type("Server", (), {"open": lambda *args: None})),
        sim=SimpleNamespace(CasaSim=object),
    )
    monkeypatch.setitem(sys.modules, "rua_harness.benches.robocasa", harness)
    task = next(iter(rua.RC_HORIZONS))
    server = rua.make_server(task, 42, mode, SimpleNamespace(predict_np=lambda delta: delta), {}, policy)
    server.open(task, 42)
    robot = server.robot
    for distance in (0.2, 0.1):
        goal[0, 3] = distance
        assert robot.follow([goal], current)[0] == pytest.approx(distance, abs=1e-6)
    for position in (0.03, 0.06):
        current[0, 3] = position
        delta = robot.arm_command(goal.copy(), goal, goal)
        assert delta[0] == pytest.approx(goal[0, 3] - position, abs=1e-6)
    assert arm.previous is last and len(arm.history) == 1


def test_spindle_gains_analytic_dynamics_and_projection():
    generator = torch.Generator().manual_seed(23)
    u = torch.rand(64, 7, generator=generator) * 2 - 1
    x = torch.tensor(unit_state()).expand(64, 11)
    gains = torch.tensor([0.1, 0.2, 0.15, 0.5, 0.4, 0.3, 0.01, -0.02])
    y = sp.analytic_next(x, u, gains)
    torch.testing.assert_close(sp.fit_gains(x, u, y), gains, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(y[:, 9:], u[:, 6:] * gains[6:])
    y[:, 3:6] *= 2
    y[:, 6:9] += y[:, 3:6] * 3
    r = sp.rotation_matrix(sp.project_state(y))
    torch.testing.assert_close(r.transpose(1, 2) @ r, torch.eye(3).expand_as(r), atol=2e-6, rtol=0)
    torch.testing.assert_close(torch.linalg.det(r), torch.ones(64))
    with pytest.raises(ValueError, match="gains"):
        sp.fit_gains(x, torch.zeros_like(u), y)
    with pytest.raises(ValueError, match="gains"):
        sp.check_gains(torch.ones(8) * 9e-5)


@pytest.mark.parametrize("axis", range(6))
def test_spindle_inverts_in_controller_units_and_preserves_history(axis):
    model = sp.Spindle(torch.full((8,), 0.25), torch.arange(18), torch.arange(1, 19)).eval()
    assert sum(p.numel() for p in model.parameters()) == 183563
    assert torch.count_nonzero(model.mlp[-1].weight) == 0
    assert torch.count_nonzero(model.mlp[-1].bias) == 0
    state = unit_state()
    normalized = np.full(12, -0.4, np.float32)
    normalized[axis] = 0.2
    normalized[6:] = np.array([-0.75, 0.1, -0.2, 0.4, 0.2, -1])
    nominal = sp.raw_osc_action(normalized, quantiles())
    assert nominal[axis] == pytest.approx(0.3)
    for step in range(10):
        issued = model.issue(state, nominal, replan=step % 8 == 0)
        np.testing.assert_array_equal(issued, nominal)
    assert len(model.history) == 10
    issued = model.issue(state, nominal)
    assert issued[axis] == pytest.approx(0.6, abs=1e-6)
    np.testing.assert_array_equal(issued[6:], nominal[6:])
    np.testing.assert_allclose(model.history[-1][11:].numpy(), issued[:7])
    assert model.issue(state, nominal)[axis] == pytest.approx(0.9, abs=1e-6)
    assert model.issue(state, nominal)[axis] == pytest.approx(1.0)
    model.replan()
    assert model.pending is None and len(model.history) == 10
    np.testing.assert_array_equal(model.issue(state, nominal), nominal)
    model.reset()
    assert model.pending is None and not model.history


def test_spindle_local_frame_with_moving_base():
    yaw = 2**-0.5
    from caf_vla.geometry import quat_xyzw_to_mat_np
    from types import SimpleNamespace

    rot = quat_xyzw_to_mat_np(np.array([0.0, 0.0, yaw, yaw]))

    class Model:
        site_names = ("robot0_right_center",)
        body_names = ("robot0_base", "robot0_link0")

        def site_name2id(self, name):
            assert name == "robot0_right_center"
            return 0

    class Data:
        site_xpos = np.array([[1.0, 2.0, 0.0]])
        site_xmat = rot.reshape(1, 9)

        def get_body_xpos(self, name):
            raise AssertionError(f"must not read static {name}")

        def get_body_xquat(self, name):
            raise AssertionError(f"must not read static {name}")

    obs = local_observation(
        {"robot0_eef_pos": np.array([1, 3, 0]), "robot0_eef_quat": np.array([0, 0, yaw, yaw])},
        SimpleNamespace(sim=SimpleNamespace(model=Model(), data=Data())),
    )
    x = extract_11d_static_state(obs["robot0_eef_pos"], obs["robot0_eef_quat"], np.zeros(2))
    np.testing.assert_allclose(x[:3], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(x[3:], unit_state()[3:], atol=1e-6)


def test_a2c2_image_identity_normalization_and_time():
    pixels = torch.tensor([[[[0, 128, 255]]]], dtype=torch.uint8)
    expected = (torch.tensor([0, 128 / 255, 1]) - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor(
        [0.229, 0.224, 0.225]
    )
    torch.testing.assert_close(a2.imagenet_normalize(pixels).flatten(), expected)
    x = torch.arange(5120).float().view(1, -1)
    assert a2.FEATURES["vlm_hidden"] is a2.FeatureType.CONTEXT
    assert a2.NORMALIZATION[a2.FeatureType.CONTEXT] == "IDENTITY"
    torch.testing.assert_close(a2.context(*x.chunk(2, dim=1)), x)
    offset = torch.tensor([0, 7, 15])
    phase = offset * (2 * torch.pi / 15)
    torch.testing.assert_close(a2.time_feature(offset), torch.stack([phase.sin(), phase.cos()], -1))
    with pytest.raises(ValueError):
        a2.time_feature(torch.tensor([16]))


def test_a2c2_full_residual_projection_and_raw_round_trip():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        policy = a2.A2C2Adapter(
            torch.zeros(11), torch.ones(11), torch.arange(7).float(), torch.full((7,), 0.5)
        ).eval()
        assert policy.model.vlm_hidden_proj.in_features == 5120
        assert sum(p.numel() for p in policy.parameters()) == 23415815
        raw = torch.tensor(sp.raw_osc_action(np.full((1, 16, 7), 0.2, np.float32), quantiles()))
        torch.testing.assert_close(raw[..., :6], torch.full_like(raw[..., :6], 0.3))
        torch.testing.assert_close(policy.denormalize_action(policy.normalize_action(raw)), raw)
        maps = torch.zeros(1, 2, 512, 8, 8)
        args = maps, torch.ones(1, 11), raw, torch.ones(1, 5120), torch.tensor([7]), torch.zeros(1, 1)
        with torch.no_grad():
            policy.model.residual_head[-1].weight.zero_()
            policy.model.residual_head[-1].bias.fill_(0.25)
            corrected = policy(*args)
            torch.testing.assert_close(corrected, raw[:, 7] + 0.125)
            torch.testing.assert_close(policy(*args, target=corrected), torch.tensor(0.0), atol=1e-9, rtol=0)
            policy.model.vlm_hidden_proj = None
            with pytest.raises(AssertionError):
                policy(*args)


def test_csdw_official_channels_target_weights_and_task_binding(tmp_path):
    ep = dict(eef_pos=np.zeros((4, 3)), eef_quat=np.tile([0, 0, 0, 1], (4, 1)), actions=np.ones((4, 7)))

    def score(cmd, state, ids, channels, **options):
        assert options == dict(gamma=0.37, fps=20, action_horizon=16, action_stride=1)
        assert cmd.shape == state.shape == (8, 9)
        assert [c["group"] for c in channels] == ["pos"] * 3 + ["rot"] * 6
        np.testing.assert_array_equal(ids, [0] * 4 + [1] * 4)
        np.testing.assert_allclose(cmd[:, :3] - state[:, :3], 0.05)
        scores = np.linspace(0, 1, 8)
        return scores, 1 + 0.37 * scores

    w, meta = compute_csdw_weights_for_episodes([ep, ep], np.full(6, 0.05), official_compute_weights_fn=score)
    for name in ("Panda", "Sawyer"):
        path = tmp_path / name / "csdw_weights_gamma0p37.npz"
        path.parent.mkdir()
        digest = hashlib.sha256(ep["actions"].tobytes()).hexdigest()
        save_csdw_weights(
            path, w, {**meta, "manifest_sha256": name, "trajectory_sha256": digest}, trajectory_sha256=digest
        )
        np.testing.assert_array_equal(load_csdw_weights(path, name, len(w), trajectory_sha256=digest), w)
        with pytest.raises(ValueError, match="manifest SHA"):
            load_csdw_weights(path, "different", len(w), trajectory_sha256=digest)
        with pytest.raises(ValueError, match="(?i)trajectory"):
            load_csdw_weights(path, name, len(w), trajectory_sha256=hashlib.sha256(w.tobytes()).hexdigest())
        with np.load(path) as data:
            meta_json = data["meta_json"]
        np.savez(path, weights=w[::-1], meta_json=meta_json)
        with pytest.raises(ValueError, match="weights SHA"):
            load_csdw_weights(path, name, len(w), trajectory_sha256=digest)
    np.testing.assert_allclose(slice_csdw_weight_chunk(w[:4], 2, 4), [w[2], w[3], 1, 1])
    with pytest.raises(ValueError):
        compute_csdw_weights_for_episodes([ep], np.ones(6), require_official=False)


@pytest.mark.parametrize("nlms", [False, True])
def test_space_uses_last_clipped_command_and_resets(nlms):
    adapter = SPACEAdapter(np.eye(6), np.zeros(6), use_nlms=nlms)
    adapter.observe_and_update_causal(np.zeros(3), [0, 0, 0, 1])
    cmd = adapter.predict(np.array([1.0, 0, 0, 0, 0, 0]))
    assert cmd[0] == 1
    adapter.observe_and_update_causal(np.array([0.025, 0, 0]), [0, 0, 0, 1])
    rate = 0.2 / (1.25 + 1e-6) if nlms else 0.2
    assert adapter.b[0] == pytest.approx(rate * 0.5)
    assert adapter.W[0, 0] == pytest.approx(1 + rate * 0.25 * (1 if nlms else 0.05**2))
    adapter.reset()
    np.testing.assert_array_equal(adapter.W, np.eye(6))
    np.testing.assert_array_equal(adapter.b, np.zeros(6))


@pytest.mark.parametrize(
    ("pool", "start"), [("mg12_locked_blind50", 100100), ("rc24_locked_blind50", 300100)]
)
def test_locked_pool_is_final_only(pool, start):
    evaluation.verify_seed_pools_disjoint()
    assert evaluation.get_disjoint_seed_pool(pool, 50, True) == list(range(start, start + 50))
    with pytest.raises(PermissionError):
        evaluation.get_disjoint_seed_pool(pool, 50, False)
    with pytest.raises(PermissionError):
        evaluation.validate_custom_seeds_for_pool([start], pool, unlock_test_pool=True)
    with pytest.raises(PermissionError):
        evaluation.validate_protocol(pool, "caf_vla", 4, 42, True, 50)
    for invalid in ("a2c2_livekv", "a2c2_live_kv"):
        with pytest.raises(ValueError):
            evaluation.validate_protocol(pool, invalid, 8, 42, True, 50)
    with pytest.raises(ValueError):
        evaluation.validate_protocol(pool, "spindle", 8, 43, True, 50)
    evaluation.validate_protocol(pool, "caf_vla", 8, 44, True, 50)


def test_mobile_action_arms_only_and_waypoints():
    original = np.linspace(-0.6, 0.8, 12)
    original[11] = -1
    np.testing.assert_array_equal(adapt_action(original[:7])[7:], [0, 0, 0, 0, -1])
    corrected = adapt_action(original, "12d", np.ones(6))
    np.testing.assert_allclose(corrected[:6], np.clip(original[:6] + 1, -1, 1))
    np.testing.assert_array_equal(corrected[6:], original[6:])
    with pytest.raises(ValueError):
        adapt_action(original, "7d")
    assert slot_devices("4,5,6,7") == ("4,5", "6", "7")
    with pytest.raises(ValueError):
        slot_devices("0,1,1,3")
    target = np.eye(4)
    target[0, 3] = 0.1
    result = waypoint_delta(np.eye(4), target, so3_exp_np(np.array([0, 0, np.pi / 2])))
    np.testing.assert_allclose(result, [0, 0.1, 0, 0, 0, 0], atol=1e-6)


def test_closed_loop_calibration_records_issued_actions_and_failure_strip(tmp_path):
    class Env:
        sim = None

        def __init__(self):
            self.sim = self
            self.step_count = 0

        def reset(self):
            return dict(
                robot0_eef_pos=np.array([self.step_count / 10, 0, 0]),
                robot0_eef_quat=np.array([0, 0, 0, 1]),
                robot0_gripper_qpos=np.zeros(2),
            )

        def step(self, u):
            self.step_count += 1
            return self.reset(), 0, False, {}

        def _check_success(self):
            return False

        def forward(self):
            pass

        def render(self, **kwargs):
            return np.full((256, 256, 3), self.step_count, np.uint8)

    class Slow(torch.nn.Module):
        def extract_slow_anchor_bundle(self, inputs, **kwargs):
            return dict(
                pred_norm_chunks=torch.full((1, 1, 16, 7), 2.0),
                c_text=torch.zeros(1, 2560),
                c_vis=torch.zeros(1, 2560),
            )

    rows = []
    norm = UnclippedQuantileNormalizer(np.full(11, -1), np.full(11, 1))
    result = evaluation.run_single_episode_lockstep(
        Env(),
        "Stack_D1",
        700001,
        17,
        evaluation.EvalPolicySpec("vla_cmd"),
        Slow(),
        norm,
        quantiles(),
        None,
        quantiles(),
        device="cpu",
        save_failed_dir=str(tmp_path),
        calibration_rows=rows,
    )
    assert len(rows) == 17 and result["replan_count"] == 3
    trace = json.loads((tmp_path / result["failed_trace_file"]).read_text())["trajectory"]
    assert all(step["issued_action"] == step["act_7d"] == [1.0] * 7 for step in trace)
    np.testing.assert_array_equal(rows[0][11:18], np.ones(7))
    np.testing.assert_allclose(rows[0][18], 0.1)
    with Image.open(tmp_path / result["failed_keyframe_file"]) as strip:
        assert strip.format == "PNG" and strip.size == (768, 512)
        np.testing.assert_array_equal(np.asarray(strip)[0, ::256, 0], [0, 8, 17])


def directory_link(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", 0) != 1314:
            raise
        import _winapi

        _winapi.CreateJunction(str(target), str(link))


def test_stage_nas_link_and_single_copy(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    remote = nas / "weights"
    remote.mkdir(parents=True)
    payload = remote / "shard.pt"
    payload.write_bytes(b"baseline")
    src = tmp_path / "bundle"
    src.mkdir()
    directory_link(src / "linked", remote)
    (src / "config.json").write_text("{}", encoding="utf-8")
    cache = tmp_path / "local"
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "1")
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto")
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    copies = []

    def cp(args, timeout_s, stop):
        assert args[:2] == ["nastk", "cp"]
        assert Path(args[2]) == payload.resolve() and Path(args[3]).is_absolute()
        copies.append(args)
        assert Path(args[3]).is_dir()
        shutil.copy(*args[2:])
        return 0

    monkeypatch.setattr(ckpt_io, "_run_nastk_copy", cp)
    assert ckpt_io.is_nas_path(src / "linked")
    assert not ckpt_io.is_nas_path(tmp_path / "nas2")
    with ThreadPoolExecutor(3) as pool:
        paths = list(pool.map(ckpt_io.stage_ckpt_for_load, [src] * 3))
    assert len(set(paths)) == 1 and len(copies) == 1
    staged = paths[0]
    assert (staged / "linked" / "shard.pt").read_bytes() == b"baseline"
    assert set(x.name for x in staged.iterdir()) == {"config.json", "linked"}
    (meta,) = (cache / "meta").glob("*.ready.json")
    assert not meta.is_relative_to(staged) and json.loads(meta.read_text())["used_nastk"]
    payload.write_bytes(b"updated")
    fresh = ckpt_io.stage_ckpt_for_load(src)
    assert fresh != staged and len(copies) == 2
    assert (fresh / "linked" / "shard.pt").read_bytes() == b"updated"
    monkeypatch.setenv("CAF_STAGE_CKPT", "off")
    with pytest.raises(ckpt_io.CkptStageError):
        ckpt_io.stage_ckpt_for_load(src)


def test_checkpoint_transport_failure_is_distinct(tmp_path, monkeypatch):
    source = tmp_path / "inputs"
    source.mkdir()
    (source / "file.pt").write_bytes(b"valid")
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(source))
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "1")
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(tmp_path / "local"))
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    with pytest.raises(ckpt_io.CkptStageError, match="nastk"):
        ckpt_io.stage_ckpt_for_load(source)
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(ckpt_io.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(ckpt_io, "_run_nastk_copy", lambda *a, **kw: 1)
    with pytest.raises(ckpt_io.CkptStageError, match="3 attempts"):
        ckpt_io.stage_ckpt_for_load(source)
    assert not list(tmp_path.rglob("*.ready.json"))
    assert (source / "file.pt").read_bytes() == b"valid"
    monkeypatch.delenv("CAF_LOCAL_CKPT_MAX_GB", raising=False)
    for free, expected in ((50, 30), (1000, 120)):
        monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=free * 1024**3))
        assert ckpt_io.local_cache_cap_gb(tmp_path) == expected


def test_data_mount_before_network(tmp_path):
    data = tmp_path / "DATA"
    data.mkdir()
    real = tmp_path / "dataset"
    real.mkdir()
    directory_link(data / "CAF-VLA", real)
    assert download_assets.dataset_root(data) == real.resolve()
    real.rename(tmp_path / "unavailable")
    with pytest.raises(FileNotFoundError, match="Broken"):
        download_assets.download_assets(data)


def test_slots_rank_and_local_only_environment():
    assert cluster.detect_cluster({}) == (0, None)
    assert cluster.detect_cluster({"ARNOLD_ID": "1", "MLP_ROLE_INDEX": "0", "ARNOLD_WORKER_NUM": "2"}) == (
        1,
        2,
    )
    assert cluster.detect_cluster({"MLP_ROLE_INDEX": "3", "SLURM_NODEID": "1", "MLP_WORKER_NUM": "4"}) == (
        3,
        4,
    )
    with pytest.raises(ValueError):
        cluster.detect_cluster({"ARNOLD_ID": "2", "NNODES": "2"})
    slots = [cluster.slot_env([str(i), str(i + 1)], i, {"WORLD_SIZE": "16"}) for i in (0, 2)]
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "MUJOCO_EGL_DEVICE_ID"):
        assert slots[0][key] != slots[1][key]
    assert slots[1]["CUDA_VISIBLE_DEVICES"] == "2,3" and slots[1]["MUJOCO_EGL_DEVICE_ID"] == "2"
    assert all("WORLD_SIZE" not in env and int(env["MASTER_PORT"]) > 0 for env in slots)


def test_private_delivery_and_scrubbing(tmp_path, monkeypatch):
    value = "local + /" + "a" * 14
    monkeypatch.setenv("HF_TOKEN", value)
    samples = [value, quote(value, safe=""), "hf_" + "X" * 20, "ms-" + "b" * 15, "ghp_" + "w" * 13]
    dst = tmp_path / "report.log"
    cluster.write_text(dst, " ".join(samples))
    assert not any(s in dst.read_text() for s in samples)
    assert dst.read_text().count("[redacted]") == len(samples)
    uploads = []
    api = SimpleNamespace(
        dataset_info=lambda repo: SimpleNamespace(private=False), upload_file=lambda **kw: uploads.append(kw)
    )
    digest = download_assets.sha256_file(dst)
    with pytest.raises(PermissionError):
        cluster.upload_private(api, dst, "results/metrics.json", digest)
    assert not uploads
    api.dataset_info = lambda repo: SimpleNamespace(private=True)
    api.get_paths_info = lambda *a, **kw: [SimpleNamespace(size=dst.stat().st_size, lfs={"sha256": digest})]
    with pytest.raises(IOError, match="SHA"):
        cluster.upload_private(api, dst, "results/metrics.json", "0" * 64)
    cluster.upload_private(api, dst, "results/metrics.json", digest)
    assert uploads[-1]["repo_id"] == "org/private-test-runs"


def test_verified_archive_prune_guard(tmp_path):
    root = tmp_path / "experiment"
    model = root / "slow" / "x" / "steps_7000_pytorch_model.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"weights")
    cluster.prune_slow(model, root, False)
    assert model.is_file()
    with pytest.raises(FileNotFoundError):
        cluster.prune_slow(model, root, True)
    rel = model.relative_to(root).as_posix()
    stamp = root / "cluster_queue" / "verified" / (rel + ".json")
    receipt = {"repo": "org/private-test-runs", "sha256": "0" * 64, "remote": "runs/experiment/" + rel}
    cluster.write_json(stamp, receipt)
    with pytest.raises(IOError):
        cluster.prune_slow(model, root, True)
    assert model.exists()
    cluster.write_json(stamp, {**receipt, "sha256": download_assets.sha256_file(model)})
    api = SimpleNamespace(
        dataset_info=lambda repo: SimpleNamespace(private=True),
        get_paths_info=lambda *a, **kw: [
            SimpleNamespace(size=model.stat().st_size, lfs={"sha256": "f" * 64})
        ],
    )
    with pytest.raises(IOError, match="Remote"):
        cluster.prune_slow(model, root, True, api)
    assert model.exists()
    api.get_paths_info = lambda *a, **kw: [
        SimpleNamespace(size=model.stat().st_size, lfs={"sha256": download_assets.sha256_file(model)})
    ]
    cluster.prune_slow(model, root, True, api)
    assert not model.exists()


def test_schedule_and_pilot_priority():
    jobs = list(pipeline.slow_schedule(pipeline.MG12, False))
    assert len(jobs) == len(set(jobs)) == 36
    assert all(seed == 42 for _, _, seed in jobs)
    assert len(list(pipeline.slow_schedule(["rc24"], True))) == 3
    assert [pipeline.mg_steps(n) for n in (1, 22001, 100000)] == [6000, 8251, 16000]
    assert pipeline.parse_candidates_spec("all") == pipeline.PORTFOLIO_CANDIDATES
    assert pipeline.parse_candidates_spec("V5,Base") == ("V5", "Base")
    assert pipeline.primary_candidate_for(("Base", "V5")) == "Base"
    assert pipeline.primary_candidate_for(("Base", "Dynamic")) == "Dynamic"
    assert pipeline.primary_candidate_for(pipeline.PORTFOLIO_CANDIDATES) == "Dynamic"
    scores = {name: dict.fromkeys(pipeline.CORE6_FAST, 10) for name in pipeline.CANDIDATES}
    assert len(pipeline.CANDIDATES) == 4 and "EMA-Soup" not in pipeline.CANDIDATES
    assert pipeline.PORTFOLIO_CANDIDATES == ("Dynamic", "DynamicV5", "Base", "V5")
    scores["V5"] = dict.fromkeys(pipeline.CORE6_FAST, 40)
    scores["Dynamic"] = dict.fromkeys(pipeline.CORE6_FAST, 40)
    a, b, c, *_ = pipeline.CORE6_FAST
    scores["Dynamic"][a] -= 6
    assert pipeline.select_champion(scores) == "Dynamic"
    scores["Dynamic"][a] -= 1
    assert pipeline.select_champion(scores) == "V5"
    scores["Dynamic"][a] = 39
    scores["Dynamic"][b] = scores["Dynamic"][c] = 39
    assert pipeline.select_champion(scores) == "V5"
    scores.pop("Base")
    with pytest.raises(ValueError):
        pipeline.select_champion(scores)


@pytest.mark.parametrize(
    "gpus,rc,mode,extra", [(8, "rc24", "7d", False), (16, "rc10", "12d", False), (32, "rc24", "12d", True)]
)
def test_all_pipeline_commands_match_ast(gpus, rc, mode, extra, tmp_path):
    argv = [
        "--plan",
        "--gpus",
        str(gpus),
        "--rc-mode",
        rc,
        "--rc-action-mode",
        mode,
        "--track-c",
        "--data-dir",
        str(tmp_path),
    ]
    pipeline.main(argv + (["--rc-include-csdw"] if extra else []))
    r = pipeline.Recipe(
        tmp_path, tmp_path, rc, 90000 if extra else 75000, mode, 4 if gpus == 32 else 2, "PandaOmron"
    )
    slow = r.slow("motion", 43)
    assert slow.ranks * int(slow.args[slow.args.index("--grad_accum") + 1]) * 16 == 64
    assert slow.args[slow.args.index("--resume_save_every_steps") + 1] == "2000"
    assert r.fast("Base", 43, tmp_path).args.count("120000") == 2
    nw = r.fast("Dynamic", 42, tmp_path, no_wrist=True)
    assert "--no_wrist_vis" in nw.args and nw.args[nw.args.index("--visual_readout_mode") + 1] == "regime_split_gated"
    ug = r.fast("Dynamic", 42, tmp_path, ungated=True)
    assert ug.args[ug.args.index("--mode") + 1] == "ungated" and "--no-bounded_free_head" in ug.args
    with pytest.raises(ValueError, match="unknown option"):
        cluster.check_cli(replace(slow, args=(*slow.args, "--typo")))
    with pytest.raises(ValueError):
        r.fast("Base", 43, tmp_path, peak=True)
    with pytest.raises(ValueError):
        r.evaluate("a2c2", tmp_path / "result.json", weights=tmp_path / "peak_1.pt")
    mg = replace(r, task="Stack_D1", mode="7d", width=2)
    assert mg.shared_seed(44) == 42
    ev = mg.evaluate("caf_vla", tmp_path / "result.json", seed=42, weights=tmp_path / "fast_final.pt", eval_seed=44)
    assert ev.args[ev.args.index("--slow_seed") + 1] == "42"
    assert ev.args[ev.args.index("--model_seed") + 1] == "42"
    assert ev.args[ev.args.index("--eval_seed") + 1] == "44"
    assert "--unlock_test_pool" in ev.args


def test_frozen_seed_catalog(tmp_path):
    from scripts.generate_seed_pools import generate_seed_pools
    from caf_vla.eval_parallel import SEED_POOLS

    generate_seed_pools(tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 7
    all_seeds = set()
    for path in sorted(tmp_path.glob("*.json")):
        pool = path.stem.removesuffix("_seeds")
        first, last = SEED_POOLS[pool]
        rows = json.loads(path.read_text())
        assert len(rows) == (12 if pool.startswith("mg") else 24)
        assert all(seeds == list(range(first, last + 1)) for seeds in rows.values())
        assert not set(range(first, last + 1)) & all_seeds
        all_seeds.update(range(first, last + 1))


def test_episode_summary_and_companion_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "require_space", lambda *_: None)
    sync = cluster.HuggingFaceResultsSync(tmp_path, "trial", enabled=False)
    r = pipeline.Recipe(tmp_path, tmp_path, "Stack_D1", 6000, "7d", 2, "Panda")
    calls = []
    for model in [r.ckpt("motion"), r.ckpt("cmd"), r.ckpt("csdw"), r.spindle / "Panda.pt"]:
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"model")

    def simulated(cmd):
        cluster.check_cli(cmd)
        calls.append(cmd)
        opts = cmd.args

        def path(key):
            return Path(opts[opts.index(key) + 1])

        if "--out_json" in opts:
            artifact = path("--out_json")
            if "--pool" not in opts:
                cluster.write_json(artifact, {"diagnostic": True})
                return
            pool = opts[opts.index("--pool") + 1]
            first = evaluation.SEED_POOLS[pool][0]
            total = 25
            if pool.endswith("dev50"):
                j = int(artifact.stem.split("_")[-1])
                total = 50 if j == 4 else j
            if pool.endswith("locked_blind50"):
                assert "peak_" not in str(opts)
                assert "--unlock_test_pool" in opts
            pk_val = opts[opts.index("--policy_kind") + 1]
            rf_cfg = None
            if pk_val in ("caf_vla", "caf_stale", "cmd_fresh", "cmd_stale"):
                stem = artifact.stem
                rf_cfg = {
                    "use_wrist_vis": stem != "no_wrist",
                    "mode": "ungated" if stem == "ungated" else "dual_gated_e2e",
                    "visual_readout_mode": "regime_split_gated",
                    "free_bound_std": None if stem == "ungated" else [1.0] * 6,
                    "use_motion_shortfall": stem != "no_shortfall",
                }
            cluster.write_json(
                artifact,
                {
                    "episodes": [dict(ep_seed=first + i, task=r.task, success=i < total) for i in range(50)],
                    "model_seed": int(opts[opts.index("--model_seed") + 1]),
                    "eval_seed": int(opts[opts.index("--eval_seed") + 1]) if "--eval_seed" in opts else int(opts[opts.index("--model_seed") + 1]),
                    "exec_horizon": int(opts[opts.index("--exec_horizon") + 1]),
                    "policy_kind": pk_val,
                    "use_csdw_weights": "--expect_csdw" in opts,
                    "interventions": {
                        "force_anchor_wrist": "--force_anchor_wrist" in opts,
                        "force_anchor_proprio": "--force_anchor_proprio" in opts,
                    },
                    "resolved_fast_cfg": rf_cfg,
                    "pool": pool,
                    "allow_tf32": False,
                    "smoke_run": False,
                    "num_inference_timesteps": 4,
                    "pooled_sr": total / 50,
                    "per_task": {r.task: {}},
                    **(
                        {"fast_ckpt_sha256": cluster.sha256_file(path("--fast_ckpt"))}
                        if "--fast_ckpt" in opts
                        else {}
                    ),
                },
            )
            if "space_style" in opts and "--space_calib_json" not in opts:
                cluster.write_json(artifact.with_suffix(".space_calib.json"), {"calibration": True})
        elif "--out_h5" in opts:
            artifact = path("--out_h5")
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"features")
            if artifact.suffix == ".npy":
                cluster.write_json(artifact.with_suffix(".json"), {"complete": True})
            else:
                cluster.write_json(artifact.with_suffix(".c1.json"), {"c1_evaluated": True})
        else:
            folder = path("--output_dir")
            folder.mkdir(parents=True, exist_ok=True)
            if "--save_peak10_milestones" in opts:
                prefix = "fast_" if cmd.module == "caf_vla.train_stage2_fast" else ""
                for index in range(9):
                    (folder / f"{prefix}peak_{index}.pt").write_bytes(b"peak")
            if cmd.module == "caf_vla.train_stage2_fast":
                (folder / "fast_final.pt").write_bytes(b"final")
                cluster.write_json(folder / "STAGE2_COMPLETE.json", {"final_ckpt": "fast_final.pt"})
            elif cmd.module == "caf_vla.a2c2_adapter":
                (folder / "final.pt").write_bytes(b"final")
            else:
                raise AssertionError(cmd.module)

    pipeline.benchmark(r, "V5", False, False, sync, simulated)
    assert len([c for c in calls if "--save_peak10_milestones" in c.args]) == 0
    assert len([c for c in calls if "--pool" in c.args and "mg12_dev50" in c.args]) == 0
    assert len([c for c in calls if "--pool" in c.args and "mg12_confirm50" in c.args]) == 0
    assert (r.out / "main" / "space_style.space_calib.json").is_file()
    assert (r.out / "main" / "caf_stale.json").is_file()
    assert (r.out / "main" / "caf_stale_full.json").is_file()
    assert (r.out / "main" / "caf_stale_trained.json").is_file()
    assert (r.out / "main" / "cmd_fresh.json").is_file()
    assert (r.out / "main" / "cmd_stale_full.json").is_file()
    assert (r.out / "main" / "cmd_stale_trained.json").is_file()
    assert (r.out / "main" / "cand_V5_s42.json").is_file()
    assert (r.out / "main" / "cand_V5_s43.json").is_file()
    assert (r.out / "main" / "cand_V5_s44.json").is_file()
    pipeline.summarize(tmp_path, [r.task], "V5", False)
    summary = cluster.read_json(tmp_path / "summary.json")["mg12"]
    assert summary["caf_mean"] == 0.5 and summary["caf_std"] == 0
    assert summary["final"]["no_wrist"]["paired_95"] == [0.0, 0.0]
    assert summary["final"]["no_wrist"]["paired_95_caf42_minus_method"] == [0.0, 0.0]
    assert summary["final"]["no_wrist"]["paired_95_fixed_models_seedmean_minus_method"] == [0.0, 0.0]
    assert summary["seed_scope"] == "primary_3train_3eval_seeds_nonprimary_seed42"
    assert summary["stale_ablation_scope"] == "both_ood_interventions_and_trained_stale_2x2"
    assert summary["final"]["caf_stale"]["macro"] == 0.5
    assert summary["final"]["caf_stale_full"]["macro"] == 0.5
    assert summary["final"]["caf_stale_trained"]["macro"] == 0.5
    assert summary["final"]["cmd_fresh"]["macro"] == 0.5
    assert summary["final"]["cmd_stale_full"]["macro"] == 0.5
    assert summary["final"]["cmd_stale_trained"]["macro"] == 0.5
    assert "companion" not in summary
    assert not list((tmp_path / "features").rglob("*.h5"))
    assert len(list(r.out.rglob("*.pt"))) == 9
    calls.clear()
    pipeline.benchmark(r, "V5", False, False, sync, simulated)
    assert not calls
    with pytest.raises(ValueError, match="method roster"):
        pipeline.summarize(tmp_path, [r.task, "Square_D2"], "V5", False)
    report_path = r.out / "main/cand_V5_s43.json"
    bad = cluster.read_json(report_path)
    bad["episodes"][0]["ep_seed"] = 9999
    cluster.write_json(report_path, bad)
    with pytest.raises(ValueError, match="episode roster"):
        pipeline.summarize(tmp_path, [r.task], "V5", False)
    for path in (r.out / "cand/V5/fast_final.pt", r.out / "a2c2/final.pt"):
        path.unlink()
    pipeline.benchmark(r, "V5", False, False, sync, simulated)
    assert sum(c.module == "caf_vla.a2c2_adapter" for c in calls) == 1
    assert sum(c.module == "caf_vla.train_stage2_fast" for c in calls) == 1
    assert sum(c.module == "caf_vla.cache_builder" for c in calls) == 3
    pipeline.summarize(tmp_path, [r.task], "V5", False)
    run = pipeline.CompletedCommands(r, simulated)
    wrist = list(r.caches("motion"))[1]
    run(wrist)
    metadata = r.cache_dir("motion", 42) / "wrist.json"
    assert run.ready(wrist)
    metadata.unlink()
    assert not run.ready(wrist)
    run(wrist)
    assert metadata.is_file()


def test_completed_slow_retires_interrupted_slot(tmp_path):
    import numpy as np
    from caf_vla import geometry as geom

    recipe = pipeline.Recipe(tmp_path, tmp_path, "Stack_D1", 6000, "7d", 2, "Panda")
    msha = "b" * 64
    cluster.write_json(recipe.pack / "manifest.json", {"manifest_sha256": msha})
    stats_doc = {
        "schema_version": 63,
        "manifest_sha256": msha,
        "robot_names": ["Panda"],
        "include_robot_id": True,
        "state_dim": 12,
        "u6_norm": geom.ZScoreNormalizer.fit(np.zeros((8, 6), dtype=np.float32)).to_dict(),
        "dm6_norm": geom.ZScoreNormalizer.fit(np.ones((8, 6), dtype=np.float32)).to_dict(),
        "eef_pos_norm": geom.ZScoreNormalizer.fit(np.zeros((8, 3), dtype=np.float32)).to_dict(),
        "grip_norm_by_robot": {"Panda": geom.ZScoreNormalizer.fit(np.zeros((8, 2), dtype=np.float32)).to_dict()},
    }
    stats_doc["normalizer_sha256"] = geom.compute_normalizer_sha256(stats_doc)
    cluster.write_json(recipe.pack / "fit_stats_singletask.json", stats_doc)
    folder = recipe.slow_dir("cmd")
    slot = folder / ".resume-partial"
    slot.mkdir(parents=True)
    (slot / ".caf_staging").write_text(slot.name)
    (slot / "partition.pt").write_bytes(b"partial")
    ckpt = recipe.ckpt("cmd")
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"final")
    cluster.write_json(
        folder / "TRAINING_COMPLETE.json",
        dict(successful_steps=6000, max_steps=6000, target_type="cmd", seed=42, allow_tf32=False,
             use_csdw_weights=False, smoke_run=False, manifest_sha256=msha,
             normalizer_sha256=stats_doc["normalizer_sha256"],
             final_ckpt_sha256=download_assets.sha256_file(ckpt)),
    )
    sync = cluster.HuggingFaceResultsSync(tmp_path, "trial", enabled=False)
    pipeline.train_slow(recipe, "cmd", 42, sync, lambda _: pytest.fail("Unexpected retraining"))
    assert not slot.exists() and ckpt.read_bytes() == b"final"


def test_space_guard_and_command_provenance(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=30 * (1024**3)))
    with pytest.raises(RuntimeError, match="Insufficient"):
        cluster.require_space(tmp_path, 60)
    cluster.require_space(tmp_path, 30)
    r = pipeline.Recipe(tmp_path, tmp_path, "rc24", 75000, "12d", 4, "PandaOmron")
    cmd = r.slow("motion", 43)
    argv = cmd.argv({"MASTER_PORT": "43210"})
    assert "--standalone" in argv and "--nnodes=1" in argv and "--nproc_per_node=4" in argv
    assert not any(arg.startswith("--master_port") for arg in argv)
    invalid = replace(cmd, args=tuple("invalid" if v == "motion" else v for v in cmd.args))
    with pytest.raises(ValueError, match="invalid choice"):
        cluster.check_cli(invalid)
    for scenario in (["--local-only", "--prune-archived-slow"], ["--mg-only", "--track-c"]):
        with pytest.raises(SystemExit):
            pipeline.parse_args(scenario)


def test_environment_contract_and_revision_pins():
    import yaml

    root = cluster.ROOT
    project = (root / "pyproject.toml").read_text(encoding="utf-8")
    setup = (root / "scripts/setup_uv.sh").read_text(encoding="utf-8")
    runner = (root / "scripts/run_pipeline.sh").read_text(encoding="utf-8")
    assert '"accelerate>=1.9.0,<2"' in project
    assert 'Version(accelerate.__version__) >= Version("1.9.0")' in setup
    assert "CSDW.git@828882ecf97682e93c56505df883756d3f57a344#subdirectory=code" in project
    assert "sam3.git@8a0d491a3db545df8ef4a72893a01dbb5de8a33d" in project
    assert '"torch==2.8.0+cu129"' in project and '"torchvision==0.23.0+cu129"' in project
    assert "SETUP_ENVS:-train,mg,rc}" in setup and "--track-c)" in setup
    assert 'https://download.pytorch.org/whl/${CAF_TORCH_CUDA}' in setup
    assert "CAF_PRUNE_ARCHIVED_SLOW" in runner and "--prune-archived-slow" in runner
    assert "CAF_RUA_SERVER_PYTHON" in runner and ".venv_rua/bin/python" in runner
    for key in ("git_heads", "packages", "cuda_tag"):
        assert key in setup and key in runner
    for suffix in ("", "_4gpu"):
        config = root / "configs" / f"accelerate_zero2{suffix}.yaml"
        assert yaml.safe_load(config.read_text(encoding="utf-8"))["mixed_precision"] == "bf16"


@pytest.mark.parametrize("tag", ["cu124", "cu126", "cu128", "cu129"])
def test_cuda_build_preflight(monkeypatch, tag):
    from scripts.egl_preflight import verify_torch_build

    monkeypatch.delenv("CAF_TORCH_CUDA", raising=False)
    if tag != "cu129":
        monkeypatch.setenv("CAF_TORCH_CUDA", tag)
    pytorch, vision = ("2.6.0", "0.21.0") if tag == "cu124" else ("2.8.0", "0.23.0")
    runtime = SimpleNamespace(__version__=pytorch + "+" + tag, version=SimpleNamespace(cuda="12." + tag[-1]))
    camera = SimpleNamespace(__version__=vision + "+" + tag)
    verify_torch_build(runtime, camera)
    runtime.version.cuda = "11.8"
    with pytest.raises(AssertionError):
        verify_torch_build(runtime, camera)
    monkeypatch.setenv("CAF_TORCH_CUDA", "cpu")
    with pytest.raises(ValueError):
        verify_torch_build(runtime, camera)


def test_model_lfs_inventory_and_offline_checksums(tmp_path):
    folder = tmp_path / download_assets.QWEN
    folder.mkdir()
    (folder / "config.json").write_bytes(b"{}")
    names = ["model-1.safetensors", "model-2.safetensors"]
    index = folder / "model.safetensors.index.json"
    cluster.write_json(index, {"weight_map": dict(zip(("a", "b"), names))})
    entries = []
    for name in names:
        shard = folder / name
        shard.write_bytes(name.encode())
        digest = download_assets.sha256_file(shard)
        lfs = {"sha256": digest} if not entries else SimpleNamespace(sha256=digest)
        entries.append(SimpleNamespace(path=name, lfs=lfs))
    revision = download_assets.sha256_file(index)

    def tree(repo, **options):
        assert repo == "model"
        assert options == dict(expand=True, recursive=True, revision=revision)
        return iter(entries)

    api = SimpleNamespace(list_repo_tree=tree)
    receipt = folder / "verified_model_sha256.json"
    download_assets.verify_model(folder, "model", api, revision)
    saved = cluster.read_json(receipt)
    assert saved["revision"] == revision and saved["files"][names[0]] == entries[0].lfs["sha256"]
    download_assets.verify_model(folder, "model")
    shard.write_bytes(b"x" * len(name))
    for args in ((), (api, revision)):
        with pytest.raises(ValueError, match="checksum"):
            download_assets.verify_model(folder, "model", *args)
    assert cluster.read_json(receipt) == saved
    shard.write_bytes(name.encode())
    entries[-1].lfs = None
    with pytest.raises(ValueError, match="Missing LFS"):
        download_assets.verify_model(folder, "model", api, revision)
    entries.pop()
    with pytest.raises(ValueError, match="Remote shard"):
        download_assets.verify_model(folder, "model", api, revision)
    (folder / "config.json").write_bytes(b'{"tampered": true}')
    with pytest.raises(ValueError, match="checksum"):
        download_assets.verify_model(folder, "model")
    receipt.unlink()
    with pytest.raises(FileNotFoundError, match="verified model SHA-256 receipt"):
        download_assets.verify_model(folder, "model")
    (folder / "config.json").write_bytes(b"{not-json")
    with pytest.raises(ValueError, match="Invalid config.json"):
        download_assets.check_model(folder)


def test_assets_filter_checksum_and_gated_dependency(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    data = tmp_path / "DATA"
    data.mkdir()
    (data / download_assets.RESNET).write_bytes(b"test")

    def snapshot(**kwargs):
        calls.append(kwargs)
        if kwargs["repo_id"] == "facebook/sam3":
            error = PermissionError()
            error.response = SimpleNamespace(status_code=403)
            raise error

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(download_assets, "verify_raw", lambda raw: None)
    revision = download_assets.sha256_file(data / download_assets.RESNET)
    api = SimpleNamespace(
        model_info=lambda repo: SimpleNamespace(sha=revision),
        dataset_info=lambda repo: SimpleNamespace(sha="ds_" + revision),
    )
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    checks = []
    monkeypatch.setattr(download_assets, "verify_model", lambda *args: checks.append(args))
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "0")
    monkeypatch.setattr(
        download_assets,
        "sha256_file",
        lambda path: download_assets.RESNET_SHA256 if path.name == download_assets.RESNET else download_assets.VLACT_SHA256,
    )
    download_assets.download_assets(data, include_sam3=True)
    assert calls[0]["repo_type"] == "dataset" and calls[0]["allow_patterns"] == ["raw_datasets/**"]
    assert all(c["max_workers"] == 6 for c in calls)
    assert len(calls) == 5
    pinned = {call["repo_id"] for call in calls if call.get("revision") == revision}
    assert pinned == {"Qwen/" + download_assets.QWEN, "Haodong082399/" + download_assets.RUA}
    assert {item[1] for item in checks} == pinned
    assert all(item[2:] == (api, revision) for item in checks)
    raw = data / "CAF-VLA" / "raw_datasets"
    _make_full_manifest_dir(raw)
    verified = []
    monkeypatch.setattr(download_assets, "verify_raw", verified.append)
    calls.clear()
    download_assets.download_assets(data, skip_rua=True)
    assert verified == [raw.resolve()]
    assert not any(call.get("repo_type") == "dataset" for call in calls)
    assert all(download_assets.RUA not in call["repo_id"] for call in calls)
    monkeypatch.setattr(download_assets, "sha256_file", lambda _: "wrong")
    with pytest.raises(ValueError, match="VLAct"):
        download_assets.download_assets(data, offline=True)


def test_rua_service_boundaries(monkeypatch, tmp_path):
    from caf_vla.rua_adapter import validate_episode, server_python
    from caf_vla.robocasa_adapter import task_success

    monkeypatch.delenv("CAF_RUA_SERVER_PYTHON", raising=False)
    with pytest.raises(RuntimeError, match="serving interpreter"):
        server_python()
    monkeypatch.setenv("CAF_RUA_SERVER_PYTHON", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError):
        server_python()
    assert not task_success(SimpleNamespace(_check_success=lambda: {"task": False}))
    assert task_success(SimpleNamespace(_check_success=lambda: np.bool_(True)))
    trial = dict(success=False, verdict={"success": False}, end="turn_limit", step=42, errors=[])
    validate_episode(trial, True)
    for change in (
        dict(end="error"),
        dict(end="gateway_error"),
        dict(step=None),
        dict(errors=["exception"]),
        dict(verdict={}),
        dict(verdict={"failure": True, "success": False}),
    ):
        with pytest.raises(RuntimeError):
            validate_episode({**trial, **change}, True)
    with pytest.raises(RuntimeError):
        validate_episode(trial, False)


def test_archive_batches_and_verification(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "local placeholder")
    sync = cluster.HuggingFaceResultsSync(tmp_path, "trial")
    committed = []
    batch_sizes = []
    entries = {}
    api = SimpleNamespace(
        dataset_info=lambda _: SimpleNamespace(private=True),
        get_paths_info=lambda _, paths, **kw: [entries[p] for p in reversed(paths)],
        create_commit=lambda **kw: committed.append(kw["operations"]),
        upload_file=lambda **kw: committed.append([kw]),
    )

    def deliver(cmd, input, **kw):
        assert "local placeholder" not in str(cmd)
        rows = [(Path(p), remote, digest) for p, remote, digest in json.loads(input)]
        batch_sizes.append(len(rows))
        for p, remote, digest in rows:
            entries[remote] = SimpleNamespace(path=remote, size=p.stat().st_size, lfs={"sha256": digest})
        cluster.upload_batch(api, rows)

    monkeypatch.setattr(subprocess, "run", deliver)
    folder = tmp_path / "results"
    for j in range(70):
        cluster.write_json(folder / f"{j}.json", {"success": True})
    cluster.write_json(folder / "server_logs" / "skip.json", {"skip": True})
    sync.archive(folder)
    sync.archive(folder)
    assert batch_sizes == [64, 6] and sum(map(len, committed)) == 70
    sync.finish()
    report = cluster.read_json(tmp_path / "DELIVERY_RECEIPT.json")
    assert len(report["verified"]) == 73 and report["complete"] and not report["pending"]


@pytest.mark.parametrize("other", [(1, 1, 0), (-1, -1, 0), (0, 0, 0), (1, 1, 1e-8)])
def test_spindle_rejects_degenerate_columns_before_normalization(other):
    x = torch.tensor(unit_state())
    x[3:6] = torch.tensor([1, 1, 0])
    x[6:9] = torch.tensor(other)
    with pytest.raises(ValueError, match="rotation columns"):
        sp.rotation_matrix(x)
    x[3:6] = 0
    x[6:9] = torch.tensor([1, 0, 0])
    with pytest.raises(ValueError, match="rotation columns"):
        sp.rotation_matrix(x)


def test_a2c2_shuffled_anchors_sample_forward_within_episode():
    lengths = [2, 5, 24, 8]
    ends = np.cumsum(np.asarray(lengths) - 1)
    batches = a2.anchor_batches(lengths, np.random.default_rng(42), batch_size=8)
    reference = np.random.default_rng(42)
    for _ in range(2):
        order = reference.permutation(ends[-1])
        for start in range(0, len(order), 8):
            anchor, offset, current = next(batches)
            np.testing.assert_array_equal(anchor, order[start : start + 8])
            stop = ends[np.searchsorted(ends, anchor, side="right")]
            np.testing.assert_array_equal(offset, reference.integers(np.minimum(16, stop - anchor)))
            np.testing.assert_array_equal(current, anchor + offset)
            assert (anchor <= current).all() and (current < stop).all()
        assert len(anchor) == 3


def test_a2c2_clip_precedes_optimizer_and_rejects_nonfinite_gradient():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    a2.optimizer_step(model, optimizer, (model.weight * 100).sum())
    assert model.weight.item() == pytest.approx(-10.0)
    optimizer.zero_grad(set_to_none=True)
    before = model.weight.detach().clone()
    with pytest.raises(RuntimeError, match="non-finite"):
        a2.optimizer_step(model, optimizer, (model.weight - before).sqrt().sum())
    torch.testing.assert_close(before, model.weight)


def test_evaluation_csdw_smoke_and_precision_isolation(tmp_path):
    evaluation.validate_protocol("smoke", "vla_cmd", 8, 42, False, 1, smoke=True, expect_csdw=True)
    for kind in ("a2c2", "spindle", "caf_vla"):
        with pytest.raises(ValueError, match="CSDW"):
            evaluation.validate_protocol("dev", kind, 8, 42, False, 1, expect_csdw=True)
        for pool in evaluation.LOCKED_TEST_POOLS:
            with pytest.raises(PermissionError, match="Smoke"):
                evaluation.validate_protocol(pool, kind, 8, 42, True, 50, smoke=True)
            with pytest.raises(PermissionError, match="Smoke"):
                evaluation.validate_compensation_checkpoint({"smoke_run": True, "final": True}, pool, kind)
    assert evaluation.get_disjoint_seed_pool("smoke", 1) == [800000]
    fields = {"allow_tf32": False, "anchor_allow_tf32": False, "wrist_allow_tf32": False}
    evaluation.validate_fast_precision(fields)
    for key in fields:
        for changed in (True, None, 0):
            with pytest.raises(ValueError, match=key):
                evaluation.validate_fast_precision({**fields, key: changed})
    path = tmp_path / "model.pt"
    for steps, tf32, online_steps in ((4, True, 4), (4, False, 8), (8, False, 8), (None, False, 4)):
        torch.save(
            dict(
                num_inference_timesteps=steps,
                allow_tf32=tf32,
                smoke_run=False,
                final=True,
                seed=42,
                global_step=10,
                total_steps=10,
            ),
            path,
        )
        with pytest.raises(ValueError, match="Euler"):
            a2.A2C2Adapter.load(path, "pack", "slow", "cpu", num_inference_timesteps=online_steps)
    for bad_meta in (
        dict(num_inference_timesteps=4, allow_tf32=False, smoke_run=False, final=True, seed=43, global_step=10, total_steps=10),
        dict(num_inference_timesteps=4, allow_tf32=False, smoke_run=False, final=True, seed=42, global_step=8, total_steps=10),
    ):
        torch.save(bad_meta, path)
        with pytest.raises(PermissionError, match="final"):
            a2.A2C2Adapter.load(path, "pack", "slow", "cpu", num_inference_timesteps=4)
    torch.save({"smoke_run": True, "final": True}, path)
    with pytest.raises(PermissionError, match="Smoke"):
        sp.Spindle.load(path, "Panda", "slow", "cpu", forbid_smoke=True)
    with pytest.raises(PermissionError, match="smoke"):
        a2.A2C2Adapter.load(path, "pack", "slow", "cpu", num_inference_timesteps=4, forbid_smoke=True)


def test_track_c_freezes_causal_waypoints_and_pads_zero_motion(monkeypatch):
    from caf_vla.rua_adapter import CausalArm, build_plan_from_waypoints

    norm = quantiles()
    poses = np.tile(np.eye(4), (6, 1, 1))
    poses[:, 0, 3] = np.arange(6) ** 2 / 100
    poses[2:, :3, :3] = so3_exp_np(np.array([0, 0, 0.1]))
    grips = [-1, 0, 1, 0, -1]
    basis = so3_exp_np(np.array([0, 0, np.pi / 2]))
    plan = build_plan_from_waypoints(poses, grips, basis, norm)
    decoded = norm.unnormalize(plan[:, :6])
    np.testing.assert_allclose(decoded[:5, 1], np.diff(poses[:, 0, 3]), atol=1e-7)
    np.testing.assert_allclose(decoded[1, 5], 0.1, atol=1e-7)
    np.testing.assert_allclose(decoded[5:], 0, atol=1e-7)
    np.testing.assert_array_equal(plan[:5, 6], grips)
    arm = CausalArm(None, {"dm_norm": norm}, None, SimpleNamespace(cfg=SimpleNamespace(zero_vlm_ctx=True)),
                    SimpleNamespace(sigma=np.ones(6)))
    for i in range(8):
        offered = poses if i == 0 else poses[::-1]
        h, row = arm.advance_plan(offered, grips, basis, i)
        assert h == i and arm.anchor == 0
        np.testing.assert_array_equal(row, plan[i])
        np.testing.assert_array_equal(arm.plan, plan)
    h, row = arm.advance_plan(poses[::-1], 1.0, basis, 8)
    assert h == 0 and arm.anchor == 8 and not np.array_equal(row, plan[0])
    ids = ["GPU-0000000" + str(i) + "-0000-0000-0000-000000000000" for i in range(4)]
    monkeypatch.setenv("CAF_GPU_UUID_MAP", json.dumps({key: i for i, key in enumerate(ids)}))
    assert slot_devices(",".join(ids)) == ("0,1", "2", "3")


def test_robocasa_replay_motion_and_reject_all_fail(monkeypatch):
    from caf_vla import robocasa_adapter as rc
    from scripts.audit_robocasa_base import recommended_mode, summarize

    class Sim:
        def __init__(self):
            self.sim = self.data = self
            self.model = SimpleNamespace(
                joint_names=("base0_joint_torso_height",),
                body_names=("robot0_base", "mobilebase0_base"),
            )
            self.steps = 0

        def get_body_xpos(self, name):
            assert name == "mobilebase0_base"
            return np.array([0.03, 0.04, 0.5]) * self.steps

        def get_body_xmat(self, name):
            assert name == "mobilebase0_base"
            return so3_exp_np(np.array([0, 0, 0.4 - 0.1 * self.steps]))

        def get_joint_qpos(self, name):
            assert name == "base0_joint_torso_height"
            return 0.1 + self.steps * 0.02

        def step(self, action):
            self.steps += int(action[11] > 0)

        def _check_success(self):
            return self.steps >= 1

        def close(self):
            pass

    class Episode(dict):
        attrs = {"ep_meta": json.dumps({"lang": "close"})}
        name = "demo_0"

    group = Episode(actions=np.ones((2, 12)), states=np.zeros((2, 1)))
    monkeypatch.setattr(rc, "replay_env", lambda *args: Sim())
    monkeypatch.setattr(rc, "reset_episode", lambda *args: None)
    row = rc.paired_replay(None, group, 42)
    summary = summarize([row])
    assert summary["motion"]["12d"] == pytest.approx(
        {"max_xy_m": 0.1, "max_yaw_rad": 0.2, "max_torso_delta": 0.04}
    )
    assert summary["motion"]["7d"] == pytest.approx(
        {"max_xy_m": 0.0, "max_yaw_rad": 0.0, "max_torso_delta": 0.0}, abs=1e-14
    )
    assert recommended_mode({"CloseDrawer": summary}) == "12d"
    with pytest.raises(RuntimeError, match="Inconclusive 12D replay.*OpenDrawer"):
        recommended_mode({"CloseDrawer": summary, "OpenDrawer": {**summary, "full_success": 0}})


def test_robocasa_registry_order_and_manual_camera_contract(monkeypatch):
    from caf_vla import robocasa_adapter as rc

    names = [f"demo_{i}" for i in range(50)]
    mask = {"mask/50_demos": np.asarray(names[::-1], dtype="S20"), "data": names}
    assert rc.human_demo_keys(mask) == names
    mask["mask/50_demos"][0] = b"demo_bad"
    mask["data"] = names + ["demo_bad"]
    with pytest.raises(ValueError, match="integer"):
        rc.human_demo_keys(mask)
    with pytest.raises(ValueError, match="perturbation"):
        evaluation._make_eval_env_from_manifest({}, "CloseDrawer", env_perturb={"kp_scale": 0.9})
    monkeypatch.setitem(sys.modules, "robocasa", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "robosuite", SimpleNamespace(make=lambda **kwargs: kwargs))
    controllers = SimpleNamespace(load_composite_controller_config=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "robosuite.controllers", controllers)
    for offscreen in (True, False):
        kwargs = evaluation._make_eval_env_from_manifest({}, "CloseDrawer", seed=7, offscreen=offscreen).env
        assert kwargs["has_offscreen_renderer"] is offscreen and kwargs["use_camera_obs"] is False
        assert kwargs["renderer"] == "mujoco" and kwargs["has_renderer"] is False
        assert kwargs["layout_and_style_ids"] == [rc.TEST_LAYOUTS[2]] and kwargs["seed"] == 7
        assert kwargs["controller_configs"] == {"controller": None, "robot": "PandaOmron"}
        assert kwargs["obj_instance_split"] == "B" and kwargs["camera_names"] == list(rc.RC_CAMERAS)
    cal_kwargs = evaluation._make_eval_env_from_manifest({}, "CloseDrawer", seed=7, offscreen=False, purpose="calibration").env
    assert cal_kwargs["obj_instance_split"] == "A"
    assert cal_kwargs["layout_and_style_ids"] == [rc.CALIBRATION_LAYOUTS[2]]
    model = SimpleNamespace(site_names=("robot0_right_center",), site_name2id=lambda name: 0)
    data = SimpleNamespace(site_xpos=np.array([[2.0, 0.0, 0.0]]), site_xmat=np.eye(3).reshape(1, 9))
    world = {"robot0_eef_pos": np.array([3, 0, 0]), "robot0_eef_quat": np.array([0, 0, 0, 1])}
    wrapped = evaluation.LocalRobotEnv(
        SimpleNamespace(sim=SimpleNamespace(model=model, data=data), _get_observations=lambda force_update: world)
    )
    np.testing.assert_array_equal(wrapped._get_observations(force_update=True)["robot0_eef_pos"], [1, 0, 0])
    book = evaluation.SubStageBookkeeper("CloseDrawer")
    book.update(None, {}, True)
    assert book.flags["grasped"] is False
    assert evaluation.grasp_rate("CloseDrawer", [{"substages": book.flags}]) is None
    assert evaluation.grasp_rate("Stack_D1", [{"substages": {"grasped": True}}]) == 1.0


def test_robocasa_12d_realized_control_modes_and_trace(tmp_path):
    class Env:
        def __init__(self):
            self.sim = self
            self.actions = []

        def get_ep_meta(self):
            return {"lang": "close drawer"}

        def reset(self):
            return dict(
                robot0_eef_pos=np.zeros(3), robot0_eef_quat=np.array([0, 0, 0, 1]),
                robot0_gripper_qpos=np.zeros(2),
            )

        def step(self, action):
            self.actions.append(action.copy())
            return self.reset(), 0, False, {}

        def _check_success(self):
            return False

        def forward(self):
            pass

        def render(self, **kwargs):
            return np.zeros((256, 256, 3), np.uint8)

    class Slow(torch.nn.Module):
        def extract_slow_anchor_bundle(self, inputs, **kwargs):
            plan = torch.zeros(1, 1, 16, 12)
            plan[0, 0, :3, 11] = torch.tensor([-1, 0, 1])
            plan[0, 0, :, 6:11] = torch.tensor([-1, 0.2, 0.3, 0.4, 0.5])
            return dict(pred_norm_chunks=plan, c_text=torch.zeros(1, 2560), c_vis=torch.zeros(1, 2560))

    class Fast(torch.nn.Module):
        cfg = SimpleNamespace(cond_in_dim=39, use_gripper_head=False)
        mode = "proprio_only"

        def forward(self, **kwargs):
            return {"r_mix_std": torch.full((1, 6), 0.5)}

        def compose_command(self, nominal, output, scale, clip_bounds):
            return nominal + output["r_mix_std"] * scale

    env = Env()
    result = evaluation.run_single_episode_lockstep(
        env, "CloseDrawer", 800000, 3, evaluation.EvalPolicySpec("caf_vla", rc_action_mode="12d"), Slow(),
        UnclippedQuantileNormalizer(np.full(11, -1), np.full(11, 1)), quantiles(),
        UnclippedQuantileNormalizer(np.full(2, -1), np.full(2, 1)), quantiles(),
        b1=SimpleNamespace(predict_np=lambda dm: np.full_like(dm, 0.1)), fast_model=Fast(),
        residual_scale=SimpleNamespace(sigma=np.ones(6)), robot_name="PandaOmron", robot_names=("PandaOmron",),
        device="cpu", save_failed_dir=str(tmp_path),
    )
    actions = np.stack(env.actions)
    nominal = actions.copy()
    nominal[:, :6] = 0.1
    nominal[2, :6] = 0.0
    expected = adapt_action(nominal, "12d", np.full((3, 6), 0.5))
    np.testing.assert_allclose(expected, actions)
    np.testing.assert_allclose(actions[:, :6], np.repeat([[0.6], [0.6], [0.0]], 6, axis=1))
    np.testing.assert_allclose(actions[:, 6:11], np.tile([-1, 0.2, 0.3, 0.4, 0.5], (3, 1)))
    np.testing.assert_array_equal(actions[:, 11], [-1, 0, 1])
    trace = json.loads((tmp_path / result["failed_trace_file"]).read_text())["trajectory"]
    for step, action in zip(trace, actions, strict=True):
        np.testing.assert_allclose(step["act_7d"], action[:7])
        np.testing.assert_allclose(step["issued_action"], action)


def test_protocol_commands_and_numeric_preflight(tmp_path, capsys):
    mg = pipeline.Recipe(tmp_path, tmp_path, "Stack_D1", 6000, "7d", 2, "Panda")
    rc = replace(mg, task="rc24", robot="PandaOmron")
    for r in (mg, rc):
        for kind in ("cmd", "motion"):
            cmd = next(r.caches(kind))
            assert ("--skip_c1" in cmd.args) == r.rc
        assert "--preload_ram" in r.fast("Base", 42, tmp_path).args
        plain = r.evaluate("vla_cmd", tmp_path / "report.json")
        weighted = r.evaluate("vla_cmd", tmp_path / "report.json", slow="csdw")
        assert "--expect_csdw" not in plain.args and "--expect_csdw" in weighted.args
        with pytest.raises(ValueError, match="CSDW"):
            r.evaluate("a2c2", tmp_path / "report.json", slow="csdw")
        with pytest.raises(ValueError, match="missing --fast_ckpt"):
            cluster.check_cli(r.evaluate("spindle", tmp_path / "report.json"))
        with pytest.raises(ValueError, match="invalid number"):
            cluster.check_cli(replace(plain, args=(*plain.args, "--num_episodes", "2.5")))
    for flags, expected in (([], 75000), (["--rc-include-csdw"], 75000), (["--rc-steps", "90000"], 90000)):
        pipeline.main(["--plan", *flags])
        assert f"kitchen steps {expected}" in capsys.readouterr().out
    with pytest.raises(ValueError, match="CSDW identity"):
        pipeline.validate_trials({"use_csdw_weights": False}, (), "mg12_dev50", "vla_cmd", 42, "csdw")


def test_isolated_smoke_recipes_resume_and_uuid(tmp_path, monkeypatch, capsys):
    args = pipeline.parse_args(["--smoke", "--gpus", "1"])
    monkeypatch.setattr(cluster, "detect_cluster", lambda: (0, 1))
    monkeypatch.setattr(pipeline, "detect_cluster", lambda: (0, 1))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: pytest.fail("Production space check"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234-abcd")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "3, GPU-1234-abcd\n")
    rank, queue = pipeline.init_context(args, tmp_path, tmp_path)
    assert rank == 0 and queue.ids == ["GPU-1234-abcd"]
    slot = cluster.slot_env(queue.ids, 0, queue.env)
    assert slot["CUDA_VISIBLE_DEVICES"] == slot["MUJOCO_EGL_DEVICE_ID"] == "3"
    assert slot["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    pipeline.main(["--smoke", "--plan", "--data-dir", str(tmp_path)])
    output = capsys.readouterr().out
    assert "Stack_D1" in output and "CloseDrawer" in output and "Slow jobs 4" in output
    for flags in (["--gpus", "1"], ["--smoke", "--gpus", "8"], ["--smoke", "--track-c"]):
        with pytest.raises(SystemExit):
            pipeline.parse_args(flags)
    for task, robot in (("Stack_D1", "Panda"), ("CloseDrawer", "PandaOmron")):
        recipe = pipeline.Recipe(tmp_path, tmp_path, task, 2, "7d", 1, robot, True)
        build, score = recipe.prepare()
        assert ("--rc-task" in build.args) == recipe.rc and score.venv == "train"
        cmds = list(pipeline.smoke_commands(recipe))
        for cmd in cmds:
            cluster.check_cli(cmd)
            assert "--unlock_test_pool" not in cmd.args and cmd.ranks == 1
        assert "--stop_at_step" in cmds[0].args and "--resume_from_state_dir" in cmds[1].args
        assert all("--no_deepspeed" in c.args and "--smoke" in c.args for c in cmds[:4])
        assert all("--smoke" in c.args for c in cmds if c.module == "caf_vla.cache_builder")
        assert all("smoke" in c.args and "--smoke" in c.args for c in cmds[-3:])
        with pytest.raises(PermissionError):
            recipe.evaluate("vla_cmd", tmp_path / "test.json")
        with pytest.raises(PermissionError):
            recipe.track(tmp_path)


def test_port_block_checks_every_socket_and_retries(monkeypatch):
    bound = []
    closed = []

    class Sock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(self.port)

        def bind(self, addr):
            self.port = addr[1]
            bound.append(self.port)
            if self.port == 30001:
                raise OSError("occupied")

    starts = iter([30000, 65532])
    monkeypatch.setattr(cluster.random, "randint", lambda a, b: next(starts))
    monkeypatch.setattr(cluster.socket, "socket", Sock)
    assert cluster.find_free_port_block() == 65532
    assert bound == [30000, 30001, 65532, 65533, 65534]
    assert sorted(closed) == bound
    with pytest.raises(ValueError):
        cluster.find_free_port_block(max_port=65535)


@pytest.mark.parametrize("code", [409, 412, 429, 500, 502, 503, 504])
def test_upload_conflict_retry_budget_and_backoff(tmp_path, monkeypatch, code):
    path = tmp_path / "result.json"
    cluster.write_json(path, {"valid": True})
    digest = cluster.sha256_file(path)
    sleeps = []

    def upload(**kwargs):
        if len(sleeps) < 6:
            err = RuntimeError("retry")
            err.response = SimpleNamespace(status_code=code, headers={"Retry-After": "3"})
            raise err

    api = SimpleNamespace(
        dataset_info=lambda *a: SimpleNamespace(private=True), upload_file=upload,
        get_paths_info=lambda *a, **kw: [SimpleNamespace(size=path.stat().st_size, lfs={"sha256": digest})],
    )
    monkeypatch.setattr(cluster.time, "sleep", sleeps.append)
    monkeypatch.setattr(cluster.random, "random", lambda: 0.25)
    cluster.upload_private(api, path, "result.json", digest)
    assert sleeps == [3.25, 3.25, 4.25, 8.25, 16.25, 32.25]


def test_serialized_pending_survives_restart_and_corruption(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("HF_TOKEN", "test value")
    sync = cluster.HuggingFaceResultsSync(tmp_path, "trial")
    items = [tmp_path / "results" / f"{j}.json" for j in range(4)]
    for p in items:
        cluster.write_json(p, {"done": True})
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def deliver(cmd, input, **kw):
        calls.append(json.loads(input))
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
            raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(subprocess, "run", deliver)
    with ThreadPoolExecutor(4) as pool:
        first = pool.submit(sync.send, items[0])
        assert entered.wait(5)
        rest = [pool.submit(sync.send, path) for path in items[1:]]
        assert len(calls) == 1
        release.set()
        for future in (first, *rest):
            future.result()
    assert len(calls) == 4 and sync.pending == {"results/0.json"}
    resumed = cluster.HuggingFaceResultsSync(tmp_path, "trial")
    assert resumed.pending == sync.pending
    record = cluster.read_json(next(sync.pending_dir.glob("*.json")))
    assert record["attempts"] == 1 and record["sha256"] == cluster.sha256_file(items[0])
    resumed.send_many([], drain=True)
    assert not sync.pending and len(calls) == 5
    changed = tmp_path / "results/m.pt"
    changed.write_bytes(b"original")
    sync.send_many([changed], defer=True)
    changed.write_bytes(b"modified")
    with pytest.raises(cluster.ArtifactMismatch):
        resumed.send_many([], drain=True)


def test_heartbeat_redacts_batches_and_recovers_state(tmp_path, monkeypatch):
    import tarfile

    monkeypatch.setenv("HF_TOKEN", "private value")
    sync = cluster.HuggingFaceResultsSync(tmp_path, "trial")
    log = tmp_path / "logs/eval/task.log"
    log.parent.mkdir(parents=True)
    log.write_text("first line\n" + "private value\n" * 200, encoding="utf-8")
    output = tmp_path / "results/task/main"
    cluster.write_json(output / "policy.json", {"success": False})
    failures = output / "policy.failures"
    cluster.write_json(failures / "one_trace.json", {"step": 1})
    (failures / "one.png").write_bytes(b"pixels")
    cluster.write_json(tmp_path / "cluster_queue/eval/task.done",
                       {"outputs": cluster.output_sizes(tmp_path, [output / "policy.json"]),
                        "output_sha256": cluster.output_shas(tmp_path, [output / "policy.json"])})
    batches = []

    def deliver(cmd, input, **kw):
        rows = json.loads(input)
        batches.append([remote.removeprefix("runs/trial/") for _, remote, _ in rows])
        if len(batches) == 1:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", deliver)
    waits = []

    class Event:
        def is_set(self):
            return bool(waits)

        def wait(self, delay):
            waits.append(delay)

    pipeline.heartbeat(None, sync, Event(), lambda: None)
    sync.wait_for_sweep()
    assert waits == [900] and "pipeline_state.json" in sync.pending
    assert len(batches) == 1 and set(batches[0]) == {
        "logs/eval/task.log", "pipeline_state.json", "STATUS.md", "logs_tail_snapshot.txt",
        "results/task/main/policy.json", "results/task/main/failed_trajectories.tar.gz",
    }
    tail = (tmp_path / "logs_tail_snapshot.txt").read_text()
    assert tail.count("[redacted]") == 200 and "first line" not in tail and "private value" not in tail
    status = (tmp_path / "STATUS.md").read_text()
    assert status.count("[redacted]") == 200 and "first line" not in status and "private value" not in status
    assert "private value" not in (sync.redacted / "logs/eval/task.log").read_text()
    with tarfile.open(output / "failed_trajectories.tar.gz") as archive:
        assert sorted(archive.getnames()) == ["policy.failures/one.png", "policy.failures/one_trace.json"]
    cluster.write_json(output / "interrupted.failures/two_trace.json", {"step": 2})
    sync.finish()
    with tarfile.open(output / "failed_trajectories.tar.gz") as archive:
        assert "interrupted.failures/two_trace.json" in archive.getnames()
    assert not sync.pending and cluster.read_json(tmp_path / "DELIVERY_RECEIPT.json")["complete"]
    assert "pipeline_state.json" in batches[1] and batches[-1] == ["DELIVERY_RECEIPT.json"]


def test_delivery_privacy_and_primary_only(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test value")
    helper = cluster.HuggingFaceResultsSync(tmp_path, "trial", primary=False)
    shared = tmp_path / "champion.json"
    cluster.write_json(shared, {})
    helper.send(shared)
    assert not helper.pending
    sync = cluster.HuggingFaceResultsSync(tmp_path, "trial")

    def reject(cmd, **kwargs):
        raise subprocess.CalledProcessError(20, cmd, stderr=b"private only")

    monkeypatch.setattr(subprocess, "run", reject)
    with pytest.raises(cluster.PrivacyError):
        sync.send(shared)
    assert sync.pending == {"champion.json"}


def test_queue_exclusive_stale_lease_and_resume_outputs(tmp_path, monkeypatch):
    import os

    lock = tmp_path / "work.lock"
    real_open = os.open
    flags = []

    def observe(path, mode, *args):
        if path == lock:
            flags.append(mode)
        return real_open(path, mode, *args)

    monkeypatch.setattr(os, "open", observe)
    with cluster.claim(lock) as first:
        with cluster.claim(lock) as second:
            assert first and not second
    assert all(f & os.O_EXCL and f & os.O_CREAT and f & os.O_WRONLY for f in flags)
    lock.write_text("dead")
    os.utime(lock, (5, 5))
    expired = lock.stat()
    guard = lock.with_name(f".{lock.name}.{expired.st_ino}.{expired.st_mtime_ns}.reap")
    guard.touch()
    with cluster.claim(lock, stale_after=60) as contended:
        assert not contended
    os.utime(guard, (5, 5))
    with cluster.claim(lock, stale_after=60) as recovered:
        assert recovered and lock.read_text() != "dead"
        assert not cluster._remove_lease(lock, expired, 60, "dead")
        assert not guard.exists()
    assert not lock.exists()
    queue = cluster.Queue(tmp_path, ["0", "1"], {})
    queue.contract_sha = "active"
    artifact = tmp_path / "result.json"
    calls = []

    def work(run):
        calls.append(1)
        cluster.write_json(artifact, {"round": len(calls)})
        return [artifact]

    for _ in range(2):
        queue.run("phase", {"key": work})
    assert len(calls) == 1
    done = queue.control / "phase/key.done"
    assert cluster.verify_job_outputs(done, "active") and not cluster.verify_job_outputs(done, "stale")
    artifact.write_bytes(b"")
    assert not cluster.verify_job_outputs(done, "active")
    queue.run("phase", {"key": work})
    assert len(calls) == 2
    artifact.unlink()
    assert not cluster.verify_job_outputs(done, "active")


def test_generation_barrier_requires_fresh_helper_nonce(tmp_path, monkeypatch):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "active"
    control = queue.control
    cluster.write_json(control / "launch.json", {"run_uuid": "old"})
    cluster.write_json(control / "ready.json", dict(run_uuid="old", contract_sha="active",
                                                   assets_verified=True, participants={"1": "old_nonce"}))
    primary = cluster.Queue(tmp_path, ["0"], {})
    primary.run_uuid, primary.contract_sha = "new", "active"
    waits = []

    def change_launch(delay):
        waits.append(delay)
        if len(waits) == 1:
            cluster.write_json(control / "launch.json", {"run_uuid": "new"})
        else:
            pipeline.generation_barrier(primary, 0, 2, timeout=1)
        return False

    monkeypatch.setattr(queue.stop, "wait", change_launch)
    pipeline.generation_barrier(queue, 1, 2, timeout=3)
    assert len(waits) == 2 and queue.run_uuid == "new"


def test_midrun_prune_waits_for_consumers_and_lfs(tmp_path, monkeypatch):
    import huggingface_hub

    root = tmp_path / "trial"
    recipe = pipeline.Recipe(root, tmp_path, "rc24", 75000, "7d", 2, "PandaOmron")
    queue = cluster.Queue(root, ["0"], {})
    sync = cluster.HuggingFaceResultsSync(root, "trial", enabled=False)
    queue.contract_sha = "live"
    path = recipe.ckpt("motion")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"slow")
    record = dict(repo="org/private-test-runs", sha256=cluster.sha256_file(path), remote="runs/trial/" + path.relative_to(root).as_posix())
    cluster.write_json(sync._stamp(path.relative_to(root).as_posix()), record)
    args = pipeline.parse_args(["--prune-archived-slow", "--track-c"])
    monkeypatch.setenv("HF_TOKEN", "test value")
    entry = SimpleNamespace(size=4, lfs=None)
    api = SimpleNamespace(dataset_info=lambda _: SimpleNamespace(private=True),
                          get_paths_info=lambda *a, **k: [entry])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kw: api)
    for phase in ("kitchen", "track"):
        file = root / "results" / (phase + ".json")
        cluster.write_json(file, {"complete": True})
        cluster.write_json(queue.control / phase / "rc24.done",
                           {"outputs": cluster.output_sizes(root, [file]),
                            "output_sha256": cluster.output_shas(root, [file]),
                            "contract_sha": "live"})
        if phase == "kitchen":
            pipeline.prune_finished(args, {"rc24": recipe}, queue, sync)
            assert path.exists()
    with cluster.claim(queue.control / "kitchen/rc24.lock") as consumer:
        assert consumer
        pipeline.prune_finished(args, {"rc24": recipe}, queue, sync)
        assert path.is_file()
    for contract in ("different", None):
        queue.contract_sha = contract
        pipeline.prune_finished(args, {"rc24": recipe}, queue, sync)
        assert path.is_file()
    queue.contract_sha = "live"
    with pytest.raises(cluster.ArtifactMismatch, match="LFS"):
        pipeline.prune_finished(args, {"rc24": recipe}, queue, sync)
    entry.lfs = {"sha256": record["sha256"]}
    pipeline.prune_finished(args, {"rc24": recipe}, queue, sync)
    assert not path.exists() and cluster.read_json(path.with_suffix(".archived.json")) == record
    assert not (root / "summary.json").exists()


def test_smoke_main_runs_both_suites_with_resume_and_delivery(tmp_path, monkeypatch):
    calls, remote = [], []
    monkeypatch.setenv("HF_TOKEN", "private test value")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(pipeline, "detect_cluster", lambda: (0, 1))
    monkeypatch.setattr(pipeline.signal, "signal", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(pipeline, "require_space", lambda *args: pytest.fail("Production space guard"))
    work = tmp_path / "work"
    root = work / "smoke-check"

    def uploaded(cmd, input, **kwargs):
        for local, destination, expected in json.loads(input):
            assert destination.startswith("runs/smoke-check/")
            assert cluster.sha256_file(local) == expected
            remote.append(destination)

    def execute(cmd, env, log, stopped):
        cluster.check_cli(cmd)
        calls.append(cmd.module)
        assert env["CUDA_VISIBLE_DEVICES"] == "0" and not stopped.is_set()
        opts = cmd.args

        def value(key):
            return opts[opts.index(key) + 1]

        def touch(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"nonempty")

        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("done\n")
        if cmd.module in ("scripts.download_assets", "scripts.egl_preflight"):
            return
        if "--score_pack" in opts:
            touch(Path(value("--score_pack")) / "csdw_weights_gamma0p37.npz")
        elif "--out_root" in opts:
            rc = "--rc-task" in opts
            task = value("--rc-task" if rc else "--tasks")
            folder = Path(value("--out_root")) / task
            cluster.write_json(folder / "manifest.json", dict(tasks=[task], num_views=3 if rc else 2,
                               robot_names=["PandaOmron" if rc else "Panda"],
                               action_dim=int(value("--rc-action-mode")[:-1]) if (rc and "--rc-action-mode" in opts) else 7,
                               trajectory_sha256=cluster.sha256_file(log)))
            for name in ("episode_offsets.npy", "rgb.npy", "fit_256.hdf5", "holdout_256.hdf5"):
                touch(folder / name)
            cluster.write_json(
                folder / "fit_stats_singletask.json",
                {"schema_version": 63, "b1_diagnostics": {"PandaOmron" if rc else "Panda": {"b1_arm_active_only": bool(rc)}}},
            )
        elif "--out_pt" in opts:
            touch(Path(value("--out_pt")))
        elif cmd.module == "caf_vla.train_stage1_slow":
            directory = Path(value("--output_dir"))
            if "--stop_at_step" in opts:
                touch(directory / "resume_state/resume_meta.json")
                return
            resume = Path(value("--resume_from_state_dir"))
            assert (resume / "resume_meta.json").is_file() and value("--max_steps_override") == "2"
            resume.rename(directory / "used_slot")
            final = directory / "checkpoints/steps_2_pytorch_model.pt"
            touch(final)
            cluster.write_json(directory / "TRAINING_COMPLETE.json",
                               dict(smoke_run=True, successful_steps=2, max_steps=2, seed=42,
                                    use_csdw_weights=False, target_type=value("--target_type"),
                                    allow_tf32=False, final_ckpt_sha256=cluster.sha256_file(final)))
        elif cmd.module == "caf_vla.spindle":
            touch(Path(value("--output_dir")) / ("Panda.pt" if cmd.venv == "mg" else "PandaOmron.pt"))
        elif cmd.module == "caf_vla.eval_parallel":
            assert all(Path(value(key)).is_file() for key in ("--fast_ckpt", "--slow_ckpt"))
            assert "--unlock_test_pool" not in opts and value("--pool") == "smoke"
            cluster.write_json(Path(value("--out_json")), dict(pool="smoke", smoke_run=True,
                               episodes=[dict(task=Path(value("--pack_dir")).name)]))
        else:
            for p in pipeline.command_artifacts(cmd):
                touch(p)

    monkeypatch.setattr(cluster, "run_streaming", execute)
    monkeypatch.setattr(subprocess, "run", uploaded)
    argv = ["--smoke", "--gpus", "1", "--work-dir", str(work), "--data-dir", str(tmp_path), "--run-tag", "check"]
    pipeline.main(argv)
    assert calls.count("caf_vla.train_stage1_slow") == 8
    assert calls.count("caf_vla.cache_builder") == 6 and calls.count("caf_vla.eval_parallel") == 6
    assert calls.count("caf_vla.spindle") == calls.count("caf_vla.a2c2_adapter") == 2
    assert cluster.read_json(root / "summary.json")["tasks"] == ["Stack_D1", "CloseDrawer"]
    smoke_rec = cluster.read_json(root / "DELIVERY_RECEIPT.json")
    assert smoke_rec["execution_mode"] == "smoke" and smoke_rec["smoke_complete"] is True
    assert smoke_rec["delivery_complete"] is True and smoke_rec["benchmark_complete"] is False and smoke_rec["complete"] is False
    assert remote[-1] == "runs/smoke-check/DELIVERY_RECEIPT.json"
    assert len([p for p in remote if p.endswith("caf_vla.json")]) == 2
    previous = cluster.read_json(root / "cluster_queue/ready.json")
    calls.clear()
    pipeline.main(argv)
    assert cluster.read_json(root / "cluster_queue/ready.json")["run_uuid"] != previous["run_uuid"]
    assert calls == ["scripts.download_assets", "scripts.egl_preflight", "scripts.egl_preflight"]
    assert len([p for p in remote if p.endswith(".c1.json")]) == 4
    calls.clear()
    (root / "cluster_queue/smoke/Stack_D1.done").unlink()
    sync = cluster.HuggingFaceResultsSync(root, root.name)
    weights = root / "results/Stack_D1/caf_42/fast_final.pt"
    sync._stamp(weights.relative_to(root).as_posix()).unlink()
    sync.send_many([weights], defer=True)
    assert sync.pending == {"results/Stack_D1/caf_42/fast_final.pt"}
    pipeline.main(argv)
    assert not sync.pending
    assert calls == ["scripts.download_assets", "scripts.egl_preflight", "scripts.egl_preflight"]
    assert cluster.verify_job_outputs(root / "cluster_queue/smoke/Stack_D1.done")


def test_asset_refresh_once_per_launch_and_lease_fencing(tmp_path):
    queue = cluster.Queue(tmp_path, ["0", "1"], {})
    calls = []

    def download(run):
        calls.append(queue.run_uuid)
        path = tmp_path / "contract.json"
        cluster.write_json(path, {"ok": True})
        return [path]

    for launch in ("one", "two"):
        queue.run_uuid = launch
        queue.run("assets", {"download": download}, refresh=True)
    assert calls == ["one", "two"]

    def replaced(run):
        path = queue.control / "jobs/key.lock"
        path.write_text("next_owner")
        return [tmp_path / "contract.json"]

    with pytest.raises(RuntimeError, match="Lease lost"):
        queue.run("jobs", {"key": replaced}, width=2)
    assert not (queue.control / "jobs/key.done").exists()
    assert (queue.control / "jobs/key.lock").read_text() == "next_owner"


def test_installed_vcs_commit_matches_pin(monkeypatch):
    from scripts import egl_preflight as egl

    for env, package, sha in (("train", "csdw", "828882ecf97682e93c56505df883756d3f57a344"),
                              ("rua", "sam3", "8a0d491a3db545df8ef4a72893a01dbb5de8a33d")):
        metadata = {"vcs_info": {"vcs": "git", "commit_id": sha}}
        dist = SimpleNamespace(read_text=lambda filename: json.dumps(metadata))
        monkeypatch.setattr(egl.importlib.metadata, "distribution", lambda name: dist)
        assert egl.installed_git_commits(env) == {package: sha}
        metadata["vcs_info"]["commit_id"] = sha[::-1]
        with pytest.raises(ValueError, match="Unverified"):
            egl.installed_git_commits(env)


@pytest.mark.parametrize("pool", sorted(evaluation.LOCKED_TEST_POOLS))
def test_locked_trial_report_requires_actual_steps_and_boolean_origin(pool):
    first, last = evaluation.SEED_POOLS[pool]
    row = dict(use_csdw_weights=False, smoke_run=False, pool=pool, model_seed=42, exec_horizon=8,
               allow_tf32=False, policy_kind="vla_cmd", per_task={"task": {}},
               episodes=[dict(task="task", ep_seed=i, success=True) for i in range(first, last + 1)])
    for steps in (None, 8, "4"):
        with pytest.raises(ValueError, match="Euler"):
            pipeline.validate_trials(dict(row, num_inference_timesteps=steps), ("task",), pool, "vla_cmd", 42)
    row["num_inference_timesteps"] = 4
    pipeline.validate_trials(row, ("task",), pool, "vla_cmd", 42)
    for value in (None, 0, True):
        with pytest.raises(ValueError, match="Smoke"):
            pipeline.validate_trials(dict(row, smoke_run=value), ("task",), pool, "vla_cmd", 42)


@pytest.mark.parametrize("change", ["token", "inode", "retry"])
def test_upload_lease_replacement_preserves_pending(tmp_path, monkeypatch, change):
    monkeypatch.setenv("HF_TOKEN", "test value")
    sync = cluster.HuggingFaceResultsSync(tmp_path, "trial")
    artifact = tmp_path / "results/load.pt"
    artifact.parent.mkdir()
    artifact.write_bytes(b"model")
    lock = sync.control / "upload.lock"

    def replace_owner(cmd, **kwargs):
        if change == "inode":
            replacement = lock.with_suffix(".new")
            replacement.write_bytes(lock.read_bytes())
            replacement.replace(lock)
        else:
            lock.write_text("next_owner")
        if change == "retry":
            raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(subprocess, "run", replace_owner)
    with pytest.raises(RuntimeError, match="Lease lost"):
        sync.send(artifact)
    assert lock.is_file() and sync.pending == {"results/load.pt"}
    assert cluster.read_json(sync._pending_path("results/load.pt"))["attempts"] == 0
    assert not sync._stamp("results/load.pt").exists()


def test_stale_reap_rejects_expired_guard_and_changed_owner(tmp_path, monkeypatch):
    import os

    lock = tmp_path / "task.lock"
    lock.write_text("old")
    os.utime(lock, (1, 1))
    old = lock.stat()
    with monkeypatch.context() as patch:
        now = cluster.time.time()
        patch.setattr(cluster.time, "time", lambda: now + 20)
        assert not cluster._remove_lease(lock, old, 60)
        assert lock.read_text() == "old"
    lock.write_text("new")
    assert not cluster._remove_lease(lock, old, 60)
    assert not cluster._remove_lease(lock, lock.stat(), 60, "old")
    assert lock.read_text() == "new"


def test_rerun_invalidates_done_before_attempt_and_fences_output(tmp_path, monkeypatch):
    queue = cluster.Queue(tmp_path, ["0"], {})
    report = tmp_path / "eval.json"
    done = queue.control / "eval/task.done"
    lock = done.with_suffix(".lock")
    command = pipeline.command("mg", "caf_vla.eval_parallel", "--out_json", report)
    attempts = []

    def execute(cmd, env, log, stop):
        staged = Path(cmd.args[-1])
        assert not done.exists()
        assert lock.read_text() in staged.name and staged != report
        attempts.append(staged)
        staged.write_bytes(b"new")
        if len(attempts) == 2:
            lock.write_text("new_owner")

    monkeypatch.setattr(cluster, "run_streaming", execute)
    work = {"task": lambda run: run(command)}
    queue.run("eval", work, outputs=lambda _: [report])
    assert cluster.read_json(done)["attempt_id"] in attempts[0].name
    assert report.read_bytes() == b"new"
    report.write_bytes(b"")
    with pytest.raises(RuntimeError, match="Lease lost"):
        queue.run("eval", work, outputs=lambda _: [report])
    assert not done.exists() and report.read_bytes() == b""
    assert len(set(attempts)) == 2 and not any(p.exists() for p in attempts)


def test_selection_and_summary_recompute_on_same_size_input_change(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CORE6_FAST", ("task",))
    monkeypatch.setattr(pipeline, "CANDIDATES", {"Base": ()})
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "contract"
    root = tmp_path / "results/task"
    pilot = root / "pilot/Base.json"
    main = root / "main/cand_Base_s42.json"
    cand_meta = root / "cand/Base/STAGE2_COMPLETE.json"
    dev = root / "a2c2/dev_0.json"
    for path in (pilot, main, cand_meta, dev):
        cluster.write_json(path, {"score": 1})
    for stage, key, name, digest, inputs in (
        ("selection", "winner", "champion.json", lambda: pipeline.pilot_digest(tmp_path), [pilot]),
        ("summary", "main", "summary.json", lambda: pipeline.summary_digest(tmp_path, ["task"], ("Base",)),
         [main, cand_meta, dev]),
    ):
        done = queue.control / stage / (key + ".done")
        calls = []

        def compute(run):
            assert not done.exists()
            calls.append(digest())
            cluster.write_json(tmp_path / name, {"count": len(calls)})
            return [tmp_path / name]

        for _ in range(2):
            queue.run(stage, {key: compute}, inputs_digest=digest)
        assert len(calls) == 1
        for path in inputs:
            cluster.write_json(path, {"score": 2})
            assert not cluster.verify_job_outputs(done, "contract", digest())
            queue.run(stage, {key: compute}, inputs_digest=digest)
            assert cluster.read_json(done)["inputs_sha"] == digest()
        assert len(calls) == 1 + len(inputs)


def test_final_sweep_skips_uncommitted_slow_and_preserves_tag(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test value")
    tag = "hf_" + "training01"
    sync = cluster.HuggingFaceResultsSync(tmp_path, tag)
    folder = tmp_path / "slow/task/motion_42"
    model = folder / "checkpoints/steps_2_pytorch_model.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"weights")
    marker = folder / "TRAINING_COMPLETE.json"
    rel = model.relative_to(tmp_path).as_posix()
    batches = []

    def upload(cmd, input, **kwargs):
        batches.extend(remote for _, remote, _ in json.loads(input))
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(subprocess, "run", upload)
    for value in (None, "wrong"):
        if value:
            cluster.write_json(marker, {"final_ckpt_sha256": value})
        sync.sweep(final=True)
        assert rel not in sync.pending
        assert not any(remote.endswith(".pt") for remote in batches)
    cluster.write_json(marker, {"final_ckpt_sha256": cluster.sha256_file(model)})
    sync.sweep(final=True)
    record = cluster.read_json(sync._pending_path(rel))
    assert record["remote"] == f"runs/{tag}/{rel}" and record["remote"] in batches
    assert tag not in (tmp_path / "STATUS.md").read_text()
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    sync.send_many([], drain=True)
    assert cluster.read_json(sync._stamp(rel))["remote"] == record["remote"]
    assert not sync.pending


def test_heartbeat_updates_while_upload_is_blocked(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("HF_TOKEN", "test value")
    sync = cluster.HuggingFaceResultsSync(tmp_path, "trial")
    queue = cluster.Queue(tmp_path, ["0"], {})
    path = tmp_path / "results/model.pt"
    path.parent.mkdir()
    path.write_bytes(b"model")
    start, release = threading.Event(), threading.Event()
    sent = []

    def upload(cmd, input, **kwargs):
        batch = [remote for _, remote, _ in json.loads(input)]
        sent.extend(batch)
        if any(p.endswith(".pt") for p in batch):
            start.set()
            assert release.wait(8)

    monkeypatch.setattr(subprocess, "run", upload)
    with ThreadPoolExecutor(2) as pool:
        uploading = pool.submit(sync.send, path)
        assert start.wait(5)
        try:
            for message in ("first", "second"):
                cluster.write_text(tmp_path / "logs/job/task.log", message)
                pool.submit(sync.request_sweep, queue, lambda: None).result(timeout=3)
                assert cluster.read_json(tmp_path / "pipeline_state.json")["pending"] == 1
                assert message in (tmp_path / "logs_tail_snapshot.txt").read_text()
                assert message in (tmp_path / "STATUS.md").read_text()
                assert sent == ["runs/trial/results/model.pt"]
        finally:
            release.set()
        uploading.result(timeout=5)
    sync.wait_for_sweep()
    assert not sync.pending and sync.fatal is None
    assert "runs/trial/STATUS.md" in sent


@pytest.mark.parametrize("private", [True, False])
def test_pipeline_final_snapshot_survives_fatal_error(tmp_path, monkeypatch, private):
    monkeypatch.setenv("HF_TOKEN", "test value")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(pipeline, "detect_cluster", lambda: (0, 1))
    monkeypatch.setattr(pipeline.signal, "signal", lambda *a: None)
    failure = cluster.PrivacyError("public") if private else RuntimeError("failure")
    sent = []

    def abort(sync):
        cluster.write_text(sync.root / "logs/train/slot.log", "last message")
        sync.fatal = failure
        raise failure

    def deliver(cmd, input, **kw):
        sent.extend(remote for _, remote, _ in json.loads(input))

    monkeypatch.setattr(cluster.HuggingFaceResultsSync, "preflight_verify", abort)
    monkeypatch.setattr(subprocess, "run", deliver)
    with pytest.raises(type(failure)) as err:
        pipeline.main(["--smoke", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)])
    assert err.value is failure
    root = tmp_path / "smoke-main"
    assert "last message" in (root / "STATUS.md").read_text()
    assert "last message" in (root / "logs_tail_snapshot.txt").read_text()
    assert (root / "pipeline_state.json").is_file()
    if private:
        assert not sent
    else:
        assert "runs/smoke-main/STATUS.md" in sent
        assert cluster.read_json(root / "DELIVERY_RECEIPT.json")["complete"] is False


def test_helper_rank_lease_allows_rejoin_only_for_verified_generation(tmp_path):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "active"
    control = queue.control
    cluster.write_json(control / "launch.json", dict(run_uuid="current", contract_sha="active"))
    marker = dict(run_uuid="current", contract_sha="active", participants={"1": "old"}, assets_verified=True)
    with cluster.claim(control / "helper_1.claim") as rank_lease:
        for change in (dict(run_uuid="stale"), dict(contract_sha="other"), dict(assets_verified=1)):
            cluster.write_json(control / "ready.json", {**marker, **change})
            with pytest.raises(TimeoutError):
                pipeline.generation_barrier(queue, 1, 2, timeout=0, rank_lease=rank_lease)
        cluster.write_json(control / "ready.json", marker)
        with pytest.raises(TimeoutError):
            pipeline.generation_barrier(queue, 1, 2, timeout=0, rank_lease=rank_lease)
        with cluster.claim(control / "primary.claim") as primary:
            cluster.write_json(control / "launch.json", dict(run_uuid="current", contract_sha="active",
                               primary_inode=primary.inode, primary_attempt=primary.attempt_id))
            pipeline.generation_barrier(queue, 1, 2, timeout=0, rank_lease=rank_lease)
        with pytest.raises(TimeoutError):
            pipeline.generation_barrier(queue, 1, 2, timeout=0, rank_lease=rank_lease)
        assert cluster.read_json(control / "join_1.json")["nonce"] != "old"
        assert not queue.stop.is_set()
    queue.rank_lease = rank_lease
    with cluster.claim(control / "helper_1.claim") as replacement:
        assert replacement
        queue.cancel()
        assert queue.stop.is_set() and not (control / "cancel_current.json").exists()


def test_a2c2_formal_companion_can_load_peaks_before_blind(tmp_path):
    class Probe(a2.A2C2Adapter):
        def __init__(self, *args):
            torch.nn.Module.__init__(self)

        def load_state_dict(self, state):
            assert len(state) == 4

    path = tmp_path / "peak.pt"
    state = dict.fromkeys(("state_mean", "state_std", "action_mean", "action_std"), 1)
    row = dict(smoke_run=False, final=False, allow_tf32=False, num_inference_timesteps=4,
               manifest_sha256="pack", slow_ckpt_sha256="slow", model=state)
    torch.save(row, path)
    for pool in ("mg12_dev50", "rc24_confirm50"):
        evaluation.validate_compensation_checkpoint(row, pool, "a2c2")
        assert not Probe.load(path, "pack", "slow", "cpu", num_inference_timesteps=4,
                              forbid_smoke=True, require_final=False).training
    with pytest.raises(PermissionError, match="final"):
        Probe.load(path, "pack", "slow", "cpu", num_inference_timesteps=4, require_final=True)


def test_track_model_loader_checks_formal_provenance(tmp_path):
    from scripts.gt_state_action_diag import load_models

    path = tmp_path / "model.pt"
    args = SimpleNamespace(slow_ckpt=path, fast_ckpt=path, pool="rc24_locked_blind50")
    manifest = dict(num_views=3, holdout_episode_keys=[])
    fields = dict(allow_tf32=False, anchor_allow_tf32=False, wrist_allow_tf32=False)
    for invalid in (fields, dict(fields, smoke_run=0), dict(fields, smoke_run=True)):
        torch.save(invalid, path)
        with pytest.raises(PermissionError, match="Smoke"):
            load_models(args, manifest, {}, zero_context=True)
    torch.save(dict(fields, smoke_run=False, c1_evaluated=False, c1_reason="skipped"), path)
    with pytest.raises(PermissionError, match="C1"):
        load_models(args, manifest, {}, zero_context=True)


def test_remote_commit_checks_lease_after_reading_parent(tmp_path):
    path = tmp_path / "result.json"
    path.write_text("{}")
    digest = cluster.sha256_file(path)
    lock = tmp_path / "upload.lock"
    commits = []
    current = SimpleNamespace(private=True, sha="a" * 40)
    api = SimpleNamespace(dataset_info=lambda repo: current, upload_file=lambda **kw: commits.append(kw),
                          get_paths_info=lambda *a, **kw: [SimpleNamespace(size=2, lfs={"sha256": digest})])
    with cluster.claim(lock) as lease:
        cluster.upload_batch(api, [(path, path.name, digest)], lease)
        assert commits[0]["parent_commit"] == current.sha
    with cluster.claim(lock):
        with pytest.raises(cluster.LeaseLost):
            cluster.upload_batch(api, [(path, path.name, digest)], lease)
    assert len(commits) == 1


def test_concurrent_rank_cancellation_writes_independent_files(tmp_path, monkeypatch):
    import threading

    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "current"
    lock = queue.control / "helper_1.claim"
    writes = []
    ready = threading.Barrier(2)
    write = Path.write_text

    def simultaneous(path, *args, **kwargs):
        result = write(path, *args, **kwargs)
        if path.suffix == ".tmp":
            writes.append(path)
            ready.wait(timeout=5)
        return result

    with cluster.claim(lock) as rank:
        queue.rank_lease = rank
        monkeypatch.setattr(Path, "write_text", simultaneous)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda _: queue.cancel(), range(2)))
        assert len(set(writes)) == 2 and all(rank.attempt_id in p.name for p in writes)
        assert cluster.read_json(queue.control / "cancel_current.json") == {"cancelled": True}


def test_attempt_commits_calibration_and_only_references_current_traces(tmp_path, monkeypatch):
    import tarfile

    queue = cluster.Queue(tmp_path, ["0"], {})
    report = tmp_path / "space_style.json"
    traces = report.with_suffix(".failures")
    calibration = report.with_suffix(".space_calib.json")
    cluster.write_json(traces / "old_trace.json", {"old": True})
    cmd = pipeline.command("mg", "caf_vla.eval_parallel", "--policy_kind", "space_style",
                           "--out_json", report, "--save_failed_dir", traces)

    def execute(command, env, log, stop):
        args = command.args
        out = Path(args[args.index("--out_json") + 1])
        folder = Path(args[args.index("--save_failed_dir") + 1])
        assert folder != traces and out != report
        cluster.write_json(folder / "new_trace.json", {"new": True})
        cluster.write_json(out.with_suffix(".space_calib.json"), {"scale": 1})
        cluster.write_json(out, {"episodes": [{"failed_trace_file": "new_trace.json"}]})

    monkeypatch.setattr(cluster, "run_streaming", execute)
    queue.run("eval", {"run": lambda run: run(cmd)}, outputs=lambda _: [report])
    assert cluster.read_json(report)["space_calib_json"] == str(calibration)
    assert cluster.read_json(calibration) == {"scale": 1}
    with tarfile.open(cluster.failure_archive(tmp_path)) as archive:
        assert archive.getnames() == ["space_style.failures/new_trace.json"]


def test_summarize_ignores_orphaned_hidden_attempt_files(tmp_path):
    task = "Stack_D1"
    main = tmp_path / "results" / task / "main"
    main.mkdir(parents=True)
    cluster.write_json(main / ".stale_attempt.space_style.space_calib.json", {"scale": 1})
    cluster.write_json(main / "space_style.space_calib.json", {"scale": 1})
    episodes = [{"task": task, "ep_seed": s, "success": True} for s in range(100100, 100150)]
    for name in (
        "vla_motion",
        "vla_motion_track",
        "space_style",
        "vla_cmd",
        "cmd_fresh",
        "cmd_stale_full",
        "cmd_stale_trained",
        "csdw",
        "spindle",
        "a2c2",
        "caf_stale",
        "caf_stale_full",
        "caf_stale_trained",
        "no_wrist",
        "ungated",
        "cand_Dynamic_s42",
        "cand_Dynamic_s43",
        "cand_Dynamic_s44",
    ):
        ev_seed = int(name.rsplit("_s", 1)[1]) if name.startswith("cand_") else 42
        m_seed = ev_seed if name.startswith("cand_Dynamic_") else 42
        kind = (
            "caf_vla"
            if name.startswith("cand_") or name in ("caf_stale", "caf_stale_full", "no_wrist", "ungated")
            else "caf_stale" if name == "caf_stale_trained"
            else "cmd_fresh" if name == "cmd_stale_full"
            else "cmd_stale" if name == "cmd_stale_trained"
            else "vla_cmd" if name == "csdw" else name
        )
        cluster.write_json(
            main / f"{name}.json",
            {
                "pool": "mg12_locked_blind50",
                "model_seed": m_seed,
                "eval_seed": ev_seed,
                "exec_horizon": 8,
                "allow_tf32": False,
                "smoke_run": False,
                "num_inference_timesteps": 4,
                "use_csdw_weights": name == "csdw",
                "interventions": {
                    "force_anchor_wrist": name in ("caf_stale", "caf_stale_full", "cmd_stale_full"),
                    "force_anchor_proprio": name in ("caf_stale_full", "cmd_stale_full"),
                },
                "resolved_fast_cfg": (
                    {
                        "use_wrist_vis": name != "no_wrist",
                        "mode": "ungated" if name == "ungated" else "dual_gated_e2e",
                        "visual_readout_mode": "regime_split_gated",
                        "free_bound_std": None if name == "ungated" else [1.0] * 6,
                        "use_motion_shortfall": False,
                    }
                    if kind in ("caf_vla", "caf_stale", "cmd_fresh", "cmd_stale")
                    else None
                ),
                "policy_kind": kind,
                "per_task": {task: 1.0},
                "episodes": episodes,
            },
        )
    pipeline.summarize(tmp_path, [task], "Dynamic", False, require_companions=False)
    assert (tmp_path / "summary.json").is_file()


def test_spindle_check_gains_allows_zero_motion_gripper_fingers():
    gains = torch.tensor([0.05, 0.05, 0.05, 0.1, 0.1, 0.1, 0.0, 0.0], dtype=torch.float32)
    assert torch.equal(sp.check_gains(gains), gains)


def test_detect_cluster_byted_env_and_cache_cap_override(tmp_path, monkeypatch):
    from caf_vla import ckpt_io

    assert cluster.detect_cluster({"BYTED_NODE_RANK": "1", "BYTED_NUM_NODES": "2"}) == (1, 2)
    monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", "250")
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda p: SimpleNamespace(free=1000 << 30))
    assert ckpt_io.local_cache_cap_gb(tmp_path) == 250.0


def test_generation_barrier_aborts_immediately_on_primary_cancel(tmp_path):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "active"
    cluster.write_json(queue.control / "launch.json", dict(run_uuid="u1", contract_sha="active"))
    cluster.write_json(queue.control / "cancel_u1.json", dict(cancelled=True))
    with pytest.raises(InterruptedError):
        pipeline.generation_barrier(queue, 1, 2, timeout=30)


def test_create_lease_recovers_from_concurrent_unlink_race(tmp_path, monkeypatch):
    import os

    lock = tmp_path / "race.lock"
    orig_open = os.open
    triggered = [False]

    def racing_open(path, flags, mode=0o777):
        if Path(path) == lock and not triggered[0]:
            triggered[0] = True
            raise FileExistsError()
        return orig_open(path, flags, mode)

    monkeypatch.setattr(os, "open", racing_open)
    lease = cluster._create_lease(lock, 600, "tok_race")
    assert lease is not None and lease.attempt_id == "tok_race"
    lock.unlink(missing_ok=True)


def test_drain_splits_large_checkpoints_into_individual_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "dummy_token")
    sync = cluster.HuggingFaceResultsSync(tmp_path, "t_split")
    seen_batches = []
    f_small = tmp_path / "small.json"
    f_big1 = tmp_path / "big1.pt"
    f_big2 = tmp_path / "big2.pt"
    f_small.write_text('{"a": 1}\n', encoding="utf-8")
    f_big1.write_bytes(b"1" * 16)
    f_big2.write_bytes(b"2" * 16)
    for idx, (fp, sz) in enumerate([(f_small, 10), (f_big1, 600 << 20), (f_big2, 700 << 20)]):
        rel = fp.relative_to(tmp_path).as_posix()
        cluster.write_json(
            sync._pending_path(rel),
            dict(repo=sync.repo_id, relative=rel, remote=f"runs/t_split/{rel}", sha256=cluster.sha256_file(fp),
                 size=sz, mtime_ns=fp.stat().st_mtime_ns, attempts=0, next_retry=0),
        )
    monkeypatch.setattr(sync, "_upload", lambda recs, to, lease: (seen_batches.append([r["relative"] for r in recs]), True)[1])
    sync.send_many([], drain=True)
    assert seen_batches == [["small.json"], ["big1.pt"], ["big2.pt"]]


def test_interrupted_raw_download_triggers_refetch(tmp_path, monkeypatch):
    import huggingface_hub

    data = tmp_path / "DATA"
    raw = data / "CAF-VLA" / "raw_datasets"
    cluster.write_json(
        raw / "manifest_sha256.json",
        {"files": {"raw_datasets/mimicgen_120d/stack_d1.hdf5": {"size_bytes": 100, "sha256": "0" * 64}}},
    )
    (data / download_assets.RESNET).write_bytes(b"r")
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: calls.append(kw))
    monkeypatch.setattr(download_assets, "verify_raw", lambda r: None)
    monkeypatch.setattr(download_assets, "verify_model", lambda *a: None)
    monkeypatch.setattr(
        huggingface_hub,
        "HfApi",
        lambda: SimpleNamespace(
            model_info=lambda repo: SimpleNamespace(sha="a" * 40),
            dataset_info=lambda repo: SimpleNamespace(sha="e" * 40),
        ),
    )
    monkeypatch.setattr(
        download_assets,
        "sha256_file",
        lambda p: download_assets.RESNET_SHA256 if Path(p).name == download_assets.RESNET else download_assets.VLACT_SHA256,
    )
    download_assets.download_assets(data, skip_rua=True)
    assert any(c.get("repo_type") == "dataset" for c in calls)
def _make_full_manifest_dir(raw):
    files = {}
    for i in range(12):
        p = raw / "mimicgen_120d" / f"task_{i}.hdf5"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"mg")
        files[f"raw_datasets/mimicgen_120d/task_{i}.hdf5"] = {
            "size_bytes": 2,
            "sha256": cluster.sha256_file(p),
        }
    for i in range(24):
        p = raw / "robocasa_v02_human_raw" / f"t{i}" / "demo.hdf5"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"rc")
        files[f"raw_datasets/robocasa_v02_human_raw/t{i}/demo.hdf5"] = {
            "size_bytes": 2,
            "sha256": cluster.sha256_file(p),
        }
    for i in range(7):
        p = raw / "eval_seeds" / f"s{i}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")
        files[f"raw_datasets/eval_seeds/s{i}.json"] = {
            "size_bytes": 2,
            "sha256": cluster.sha256_file(p),
        }
    for n in ("textures", "fixtures", "generative_textures", "objaverse", "aigen_objs"):
        p = raw / "robocasa_v02_kitchen_assets" / f"{n}.zip"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"pk")
        files[f"raw_datasets/robocasa_v02_kitchen_assets/{n}.zip"] = {
            "size_bytes": 2,
            "sha256": cluster.sha256_file(p),
        }
    cluster.write_json(raw / "manifest_sha256.json", {"files": files})


def test_download_assets_reuses_readonly_parent_and_models(tmp_path, monkeypatch):
    import huggingface_hub

    data = tmp_path / "DATA"
    raw = data / "CAF-VLA" / "raw_datasets"
    _make_full_manifest_dir(raw)
    qwen_dir = data / download_assets.QWEN
    qwen_dir.mkdir(parents=True, exist_ok=True)
    (qwen_dir / "config.json").write_text("{}", encoding="utf-8")
    shard = qwen_dir / "model.safetensors"
    shard.write_bytes(b"weights")
    shard_sha = cluster.sha256_file(shard)
    vlact = data / download_assets.VLACT
    vlact.parent.mkdir(parents=True, exist_ok=True)
    vlact.write_bytes(b"vl")
    (data / download_assets.RESNET).write_bytes(b"rn")

    orig_writable = download_assets._dir_is_writable
    monkeypatch.setattr(
        download_assets,
        "_dir_is_writable",
        lambda p: False if Path(p).resolve() == qwen_dir.resolve() else orig_writable(p),
    )
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: calls.append(kw))
    monkeypatch.setattr(download_assets, "verify_raw", lambda r: None)
    monkeypatch.setattr(
        download_assets,
        "sha256_file",
        lambda p: download_assets.RESNET_SHA256 if Path(p).name == download_assets.RESNET else (
            download_assets.VLACT_SHA256 if Path(p).name == Path(download_assets.VLACT).name else shard_sha
        ),
    )

    class MockApi:
        def model_info(self, repo):
            return SimpleNamespace(sha="b" * 40)

        def list_repo_tree(self, repo, revision=None, recursive=True, expand=True):
            return [SimpleNamespace(path="model.safetensors", lfs=SimpleNamespace(sha256=shard_sha))]

    monkeypatch.setattr(huggingface_hub, "HfApi", MockApi)
    download_assets.download_assets(data, skip_rua=True)
    assert calls == []
    assert not (qwen_dir / "verified_model_sha256.json").exists()
    assert (data / f".verified_model_sha256.{download_assets.QWEN}.json").is_file()
    prov_ro = download_assets.build_assets_provenance(data, raw, skip_rua=True, strict=True)
    assert prov_ro["models"]["Qwen/" + download_assets.QWEN]["revision"] == "b" * 40


def test_download_assets_readonly_mount_falls_back_to_delta(tmp_path, monkeypatch):
    import huggingface_hub

    data = tmp_path / "DATA"
    ro_mount = data / "CAF-VLA"
    ro_mount.mkdir(parents=True, exist_ok=True)
    (ro_mount / "data_marker.txt").write_text("marker", encoding="utf-8")
    (data / download_assets.RESNET).write_bytes(b"rn")
    vlact = data / download_assets.VLACT
    vlact.parent.mkdir(parents=True, exist_ok=True)
    vlact.write_bytes(b"vl")
    qwen_dir = data / download_assets.QWEN
    qwen_dir.mkdir(parents=True, exist_ok=True)
    (qwen_dir / "config.json").write_text("{}", encoding="utf-8")
    (qwen_dir / "model.safetensors").write_bytes(b"w")

    orig_writable = download_assets._dir_is_writable
    monkeypatch.setattr(
        download_assets,
        "_dir_is_writable",
        lambda p: False if Path(p).resolve() == ro_mount.resolve() else orig_writable(p),
    )
    fetched = []

    def fake_dl(**kw):
        fetched.append(kw)
        if kw.get("repo_type") == "dataset":
            _make_full_manifest_dir(Path(kw["local_dir"]) / "raw_datasets")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_dl)
    monkeypatch.setattr(download_assets, "verify_raw", lambda r: None)
    monkeypatch.setattr(download_assets, "verify_model", lambda *a: None)
    monkeypatch.setattr(
        huggingface_hub,
        "HfApi",
        lambda: SimpleNamespace(
            model_info=lambda repo: SimpleNamespace(sha="c" * 40),
            dataset_info=lambda repo: SimpleNamespace(sha="f" * 40),
        ),
    )
    monkeypatch.setattr(
        download_assets,
        "sha256_file",
        lambda p: download_assets.RESNET_SHA256 if Path(p).name == download_assets.RESNET else download_assets.VLACT_SHA256,
    )
    download_assets.download_assets(data, skip_rua=True)
    ds_calls = [c for c in fetched if c.get("repo_type") == "dataset"]
    assert len(ds_calls) == 1
    assert Path(ds_calls[0]["local_dir"]).resolve() == (data / "CAF-VLA_delta").resolve()
    assert ds_calls[0]["allow_patterns"] == ["raw_datasets/**"]
    assert download_assets.resolve_raw_dir(data).resolve() == (data / "CAF-VLA_delta" / "raw_datasets").resolve()


def test_raw_is_complete_handles_list_manifest_and_rejects_empty(tmp_path):
    raw_empty = tmp_path / "empty"
    cluster.write_json(raw_empty / "manifest_sha256.json", {"files": {}})
    assert download_assets._raw_is_complete(raw_empty) is False
    raw_list = tmp_path / "list_ok"
    _make_full_manifest_dir(raw_list)
    doc = cluster.read_json(raw_list / "manifest_sha256.json")
    list_files = [dict(v, path=k) for k, v in doc["files"].items()]
    cluster.write_json(raw_list / "manifest_sha256.json", {"files": list_files})
    assert download_assets._raw_is_complete(raw_list) is True


def test_generation_barrier_ignores_stale_dead_prior_cancel_and_joins_new_run(tmp_path):
    import os
    import threading
    import time

    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "active"
    cluster.write_json(
        queue.control / "launch.json",
        dict(run_uuid="u1_dead", contract_sha="active", job_id="job1", primary_inode=99999999, primary_attempt="old"),
    )
    cancel_p = queue.control / "cancel_u1_dead.json"
    cluster.write_json(cancel_p, dict(cancelled=True))
    os.utime(cancel_p, (time.time() - 30.0, time.time() - 30.0))

    def primary_restart():
        time.sleep(0.25)
        cluster.write_json(
            queue.control / "launch.json",
            dict(run_uuid="u2_live", contract_sha="active", job_id="job2", primary_inode=1, primary_attempt="new"),
        )
        deadline = time.monotonic() + 10.0
        while not (queue.control / "join_1.json").is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        req = None
        for _ in range(40):
            try:
                req = cluster.read_json(queue.control / "join_1.json")
                break
            except (PermissionError, FileNotFoundError, ValueError):
                time.sleep(0.02)
        assert req is not None
        cluster.write_json(
            queue.control / "ready.json",
            dict(
                run_uuid="u2_live",
                contract_sha="active",
                assets_verified=True,
                participants={"1": req["nonce"]},
            ),
        )

    t = threading.Thread(target=primary_restart, daemon=True)
    t.start()
    pipeline.generation_barrier(queue, 1, 2, timeout=15)
    t.join(timeout=5)
    assert queue.run_uuid == "u2_live"


def test_same_job_early_cancel_aborts_immediately_even_when_primary_dead(tmp_path, monkeypatch):
    import os
    import time

    monkeypatch.setenv("ARNOLD_JOB_ID", "same_job_99")
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "active"
    cluster.write_json(
        queue.control / "launch.json",
        dict(run_uuid="u_same", contract_sha="active", job_id="same_job_99", primary_inode=99999999, primary_attempt="dead"),
    )
    cancel_p = queue.control / "cancel_u_same.json"
    cluster.write_json(cancel_p, dict(cancelled=True))
    os.utime(cancel_p, (time.time() - 30.0, time.time() - 30.0))
    with pytest.raises(InterruptedError, match="Primary aborted"):
        pipeline.generation_barrier(queue, 1, 2, timeout=5)


def test_wait_for_stale_rank_lock_primary_and_helper_distinguish_dead_vs_live(tmp_path):
    import os
    import threading
    import time

    control = tmp_path / "cluster_queue"
    control.mkdir(parents=True)
    p_lock = control / "primary.claim"
    p_lock.write_text("dead_tok", encoding="ascii")
    os.utime(p_lock, (time.time() - 700.0, time.time() - 700.0))
    assert pipeline._wait_for_stale_rank_lock(control, p_lock, primary=True, rank=0, contract_sha="c1", max_wait=2.0, poll=0.05) is None
    os.utime(p_lock, None)
    stop = threading.Event()

    def renew():
        while not stop.wait(0.05):
            os.utime(p_lock, None)

    t = threading.Thread(target=renew, daemon=True)
    t.start()
    try:
        with pytest.raises(RuntimeError, match="already running"):
            pipeline._wait_for_stale_rank_lock(control, p_lock, primary=True, rank=0, contract_sha="c1", max_wait=3.0, poll=0.05)
    finally:
        stop.set()
        t.join(timeout=2)


def test_switching_hf_results_repo_reuploads_and_filters_delivery_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "dummy_tok")
    f = tmp_path / "results" / "m.json"
    cluster.write_json(f, {"ok": True})
    uploaded_repos = []

    def fake_run(cmd, input, env, **kw):
        rows = json.loads(input)
        for _p, remote, _d in rows:
            uploaded_repos.append((env["RESULTS_HF_REPO"], remote))

    monkeypatch.setattr(subprocess, "run", fake_run)
    sync_a = cluster.HuggingFaceResultsSync(tmp_path, "t1", results_repo="org/repo-a", remote_prefix="runs/t1")
    sync_a.send(f)
    assert uploaded_repos == [("org/repo-a", "runs/t1/results/m.json")]
    assert cluster.read_json(sync_a._stamp("results/m.json"))["repo"] == "org/repo-a"

    sync_b = cluster.HuggingFaceResultsSync(tmp_path, "t1", results_repo="org/repo-b", remote_prefix="runs/t1")
    sync_b.finish(True)
    receipt_b = cluster.read_json(tmp_path / "DELIVERY_RECEIPT.json")
    assert receipt_b["private_dataset"] == "org/repo-b"
    assert all(item["repo"] == "org/repo-b" for item in receipt_b["verified"])
    assert any(repo == "org/repo-b" and rem == "runs/t1/results/m.json" for repo, rem in uploaded_repos)
    args_a = pipeline.parse_args(["--gpus", "8", "--results-hf-repo", "org/repo-a", "--run-tag", "t1"])
    args_b = pipeline.parse_args(["--gpus", "8", "--results-hf-repo", "org/repo-b", "--run-tag", "t1"])
    assert pipeline.fingerprint(args_a) != pipeline.fingerprint(args_b)


def test_assets_provenance_binds_manifest_and_models_and_blocks_mismatch(tmp_path):
    data = tmp_path / "DATA"
    raw = data / "CAF-VLA" / "raw_datasets"
    _make_full_manifest_dir(raw)
    vlact = data / download_assets.VLACT
    vlact.parent.mkdir(parents=True, exist_ok=True)
    vlact.write_bytes(b"vl")
    (data / download_assets.RESNET).write_bytes(b"rn")
    qwen = data / download_assets.QWEN
    qwen.mkdir(parents=True, exist_ok=True)
    (qwen / "config.json").write_text("{}", encoding="utf-8")
    (qwen / "model.safetensors").write_bytes(b"w1")
    with pytest.raises(FileNotFoundError, match="verified model SHA-256 receipt"):
        download_assets.build_assets_provenance(data, raw, skip_rua=True, strict=True)
    q_repo = "Qwen/" + download_assets.QWEN

    def write_qwen_receipt(rev_val):
        cluster.write_json(
            qwen / "verified_model_sha256.json",
            {
                "repo": q_repo,
                "revision": rev_val,
                "files": {
                    "config.json": cluster.sha256_file(qwen / "config.json"),
                    "model.safetensors": cluster.sha256_file(qwen / "model.safetensors"),
                },
            },
        )

    write_qwen_receipt("")
    with pytest.raises(ValueError, match="verified receipt"):
        download_assets.build_assets_provenance(data, raw, skip_rua=True, strict=True)
    write_qwen_receipt("rev_1")
    p1 = download_assets.build_assets_provenance(data, raw, skip_rua=True, strict=True)
    assert p1["raw_manifest_sha256"] and p1["models"][q_repo]["revision"] == "rev_1"
    (qwen / "model.safetensors").write_bytes(b"w2")
    with pytest.raises(ValueError, match="verified receipt"):
        download_assets.build_assets_provenance(data, raw, skip_rua=True, strict=True)
    write_qwen_receipt("rev_2")
    p2 = download_assets.build_assets_provenance(data, raw, skip_rua=True, strict=True)
    assert p1 != p2


def test_equal_length_corrupt_raw_triggers_single_self_heal_and_delta_priority(tmp_path, monkeypatch):
    import huggingface_hub

    data = tmp_path / "DATA"
    raw = data / "CAF-VLA" / "raw_datasets"
    _make_full_manifest_dir(raw)
    bad_file = raw / "mimicgen_120d" / "task_0.hdf5"
    good_bytes = bad_file.read_bytes()
    bad_file.write_bytes(b"XX")
    assert len(good_bytes) == 2 and download_assets._raw_is_complete(raw) is True
    vlact = data / download_assets.VLACT
    vlact.parent.mkdir(parents=True, exist_ok=True)
    vlact.write_bytes(b"vl")
    (data / download_assets.RESNET).write_bytes(b"rn")
    qwen = data / download_assets.QWEN
    qwen.mkdir(parents=True, exist_ok=True)
    (qwen / "config.json").write_text("{}", encoding="utf-8")
    (qwen / "model.safetensors").write_bytes(b"w1")

    dl_calls = []

    def fake_dl(**kw):
        dl_calls.append(kw)
        if kw.get("repo_type") == "dataset":
            target_bad = Path(kw["local_dir"]) / "raw_datasets/mimicgen_120d/task_0.hdf5"
            target_bad.parent.mkdir(parents=True, exist_ok=True)
            target_bad.write_bytes(good_bytes)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_dl)
    monkeypatch.setattr(download_assets, "verify_model", lambda *a: None)
    monkeypatch.setattr(
        huggingface_hub,
        "HfApi",
        lambda: SimpleNamespace(
            model_info=lambda repo: SimpleNamespace(sha="d" * 40),
            dataset_info=lambda repo: SimpleNamespace(sha="e" * 40),
        ),
    )
    orig_sha = download_assets.sha256_file
    monkeypatch.setattr(
        download_assets,
        "sha256_file",
        lambda p: download_assets.RESNET_SHA256 if Path(p).name == download_assets.RESNET else (
            download_assets.VLACT_SHA256 if Path(p).name == Path(download_assets.VLACT).name else orig_sha(p)
        ),
    )
    download_assets.download_assets(data, skip_rua=True)
    heal_calls = [c for c in dl_calls if c.get("repo_type") == "dataset" and c.get("force_download") is True]
    assert len(heal_calls) == 1
    assert heal_calls[0]["allow_patterns"] == ["raw_datasets/mimicgen_120d/task_0.hdf5"]
    assert bad_file.read_bytes() == good_bytes

    delta_raw = data / "CAF-VLA_delta" / "raw_datasets"
    _make_full_manifest_dir(delta_raw)
    download_assets._mark_delta_verified(delta_raw)
    assert download_assets.resolve_raw_dir(data).resolve() == raw.resolve()
    bad_file.write_bytes(b"XX")
    assert download_assets.resolve_raw_dir(data).resolve() == delta_raw.resolve()


def test_rc24_parallel_kitchen_waves_fan_out_multi_gpu_and_gate_prune(tmp_path, monkeypatch):
    from caf_vla.robocasa_adapter import tasks_for_mode

    monkeypatch.setattr(pipeline, "require_space", lambda *_: None)
    root = tmp_path / "run_rc"
    raw = tmp_path / "raw"
    rc_tasks = tasks_for_mode("rc24")
    r_rc = pipeline.Recipe(root, raw, "rc24", 75000, "12d", 2, "PandaOmron")
    for kind, seed in (("motion", 42), ("motion", 43), ("motion", 44), ("cmd", 42), ("csdw", 42)):
        ck = r_rc.ckpt(kind, seed)
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_bytes(b"slow")
    sp_pt = r_rc.spindle / "PandaOmron.pt"
    sp_pt.parent.mkdir(parents=True, exist_ok=True)
    sp_pt.write_bytes(b"sp")
    queue = cluster.Queue(root, [str(i) for i in range(8)], {})
    queue.contract_sha = "c_rc"
    queue.run_uuid = "u_rc"
    sync = cluster.HuggingFaceResultsSync(root, "run_rc", enabled=False)
    seen_eval_gpus = []
    seen_eval_outs = []
    a2_train_count = [0]

    def fake_run_attempt(cmd, env, log, stop, lease):
        cluster.check_cli(cmd)
        opts = cmd.args

        def val(k):
            return opts[opts.index(k) + 1]

        if cmd.module == "caf_vla.cache_builder":
            out = Path(val("--out_h5"))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"cache")
            if out.suffix == ".npy":
                cluster.write_json(out.with_suffix(".json"), {"ok": True})
            else:
                cluster.write_json(out.with_suffix(".c1.json"), {"ok": True})
        elif cmd.module == "caf_vla.a2c2_adapter":
            a2_train_count[0] += 1
            out = Path(val("--output_dir"))
            out.mkdir(parents=True, exist_ok=True)
            (out / "final.pt").write_bytes(f"a2_v{a2_train_count[0]}".encode() * a2_train_count[0])
            if "--save_peak10_milestones" in opts:
                for j in range(9):
                    (out / f"peak_{j}.pt").write_bytes(f"p_{a2_train_count[0]}".encode())
        elif cmd.module == "caf_vla.train_stage2_fast":
            out = Path(val("--output_dir"))
            out.mkdir(parents=True, exist_ok=True)
            (out / "fast_final.pt").write_bytes(b"ff")
            cluster.write_json(out / "STAGE2_COMPLETE.json", {"ok": True})
            if "--save_swa_soup" in opts:
                (out / "fast_soup.pt").write_bytes(b"soup")
            if "--save_peak10_milestones" in opts:
                for j in range(9):
                    (out / f"fast_peak_{j}.pt").write_bytes(b"fp")
        elif cmd.module == "caf_vla.eval_parallel":
            seen_eval_gpus.append(val("--gpus"))
            out = Path(val("--out_json"))
            seen_eval_outs.append(out.relative_to(r_rc.out).as_posix())
            pool = val("--pool")
            first = evaluation.SEED_POOLS[pool][0]
            total = 30
            if pool.endswith("dev50"):
                j = int(out.stem.split("_")[-1])
                total = 45 if j == 3 else j
            eps = [dict(task=t, ep_seed=first + i, success=i < total) for t in rc_tasks for i in range(50)]
            pk_rc = val("--policy_kind")
            rf_rc = None
            if pk_rc in ("caf_vla", "caf_stale", "cmd_fresh", "cmd_stale"):
                st = out.stem
                rf_rc = {
                    "use_wrist_vis": st != "no_wrist",
                    "mode": "ungated" if st == "ungated" else "dual_gated_e2e",
                    "visual_readout_mode": "regime_split_gated",
                    "free_bound_std": None if st == "ungated" else [1.0] * 6,
                    "use_motion_shortfall": st.startswith("cand_V5") or pk_rc in ("cmd_fresh", "cmd_stale"),
                }
            cluster.write_json(
                out,
                dict(
                    episodes=eps,
                    model_seed=int(val("--model_seed")),
                    eval_seed=int(val("--eval_seed")) if "--eval_seed" in opts else int(val("--model_seed")),
                    exec_horizon=int(val("--exec_horizon")),
                    policy_kind=pk_rc,
                    use_csdw_weights="--expect_csdw" in opts,
                    interventions={
                        "force_anchor_wrist": "--force_anchor_wrist" in opts,
                        "force_anchor_proprio": "--force_anchor_proprio" in opts,
                    },
                    resolved_fast_cfg=rf_rc,
                    pool=pool,
                    allow_tf32=False,
                    smoke_run=False,
                    num_inference_timesteps=4,
                    pooled_sr=total / 50,
                    per_task={t: {} for t in rc_tasks},
                    **(
                        {"fast_ckpt_sha256": cluster.sha256_file(Path(val("--fast_ckpt")))}
                        if "--fast_ckpt" in opts
                        else {}
                    ),
                ),
            )
            if "space_style" in opts:
                cluster.write_json(out.with_suffix(".space_calib.json"), {"calib": True})
        else:
            raise AssertionError(cmd.module)

    monkeypatch.setattr(cluster, "_run_attempt", fake_run_attempt)
    cluster.write_json(root / "base_replay.json", {"total": {"episodes": 1200}, "recommended_mode": "7d"})
    cluster.write_json(
        queue.control / "replay/rc24.done",
        {"contract_sha": "c_rc", "outputs": cluster.output_sizes(root, [root / "base_replay.json"]),
         "output_sha256": cluster.output_shas(root, [root / "base_replay.json"])},
    )
    cluster.write_json(r_rc.pack / "manifest.json", {"tasks": list(rc_tasks), "num_views": 3, "robot_names": ["PandaOmron"], "action_dim": 12, "trajectory_sha256": "a" * 64})
    for fn in ("rgb.npy", "episode_offsets.npy", "fit_256.hdf5", "holdout_256.hdf5", "csdw_weights_gamma0p37.npz"):
        (r_rc.pack / fn).write_bytes(b"d")
    cluster.write_json(
        r_rc.pack / "fit_stats_singletask.json",
        {"schema_version": 63, "b1_diagnostics": {"PandaOmron": {"b1_arm_active_only": True}}},
    )
    cluster.write_json(
        queue.control / "packs/rc24.done",
        {"contract_sha": "c_rc", "outputs": cluster.output_sizes(root, [r_rc.pack / "manifest.json"]),
         "output_sha256": cluster.output_shas(root, [r_rc.pack / "manifest.json"])},
    )
    for s in pipeline.SEEDS:
        ip = r_rc.init_path(s)
        ip.parent.mkdir(parents=True, exist_ok=True)
        ip.write_bytes(b"init")
        cluster.write_json(
            queue.control / "heads" / (ip.stem + ".done"),
            {"contract_sha": "c_rc", "outputs": cluster.output_sizes(root, [ip]),
             "output_sha256": cluster.output_shas(root, [ip])},
        )
    for kind, seed in (("motion", 42), ("motion", 43), ("motion", 44), ("cmd", 42), ("csdw", 42)):
        tc = r_rc.slow_dir(kind, seed) / "TRAINING_COMPLETE.json"
        cluster.write_json(tc, {"ok": True, "final_ckpt_sha256": cluster.sha256_file(r_rc.ckpt(kind, seed))})
        cluster.write_json(
            queue.control / "slow_2" / f"rc24_{kind}_{seed}.done",
            {"contract_sha": "c_rc", "outputs": cluster.output_sizes(root, [tc, r_rc.ckpt(kind, seed)]),
             "output_sha256": cluster.output_shas(root, [tc, r_rc.ckpt(kind, seed)])},
        )
    import hashlib as _hl
    sp_in_sha = _hl.sha256(
        json.dumps(
            [(r_rc.ckpt("cmd", 42).relative_to(root).as_posix(), cluster.sha256_file(r_rc.ckpt("cmd", 42)))],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    cluster.write_json(
        queue.control / "spindle/PandaOmron.done",
        {"contract_sha": "c_rc", "inputs_sha": sp_in_sha,
         "outputs": cluster.output_sizes(root, [sp_pt]),
         "output_sha256": cluster.output_shas(root, [sp_pt])},
    )
    for t in pipeline.CORE6_FAST:
        pf = root / "results" / t / "pilot" / "Base.json"
        cluster.write_json(pf, {"ok": True})
        cluster.write_json(
            queue.control / "pilot" / f"{t}.done",
            {"contract_sha": "c_rc", "outputs": cluster.output_sizes(root, [pf]),
             "output_sha256": cluster.output_shas(root, [pf])},
        )
    cluster.write_json(root / "champion.json", {"candidate": "Base"})
    monkeypatch.setattr(pipeline, "CORE6_FAST", ())
    monkeypatch.setattr(pipeline, "pilot_digest", lambda _r: "p_dig")
    cluster.write_json(
        queue.control / "selection/winner.done",
        {"contract_sha": "c_rc", "inputs_sha": "p_dig",
         "outputs": cluster.output_sizes(root, [root / "champion.json"]),
         "output_sha256": cluster.output_shas(root, [root / "champion.json"])},
    )
    args = pipeline.parse_args(["--gpus", "8", "--rc-mode", "rc24", "--local-only", "--candidates", "Base"])
    assert args.rc_include_csdw is True and args.rc_fast_steps == 120000
    pipeline.run_experiment(args, {"rc24": r_rc}, queue, sync, tmp_path)
    assert len(seen_eval_gpus) == 18
    assert all(g == "0,1,2,3,4,5,6,7" for g in seen_eval_gpus)
    assert set(seen_eval_outs) == {
        "main/vla_motion.json",
        "main/vla_motion_track.json",
        "main/space_style.json",
        "main/vla_cmd.json",
        "main/cmd_fresh.json",
        "main/cmd_stale_full.json",
        "main/cmd_stale_trained.json",
        "main/spindle.json",
        "main/csdw.json",
        "main/a2c2.json",
        "main/cand_Base_s42.json",
        "main/cand_Base_s43.json",
        "main/cand_Base_s44.json",
        "main/caf_stale.json",
        "main/caf_stale_full.json",
        "main/caf_stale_trained.json",
        "main/no_wrist.json",
        "main/ungated.json",
    }
    assert (queue.control / "kitchen/rc24.done").is_file()
    assert pipeline.consumers_finished(r_rc, queue, False, "motion", 42, include_csdw=True, portfolio=("Base",)) is True
    summary = cluster.read_json(root / "summary.json")["rc24"]
    assert "companion" not in summary
    assert set(summary["final"]) == {
        "vla_motion",
        "vla_motion_track",
        "space_style",
        "vla_cmd",
        "cmd_fresh",
        "cmd_stale_full",
        "cmd_stale_trained",
        "spindle",
        "csdw",
        "a2c2",
        "cand_Base_s42",
        "cand_Base_s43",
        "cand_Base_s44",
        "caf_stale",
        "caf_stale_full",
        "caf_stale_trained",
        "no_wrist",
        "ungated",
    }

    seen_eval_gpus.clear()
    seen_eval_outs.clear()
    pipeline.run_experiment(args, {"rc24": r_rc}, queue, sync, tmp_path)
    assert seen_eval_gpus == []

    (r_rc.out / "a2c2" / "final.pt").unlink()
    (queue.control / "kitchen/rc24.done").unlink()
    pipeline.run_experiment(args, {"rc24": r_rc}, queue, sync, tmp_path)
    assert a2_train_count[0] == 2
    assert set(seen_eval_outs) == {"main/a2c2.json"}

    seen_eval_outs.clear()
    orig_a2 = (r_rc.out / "a2c2" / "final.pt").read_bytes()
    (r_rc.out / "a2c2" / "final.pt").write_bytes(b"X" * len(orig_a2))
    pipeline.run_experiment(args, {"rc24": r_rc}, queue, sync, tmp_path)
    assert seen_eval_outs == ["main/a2c2.json"]


def test_companion_strict_validation_catches_missing_dev_and_ckpt_mismatch(tmp_path):
    root = tmp_path / "comp_strict"
    r = pipeline.Recipe(root, tmp_path, "Stack_D1", 6000, "7d", 2, "Panda")
    main_dir = r.out / "main"
    for name, kind, ev_seed in (
        ("vla_motion", "vla_motion", 42),
        ("vla_motion_track", "vla_motion_track", 42),
        ("space_style", "space_style", 42),
        ("vla_cmd", "vla_cmd", 42),
        ("cmd_fresh", "cmd_fresh", 42),
        ("cmd_stale_full", "cmd_fresh", 42),
        ("cmd_stale_trained", "cmd_stale", 42),
        ("spindle", "spindle", 42),
        ("a2c2", "a2c2", 42),
        ("csdw", "vla_cmd", 42),
        ("caf_stale", "caf_vla", 42),
        ("caf_stale_full", "caf_vla", 42),
        ("caf_stale_trained", "caf_stale", 42),
        ("no_wrist", "caf_vla", 42),
        ("ungated", "caf_vla", 42),
        ("cand_Base_s42", "caf_vla", 42),
        ("cand_Base_s43", "caf_vla", 43),
        ("cand_Base_s44", "caf_vla", 44),
    ):
        first = evaluation.SEED_POOLS["mg12_locked_blind50"][0]
        m_seed = ev_seed if name.startswith("cand_Base_") else 42
        cluster.write_json(
            main_dir / f"{name}.json",
            dict(
                episodes=[dict(task=r.task, ep_seed=first + i, success=i < 25) for i in range(50)],
                model_seed=m_seed, eval_seed=ev_seed, exec_horizon=8, policy_kind=kind,
                use_csdw_weights=(name == "csdw"),
                interventions={
                    "force_anchor_wrist": name in ("caf_stale", "caf_stale_full", "cmd_stale_full"),
                    "force_anchor_proprio": name in ("caf_stale_full", "cmd_stale_full"),
                },
                resolved_fast_cfg=(
                    {
                        "use_wrist_vis": name != "no_wrist",
                        "mode": "ungated" if name == "ungated" else "dual_gated_e2e",
                        "visual_readout_mode": "regime_split_gated",
                        "free_bound_std": None if name == "ungated" else [1.0] * 6,
                        "use_motion_shortfall": False,
                    }
                    if kind in ("caf_vla", "caf_stale", "cmd_fresh", "cmd_stale")
                    else None
                ),
                pool="mg12_locked_blind50",
                allow_tf32=False, smoke_run=False, num_inference_timesteps=4,
                pooled_sr=0.5, per_task={r.task: {}},
            ),
        )
    cand_pt = r.out / "cand" / "Base" / "fast_final.pt"
    cand_pt.parent.mkdir(parents=True, exist_ok=True)
    cand_pt.write_bytes(b"real_ckpt")
    with pytest.raises(ValueError, match="Fast checkpoint SHA mismatch"):
        pipeline.summarize(root, [r.task], "Base", False)
    real_sha = cluster.sha256_file(cand_pt)
    for fn in ("cand_Base_s42.json", "caf_stale.json", "caf_stale_full.json"):
        p_j = main_dir / fn
        doc = cluster.read_json(p_j)
        doc["fast_ckpt_sha256"] = real_sha
        cluster.write_json(p_j, doc)
    pipeline.summarize(root, [r.task], "Base", False)
    assert (root / "summary.json").is_file()


def test_dynamic_spec_blind50_isolation_egl_caps_unpin_and_kitchen_preunpacked(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "require_space", lambda *_: None)
    dyn_args = pipeline.CANDIDATES["Dynamic"]
    assert "--paired_gain_init" in dyn_args and dyn_args[dyn_args.index("--paired_gain_init") + 1] == "0.35"
    assert "--paired_gain_lr_mult" in dyn_args and dyn_args[dyn_args.index("--paired_gain_lr_mult") + 1] == "5.0"

    a_dev = pipeline.parse_args(
        ["--gpus", "8", "--local-only", "--eval-non-primary-pool", "dev50", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)]
    )
    a_bl = pipeline.parse_args(
        ["--gpus", "8", "--local-only", "--eval-non-primary-pool", "blind50", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)]
    )
    assert pipeline.fingerprint(a_dev) == pipeline.fingerprint(a_bl)

    assert cluster._nvidia_egl_caps_allowed({"NVIDIA_DRIVER_CAPABILITIES": "compute,utility"}) is False
    assert cluster._nvidia_egl_caps_allowed({"NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics"}) is True
    assert cluster._nvidia_egl_caps_allowed({"NVIDIA_DRIVER_CAPABILITIES": "all"}) is True
    assert cluster._nvidia_egl_caps_allowed({}) is True
    nv_json = tmp_path / "10_nvidia.json"
    nv_json.write_text(json.dumps({"ICD": {"library_path": str(nv_json)}}), encoding="utf-8")
    monkeypatch.setattr(cluster, "_egl_icd_json_is_usable", lambda p, dirs: p == nv_json)
    _, bk = cluster.resolve_egl_vendor_info(
        {"__EGL_VENDOR_LIBRARY_FILENAMES": str(nv_json), "NVIDIA_DRIVER_CAPABILITIES": "compute,utility"}
    )
    assert bk != "nvidia"

    from caf_vla import build_pack, ckpt_io

    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "1")
    monkeypatch.delenv("CAF_ALLOW_SOFTWARE_EGL", raising=False)
    with pytest.raises(RuntimeError, match="forbids software"):
        build_pack._verify_hardware_renderer(active_context=False)
    monkeypatch.delenv("LIBGL_ALWAYS_SOFTWARE", raising=False)

    cache_root = tmp_path / "ckpt_cache"
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache_root))
    entry_dir = cache_root / "entries" / ("resume_" + "a" * 20)
    entry_dir.mkdir(parents=True)
    (entry_dir / "w.bin").write_bytes(b"12345")
    meta = cache_root / "meta"
    ckpt_io._pin_entry_for_pid(meta, "a" * 20)
    assert ckpt_io._has_live_pin(meta, "a" * 20) is True
    assert ckpt_io.unpin_ckpt_for_pid(entry_dir) is True
    assert ckpt_io._has_live_pin(meta, "a" * 20) is False
    n_pruned, b_pruned = ckpt_io.prune_unpinned_cache()
    assert n_pruned == 1 and b_pruned == 5 and not entry_dir.exists()

    assets_pre = tmp_path / "pre_assets"
    for nm in ("textures", "fixtures", "generative_textures", "objaverse", "aigen_objs"):
        sub = (assets_pre / "objects" / nm) if nm in ("objaverse", "aigen_objs") else (assets_pre / nm)
        sub.mkdir(parents=True)
        (sub / "item.xml").write_text("<x/>", encoding="utf-8")
        (sub / ".caf_ready").write_text("0" * 64, encoding="utf-8")
    download_assets.unpack_kitchen(tmp_path / "missing_raw", assets_pre)
    assets_marker_only = tmp_path / "marker_only_assets"
    for nm in ("textures", "fixtures", "generative_textures", "objaverse", "aigen_objs"):
        sub = (assets_marker_only / "objects" / nm) if nm in ("objaverse", "aigen_objs") else (assets_marker_only / nm)
        sub.mkdir(parents=True)
        (sub / ".caf_ready").write_text("0" * 64, encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        download_assets.unpack_kitchen(tmp_path / "missing_raw", assets_marker_only)

    iso_root = tmp_path / "iso_dev50"
    r_iso = pipeline.Recipe(iso_root, tmp_path / "raw", "Stack_D1", 6000, "7d", 2, "Panda")
    for kind_s in ("motion", "cmd", "csdw"):
        ck = r_iso.ckpt(kind_s, 42)
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_bytes(b"slow")
    (r_iso.spindle / "Panda.pt").parent.mkdir(parents=True, exist_ok=True)
    (r_iso.spindle / "Panda.pt").write_bytes(b"sp")
    iso_calls = []

    def sim_iso(cmd):
        iso_calls.append(cmd)
        opts = list(cmd.args)
        if "--out_json" in opts:
            out_p = Path(opts[opts.index("--out_json") + 1])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if "--pool" not in opts:
                cluster.write_json(out_p, {"diagnostic": True})
                return
            pool = opts[opts.index("--pool") + 1]
            first = evaluation.SEED_POOLS[pool][0]
            pk = opts[opts.index("--policy_kind") + 1]
            rf = (
                {
                    "use_wrist_vis": out_p.stem != "no_wrist",
                    "mode": "ungated" if out_p.stem == "ungated" else "dual_gated_e2e",
                    "visual_readout_mode": "regime_split_gated",
                    "free_bound_std": None if out_p.stem == "ungated" else [1.0] * 6,
                    "use_motion_shortfall": False,
                }
                if pk in ("caf_vla", "caf_stale", "cmd_fresh", "cmd_stale")
                else None
            )
            cluster.write_json(
                out_p,
                {
                    "episodes": [dict(ep_seed=first + i, task=r_iso.task, success=i < 30) for i in range(50)],
                    "model_seed": int(opts[opts.index("--model_seed") + 1]),
                    "eval_seed": int(opts[opts.index("--eval_seed") + 1]),
                    "exec_horizon": 8,
                    "policy_kind": pk,
                    "use_csdw_weights": "--expect_csdw" in opts,
                    "interventions": {
                        "force_anchor_wrist": "--force_anchor_wrist" in opts,
                        "force_anchor_proprio": "--force_anchor_proprio" in opts,
                    },
                    "resolved_fast_cfg": rf,
                    "pool": pool,
                    "allow_tf32": False,
                    "smoke_run": False,
                    "num_inference_timesteps": 4,
                    "pooled_sr": 0.6,
                    "per_task": {r_iso.task: {}},
                    **({"fast_ckpt_sha256": cluster.sha256_file(Path(opts[opts.index("--fast_ckpt") + 1]))} if "--fast_ckpt" in opts else {}),
                },
            )
            if pk == "space_style":
                cluster.write_json(out_p.with_suffix(".space_calib.json"), {"calib": True})
        elif "--out_h5" in opts:
            p_h = Path(opts[opts.index("--out_h5") + 1])
            p_h.parent.mkdir(parents=True, exist_ok=True)
            p_h.write_bytes(b"f")
            cluster.write_json(p_h.with_suffix(".json" if p_h.suffix == ".npy" else ".c1.json"), {"ok": True})
        else:
            d_o = Path(opts[opts.index("--output_dir") + 1])
            d_o.mkdir(parents=True, exist_ok=True)
            if cmd.module == "caf_vla.a2c2_adapter":
                (d_o / "final.pt").write_bytes(b"a2")
            else:
                (d_o / "fast_final.pt").write_bytes(b"ff")
                cluster.write_json(d_o / "STAGE2_COMPLETE.json", {"final_ckpt": "fast_final.pt"})

    sync_iso = cluster.HuggingFaceResultsSync(iso_root, "iso", enabled=False)
    pipeline.benchmark(r_iso, ("Base", "Dynamic"), False, False, sync_iso, sim_iso, eval_non_primary_pool="dev50")
    assert (r_iso.out / "main" / "cand_Dynamic_s42.json").is_file()
    assert not (r_iso.out / "main" / "cand_Base_s42.json").exists()
    assert (r_iso.out / "dev_cand" / "cand_Base_s42.json").is_file()
    assert (r_iso.out / "dev_cand" / "cand_Dynamic_s42.json").is_file()
    assert (r_iso.out / "main" / "caf_stale_full.json").is_file()
    pipeline.summarize(iso_root, [r_iso.task], ("Base", "Dynamic"), False, eval_non_primary_pool="dev50")
    s_doc = cluster.read_json(iso_root / "summary.json")["mg12"]
    assert s_doc["selection_protocol"] == "prespecified_primary_blind50_non_primary_dev50"
    assert set(s_doc["candidates"]) == {"Dynamic"}
    assert set(s_doc["dev_candidates"]) == {"Base", "Dynamic"}
    assert "caf_stale_full" in s_doc["final"]
    d_dev = pipeline._mg12_inputs_digest(iso_root, r_iso, ("Base", "Dynamic"), eval_non_primary_pool="dev50")
    d_bl = pipeline._mg12_inputs_digest(iso_root, r_iso, ("Base", "Dynamic"), eval_non_primary_pool="blind50")
    assert d_dev != d_bl
    s_dig_dev_before = pipeline.summary_digest(iso_root, [r_iso.task], ("Base", "Dynamic"), eval_non_primary_pool="dev50")
    pipeline.benchmark(r_iso, ("Base", "Dynamic"), False, False, sync_iso, sim_iso, eval_non_primary_pool="blind50")
    pipeline.summarize(iso_root, [r_iso.task], ("Base", "Dynamic"), False, eval_non_primary_pool="blind50")
    s_doc_bl = cluster.read_json(iso_root / "summary.json")["mg12"]
    assert set(s_doc_bl["candidates"]) == {"Base", "Dynamic"}
    assert s_doc_bl["dev_candidates"] == {}
    assert pipeline.summary_digest(iso_root, [r_iso.task], ("Base", "Dynamic"), eval_non_primary_pool="dev50") == s_dig_dev_before
    pipeline.summarize(iso_root, [r_iso.task], ("Base", "Dynamic"), False, eval_non_primary_pool="dev50")
    s_doc_back = cluster.read_json(iso_root / "summary.json")["mg12"]
    assert set(s_doc_back["candidates"]) == {"Dynamic"}
    assert set(s_doc_back["dev_candidates"]) == {"Base", "Dynamic"}
    rogue_p = r_iso.out / "main" / "rogue_method.json"
    cluster.write_json(rogue_p, {"rogue": True})
    with pytest.raises(ValueError, match="method roster"):
        pipeline.summarize(iso_root, [r_iso.task], ("Base", "Dynamic"), False, eval_non_primary_pool="dev50")
    rogue_p.unlink()

    assert cluster.detect_cluster({"WORLD_SIZE": "16"}) == (0, None)
    assert cluster.detect_cluster({"WORLD_SIZE": "16", "LOCAL_WORLD_SIZE": "8", "NODE_RANK": "1"}) == (1, 2)
    env_pet = cluster.slot_env(["0", "1"], 0, {"PET_NODE_RANK": "1", "PET_NNODES": "2", "OMPI_COMM_WORLD_RANK": "1", "SLURM_NODEID": "1"})
    assert not any(k.startswith(("PET_", "OMPI_", "SLURM_")) for k in env_pet)
    assert "--node-rank=0" in cluster.Command("train", "caf_vla.train_stage1_slow", (), ranks=2).argv(env_pet)
    assert "cmd_stale_full" in s_doc["final"]
    assert "cmd_stale_trained" in s_doc["final"]
    assert "caf_stale_trained" in s_doc["final"]
    direct_src = tmp_path / "direct_nas_fallback.pt"
    direct_src.write_bytes(b"weights")
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "0")
    monkeypatch.setattr(ckpt_io, "is_nas_path", lambda p: True)
    monkeypatch.setattr(ckpt_io, "_stage", lambda *a, **k: (_ for _ in ()).throw(ckpt_io.CkptStageError("full")))
    assert ckpt_io.stage_ckpt_for_load(direct_src) == direct_src.resolve()


def test_stale_old_job_done_does_not_abort_new_helper_job(tmp_path, monkeypatch):
    import os
    import time

    monkeypatch.setenv("ARNOLD_JOB_ID", "new_job_2")
    control = tmp_path / "cluster_queue"
    control.mkdir(parents=True)
    h_lock = control / "helper_1.claim"
    h_lock.write_text("old_helper", encoding="ascii")
    os.utime(h_lock, (time.time() - 50.0, time.time() - 50.0))
    cluster.write_json(control / "launch.json", dict(run_uuid="u_old", contract_sha="c1", job_id="old_job_1", primary_inode=99999, primary_attempt="dead"))
    cluster.write_json(control / "ready.json", dict(run_uuid="u_old", contract_sha="c1", assets_verified=True, participants={"1": "n"}))
    cluster.write_json(control / "done_u_old.json", dict(complete=True))
    res = pipeline._wait_for_stale_rank_lock(control, h_lock, primary=False, rank=1, contract_sha="c1", max_wait=0.2, poll=0.05)
    assert res is None


def test_same_process_equal_length_preserved_mtime_invalidates_commands_enqueue_and_json_tamper(tmp_path, monkeypatch):
    import os

    monkeypatch.setenv("HF_TOKEN", "tok_test")
    root = tmp_path / "tamper"
    r = pipeline.Recipe(root, tmp_path, "Stack_D1", 6000, "7d", 2, "Panda")
    slow_pt = r.ckpt("cmd", 42)
    slow_pt.parent.mkdir(parents=True, exist_ok=True)
    slow_pt.write_bytes(b"SLOW")
    w_pt = r.out / "a2c2" / "final.pt"
    w_pt.parent.mkdir(parents=True, exist_ok=True)
    w_pt.write_bytes(b"AAAA")
    out_j = r.out / "main" / "a2c2.json"
    out_j.parent.mkdir(parents=True, exist_ok=True)
    calls = []

    def exec_cmd(cmd):
        calls.append(cmd)
        out_j.write_text('{"a": 1, "b": 0}\n', encoding="utf-8")

    cc = pipeline.CompletedCommands(r, exec_cmd)
    cmd = r.evaluate("a2c2", out_j, weights=w_pt)
    cc(cmd)
    assert len(calls) == 1 and cc.ready(cmd)

    st_j = out_j.stat()
    out_j.write_text('{"a": 0, "b": 1}\n', encoding="utf-8")
    os.utime(out_j, ns=(st_j.st_atime_ns, st_j.st_mtime_ns))
    assert not cc.ready(cmd)
    cc(cmd)
    assert len(calls) == 2

    st_w = w_pt.stat()
    w_pt.write_bytes(b"BBBB")
    os.utime(w_pt, ns=(st_w.st_atime_ns, st_w.st_mtime_ns))
    assert not cc.ready(cmd)

    sync = cluster.HuggingFaceResultsSync(root, "tamper_tag")
    rel = w_pt.relative_to(root).as_posix()
    cluster.write_json(
        sync._stamp(rel),
        dict(repo=sync.repo_id, remote=f"runs/tamper_tag/{rel}", sha256=cluster.sha256_file(w_pt),
             size=st_w.st_size, mtime_ns=st_w.st_mtime_ns),
    )
    w_pt.write_bytes(b"CCCC")
    os.utime(w_pt, ns=(st_w.st_atime_ns, st_w.st_mtime_ns))
    with sync.serialized() as lease:
        sync._enqueue(w_pt, lease)
    assert rel in sync.pending


def test_verify_job_outputs_rejects_missing_output_sha256_for_json(tmp_path):
    root = tmp_path / "vjo"
    out = root / "results" / "m.json"
    cluster.write_json(out, {"ok": True})
    done = root / "cluster_queue" / "eval" / "m.done"
    cluster.write_json(done, {"contract_sha": "c1", "outputs": cluster.output_sizes(root, [out])})
    assert not cluster.verify_job_outputs(done, "c1")
    cluster.write_json(
        done,
        {"contract_sha": "c1", "outputs": cluster.output_sizes(root, [out]),
         "output_sha256": cluster.output_shas(root, [out])},
    )
    assert cluster.verify_job_outputs(done, "c1")


def test_weight_sha_or_archived_survives_pruned_slow_weight(tmp_path):
    root = tmp_path / "pruned_race"
    r = pipeline.Recipe(root, tmp_path, "rc24", 75000, "7d", 2, "PandaOmron")
    p = r.ckpt("motion", 42)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"slow_weights_bytes")
    h1 = pipeline._weight_sha_or_archived(p)
    cluster.write_json(p.with_suffix(".archived.json"), {"sha256": h1})
    p.unlink()
    assert pipeline._weight_sha_or_archived(p) == h1


def test_generation_barrier_ignores_expired_claim_cancel_done_without_job_id(tmp_path, monkeypatch):
    import os
    import time

    for k in ("ARNOLD_TRIAL_ID", "ARNOLD_JOB_ID", "MLP_TASK_ID", "SLURM_JOB_ID", "VOLCANO_JOB_NAME"):
        monkeypatch.delenv(k, raising=False)
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.contract_sha = "c1"
    control = queue.control
    p_claim = control / "primary.claim"
    p_claim.parent.mkdir(parents=True, exist_ok=True)
    p_claim.write_text("old_attempt", encoding="ascii")
    old_t = time.time() - 700.0
    os.utime(p_claim, (old_t, old_t))
    st = p_claim.stat()
    cluster.write_json(
        control / "launch.json",
        dict(run_uuid="u_dead", contract_sha="c1", job_id="", primary_inode=st.st_ino, primary_attempt="old_attempt"),
    )
    c_p = control / "cancel_u_dead.json"
    cluster.write_json(c_p, {"cancelled": True})
    os.utime(c_p, (old_t, old_t))
    cluster.write_json(control / "done_u_dead.json", {"complete": False})
    with pytest.raises(TimeoutError):
        pipeline.generation_barrier(queue, 1, 2, timeout=0.05)


def test_run_streaming_aborts_before_popen_when_already_cancelled(tmp_path, monkeypatch):
    import threading

    stop = threading.Event()
    stop.set()
    spawned = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: spawned.append(1))
    cmd = pipeline.command("mg", "scripts.egl_preflight", "--suite", "mg")
    with pytest.raises(InterruptedError):
        cluster.run_streaming(cmd, {}, tmp_path / "run.log", stop)
    assert spawned == []


def test_weight_sha_or_archived_toctou_race_falls_back_to_archived_json(tmp_path, monkeypatch):
    root = tmp_path / "toctou"
    r = pipeline.Recipe(root, tmp_path, "rc24", 75000, "7d", 2, "PandaOmron")
    p = r.ckpt("motion", 42)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"slow_bytes_123")
    h1 = cluster.sha256_file(p)
    cluster.write_json(p.with_suffix(".archived.json"), {"sha256": h1})

    def racing_sha(target):
        Path(target).unlink(missing_ok=True)
        raise FileNotFoundError(target)

    monkeypatch.setattr(pipeline, "sha256_file", racing_sha)
    assert pipeline._weight_sha_or_archived(p) == h1


def test_unpack_kitchen_catches_equal_length_crc_tamper(tmp_path):
    from zipfile import ZipFile

    raw = tmp_path / "raw"
    zdir = raw / "robocasa_v02_kitchen_assets"
    zdir.mkdir(parents=True, exist_ok=True)
    for name in ("textures", "fixtures", "generative_textures", "objaverse", "aigen_objs"):
        with ZipFile(zdir / f"{name}.zip", "w") as zf:
            zf.writestr(f"{name}/asset.txt", f"good_{name}")
    assets = tmp_path / "assets"
    download_assets.unpack_kitchen(raw, assets)
    target = assets / "textures" / "asset.txt"
    assert target.read_text(encoding="utf-8") == "good_textures"
    target.write_text("BAD!_textures", encoding="utf-8")
    download_assets.unpack_kitchen(raw, assets)
    assert target.read_text(encoding="utf-8") == "good_textures"


def test_multi_value_slow_ckpt_in_completed_commands_snapshot(tmp_path):
    import os

    root = tmp_path / "spindle_multi"
    r1 = pipeline.Recipe(root, tmp_path, "Stack_D1", 6000, "7d", 2, "Panda")
    r2 = pipeline.Recipe(root, tmp_path, "Square_D2", 6000, "7d", 2, "Panda")
    p1 = r1.ckpt("cmd", 42)
    p2 = r2.ckpt("cmd", 42)
    for p, b in ((p1, b"SLOW_ONE"), (p2, b"SLOW_TWO")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    out_pt = r1.spindle / "Panda.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    cmd = pipeline.calibration([r1, r2])
    calls = []

    def exec_cmd(_c):
        calls.append(1)
        out_pt.write_bytes(b"spindle_calib")

    cc = pipeline.CompletedCommands(r1, exec_cmd)
    cc(cmd)
    assert len(calls) == 1 and cc.ready(cmd)
    st2 = p2.stat()
    p2.write_bytes(b"SLOW_MOD")
    os.utime(p2, ns=(st2.st_atime_ns, st2.st_mtime_ns))
    assert not cc.ready(cmd)


def test_verify_job_outputs_and_finish_reject_mismatched_slow_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "tok_test")
    root = tmp_path / "slow_mismatch"
    r = pipeline.Recipe(root, tmp_path, "rc24", 75000, "7d", 2, "PandaOmron")
    ckpt = r.ckpt("csdw", 42)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"ORIG_SLOW")
    orig_sha = cluster.sha256_file(ckpt)
    tc = r.slow_dir("csdw", 42) / "TRAINING_COMPLETE.json"
    cluster.write_json(tc, {"final_ckpt_sha256": orig_sha})
    done = root / "cluster_queue" / "slow_2" / "rc24_csdw_42.done"
    cluster.write_json(
        done,
        {
            "contract_sha": "c1",
            "outputs": cluster.output_sizes(root, [tc, ckpt]),
            "output_sha256": cluster.output_shas(root, [tc, ckpt]),
        },
    )
    assert cluster.verify_job_outputs(done, "c1")
    ckpt.write_bytes(b"EVIL_SLOW")
    assert not cluster.verify_job_outputs(done, "c1")

    sync = cluster.HuggingFaceResultsSync(root, "t_slow_bad")
    with pytest.raises(cluster.ArtifactMismatch):
        sync.finish(complete=True)


def test_finish_rejects_modified_benchmark_pt_and_cancel_mid_upload(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "tok_test")
    root = tmp_path / "fin_checks"
    pt = root / "results" / "Stack_D1" / "a2c2" / "final.pt"
    pt.parent.mkdir(parents=True, exist_ok=True)
    pt.write_bytes(b"ORIG_A2")
    done = root / "cluster_queue" / "benchmark" / "Stack_D1.done"
    cluster.write_json(
        done,
        {"contract_sha": "c1", "outputs": cluster.output_sizes(root, [pt]), "output_sha256": cluster.output_shas(root, [pt])},
    )
    pt.write_bytes(b"MOD!_A2")
    sync = cluster.HuggingFaceResultsSync(root, "t_fin_bm")
    with pytest.raises(cluster.ArtifactMismatch):
        sync.finish(complete=True)

    root2 = tmp_path / "fin_cancel"
    sync2 = cluster.HuggingFaceResultsSync(root2, "t_fin_c", enabled=False)
    cancelled = [False]
    orig_write = cluster.write_json

    def trip_cancel(p, doc, **kw):
        orig_write(p, doc, **kw)
        if Path(p).name == "DELIVERY_RECEIPT.json" and doc.get("complete") is True:
            cancelled[0] = True

    monkeypatch.setattr(cluster, "write_json", trip_cancel)
    res = sync2.finish(complete=True, cancel_check=lambda: cancelled[0])
    assert res is False
    assert cluster.read_json(root2 / "DELIVERY_RECEIPT.json")["complete"] is False


def test_consumers_finished_invalidates_spindle_on_sibling_cmd_change(tmp_path):
    root = tmp_path / "sp_cons"
    r1 = pipeline.Recipe(root, tmp_path, "Stack_D1", 6000, "7d", 2, "Panda")
    r2 = pipeline.Recipe(root, tmp_path, "Square_D2", 6000, "7d", 2, "Panda")
    p1 = r1.ckpt("cmd", 42)
    p2 = r2.ckpt("cmd", 42)
    for p, b in ((p1, b"CMD1"), (p2, b"CMD2")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    sp = r1.spindle / "Panda.pt"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_bytes(b"SP")
    queue = cluster.Queue(root, ["0"], {})
    queue.contract_sha = "c1"
    recipes = {"Stack_D1": r1, "Square_D2": r2}
    sp_sha = pipeline._spindle_inputs_digest(root, [r1, r2])
    cluster.write_json(
        queue.control / "spindle/Panda.done",
        {"contract_sha": "c1", "inputs_sha": sp_sha, "outputs": cluster.output_sizes(root, [sp]), "output_sha256": cluster.output_shas(root, [sp])},
    )
    sel = root / "champion.json"
    cluster.write_json(sel, {"candidate": "Base"})
    for _, sk, ss in pipeline.slow_schedule(("Stack_D1",), False):
        cp = r1.ckpt(sk, ss)
        cp.parent.mkdir(parents=True, exist_ok=True)
        if not cp.exists():
            cp.write_bytes(b"S")
    bm_out = r1.out / "main" / "caf_42.json"
    cluster.write_json(bm_out, {"ok": True})
    bm_sha = pipeline._mg12_inputs_digest(root, r1)
    cluster.write_json(
        queue.control / "benchmark/Stack_D1.done",
        {"contract_sha": "c1", "inputs_sha": bm_sha, "outputs": cluster.output_sizes(root, [bm_out]), "output_sha256": cluster.output_shas(root, [bm_out])},
    )
    assert pipeline.consumers_finished(r1, queue, False, "cmd", 42, recipes=recipes) is True
    assert pipeline.consumers_finished(r1, queue, False, "motion", 42, recipes=recipes) is True
    assert pipeline.consumers_finished(r1, queue, False, "csdw", 42, recipes=recipes) is True
    p2.write_bytes(b"CMDX")
    assert pipeline.consumers_finished(r1, queue, False, "cmd", 42, recipes=recipes) is False
    assert pipeline.consumers_finished(r1, queue, False, "motion", 42, recipes=recipes) is False
    assert pipeline.consumers_finished(r1, queue, False, "csdw", 42, recipes=recipes) is False


def test_finish_detects_mid_delivery_slow_swap_spindle_swap_and_prune_cancel(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "tok_test")
    root = tmp_path / "fin_mid"
    r = pipeline.Recipe(root, tmp_path, "rc24", 75000, "7d", 2, "PandaOmron")
    ckpt = r.ckpt("csdw", 42)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"ORIG_SLOW")
    orig_sha = cluster.sha256_file(ckpt)
    tc = r.slow_dir("csdw", 42) / "TRAINING_COMPLETE.json"
    cluster.write_json(tc, {"final_ckpt_sha256": orig_sha})
    sync = cluster.HuggingFaceResultsSync(root, "t_mid_swap")

    def mutating_send_many(paths, *a, **kw):
        ckpt.write_bytes(b"SWAPPED!!")

    monkeypatch.setattr(sync, "send_many", mutating_send_many)
    with pytest.raises(cluster.ArtifactMismatch):
        sync.finish(complete=True)

    root2 = tmp_path / "fin_spindle"
    sp = root2 / "spindle" / "mg" / "Panda.pt"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_bytes(b"SP1")
    cluster.write_json(
        root2 / "cluster_queue" / "spindle" / "Panda.done",
        {"contract_sha": "c1", "outputs": cluster.output_sizes(root2, [sp]), "output_sha256": cluster.output_shas(root2, [sp])},
    )
    sp.write_bytes(b"SP2")
    sync2 = cluster.HuggingFaceResultsSync(root2, "t_sp_swap")
    with pytest.raises(cluster.ArtifactMismatch):
        sync2.finish(complete=True)

    root3 = tmp_path / "fin_prune_cancel"
    sync3 = cluster.HuggingFaceResultsSync(root3, "t_pc", enabled=False)
    cancelled = [False]
    res = sync3.finish(
        complete=True,
        cancel_check=lambda: cancelled[0],
        pre_receipt_hook=lambda: cancelled.__setitem__(0, True),
    )
    assert res is False
    assert cluster.read_json(root3 / "DELIVERY_RECEIPT.json")["complete"] is False

    root4 = tmp_path / "fin_swapback"
    sp4 = root4 / "spindle" / "mg" / "Panda.pt"
    sp4.parent.mkdir(parents=True, exist_ok=True)
    sp4.write_bytes(b"ORIG_SP")
    orig_sp_sha = cluster.sha256_file(sp4)
    cluster.write_json(
        root4 / "cluster_queue" / "spindle" / "Panda.done",
        {"contract_sha": "c1", "outputs": cluster.output_sizes(root4, [sp4]), "output_sha256": cluster.output_shas(root4, [sp4])},
    )
    sync4 = cluster.HuggingFaceResultsSync(root4, "t_sb")
    rel4 = sp4.relative_to(root4).as_posix()

    def swapback_send(paths, *a, **kw):
        cluster.write_json(
            sync4._stamp(rel4),
            dict(repo=sync4.repo_id, remote=f"runs/t_sb/{rel4}", sha256="f" * 64, size=7, mtime_ns=sp4.stat().st_mtime_ns),
        )

    monkeypatch.setattr(sync4, "send_many", swapback_send)
    with pytest.raises(cluster.ArtifactMismatch, match="Delivered SHA mismatch"):
        sync4.finish(complete=True)

    root5 = tmp_path / "fin_pruned_missing_v"
    r5 = pipeline.Recipe(root5, tmp_path, "rc24", 75000, "7d", 2, "PandaOmron")
    ck5 = r5.ckpt("motion", 42)
    ck5.parent.mkdir(parents=True, exist_ok=True)
    arch_sha5 = "a" * 64
    rel5 = ck5.relative_to(root5).as_posix()
    cluster.write_json(ck5.with_suffix(".archived.json"), {"sha256": arch_sha5, "repo": "org/wrong-repo", "remote": f"runs/t_pmv/{rel5}"})
    cluster.write_json(r5.slow_dir("motion", 42) / "TRAINING_COMPLETE.json", {"final_ckpt_sha256": arch_sha5})
    sync5 = cluster.HuggingFaceResultsSync(root5, "t_pmv")
    monkeypatch.setattr(sync5, "send_many", lambda *a, **kw: None)
    with pytest.raises(cluster.ArtifactMismatch, match="archived checkpoint identity"):
        sync5.finish(complete=True)
    arch_rec5 = {"sha256": arch_sha5, "repo": sync5.repo_id, "remote": f"runs/t_pmv/{rel5}", "size": 10, "mtime_ns": 100}
    cluster.write_json(ck5.with_suffix(".archived.json"), arch_rec5)
    with pytest.raises(cluster.ArtifactMismatch, match="archived checkpoint identity"):
        sync5.finish(complete=True)
    cluster.write_json(sync5._stamp(rel5), dict(arch_rec5, mtime_ns=200))
    with pytest.raises(cluster.ArtifactMismatch, match="archived checkpoint identity"):
        sync5.finish(complete=True)
    cluster.write_json(sync5._stamp(rel5), arch_rec5)
    assert sync5.finish(complete=True) is True


def test_explicit_attempt_id_matches_between_primary_and_helper(monkeypatch):
    monkeypatch.setenv("CAF_ATTEMPT_ID", "attempt-2")
    monkeypatch.setenv("SLURM_JOB_ID", "4512")
    assert pipeline._current_job_id() == "attempt-2"


def test_r11_offline_finish_runs_integrity_and_checks_pilot_selection_and_delta_precedence(tmp_path, monkeypatch):
    root = tmp_path / "offline_fin"
    sync = cluster.HuggingFaceResultsSync(root, "t_off", enabled=False)
    calls = []

    def bad_integrity():
        calls.append(1)
        raise cluster.ArtifactMismatch("Missing pilot or benchmark marker in offline mode")

    with pytest.raises(cluster.ArtifactMismatch, match="Missing pilot or benchmark"):
        sync.finish(complete=True, integrity_check=bad_integrity)
    assert len(calls) == 1

    good_calls = []
    assert sync.finish(complete=True, integrity_check=lambda: good_calls.append(1)) is True
    assert len(good_calls) == 2

    bad_root = tmp_path / "corrupt_mount_vs_delta"
    mount_raw = bad_root / "CAF-VLA" / "raw_datasets"
    delta_raw = bad_root / "CAF-VLA_delta" / "raw_datasets"

    def write_bench_tree(raw_dir, *, corrupt_first=False):
        files = {}
        def add(rel, payload):
            p = raw_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(payload)
            files[f"raw_datasets/{rel}"] = {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
            }
        for i in range(12):
            add(f"mimicgen_120d/t{i}.hdf5", f"mg_data_{i:02d}".encode())
        for i in range(24):
            add(f"robocasa_v02_human_raw/t{i}/demo.hdf5", f"rc_data_{i:02d}".encode())
        for i in range(7):
            add(f"eval_seeds/s{i}.json", f'{{"s":{i}}}'.encode())
        for n in ("textures", "fixtures", "generative_textures", "objaverse", "aigen_objs"):
            add(f"robocasa_v02_kitchen_assets/{n}.zip", f"zip_{n}".encode())
        (raw_dir / "manifest_sha256.json").write_text(json.dumps({"files": files}), encoding="utf-8")
        if corrupt_first:
            (raw_dir / "mimicgen_120d/t0.hdf5").write_bytes(b"XX_data_00")

    write_bench_tree(mount_raw, corrupt_first=True)
    write_bench_tree(delta_raw, corrupt_first=False)
    resolved = download_assets.resolve_raw_dir(bad_root)
    assert resolved == delta_raw.resolve()
    download_assets.verify_raw(resolved)

    cluster.write_json(mount_raw / "manifest_sha256.json", {"files": {"raw_datasets/mimicgen_120d/t0.hdf5": {"size_bytes": 10}}})
    assert download_assets.resolve_raw_dir(bad_root) == delta_raw.resolve()

    fresh_root = tmp_path / "healthy_mount_beats_stale_delta"
    m_b = fresh_root / "CAF-VLA" / "raw_datasets"
    d_a = fresh_root / "CAF-VLA_delta" / "raw_datasets"
    write_bench_tree(m_b, corrupt_first=False)
    write_bench_tree(d_a, corrupt_first=False)
    download_assets._mark_delta_verified(d_a)
    assert download_assets.resolve_raw_dir(fresh_root) == m_b.resolve()

    off_arch_root = tmp_path / "offline_arch_rejected"
    r_oa = pipeline.Recipe(off_arch_root, tmp_path, "rc24", 75000, "7d", 2, "PandaOmron")
    ck_oa = r_oa.ckpt("motion", 42)
    ck_oa.parent.mkdir(parents=True, exist_ok=True)
    sha_oa = "b" * 64
    cluster.write_json(r_oa.slow_dir("motion", 42) / "TRAINING_COMPLETE.json", {"final_ckpt_sha256": sha_oa})
    cluster.write_json(ck_oa.with_suffix(".archived.json"), {"sha256": sha_oa})
    cluster.write_json(off_arch_root / "DELIVERY_RECEIPT.json", {"complete": True})
    sync_oa = cluster.HuggingFaceResultsSync(off_arch_root, "t_oa", enabled=False)
    with pytest.raises(cluster.ArtifactMismatch, match="Offline run requires local slow checkpoint"):
        sync_oa.finish(complete=True)
    assert cluster.read_json(off_arch_root / "DELIVERY_RECEIPT.json")["complete"] is False

    cluster.write_json(off_arch_root / "DELIVERY_RECEIPT.json", {"complete": True})
    sync_perm = cluster.HuggingFaceResultsSync(off_arch_root, "t_perm", enabled=False)
    sync_perm.fatal = PermissionError("stale perm fail")
    with pytest.raises(PermissionError):
        sync_perm.finish(complete=True)
    assert cluster.read_json(off_arch_root / "DELIVERY_RECEIPT.json")["complete"] is False

    send_fail_root = tmp_path / "send_fail_receipt"
    cluster.write_json(send_fail_root / "DELIVERY_RECEIPT.json", {"complete": True})
    sync_sf = cluster.HuggingFaceResultsSync(send_fail_root, "t_sf", enabled=False)
    monkeypatch.setattr(sync_sf, "send", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("send boom")))
    with pytest.raises(RuntimeError, match="send boom"):
        sync_sf.finish(complete=True)
    assert cluster.read_json(send_fail_root / "DELIVERY_RECEIPT.json")["complete"] is False

    ov_root = tmp_path / "overflow_and_nested"
    ov_mount = ov_root / "CAF-VLA" / "raw_datasets"
    ov_delta = ov_root / "CAF-VLA_delta" / "raw_datasets"
    write_bench_tree(ov_mount, corrupt_first=False)
    write_bench_tree(ov_delta, corrupt_first=False)
    ov_man = cluster.read_json(ov_mount / "manifest_sha256.json")
    first_k = next(iter(ov_man["files"]))
    ov_man["files"][first_k]["size_bytes"] = float("1e309")
    (ov_mount / "manifest_sha256.json").write_text(json.dumps(ov_man), encoding="utf-8")
    assert download_assets.resolve_raw_dir(ov_root) == ov_delta.resolve()

    nested_root = tmp_path / "nested_zip_rejected"
    nested_raw = nested_root / "CAF-VLA" / "raw_datasets"
    write_bench_tree(nested_raw, corrupt_first=False)
    nest_man = cluster.read_json(nested_raw / "manifest_sha256.json")
    old_zk = "raw_datasets/robocasa_v02_kitchen_assets/textures.zip"
    nest_p = nested_raw / "evil/robocasa_v02_kitchen_assets/textures.zip"
    nest_p.parent.mkdir(parents=True, exist_ok=True)
    nest_p.write_bytes(b"zip_textures")
    nest_man["files"]["raw_datasets/evil/robocasa_v02_kitchen_assets/textures.zip"] = nest_man["files"].pop(old_zk)
    cluster.write_json(nested_raw / "manifest_sha256.json", nest_man)
    with pytest.raises(ValueError, match="Incomplete dataset"):
        download_assets.verify_raw(nested_raw)

    bound_root = tmp_path / "bound_delta_supersedes_ro_mount"
    ro_m = bound_root / "CAF-VLA" / "raw_datasets"
    bd_d = bound_root / "CAF-VLA_delta" / "raw_datasets"
    write_bench_tree(ro_m, corrupt_first=False)
    write_bench_tree(bd_d, corrupt_first=False)
    ro_man_sha = cluster.sha256_file(ro_m / "manifest_sha256.json")
    download_assets._mark_delta_verified(bd_d, source_mount_manifest_sha=ro_man_sha)
    assert download_assets.resolve_raw_dir(bound_root) == bd_d.resolve()
    (ro_m / "mimicgen_120d/t0.hdf5").write_bytes(b"mg_v2_new")
    ro_doc = cluster.read_json(ro_m / "manifest_sha256.json")
    ro_doc["files"]["raw_datasets/mimicgen_120d/t0.hdf5"] = {
        "sha256": cluster.sha256_file(ro_m / "mimicgen_120d/t0.hdf5"),
        "size_bytes": 9,
    }
    cluster.write_json(ro_m / "manifest_sha256.json", ro_doc)
    assert download_assets.resolve_raw_dir(bound_root) == ro_m.resolve()

    rev_dir = tmp_path / "rev_validation"
    rev_dir.mkdir()
    (rev_dir / "config.json").write_text("{}", encoding="utf-8")
    (rev_dir / "model.safetensors").write_bytes(b"weights")
    for bad_rev in ("   ", True, 123, ""):
        cluster.write_json(
            rev_dir / "verified_model_sha256.json",
            {
                "repo": "Qwen/" + download_assets.QWEN,
                "revision": bad_rev,
                "files": {
                    "config.json": cluster.sha256_file(rev_dir / "config.json"),
                    "model.safetensors": cluster.sha256_file(rev_dir / "model.safetensors"),
                },
            },
        )
        with pytest.raises(ValueError, match="inventory mismatch"):
            download_assets.verify_model(rev_dir, "Qwen/" + download_assets.QWEN)

    cfg_dir = tmp_path / "cfg_tamper_online"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (cfg_dir / "model.safetensors").write_bytes(b"weights")
    cfg_blob = download_assets._git_blob_sha1(cfg_dir / "config.json")
    w_sha = cluster.sha256_file(cfg_dir / "model.safetensors")
    cfg_api = SimpleNamespace(
        list_repo_tree=lambda *a, **kw: [
            SimpleNamespace(path="model.safetensors", lfs=SimpleNamespace(sha256=w_sha)),
            SimpleNamespace(path="config.json", lfs=None, blob_id=cfg_blob),
        ]
    )
    download_assets.verify_model(cfg_dir, "Qwen/" + download_assets.QWEN, cfg_api, "rev_ok")
    assert download_assets._model_ready_local(cfg_dir, "Qwen/" + download_assets.QWEN, "rev_ok") is True
    (cfg_dir / "config.json").write_text('{"a": 2}', encoding="utf-8")
    assert download_assets._model_ready_local(cfg_dir, "Qwen/" + download_assets.QWEN, "rev_ok") is False
    with pytest.raises(ValueError, match="checksum mismatch"):
        download_assets.verify_model(cfg_dir, "Qwen/" + download_assets.QWEN, cfg_api, "rev_ok")


def test_r15_delivery_retry_offline_delta_binding_and_model_receipt_hardening(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setenv("HF_TOKEN", "tok_r15")
    root = tmp_path / "retry_delivery"
    res_f = root / "results" / "m.json"
    cluster.write_json(res_f, {"ok": True})
    sync = cluster.HuggingFaceResultsSync(root, "t_r15_retry")
    allow_upload = [False]

    def fake_upload(records, timeout, lease):
        if not allow_upload[0]:
            for rec in records:
                rec["attempts"] += 1
                rec["next_retry"] = 0
                sync._store_pending(sync._pending_path(rec["relative"]), rec, lease)
            return False
        for rec in records:
            rel = rec["relative"]
            path = sync._local(rel)
            if (
                rec.get("repo") != sync.repo_id
                or rec["remote"] != f"{sync.remote_prefix}/{rel}"
                or not path.is_file()
                or path.stat().st_size != rec["size"]
                or cluster.sha256_file(path) != rec["sha256"]
            ):
                raise cluster.ArtifactMismatch(f"Pending artifact changed: {rel}")
            cluster.write_json(
                sync._stamp(rel),
                {k: rec[k] for k in ("repo", "remote", "sha256", "size", "mtime_ns")},
                lease=lease,
            )
            sync._remove_pending(sync._pending_path(rel), lease)
        return True

    monkeypatch.setattr(sync, "_upload", fake_upload)
    with pytest.raises(RuntimeError, match="Delivery incomplete"):
        sync.finish(complete=True)
    rec_disk = root / "DELIVERY_RECEIPT.json"
    assert cluster.read_json(rec_disk)["complete"] is False
    pend_rec = cluster.read_json(sync._pending_path("DELIVERY_RECEIPT.json"))
    assert pend_rec["sha256"] == cluster.sha256_file(rec_disk)
    allow_upload[0] = True
    assert sync.finish(complete=True) is True
    assert cluster.read_json(rec_disk)["complete"] is True

    root_corrupt = tmp_path / "corrupt_pending"
    cluster.write_json(root_corrupt / "DELIVERY_RECEIPT.json", {"complete": True})
    sync_c = cluster.HuggingFaceResultsSync(root_corrupt, "t_r15_corrupt")
    sync_c.pending_dir.mkdir(parents=True, exist_ok=True)
    (sync_c.pending_dir / "bad.json").write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(sync_c, "send_many", lambda *a, **kw: None)
    with pytest.raises(ValueError):
        sync_c.finish(complete=True)
    assert cluster.read_json(root_corrupt / "DELIVERY_RECEIPT.json")["complete"] is False

    root_missing_rel = tmp_path / "missing_rel_pending"
    cluster.write_json(root_missing_rel / "DELIVERY_RECEIPT.json", {"complete": True})
    sync_mr = cluster.HuggingFaceResultsSync(root_missing_rel, "t_r15_mr")
    cluster.write_json(sync_mr.pending_dir / "norel.json", {"sha256": "0" * 64})
    monkeypatch.setattr(sync_mr, "send_many", lambda *a, **kw: None)
    with pytest.raises(KeyError):
        sync_mr.finish(complete=True)
    assert cluster.read_json(root_missing_rel / "DELIVERY_RECEIPT.json")["complete"] is False

    root_perm_fail = tmp_path / "perm_replace_fail"
    rec_pf = root_perm_fail / "DELIVERY_RECEIPT.json"
    cluster.write_json(rec_pf, {"complete": True})
    sync_pf = cluster.HuggingFaceResultsSync(root_perm_fail, "t_r15_pf", enabled=False)
    orig_wj_pf = cluster.write_json
    monkeypatch.setattr(cluster, "write_json", lambda *a, **kw: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(PermissionError):
        sync_pf.finish(complete=True)
    assert not rec_pf.exists()
    monkeypatch.setattr(cluster, "write_json", orig_wj_pf)

    d_root = tmp_path / "offline_delta_no_rebind"
    m_c = d_root / "CAF-VLA" / "raw_datasets"
    d_b = d_root / "CAF-VLA_delta" / "raw_datasets"
    _make_full_manifest_dir(m_c)
    _make_full_manifest_dir(d_b)
    (m_c / "mimicgen_120d/task_0.hdf5").write_bytes(b"C_V2")
    mc_doc = cluster.read_json(m_c / "manifest_sha256.json")
    mc_doc["files"]["raw_datasets/mimicgen_120d/task_0.hdf5"] = {
        "size_bytes": 4,
        "sha256": cluster.sha256_file(m_c / "mimicgen_120d/task_0.hdf5"),
    }
    cluster.write_json(m_c / "manifest_sha256.json", mc_doc)
    download_assets._mark_delta_verified(d_b, source_mount_manifest_sha="a" * 64)
    assert download_assets.resolve_raw_dir(d_root) == m_c.resolve()
    q_dir = d_root / download_assets.QWEN
    q_dir.mkdir(parents=True, exist_ok=True)
    (q_dir / "config.json").write_text("{}", encoding="utf-8")
    (q_dir / "model.safetensors").write_bytes(b"qw")
    cluster.write_json(
        q_dir / "verified_model_sha256.json",
        {
            "repo": "Qwen/" + download_assets.QWEN,
            "revision": "rev_q",
            "files": {
                "config.json": cluster.sha256_file(q_dir / "config.json"),
                "model.safetensors": cluster.sha256_file(q_dir / "model.safetensors"),
            },
        },
    )
    vl = d_root / download_assets.VLACT
    vl.parent.mkdir(parents=True, exist_ok=True)
    vl.write_bytes(b"vl")
    (d_root / download_assets.RESNET).write_bytes(b"rn")
    saved_c0 = (m_c / "mimicgen_120d/task_0.hdf5").read_bytes()
    (m_c / "mimicgen_120d/task_0.hdf5").unlink()
    orig_sha = download_assets.sha256_file
    monkeypatch.setattr(
        download_assets,
        "sha256_file",
        lambda p: download_assets.RESNET_SHA256
        if Path(p).name == download_assets.RESNET
        else (download_assets.VLACT_SHA256 if Path(p).name == Path(download_assets.VLACT).name else orig_sha(p)),
    )
    download_assets.download_assets(d_root, skip_rua=True, offline=True)
    assert cluster.read_json(d_b / ".verified_raw.json")["source_mount_manifest_sha256"] == "a" * 64
    (m_c / "mimicgen_120d/task_0.hdf5").write_bytes(saved_c0)
    assert download_assets.resolve_raw_dir(d_root) == m_c.resolve()

    (d_b / ".verified_raw.json").write_text("[]", encoding="utf-8")
    assert download_assets._delta_is_verified(d_b) is False
    assert download_assets._delta_supersedes_mount(d_b, m_c) is False

    bad_zip_dir = tmp_path / "bad_zip_name"
    _make_full_manifest_dir(bad_zip_dir)
    bz_doc = cluster.read_json(bad_zip_dir / "manifest_sha256.json")
    old_k = "raw_datasets/robocasa_v02_kitchen_assets/textures.zip"
    (bad_zip_dir / "robocasa_v02_kitchen_assets/wrong.zip").write_bytes(b"pk")
    bz_doc["files"]["raw_datasets/robocasa_v02_kitchen_assets/wrong.zip"] = bz_doc["files"].pop(old_k)
    cluster.write_json(bad_zip_dir / "manifest_sha256.json", bz_doc)
    with pytest.raises(ValueError, match="Incomplete dataset"):
        download_assets.verify_raw(bad_zip_dir)
    for bad_sz in ("2", 2.0, True, -1):
        with pytest.raises(ValueError, match="Invalid size"):
            download_assets._parse_expected_size({"size_bytes": bad_sz})

    ro_m_root = tmp_path / "ro_sidecar_priority"
    ro_m_dir = ro_m_root / download_assets.QWEN
    ro_m_dir.mkdir(parents=True)
    (ro_m_dir / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (ro_m_dir / "model.safetensors").write_bytes(b"w1")
    w1_sha = orig_sha(ro_m_dir / "model.safetensors")
    cfg1_sha = orig_sha(ro_m_dir / "config.json")
    cluster.write_json(
        ro_m_dir / "verified_model_sha256.json",
        {"repo": "Qwen/" + download_assets.QWEN, "revision": "rev_old", "files": {"config.json": cfg1_sha, "model.safetensors": w1_sha}},
    )
    orig_w = download_assets._dir_is_writable
    monkeypatch.setattr(
        download_assets,
        "_dir_is_writable",
        lambda p: False if Path(p).resolve() == ro_m_dir.resolve() else orig_w(p),
    )
    assert download_assets._model_ready_local(ro_m_dir, "Qwen/" + download_assets.QWEN, "   ") is False
    api_nodig = SimpleNamespace(
        list_repo_tree=lambda *a, **kw: [
            SimpleNamespace(path="model.safetensors", lfs=SimpleNamespace(sha256=w1_sha)),
            SimpleNamespace(path="config.json", lfs=None),
        ]
    )
    download_assets.verify_model(ro_m_dir, "Qwen/" + download_assets.QWEN, api_nodig, "rev_new")
    sidecar_p = ro_m_root / f".verified_model_sha256.{download_assets.QWEN}.json"
    assert sidecar_p.is_file()
    assert download_assets._find_model_receipt(ro_m_dir) == sidecar_p
    assert download_assets._model_ready_local(ro_m_dir, "Qwen/" + download_assets.QWEN, "rev_new") is True
    (ro_m_dir / "config.json").write_text('{"a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        download_assets.verify_model(ro_m_dir, "Qwen/" + download_assets.QWEN, api_nodig, "rev_new")

    bad_rev_root = tmp_path / "bad_rev_before_fetch"
    _make_full_manifest_dir(bad_rev_root / "CAF-VLA" / "raw_datasets")
    dl_calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: dl_calls.append(kw))
    monkeypatch.setattr(
        huggingface_hub,
        "HfApi",
        lambda: SimpleNamespace(
            model_info=lambda repo: SimpleNamespace(sha="   "),
            dataset_info=lambda repo: SimpleNamespace(sha="a" * 40),
        ),
    )
    with pytest.raises(ValueError, match="Missing model revision"):
        download_assets.download_assets(bad_rev_root, skip_rua=True, offline=False)
    assert dl_calls == []

    root_vp = tmp_path / "verified_perm_retry"
    cluster.write_json(root_vp / "results" / "m.json", {"ok": True})
    sync_vp = cluster.HuggingFaceResultsSync(root_vp, "t_r16_vp")
    fail_stamp = [True]
    orig_wj = cluster.write_json

    def fake_upload_vp(records, timeout, lease):
        for rec in records:
            rel = rec["relative"]
            path = sync_vp._local(rel)
            if (
                rec.get("repo") != sync_vp.repo_id
                or rec["remote"] != f"{sync_vp.remote_prefix}/{rel}"
                or not path.is_file()
                or path.stat().st_size != rec["size"]
                or cluster.sha256_file(path) != rec["sha256"]
            ):
                raise cluster.ArtifactMismatch(f"Pending artifact changed: {rel}")
            if rel == "DELIVERY_RECEIPT.json" and fail_stamp[0]:
                fail_stamp[0] = False
                raise PermissionError("verified stamp write denied")
            orig_wj(
                sync_vp._stamp(rel),
                {k: rec[k] for k in ("repo", "remote", "sha256", "size", "mtime_ns")},
                lease=lease,
            )
            sync_vp._remove_pending(sync_vp._pending_path(rel), lease)
        return True

    monkeypatch.setattr(sync_vp, "_upload", fake_upload_vp)
    with pytest.raises(PermissionError, match="verified stamp write denied"):
        sync_vp.finish(complete=True)
    assert cluster.read_json(root_vp / "DELIVERY_RECEIPT.json")["complete"] is False
    assert not sync_vp._pending_path("DELIVERY_RECEIPT.json").exists()
    assert sync_vp.finish(complete=True) is True
    assert cluster.read_json(root_vp / "DELIVERY_RECEIPT.json")["complete"] is True

    corrupt_sc_root = tmp_path / "corrupt_sidecar_no_bypass"
    cs_dir = corrupt_sc_root / download_assets.QWEN
    cs_dir.mkdir(parents=True)
    (cs_dir / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (cs_dir / "model.safetensors").write_bytes(b"w2")
    w2_sha = orig_sha(cs_dir / "model.safetensors")
    cfg2_sha = orig_sha(cs_dir / "config.json")
    cluster.write_json(
        cs_dir / "verified_model_sha256.json",
        {"repo": "Qwen/" + download_assets.QWEN, "revision": "rev_same", "files": {"config.json": cfg2_sha, "model.safetensors": w2_sha}},
    )
    (corrupt_sc_root / f".verified_model_sha256.{download_assets.QWEN}.json").write_text("[]", encoding="utf-8")
    (cs_dir / "config.json").write_text('{"a": 2}', encoding="utf-8")
    api_cs = SimpleNamespace(
        list_repo_tree=lambda *a, **kw: [
            SimpleNamespace(path="model.safetensors", lfs=SimpleNamespace(sha256=w2_sha)),
            SimpleNamespace(path="config.json", lfs=None),
        ]
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        download_assets.verify_model(cs_dir, "Qwen/" + download_assets.QWEN, api_cs, "rev_same")

    ro_old_root = tmp_path / "ro_old_rev_no_fetch"
    _make_full_manifest_dir(ro_old_root / "CAF-VLA" / "raw_datasets")
    ro_q = ro_old_root / download_assets.QWEN
    ro_q.mkdir(parents=True)
    (ro_q / "config.json").write_text("{}", encoding="utf-8")
    (ro_q / "model.safetensors").write_bytes(b"w3")
    w3_sha = orig_sha(ro_q / "model.safetensors")
    cfg3_sha = orig_sha(ro_q / "config.json")
    cluster.write_json(
        ro_q / "verified_model_sha256.json",
        {"repo": "Qwen/" + download_assets.QWEN, "revision": "rev_old", "files": {"config.json": cfg3_sha, "model.safetensors": w3_sha}},
    )
    vl3 = ro_old_root / download_assets.VLACT
    vl3.parent.mkdir(parents=True, exist_ok=True)
    vl3.write_bytes(b"vl")
    (ro_old_root / download_assets.RESNET).write_bytes(b"rn")
    monkeypatch.setattr(
        download_assets,
        "_dir_is_writable",
        lambda p: False if Path(p).resolve() == ro_q.resolve() else orig_w(p),
    )
    fetch_calls_ro = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: fetch_calls_ro.append(kw))
    monkeypatch.setattr(
        huggingface_hub,
        "HfApi",
        lambda: SimpleNamespace(
            model_info=lambda repo: SimpleNamespace(sha="rev_new2"),
            dataset_info=lambda repo: SimpleNamespace(sha="d" * 40),
            list_repo_tree=lambda *a, **kw: [
                SimpleNamespace(path="model.safetensors", lfs=SimpleNamespace(sha256=w3_sha)),
                SimpleNamespace(path="config.json", lfs=None, blob_id=download_assets._git_blob_sha1(ro_q / "config.json")),
            ],
        ),
    )
    download_assets.download_assets(ro_old_root, skip_rua=True, offline=False)
    assert fetch_calls_ro == []
    assert (ro_old_root / f".verified_model_sha256.{download_assets.QWEN}.json").is_file()

    empty_sc_root = tmp_path / "empty_files_sidecar_h3_h4"
    es_dir = empty_sc_root / download_assets.QWEN
    es_dir.mkdir(parents=True)
    (es_dir / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (es_dir / "tokenizer.json").write_text('{"t": 1}', encoding="utf-8")
    (es_dir / "model.safetensors").write_bytes(b"w4")
    w4_sha = orig_sha(es_dir / "model.safetensors")
    cfg4_sha = orig_sha(es_dir / "config.json")
    tok4_sha = orig_sha(es_dir / "tokenizer.json")
    tok4_blob = download_assets._git_blob_sha1(es_dir / "tokenizer.json")
    cluster.write_json(
        es_dir / "verified_model_sha256.json",
        {
            "repo": "Qwen/" + download_assets.QWEN,
            "revision": "rev_h3",
            "files": {"config.json": cfg4_sha, "tokenizer.json": tok4_sha, "model.safetensors": w4_sha},
        },
    )
    cluster.write_json(
        empty_sc_root / f".verified_model_sha256.{download_assets.QWEN}.json",
        {"repo": "Qwen/" + download_assets.QWEN, "revision": "rev_h3", "files": {}},
    )
    (es_dir / "config.json").write_text('{"a": 2}', encoding="utf-8")
    api_h3 = SimpleNamespace(
        list_repo_tree=lambda *a, **kw: [
            SimpleNamespace(path="model.safetensors", lfs=SimpleNamespace(sha256=w4_sha)),
            SimpleNamespace(path="config.json", lfs=None),
            SimpleNamespace(path="tokenizer.json", lfs=None, blob_id=tok4_blob),
        ]
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        download_assets.verify_model(es_dir, "Qwen/" + download_assets.QWEN, api_h3, "rev_h3")
    (es_dir / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (es_dir / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="Missing required model files"):
        download_assets.verify_model(es_dir, "Qwen/" + download_assets.QWEN, api_h3, "rev_h3")

    root_h6 = tmp_path / "remote_downgrade_h6"
    cluster.write_json(root_h6 / "results" / "m.json", {"ok": True})
    sync_h6 = cluster.HuggingFaceResultsSync(root_h6, "t_r17_h6")
    remote_receipts = []
    fail_h6 = [True]

    def fake_upload_h6(records, timeout, lease):
        for rec in records:
            rel = rec["relative"]
            path = sync_h6._local(rel)
            if sha := cluster.sha256_file(path):
                assert sha == rec["sha256"]
            if rel == "DELIVERY_RECEIPT.json":
                remote_receipts.append(cluster.read_json(path)["complete"])
                if fail_h6[0]:
                    fail_h6[0] = False
                    raise PermissionError("stamp write denied")
            orig_wj(
                sync_h6._stamp(rel),
                {k: rec[k] for k in ("repo", "remote", "sha256", "size", "mtime_ns")},
                lease=lease,
            )
            sync_h6._remove_pending(sync_h6._pending_path(rel), lease)
        return True

    monkeypatch.setattr(sync_h6, "_upload", fake_upload_h6)
    with pytest.raises(PermissionError, match="stamp write denied"):
        sync_h6.finish(complete=True)
    assert cluster.read_json(root_h6 / "DELIVERY_RECEIPT.json")["complete"] is False
    assert remote_receipts == [True, False]
    assert sync_h6.finish(complete=True) is True
    assert remote_receipts == [True, False, True]


def test_egl_mesa_fallback_and_nvidia_priority(tmp_path, monkeypatch):
    import os

    original_library = cluster._egl_library_is_usable
    monkeypatch.setattr(
        cluster, "_egl_library_is_usable",
        lambda lib, dirs: lib in {"libEGL_mesa.so.0", "libEGL_nvidia.so.0"} or original_library(lib, dirs),
    )
    monkeypatch.setattr(cluster, "_nvidia_egl_runtime_usable", lambda vendor, env: True)
    mesa_json = tmp_path / "50_mesa.json"
    mesa_json.write_text('{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_mesa.so.0"}}\n', encoding="utf-8")
    nv_json = tmp_path / "10_nvidia.json"
    nv_json.write_text('{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n', encoding="utf-8")

    env_mesa = cluster.slot_env(
        ["3", "4"],
        1,
        {"__EGL_VENDOR_LIBRARY_FILENAMES": str(mesa_json), "EGL_VISIBLE_DEVICE": "3", "EGL_VISIBLE_DEVICES": "3"},
    )
    assert env_mesa["CUDA_VISIBLE_DEVICES"] == "3,4"
    assert env_mesa["MUJOCO_EGL_DEVICE_ID"] == "0"
    assert "EGL_VISIBLE_DEVICE" not in env_mesa
    assert "EGL_VISIBLE_DEVICES" not in env_mesa
    assert env_mesa["EGL_PLATFORM"] == "surfaceless"
    assert env_mesa["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert env_mesa["LP_NUM_THREADS"] == "4"
    assert env_mesa["__EGL_VENDOR_LIBRARY_FILENAMES"] == str(mesa_json)

    env_nv = cluster.slot_env(["3", "4"], 1, {"__EGL_VENDOR_LIBRARY_FILENAMES": str(nv_json)})
    assert env_nv["CUDA_VISIBLE_DEVICES"] == "3,4"
    assert env_nv["MUJOCO_EGL_DEVICE_ID"] == "3"
    assert env_nv["__EGL_VENDOR_LIBRARY_FILENAMES"] == str(nv_json)
    assert env_nv.get("LIBGL_ALWAYS_SOFTWARE") != "1"

    env_dead = cluster.slot_env(["2"], 0, {"__EGL_VENDOR_LIBRARY_FILENAMES": str(tmp_path / "missing.json")})
    if "__EGL_VENDOR_LIBRARY_FILENAMES" in env_dead:
        assert Path(env_dead["__EGL_VENDOR_LIBRARY_FILENAMES"]).is_file()

    monkeypatch.setenv("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa_json))
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "1")
    monkeypatch.delenv("EGL_PLATFORM", raising=False)
    monkeypatch.delenv("LP_NUM_THREADS", raising=False)
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,6")
    evaluation._set_egl_device(1)
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "0"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,6"
    assert str(cluster.mesa_compat_dir()) in env_mesa.get("PYTHONPATH", "")

    stale_nv = tmp_path / "10_nvidia_stale.json"
    stale_nv.write_text(
        json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(tmp_path / "missing_nv.so")}}),
        encoding="utf-8",
    )
    assert not cluster._egl_icd_json_is_usable(stale_nv, [])
    assert cluster._egl_icd_json_is_usable(mesa_json, [])

    mock_site = tmp_path / "mock_robosuite"
    (mock_site / "robosuite" / "utils").mkdir(parents=True)
    (mock_site / "robosuite" / "__init__.py").write_text("", encoding="utf-8")
    (mock_site / "robosuite" / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (mock_site / "robosuite" / "utils" / "binding_utils.py").write_text(
        "import os\n"
        "cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')\n"
        "if cvd != '':\n"
        "    eid = os.environ.get('MUJOCO_EGL_DEVICE_ID', None)\n"
        "    if eid is not None:\n"
        "        assert eid.isdigit() and (eid in cvd), 'EGL mismatch'\n",
        encoding="utf-8",
    )
    sub_env = os.environ.copy()
    sub_env.update(
        CUDA_VISIBLE_DEVICES="3",
        MUJOCO_EGL_DEVICE_ID="0",
        LIBGL_ALWAYS_SOFTWARE="1",
        __EGL_VENDOR_LIBRARY_FILENAMES=str(mesa_json),
        PYTHONPATH=os.pathsep.join((str(cluster.mesa_compat_dir()), str(mock_site))),
    )
    res_sub = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, robosuite.utils.binding_utils; print(os.environ['CUDA_VISIBLE_DEVICES'], os.environ['MUJOCO_EGL_DEVICE_ID'])",
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_sub.stdout.strip() == "3 0"

    import types

    dummy_sc = types.ModuleType("sitecustomize")
    monkeypatch.setitem(sys.modules, "sitecustomize", dummy_sc)
    monkeypatch.setattr(sys, "meta_path", [f for f in sys.meta_path if type(f).__name__ != "_MesaFinder"])
    cluster.install_robosuite_mesa_hook()
    assert any(type(f).__name__ == "_MesaFinder" for f in sys.meta_path)


def test_all_candidates_no_wrist_and_ungated_forward():
    from caf_vla.fast_compensator import FastCompensator, FastCompensatorConfig, compute_stage2_fast_loss

    b, h, vtok, vdim, vlm = 2, 16, 4, 32, 64
    for name, extra in pipeline.CANDIDATES.items():
        for mode_name, no_wrist, ungated in (("no_wrist", True, False), ("ungated", False, True)):
            cfg = FastCompensatorConfig(
                tier="S+",
                mode="ungated" if ungated else "dual_gated_e2e",
                use_wrist_vis=not no_wrist,
                vlm_dim=vlm,
                vis_dim=vdim,
                num_vis_tokens=vtok,
                cond_in_dim=39,
                ctx_direct_proj=True,
                d_cond=256 if "--d_cond" in extra else 128,
                use_plan_kv=True,
                plan_kv_mode="bounded_local_delta",
                visual_readout_mode="regime_split_gated",
                free_bound_std=None if ungated else (1.0,) * 6,
                role_attn_mask="--role_attn_mask" in extra,
                p_live_delta_drop=0.15 if "--p_live_delta_drop" in extra else 0.0,
                soft_rms_delta_ca="--soft_rms_delta_ca" in extra,
                dynamic_alpha_sigmoid="--dynamic_alpha_sigmoid" in extra,
                use_motion_shortfall="--use_motion_shortfall" in extra,
                use_cond_resmlp="--use_cond_resmlp" in extra,
                use_final_adaln="--use_final_adaln" in extra,
            )
            model = FastCompensator(cfg)
            vis = None if no_wrist else torch.randn(b, vtok, vdim)
            vis_a = None if no_wrist else torch.randn(b, vtok, vdim)
            out = model(
                vis_tokens=vis,
                c_text=torch.randn(b, vlm),
                c_vis=torch.randn(b, vlm),
                cond_39d=torch.randn(b, 39),
                step_h=torch.tensor([0, 3]),
                plan_chunk_norm=torch.randn(b, h, 7),
                vis_anchor_tokens=vis_a,
            )
            loss_dict = compute_stage2_fast_loss(
                out,
                r_target_std=torch.randn(b, 6),
                z_star=torch.tensor([0.1, 0.9]),
                w_valid=torch.ones(b),
                mode=cfg.mode,
                lambda_q=0.05,
            )
            assert torch.isfinite(loss_dict["loss"]), f"{name}/{mode_name} produced non-finite loss"


def test_rc24_default_csdw_75k_fast_steps_and_vla_cmd_m1_protocol():
    a_prod = pipeline.parse_args(["--gpus", "8", "--rc-mode", "rc24", "--local-only"])
    assert a_prod.rc_include_csdw is True
    assert a_prod.rc_fast_steps == 120000
    a_no_csdw = pipeline.parse_args(["--gpus", "8", "--rc-mode", "rc24", "--no-rc-include-csdw", "--local-only"])
    assert a_no_csdw.rc_include_csdw is False
    a_smoke = pipeline.parse_args(["--smoke"])
    assert a_smoke.rc_include_csdw is False
    with pytest.raises(SystemExit):
        pipeline.parse_args(["--smoke", "--rc-include-csdw"])

    for pool in ("mg12_locked_blind50", "rc24_locked_blind50"):
        evaluation.validate_protocol(pool, "cmd_fresh", 8, 42, True, 50)
        with pytest.raises(PermissionError):
            evaluation.validate_protocol(pool, "vla_cmd", 1, 42, True, 50)
        with pytest.raises(PermissionError):
            evaluation.validate_protocol(pool, "cmd_fresh", 1, 42, True, 50)
        with pytest.raises(PermissionError):
            evaluation.validate_protocol(pool, "vla_cmd", 1, 42, True, 50, expect_csdw=True)
        with pytest.raises(PermissionError):
            evaluation.validate_protocol(pool, "caf_vla", 1, 42, True, 50)
        with pytest.raises(PermissionError):
            evaluation.validate_protocol(pool, "a2c2", 1, 42, True, 50)

    first = evaluation.SEED_POOLS["mg12_locked_blind50"][0]
    row = dict(
        episodes=[dict(task="Stack_D1", ep_seed=first + i, success=True) for i in range(50)],
        model_seed=42,
        exec_horizon=8,
        policy_kind="caf_vla",
        use_csdw_weights=False,
        interventions={"force_anchor_wrist": False},
        resolved_fast_cfg={
            "use_wrist_vis": True,
            "mode": "dual_gated_e2e",
            "visual_readout_mode": "regime_split_gated",
            "free_bound_std": [1.0] * 6,
            "use_motion_shortfall": False,
        },
        pool="mg12_locked_blind50",
        allow_tf32=False,
        smoke_run=False,
        num_inference_timesteps=4,
        per_task={"Stack_D1": {}},
    )
    with pytest.raises(ValueError, match="force_anchor_wrist"):
        pipeline.validate_trials(row, ("Stack_D1",), "mg12_locked_blind50", "caf_vla", 42, "caf_stale")
    row["interventions"]["force_anchor_wrist"] = True
    pipeline.validate_trials(row, ("Stack_D1",), "mg12_locked_blind50", "caf_vla", 42, "caf_stale")
    with pytest.raises(ValueError, match="Unexpected force_anchor_wrist"):
        pipeline.validate_trials(row, ("Stack_D1",), "mg12_locked_blind50", "caf_vla", 42, "caf_42")

    row["interventions"]["force_anchor_wrist"] = False
    with pytest.raises(ValueError, match="no_wrist"):
        pipeline.validate_trials(row, ("Stack_D1",), "mg12_locked_blind50", "caf_vla", 42, "no_wrist")
    with pytest.raises(ValueError, match="ungated"):
        pipeline.validate_trials(row, ("Stack_D1",), "mg12_locked_blind50", "caf_vla", 42, "ungated")
    with pytest.raises(ValueError, match="V5"):
        pipeline.validate_trials(row, ("Stack_D1",), "mg12_locked_blind50", "caf_vla", 42, "caf_42", winner="V5")

    row_cf = dict(row, policy_kind="cmd_fresh", exec_horizon=8, interventions={"force_anchor_wrist": False})
    pipeline.validate_trials(row_cf, ("Stack_D1",), "mg12_locked_blind50", "cmd_fresh", 42, "cmd_fresh")
    row_cf["exec_horizon"] = 1
    with pytest.raises(ValueError, match="Ineligible"):
        pipeline.validate_trials(row_cf, ("Stack_D1",), "mg12_locked_blind50", "cmd_fresh", 42, "cmd_fresh")


def test_train_only_flag_contract_parity_and_no_evals(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "require_space", lambda *a, **k: None)
    a_full = pipeline.parse_args(["--gpus", "8", "--rc-mode", "rc24", "--local-only", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)])
    a_tr = pipeline.parse_args(["--gpus", "8", "--rc-mode", "rc24", "--local-only", "--train-only", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)])
    assert a_full.train_only is False
    assert a_tr.train_only is True
    assert pipeline.fingerprint(a_full) == pipeline.fingerprint(a_tr)
    with pytest.raises(SystemExit):
        pipeline.parse_args(["--smoke", "--train-only"])

    r = pipeline.Recipe(root=tmp_path, raw=tmp_path / "raw", task="Coffee_D2", steps=100, mode="7d", width=2, robot="Panda")
    for kind, sd in (("cmd", 42), ("motion", 42), ("motion", 43), ("motion", 44)):
        ck = r.ckpt(kind, sd)
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_bytes(b"slow")
    ran = []

    class DummySync:
        def archive(self, *args, **kwargs):
            pass

    def fake_run(cmd):
        ran.append(cmd.module)
        for art in pipeline.command_artifacts(cmd, r.robot):
            art.parent.mkdir(parents=True, exist_ok=True)
            art.write_text("ok", encoding="utf-8")

    outs = pipeline.benchmark_train(r, "Dynamic", True, False, DummySync(), fake_run)
    assert outs
    assert "caf_vla.eval_parallel" not in ran
    assert "caf_vla.a2c2_adapter" in ran
    assert "scripts.fit_qfixed" in ran and "scripts.diag_parity" in ran
    assert ran.count("caf_vla.train_stage2_fast") == 13
    ran.clear()
    outs_all = pipeline.benchmark_train(r, pipeline.PORTFOLIO_CANDIDATES, True, False, DummySync(), fake_run)
    assert outs_all
    assert "caf_vla.eval_parallel" not in ran
    assert ran.count("caf_vla.train_stage2_fast") == 3


def test_tier_a_osc_base_mobile_chassis_and_render_episode_refresh(monkeypatch):
    from caf_vla import robocasa_adapter as rc

    bad_env = SimpleNamespace(
        sim=SimpleNamespace(
            model=SimpleNamespace(site_names=(), body_names=("robot0_base",)),
            data=SimpleNamespace(get_body_xpos=lambda n: np.zeros(3), get_body_xquat=lambda n: np.array([1, 0, 0, 0])),
        )
    )
    with pytest.raises(ValueError, match="Unverified OSC origin"):
        rc.osc_base_pose(bad_env)

    joint_env = SimpleNamespace(
        sim=SimpleNamespace(
            model=SimpleNamespace(
                joint_names=("mobilebase0_joint_mobile_forward", "mobilebase0_joint_mobile_side", "mobilebase0_joint_mobile_yaw"),
                jnt_bodyid=[7, 7, 7],
                joint_name2id=lambda name: 0,
                body_id2name=lambda bid: "mobilebase0_base" if bid == 7 else "robot0_base",
            )
        )
    )
    assert rc.mobile_chassis_body(joint_env) == "mobilebase0_base"

    bad_chassis = SimpleNamespace(
        sim=SimpleNamespace(
            model=SimpleNamespace(
                joint_names=("mobilebase0_joint_mobile_forward", "mobilebase0_joint_mobile_side", "mobilebase0_joint_mobile_yaw"),
                jnt_bodyid=[1, 1, 1],
                joint_name2id=lambda name: 0,
                body_id2name=lambda bid: "robot0_base",
            )
        )
    )
    with pytest.raises(ValueError, match="Invalid mobile chassis"):
        rc.mobile_chassis_body(bad_chassis)

    reset_calls = []

    def fake_reset_to(env, payload):
        reset_calls.append(sorted(payload.keys()))

    monkeypatch.setitem(sys.modules, "robocasa", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "robocasa.scripts", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "robocasa.scripts.playback_dataset", SimpleNamespace(reset_to=fake_reset_to))

    class DummyRcEnv:
        def __init__(self):
            self.sim = SimpleNamespace(
                model=SimpleNamespace(site_names=("robot0_right_center",), site_name2id=lambda s: 0),
                data=SimpleNamespace(site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).reshape(1, 9)),
                render=lambda **kw: np.zeros((256, 256, 3), dtype=np.uint8),
            )

        def _get_observations(self, force_update=True):
            return {
                "robot0_eef_pos": np.zeros(3),
                "robot0_eef_quat": np.array([0, 0, 0, 1]),
                "robot0_gripper_qpos": np.zeros(2),
            }

    class DummyGroup(dict):
        attrs = {"model_file": "<xml/>", "ep_meta": json.dumps({"lang": "turn on stove"})}

    group = DummyGroup(states=np.zeros((3, 2), dtype=np.float64))
    rgb = np.zeros((3, 3, 256, 256, 3), dtype=np.uint8)
    rc.render_episode(DummyRcEnv(), group, rgb)
    assert reset_calls == [["ep_meta", "model", "states"], ["states"], ["states"]]


def test_tier_a_rc24_csdw_desired_vs_achieved_and_gripper_chatter():
    from caf_vla import baselines

    pos = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.02, 0.0, 0.0], [0.02, 0.0, 0.0]], dtype=np.float32)
    quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
    cmd = np.zeros((4, 6), dtype=np.float32)
    cmd[:, 0] = 1.0
    cmd[1, 5] = 0.2
    scale = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5], dtype=np.float64)
    modes = np.array([-1.0, 0.0, 1.0, 1.0], dtype=np.float32)
    _, p_mg = baselines.reconstruct_world_virtual_command_path(pos, quat, cmd, scale, zero_rot_hold=True)
    _, p_rc = baselines.reconstruct_world_virtual_command_path(pos, quat, cmd, scale, zero_rot_hold=False, control_mode=modes)
    assert p_rc.shape == p_mg.shape == (4, 9)
    np.testing.assert_allclose(p_rc[0, :3], [0.05, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(p_rc[1, :3], [0.07, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(p_rc[2, :3], [0.02, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(p_rc[3, :3], [0.02, 0.0, 0.0], atol=1e-6)
    ep_csdw = [{"eef_pos": pos, "eef_quat": quat, "actions": np.column_stack((cmd, np.ones(4, np.float32))), "control_mode": modes}]
    w_csdw, _ = baselines.compute_csdw_weights_for_episodes(
        ep_csdw,
        scale,
        official_compute_weights_fn=lambda c, s, e, ch, **kw: (None, np.array([1.2, 1.3, 1.8, 1.9], dtype=np.float32)),
        zero_rot_hold=False,
    )
    np.testing.assert_allclose(w_csdw, [1.2, 1.3, 1.0, 1.0], atol=1e-6)

    class GripEnv:
        def __init__(self):
            self.sim = self

        def get_ep_meta(self):
            return {"lang": "stack"}

        def reset(self):
            return dict(
                robot0_eef_pos=np.zeros(3),
                robot0_eef_quat=np.array([0, 0, 0, 1]),
                robot0_gripper_qpos=np.zeros(2),
            )

        def step(self, action):
            return self.reset(), 0, False, {}

        def _check_success(self):
            return False

        def forward(self):
            pass

        def render(self, **kwargs):
            return np.zeros((256, 256, 3), np.uint8)

    class GripSlow(torch.nn.Module):
        def extract_slow_anchor_bundle(self, inputs, **kwargs):
            plan = torch.zeros(1, 1, 16, 7)
            return dict(pred_norm_chunks=plan, c_text=torch.zeros(1, 2560), c_vis=torch.zeros(1, 2560))

    seq_g = [0.2, -0.3, 0.4, -0.1, 0.0]

    class GripA2:
        def __init__(self):
            self.idx = 0

        def issue(self, *args):
            val = seq_g[self.idx]
            self.idx += 1
            return np.array([0, 0, 0, 0, 0, 0, val], dtype=np.float32)

    res = evaluation.run_single_episode_lockstep(
        GripEnv(),
        "Stack_D1",
        800000,
        5,
        evaluation.EvalPolicySpec("a2c2"),
        GripSlow(),
        UnclippedQuantileNormalizer(np.full(11, -1), np.full(11, 1)),
        quantiles(),
        UnclippedQuantileNormalizer(np.full(2, -1), np.full(2, 1)),
        quantiles(),
        baseline=(GripA2(), None),
        robot_name="Panda",
        robot_names=("Panda",),
        device="cpu",
    )
    assert res["gripper_flips"] == 4 and res["gripper_chatter_aba"] == 2 and res["gripper_zero_count"] == 1


def test_tier_a_train_only_delivery_receipt_launch_mode_and_shared_guards(tmp_path, monkeypatch):
    sync = cluster.HuggingFaceResultsSync(tmp_path, "tr_mode", enabled=False)
    ok = sync.finish(True, execution_mode="train_only")
    assert ok is True
    rec = cluster.read_json(tmp_path / "DELIVERY_RECEIPT.json")
    assert rec["execution_mode"] == "train_only"
    assert rec["training_complete"] is True
    assert rec["evaluation_complete"] is False
    assert rec["benchmark_complete"] is False
    assert rec["delivery_complete"] is True
    assert rec["complete"] is False

    queue = cluster.Queue(tmp_path / "q", ["0"], {})
    queue.contract_sha = "c1"
    cluster.write_json(
        queue.control / "launch.json",
        dict(run_uuid="u_mode", contract_sha="c1", launch_mode="train_only"),
    )
    with pytest.raises(ValueError, match="execution mode differs"):
        pipeline.generation_barrier(queue, 1, 2, timeout=5, launch_mode="full")

    target = tmp_path / "control" / "stage" / "job.done"
    with cluster._lease_guard(target):
        import os
        guards = list((target.parent / ".lease_guards").glob("*.guard" if os.name == "nt" else "*.guard.held"))
        assert len(guards) == 1
        if os.name != "nt":
            assert len(list(guards[0].glob("lease-*"))) == 1

    r = pipeline.Recipe(tmp_path / "cc", tmp_path / "raw", "Stack_D1", 6000, "7d", 2, "Panda")
    ck = r.ckpt("motion", 42)
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(b"slow_v1")
    anchor = r.cache_dir("motion", 42) / "anchor.h5"
    wrist = r.cache_dir("motion", 42) / "wrist.npy"
    anchor.parent.mkdir(parents=True, exist_ok=True)
    anchor.write_bytes(b"a")
    wrist.write_bytes(b"w")
    cmd = r.fast("Base", 42, r.out / "caf_42")
    cc = pipeline.CompletedCommands(
        r,
        lambda c: [
            (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"out"))
            for p in pipeline.command_artifacts(c, r.robot)
        ],
    )
    cc(cmd)
    assert cc.ready(cmd)
    ck.write_bytes(b"slow_v2")
    assert not cc.ready(cmd)


def test_round2_calibration_layouts_arnold_id_spindle_12d_and_finish_modes(tmp_path, monkeypatch):
    from caf_vla import robocasa_adapter as rc

    test_layout_ids = {x[0] for x in rc.TEST_LAYOUTS}
    test_style_ids = {x[1] for x in rc.TEST_LAYOUTS}
    for lid, sid in rc.CALIBRATION_LAYOUTS:
        assert lid not in test_layout_ids and sid not in test_style_ids

    monkeypatch.setitem(sys.modules, "robocasa", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "robosuite", SimpleNamespace(make=lambda **kwargs: kwargs))
    monkeypatch.setitem(
        sys.modules,
        "robosuite.controllers",
        SimpleNamespace(load_composite_controller_config=lambda **kwargs: kwargs),
    )
    monkeypatch.setitem(
        sys.modules,
        "robosuite.environments",
        SimpleNamespace(),
    )
    monkeypatch.setitem(
        sys.modules,
        "robosuite.environments.base",
        SimpleNamespace(
            REGISTERED_ENVS={
                "PnPCounterToMicrowave": SimpleNamespace(EXCLUDE_LAYOUTS=[8]),
                "PnPMicrowaveToCounter": SimpleNamespace(EXCLUDE_LAYOUTS=[8]),
            }
        ),
    )
    for i, task in enumerate(rc.RC24_TASKS):
        for idx in range(i, 80, len(rc.RC24_TASKS)):
            seed = 700000 + idx
            kw = rc.create_eval_env(task, seed, offscreen=False, purpose="calibration")
            assert kw["obj_instance_split"] == "A"
            lid, sid = kw["layout_and_style_ids"][0]
            assert lid != 8 and lid not in test_layout_ids and sid not in test_style_ids

    monkeypatch.setenv("ARNOLD_ID", "0")
    for k in ("CAF_ATTEMPT_ID", "ARNOLD_TRIAL_ID", "ARNOLD_JOB_ID", "BYTED_JOB_ID", "MLP_TASK_ID", "SLURM_JOB_ID", "VOLCANO_JOB_NAME"):
        monkeypatch.delenv(k, raising=False)
    assert pipeline._current_job_id() == ""

    q_bad = cluster.Queue(tmp_path / "q_cand", ["0"], {})
    q_bad.contract_sha = "c1"
    cluster.write_json(
        q_bad.control / "launch.json",
        dict(run_uuid="u_cand", contract_sha="c1", launch_mode="train_only", selected_candidate="V5"),
    )
    with pytest.raises(ValueError, match="candidate differs"):
        pipeline.generation_barrier(q_bad, 1, 2, timeout=5, launch_mode="train_only", selected_candidate="Base")
    assert (q_bad.control / "cancel_u_cand.json").is_file()

    model = sp.Spindle(torch.ones(8), torch.zeros(18), torch.ones(18))
    model.history.append(torch.ones(18))
    model.pending = torch.ones(11)
    u12_drive = np.zeros(12, dtype=np.float32)
    u12_drive[0] = 2.5
    u12_drive[11] = 1.0
    out_drive = model.issue(np.zeros(11, dtype=np.float32), u12_drive)
    expected_drive = u12_drive.copy()
    expected_drive[0] = 1.0
    np.testing.assert_allclose(out_drive, expected_drive)
    assert model.pending is None and len(model.history) == 0

    segs = sp._split_calibration_segments([[np.zeros(29), np.ones(29), None, np.full(29, 2.0)]])
    assert len(segs) == 2 and len(segs[0]) == 2 and len(segs[1]) == 1

    from caf_vla.data_pack import read_manifest
    from caf_vla.geometry import compute_split_sha256

    sw_pack = tmp_path / "sw_pack"
    sw_pack.mkdir()
    sw_m = {"tasks": ["Stack_D1"], "hardware_egl_verified": False}
    sw_m["manifest_sha256"] = compute_split_sha256(sw_m)
    cluster.write_json(sw_pack / "manifest.json", sw_m)
    monkeypatch.delenv("CAF_ALLOW_SOFTWARE_EGL", raising=False)
    with pytest.raises(ValueError, match="software EGL"):
        read_manifest(sw_pack)

    sync_full = cluster.HuggingFaceResultsSync(tmp_path / "fin_scope", "f1", enabled=False)
    bt_done = sync_full.control / "benchmark_train" / "Stack_D1.done"
    cluster.write_json(bt_done, {"contract_sha": "c", "outputs": {"results/Stack_D1/caf_42/fast_final.pt": 999}})
    assert sync_full.finish(True, execution_mode="full") is True
    assert cluster.read_json(tmp_path / "fin_scope" / "DELIVERY_RECEIPT.json")["complete"] is True
    sync_slow = cluster.HuggingFaceResultsSync(tmp_path / "fin_slow", "s0", enabled=False)
    cluster.write_json(tmp_path / "fin_slow" / "train_only_manifest.json", {"mode": "train_only", "phase": "slow_only"})
    assert sync_slow.finish(True, execution_mode="train_only") is True
    slow_rec = cluster.read_json(tmp_path / "fin_slow" / "DELIVERY_RECEIPT.json")
    assert slow_rec["slow_training_complete"] is True and slow_rec["training_complete"] is False and slow_rec["complete"] is False
    sync_smoke = cluster.HuggingFaceResultsSync(tmp_path / "fin_smoke", "s1", enabled=False)
    assert sync_smoke.finish(True, execution_mode="smoke") is True
    srec = cluster.read_json(tmp_path / "fin_smoke" / "DELIVERY_RECEIPT.json")
    assert srec["execution_mode"] == "smoke" and srec["smoke_complete"] is True and srec["complete"] is False


def test_12d_base_drive_gating_all_5_methods():
    from caf_vla.baselines import PassiveSE3Tracker
    from caf_vla.fast_compensator import FastCompensator, FastCompensatorConfig
    from caf_vla.geometry import NominalMapB1, ResidualScale6D

    b1 = NominalMapB1(A=np.eye(6, dtype=np.float64) * 2.0, b=np.zeros(6, dtype=np.float64))
    u_modes = [-1e-3, 0.0, 1e-3, -1e-3]

    class Env12:
        def __init__(self):
            self.sim = self
            self.t = 0
            self.actions_seen = []

        def get_ep_meta(self):
            return {"lang": "close drawer"}

        def reset(self):
            return dict(
                robot0_eef_pos=np.array([0.01 * self.t, 0.0, 0.0], dtype=np.float64),
                robot0_eef_quat=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                robot0_gripper_qpos=np.zeros(2, dtype=np.float32),
            )

        def step(self, action):
            self.actions_seen.append(np.asarray(action, dtype=np.float32).copy())
            self.t += 1
            return self.reset(), 0.0, False, {}

        def _check_success(self):
            return False

        def forward(self):
            pass

        def render(self, **kwargs):
            return np.zeros((256, 256, 3), dtype=np.uint8)

    class Slow12(torch.nn.Module):
        def extract_slow_anchor_bundle(self, inputs, **kwargs):
            plan = torch.zeros(1, 1, 16, 12, dtype=torch.float32)
            plan[0, 0, :, 0] = 0.2
            plan[0, 0, :, 6] = -0.5
            for idx, m_val in enumerate(u_modes):
                plan[0, 0, idx, 11] = m_val
            return dict(pred_norm_chunks=plan, c_text=torch.zeros(1, 2560), c_vis=torch.zeros(1, 2560))

    act_n = UnclippedQuantileNormalizer(np.full(6, -1.0), np.full(6, 1.0))
    st_n = UnclippedQuantileNormalizer(np.full(11, -1.0), np.full(11, 1.0))
    gp_n = UnclippedQuantileNormalizer(np.full(2, -1.0), np.full(2, 1.0))
    slow12 = Slow12()

    sp_env = Env12()
    sp_ad = SPACEAdapter(np.eye(6) * 0.05 * 2.0, np.zeros(6), output_max=np.full(6, 0.05), mu=0.5)
    evaluation.run_single_episode_lockstep(
        sp_env, "CloseDrawer", 800000, 4,
        evaluation.EvalPolicySpec("space_style", rc_action_mode="12d"),
        slow12, st_n, act_n, gp_n, act_n, b1=b1, space_adapter=sp_ad,
        robot_name="PandaOmron", robot_names=("PandaOmron",), device="cpu",
    )
    W_after_active_and_drive = sp_ad.W.copy()
    sp_ad_only_drive = SPACEAdapter(np.eye(6) * 0.1, np.zeros(6), output_max=np.full(6, 0.05), mu=0.5)

    class SlowDriveOnly(torch.nn.Module):
        def extract_slow_anchor_bundle(self, inputs, **kwargs):
            plan = torch.zeros(1, 1, 16, 12, dtype=torch.float32)
            plan[0, 0, :, 0] = 0.2
            plan[0, 0, :, 11] = 1e-3
            return dict(pred_norm_chunks=plan, c_text=torch.zeros(1, 2560), c_vis=torch.zeros(1, 2560))

    evaluation.run_single_episode_lockstep(
        Env12(), "CloseDrawer", 800000, 4,
        evaluation.EvalPolicySpec("space_style", rc_action_mode="12d"),
        SlowDriveOnly(), st_n, act_n, gp_n, act_n, b1=b1, space_adapter=sp_ad_only_drive,
        robot_name="PandaOmron", robot_names=("PandaOmron",), device="cpu",
    )
    np.testing.assert_allclose(sp_ad_only_drive.W, sp_ad_only_drive.W0, atol=0.0)
    np.testing.assert_allclose(sp_ad_only_drive.b, sp_ad_only_drive.b0, atol=0.0)
    assert not np.allclose(W_after_active_and_drive, sp_ad.W0)

    mt_env = Env12()
    mt = PassiveSE3Tracker(b1=b1, beta=0.5, context_tag="pilot1_diagnostic")
    evaluation.run_single_episode_lockstep(
        mt_env, "CloseDrawer", 800000, 4,
        evaluation.EvalPolicySpec("vla_motion_track", rc_action_mode="12d"),
        slow12, st_n, act_n, gp_n, act_n, b1=b1, motion_tracker=mt,
        robot_name="PandaOmron", robot_names=("PandaOmron",), device="cpu",
    )
    np.testing.assert_allclose(mt_env.actions_seen[2][:6], np.zeros(6, dtype=np.float32), atol=1e-5)

    class FakeA2:
        def issue(self, *args):
            return np.array([0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    a2_env = Env12()
    evaluation.run_single_episode_lockstep(
        a2_env, "CloseDrawer", 800000, 4,
        evaluation.EvalPolicySpec("a2c2", rc_action_mode="12d"),
        slow12, st_n, act_n, gp_n, act_n, baseline=(FakeA2(), None),
        robot_name="PandaOmron", robot_names=("PandaOmron",), device="cpu",
    )
    assert a2_env.actions_seen[0][0] == pytest.approx(0.9) and a2_env.actions_seen[0][6] == pytest.approx(1.0)
    assert a2_env.actions_seen[1][0] == pytest.approx(0.9) and a2_env.actions_seen[1][6] == pytest.approx(1.0)
    assert a2_env.actions_seen[2][0] == pytest.approx(0.2) and a2_env.actions_seen[2][6] == pytest.approx(-1.0)

    fcfg = FastCompensatorConfig(
        tier="S+", mode="proprio_only", use_wrist_vis=False, cond_in_dim=39, use_gripper_head=True,
    )
    fmod = FastCompensator(fcfg).eval()
    with torch.no_grad():
        fmod.head_r0.bias.fill_(0.5)
        fmod.head_r1.bias.fill_(0.5)
        fmod.head_g.bias.fill_(10.0)
    rf_env = Env12()
    evaluation.run_single_episode_lockstep(
        rf_env, "CloseDrawer", 800000, 4,
        evaluation.EvalPolicySpec("caf_vla", rc_action_mode="12d"),
        slow12, st_n, act_n, gp_n, act_n, b1=b1, fast_model=fmod,
        residual_scale=ResidualScale6D(sigma=np.ones(6, dtype=np.float32)),
        robot_name="PandaOmron", robot_names=("PandaOmron",), device="cpu",
    )
    assert rf_env.actions_seen[0][6] == pytest.approx(1.0)
    assert rf_env.actions_seen[1][6] == pytest.approx(1.0)
    assert rf_env.actions_seen[2][0] == pytest.approx(0.0) and rf_env.actions_seen[2][6] == pytest.approx(-1.0)

    sp_mod = sp.Spindle(torch.full((8,), 0.25), torch.zeros(18), torch.ones(18)).eval()
    spindle_env = Env12()
    evaluation.run_single_episode_lockstep(
        spindle_env, "CloseDrawer", 800000, 4,
        evaluation.EvalPolicySpec("spindle", rc_action_mode="12d"),
        slow12, st_n, act_n, gp_n, act_n, baseline=sp_mod,
        robot_name="PandaOmron", robot_names=("PandaOmron",), device="cpu",
    )
    assert spindle_env.actions_seen[2][0] == pytest.approx(0.2) and spindle_env.actions_seen[2][6] == pytest.approx(-1.0)


def test_offline_calibration_b1_space_and_spindle_12d(tmp_path):
    import h5py
    from caf_vla.geometry import NominalMapB1, compute_split_sha256

    A = np.diag([10.0, 12.0, 8.0, 1.5, 2.0, 1.2])
    b = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.005])
    b1 = NominalMapB1(A=A, b=b)
    omax = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
    ad, meta = SPACEAdapter.from_nominal_b1(b1, output_max=omax, mu=0.2)
    assert meta["calibration_mode"] == "offline_b1"
    dm = np.array([0.02, -0.01, 0.015, 0.1, -0.05, 0.08])
    np.testing.assert_allclose(ad.predict(dm), np.clip(b1.predict_np(dm), -1.0, 1.0), atol=1e-6)

    pack = tmp_path / "rc_pack"
    pack.mkdir()
    gains = torch.tensor([0.1, 0.15, 0.12, 0.4, 0.35, 0.3, 0.02, -0.02])
    rng = np.random.default_rng(7)
    T = 40
    st = np.zeros((T, 11), dtype=np.float32)
    act = rng.uniform(-0.8, 0.8, size=(T, 7)).astype(np.float32)
    base = np.zeros((T, 5), dtype=np.float32)
    base[18:22, 4] = 1.0
    base[:18, 4] = -1.0
    base[22:, 4] = -1.0
    st[0] = unit_state()
    for t in range(T - 1):
        if base[t, 4] > 0.0:
            st[t + 1] = st[t] + np.array([0.5, -0.5, 0.2, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        else:
            st[t + 1] = sp.analytic_next(torch.tensor(st[t : t + 1]), torch.tensor(act[t : t + 1]), gains)[0].numpy()
    with h5py.File(pack / "fit_256.hdf5", "w") as hf:
        g = hf.create_group("episodes/CloseDrawer__demo_0")
        g.create_dataset("state_11d", data=st)
        g.create_dataset("actions_cmd_7d", data=act)
        g.create_dataset("base_action", data=base)
    man = {
        "action_dim": 12,
        "num_views": 3,
        "tasks": ["CloseDrawer"],
        "robot_names": ["PandaOmron"],
        "robot_by_task": {"CloseDrawer": "PandaOmron"},
        "fit_episode_keys": ["CloseDrawer__demo_0"],
        "fit_episode_tasks": ["CloseDrawer"],
        "fit_episode_lengths": [T + 1],
    }
    man["manifest_sha256"] = compute_split_sha256(man)
    cluster.write_json(pack / "manifest.json", man)
    cluster.write_json(
        pack / "fit_stats_singletask.json",
        {"schema_version": 63, "b1_diagnostics": {"PandaOmron": {"b1_arm_active_only": True}}},
    )
    model = sp.fit_spindle_offline_from_packs([(pack, man)], "PandaOmron", "cpu", smoke=True)
    torch.testing.assert_close(model.gains[:6], gains[:6], atol=1e-4, rtol=1e-3)


def test_12d_offline_pack_masking_and_npy_ram_promotion(tmp_path):
    import h5py
    from caf_vla import build_pack as bp
    from caf_vla.data_pack import Stage2CachedFastDataset
    from caf_vla.geometry import ResidualScale6D, compute_split_sha256

    pack = tmp_path / "pack12"
    pack.mkdir()
    rng = np.random.default_rng(19)
    n_ep = 5
    ep_len = 240
    n_tot = n_ep * ep_len
    ep_keys = [f"CloseDrawer__demo_{i}" for i in range(n_ep)]
    with h5py.File(pack / "fit_256.hdf5", "w") as hf:
        for ek in ep_keys:
            dm = rng.uniform(-0.02, 0.02, size=(ep_len, 6)).astype(np.float32)
            u = (dm * 20.0 + rng.normal(0.0, 0.005, size=(ep_len, 6))).astype(np.float32)
            u[150:180] = (dm[150:180] * 20.0 + rng.normal(0.0, 0.25, size=(30, 6))).astype(np.float32)
            base = np.zeros((ep_len, 5), dtype=np.float32)
            base[:, 4] = -1.0
            base[180:, 4] = 1.0
            u[180:] = 0.99
            dm[180:] = 0.0
            g_col = np.ones((ep_len, 1), dtype=np.float32)
            st = np.tile(unit_state(), (ep_len, 1))
            ep = hf.create_group(f"episodes/{ek}")
            ep.create_dataset("actions_cmd_7d", data=np.hstack([u, g_col]))
            ep.create_dataset("actions_motion_7d", data=np.hstack([dm, g_col]))
            ep.create_dataset("state_11d", data=st)
            ep.create_dataset("base_action", data=base)
    with h5py.File(pack / "holdout_256.hdf5", "w") as hf:
        hf.create_group("episodes")
    man = {
        "action_dim": 12,
        "num_views": 3,
        "output_max": [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
        "tasks": ["CloseDrawer"],
        "robot_names": ["PandaOmron"],
        "robot_by_task": {"CloseDrawer": "PandaOmron"},
        "fit_episode_keys": ep_keys,
        "fit_episode_tasks": ["CloseDrawer"] * n_ep,
        "fit_episode_lengths": [ep_len + 1] * n_ep,
        "holdout_episode_keys": [],
        "holdout_episode_tasks": [],
        "holdout_episode_lengths": [],
    }
    man["manifest_sha256"] = compute_split_sha256(man)
    stats = bp.fit_pack_statistics(pack, man)
    assert stats["b1_diagnostics"]["PandaOmron"]["b1_arm_active_only"] is True
    assert stats["b1_diagnostics"]["PandaOmron"]["arm_active_frac"] == pytest.approx(0.75)
    np.testing.assert_allclose(np.diag(stats["b1"]["A"]), np.full(6, 20.0), atol=2.0)
    with h5py.File(pack / "fit_256.hdf5", "r") as hf:
        z_arr = hf["episodes/CloseDrawer__demo_0/z_star"][:]
        np.testing.assert_array_equal(z_arr[180:], np.zeros(60, dtype=z_arr.dtype))

    anc_p = tmp_path / "anchor.h5"
    with h5py.File(anc_p, "w") as ha:
        ha.attrs["complete"] = True
        ha.attrs["manifest_sha256"] = man["manifest_sha256"]
        ha.attrs["normalizer_sha256"] = stats["normalizer_sha256"]
        ha.attrs["target_type"] = "motion"
        ha.attrs["visual_prefix_sha256"] = "a" * 64
        ha.attrs["slow_ckpt_sha256"] = "b" * 64
        ha.attrs["has_holdout"] = False
        ha.attrs["c1_reason"] = "robocasa_no_holdout"
        ha.attrs["c1_evaluated"] = False
        ha.attrs["c1_passed"] = False
        ha.attrs["smoke_run"] = True
        ha.attrs["allow_tf32"] = False
        ha.create_dataset("pred_norm_chunks", data=np.zeros((n_tot, 2, 16, 7), dtype=np.float32))
        ha.create_dataset("c_text", data=np.zeros((n_tot, 16), dtype=np.float32))
        ha.create_dataset("c_vis", data=np.zeros((n_tot, 16), dtype=np.float32))
    wr_p = tmp_path / "wrist.npy"
    np.save(wr_p, np.zeros((n_tot, 4, 8), dtype=np.uint16))
    cluster.write_json(
        wr_p.with_suffix(".json"),
        {
            "complete": True,
            "manifest_sha256": man["manifest_sha256"],
            "deepstack_idx": 0,
            "visual_tap": "pre_merger",
            "token_layout": "merged_grid",
            "deepstack_visual_sha256": "a" * 64,
            "allow_tf32": False,
        },
    )
    ds = Stage2CachedFastDataset(
        pack_dir=str(pack),
        anchor_cache_h5=str(anc_p),
        deepstack_cache_h5=str(wr_p),
        residual_target_mode="r_gt",
        feedback_mode="fresh",
        residual_scale=ResidualScale6D(sigma=np.ones(6, dtype=np.float32)),
        train_horizon=1,
        fit_stats_file="fit_stats_singletask.json",
        deterministic_h=0,
    )
    ds.preload_caches_to_ram()
    assert ds._ram_ds_u16_t is not None and ds._mapped_wrist is None
    batch = ds.get_batch_from_ram(np.array([0, 179, 180, 239]), device="cpu")
    np.testing.assert_array_equal(batch["w_valid"].numpy(), np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32))
    assert float(ds[0]["w_valid"]) == 1.0 and float(ds[200]["w_valid"]) == 0.0

    pol = a2.A2C2Adapter(torch.zeros(11), torch.ones(11), torch.zeros(7), torch.ones(7)).eval()
    maps = torch.zeros(2, 2, 512, 8, 8)
    raw = torch.zeros(2, 16, 7)
    tar = torch.tensor([[0.0] * 7, [100.0] * 7], dtype=torch.float32)
    with torch.no_grad():
        pol.model.residual_head[-1].weight.zero_()
        pol.model.residual_head[-1].bias.zero_()
        loss_masked = pol(
            maps, torch.zeros(2, 11), raw, torch.zeros(2, 5120), torch.zeros(2, dtype=torch.long),
            torch.zeros(2, 1), target=tar, mask=torch.tensor([1.0, 0.0]),
        )
        assert float(loss_masked) == pytest.approx(0.0, abs=1e-7)


def test_train_only_prematerialized_packs_skip_raw_and_wandb_default(tmp_path):
    a_def = pipeline.parse_args(["--gpus", "8", "--local-only", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)])
    assert a_def.rc_action_mode == "12d"
    assert a_def.include_offline_calib_ablation is False
    a_cal = pipeline.parse_args(
        ["--gpus", "8", "--local-only", "--include-offline-calib-ablation", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)]
    )
    assert a_cal.include_offline_calib_ablation is True
    assert pipeline.fingerprint(a_def) == pipeline.fingerprint(a_cal)

    env = cluster.slot_env(["0"], 0, {})
    assert env["SWANLAB_MODE"] == "offline"
    assert env["SWANLAB_ON_ONLINE_ERROR"] == "offline"
    assert "SWANLAB_DISABLED" not in env
    assert "WANDB_DISABLED" not in env
    env_key = cluster.slot_env(["0"], 0, {"SWANLAB_API_KEY": "dummy_key_123"})
    assert env_key["SWANLAB_MODE"] == "online"
    assert cluster.redact("api_key=dummy_key_123") == "api_key=[redacted]"

    data = tmp_path / "DATA"
    (data / "VLAct_Qwen3_Pretrain" / "checkpoints").mkdir(parents=True)
    vl = data / download_assets.VLACT
    vl.write_bytes(b"vl")
    rn = data / download_assets.RESNET
    rn.write_bytes(b"rn")
    qm = data / download_assets.QWEN
    qm.mkdir(parents=True)
    (qm / "config.json").write_text("{}", encoding="utf-8")
    (qm / "model.safetensors").write_bytes(b"qw")
    files = {
        "config.json": download_assets.sha256_file(qm / "config.json"),
        "model.safetensors": download_assets.sha256_file(qm / "model.safetensors"),
    }
    cluster.write_json(qm / "verified_model_sha256.json", {"repo": "Qwen/" + download_assets.QWEN, "revision": "rev1", "files": files})
    prov = download_assets.build_assets_provenance(data, tmp_path / "missing_raw", skip_rua=True, strict=True, skip_raw=True)
    assert prov["raw_manifest_sha256"] == "" and prov["vlact_sha256"] == download_assets.sha256_file(vl)

    r_rc = pipeline.Recipe(tmp_path, tmp_path, "rc24", 75000, "12d", 2, "PandaOmron")
    cluster.check_cli(pipeline.calibration([r_rc], offline_pack_only=True))
    cluster.check_cli(r_rc.evaluate("space_style", tmp_path / "sp_off.json", space_offline_b1_init=True))


def test_audit_regressions_eval_suite_wandb_provenance_and_12d_guards(tmp_path, monkeypatch):
    import io
    import threading

    r_mg = pipeline.Recipe(tmp_path, tmp_path, "Stack_D1", 50000, "7d", 2, "Panda")
    assert pipeline._eval_suite_tasks(r_mg) == ("Stack_D1",)

    captured = {}

    class _FakeProc:
        returncode = 0

        def __init__(self):
            self.stdout = io.StringIO("")

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def _fake_popen(argv, **kw):
        captured["env"] = dict(kw.get("env") or {})
        return _FakeProc()

    monkeypatch.setattr(cluster.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(cluster, "check_cli", lambda cmd: None)
    cmd_tr = cluster.Command("train", "caf_vla.train_stage2_fast", ())
    cluster.run_streaming(cmd_tr, {"SWANLAB_DISABLED": "true", "WANDB_DISABLED": "true"}, tmp_path / "run.log", threading.Event())
    assert captured["env"]["SWANLAB_MODE"] == "offline"
    assert captured["env"]["SWANLAB_ON_ONLINE_ERROR"] == "offline"
    assert "SWANLAB_DISABLED" not in captured["env"]
    assert "WANDB_DISABLED" not in captured["env"]

    p_train_only = {
        "raw_manifest_sha256": "",
        "vlact_sha256": "v" * 64,
        "resnet_sha256": "r" * 64,
        "models": {"Qwen/M": {"files_sha256": "m" * 64}},
        "packs_manifest_sha256": {"rc24": "p" * 64},
    }
    p_full_eval = {
        "raw_manifest_sha256": "x" * 64,
        "vlact_sha256": "v" * 64,
        "resnet_sha256": "r" * 64,
        "models": {"Qwen/M": {"files_sha256": "m" * 64}},
        "packs_manifest_sha256": {"rc24": "p" * 64},
    }
    merged = pipeline._merge_and_check_provenance(p_train_only, p_full_eval)
    assert merged["raw_manifest_sha256"] == "x" * 64
    assert merged["packs_manifest_sha256"] == {"rc24": "p" * 64}
    assert pipeline._contract_provenance_sha(p_train_only) == pipeline._contract_provenance_sha(merged)
    with pytest.raises(ValueError, match="Asset provenance differs"):
        pipeline._merge_and_check_provenance(p_train_only, {**p_full_eval, "packs_manifest_sha256": {"rc24": "q" * 64}})

    leg_pack = tmp_path / "leg12d"
    leg_pack.mkdir()
    cluster.write_json(leg_pack / "fit_stats_singletask.json", {"schema_version": 62, "b1_diagnostics": {"PandaOmron": {}}})
    with pytest.raises(ValueError, match="Legacy 12D pack"):
        pipeline._validate_pack_12d_stats(leg_pack, {"action_dim": 12, "robot_names": ["PandaOmron"]})
    cluster.write_json(
        leg_pack / "fit_stats_singletask.json",
        {"schema_version": 63, "b1_diagnostics": {"PandaOmron": {"b1_arm_active_only": "False"}}},
    )
    with pytest.raises(ValueError, match="Legacy 12D pack"):
        pipeline._validate_pack_12d_stats(leg_pack, {"action_dim": 12, "robot_names": ["PandaOmron"]})

    sp_mod = __import__("caf_vla.spindle", fromlist=["Spindle"])
    model_sp = sp_mod.Spindle(np.ones(8, dtype=np.float32), np.zeros(18, dtype=np.float32), np.ones(18, dtype=np.float32))
    sp_p = tmp_path / "PandaOmron.pt"
    torch.save(
        {
            "model": model_sp.state_dict(),
            "final": True,
            "robot": "PandaOmron",
            "slow_hashes": ["s" * 64],
            "calibration_mode": "offline_pack",
            "calibration_split": "A",
            "smoke_run": False,
        },
        sp_p,
    )
    sp_mod.Spindle.load(sp_p, "PandaOmron", "s" * 64, "cpu", forbid_smoke=True, expected_mode="offline_pack")
    with pytest.raises(ValueError, match="calibration_mode mismatch"):
        sp_mod.Spindle.load(sp_p, "PandaOmron", "s" * 64, "cpu", forbid_smoke=True, expected_mode="online_split_a")


def test_pilot_train_eval_deferred_and_wandb_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "require_space", lambda *a, **k: None)
    a_def = pipeline.parse_args(
        ["--eval-deferred", "--gpus", "1", "--local-only", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)]
    )
    assert a_def.eval_deferred is True and a_def.gpus == 1
    with pytest.raises(SystemExit):
        pipeline.parse_args(["--eval-deferred", "--train-only"])
    with pytest.raises(SystemExit):
        pipeline.parse_args(["--eval-deferred", "--smoke"])

    monkeypatch.setattr(cluster, "detect_cluster", lambda: (0, 1))
    monkeypatch.setattr(pipeline, "detect_cluster", lambda: (0, 1))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(total=32 << 30, free=32 << 30))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    rank_d, q_d = pipeline.init_context(a_def, tmp_path / "ed_work", tmp_path)
    assert rank_d == 0 and q_d.ids == ["0"]

    r = pipeline.Recipe(root=tmp_path / "pt", raw=tmp_path / "raw", task="Threading_D2", steps=100, mode="7d", width=2, robot="Panda")
    ck = r.ckpt("motion", 42)
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(b"slow_m42")
    ran = []

    class DummySync:
        def archive(self, *args, **kwargs):
            pass

    def fake_run(cmd):
        ran.append(cmd.module)
        for art in pipeline.command_artifacts(cmd, r.robot):
            art.parent.mkdir(parents=True, exist_ok=True)
            art.write_text("ok", encoding="utf-8")

    outs = pipeline.pilot_train(r, DummySync(), fake_run)
    assert outs and ran.count("caf_vla.train_stage2_fast") == len(pipeline.CANDIDATES)
    assert "caf_vla.eval_parallel" not in ran
    ran.clear()
    pipeline.pilot_task(r, DummySync(), fake_run)
    assert "caf_vla.cache_builder" not in ran
    assert "caf_vla.train_stage2_fast" not in ran
    assert ran.count("caf_vla.eval_parallel") == len(pipeline.CANDIDATES)

    sync_sp = cluster.HuggingFaceResultsSync(tmp_path / "fin_sp", "sp0", enabled=False)
    cluster.write_json(tmp_path / "fin_sp" / "train_only_manifest.json", {"mode": "train_only", "phase": "slow_and_pilot"})
    assert sync_sp.finish(True, execution_mode="train_only") is True
    sp_rec = cluster.read_json(tmp_path / "fin_sp" / "DELIVERY_RECEIPT.json")
    assert sp_rec["slow_training_complete"] is True and sp_rec["training_complete"] is False and sp_rec["complete"] is False

    logged = []

    class FakeRun:
        def __init__(self):
            self.summary = {}

        def log(self, data, step=None):
            logged.append((dict(data), step))

        def finish(self):
            logged.append(("finished", None))

    fake_run_obj = FakeRun()
    fake_sl = SimpleNamespace(
        init=lambda **kw: fake_run_obj,
        Text=lambda data, caption="": {"text": data, "caption": caption},
    )
    monkeypatch.setitem(sys.modules, "swanlab", fake_sl)
    wb = cluster.OptionalSwanLabRun(project="caf_summary", name="u1", log_dir=tmp_path / "sl", config={"k": 1}, enabled=True)
    wb.log_summary({"pooled_sr": 0.75, "bad": float("nan")})
    wb.log_table("tbl", ["a", "b"], [[1, 2]])
    wb.finish()
    assert fake_run_obj.summary == {"pooled_sr": 0.75}
    assert any(isinstance(x[0], dict) and "tbl" in x[0] and "| a | b |" in x[0]["tbl"]["text"] for x in logged)
    assert logged[-1] == ("finished", None)


def test_p0_regressions_attempt_wandb_cleanup_portable_cc_and_eval_deferred_guards(tmp_path, monkeypatch):
    import os
    import threading

    monkeypatch.setattr(cluster, "detect_cluster", lambda: (0, 1))
    monkeypatch.setattr(pipeline, "detect_cluster", lambda: (0, 1))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("SWANLAB_LOG_DIR", raising=False)
    a_def = pipeline.parse_args(
        ["--eval-deferred", "--gpus", "1", "--local-only", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)]
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(total=4 << 30, free=4 << 30))
    _, q_ed = pipeline.init_context(a_def, tmp_path / "ed_shm", tmp_path)
    assert q_ed.env["SWANLAB_LOG_DIR"] == str((tmp_path / "ed_shm") / "swanlog")

    with pytest.raises(SystemExit):
        pipeline.parse_args(["--eval-deferred", "--gpus", "1", "--track-c", "--local-only"])

    res_dir = tmp_path / "res_wb"
    (res_dir / "main").mkdir(parents=True)
    (res_dir / "main" / "ok.json").write_text("{}", encoding="utf-8")
    (res_dir / "main" / "wandb" / "offline-run-1" / "files").mkdir(parents=True)
    (res_dir / "main" / "wandb" / "offline-run-1" / "files" / "wandb-metadata.json").write_text("{}", encoding="utf-8")
    (res_dir / "main" / "swanlog" / "run-1" / "files").mkdir(parents=True)
    (res_dir / "main" / "swanlog" / "run-1" / "files" / "swanlab-metadata.json").write_text("{}", encoding="utf-8")
    assert [p.name for p in pipeline.result_files(res_dir)] == ["ok.json"]
    assert [p.name for p in cluster.artifacts(res_dir, slow=False)] == ["ok.json"]

    out_target = tmp_path / "stage2_out"
    cmd_s2 = cluster.Command("train", "caf_vla.train_stage2_fast", ("--output_dir", str(out_target)))

    def fake_stream(c, env, log, stop):
        idx = c.args.index("--output_dir") + 1
        d = Path(c.args[idx])
        d.mkdir(parents=True, exist_ok=True)
        (d / "fast_final.pt").write_bytes(b"pt")
        (d / "STAGE2_COMPLETE.json").write_text("{}", encoding="utf-8")
        sl_sub = d / "swanlog" / "run-1" / "files"
        sl_sub.mkdir(parents=True, exist_ok=True)
        (sl_sub / "swanlab-metadata.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(cluster, "run_streaming", fake_stream)
    lease_p = tmp_path / "attempt.lock"
    with cluster.claim(lease_p) as lease:
        cluster._run_attempt(cmd_s2, {}, tmp_path / "attempt.log", threading.Event(), lease)
    assert (out_target / "fast_final.pt").is_file()
    assert not list(tmp_path.glob(f".{lease.attempt_id}.*"))

    root_a = tmp_path / "mount_a" / "tag1"
    r_a = pipeline.Recipe(root=root_a, raw=tmp_path / "raw", task="Stack_D1", steps=100, mode="7d", width=2, robot="Panda")
    ck_a = r_a.ckpt("motion", 42)
    ck_a.parent.mkdir(parents=True, exist_ok=True)
    ck_a.write_bytes(b"slow_portable")
    cmd_a = r_a.fast("V5", 42, r_a.out / "caf_42")
    cc_a = pipeline.CompletedCommands(
        r_a,
        lambda c: [
            (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"fast_v5"))
            for p in pipeline.command_artifacts(c, r_a.robot)
        ],
    )
    cc_a(cmd_a)
    assert cc_a.ready(cmd_a)

    root_b = tmp_path / "mount_b" / "tag1"
    shutil.copytree(root_a, root_b)
    for fp in root_b.rglob("*"):
        if fp.is_file():
            os.utime(fp, (1700000000, 1700000000))
    r_b = pipeline.Recipe(root=root_b, raw=tmp_path / "raw_b", task="Stack_D1", steps=100, mode="7d", width=2, robot="Panda")
    cmd_b = r_b.fast("V5", 42, r_b.out / "caf_42")
    cc_b = pipeline.CompletedCommands(r_b, lambda c: pytest.fail("Should reuse copied cross-mount checkpoint"))
    assert cc_b.ready(cmd_b)
    sync_pub = cluster.HuggingFaceResultsSync(root_b, "tag1", enabled=False)
    pub_names = {p.name for p in sync_pub._published(final=False)}
    assert "fast_final.pt" in pub_names and "STAGE2_COMPLETE.json" in pub_names

    init_seen = []

    class FakeRunLog:
        def __init__(self):
            self.logged = []

        def log(self, data, step=None):
            self.logged.append(dict(data))

        def finish(self):
            pass

    frl = FakeRunLog()

    def fake_init(**kw):
        init_seen.append(dict(kw))
        return frl

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=fake_init))
    monkeypatch.delenv("SWANLAB_API_KEY", raising=False)
    monkeypatch.delenv("SWANLAB_MODE", raising=False)
    wb2 = cluster.OptionalWandbRun(project="caf_eval", name="n1", log_dir=tmp_path / "sl2", enabled=True)
    wb2.log({"ok": 1.5, "bad_nan": float("nan"), "bad_inf": float("inf")})
    wb2.finish()
    assert init_seen and init_seen[0]["name"] == "n1" and init_seen[0]["mode"] == "offline"
    assert init_seen[0]["reinit"] is True and init_seen[0]["on_online_error"] == "offline"
    assert init_seen[0]["log_dir"] == str(tmp_path / "sl2" / "swanlog" / f"n1_{os.getpid()}")
    assert frl.logged == [{"ok": 1.5}]

    mg_fast_args = r_b.fast("V5", 42, r_b.out / "caf_42").args
    assert "--max_steps" in mg_fast_args and mg_fast_args[mg_fast_args.index("--max_steps") + 1] == "15000"
    r_rc_chk = pipeline.Recipe(root=root_b, raw=tmp_path / "raw_b", task="rc24", steps=75000, mode="12d", width=2, robot="PandaOmron")
    assert "--max_steps" in r_rc_chk.fast("V5", 42, r_rc_chk.out / "caf_42").args

    egl_calls = []
    monkeypatch.setattr(cluster, "configure_egl_env", lambda dev, env: egl_calls.append(dev))
    cluster.slot_env(["0"], 0, {"CAF_SKIP_EGL_ENV": "1"})
    assert egl_calls == []

    modes_seen = []
    login_seen = []

    def fake_init_fb(**kw):
        modes_seen.append(kw.get("mode"))
        if kw.get("mode") == "online":
            raise RuntimeError("no auth")
        return frl

    monkeypatch.setitem(
        sys.modules,
        "swanlab",
        SimpleNamespace(init=fake_init_fb, login=lambda **kw: login_seen.append(dict(kw))),
    )
    monkeypatch.setenv("SWANLAB_API_KEY", "sl_test_secret_key")
    monkeypatch.setenv("SWANLAB_MODE", "online")
    assert cluster.redact("err SWANLAB_API_KEY=sl_test_secret_key") == "err SWANLAB_API_KEY=[redacted]"
    wb_fb = cluster.OptionalWandbRun(project="caf_eval", name="fb", log_dir=tmp_path / "sl_fb", enabled=True)
    wb_fb.finish()
    assert modes_seen == ["online", "offline"]
    assert login_seen == [{"api_key": "sl_test_secret_key", "save": False}]

    import ast
    from caf_vla import eval_parallel as _ep_mod

    ep_tree = ast.parse(Path(_ep_mod.__file__).read_text(encoding="utf-8"))
    main_fn = next(n for n in ep_tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    local_hashlib_imports = [
        n for n in ast.walk(main_fn)
        if isinstance(n, ast.Import) and any(a.name == "hashlib" for a in n.names)
    ]
    assert hasattr(_ep_mod, "hashlib") and not local_hashlib_imports

    d_raw_skip = tmp_path / "skip_raw_k"
    (d_raw_skip / "VLAct_Qwen3_Pretrain" / "checkpoints").mkdir(parents=True)
    (d_raw_skip / download_assets.VLACT).write_bytes(b"vl")
    (d_raw_skip / download_assets.RESNET).write_bytes(b"rn")
    (d_raw_skip / download_assets.QWEN).mkdir(parents=True)
    unpacked_calls = []
    monkeypatch.setattr(download_assets, "VLACT_SHA256", download_assets.sha256_file(d_raw_skip / download_assets.VLACT))
    monkeypatch.setattr(download_assets, "RESNET_SHA256", download_assets.sha256_file(d_raw_skip / download_assets.RESNET))
    monkeypatch.setattr(download_assets, "verify_model", lambda *a, **k: None)
    monkeypatch.setattr(download_assets, "unpack_kitchen", lambda r_dir, k_dir: unpacked_calls.append((r_dir, k_dir)))
    download_assets.download_assets(
        data_dir=d_raw_skip,
        offline=True,
        skip_rua=True,
        skip_raw=True,
        kitchen=tmp_path / "k_target",
    )
    assert len(unpacked_calls) == 1 and unpacked_calls[0][1] == tmp_path / "k_target"


def test_zero_egl_assemble_packs_unpack_kitchen_and_eval_seed(tmp_path, monkeypatch):
    import io
    import tarfile
    import zipfile
    import zstandard as zstd
    import h5py
    from scripts import assemble_packs

    raw_k = tmp_path / "raw_k"
    zdir = raw_k / "robocasa_v02_kitchen_assets"
    zdir.mkdir(parents=True)
    assets_out = tmp_path / "assets_out"
    for zname in ("textures", "fixtures", "generative_textures", "objaverse", "aigen_objs"):
        zp = zdir / f"{zname}.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("__MACOSX/._obj.xml", b"junk")
            zf.writestr(f"{zname}/._hidden.xml", b"junk")
            zf.writestr(".DS_Store", b"junk")
            zf.writestr(f"{zname}/item.xml", b"<xml/>")
    download_assets.unpack_kitchen(raw_k, assets_out)
    assert (assets_out / "fixtures" / "item.xml").is_file()
    assert (assets_out / "objects" / "objaverse" / "item.xml").is_file()
    assert not (assets_out / "__MACOSX").exists()
    download_assets.unpack_kitchen(raw_k, assets_out)

    p_tr = {
        "raw_manifest_sha256": "",
        "vlact_sha256": "v" * 64,
        "resnet_sha256": "r" * 64,
        "models": {"Qwen/M": {"files_sha256": "m" * 64}},
        "packs_manifest_sha256": {
            "rc24": {"manifest": "a" * 64, "fit_stats": "b" * 64, "csdw": "c" * 64},
        },
    }
    p_def = {
        "raw_manifest_sha256": "",
        "vlact_sha256": "v" * 64,
        "resnet_sha256": "r" * 64,
        "models": {"Qwen/M": {"files_sha256": "m" * 64}},
        "packs_manifest_sha256": {
            "rc24": {"manifest": "a" * 64, "fit_stats": "b" * 64},
        },
    }
    m_dict = pipeline._merge_and_check_provenance(p_tr, p_def)
    assert m_dict["packs_manifest_sha256"]["rc24"]["csdw"] == "c" * 64
    assert pipeline._contract_provenance_sha(p_tr) == pipeline._contract_provenance_sha(m_dict)
    p_bad = {**p_def, "packs_manifest_sha256": {"rc24": {"manifest": "a" * 64, "fit_stats": "d" * 64}}}
    with pytest.raises(ValueError, match="Asset provenance differs"):
        pipeline._merge_and_check_provenance(p_tr, p_bad)

    q_clean = cluster.Queue(tmp_path / "q_clean", ["0"], {})
    out_dir = tmp_path / "q_clean" / "out_fast"
    cmd_f = pipeline.command("train", "caf_vla.train_stage2_fast", "--output_dir", out_dir)

    def _fake_wb_run(command, env, log, stop):
        d = Path(command.args[command.args.index("--output_dir") + 1])
        (d / "swanlog" / "run-123" / "files").mkdir(parents=True, exist_ok=True)
        (d / "swanlog" / "run-123" / "files" / "meta.json").write_text("{}", encoding="utf-8")
        (d / "fast_final.pt").write_bytes(b"ok")
        cluster.write_json(d / "STAGE2_COMPLETE.json", {"ok": True})

    monkeypatch.setattr(cluster, "run_streaming", _fake_wb_run)
    monkeypatch.setattr(cluster, "check_cli", lambda c: None)
    q_clean.run("f_clean", {"k": lambda run: run(cmd_f)}, outputs=lambda _: [out_dir / "fast_final.pt"])
    assert (out_dir / "fast_final.pt").is_file() and not (out_dir / "swanlog").exists()

    def _make_shard_zst(zst_path, task, val_u8, n_eps=3, ep_len=60):
        stage = tmp_path / f"mk_{task}"
        stage.mkdir(parents=True, exist_ok=True)
        n_f = n_eps * ep_len
        rng = np.random.default_rng(11 if val_u8 == 7 else 23)
        rgb = np.full((n_f, 3, 256, 256, 3), val_u8, dtype=np.uint8)
        np.save(stage / "rgb.npy", rgb)
        np.save(stage / "episode_offsets.npy", np.cumsum([0] + [ep_len] * n_eps, dtype=np.int64))
        eks = [f"{task}__demo_{i}" for i in range(n_eps)]
        with h5py.File(stage / "fit_256.hdf5", "w") as hf:
            for ek in eks:
                dm = rng.uniform(-0.02, 0.02, size=(ep_len, 6)).astype(np.float32)
                u = (dm * 20.0 + rng.normal(0.0, 0.004, size=(ep_len, 6))).astype(np.float32)
                u[35:45] = (dm[35:45] * 20.0 + rng.normal(0.0, 0.25, size=(10, 6))).astype(np.float32)
                base = np.zeros((ep_len, 5), dtype=np.float32)
                base[:, 4] = -1.0
                base[-5:, 4] = 1.0
                g_col = np.ones((ep_len, 1), dtype=np.float32)
                st = np.tile(unit_state(), (ep_len, 1))
                pos = np.cumsum(np.vstack([np.zeros((1, 3), dtype=np.float32), dm[:-1, :3]]), axis=0).astype(np.float32)
                quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (ep_len, 1))
                ep = hf.create_group(f"episodes/{ek}")
                ep.create_dataset("eef_pos", data=pos)
                ep.create_dataset("eef_quat", data=quat)
                ep.create_dataset("actions_cmd_7d", data=np.hstack([u, g_col]))
                ep.create_dataset("actions_motion_7d", data=np.hstack([dm, g_col]))
                ep.create_dataset("state_11d", data=st)
                ep.create_dataset("base_action", data=base)
                ep.create_dataset("z_star", data=np.zeros(ep_len, dtype=np.float32))
        cluster.write_json(
            stage / "manifest.json",
            {
                "schema_version": "caf_rgb_1",
                "tasks": [task],
                "image_size": 256,
                "num_views": 3,
                "action_dim": 12,
                "action_horizon": 16,
                "n_fit_per_task": n_eps,
                "n_holdout_per_task": 0,
                "fit_episode_keys": eks,
                "fit_episode_tasks": [task] * n_eps,
                "fit_episode_lengths": [ep_len + 1] * n_eps,
                "fit_episode_langs": ["do task"] * n_eps,
                "num_valid_transitions_by_task": {task: n_f},
                "robot_by_task": {task: "PandaOmron"},
                "robot_names": ["PandaOmron"],
                "output_max": [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
                "env_args_by_task": {task: {"env_name": task}},
                "hardware_egl_verified": True,
                "gl_renderers": ["NVIDIA L4/PCIe/SSE2"],
            },
        )
        zst_path.parent.mkdir(parents=True, exist_ok=True)
        cctx = zstd.ZstdCompressor(level=1)
        with zst_path.open("wb") as fh:
            with cctx.stream_writer(fh) as writer:
                with tarfile.open(fileobj=writer, mode="w|") as tf:
                    for fp in sorted(stage.iterdir()):
                        tf.add(fp, arcname=f"{task}/{fp.name}")
        cluster.write_json(
            zst_path.with_name(f"{task}.sha256.json"),
            {"archive_sha256": assemble_packs._sha256(zst_path)},
        )

    shards_dir = tmp_path / "arch" / "v63_hw_egl_256" / "rc24_shards"
    _make_shard_zst(shards_dir / "TaskA.tar.zst", "TaskA", 7, n_eps=3, ep_len=180)
    _make_shard_zst(shards_dir / "TaskB.tar.zst", "TaskB", 19, n_eps=3, ep_len=160)
    monkeypatch.setattr(assemble_packs, "tasks_for_mode", lambda m: ("TaskA", "TaskB"))
    monkeypatch.setattr(assemble_packs, "score_pack", lambda d: (Path(d) / "csdw_weights_gamma0p37.npz").write_bytes(b"csdw"))
    out_packs = tmp_path / "out_packs"
    assembled = assemble_packs.assemble_rc_from_shards(shards_dir, out_packs, rc_mode="rc10", action_dim=12, verify_sha=True)
    arr = np.load(assembled / "rgb.npy", mmap_mode="r")
    assert arr.shape == (1020, 3, 256, 256, 3) and arr.dtype == np.uint8
    assert int(arr[0, 0, 0, 0, 0]) == 7 and int(arr[539, 2, 10, 10, 2]) == 7
    assert int(arr[540, 0, 0, 0, 0]) == 19 and int(arr[1019, 2, 10, 10, 2]) == 19
    del arr
    man_a = cluster.read_json(assembled / "manifest.json")
    stats_a = cluster.read_json(assembled / "fit_stats_singletask.json")
    assert man_a["action_dim"] == 12 and man_a["hardware_egl_verified"] is True
    assert man_a["env_args_by_task"] == {"TaskA": {"env_name": "TaskA"}, "TaskB": {"env_name": "TaskB"}}
    assert stats_a["schema_version"] == 63 and stats_a["b1_diagnostics"]["PandaOmron"]["b1_arm_active_only"] is True
    assert assemble_packs._resolve_archive_root(tmp_path / "arch") == tmp_path / "arch" / "v63_hw_egl_256"
    assert assemble_packs.assemble_rc_from_shards(shards_dir, out_packs, rc_mode="rc10", action_dim=12) == assembled

    from caf_vla.baselines import PassiveSE3Tracker
    from caf_vla.geometry import NominalMapB1

    tr = PassiveSE3Tracker(b1=NominalMapB1(A=np.eye(6), b=np.zeros(6)), beta=0.35, context_tag="pilot1_diagnostic")
    tr.reset_anchor(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
    dm0 = np.array([0.02, -0.01, 0.0, 0.0, 0.0, 0.05], dtype=np.float64)
    np.testing.assert_allclose(tr.step_command(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), dm0), dm0, atol=1e-6)
    a4 = pipeline.parse_args(["--gpus", "4", "--eval-deferred", "--local-only", "--work-dir", str(tmp_path), "--data-dir", str(tmp_path)])
    assert a4.gpus == 4 and a4.eval_deferred is True
    with pytest.raises(SystemExit):
        pipeline.parse_args(["--gpus", "4", "--local-only"])

    from caf_vla.data_pack import MimicGenStage1Dataset, read_manifest
    from caf_vla.geometry import compute_split_sha256

    ds12 = MimicGenStage1Dataset(str(assembled), target_type="motion", split="fit", action_horizon=16)
    with h5py.File(assembled / "fit_256.hdf5", "r") as hf12:
        k0 = man_a["fit_episode_keys"][0]
        ba_tail = hf12["episodes"][k0]["base_action"][164:180]
    sample12 = ds12[164]
    bd_mask = ba_tail[:, 4] > 0.0
    assert int(bd_mask.sum()) == 5
    zero_norm = ds12.dm_norm.normalize(np.zeros((1, 6), dtype=np.float32))[0]
    np.testing.assert_allclose(sample12["action"][bd_mask, :6], np.broadcast_to(zero_norm, (5, 6)), atol=1e-5)
    assert "hardware_egl_verified" in man_a
    bad_man_dir = tmp_path / "bad_egl_none"
    bad_man_dir.mkdir()
    bad_m = dict(man_a)
    bad_m.pop("manifest_sha256", None)
    bad_m["hardware_egl_verified"] = None
    bad_m["manifest_sha256"] = compute_split_sha256(bad_m)
    cluster.write_json(bad_man_dir / "manifest.json", bad_m)
    with pytest.raises(ValueError, match="software EGL"):
        read_manifest(bad_man_dir)


def test_rua_adapter_split_simulator_mobile_base_axis_guard(monkeypatch):
    import types
    from caf_vla import rua_adapter

    class _BaseRobot:
        pass

    class _BaseSim:
        @property
        def over(self):
            return False

    class _BaseServer:
        def open(self, task, seed, size=512, split="B"):
            return {"ok": True}

    fake_pkg = types.ModuleType("rua_harness.benches.robocasa")
    fake_pkg.control = types.SimpleNamespace(Robot=_BaseRobot)
    fake_pkg.sim = types.SimpleNamespace(CasaSim=_BaseSim)
    fake_pkg.server = types.SimpleNamespace(Server=_BaseServer)
    monkeypatch.setitem(sys.modules, "rua_harness", types.ModuleType("rua_harness"))
    monkeypatch.setitem(sys.modules, "rua_harness.benches", types.ModuleType("rua_harness.benches"))
    monkeypatch.setitem(sys.modules, "rua_harness.benches.robocasa", fake_pkg)
    monkeypatch.setattr(rua_adapter, "task_success", lambda env: False)

    class MobileBaseJointVelocityController:
        pass

    class LegacyMobileBaseJointVelocityController:
        pass

    for ctrl_cls, expect_swap in (
        (MobileBaseJointVelocityController, True),
        (LegacyMobileBaseJointVelocityController, False),
    ):
        seen = []

        class _FakeEnv:
            robots = [types.SimpleNamespace(composite_controller=types.SimpleNamespace(part_controllers={"base": ctrl_cls()}))]

            def step(self, act):
                seen.append(np.asarray(act, dtype=np.float64).copy())

        monkeypatch.setattr(rua_adapter, "create_eval_env", lambda task, seed, image_size=512: _FakeEnv())
        srv = rua_adapter.make_server("PnPCounterToCab", 100, "native", None, {}, None)
        srv.open("PnPCounterToCab", 100, 512, "B")
        raw = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -1.0, 0.35, -0.75, 0.2, 0.0, 1.0], dtype=np.float64)
        orig = raw.copy()
        assert srv.sim.step(raw) is True
        np.testing.assert_allclose(raw, orig)
        expected = orig.copy()
        if expect_swap:
            expected[7:9] = expected[[8, 7]]
        np.testing.assert_allclose(seen[0], expected)
