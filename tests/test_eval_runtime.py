from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import torch

from caf_vla import eval_parallel as ev


def test_rc_first_render_is_on_the_reset_scene(monkeypatch):
    calls = []

    class Scene:
        def __init__(self, offscreen):
            self.has_offscreen_renderer = offscreen
            self.created = int(offscreen)

        def reset(self):
            self.created += int(self.has_offscreen_renderer)
            return self.created

    def make(task, seed, **kwargs):
        calls.append((task, seed, kwargs))
        return Scene(kwargs["offscreen"])

    monkeypatch.setattr(ev, "create_eval_env", make)
    monkeypatch.setattr(ev, "local_observation", lambda obs, env: obs)
    for purpose in ("evaluation", "calibration"):
        env = ev._make_eval_env_from_manifest({}, "OpenDrawer", seed=42, purpose=purpose, defer_offscreen=True)
        assert calls[-1] == ("OpenDrawer", 42, dict(image_size=256, offscreen=False, purpose=purpose))
        assert env.env.created == 0
        assert env.reset() == 1
        no_gl = ev._make_eval_env_from_manifest({}, "OpenDrawer", purpose=purpose, defer_offscreen=True, offscreen=False)
        assert no_gl.reset() == 0
        standard = ev._make_eval_env_from_manifest({}, "OpenDrawer", purpose=purpose)
        assert standard.env.created == 1


def test_long_eval_survives_and_worker_failure_remains_visible(monkeypatch):
    env = "CAF_EVAL_WORKER_TIMEOUT_SEC"
    monkeypatch.delenv(env, raising=False)
    now = [0]
    monkeypatch.setattr(ev, "time", SimpleNamespace(monotonic=lambda: now[0],
                        sleep=lambda _: now.__setitem__(0, now[0] + 20000)))
    procs = [(0, "2", Mock(poll=Mock(side_effect=[None, None, 0]))),
             (1, "3", Mock(poll=Mock(return_value=0)))]
    assert ev._wait_for_eval_workers(procs, ev._eval_worker_timeout()) == []
    assert now[0] > 14400
    monkeypatch.setenv(env, "0")
    assert ev._eval_worker_timeout() is None
    failed = [(0, "2", Mock(poll=Mock(return_value=7))), (1, "3", Mock(poll=Mock(return_value=None)))]
    assert ev._wait_for_eval_workers(failed, None) == [(0, "2", 7)]
    monkeypatch.setenv(env, "14400")
    assert ev._wait_for_eval_workers(failed[1:], ev._eval_worker_timeout()) == [(1, "3", "timeout")]
    for val in ("-1", "nan", "inf", "oops"):
        monkeypatch.setenv(env, val)
        with pytest.raises(ValueError):
            ev._eval_worker_timeout()


def test_rc_rollout_caches_only_current_chunk_and_four_causal_steps(monkeypatch):
    actions = []
    states = []
    observed = []
    planned = []
    rng = np.random.default_rng(671)
    chunks = [rng.uniform(-2, 2, (16, 12)).astype(np.float32) for _ in range(3)]
    chunks[0][0, 11] = 0
    norm = SimpleNamespace(normalize=lambda x: x, unnormalize=lambda x: x)
    original = ev.build_causal_dm_history

    def history(dm, t, hist_len):
        assert len(dm) == t <= 4
        observed.append(dm.copy())
        return original(dm, t, hist_len)

    monkeypatch.setattr(ev, "build_causal_dm_history", history)

    def obs():
        pos = np.array([0.001 * len(actions)**2, 0, 0])
        states.append(pos.copy())
        return dict(robot0_eef_pos=pos, robot0_eef_quat=np.array([0, 0, 0, 1]), robot0_gripper_qpos=np.zeros(2))

    def step(a):
        actions.append(a.copy())
        return obs(), 0, False, {}

    env = SimpleNamespace(sim=SimpleNamespace(forward=lambda: None, render=lambda **kw: np.zeros((256, 256, 3), np.uint8)),
                          get_ep_meta=lambda: {"lang": "open drawer"}, reset=obs, step=step, _check_success=lambda: False)

    class Slow(torch.nn.Module):
        def extract_slow_anchor_bundle(self, inputs, **kwargs):
            planned.append(kwargs["rng_seed"])
            return dict(pred_norm_chunks=torch.from_numpy(chunks[len(planned)-1])[None, None],
                        c_text=torch.zeros(1, 2560), c_vis=torch.zeros(1, 2560))

    class Fast(torch.nn.Module):
        cfg = SimpleNamespace(cond_in_dim=39, use_gripper_head=False)
        mode = "proprio_only"

        def forward(self, **kw):
            assert kw["step_h"].tolist() == [len(actions) % 8]
            assert kw["obs_step_h"].tolist() == [len(actions) % 8]
            return {"r_mix_std": torch.zeros(1, 6)}

        def compose_command(self, nominal, output, scale, clip_bounds):
            return nominal

    ev.run_single_episode_lockstep(
        env, "OpenDrawer", 800000, 19, ev.EvalPolicySpec("cmd_fresh", rc_action_mode="12d"),
        Slow(), norm, norm, norm, norm, fast_model=Fast(), residual_scale=SimpleNamespace(sigma=np.ones(6)),
        robot_name="PandaOmron", robot_names=("PandaOmron",), device="cpu",
    )
    assert len(planned) == 3 and len(observed) == len(actions) == 19
    for i, (a, dm) in enumerate(zip(actions, observed)):
        plan = chunks[i // 8][i % 8]
        np.testing.assert_array_equal(a[7:], np.clip(plan[7:], -1, 1))
        np.testing.assert_array_equal(dm[:, :3], np.diff(states[max(0, i-4):i+1], axis=0).astype(np.float32))
