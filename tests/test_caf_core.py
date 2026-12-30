from __future__ import annotations
import ast
import hashlib
import importlib.util
import os
import sys
import json
from pathlib import Path
import h5py
import numpy as np
import pytest
import torch
from caf_vla.fast_compensator import FastCompensator, FastCompensatorConfig, compute_stage2_fast_loss
from caf_vla.geometry import compute_left_action_delta_m, quat_xyzw_to_mat_np
from types import SimpleNamespace
from caf_vla import cache_builder as cache
from caf_vla import train_stage2_fast as train
from caf_vla.fast_compensator import DeepStackWristExtractor
from caf_vla.precision import enforce_strict_fp32_no_tf32, peak10_milestones
import itertools
from caf_vla import build_pack, data_pack, robocasa_adapter, starvla_slow, train_stage1_slow
from caf_vla.geometry import compute_split_sha256, fit_b1_clean, transform_world_eef_to_base_local
from caf_vla.starvla_slow import left_pad_tokens, make_language_tokenizer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def deterministic_models():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


def _make_inputs(B: int = 4, H: int = 16, num_vis: int = 16, vis_dim: int = 64, vlm_dim: int = 128):
    torch.manual_seed(0)
    vis_a = torch.randn(B, num_vis, vis_dim)
    vis_t = vis_a + 0.1 * torch.randn(B, num_vis, vis_dim)
    ct = torch.randn(B, vlm_dim)
    cv = torch.randn(B, vlm_dim)
    cond = torch.randn(B, 39)
    sh = torch.tensor([0, 2, 5, 7][:B], dtype=torch.long)
    pchunk = torch.randn(B, H, 7)
    return (vis_t, vis_a, ct, cv, cond, sh, pchunk)


def test_python310_and_311_syntax_compatibility():
    for py_file in sorted(f for sub in ("caf_vla", "scripts", "tests") for f in (ROOT / sub).rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        src = py_file.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_file), feature_version=(3, 10))
        ast.parse(src, filename=str(py_file), feature_version=(3, 11))


def test_motion_shortfall_causal_zero_leakage():
    cfg = FastCompensatorConfig(
        tier="S+",
        mode="dual_gated_e2e",
        use_wrist_vis=True,
        vlm_dim=128,
        vis_dim=64,
        num_vis_tokens=16,
        cond_in_dim=39,
        ctx_direct_proj=True,
        use_plan_kv=False,
        visual_readout_mode="regime_split_gated",
        free_bound_std=(0.2,) * 6,
        cross_attn_drop=0.0,
        use_motion_shortfall=True,
        shortfall_mode="motion_delta",
        p_proprio_drop=0.0,
    )
    m = FastCompensator(cfg).eval()
    with torch.no_grad():
        m.head_r1.weight.normal_(0, 0.1)
    vis_t, vis_a, ct, cv, cond, sh, pchunk = _make_inputs()
    pchunk2 = pchunk.clone()
    pchunk2[:, :, :6] = pchunk2[:, :, :6] + 10.0
    obs_stale = torch.zeros_like(sh)
    out_s1 = m(vis_t, ct, cv, cond, sh, plan_chunk_norm=pchunk, vis_anchor_tokens=vis_a, obs_step_h=obs_stale)
    out_s2 = m(
        vis_t, ct, cv, cond, sh, plan_chunk_norm=pchunk2, vis_anchor_tokens=vis_a, obs_step_h=obs_stale
    )
    assert torch.allclose(out_s1["r1_std"], out_s2["r1_std"], atol=1e-06)
    out_f1 = m(vis_t, ct, cv, cond, sh, plan_chunk_norm=pchunk, vis_anchor_tokens=vis_a, obs_step_h=sh)
    out_f2 = m(vis_t, ct, cv, cond, sh, plan_chunk_norm=pchunk2, vis_anchor_tokens=vis_a, obs_step_h=sh)
    assert torch.allclose(out_f1["r1_std"][0], out_f2["r1_std"][0], atol=1e-06)
    assert float((out_f1["r1_std"][1:] - out_f2["r1_std"][1:]).abs().max()) > 0.001
    pchunk3 = pchunk.clone()
    pchunk3[:, 5, :6] += 5.0
    obs_d = torch.tensor([0, 2, 2, 2], dtype=torch.long)
    out_d1 = m(vis_t, ct, cv, cond, sh, plan_chunk_norm=pchunk, vis_anchor_tokens=vis_a, obs_step_h=obs_d)
    out_d2 = m(vis_t, ct, cv, cond, sh, plan_chunk_norm=pchunk3, vis_anchor_tokens=vis_a, obs_step_h=obs_d)
    assert torch.allclose(out_d1["r1_std"], out_d2["r1_std"], atol=1e-06)


def test_four_layer_r0_live_visual_isolation_and_step0_zero():
    cfg = FastCompensatorConfig(
        tier="M-4L",
        mode="dual_gated_e2e",
        use_wrist_vis=True,
        vlm_dim=128,
        vis_dim=64,
        num_vis_tokens=16,
        cond_in_dim=39,
        ctx_direct_proj=True,
        use_plan_kv=True,
        plan_kv_mode="bounded_local_delta",
        visual_readout_mode="regime_split_gated",
        free_bound_std=(0.2,) * 6,
        cross_attn_drop=0.0,
        use_motion_shortfall=True,
    )
    m = FastCompensator(cfg).eval()
    vis_t, vis_a, ct, cv, cond, sh, pchunk = _make_inputs()
    out0 = m(vis_t, ct, cv, cond, sh, plan_chunk_norm=pchunk, vis_anchor_tokens=vis_a, obs_step_h=sh)
    assert float(out0["r_mix_std"].abs().max()) == 0.0
    with torch.no_grad():
        m.head_r0.weight.normal_(0, 0.1)
        m.head_r1.weight.normal_(0, 0.1)
    vis_req = vis_t.clone().requires_grad_(True)
    out = m(vis_req, ct, cv, cond, sh, plan_chunk_norm=pchunk, vis_anchor_tokens=vis_a, obs_step_h=sh)
    out["r0_std"].sum().backward()
    assert float(vis_req.grad.abs().max()) == 0.0
    with pytest.raises(ValueError, match="Causal violation"):
        m(
            vis_t,
            ct,
            cv,
            cond,
            torch.zeros_like(sh),
            plan_chunk_norm=pchunk,
            vis_anchor_tokens=vis_a,
            obs_step_h=torch.ones_like(sh),
        )
    losses = compute_stage2_fast_loss(
        out,
        torch.randn(4, 6),
        torch.tensor([0.05, 0.2, 0.8, 0.95]),
        torch.ones(4),
        mode="dual_gated_e2e",
        lambda_q=0.05,
    )
    assert all((torch.isfinite(v) for v in losses.values()))


def test_swap_b1_nominal_identity_and_left_se3():
    pos = np.array([[0.0, 0.0, 0.0], [0.01, -0.02, 0.03]], dtype=np.float32)
    quat = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    dm = compute_left_action_delta_m(pos, quat)
    np.testing.assert_allclose(dm[0, :3], [0.01, -0.02, 0.03], atol=1e-06)
    np.testing.assert_allclose(dm[0, 3:], [0.0, 0.0, 0.0], atol=1e-06)
    assert quat_xyzw_to_mat_np(quat[0]).shape == (3, 3)


def test_precision_lock_is_idempotent():
    for _ in range(2):
        enforce_strict_fp32_no_tf32()
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
        assert not torch.backends.cudnn.benchmark
        assert torch.get_float32_matmul_precision() == "highest"


@pytest.mark.parametrize("mode", ["dual_gated_e2e", "linear_same_input"])
def test_zero_vlm_context_removes_both_inputs_without_removing_visual_signal(mode):
    vis, _, ct, cv, cond, h, _ = _make_inputs()
    cfg = FastCompensatorConfig(
        tier="S+", mode=mode, vlm_dim=128, vis_dim=64, num_vis_tokens=16, zero_vlm_ctx=True
    )
    model = FastCompensator(cfg).eval()
    with torch.no_grad():
        head = model.linear_head if mode == "linear_same_input" else model.head_r1
        head.weight.normal_(std=0.1)

        def residual(v, t, c):
            return model(v, t, c, cond, h)["r_mix_std"]

        ref = residual(vis, ct, cv)
        assert ref.abs().max() > 0
        assert torch.equal(ref, residual(vis, torch.randn_like(ct), cv))
        assert torch.equal(ref, residual(vis, ct, torch.randn_like(cv)))
        assert not torch.equal(ref, residual(torch.randn_like(vis), ct, cv))
        cfg.zero_vlm_ctx = False
        assert not torch.equal(ref, residual(vis, ct, cv))


def _paired_model(**kwargs):
    cfg = FastCompensatorConfig(
        tier="M-4L",
        mode="dual_gated_e2e",
        vlm_dim=128,
        vis_dim=64,
        num_vis_tokens=16,
        ctx_direct_proj=True,
        visual_readout_mode="regime_split_gated",
        use_plan_kv=True,
        plan_kv_mode="bounded_local_delta",
        cross_attn_drop=0,
        attn_drop=0,
        ffn_drop=0,
        **kwargs,
    )
    model = FastCompensator(cfg).eval()
    with torch.no_grad():
        model.head_r0.weight.normal_(std=0.1)
        model.head_r1.weight.normal_(std=0.1)
    return model


def test_soft_rms_sigmoid_control_zero_preserving_and_trainable():
    model = _paired_model(
        soft_rms_delta_ca=True,
        soft_rms_eps=0.10,
        dynamic_alpha_sigmoid=True,
        paired_gain_init=0.35,
        paired_gain_lr_mult=5,
        dynamic_alpha_rank=8,
    )
    groups = model.param_groups_decoupled_wd(lr=3e-4)
    assert groups[-1]["lr"] == pytest.approx(0.0015)
    assert {id(x) for x in groups[-1]["params"]} == {id(b.paired_gain_bias) for b in model.blocks}
    for b in model.blocks:
        assert b.paired_gain_down.out_features == 8
        assert b.paired_gain_up.weight.count_nonzero() == 0
        assert torch.allclose(torch.sigmoid(b.paired_gain_bias), torch.full_like(b.paired_gain_bias, 0.35))
    live, anchor, ct, cv, cond, h, plan = _make_inputs()

    def predict(v, gain=None):
        return model(v, ct, cv, cond, h, plan, anchor, override_paired_gain=gain)["r1_std"]

    assert torch.equal(predict(anchor), predict(anchor, 0.0))
    result = predict(live)
    assert not torch.equal(result, predict(live, 0.0))
    result.sum().backward()
    assert all(b.paired_gain_up.weight.grad.abs().sum() > 0 for b in model.blocks)
    with torch.no_grad():
        for b in model.blocks:
            b.soft_rms_delta_ca = False
        assert not torch.allclose(result, predict(live))


def test_residual_mlp_final_adaln_roles_and_local_plan():
    model = _paired_model(
        use_cond_resmlp=True,
        use_final_adaln=True,
        d_cond=256,
        role_attn_mask=True,
        num_r1_queries=2,
        use_gripper_head=True,
    )
    assert model.out_adaln.weight.count_nonzero() == 0
    assert len(model.cond_mlp) == 3
    groups = model.param_groups_decoupled_wd(lr=3e-4)
    assert id(model.out_adaln.weight) in {id(p) for p in groups[0]["params"]}
    expected = torch.tensor(
        [[0, 1, 1, 1, 1], [1, 0, 1, 1, 1], [0, 1, 0, 0, 1], [0, 1, 0, 0, 1], [0, 1, 1, 1, 0]],
        dtype=torch.bool,
    )
    assert torch.equal(model.role_sa_mask, expected)
    with torch.no_grad():
        model.out_adaln.weight.normal_(std=0.01)
    live, anchor, ct, cv, cond, h, plan = _make_inputs()
    live.requires_grad_()
    out = model(live, ct, cv, cond, h, plan, anchor)
    out["r0_std"].sum().backward()
    assert live.grad.abs().max() == 0
    assert model.out_adaln.weight.grad.abs().sum() > 0
    altered = plan.clone()
    altered[:, 15] += 4
    assert torch.equal(out["r_mix_std"], model(live, ct, cv, cond, h, altered, anchor)["r_mix_std"])
    altered[torch.arange(4), h + 1] -= 3
    assert not torch.equal(out["r_mix_std"], model(live, ct, cv, cond, h, altered, anchor)["r_mix_std"])


@pytest.mark.parametrize("views", [2, 3])
def test_gpu_patchify_256_all_pixels_bf16_parity_and_sample_order(views):
    processor = SimpleNamespace(
        patch_embed=SimpleNamespace(patch_size=16, temporal_patch_size=2),
        deepstack_visual_indexes=[0],
        spatial_merge_size=2,
        blocks=[torch.nn.Identity()],
        config=SimpleNamespace(out_hidden_size=32),
    )
    mean = std = (0.5, 0.5, 0.5)
    tap = DeepStackWristExtractor(processor, image_mean=mean, image_std=std, manage_freeze=False)
    tap.bfloat16()
    assert tap.img_mean.dtype == tap.img_std.dtype == torch.float32
    img = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None], (256, 256, 3)).copy()
    rgb = np.stack([np.roll(img, i, axis=1) for i in range(2 * views)])
    pixels, grid = tap.gpu_patchify_256(torch.from_numpy(rgb.reshape(2, views, 256, 256, 3)))
    assert pixels.dtype == torch.float32 and grid.tolist() == [[1, 16, 16]] * (2 * views)
    recovered = (
        pixels.reshape(2 * views, 8, 8, 2, 2, 3, 2, 16, 16)
        .permute(0, 1, 3, 7, 2, 4, 8, 5, 6)
        .reshape(2 * views, 256, 256, 3, 2)
    )
    expected = (rgb.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
    ref = torch.from_numpy(expected)
    assert torch.equal(recovered[..., 0], recovered[..., 1])
    assert torch.equal(recovered[..., 0], ref)
    diffs = recovered[0, 0, :, 0, 0].bfloat16().view(torch.uint16) != ref[0, 0, :, 0].bfloat16().view(
        torch.uint16
    )
    assert int(diffs.sum()) == 0
    assert int(recovered[0, 0, 127, 0, 0].bfloat16().view(torch.uint16)) == 0xBB81
    if importlib.util.find_spec("transformers") is not None:
        from transformers import Qwen2VLImageProcessorFast

        processor = Qwen2VLImageProcessorFast(
            patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=list(mean), image_std=list(std)
        )
        actual = processor(images=list(rgb), do_resize=False, return_tensors="pt")
        assert torch.equal(actual["image_grid_thw"], grid)
        assert torch.equal(actual["pixel_values"].bfloat16().view(torch.uint16), pixels.bfloat16().view(torch.uint16))
    with pytest.raises(TypeError):
        tap.gpu_patchify_256(torch.from_numpy(rgb).float())


def _identity():
    return dict(
        step=6000,
        scheduler_total_steps=6000,
        load_vlact_pretrained_ditb=False,
        action_hidden_dim=1024,
        state_dim=11,
        vision_train_mode="full",
        unfreeze_vit_last_n=0,
        checkpoint_format="raw_bf16",
        use_csdw_weights=False,
        smoke_run=False,
        ema_applied=False,
        allow_tf32=False,
        seed=43,
        target_type="motion",
        manifest_sha256="a" * 64,
        normalizer_sha256="b" * 64,
        num_inference_timesteps=4,
        fold_tag="full",
    )


def _validate_slow(payload):
    return cache.validate_slow_checkpoint(
        payload,
        expected_seed=43,
        expected_target_type="motion",
        expected_manifest_sha256="a" * 64,
        expected_normalizer_sha256="b" * 64,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 42),
        ("use_csdw_weights", True),
        ("smoke_run", 0),
        ("manifest_sha256", "c" * 64),
        ("normalizer_sha256", "d" * 64),
        ("allow_tf32", True),
        ("allow_tf32", 0),
        ("ema_applied", True),
        ("checkpoint_format", "ema"),
        ("step", 5999),
        ("load_vlact_pretrained_ditb", True),
        ("action_hidden_dim", 768),
        ("state_dim", 17),
        ("vision_train_mode", "last"),
        ("unfreeze_vit_last_n", 1),
        ("scheduler_total_steps", 6100),
        ("target_type", "cmd"),
        ("num_inference_timesteps", 8),
        ("fold_tag", "subset"),
        ("model_state_dict", {"w": torch.zeros(1)}),
    ],
)
def test_raw_bf16_identity_is_mandatory(field, value):
    payload = {**_identity(), "model_state_dict": {"w": torch.zeros(1, dtype=torch.bfloat16)}}
    assert _validate_slow(payload)["seed"] == 43
    with pytest.raises(RuntimeError):
        _validate_slow({**payload, field: value})
    del payload[field]
    with pytest.raises(RuntimeError):
        _validate_slow(payload)


@pytest.mark.parametrize("steps", [6000, 9133, 10000, 30000, 200000])
def test_proportional_checkpoints_and_epoch_budget(steps):
    points = peak10_milestones(steps)
    assert points == tuple(round((0.60 + 0.40 * j / 9) * steps) for j in range(10))
    assert len(set(points)) == 10 and points[-1] == steps
    assert train.stage2_schedule(166, 25, 6000, 10000) == (37, 6142)
    assert train.stage2_schedule(1300, 25, 30000, 30000) == (25, 30000)
    with pytest.raises(ValueError):
        train.stage2_schedule(1300, 25, 30000, 10000)


def test_ema_soup_does_not_mix_buffers():
    states = [
        dict(
            w=torch.tensor([i * 1.0]),
            mask=torch.tensor([i % 2], dtype=torch.bool),
            b=torch.tensor([i * 10.0]),
        )
        for i in (1, 2, 3)
    ]
    soup = train._ema_soup(states, {"mask", "b"})
    assert soup["w"].item() == 2
    assert soup["b"].item() == 30 and soup["mask"].item()


class _WristProbe:
    deepstack_idx = 0
    visual_tap = "pre_merger"
    token_layout = "row_major"
    num_tokens_256 = 2
    out_dim = 4

    def compute_prefix_weights_sha256(self):
        return "f" * 64

    def __call__(self, wrist):
        return wrist[:, :1, :1, 0].float().expand(-1, 2, 4)


class _SlowProbe:
    expected_state_dim = 11

    def __init__(self, identity):
        self.checkpoint_identity = identity
        self.deepstack = _WristProbe()
        self.langs = []
        self.base = SimpleNamespace(
            qwen_vl_interface=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(hidden_size=8))),
            action_model=torch.nn.Linear(1, 1, dtype=torch.bfloat16),
        )
        self.base.action_model.num_inference_timesteps = 4

    def eval(self):
        return self

    def extract_slow_anchor_bundle(self, examples, num_rollouts_k, rollout_seeds):
        self.langs.extend(item["lang"] for item in examples)
        assert all(item["image"].shape == (3, 256, 256, 3) for item in examples)
        assert all(len(row) == num_rollouts_k for row in rollout_seeds)
        x = torch.stack(
            [
                torch.stack(
                    [torch.randn((16, 12), generator=torch.Generator().manual_seed(seed)) for seed in row]
                )
                for row in rollout_seeds
            ]
        )
        return {"pred_norm_chunks": x, "c_text": x[:, 0, 0, :8], "c_vis": x[:, 0, 1, :8]}


def _synthetic_pack(root, with_holdout=False):
    from caf_vla.geometry import (
        NominalMapB1,
        UnclippedQuantileNormalizer,
        compute_split_sha256,
        compute_normalizer_sha256,
    )

    n = 8 if with_holdout else 4
    manifest = dict(
        fit_episode_lengths=[n + 1, n + 1],
        holdout_episode_lengths=[n + 1] if with_holdout else [],
        holdout_episode_keys=["c"] if with_holdout else [],
        holdout_episode_tasks=["task"] if with_holdout else [],
        holdout_episode_langs=["seal"] if with_holdout else [],
        num_views=3,
        action_dim=12,
        fit_episode_keys=["a", "b"],
        fit_episode_tasks=["task"] * 2,
        tasks=["task"],
        robot_by_task={"task": "PandaOmron"},
        fit_episode_langs=["lift", "place"],
    )
    manifest["manifest_sha256"] = compute_split_sha256(manifest)
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def norm(n):
        return UnclippedQuantileNormalizer(-np.ones(n), np.ones(n)).to_dict()

    stats = dict(
        schema_version=63,
        state_dim=11,
        include_robot_id=False,
        robot_names=["PandaOmron"],
        manifest_sha256=manifest["manifest_sha256"],
        u6_norm=norm(6),
        dm6_norm=norm(6),
        grip_norm_by_robot={"PandaOmron": norm(2)},
        eef_pos_norm=norm(3),
        b1=NominalMapB1(np.eye(6), np.zeros(6), manifest["manifest_sha256"]).to_dict(),
        b1_diagnostics={"PandaOmron": {"b1_arm_active_only": True, "arm_active_frac": 1.0}},
    )
    stats["normalizer_sha256"] = compute_normalizer_sha256(stats)
    (root / "fit_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    n_episodes = 3 if with_holdout else 2
    np.save(root / "episode_offsets.npy", np.arange(n_episodes + 1) * n)
    rgb = np.zeros((n_episodes * n, 3, 256, 256, 3), np.uint8)
    rgb[:, -1] = np.arange(len(rgb), dtype=np.uint8)[:, None, None, None]
    np.save(root / "rgb.npy", rgb)
    rng = np.random.default_rng(90)
    for split in ("fit", "holdout"):
        with h5py.File(root / f"{split}_256.hdf5", "w") as pack:
            for ep in manifest[f"{split}_episode_keys"]:
                group = pack.create_group("episodes/" + ep)
                group["state_11d"] = rng.normal(size=(n, 11)).astype(np.float32)
                group["actions_motion_7d"] = rng.normal(size=(n, 7)).astype(np.float32)
                group["actions_cmd_7d"] = rng.normal(size=(n, 7)).astype(np.float32)
                group["base_action"] = np.full((n, 5), -1.0, dtype=np.float32)
                group["z_star"] = np.tile(np.array([0.1, 0.05, 0.8, 0.7], np.float32), n // 4)
    return _SlowProbe(
        {
            **_identity(),
            "manifest_sha256": manifest["manifest_sha256"],
            "normalizer_sha256": stats["normalizer_sha256"],
        }
    )


@pytest.mark.parametrize("preload", [False, True])
def test_three_camera_cache_rollouts_and_training_to_final(preload, monkeypatch):
    import tempfile
    from caf_vla.data_pack import open_wrist_cache
    from caf_vla.ckpt_io import stage_ckpt_for_load

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        root = Path(tmp)
        slow = _synthetic_pack(root)
        wrist = root / "wrist.npy"
        fake_ckpt = root / "slow.pt"
        fake_ckpt.write_bytes(b"slow")
        ckpt_sha = cache.compute_file_sha256(fake_ckpt)
        cache.build_deepstack_wrist_cache(
            slow, root, wrist, batch_size=3, device="cpu", slow_ckpt_sha256=ckpt_sha
        )
        with open_wrist_cache(wrist) as features:
            mmap = features["deepstack_wrist"]
            assert isinstance(mmap, np.memmap) and not mmap.flags.writeable
            values = torch.from_numpy(mmap[:, 0, 0].copy()).view(torch.bfloat16).float()
            torch.testing.assert_close(values, torch.arange(8, dtype=torch.float32))
            del mmap
        chunks = []
        for bs in (1, 3):
            anchor = root / f"anchor_{bs}.h5"
            cache.build_anchor_cache_and_run_c1_audit(
                slow,
                root,
                "motion",
                anchor,
                root / "report.json",
                slow_ckpt_sha256=ckpt_sha,
                num_rollouts_k=4,
                batch_size=bs,
                run_c1_audit=False,
            )
            with h5py.File(anchor, "r") as f:
                assert f.attrs["complete"] and not f.attrs["c1_passed"]
                assert not f.attrs["c1_evaluated"] and not f.attrs["smoke_run"]
                assert not f.attrs["use_csdw_weights"]
                assert not f.attrs["has_holdout"] and f.attrs["c1_reason"] == "fit_only"
                chunks.append(f["pred_norm_chunks"][:])
        assert slow.langs == (["lift"] * 4 + ["place"] * 4) * 2
        assert chunks[0].shape == (8, 4, 16, 7)
        assert np.array_equal(*chunks)
        assert len(np.unique(chunks[0][:, :, 0, 0])) == 32
        out = root / "output"
        final = train.train_fast_compensator(
            root,
            anchor,
            wrist,
            out,
            tier="S+",
            mode="linear_same_input",
            allow_single_pass_c1_logged=True,
            vlm_dim=8,
            epochs=1,
            batch_size=2,
            min_steps=25,
            max_steps=25,
            save_peak10_milestones=True,
            save_swa_soup=True,
            zero_vlm_ctx=True,
            per_robot_scale=False,
            device="cpu",
            num_workers=0,
            preload_ram=preload,
        )

        def load(p):
            return torch.load(stage_ckpt_for_load(p), map_location="cpu", weights_only=False)

        assert final.name == "fast_final.pt"
        payload = load(final)
        assert payload["single_pass_allowed"] and not payload["single_pass_c1_logged"]
        assert not payload["c1_evaluated"] and not payload["c1_passed"]
        assert payload["smoke_run"] is False
        assert payload["num_views"] == 3 and payload["has_holdout"] is False
        assert payload["c1_reason"] == "fit_only"
        assert payload["cfg"]["zero_vlm_ctx"] and payload["train_cfg"]["zero_vlm_ctx"]
        assert payload["global_step"] == 25 and payload["epoch"] == 7 and payload["allow_tf32"] is False
        assert len(list(out.glob("*.pt"))) == 11
        assert load(out / "fast_soup.pt")["swa_soup_steps"] == [12, 18, 25]
        for j, step in enumerate(peak10_milestones(25)):
            snap = load(out / f"fast_peak_{j}.pt") if j < 9 else load(final)
            assert snap["global_step"] == step and snap["milestone_index"] == j
            assert ("model_state_dict" in snap) == (j == 9)
            assert all(v.dtype == torch.float32 for v in snap["ema_state_dict"].values())
        assert all(torch.equal(snap["ema_state_dict"][k], v) for k, v in payload["ema_state_dict"].items())
        from scripts import diag_parity, fit_qfixed

        provenance = diag_parity.compute_em_and_zstar_provenance(root, "fit_stats.json")
        assert provenance["manifest_sha256"] == slow.checkpoint_identity["manifest_sha256"]
        with pytest.raises(ValueError, match="evaluated"):
            diag_parity._read_c1(
                root / "report.json", "motion", provenance["manifest_sha256"],
                ckpt_sha, provenance["normalizer_sha256"],
            )
        monkeypatch.setattr(diag_parity, "load_slow_wrapper_from_ckpt", lambda **kw: slow)
        result = diag_parity.run_b64_vs_b1_parity(
            root,
            "model.yaml",
            fake_ckpt,
            final,
            anchor,
            wrist,
            "task",
            fit_stats_file="fit_stats.json",
            slow_seed=43,
            device="cpu",
        )
        assert (
            result["matched_batch_max_abs"] == result["plan_cache_max_abs"] == result["fast_du_post_max"] == 0
        )
        fixed_file = root / "fixed.json"
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "fit_qfixed",
                "--pack_dir",
                str(root),
                "--task",
                "task",
                "--anchor_h5",
                str(anchor),
                "--wrist_h5",
                str(wrist),
                "--fit_stats_file",
                "fit_stats.json",
                "--fast_ckpt",
                str(final),
                "--out_json",
                str(fixed_file),
            ],
        )
        fit_qfixed.main()
        assert json.loads(fixed_file.read_text(encoding="utf8"))["n_frames_fit"] == 8
        meta = json.loads(wrist.with_suffix(".json").read_text(encoding="utf-8"))
        wrist.with_suffix(".json").write_text(json.dumps({**meta, "seed": 44}), encoding="utf-8")
        with pytest.raises(RuntimeError, match="seed"):
            train.train_fast_compensator(
                root, anchor, wrist, out, batch_size=2, device="cpu", per_robot_scale=False
            )


def test_live_delta_drop_is_shared_across_decoder_layers():
    model = _paired_model(p_live_delta_drop=0.5).train()
    masks = []

    def capture(module, args, kwargs):
        masks.append(kwargs["live_delta_keep_gate"])

    handles = [block.register_forward_pre_hook(capture, with_kwargs=True) for block in model.blocks]
    live, anchor, ct, cv, cond, h, plan = _make_inputs()
    model(live, ct, cv, cond, h, plan, anchor)
    for handle in handles:
        handle.remove()
    assert len(masks) == 4 and all(mask is masks[0] for mask in masks)
    assert masks[0].shape == (4, 1, 1)
    assert set(masks[0].flatten().tolist()) <= {0.0, 1.0}


def _clean_series():
    rng = np.random.default_rng(42)
    episode_ids = np.repeat(np.arange(10), 130)
    dm = rng.normal(0, 0.015, (len(episode_ids), 6))
    commands = dm * 8.0 + rng.normal(0, 0.001, dm.shape)
    commands[::5] += rng.normal(0, 0.35, commands[::5].shape)
    commands[1::31, 0] = 0.96
    previous = np.roll(dm, 1, axis=0)
    previous[::130] = 0
    return dm, previous, commands, episode_ids


def test_clean_nominal_fit_uses_episodes_and_rejects_degeneracy():
    dm, previous, commands, ids = _clean_series()
    model, em, posterior, diag = fit_b1_clean(dm, previous, commands, ids, "train")
    nominal = (posterior < 0.20) & (np.abs(commands).max(axis=1) < 0.95)
    assert not em.degenerate and diag["n_nom"] == nominal.sum() >= 500
    assert diag["rank"] == 7 and diag["cond"] < 1000
    assert len(diag["folds"]) == 5
    assert sorted(i for x in diag["folds"] for i in x["held_episodes"]) == list(range(10))
    assert model.fit_split_sha256 == "train"
    np.testing.assert_allclose(model.A, 8 * np.eye(6), atol=0.025)
    zeros = np.zeros_like(dm)
    with pytest.raises(ValueError, match="Degenerate"):
        fit_b1_clean(zeros, zeros, zeros, ids)
    with pytest.raises(ValueError, match="nominal frames"):
        fit_b1_clean(dm[:400], previous[:400], commands[:400], np.arange(400) % 5)
    dm[:, -1] = dm[:, 0]
    commands[:, -1] = commands[:, 0]
    with pytest.raises(ValueError, match="rank"):
        fit_b1_clean(dm, previous, commands, ids)


def test_pose_conversion_identity_and_yaw():
    point = np.array([2.0, 2.0, 0.5])
    yaw = np.array([0.0, 0.0, 1.0, 1.0]) / np.sqrt(2)
    identity = np.array([0, 0, 0, 1])
    p, q = transform_world_eef_to_base_local(point, yaw, np.zeros(3), identity)
    np.testing.assert_array_equal(p, point)
    np.testing.assert_array_equal(q, yaw)
    p, q = transform_world_eef_to_base_local(point, yaw, [2, 1, 0], yaw)
    np.testing.assert_allclose(p, [1, 0, 0.5], atol=1e-14)
    np.testing.assert_allclose(q, identity, atol=1e-14)
    np.testing.assert_allclose([-p[1] + 2, p[0] + 1, p[2]], point)


def test_mask_language_and_robot_frame(tmp_path):
    with h5py.File(tmp_path / "raw.hdf5", "w") as handle:
        keys = [f"demo_{i}" for i in range(55)]
        data = handle.create_group("data")
        for key in keys:
            data.create_group(key).attrs["ep_meta"] = json.dumps({"lang": f"move {key}"})
        handle.create_dataset("mask/50_demos", data=np.array(keys[:50], dtype="S10"))
        handle.create_dataset("mask/valid", data=np.array(keys[50:], dtype="S10"))
        assert robocasa_adapter.human_demo_keys(handle) == keys[:50]
        assert robocasa_adapter.read_language(data["demo_8"]) == "move demo_8"
        handle["mask/50_demos"][0] = b"demo_51"
        assert "demo_51" in robocasa_adapter.human_demo_keys(handle)
        handle["mask/50_demos"][0] = b"demo_1"
        with pytest.raises(ValueError, match="unique"):
            robocasa_adapter.human_demo_keys(handle)
    assert len(robocasa_adapter.RC24_TASKS) == 24 and len(robocasa_adapter.RC10_TASKS) == 10
    assert robocasa_adapter.RC_CAMERAS[-1] == "robot0_eye_in_hand"
    model = SimpleNamespace(site_names=("robot0_right_center",), site_name2id=lambda name: 0)
    pose = SimpleNamespace(site_xpos=np.array([[1.0, 2.0, 3.0]]), site_xmat=np.eye(3).reshape(1, 9))
    env = SimpleNamespace(sim=SimpleNamespace(model=model, data=pose))
    local = robocasa_adapter.local_observation(
        dict(robot0_eef_pos=[2, 3, 4], robot0_eef_quat=[0, 0, 0, 1]), env
    )
    np.testing.assert_array_equal(local["robot0_eef_pos"], [1, 1, 1])


def test_full_pack_kinematics_and_official_scores(tmp_path, monkeypatch):
    from caf_vla import baselines

    dm, _, commands, episode_ids = _clean_series()
    keys = [f"Stack_D1__demo_{i}" for i in range(10)]
    manifest = dict(
        robot_names=["Panda"],
        robot_by_task={"Stack_D1": "Panda"},
        tasks=["Stack_D1"],
        action_dim=7,
        image_size=256,
        num_views=2,
        action_horizon=16,
        output_max=[0.05] * 3 + [0.5] * 3,
        fit_episode_keys=keys,
        fit_episode_lengths=[131] * 10,
        fit_episode_tasks=["Stack_D1"] * 10,
        fit_episode_langs=["stack"] * 10,
        holdout_episode_keys=[],
        holdout_episode_lengths=[],
        holdout_episode_tasks=[],
    )
    with h5py.File(tmp_path / "fit_256.hdf5", "w") as handle:
        for i, key in enumerate(keys):
            group = handle.create_group(f"episodes/{key}")
            rows = episode_ids == i
            group["actions_cmd_7d"] = np.column_stack((commands[rows], np.ones(130)))
            group["actions_motion_7d"] = np.column_stack((dm[rows], np.ones(130)))
            group["state_11d"] = np.zeros((130, 11))
            group["eef_pos"] = np.zeros((130, 3))
            group["eef_quat"] = np.tile([0, 0, 0, 1], (130, 1))
    with h5py.File(tmp_path / "holdout_256.hdf5", "w") as handle:
        handle.create_group("episodes")
    build_pack.bind_fit_trajectories(tmp_path, manifest)
    stats = build_pack.fit_pack_statistics(tmp_path, manifest)
    assert stats["b1"]["fit_split_sha256"] == manifest["manifest_sha256"]
    with h5py.File(tmp_path / "fit_256.hdf5", "r") as handle:
        for group in handle["episodes"].values():
            assert group["z_star"].shape == (130,) and not any("rgb" in name for name in group)
    original = baselines.compute_csdw_weights_for_episodes

    def score(episodes, **params):
        assert params["require_official"] is True

        def official(actions, states, ep, channels, **options):
            assert options == dict(gamma=0.37, fps=20.0, action_horizon=16, action_stride=1)
            np.testing.assert_array_equal(ep, episode_ids)
            return None, np.linspace(1, 1.37, len(ep), dtype=np.float32)

        return original(episodes, official_compute_weights_fn=official, **params)

    monkeypatch.setattr(baselines, "compute_csdw_weights_for_episodes", score)
    build_pack.score_pack(tmp_path)
    ds = data_pack.MimicGenStage1Dataset(tmp_path, use_csdw_weights=True)
    assert len(ds) == len(episode_ids)
    assert ds.csdw_weights[0] == 1 and ds.csdw_weights[-1] == pytest.approx(1.37)
    with monkeypatch.context() as fast:
        fast.setenv("CAF_LOCAL_FAST_TRAIN", "1")
        fast.setenv("CAF_FRESH_INPUTS", "1")
        fast.setattr(build_pack, "trajectory_sha256", lambda *a: pytest.fail("read fit trajectories twice"))
        fast.setattr(data_pack, "compute_split_sha256", lambda *a: pytest.fail("rehash prebuilt manifest"))
        from caf_vla import geometry
        fast.setattr(geometry, "compute_normalizer_sha256", lambda *a: pytest.fail("rehash normalizer"))
        prebuilt = data_pack.MimicGenStage1Dataset(tmp_path, use_csdw_weights=True)
        np.testing.assert_array_equal(prebuilt.csdw_weights, ds.csdw_weights)
        assert prebuilt.index_map == ds.index_map and prebuilt.normalizer_sha256 == ds.normalizer_sha256
    with monkeypatch.context() as fast:
        fast.setenv("CAF_LOCAL_FAST_TRAIN", "1")
        fast.setenv("CAF_FRESH_INPUTS", "0")
        fast.setenv("CAF_RESUME_INPUTS", "1")
        fast.setenv("CAF_RESUME_PREBUILT", "1")
        local_fit = tmp_path / "prepared" / "fit_256.hdf5"
        local_fit.parent.mkdir()
        local_fit.write_bytes((tmp_path / "fit_256.hdf5").read_bytes())
        fast.setattr(data_pack, "prepared_fast_input", lambda _: local_fit)
        resumed = data_pack.MimicGenStage1Dataset(tmp_path, use_csdw_weights=True)
        assert resumed.h5_path == str(local_fit) and resumed.index_map == ds.index_map
        np.testing.assert_array_equal(resumed.csdw_weights, ds.csdw_weights)
        with h5py.File(local_fit, "r+") as handle:
            handle["episodes"][keys[0]]["eef_pos"][0, 0] += 1
        with pytest.raises(ValueError, match="trajectory SHA"):
            data_pack.MimicGenStage1Dataset(tmp_path, use_csdw_weights=True)
    with pytest.raises(ValueError, match="SHA"):
        baselines.load_csdw_weights(
            tmp_path / "csdw_weights_gamma0p37.npz", "wrong", len(ds),
            trajectory_sha256=manifest["trajectory_sha256"],
        )
    with pytest.raises(ValueError, match="trajectory SHA"):
        baselines.load_csdw_weights(
            tmp_path / "csdw_weights_gamma0p37.npz", manifest["manifest_sha256"], len(ds),
            trajectory_sha256=hashlib.sha256(b"different").hexdigest(),
        )
    for field in ("eef_pos", "eef_quat", "actions_cmd_7d"):
        with h5py.File(tmp_path / "fit_256.hdf5", "r+") as handle:
            values = handle["episodes"][keys[0]][field]
            original_value = values[0, 0]
            values[0, 0] += 1
        with pytest.raises(ValueError, match="trajectory SHA"):
            build_pack.score_pack(tmp_path)
        with pytest.raises(ValueError, match="trajectory SHA"):
            data_pack.MimicGenStage1Dataset(tmp_path, use_csdw_weights=True)
        with h5py.File(tmp_path / "fit_256.hdf5", "r+") as handle:
            handle["episodes"][keys[0]][field][0, 0] = original_value
    assert build_pack.trajectory_sha256(tmp_path, manifest) == manifest["trajectory_sha256"]
    subset = dict(manifest, fit_episode_keys=keys[:1])
    build_pack.bind_fit_trajectories(tmp_path, subset)
    assert subset["trajectory_sha256"] != manifest["trajectory_sha256"]
    assert subset["manifest_sha256"] != manifest["manifest_sha256"]


@pytest.mark.parametrize("views", [2, 3])
def test_readonly_rgb_with_offsets_and_wrist_last(tmp_path, views):
    rgb = np.zeros((3, views, 256, 256, 3), dtype=np.uint8)
    rgb[:, -1] = 129
    np.save(tmp_path / "rgb.npy", rgb)
    np.save(tmp_path / "episode_offsets.npy", [0, 2, 3])
    manifest = dict(num_views=views, fit_episode_lengths=[3], holdout_episode_lengths=[2])
    mapped, boundaries = data_pack.load_rgb_frames(tmp_path, manifest)
    assert isinstance(mapped, np.memmap) and not mapped.flags.writeable
    assert mapped.dtype == np.uint8 and np.all(mapped[:, -1] == 129)
    np.testing.assert_array_equal(boundaries, [0, 2, 3])
    np.save(tmp_path / "episode_offsets.npy", [0, 1, 3])
    with pytest.raises(ValueError, match="offsets"):
        data_pack.load_rgb_frames(tmp_path, manifest)


def test_compact_mapped_wrist_cache(tmp_path):
    path = tmp_path / "wrist.npy"
    bits = torch.arange(30).reshape(2, 3, 5).bfloat16().view(torch.uint16).numpy()
    np.save(path, bits)
    path.with_suffix(".json").write_text(json.dumps(dict(complete=True)), encoding="utf-8")
    with data_pack.open_wrist_cache(path) as cache:
        frames = cache["deepstack_wrist"]
        assert isinstance(frames, np.memmap) and not frames.flags.writeable
        assert cache.attrs["complete"]
        actual = data_pack.decode_uint16_bf16_to_fp32_torch(frames[1].copy())
        torch.testing.assert_close(actual, torch.arange(15, 30).reshape(3, 5).float())


def test_language_cache_and_dynamic_padding():
    seen = []

    def encode(images, instructions):
        assert len(images[0]) == 3
        seen.extend(instructions)
        ids = torch.tensor([[1] * len(instructions[0])])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    tokenizer = make_language_tokenizer(SimpleNamespace(build_qwenvl_inputs=encode), 3)
    batch = left_pad_tokens([tokenizer(s) for s in ("a", "long", "a")], 9, "cpu")
    assert seen == ["a", "long"] and tokenizer.cache_info().maxsize == 4096
    assert batch["input_ids"][0].tolist() == [9, 9, 9, 1]
    assert batch["attention_mask"][0].tolist() == [0, 0, 0, 1]


def test_stage1_raw_export_and_resumed_sampling():
    raw = train_stage1_slow.extract_clean_base_state_dict(
        {
            "base.w": torch.ones(2),
            "base.n": torch.arange(5),
            "ignored": torch.zeros(2),
        }
    )
    assert set(raw) == {"w", "n"} and raw["w"].dtype == torch.bfloat16 and raw["n"].dtype == torch.long
    weights = torch.arange(1, 6).double()
    full = train_stage1_slow.ResumeSampler(weights, 42, 0)
    resumed = train_stage1_slow.ResumeSampler(weights, 42, 8189)
    assert list(itertools.islice(full, 8189, 8240)) == list(itertools.islice(resumed, 51))


def test_resume_completion_guard(tmp_path):
    with pytest.raises(RuntimeError, match="completion"):
        train_stage1_slow.discard_resume(tmp_path)
    (tmp_path / "TRAINING_COMPLETE.json").write_text("{}", encoding="utf-8")
    final = tmp_path / "final.pt"
    final.write_bytes(b"done")
    train_stage1_slow.discard_resume(tmp_path)
    assert final.read_bytes() == b"done"


def test_paired_replay_task_flag(monkeypatch):
    class MockEnv:
        def __init__(self):
            self.sim = SimpleNamespace(
                model=SimpleNamespace(joint_names=(), body_names=("mobilebase0_base",)),
                data=SimpleNamespace(get_body_xpos=lambda name: np.zeros(3), get_body_xmat=lambda name: np.eye(3)),
            )

        def step(self, cmd):
            self.task = bool(cmd[7] > 0)

        def _check_success(self):
            return {"task": self.task, "other": True}

        def close(self):
            pass

    class Group(dict):
        name = "demo_1"
        attrs = {"ep_meta": json.dumps({"lang": "place"})}

    monkeypatch.setattr(robocasa_adapter, "replay_env", lambda *args: MockEnv())
    monkeypatch.setattr(robocasa_adapter, "reset_episode", lambda *args: None)
    group = Group(actions=np.ones((3, 12), np.float32), states=np.zeros((3, 1)))
    row = robocasa_adapter.paired_replay(None, group, 42)
    assert row["12d"]["success"] is True and row["7d"]["success"] is False


def test_resume_single_slot_atomically_replaced(tmp_path, monkeypatch):

    class Accelerator:
        is_main_process = True

        def wait_for_everyone(self):
            pass

        def save_state(self, path):
            location = type(tmp_path)(path) / "state"
            location.mkdir()
            (location / "weights.pt").write_bytes(b"data")

    link = tmp_path / "resume_state"
    captured = []

    def publish(staging, output):
        assert output == link
        if captured:
            train_stage1_slow._retire_slot(captured[-1])
        captured.append(staging)

    monkeypatch.setattr(train_stage1_slow, "publish_resume", publish)
    for step in (2000, 4000):
        train_stage1_slow.save_resume(Accelerator(), tmp_path, {"successful_steps": step})
    assert not captured[0].exists() and captured[1].is_dir()
    receipt = json.loads((captured[1] / "resume_meta.json").read_text(encoding="utf-8"))
    assert receipt["successful_steps"] == 4000 and len(receipt["slot_files"]) == 1


def test_interrupted_resume_retirement_only_owned_slots(tmp_path):
    for name in (".resume-pending", ".resume-other"):
        slot = tmp_path / name
        slot.mkdir()
        (slot / "shard.pt").write_bytes(b"unpublished")
    (tmp_path / ".resume-pending" / ".caf_staging").write_text(".resume-pending", encoding="utf-8")
    train_stage1_slow.retire_interrupted_saves(tmp_path)
    assert not (tmp_path / ".resume-pending").exists()
    assert (tmp_path / ".resume-other" / "shard.pt").read_bytes() == b"unpublished"


def test_v27_resume_protection_and_discovery(tmp_path, monkeypatch):
    def _mk_slot(parent, name, *, with_meta=True, with_marker=True, complete_files=True, world_size=2):
        slot = parent / name
        slot.mkdir(parents=True, exist_ok=True)
        if with_marker:
            (slot / ".caf_staging").write_text(name, encoding="utf-8")
        files = []
        if complete_files:
            for rel in (
                "custom_checkpoint_0.pkl",
                "pytorch_model/mp_rank_00_model_states.pt",
                *[f"pytorch_model/bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt" for i in range(world_size)],
                *[f"random_states_{i}.pkl" for i in range(world_size)],
            ):
                p = slot / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x")
                files.append(rel)
        if with_meta:
            meta = {
                "successful_steps": 2000,
                "attempted_steps": 2000,
                "skipped_steps": 0,
                "world_size": world_size,
                "slot_files": files if complete_files else ["missing.pt"],
            }
            (slot / "resume_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return slot

    d_fresh = tmp_path / "fresh"
    d_fresh.mkdir()
    assert train_stage1_slow.discover_resume_state(d_fresh, resume_save_every_steps=2000) is None

    d_early = tmp_path / "early"
    d_early.mkdir()
    (d_early / "train_log.jsonl").write_text('{"step": 150}\n', encoding="utf-8")
    assert train_stage1_slow.discover_resume_state(d_early, resume_save_every_steps=2000) is None

    d_hist = tmp_path / "hist_missing"
    d_hist.mkdir()
    (d_hist / "train_log.jsonl").write_text('{"step": 3950}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="train_log.jsonl"):
        train_stage1_slow.discover_resume_state(d_hist, resume_save_every_steps=2000)

    d_miss = tmp_path / "missing_link"
    s_good = _mk_slot(d_miss, ".resume-good", with_meta=True, with_marker=True)
    train_stage1_slow.retire_interrupted_saves(d_miss)
    assert (s_good / "resume_meta.json").is_file()
    with pytest.raises(RuntimeError, match="recoverable or unknown"):
        train_stage1_slow.discover_resume_state(d_miss, resume_save_every_steps=2000)

    d_multi = tmp_path / "multi_cands"
    s_a = _mk_slot(d_multi, ".resume-a", with_meta=True, with_marker=True)
    s_b = _mk_slot(d_multi, ".resume-b", with_meta=True, with_marker=True)
    train_stage1_slow.retire_interrupted_saves(d_multi)
    assert (s_a / "resume_meta.json").is_file() and (s_b / "resume_meta.json").is_file()
    with pytest.raises(RuntimeError, match="recoverable or unknown"):
        train_stage1_slow.discover_resume_state(d_multi, resume_save_every_steps=2000)

    d_trunc = tmp_path / "truncated_meta"
    s_t = _mk_slot(d_trunc, ".resume-trunc", with_meta=True, with_marker=True, complete_files=False)
    train_stage1_slow.retire_interrupted_saves(d_trunc)
    assert (s_t / "resume_meta.json").is_file()
    with pytest.raises(RuntimeError, match="recoverable or unknown"):
        train_stage1_slow.discover_resume_state(d_trunc, resume_save_every_steps=2000)
    with pytest.raises(FileNotFoundError):
        train_stage1_slow._validate_resume_slot_files(
            s_t, json.loads((s_t / "resume_meta.json").read_text(encoding="utf-8")), expected_world_size=2
        )

    d_ok = tmp_path / "valid_slot"
    s_ok = _mk_slot(d_ok, ".resume-valid", with_meta=True, with_marker=True, complete_files=True, world_size=2)
    train_stage1_slow._validate_resume_slot_files(
        s_ok, json.loads((s_ok / "resume_meta.json").read_text(encoding="utf-8")), expected_world_size=2
    )
    with pytest.raises(RuntimeError, match="optim_states.pt|RNG"):
        train_stage1_slow._validate_resume_slot_files(
            s_ok, json.loads((s_ok / "resume_meta.json").read_text(encoding="utf-8")), expected_world_size=8
        )

    from contextlib import contextmanager
    import scripts.cluster as cluster_mod

    @contextmanager
    def _lost_fence():
        raise RuntimeError("lease lost")
        yield

    d_lease = tmp_path / "lease_lost"
    d_lease.mkdir()
    monkeypatch.setattr(cluster_mod, "job_fence", _lost_fence)
    with pytest.raises(RuntimeError, match="lease lost"):
        train_stage1_slow.save_resume(
            SimpleNamespace(is_main_process=True, wait_for_everyone=lambda: None, save_state=lambda p: None),
            d_lease,
            {"successful_steps": 2000},
        )
    assert list(d_lease.glob(".resume-*")) == []

@pytest.mark.parametrize("aged", [False, True])
def test_live_cache_pin_blocks_both_lru_passes(tmp_path, monkeypatch, aged):
    from caf_vla import ckpt_io

    folder = tmp_path / "cache"
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(folder))
    monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", str(8 / 1024**3))
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda p: SimpleNamespace(free=10 << 30))
    source = tmp_path / "weights.pt"
    source.write_bytes(b"12345678")
    result = ckpt_io.stage_ckpt_for_load(source, force=True)
    meta = folder / "meta"
    key = result.parent.name.rsplit("_", 1)[1]
    assert ckpt_io._has_live_pin(meta, key)
    assert list(result.parent.iterdir()) == [result]
    pin = meta / f"{key}.pid.{os.getpid()}"
    pin.unlink()
    assert ckpt_io.stage_ckpt_for_load(source, force=True) == result
    assert pin.is_file()
    if aged:
        os.utime(meta / f"{key}.last_used", (1, 1))
    with pytest.raises(ckpt_io.CkptStageError, match="cache space"):
        ckpt_io._evict_lru_if_needed(folder, 1, "other")
    assert result.read_bytes() == source.read_bytes()
    monkeypatch.setattr(ckpt_io, "_pid_is_alive", lambda pid, **identity: False)
    ckpt_io._evict_lru_if_needed(folder, 1, "other")
    assert not pin.exists() and not result.exists()
    with pytest.raises(ckpt_io.CkptStageError, match="cache cap"):
        ckpt_io._evict_lru_if_needed(folder, 9, "other")
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda p: SimpleNamespace(free=2 << 30))
    with pytest.raises(ckpt_io.CkptStageError, match="cache space"):
        ckpt_io._evict_lru_if_needed(folder, 1, "other")


def test_process_pins_reap_zombies_and_reused_pids_after_live_reader(tmp_path, monkeypatch):
    from caf_vla import ckpt_io

    proc, meta = tmp_path / "proc", tmp_path / "meta"
    monkeypatch.setattr(ckpt_io, "_PROC", proc)
    boot = proc / "sys/kernel/random/boot_id"
    boot.parent.mkdir(parents=True)
    boot.write_text("boot-a\n", encoding="ascii")

    def process(pid, state, ticks):
        stat = proc / str(pid) / "stat"
        stat.parent.mkdir(exist_ok=True)
        fields = [state, *(["0"] * 18), str(ticks), "999"]
        stat.write_text(f"{pid} (worker ) thread) " + " ".join(fields), encoding="ascii")

    current = os.getpid()
    process(current, "R", 513)
    ckpt_io._pin_entry_for_pid(meta, "entry")
    live = meta / f"entry.pid.{current}"
    assert json.loads(live.read_text()) == dict(pid=current, start_ticks=513, boot_id="boot-a")
    pins = [live]
    for offset, state in enumerate(("Z", "X", "x", "R", "S"), 1):
        pid = current + offset
        process(pid, state, 514 if state == "R" else 513)
        pin = meta / f"entry.pid.{pid}"
        pin.write_text(json.dumps(dict(pid=pid, start_ticks=513, boot_id="boot-b" if state == "S" else "boot-a")))
        pins.append(pin)
    real_glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda p, pattern: iter(pins) if p == meta else real_glob(p, pattern))
    assert ckpt_io._has_live_pin(meta, "entry")
    assert list(meta.iterdir()) == [live]
    process(current, "Z", 513)
    assert not ckpt_io._has_live_pin(meta, "entry")
    assert not live.exists()


def test_dynamic_cache_cap_credits_only_evictable_space(tmp_path, monkeypatch):
    from caf_vla import ckpt_io

    key = "a" * 20
    old = tmp_path / "entries" / f"weights_{key}"
    old.mkdir(parents=True)
    monkeypatch.delenv("CAF_LOCAL_CKPT_MAX_GB", raising=False)
    monkeypatch.setattr(ckpt_io, "_dir_size_bytes", lambda path: (50 << 30) if path == old and old.exists() else 0)
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda p: SimpleNamespace(free=(40 if old.exists() else 90) << 30))
    meta = tmp_path / "meta"
    ckpt_io._pin_entry_for_pid(meta, key)
    with pytest.raises(ckpt_io.CkptStageError, match="cache cap"):
        ckpt_io._evict_lru_if_needed(tmp_path, 30 << 30, "new")
    assert old.is_dir()
    (meta / f"{key}.pid.{os.getpid()}").unlink()
    with ckpt_io._key_lock(tmp_path / ".locks" / f"{key}.lock"):
        with pytest.raises(ckpt_io.CkptStageError, match="cache cap"):
            ckpt_io._evict_lru_if_needed(tmp_path, 30 << 30, "new")
    assert old.is_dir()
    ckpt_io._evict_lru_if_needed(tmp_path, 30 << 30, "new")
    assert not old.exists()


def test_lowered_cache_cap_on_hit_protects_requested_entry(tmp_path, monkeypatch):
    from caf_vla import ckpt_io

    folder = tmp_path / "cache"
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(folder))
    monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", "1")
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda p: SimpleNamespace(free=10 << 30))
    source, other = tmp_path / "model.pt", tmp_path / "other.pt"
    source.write_bytes(b"12345678")
    other.write_bytes(b"abcd")
    hit = ckpt_io.stage_ckpt_for_load(source, force=True)
    previous = ckpt_io.stage_ckpt_for_load(other, force=True)
    key = previous.parent.name.rsplit("_", 1)[1]
    (folder / "meta" / f"{key}.pid.{os.getpid()}").unlink()
    monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", str(8 / 1024**3))
    assert ckpt_io.stage_ckpt_for_load(source, force=True) == hit
    assert not previous.exists()
    monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", str(7 / 1024**3))
    with pytest.raises(ckpt_io.CkptStageError, match="cache cap"):
        ckpt_io.stage_ckpt_for_load(source, force=True)
    with pytest.raises(ckpt_io.CkptStageError, match="cache cap"):
        ckpt_io.stage_ckpt_for_load(hit)
    assert hit.read_bytes() == source.read_bytes()


def test_cache_hit_accounts_for_already_allocated_bytes(tmp_path, monkeypatch):
    from caf_vla import ckpt_io

    entry = tmp_path / "entries" / ("model_" + "a" * 20)
    entry.mkdir(parents=True)
    monkeypatch.delenv("CAF_LOCAL_CKPT_MAX_GB", raising=False)
    monkeypatch.setattr(ckpt_io, "_dir_size_bytes", lambda path: 30 << 30)
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 << 30))
    ckpt_io._evict_lru_if_needed(tmp_path, 0, "a" * 20)
    assert entry.is_dir()
    other = tmp_path / "entries" / ("second_" + "b" * 20)
    other.mkdir()
    ckpt_io._pin_entry_for_pid(tmp_path / "meta", "b" * 20)
    monkeypatch.setattr(ckpt_io, "_dir_size_bytes", lambda path: (10 if path == entry else 44) << 30)
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda path: SimpleNamespace(free=46 << 30))
    ckpt_io._evict_lru_if_needed(tmp_path, 0, "a" * 20)
    assert entry.is_dir() and other.is_dir()


def test_standalone_materialization_defers_scoring_and_selects_rc(tmp_path, monkeypatch, capsys):
    import inspect
    import shlex
    from scripts import materialize_packs

    requests = []
    assert inspect.signature(build_pack.build_pack).parameters["defer_csdw"].default is True
    monkeypatch.setattr(materialize_packs, "build_pack", lambda *a, **kw: requests.append((a, kw)))
    base = ["materialize", "--raw_dir", str(tmp_path), "--out_root", str(tmp_path / "with spaces")]
    monkeypatch.setattr(sys, "argv", base + ["--rc-task", "CloseDrawer"])
    materialize_packs.main()
    args, opts = requests.pop()
    assert args[2] == ["CloseDrawer"] and opts["kitchen"] and opts["defer_csdw"]
    assert shlex.split(capsys.readouterr().out.splitlines()[-1]) == [
        ".venv_train/bin/python", "-m", "scripts.materialize_packs", "--score_pack", str(args[1])
    ]
    monkeypatch.setattr(sys, "argv", base + ["--tasks", "Stack_D1", "--no-defer_csdw"])
    materialize_packs.main()
    assert not requests.pop()[1]["defer_csdw"]
    assert "--score_pack" not in capsys.readouterr().out


def test_smoke_layout_and_checkpoint_isolation():
    stage = train_stage1_slow
    stage.validate_global_batch(64, 64, False)
    stage.validate_global_batch(1, 64, True)
    stage.validate_kitchen_registry(["CloseDrawer"], True)
    stage.validate_kitchen_registry(robocasa_adapter.RC24_TASKS, False)
    with pytest.raises(ValueError, match="global_batch"):
        stage.validate_global_batch(1, 64, False)
    for tasks, smoke in [(["CloseDrawer"], False), (["Unknown"], True), (["CloseDrawer"] * 2, True)]:
        with pytest.raises(ValueError, match="registry"):
            stage.validate_kitchen_registry(tasks, smoke)
    params = dict(
        expected_seed=43, expected_target_type="cmd",
        expected_manifest_sha256="a" * 64, expected_normalizer_sha256="b" * 64,
    )
    payload = dict(_identity(), target_type="cmd", model_state_dict={"w": torch.ones(1, dtype=torch.bfloat16)})
    for weighted in (True, False):
        payload.update(use_csdw_weights=weighted)
        with pytest.raises(RuntimeError, match="use_csdw_weights"):
            cache.validate_slow_checkpoint(payload, **params, expected_use_csdw_weights=not weighted)
        identity = cache.validate_slow_checkpoint(payload, **params, expected_use_csdw_weights=weighted)
        assert identity["use_csdw_weights"] is weighted
    payload["smoke_run"] = True
    with pytest.raises(PermissionError, match="smoke"):
        cache.validate_slow_checkpoint(payload, **params, forbid_smoke=True)
    assert cache.validate_slow_checkpoint(payload, **params)["smoke_run"] is True


@pytest.mark.parametrize("views", [2, 3])
def test_stage1_rgb_collate_single_contiguous_batch(views):
    batch = [
        {"image": np.full((views, 256, 256, 3), i, np.uint8), "lang": str(i), "t0": i}
        for i in range(3)
    ]
    out = train_stage1_slow.collate_starvla_list(batch)
    rgb = out["rgb"]
    assert rgb.dtype == torch.uint8 and rgb.is_contiguous()
    assert rgb.shape == (3, views, 256, 256, 3)
    assert rgb[:, -1, 0, 0, 0].tolist() == [0, 1, 2]
    assert out["examples"] == [{"lang": str(i), "t0": i} for i in range(3)]
    batch[0]["image"] = batch[0]["image"].astype(np.float32)
    with pytest.raises(ValueError, match="RGB"):
        train_stage1_slow.collate_starvla_list(batch)


@pytest.mark.parametrize("weight_field", [None, "csdw_weight", "csdw_weight_chunk"])
def test_stage1_packed_batch_matches_legacy_forward(weight_field, monkeypatch):
    samples = []
    for item in range(2):
        example = {
            "image": np.full((3, 256, 256, 3), item, dtype=np.uint8),
            "lang": f"task {item}",
            "action": np.full((16, 12), item + 1, dtype=np.float64),
            "state": np.full(11, item + 2, dtype=np.float64),
            "action_valid_mask": np.arange(16) < item + 13,
        }
        if weight_field == "csdw_weight":
            example[weight_field] = item + 1.5
        elif weight_field == "csdw_weight_chunk":
            example[weight_field] = np.arange(16) + item + 1.5
        samples.append(example)

    captured = []

    def loss(**kwargs):
        captured.append(kwargs)
        return kwargs["actions"].sum()

    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

    def encode(images, instructions):
        assert list(instructions) == ["task 0", "task 1"]
        assert len(images) == 2
        return hidden, {"attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]])}

    model = SimpleNamespace(
        base=SimpleNamespace(
            config=SimpleNamespace(framework=SimpleNamespace(action_model={"repeated_diffusion_steps": 8})),
            action_model=object(),
        ),
        expected_action_horizon=16,
        expected_action_dim=12,
        expected_state_dim=11,
        _encode_vlm=encode,
    )
    monkeypatch.setattr(starvla_slow, "compute_shared_fm_loss", loss)
    packed = train_stage1_slow.collate_starvla_list(samples)
    assert all(example["action"] is original["action"] for example, original in zip(packed["examples"], samples))
    assert packed["actions"].dtype == packed["states"].dtype == packed["action_valid_mask"].dtype == torch.float32
    forward = starvla_slow.QwenGR00TCAFSlow.forward
    legacy_loss = forward(model, samples)["action_loss"]
    assert forward(model, {"rgb": packed["rgb"], "examples": packed["examples"]})["action_loss"] == legacy_loss
    monkeypatch.setattr(starvla_slow, "pack_slow_training_examples", lambda _: pytest.fail("Repacked pinned tensors"))
    assert forward(model, packed)["action_loss"] == legacy_loss
    for key, value in captured[0].items():
        if torch.is_tensor(value):
            assert torch.equal(captured[-1][key], value)
        else:
            assert captured[-1][key] is value


def test_stage1_gradient_checkpointing_auto_memory_boundary_and_overrides():
    resolve = train_stage1_slow.resolve_gradient_checkpointing
    threshold = 70 << 30
    rc = dict(world_size=8, per_dev_bs=8)
    mg = dict(world_size=2, per_dev_bs=16)
    assert not resolve("auto", True, [threshold] * 8, **rc)
    assert resolve("auto", True, [80 << 30] * 2, **mg)
    assert resolve("auto", True, [threshold], world_size=4, per_dev_bs=8)
    assert resolve("auto", True, [threshold], world_size=8, per_dev_bs=16)
    assert resolve("auto", True, [threshold + 1, threshold - 1], **rc)
    assert resolve("auto", True, [], **rc)
    assert not resolve("auto", False, [1], **mg)
    assert resolve("1", False, [threshold + 1], **rc)
    assert not resolve("0", True, [1], **mg)
    with pytest.raises(ValueError, match="CAF_GRAD_CKPT"):
        resolve("other", True, [threshold], **rc)


def test_wrist_writer_cleans_crash_and_dead_pid_only(tmp_path, monkeypatch):
    from scripts.cluster import claim

    out = tmp_path / "wrist.npy"
    dead = tmp_path / ".wrist.npy.9001.tmp"
    metadata = dead.with_suffix(".json")
    active = tmp_path / ".wrist.npy.9002.tmp"
    unrelated = tmp_path / ".another.npy.9001.tmp"
    monkeypatch.setattr(cache, "_pid_is_alive", lambda pid: pid == 9002)
    for path in (dead, metadata, active, unrelated):
        path.write_bytes(b"prior")
    with claim(tmp_path / ".wrist.npy.lock") as acquired:
        assert acquired
        with pytest.raises(RuntimeError, match="already active"):
            with cache._write_wrist(out, (2, 2), {}):
                pytest.fail("A second writer entered the same cache")
        assert dead.is_file()
    with pytest.raises(MemoryError):
        with cache._write_wrist(out, (2, 2), {}) as wrist:
            wrist[0] = 1
            raise MemoryError
    assert not dead.exists() and not metadata.exists() and not out.exists()
    assert not (tmp_path / f".wrist.npy.{os.getpid()}.tmp").exists()
    assert active.is_file() and unrelated.is_file()


def test_no_host_save_lock_and_durable_publish_order(tmp_path, monkeypatch):
    stage = train_stage1_slow
    events = []
    assert not hasattr(stage, "host_save_lock")
    assert not hasattr(stage, "_key_lock")
    src, dst = tmp_path / "weights.tmp", tmp_path / "weights.pt"
    src.write_bytes(b"new")
    dst.write_bytes(b"old")
    monkeypatch.setattr(stage.os, "fsync", lambda fd: events.append(("file", dst.read_bytes())))
    monkeypatch.setattr(stage, "_sync_dir", lambda path: events.append(("directory", path, dst.read_bytes())))
    stage.durable_replace(src, dst)
    assert events == [("file", b"old"), ("directory", tmp_path, b"new")]
    src.write_bytes(b"interrupted")

    def failure(fd):
        raise OSError("flush failed")

    monkeypatch.setattr(stage.os, "fsync", failure)
    with pytest.raises(OSError, match="flush failed"):
        stage.durable_replace(src, dst)
    assert dst.read_bytes() == b"new" and src.read_bytes() == b"interrupted"


def test_resume_slot_files_synced_before_retirement(tmp_path, monkeypatch):
    stage = train_stage1_slow
    slot = tmp_path / ".resume-new"
    slot.mkdir()
    (slot / "resume_meta.json").write_text(json.dumps({"slot_files": ["shard"]}), encoding="utf-8")
    (slot / "shard").write_bytes(b"weights")
    old, link = tmp_path / ".resume-old", tmp_path / "resume_state"
    events = []
    monkeypatch.setattr(stage, "_managed_resume_target", lambda p: old)
    monkeypatch.setattr(stage, "_sync_file", events.append)
    monkeypatch.setattr(stage, "_sync_dir", events.append)
    monkeypatch.setattr(Path, "symlink_to", lambda p, *a, **kw: p.write_bytes(b"link"))
    monkeypatch.setattr(stage, "_retire_slot", lambda p: events.append((p, link.read_bytes())))
    stage.publish_resume(slot, link)
    assert set(events[:2]) == {slot / "shard", slot / "resume_meta.json"}
    assert events[2:4] == [slot, tmp_path]
    assert events[-2:] == [tmp_path, (old, b"link")]


def test_resume_identity_binds_scheduler_clipping_and_weights():
    trainer = SimpleNamespace(lr_scheduler_type="cosine_with_min_lr", scheduler_specific_kwargs={"min_lr_rate": 0.1})
    weights = np.asarray([1.0, 1.37], dtype=np.float32)
    identity = train_stage1_slow.schedule_identity(trainer, 1, weights)
    assert identity["csdw_weights_sha256"] == hashlib.sha256(weights.tobytes()).hexdigest()
    assert train_stage1_slow.schedule_identity(trainer, 1, weights[::-1]) != identity
    assert train_stage1_slow.schedule_identity(trainer, 2, weights) != identity
    assert train_stage1_slow.schedule_identity(trainer, 1, None)["csdw_weights_sha256"] is None
    trainer.scheduler_specific_kwargs["min_lr_rate"] = 0.2
    assert train_stage1_slow.schedule_identity(trainer, 1, weights) != identity
    trainer.scheduler_specific_kwargs["min_lr_rate"] = 0.1
    trainer.lr_scheduler_type = "linear"
    assert train_stage1_slow.schedule_identity(trainer, 1, weights) != identity

@pytest.mark.parametrize("target", ["cmd", "motion"])
def test_c1_actual_holdout_and_checkpoint_provenance(tmp_path, target):
    from scripts.diag_parity import _read_c1

    slow = _synthetic_pack(tmp_path, with_holdout=True)
    slow.checkpoint_identity["target_type"] = target
    anchor, path = tmp_path / "anchor.h5", tmp_path / "c1.json"
    digest = hashlib.sha256(target.encode("ascii")).hexdigest()
    report = cache.build_anchor_cache_and_run_c1_audit(
        slow, tmp_path, target, anchor, path, slow_ckpt_sha256=digest, batch_size=3
    )
    assert report["evaluated"] and report["c1_evaluated"]
    assert slow.langs.count("seal") == 8
    with h5py.File(anchor, "r") as handle:
        assert handle.attrs["has_holdout"] and handle.attrs["c1_reason"] == "evaluated"
        assert handle.attrs["c1_evaluated"] and handle.attrs["c1_passed"] == report["c1_passed"]
        assert handle["pred_norm_chunks"].shape[0] == 16
    identity = slow.checkpoint_identity
    args = (path, target, identity["manifest_sha256"], digest, identity["normalizer_sha256"])
    assert _read_c1(*args) == report
    for field, value in (
        ("slow_ckpt_sha256", "other"), ("normalizer_sha256", "other"), ("allow_tf32", True),
        ("num_inference_timesteps", 8), ("evaluated", False), ("action_param_dtype", "torch.float32"),
    ):
        path.write_text(json.dumps({**report, field: value}), encoding="utf-8")
        with pytest.raises(ValueError, match=field):
            _read_c1(*args)


def test_oof_rejects_mixed_cache_contracts(tmp_path):
    paths = [tmp_path / f"{name}.h5" for name in ("full", "a", "b")]
    fields = dict(
        normalizer_sha256="norm", checkpoint_format="raw_bf16", ema_applied=False, allow_tf32=False,
        action_param_dtype="torch.bfloat16", euler_accum_dtype="torch.float32",
        num_inference_timesteps=4, rng_seed=42, visual_tap="pre_merger",
        hidden_state_source="inner_last_hidden_post_rmsnorm", smoke_run=False, use_csdw_weights=False,
    )
    for i, path in enumerate(paths):
        with h5py.File(path, "w") as handle:
            handle.attrs.update({**fields, "manifest_sha256": "manifest", "complete": True,
                                 "slow_ckpt_sha256": str(i), "target_type": "cmd"})
            handle["pred_norm_chunks"] = np.full((2, 1, 16, 7), i, np.float32)
            for key in ("c_text", "c_vis"):
                handle[key] = np.full((2, 4), i, np.float32)
    dest = tmp_path / "combined.h5"
    mask = np.array([True, False])
    for key, value in fields.items():
        with h5py.File(paths[-1], "r+") as handle:
            handle.attrs[key] = "changed"
        with pytest.raises(ValueError, match=key):
            cache.stitch_2fold_oof_plan_with_full_context(*paths, mask, dest)
        assert not dest.exists()
        with h5py.File(paths[-1], "r+") as handle:
            handle.attrs[key] = value
    cache.stitch_2fold_oof_plan_with_full_context(*paths, mask, dest)
    with h5py.File(dest, "r") as handle:
        assert handle["pred_norm_chunks"][:, 0, 0, 0].tolist() == [2, 1]


def test_action_init_sidecar_rebuilt_from_verified_payload(tmp_path, monkeypatch):
    from scripts import init_action_head

    config = ROOT / "configs" / "caf_singletask_100d.yaml"
    dst = tmp_path / "initial.pt"
    layer = torch.nn.Linear(2, 3)
    state = layer.state_dict()
    meta = dict(
        seed=42, config_sha256=init_action_head._file_sha256(config),
        state_sha256=train_stage1_slow.compute_module_state_sha256(layer),
        pt_state_sha256=init_action_head._state_dict_sha256(state),
    )
    payload = {"__caf_init_meta__": meta, "state_dict": state}
    torch.save(payload, dst)
    monkeypatch.setattr(sys, "argv", ["initialize", "--config_yaml", str(config), "--out_pt", str(dst)])
    init_action_head.main()
    assert json.loads(dst.with_suffix(".meta.json").read_text(encoding="utf-8")) == meta
    with pytest.raises(RuntimeError, match="seed/config"):
        init_action_head.verify_init_payload(payload, "wrong", 42)
    state["bias"].add_(1)
    torch.save(payload, dst)
    with pytest.raises(RuntimeError, match="state_dict SHA"):
        init_action_head.main()


def test_smoke_cache_stage2_two_steps_and_provenance(tmp_path):
    slow = _synthetic_pack(tmp_path)
    slow.checkpoint_identity["smoke_run"] = True
    anchor = tmp_path / "anchor.h5"
    wrist = tmp_path / "wrist.npy"
    cache.build_deepstack_wrist_cache(slow, tmp_path, wrist, device="cpu", slow_ckpt_sha256="slow")
    cache.build_anchor_cache_and_run_c1_audit(
        slow, tmp_path, "motion", anchor, tmp_path / "report.json", slow_ckpt_sha256="slow", run_c1_audit=False
    )
    options = dict(
        tier="S+", mode="linear_same_input", vlm_dim=8, device="cpu", per_robot_scale=False,
        allow_single_pass_c1_logged=True, min_steps=10000,
    )
    with pytest.raises(ValueError, match="smoke"):
        train.train_fast_compensator(tmp_path, anchor, wrist, tmp_path / "formal", **options)
    final = train.train_fast_compensator(tmp_path, anchor, wrist, tmp_path / "smoke", smoke=True, **options)
    payload = torch.load(final, map_location="cpu", weights_only=False)
    assert payload["smoke_run"] and payload["global_step"] == payload["scheduler_total_steps"] == 2


def test_smoke_frozen_language_preserves_full_visual_and_action_training():
    base = torch.nn.Module()
    base.qwen_vl_interface = torch.nn.Module()
    tower = base.qwen_vl_interface.model = torch.nn.Module()
    tower.visual = torch.nn.Linear(2, 2)
    tower.language = torch.nn.Linear(2, 3)
    base.action_model = torch.nn.Linear(3, 1)
    stats = {}
    train_stage1_slow.freeze_smoke_language(base.qwen_vl_interface, stats)
    model = SimpleNamespace(base=base, _vis_module=tower.visual, vision_train_mode="full")
    groups = train_stage1_slow.build_canonical_param_groups(model, 0.1, 0.1, 0.0, smoke=True)
    params = {id(p) for group in groups for p in group["params"]}
    assert stats["smoke_frozen_language"] and stats["trainable_llm_params"] == 0
    assert all(not p.requires_grad and p.dtype == torch.bfloat16 for p in tower.language.parameters())
    assert params == {id(p) for m in (base.action_model, tower.visual) for p in m.parameters()}
    with pytest.raises(ValueError, match="language"):
        train_stage1_slow.build_canonical_param_groups(model, 0.1, 0.1, 0.0)


def test_locked_worker_rejects_runtime_eight_step_model_before_rollout(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from caf_vla import eval_parallel as evaluation

    slow = _synthetic_pack(tmp_path)
    slow.base.action_model.num_inference_timesteps = 8
    path = tmp_path / "slow.pt"
    path.write_bytes(b"slow")
    monkeypatch.setattr(evaluation, "verify_simulator", lambda manifest: None)
    monkeypatch.setattr(evaluation, "_slow_load_slot", lambda worker: nullcontext())
    monkeypatch.setattr(evaluation, "stage_ckpt_for_load", lambda path: path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abcd")
    monkeypatch.setenv("CAF_GPU_UUID_MAP", json.dumps({"GPU-abcd": 3}))
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "0")

    def load(**kwargs):
        assert kwargs["forbid_smoke"] is True and kwargs["num_inference_timesteps_override"] is None
        return slow

    monkeypatch.setattr(cache, "load_slow_wrapper_from_ckpt", load)
    job = dict(
        gpu_id=0, pack_dir=tmp_path, fit_stats_file="fit_stats.json", slow_ckpt=path,
        slow_ckpt_sha256=cache.compute_file_sha256(path), config_yaml="model.yaml", starvla_root=".",
        policy_kind="vla_motion", model_seed=42, slow_seed=42, exec_horizon=8, pool="rc24_locked_blind50",
        unlock_test_pool=True, num_episodes=50, episodes=[("task", 300100)],
    )
    with pytest.raises(PermissionError, match="four Euler"):
        evaluation._parallel_eval_worker(job)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "3"
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    slow.base.action_model.num_inference_timesteps = 4
    slow.checkpoint_identity["smoke_run"] = True
    job.update(pool="rc24_dev50", unlock_test_pool=False, episodes=[("task", 240000)])
    with pytest.raises(PermissionError, match="smoke"):
        evaluation._parallel_eval_worker(job)


def test_worker_aggregation_requires_verified_steps_and_smoke_identity():
    from caf_vla import eval_parallel as evaluation

    four = dict(actual_num_inference_timesteps=4, actual_smoke_run=False)
    eight = dict(four, actual_num_inference_timesteps=8)
    for pool in evaluation.LOCKED_TEST_POOLS:
        assert evaluation.resolve_worker_protocol([four, four], pool, False) == (4, False)
        with pytest.raises(PermissionError, match="four Euler"):
            evaluation.resolve_worker_protocol([eight, eight], pool, False)
        with pytest.raises(RuntimeError, match="Mismatched"):
            evaluation.resolve_worker_protocol([four, eight], pool, False)
    assert evaluation.resolve_worker_protocol([eight], "mg12_dev50", False) == (8, False)
    for value in (0, True, None):
        with pytest.raises(PermissionError, match="smoke"):
            evaluation.resolve_worker_protocol([four, dict(four, actual_smoke_run=value)], "dev", False)


def test_strict_checkpoint_smoke_identity_across_pools(tmp_path):
    from caf_vla import eval_parallel as evaluation
    from caf_vla.a2c2_adapter import A2C2Adapter
    from caf_vla.spindle import Spindle

    fields = dict(final=True, c1_evaluated=True, allow_tf32=False, anchor_allow_tf32=False, wrist_allow_tf32=False)
    for pool in evaluation.SEED_POOLS:
        smoke = pool == "smoke"
        for kind in ("caf_vla", "cmd_stale", "a2c2", "spindle"):
            evaluation.validate_compensation_checkpoint(dict(fields, smoke_run=smoke), pool, kind)
            for invalid in (fields, *(dict(fields, smoke_run=v) for v in (None, not smoke, 0, 1, ""))):
                with pytest.raises(PermissionError, match="Smoke"):
                    evaluation.validate_compensation_checkpoint(invalid, pool, kind)
    path = tmp_path / "compensation.pt"
    for invalid in (fields, *(dict(fields, smoke_run=v) for v in (None, 0, True, ""))):
        torch.save(invalid, path)
        with pytest.raises(PermissionError, match="smoke"):
            A2C2Adapter.load(path, "pack", "slow", "cpu", num_inference_timesteps=4, forbid_smoke=True)
        with pytest.raises(PermissionError, match="Smoke"):
            Spindle.load(path, "Panda", "slow", "cpu", forbid_smoke=True)
    payload = dict(_identity(), model_state_dict={"w": torch.ones(1, dtype=torch.bfloat16)})
    options = dict(expected_seed=43, expected_target_type="motion", expected_manifest_sha256="a" * 64,
                   expected_normalizer_sha256="b" * 64)
    for smoke in (True, False):
        payload["smoke_run"] = smoke
        assert cache.validate_slow_checkpoint(payload, **options, forbid_smoke=not smoke)["smoke_run"] is smoke
        with pytest.raises(PermissionError, match="smoke"):
            cache.validate_slow_checkpoint(payload, **options, forbid_smoke=smoke)


def test_single_pass_rejects_skipped_or_non_boolean_holdout_evaluation(tmp_path):
    slow = _synthetic_pack(tmp_path, with_holdout=True)
    anchor, wrist = tmp_path / "anchor.h5", tmp_path / "wrist.npy"
    cache.build_deepstack_wrist_cache(slow, tmp_path, wrist, device="cpu", slow_ckpt_sha256="slow")
    cache.build_anchor_cache_and_run_c1_audit(
        slow, tmp_path, "motion", anchor, tmp_path / "report.json", slow_ckpt_sha256="slow", run_c1_audit=False
    )
    options = dict(
        tier="S+", mode="linear_same_input", vlm_dim=8, device="cpu", per_robot_scale=False,
        allow_single_pass_c1_logged=True, num_workers=0,
    )
    with h5py.File(anchor) as handle:
        assert handle.attrs["has_holdout"] and not handle.attrs["c1_evaluated"]
        assert handle.attrs["c1_reason"] == "skipped"
    with pytest.raises(PermissionError, match="evaluated C1"):
        train.train_fast_compensator(tmp_path, anchor, wrist, tmp_path / "formal", **options)
    with h5py.File(anchor, "r+") as handle:
        handle.attrs["c1_evaluated"] = 1
    with pytest.raises(ValueError, match="boolean anchor attribute c1_evaluated"):
        train.train_fast_compensator(tmp_path, anchor, wrist, tmp_path / "invalid", **options)


def test_locked_c1_requires_real_evaluation_or_three_view_fit_only():
    from caf_vla.eval_parallel import validate_compensation_checkpoint

    fast = dict(smoke_run=False, allow_tf32=False, anchor_allow_tf32=False, wrist_allow_tf32=False,
                c1_passed=False, c1_reason="fit_only")
    mg = dict(num_views=2, holdout_episode_keys=["demo"])
    rc = dict(num_views=3, holdout_episode_keys=[])
    for invalid in (fast, *(dict(fast, c1_evaluated=v) for v in (False, 1, "True", None))):
        with pytest.raises(PermissionError, match="C1"):
            validate_compensation_checkpoint(invalid, "mg12_locked_blind50", "caf_vla", mg)
    evaluated = dict(fast, c1_evaluated=True, c1_reason="evaluated")
    validate_compensation_checkpoint(evaluated, "mg12_locked_blind50", "caf_vla", mg)
    exempt = dict(fast, c1_evaluated=False)
    validate_compensation_checkpoint(exempt, "rc24_locked_blind50", "caf_vla", rc)
    for layout in (mg, dict(rc, holdout_episode_keys=["demo"]), dict(rc, num_views=2)):
        with pytest.raises(PermissionError, match="C1"):
            validate_compensation_checkpoint(exempt, "rc24_locked_blind50", "caf_vla", layout)
    with pytest.raises(PermissionError, match="C1"):
        validate_compensation_checkpoint(dict(exempt, c1_reason="skipped"), "rc24_locked_blind50", "caf_vla", rc)
