import pytest
import torch

from caf_vla.fast_compensator import FastCompensator, FastCompensatorConfig


def make_model(mode="ungated"):
    cfg = FastCompensatorConfig(
        tier="S+", mode=mode, vlm_dim=8, num_vis_tokens=2, max_horizon=4,
        use_plan_kv=mode != "linear_same_input", plan_kv_mode="bounded_local_delta",
        use_motion_shortfall=mode != "linear_same_input", attn_drop=0.0, ffn_drop=0.0,
    )
    return FastCompensator(cfg)


def inputs(device="cpu"):
    return [torch.randn(*shape, device=device) for shape in ((2, 2, 8), (2, 8), (2, 8), (2, 39))]


def test_cpu_step_checks():
    model = make_model()
    args = inputs()
    plan = torch.randn(2, 4, 7)
    h = torch.tensor([0, 3])
    with pytest.raises(ValueError, match="step_h out of valid range"):
        model(*args, torch.tensor([-1, 4]), plan)
    with pytest.raises(ValueError, match="step_h must have shape"):
        model(*args, h[:, None], plan)
    for obs, error in (
        (torch.tensor([1, 2]), "Causal violation"),
        (torch.tensor([0, 4]), "obs_step_h out of range"),
        (h[:, None], "obs_step_h must have shape"),
    ):
        with pytest.raises(ValueError, match=error):
            model(*args, h, plan, obs_step_h=obs)
        with pytest.raises(ValueError, match=error):
            model._build_cond_emb(args[-1], h, plan, obs_step_h=obs)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
))])
def test_cpu_observation_steps(device):
    model = make_model().to(device)
    cond = torch.randn(2, 39, device=device)
    plan = torch.randn(2, 4, 7, device=device)
    h = torch.tensor([0, 3])
    obs = torch.tensor([0, 2])
    sf = torch.zeros(2, 6, device=device)
    sf[1] = 2.0 * torch.tanh((cond[1, 27:33] - plan[1, 1, :6]) / 2.0)
    cond_in = torch.cat([cond, sf, torch.tensor([[0.0], [1.0]], device=device)], dim=1)
    expected = model.cond_mlp(model.cond_in_proj(cond_in) + model.step_emb(h.to(device)))
    torch.testing.assert_close(model._build_cond_emb(cond, h, plan, obs), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["ungated", "linear_same_input"])
def test_cpu_steps_match_cuda_forward_and_backward(mode):
    model = make_model(mode).cuda()
    args = inputs("cuda")
    plan = torch.randn(2, 4, 7, device="cuda")
    h = torch.tensor([0, 3])
    for obs in (h, torch.tensor([0, 1])):
        expected = model(*args, h.cuda(), plan, obs_step_h=obs.cuda())
        actual = model(*args, h, plan, obs_step_h=obs)
        torch.testing.assert_close(actual, expected)
        target = model.linear_head.weight if mode == "linear_same_input" else model.head_r1.weight
        grads = [torch.autograd.grad(out["r_mix_std"].sum(), target)[0] for out in (actual, expected)]
        torch.testing.assert_close(*grads)
