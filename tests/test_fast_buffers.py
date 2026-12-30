import copy

import pytest
import torch

from caf_vla import fast_compensator as refiner
from caf_vla.data_pack import Stage2CachedFastDataset
from caf_vla.train_stage2_fast import _add_grad_stats


@pytest.mark.parametrize("grip,queries", [(True, 2), (False, 1)])
def test_cached_mask_stays_out_of_checkpoints_and_matches_legacy(grip, queries):
    cfg = refiner.FastCompensatorConfig(tier="S+", mode="dual_gated_e2e", vlm_dim=8, vis_dim=8,
        num_vis_tokens=4, visual_readout_mode="regime_split_gated", use_gripper_head=grip,
        num_r1_queries=queries, free_bound_std=(1.,)*6, dynamic_alpha_sigmoid=True)
    model = refiner.FastCompensator(cfg)
    assert model.role_live_mask.flatten().tolist() == [1., 0.] + [1.] * (queries + int(grip))
    assert "role_live_mask" not in model.state_dict()
    assert "role_sa_mask" in model.state_dict()
    model.load_state_dict(model.state_dict(), strict=True)
    shadow = refiner.ModelEMA(model, use_warmup=True, fixed_fast=True)
    legacy = refiner.ModelEMA(model, use_warmup=True)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05)
    shadow.update(model)
    legacy.update(model)
    for p, q in zip(shadow.shadow.state_dict().values(), legacy.shadow.state_dict().values(), strict=True):
        assert torch.equal(p,q)

    old = copy.deepcopy(model)
    def restore_masks(module, args, kwargs):
        kwargs["role_live_mask"] = None
        kwargs["sa_attn_mask"] = old.role_sa_mask
    for blk in old.blocks:
        blk.register_forward_pre_hook(restore_masks, with_kwargs=True)
    data = (torch.randn(2,4,8), torch.randn(2,8), torch.randn(2,8), torch.randn(2,39), torch.arange(2))
    for anchor in (data[0], torch.randn_like(data[0])):
        def run(net):
            net.zero_grad(set_to_none=True)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(128)
                outputs = net(*data, vis_anchor_tokens=anchor)
                outputs["r_mix_std"].sum().backward()
                return (outputs["r_mix_std"], torch.get_rng_state(), *(p.grad for p in net.parameters()))
        for x,y in zip(run(old),run(model),strict=True):
            assert x is y or torch.equal(x,y)


@pytest.mark.parametrize("split", [0,1,3])
def test_foreach_stats_preserve_missing_gradient_semantics(split):
    params = [torch.nn.Parameter(torch.randn(3,4)) for i in range(3)]
    params[0].grad = torch.ones_like(params[0])
    params[-1].grad = torch.zeros_like(params[-1])
    stats = torch.ones(9,dtype=torch.float64)
    expected = stats.clone()
    for k,group in enumerate((params[:split],params[split:]),5):
        grads = [p.grad.norm() for p in group if p.grad is not None]
        if grads:
            expected[k] += torch.stack(grads).mean()
    _add_grad_stats(stats,params[:split],params[split:])
    assert torch.equal(stats,expected)


def test_shared_gpu_never_promotes_oversized_tables(monkeypatch):
    dataset = object.__new__(Stage2CachedFastDataset)
    dataset._ram_ds_u16_t = None
    dataset._mapped_wrist = type("Mapped",(),{"nbytes":(24<<30)+1})()
    monkeypatch.setenv("CAF_GPU_SHARED","1")
    monkeypatch.setattr(torch.cuda, "mem_get_info",lambda dev: pytest.fail("Oversized cache"))
    assert dataset.promote_wrist_cache_to_cuda(torch.device("cuda")) == 0
    dataset._mapped_wrist.nbytes=10<<30
    for free,total in ((43,80),(48,48)):
        monkeypatch.setattr(torch.cuda,"mem_get_info",lambda dev:(free<<30,total<<30))
        assert dataset.promote_wrist_cache_to_cuda(torch.device("cuda")) == 0

@pytest.mark.parametrize("size,free,total,eligible", [
    (13,78,79,True),(16.2,60,79,True),(16.3,60,79,True),(18,56,79,False),
    (24,78,79,True),(24,78,78,True),(24,68,70,False),(18,53,79,False),
    (24,70,79,False),(18,60,79,True),(18,59,79,False),
    (31,78,79,False),(34,78,79,False),
])
def test_shared_wrist_budget_preserves_host_fallback(monkeypatch,size,free,total,eligible):
    monkeypatch.setenv("CAF_GPU_SHARED","1")
    monkeypatch.setattr(torch.cuda,"mem_get_info",lambda dev:(free<<30,total<<30))
    dataset = object.__new__(Stage2CachedFastDataset)
    dataset._mapped_wrist = None
    n = int(size*(1<<29))
    host = torch.zeros(1,dtype=torch.uint16).expand(n)
    dataset._ram_ds_u16_t = host
    result = dataset.promote_wrist_cache_to_cuda(torch.device("cpu"))
    assert result == (2*n if eligible else 0)
    assert dataset._ram_ds_u16_t is host
