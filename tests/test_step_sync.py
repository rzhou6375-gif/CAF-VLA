import pytest
import torch

from caf_vla import a2c2_adapter as adapter
from caf_vla.fast_compensator import compute_stage2_fast_loss
from caf_vla.train_stage2_fast import _backward_fast


def fast_loss(value, **kwargs):
    out = {"r_mix_std": value.expand(1, 6), "q_logit": value.view(1), "g_logit": value.view(1)}
    return compute_stage2_fast_loss(
        out, torch.zeros(1, 6), torch.zeros(1), torch.ones(1), "ungated",
        training_step=(2, 7), **kwargs
    )["loss"]


def update(model, optimizer, path, value, **kwargs):
    if path == "a2c2":
        return adapter.optimizer_step(model, optimizer, value)
    checks = []
    loss = fast_loss(value, _training_checks=checks, **kwargs)
    _backward_fast(model, optimizer, loss, checks, (2, 7))
    optimizer.step()


@pytest.mark.parametrize("path", ["fast", "a2c2"])
def test_single_read_and_clipping(path, monkeypatch):
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    value = model.weight.sum() + 10
    reads = []
    original = torch.Tensor.tolist

    def record(tensor):
        reads.append(tensor.numel())
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", record)
    result = update(model, optimizer, path, value)
    assert reads == ([5] if path == "fast" else [2])
    if path == "a2c2":
        assert result == value.item()
    assert model.weight.grad.norm() <= (1.0 if path == "fast" else adapter.GRAD_CLIP_NORM)


@pytest.mark.parametrize("path", ["fast", "a2c2"])
@pytest.mark.parametrize("bad_loss", [False, True])
def test_failed_step_preserves_warm_optimizer(path, bad_loss):
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    weight = model.weight
    update(model, optimizer, path, weight.sum())
    optimizer.zero_grad(set_to_none=True)
    before = weight.detach().clone()
    state = {k: v.clone() for k, v in optimizer.state[weight].items()}
    if bad_loss:
        value = weight.sum() + float("inf")
        error = FloatingPointError
    else:
        value = (weight - before).sum().sqrt() + 1
        error = RuntimeError
    with pytest.raises(error, match="Non-finite|non-finite"):
        update(model, optimizer, path, value)
    assert weight.grad is None
    assert torch.equal(weight, before)
    for key, expected in state.items():
        assert torch.equal(optimizer.state[weight][key], expected)


def test_invalid_gripper_mask_precedes_loss_error():
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    kwargs = dict(g_demo=torch.ones(1), g_valid=torch.tensor([float("nan")]), lambda_g=1.0)
    with pytest.raises(AssertionError, match="Non-finite g_valid"):
        fast_loss(model.weight.sum(), **kwargs)
    with pytest.raises(AssertionError, match="Non-finite g_valid"):
        update(model, optimizer, "fast", model.weight.sum(), **kwargs)
    assert model.weight.grad is None
    assert not optimizer.state
