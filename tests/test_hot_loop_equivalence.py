import numpy as np
import pytest
import torch

from caf_vla import a2c2_adapter as adapter
from caf_vla.train_stage2_fast import _apply_history_noise


def test_history_noise_cache_matches_uncached_batches():
    class Normalizer:
        calls = 0

        def normalize(self, x):
            self.calls += 1
            return x - np.arange(6, dtype=np.float32)

    def run(cached):
        normalizer = Normalizer()
        pad = None
        results = []
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            for size in (4, 2, 3):
                cond = torch.randn(size, 40)
                cond[:, 9:15] = -torch.arange(6)
                if cached:
                    noisy, pad = _apply_history_noise(cond, normalizer, 0.03, pad)
                else:
                    noisy = cond.clone()
                    hist = noisy[:, 9:33].view(-1, 4, 6)
                    zero = torch.as_tensor(normalizer.normalize(np.zeros((1, 1, 6), np.float32)))
                    valid = ((hist - zero).abs().sum(-1, keepdim=True) > 1e-6).to(hist.dtype)
                    noisy[:, 9:33] = (hist + torch.randn_like(hist) * 0.03 * valid).view(-1, 24)
                assert torch.equal(noisy[:, 9:15], cond[:, 9:15])
                results.append(noisy)
            results.append(torch.get_rng_state())
        return normalizer.calls, results

    calls, expected = run(False)
    cached_calls, actual = run(True)
    assert (calls, cached_calls) == (3, 1)
    for x, y in zip(expected, actual, strict=True):
        assert torch.equal(x, y)


def test_offset_loss_gradient_and_adamw_step():
    offsets = np.arange(adapter.CHUNK_SIZE, dtype=np.int64)

    def run(checked):
        h = adapter._training_offset(offsets, "cpu") if checked else torch.from_numpy(offsets)
        phase = adapter.time_feature(h, _checked=checked)
        weight = torch.nn.Parameter(torch.tensor([3.0, -2.0]))
        optimizer = torch.optim.AdamW([weight], lr=1e-5, weight_decay=1e-5)
        loss = (phase * weight).square().mean()
        if checked:
            adapter.optimizer_step(torch.nn.ParameterList([weight]), optimizer, loss)
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_([weight], adapter.GRAD_CLIP_NORM, error_if_nonfinite=True)
            optimizer.step()
        return phase, loss.detach(), weight.grad, weight.detach()

    for x, y in zip(run(False), run(True), strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize("offset", [-1, adapter.CHUNK_SIZE])
def test_offset_protection(offset):
    values = np.array([0, offset], dtype=np.int64)
    with pytest.raises(ValueError, match="Offset"):
        adapter._training_offset(values, "cpu")
    with pytest.raises(ValueError, match="Offset"):
        adapter.time_feature(torch.from_numpy(values))


def test_nonfinite_loss_and_gradient_never_update_parameters():
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    before = model.weight.detach().clone()
    with pytest.raises(FloatingPointError):
        adapter.optimizer_step(model, optimizer, model.weight.sum() * float("nan"))
    assert model.weight.grad is None
    with pytest.raises(RuntimeError, match="non-finite"):
        adapter.optimizer_step(model, optimizer, (model.weight - before).sqrt().sum())
    assert torch.equal(before, model.weight)
    assert not optimizer.state


@pytest.mark.parametrize("fast, fresh, resume", [(0, 1, 0), (1, 0, 0), (1, 1, 0), (1, 0, 1)])
def test_feature_cache_checks_only_skipped_for_preverified_training(monkeypatch, fast, fresh, resume):
    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", str(fast))
    monkeypatch.setenv("CAF_FRESH_INPUTS", str(fresh))
    monkeypatch.setenv("CAF_RESUME_PREBUILT", str(resume))
    calls = []

    def layer4(encoder, pixels):
        calls.append(len(pixels))
        return pixels[..., 0].float().unsqueeze(2)

    monkeypatch.setattr(adapter, "layer4", layer4)
    rgb = np.arange(5 * 2 * 3, dtype=np.uint8).reshape(5, 2, 1, 1, 3)
    cache = torch.empty(5, 2, 1, 1, 1)
    state = torch.get_rng_state()
    adapter._fill_feature_maps(None, rgb, "cpu", 3, cache, "hbm")
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(cache, layer4(None, torch.from_numpy(rgb)))
    assert calls[:-1] == ([3, 2] if fast and (fresh or resume) else [3, 2, 1, 1, 1])
