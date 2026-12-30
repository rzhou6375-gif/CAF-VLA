import pytest
import numpy as np
import torch

from caf_vla import a2c2_adapter as adapter
from caf_vla.fast_compensator import compute_stage2_fast_loss


@pytest.mark.parametrize("views", [2, 3])
def test_resident_features_equal_disk_without_writing(tmp_path, monkeypatch, views):
    rgb = np.random.default_rng(0).integers(0, 256, (7, views, 8, 8, 3), dtype=np.uint8)

    def layer4(encoder, pixels):
        return pixels[..., 0].float().unsqueeze(2).expand(-1, -1, 512, -1, -1) / 255.0

    monkeypatch.setattr(adapter, "layer4", layer4)
    path = tmp_path / "resident.npy"
    disk = adapter.build_feature_cache(None, rgb, tmp_path / "disk.npy", "cpu", 3)
    monkeypatch.setattr(adapter, "_allocate_feature_maps", lambda shape, device: torch.empty(shape))
    resident = adapter.build_feature_cache(None, rgb, path, "cpu", 3, resident=True)
    assert not path.exists() and not path.with_suffix(".tmp.npy").exists()
    np.testing.assert_array_equal(resident.numpy(), disk)
    current = np.asarray([3, 0, 6, 2, 2], dtype=np.int64)
    np.testing.assert_array_equal(resident.index_select(0, adapter._to_device(current, "cpu")).numpy(), disk[current])


def test_resident_only_with_headroom(monkeypatch):
    cuda = torch.device("cuda:0")
    alloc = []
    def allocate(shape, **kwargs):
        alloc.append(shape)
        raise torch.cuda.OutOfMemoryError("no allocation")

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (60 << 30, 80 << 30))
    assert adapter._allocate_feature_maps((11 << 30,), cuda) is None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (17 << 30, 80 << 30))
    assert adapter._allocate_feature_maps((1 << 29,), cuda) is None
    assert not alloc
    assert adapter._allocate_feature_maps((1 << 27,), cuda) is None
    assert alloc == [(1 << 27,)]


@pytest.mark.parametrize("kind", ["disk", "resident", "smoke"])
def test_feature_prefetch_preserves_sampler_and_rng(kind):
    rng = np.random.default_rng(42)
    expected_rng = np.random.default_rng(42)
    a = adapter.anchor_batches([8, 11, 3], rng, batch_size=6)
    b = adapter.anchor_batches([8, 11, 3], expected_rng, batch_size=6)
    maps = np.arange(19 * 8, dtype=np.float32).reshape(19, 8)
    source = {"disk": maps, "resident": torch.from_numpy(maps), "smoke": None}[kind]
    seen = 0
    for anchor, offset, current, k, batch in adapter._training_batches(a, rng, 4, 23, source):
        expected = next(b)
        selected = expected_rng.integers(4, size=len(expected[0]))
        for result, target in zip((anchor, offset, current, k), (*expected, selected), strict=True):
            np.testing.assert_array_equal(result, target)
        if kind == "disk":
            np.testing.assert_array_equal(batch, maps[current])
        else:
            assert batch is None
        seen += 1
    assert seen == 23
    assert rng.bit_generator.state == expected_rng.bit_generator.state


def test_prefetch_propagates_original_read_failure():
    class Source:
        calls = 0

        def __getitem__(self, rows):
            self.calls += 1
            if self.calls == 2:
                raise OSError("read failed")
            return rows

    rng = np.random.default_rng(45)
    src = Source()
    it = adapter._training_batches(adapter.anchor_batches([11], rng), rng, 4, 10, src)
    next(it)
    with pytest.raises(OSError, match="read failed"):
        next(it)
    assert src.calls == 2


def test_fused_checks_preserve_loss_gradients_and_nonfinite_guards():
    x = torch.arange(18, dtype=torch.float32).reshape(3, 6).requires_grad_()
    out = dict(r_mix_std=x, q_logit=x[:, 0], g_logit=x[:, 1])
    args = dict(out=out, r_target_std=torch.zeros_like(x), z_star=torch.ones(3), w_valid=torch.ones(3),
                mode="ungated", lambda_g=1.0, g_demo=torch.zeros(3), g_valid=torch.ones(3))
    legacy = compute_stage2_fast_loss(**args)
    actual = compute_stage2_fast_loss(**args, training_step=(5, 43))
    for k in legacy:
        assert torch.equal(legacy[k], actual[k])
    assert torch.equal(torch.autograd.grad(legacy["loss"], x)[0], torch.autograd.grad(actual["loss"], x)[0])
    for field in ("g_valid", "r_target_std", "z_star", "w_valid"):
        with pytest.raises(AssertionError, match=field):
            compute_stage2_fast_loss(**{**args, field: torch.full_like(args[field], float("nan"))}, training_step=(5, 43))
    with pytest.raises(FloatingPointError, match="ep=5 step=43"):
        compute_stage2_fast_loss(**{**args, "out": dict(out, r_mix_std=x * float("nan"))}, training_step=(5, 43))

@pytest.mark.parametrize("fail_at", [2, 5])
def test_fill_oom_discards_partial_storage_and_rebuilds_once(tmp_path, monkeypatch, fail_at):
    rgb = np.arange(7 * 2 * 8 * 8 * 3, dtype=np.uint8).reshape(7, 2, 8, 8, 3)
    calls = []

    def layer4(encoder, pixels):
        calls.append(len(pixels))
        if len(calls) == fail_at:
            raise torch.cuda.OutOfMemoryError("fill")
        return pixels[..., 0].float().unsqueeze(2).expand(-1, -1, 512, -1, -1)

    monkeypatch.setattr(adapter, "layer4", layer4)
    monkeypatch.setattr(adapter, "_allocate_feature_maps", lambda shape, device: torch.empty(shape))
    path = tmp_path / "maps.npy"
    result = adapter.build_feature_cache(None, rgb, path, "cpu", 3, resident=True)
    assert isinstance(result, np.memmap)
    assert calls[fail_at:] == [3, 3, 1, 1, 1, 1]
    np.testing.assert_array_equal(result[:, :, 0], rgb[..., 0])
    assert path.exists() and not path.with_suffix(".tmp.npy").exists()

    def invalid(encoder, pixels):
        raise OSError("expected failure")

    monkeypatch.setattr(adapter, "layer4", invalid)
    with pytest.raises(OSError, match="expected failure"):
        adapter.build_feature_cache(None, rgb, tmp_path / "bad.npy", "cpu", 3, resident=True)
