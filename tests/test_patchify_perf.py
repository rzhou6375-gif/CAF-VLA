from types import SimpleNamespace

import pytest
import torch

from caf_vla.fast_compensator import DeepStackWristExtractor


def _extractor(temporal_patch_size=2):
    visual = torch.nn.Module()
    visual.patch_embed = SimpleNamespace(patch_size=16, temporal_patch_size=temporal_patch_size)
    visual.deepstack_visual_indexes = [0]
    visual.spatial_merge_size = 2
    visual.blocks = torch.nn.ModuleList([torch.nn.Identity()])
    visual.config = SimpleNamespace(out_hidden_size=32)
    visual.projection = torch.nn.Linear(1, 1)
    return DeepStackWristExtractor(visual, manage_freeze=False)


def _legacy_patchify(tap, rgb):
    if rgb.ndim == 5:
        rgb = rgb.flatten(0, 1)
    count = len(rgb)
    ps, ms, tp = tap.patch_size, tap.merge_size, tap.temporal_patch_size
    gh = gw = 256 // ps
    x = rgb.permute(0, 3, 1, 2).float()
    scale = 1.0 / (1.0 / 255.0)
    x = (x - tap.img_mean * scale) / (tap.img_std * scale)
    x = x.unsqueeze(1).repeat(1, tp, 1, 1, 1)
    x = x.reshape(count, tp, 3, gh // ms, ms, ps, gw // ms, ms, ps)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
    pixels = x.reshape(count * gh * gw, 3 * tp * ps * ps)
    grid = torch.tensor([[1, gh, gw]], dtype=torch.long).repeat(count, 1)
    return pixels, grid


@pytest.mark.parametrize(("views", "temporal_patch_size"), [(None, 1), (2, 2), (3, 2)])
def test_patchify_matches_legacy_layout_and_gradients(monkeypatch, views, temporal_patch_size):
    tap = _extractor(temporal_patch_size).bfloat16()
    image_shape = (2, 256, 256, 3) if views is None else (2, views, 256, 256, 3)
    rgb = torch.randint(0, 256, image_shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(47))
    rgb = rgb.transpose(-3, -2)
    torch.testing.assert_close(tap.img_mean, torch.full((1, 3, 1, 1), 0.5))
    expected, expected_grid = _legacy_patchify(tap, rgb)

    original_repeat = torch.Tensor.repeat

    def repeat(tensor, *sizes):
        assert tensor.ndim != 5, "Patchification materialized the temporal repeats"
        return original_repeat(tensor, *sizes)

    monkeypatch.setattr(torch.Tensor, "repeat", repeat)
    pixels, grid = tap.gpu_patchify_256(rgb)
    torch.testing.assert_close(pixels, expected, rtol=0, atol=0, check_stride=True)
    torch.testing.assert_close(grid, expected_grid, rtol=0, atol=0, check_stride=True)
    project = torch.nn.Parameter(torch.linspace(-1, 1, pixels.shape[1]))
    actual_loss = (pixels @ project).square().mean()
    expected_loss = (expected @ project).square().mean()
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    actual_gradient = torch.autograd.grad(actual_loss, project)
    expected_gradient = torch.autograd.grad(expected_loss, project)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)


def test_patchify_grid_buffer_is_reused_and_excluded_from_checkpoint(monkeypatch):
    tap = _extractor()
    legacy_state = {f"visual.{key}": value.clone() for key, value in tap.visual.state_dict().items()}
    assert tap.load_state_dict(legacy_state, strict=True) == ([], [])
    assert tap.state_dict().keys() == legacy_state.keys()
    assert dict(tap.named_buffers())["_patch_grid_256"].dtype == torch.long

    def unexpected_tensor(*args, **kwargs):
        pytest.fail("Patchification reconstructed the grid from a Python sequence")

    monkeypatch.setattr(torch, "tensor", unexpected_tensor)
    rgb = torch.zeros((1, 256, 256, 3), dtype=torch.uint8)
    for _ in range(2):
        _, grid = tap.gpu_patchify_256(rgb)
        assert grid.tolist() == [[1, 16, 16]]
        grid[0, 0] = 42


def test_patchify_grid_fallback_constructs_on_input_device():
    tap = _extractor()
    tap._patch_grid_256 = torch.empty((1, 3), dtype=torch.long, device="meta")
    rgb = torch.zeros((2, 256, 256, 3), dtype=torch.uint8)
    _, grid = tap.gpu_patchify_256(rgb)
    assert grid.device == rgb.device
    assert grid.tolist() == [[1, 16, 16], [1, 16, 16]]
