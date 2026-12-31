from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

import caf_vla.starvla_slow as slow
from caf_vla.fast_compensator import DeepStackWristExtractor


class _PatchEmbed(nn.Module):
    patch_size = 16
    temporal_patch_size = 2

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, pixels):
        return (pixels[:, :4] + pixels[:, -4:]) * self.scale


class _VisualBlock(nn.Module):
    def forward(self, hidden, *, cu_seqlens, position_embeddings, max_seqlen):
        self.cu_seqlens = cu_seqlens
        self.max_seqlen = max_seqlen
        return hidden + position_embeddings[0]


class _Visual(nn.Module):
    deepstack_visual_indexes = [0]
    spatial_merge_size = 2
    config = SimpleNamespace(hidden_size=4)

    def __init__(self):
        super().__init__()
        self.patch_embed = _PatchEmbed()
        self.blocks = nn.ModuleList([_VisualBlock()])

    def fast_pos_embed_interpolate(self, grid):
        return self.patch_embed.scale.new_zeros((grid.shape[0] * 256, 4))

    def rot_pos_emb(self, grid):
        return self.patch_embed.scale.new_zeros((grid.shape[0] * 256, 2))


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_fixed_wrist_grid_matches_explicit_patch_grid(batch_size, device, monkeypatch):
    tap = DeepStackWristExtractor(_Visual(), visual_tap="pre_merger").to(device)
    rgb = torch.randint(0, 256, (batch_size, 256, 256, 3), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(9)).to(device)
    pixels, grid = tap.gpu_patchify_256(rgb)
    expected = tap.forward_from_patches(pixels, grid, batch_size)
    block = tap.visual.blocks[0]
    expected_boundaries = block.cu_seqlens.clone()

    def unexpected(*args, **kwargs):
        pytest.fail("Fixed wrist grid performed a data-dependent operation")

    with monkeypatch.context() as guard:
        guard.setattr(torch, "repeat_interleave", unexpected)
        guard.setattr(torch.Tensor, "item", unexpected)
        actual = tap(rgb)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)
    torch.testing.assert_close(block.cu_seqlens, expected_boundaries, atol=0, rtol=0)
    assert block.max_seqlen == 256


def test_pre_merger_explicit_patch_grid_still_rejects_mixed_rows():
    tap = DeepStackWristExtractor(_Visual(), visual_tap="pre_merger")
    pixels, grid = tap.gpu_patchify_256(torch.zeros((2, 256, 256, 3), dtype=torch.uint8))
    grid[0, 0] = 2
    with pytest.raises(AssertionError, match="uniform single-frame grid_thw"):
        tap.forward_from_patches(pixels, grid, 2)


class _AnchorPolicy(slow.QwenGR00TCAFSlow):
    def __init__(self):
        nn.Module.__init__(self)
        self.vision_train_mode = "frozen"
        self._vis_module = nn.Identity()
        self.base = nn.Module()
        self.base.action_model = nn.Identity()
        self.expected_state_dim = 1
        self.vision_start_id = self.vision_end_id = self.vision_pad_id = -1
        self.image_pad_id = self.im_start_id = self.im_end_id = -1

    def _encode_vlm(self, images, instructions):
        assert not any(module.training for module in self.modules())
        assert not getattr(self._vis_module, "gradient_checkpointing", False)
        return torch.ones(1, 1, 2), {
            "attention_mask": torch.ones(1, 1, dtype=torch.bool),
            "input_ids": torch.zeros(1, 1, dtype=torch.long),
        }


@pytest.mark.parametrize("initial_mode", ["eval", "mixed", "checkpointing", "train"])
def test_anchor_eval_reuses_mode_only_for_fully_evaluating_policy(initial_mode, monkeypatch):
    policy = _AnchorPolicy()
    policy.train(initial_mode == "train")
    if initial_mode == "mixed":
        policy._vis_module.train()
    if initial_mode == "checkpointing":
        policy._vis_module.gradient_checkpointing = True
    monkeypatch.setattr(slow, "euler_rollout_tau0_fp32", lambda **kwargs: torch.zeros(1, 16, 7))
    examples = [{"image": None, "lang": "move", "state": [[0.0]]}]
    with patch.object(policy, "train", wraps=policy.train) as train:
        result = policy.extract_slow_anchor_bundle(examples)

    assert train.call_count == (0 if initial_mode == "eval" else 2)
    assert policy.training is (initial_mode == "train")
    assert not policy._vis_module.training
    torch.testing.assert_close(result["pred_norm_chunks"], torch.zeros(1, 1, 16, 7))
    torch.testing.assert_close(result["c_text"], torch.ones(1, 2))
    torch.testing.assert_close(result["c_vis"], torch.zeros(1, 2))


def test_rollout_reuses_only_positions_and_only_within_that_episode():
    tap = DeepStackWristExtractor(_Visual(), visual_tap="pre_merger").eval()
    rng = torch.Generator().manual_seed(16)
    frames = [torch.randint(0, 256, (1, 256, 256, 3), dtype=torch.uint8, generator=rng) for _ in range(3)]
    expected = [tap(frame) for frame in frames]
    assert tap.rollout_reader() is tap
    with torch.inference_mode(), patch.object(tap.visual, "rot_pos_emb", wraps=tap.visual.rot_pos_emb) as pos:
        reader = tap.rollout_reader()
        before = torch.get_rng_state()
        for x, y in zip(frames, expected):
            torch.testing.assert_close(reader(x), y, rtol=0, atol=0)
        assert pos.call_count == 1
        assert torch.equal(before, torch.get_rng_state())
        reader(torch.cat(frames))
        assert pos.call_count == 2
        tap.rollout_reader()(frames[0])
        assert pos.call_count == 3
        tap.train()
        assert tap.rollout_reader() is tap
        assert tap.visual.training
