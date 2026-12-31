from __future__ import annotations
import copy
import inspect
import math
from dataclasses import dataclass
from functools import partial
from typing import Dict, Literal, Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QWEN3_VISION_START_ID = 151652
QWEN3_VISION_END_ID = 151653
QWEN3_VISION_PAD_ID = 151654
QWEN3_IMAGE_PAD_ID = 151655
QWEN3_IM_START_ID = 151644
QWEN3_IM_END_ID = 151645


class DeepStackWristExtractor(nn.Module):

    def __init__(
        self,
        qwen_visual: nn.Module,
        deepstack_idx: int = 0,
        image_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        image_std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        freeze_all_visual: bool = True,
        manage_freeze: bool = True,
        visual_tap: Literal["deepstack", "pre_merger"] = "deepstack",
    ) -> None:
        super().__init__()
        self.visual = qwen_visual
        self.deepstack_idx = int(deepstack_idx)
        self.freeze_all_visual = bool(freeze_all_visual)
        self.manage_freeze = bool(manage_freeze)
        self.visual_tap = str(visual_tap)
        assert self.visual_tap in (
            "deepstack",
            "pre_merger",
        ), f"Unsupported visual_tap='{self.visual_tap}' (expected 'deepstack' or 'pre_merger')"
        self.stop_layer = int(self.visual.deepstack_visual_indexes[self.deepstack_idx])
        self.patch_size = int(self.visual.patch_embed.patch_size)
        self.merge_size = int(self.visual.spatial_merge_size)
        self.temporal_patch_size = int(self.visual.patch_embed.temporal_patch_size)
        if self.visual_tap == "pre_merger":
            vcfg = self.visual.config
            h_dim = getattr(vcfg, "hidden_size", None)
            if h_dim is None:
                h_dim = getattr(vcfg, "embed_dim", None)
            assert h_dim is not None, "Could not resolve pre-merger visual hidden_size from visual.config!"
            self.out_dim = int(h_dim)
            self.num_tokens_256 = 256 // self.patch_size * (256 // self.patch_size)
            self.token_layout = "row_major"
        else:
            self.out_dim = int(self.visual.config.out_hidden_size)
            self.num_tokens_256 = (
                256 // self.patch_size // self.merge_size * (256 // self.patch_size // self.merge_size)
            )
            self.token_layout = "merged_grid"
        self._block_accepts_max_seqlen = (
            "max_seqlen" in inspect.signature(self.visual.blocks[0].forward).parameters
        )
        self.register_buffer(
            "img_mean", torch.tensor(image_mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "img_std", torch.tensor(image_std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        grid_side = 256 // self.patch_size
        self.register_buffer(
            "_patch_grid_256", torch.tensor([[1, grid_side, grid_side]], dtype=torch.long), persistent=False
        )
        if (
            not torch.isfinite(self.img_mean).all()
            or not torch.isfinite(self.img_std).all()
            or not (self.img_std > 0).all()
        ):
            raise ValueError("Expected finite image statistics and positive standard deviations")
        if self.manage_freeze:
            if self.freeze_all_visual:
                for p in self.visual.parameters():
                    p.requires_grad_(False)
            else:
                for attr in ("patch_embed", "pos_embed", "rotary_pos_emb"):
                    sub = getattr(self.visual, attr, None)
                    if sub is not None:
                        for p in sub.parameters():
                            p.requires_grad_(False)
                for idx in range(self.stop_layer + 1):
                    for p in self.visual.blocks[idx].parameters():
                        p.requires_grad_(False)
                if self.visual_tap == "deepstack":
                    for p in self.visual.deepstack_merger_list[self.deepstack_idx].parameters():
                        p.requires_grad_(False)

    def _apply(self, fn, recurse=True):
        mean, std = self.img_mean, self.img_std
        super()._apply(fn, recurse=recurse)
        self.img_mean = mean.to(device=self.img_mean.device, dtype=torch.float32)
        self.img_std = std.to(device=self.img_std.device, dtype=torch.float32)
        return self

    def compute_prefix_weights_sha256(self) -> str:
        import hashlib

        h = hashlib.sha256()
        h.update(
            f"tap={self.visual_tap};layout={self.token_layout};ds_idx={self.deepstack_idx};stop={self.stop_layer};mean={self.img_mean.tolist()};std={self.img_std.tolist()}".encode(
                "utf-8"
            )
        )
        sub_mods = []
        for attr in ("patch_embed", "pos_embed", "rotary_pos_emb"):
            sub = getattr(self.visual, attr, None)
            if sub is not None:
                sub_mods.append((attr, sub))
        for idx in range(self.stop_layer + 1):
            sub_mods.append((f"blocks.{idx}", self.visual.blocks[idx]))
        if self.visual_tap == "deepstack":
            sub_mods.append(
                (
                    f"deepstack_merger_list.{self.deepstack_idx}",
                    self.visual.deepstack_merger_list[self.deepstack_idx],
                )
            )
        for prefix, mod in sub_mods:
            for k, v in sorted(mod.state_dict().items()):
                t = v.detach().cpu().contiguous()
                h.update(f"{prefix}.{k}:{tuple(t.shape)}:{t.dtype}".encode("utf-8"))
                raw_u8 = (
                    t.reshape(-1).view(torch.uint8) if t.numel() > 0 else torch.empty((0,), dtype=torch.uint8)
                )
                h.update(memoryview(raw_u8.numpy()))
        return h.hexdigest()

    def _vis_dtype(self) -> torch.dtype:
        return next(self.visual.parameters()).dtype

    def _vis_device(self) -> torch.device:
        return next(self.visual.parameters()).device

    def gpu_patchify_256(self, img_uint8_bhwc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if img_uint8_bhwc.dtype != torch.uint8:
            raise TypeError("Patchification requires uint8 RGB pixels")
        if img_uint8_bhwc.ndim == 5:
            if img_uint8_bhwc.shape[1] not in (2, 3):
                raise ValueError("Expected two or three views per sample")
            img_uint8_bhwc = img_uint8_bhwc.flatten(0, 1)
        assert img_uint8_bhwc.ndim == 4 and img_uint8_bhwc.shape[1:] == (
            256,
            256,
            3,
        ), f"Expected [B, 256, 256, 3] native 256x256 wrist RGB, got {tuple(img_uint8_bhwc.shape)}"
        B = img_uint8_bhwc.shape[0]
        device = img_uint8_bhwc.device
        ps, ms, tp = (self.patch_size, self.merge_size, self.temporal_patch_size)
        gh, gw = (256 // ps, 256 // ps)
        assert gh % ms == 0 and gw % ms == 0
        mean = self.img_mean.to(device=device, dtype=torch.float32)
        std = self.img_std.to(device=device, dtype=torch.float32)
        x = img_uint8_bhwc.permute(0, 3, 1, 2).float()
        scale = 1.0 / (1.0 / 255.0)
        x = (x - mean * scale) / (std * scale)
        x = x.unsqueeze(1).expand(-1, tp, -1, -1, -1)
        x = x.reshape(B, tp, 3, gh // ms, ms, ps, gw // ms, ms, ps)
        x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
        pixel_values = x.reshape(B * gh * gw, 3 * tp * ps * ps)
        if self._patch_grid_256.device == device:
            grid_thw = self._patch_grid_256.repeat(B, 1)
        else:
            grid_thw = torch.full((B, 3), gh, device=device, dtype=torch.long)
            grid_thw[:, 0] = 1
        return (pixel_values, grid_thw)

    def rollout_reader(self):
        if not torch.is_inference_mode_enabled() or any(m.training for m in self.modules()):
            return self
        return partial(self, _rollout_grid={})

    @torch.no_grad()
    def forward(self, img_uint8_bhwc: torch.Tensor, *, _rollout_grid=None) -> torch.Tensor:
        pv, grid_thw = self.gpu_patchify_256(img_uint8_bhwc)
        batch_size = grid_thw.shape[0]
        fixed_grid_side = 256 // self.patch_size if batch_size else None
        return self._forward_from_patches(pv, grid_thw, batch_size, fixed_grid_side, _rollout_grid)

    @torch.no_grad()
    def forward_from_patches(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        return self._forward_from_patches(pixel_values, grid_thw, batch_size)

    def _forward_from_patches(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, batch_size: int,
        fixed_grid_side: Optional[int] = None, rollout_grid=None,
    ) -> torch.Tensor:
        vis = self.visual
        was_training = vis.training
        if was_training or self.training or not torch.is_inference_mode_enabled():
            rollout_grid = None
        if rollout_grid is None:
            vis.eval()
        try:
            v_dtype = self._vis_dtype()
            v_dev = self._vis_device()
            pixel_values = pixel_values.to(device=v_dev, dtype=v_dtype)
            grid_thw = grid_thw.to(device=v_dev)
            use_bf16 = pixel_values.is_cuda and v_dtype == torch.bfloat16
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                hs = vis.patch_embed(pixel_values)
                key = (fixed_grid_side, batch_size, v_dev, v_dtype)
                cached = rollout_grid.get(key) if rollout_grid is not None else None
                if cached is None:
                    pos_embeds = vis.fast_pos_embed_interpolate(grid_thw)
                    rotary_pos_emb = vis.rot_pos_emb(grid_thw).reshape(hs.size(0), -1)
                    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
                    position_embeddings = (emb.cos(), emb.sin())
                    if rollout_grid is not None:
                        rollout_grid[key] = (pos_embeds, position_embeddings)
                else:
                    pos_embeds, position_embeddings = cached
                hs = (hs + pos_embeds).reshape(hs.size(0), -1)
                if fixed_grid_side is None:
                    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
                    cu_seqlens = F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)
                    max_seqlen = int(seqlens.max().item()) if self._block_accepts_max_seqlen else None
                else:
                    max_seqlen = fixed_grid_side * fixed_grid_side
                    cu_seqlens = torch.arange(
                        0, (batch_size + 1) * max_seqlen, max_seqlen, dtype=torch.int32, device=v_dev
                    )
                extra_kw = {"max_seqlen": max_seqlen} if self._block_accepts_max_seqlen else {}
                for layer_num in range(self.stop_layer + 1):
                    hs = vis.blocks[layer_num](
                        hs, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **extra_kw
                    )
                if self.visual_tap == "pre_merger":
                    ms = self.merge_size
                    if fixed_grid_side is None:
                        gh = int(grid_thw[0, 1].item())
                        gw = int(grid_thw[0, 2].item())
                        assert (
                            bool((grid_thw[:, 0] == 1).all())
                            and bool((grid_thw[:, 1] == gh).all())
                            and bool((grid_thw[:, 2] == gw).all())
                        ), f"pre_merger unscramble requires uniform single-frame grid_thw, got {grid_thw.tolist()}"
                    else:
                        gh = gw = fixed_grid_side
                    assert gh % ms == 0 and gw % ms == 0
                    unscrambled = (
                        hs.reshape(batch_size, gh // ms, gw // ms, ms, ms, self.out_dim)
                        .permute(0, 1, 3, 2, 4, 5)
                        .contiguous()
                        .reshape(batch_size, gh * gw, self.out_dim)
                    )
                    return unscrambled
                merged = vis.deepstack_merger_list[self.deepstack_idx](hs)
            return merged.reshape(batch_size, -1, self.out_dim)
        finally:
            if rollout_grid is None:
                vis.train(was_training)


def masked_dual_pool_vlm_hidden(
    last_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    detach: bool = True,
    vision_start_id: int = QWEN3_VISION_START_ID,
    vision_end_id: int = QWEN3_VISION_END_ID,
    vision_pad_id: int = QWEN3_VISION_PAD_ID,
    image_pad_id: int = QWEN3_IMAGE_PAD_ID,
    im_start_id: int = QWEN3_IM_START_ID,
    im_end_id: int = QWEN3_IM_END_ID,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h = last_hidden.detach() if detach else last_hidden
    h_fp32 = h.float()
    valid = attention_mask.bool()
    vis_mask = valid & (input_ids == image_pad_id)
    B, L = input_ids.shape
    seq_pos = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
    is_vis_end = valid & (input_ids == vision_end_id)
    last_vis_end_pos = (
        torch.where(is_vis_end, seq_pos, torch.full_like(seq_pos, -1)).max(dim=1, keepdim=True).values
    )
    is_im_end_after = valid & (input_ids == im_end_id) & (seq_pos > last_vis_end_pos)
    first_im_end_pos = (
        torch.where(is_im_end_after, seq_pos, torch.full_like(seq_pos, L)).min(dim=1, keepdim=True).values
    )
    special_exclude = (
        (input_ids == vision_start_id)
        | (input_ids == vision_end_id)
        | (input_ids == vision_pad_id)
        | (input_ids == image_pad_id)
        | (input_ids == im_start_id)
        | (input_ids == im_end_id)
    )
    text_mask = valid & ~special_exclude & (seq_pos > last_vis_end_pos) & (seq_pos < first_im_end_pos)
    empty_text = text_mask.sum(dim=1, keepdim=True) == 0
    fallback_text = valid & ~vis_mask & ~special_exclude
    text_mask = torch.where(empty_text, fallback_text, text_mask)
    still_empty = text_mask.sum(dim=1, keepdim=True) == 0
    text_mask = torch.where(still_empty, valid & ~vis_mask, text_mask)
    vis_denom = vis_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
    txt_denom = text_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
    c_vis = (h_fp32 * vis_mask.unsqueeze(-1).float()).sum(dim=1) / vis_denom
    c_text = (h_fp32 * text_mask.unsqueeze(-1).float()).sum(dim=1) / txt_denom
    return (c_text, c_vis)


@dataclass
class FastCompensatorConfig:
    tier: Literal["S+", "M-4L", "L-4L"] = "M-4L"
    mode: Literal[
        "dual_gated", "dual_gated_e2e", "ungated", "single_contact_gated", "linear_same_input", "proprio_only"
    ] = "ungated"
    use_wrist_vis: bool = True
    vlm_dim: int = 2560
    vis_dim: Optional[int] = None
    num_vis_tokens: int = 64
    cond_in_dim: int = 39
    ctx_direct_proj: bool = False
    max_horizon: int = 16
    d_cond: int = 128
    p_ctx_drop: float = 0.0
    p_proprio_drop: float = 0.0
    p_vis_tok_drop: float = 0.0
    attn_drop: float = 0.1
    ffn_drop: float = 0.1
    zero_dm_hist: bool = False
    zero_c_vis: bool = False
    zero_vlm_ctx: bool = False
    use_plan_kv: bool = False
    plan_dim: int = 7
    plan_kv_mode: Literal["legacy_full", "bounded_local_delta", "bounded_local_raw"] = "legacy_full"
    plan_window_back: int = 1
    plan_window_fwd: int = 2
    plan_kv_beta_init: float = 0.05
    p_plan_drop: float = 0.0
    p_live_delta_drop: float = 0.0
    use_gripper_head: bool = False
    gripper_kappa: float = 2.5
    vis_bottleneck_rank: int = 0
    visual_readout_mode: Literal[
        "live_kv", "anchor_kv", "rcwr_contrast", "riper_paired", "regime_split_gated"
    ] = "live_kv"
    role_attn_mask: bool = False
    free_bound_std: Optional[Union[Tuple[float, ...], Tuple[Tuple[float, ...], ...]]] = None
    detach_gate_in_mix: bool = False
    cross_attn_drop: Optional[float] = None
    paired_gain_init: float = 0.09975048911968513
    paired_gain_lr_mult: float = 1.0
    soft_rms_delta_ca: bool = False
    soft_rms_eps: float = 0.1
    dynamic_alpha_tanh: bool = False
    additive_plan_kv: bool = False
    dynamic_alpha_sigmoid: bool = False
    dynamic_alpha_rank: int = 8
    use_motion_shortfall: bool = False
    shortfall_mode: Literal["motion_delta", "cmd_prev_plan"] = "motion_delta"
    num_r1_queries: int = 1
    use_fourier_pos: bool = False
    use_cond_resmlp: bool = False
    use_final_adaln: bool = False

    def resolved_dims(self) -> Tuple[int, int, int, int, int]:
        if self.tier == "S+":
            return (2, 256, 4, 704, 64)
        if self.tier == "M-4L":
            return (4, 384, 6, 1024, 96)
        if self.tier == "L-4L":
            return (4, 512, 8, 1408, 128)
        raise ValueError(f"Unknown capacity tier: {self.tier}")


class SwiGLU(nn.Module):

    def __init__(self, d_model: int, hidden_dim: int, drop: float = 0.1) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim)
        self.w_down = nn.Linear(hidden_dim, d_model)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class _CondResBlock(nn.Module):

    def __init__(self, d_cond: int, drop: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_cond)
        self.fc1 = nn.Linear(d_cond, d_cond)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(d_cond, d_cond)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc2(self.drop(F.silu(self.fc1(self.norm(x))))))


def _live_mask(num_queries, device=None):
    mask = torch.ones((1, num_queries, 1), device=device, dtype=torch.float32)
    mask[:, 1:2, :] = 0.0
    return mask


class AdaLNZeroDecoderBlock(nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_hidden: int,
        d_cond: int = 128,
        attn_drop: float = 0.1,
        ffn_drop: float = 0.1,
        gate_bias_init: float = 0.1,
        paired_cross_attn: bool = False,
        regime_split_gated: bool = False,
        bounded_plan_kv: bool = False,
        plan_kv_beta_init: float = 0.05,
        p_live_delta_drop: float = 0.0,
        cross_attn_drop: Optional[float] = None,
        paired_gain_init: float = 0.09975048911968513,
        soft_rms_delta_ca: bool = False,
        soft_rms_eps: float = 0.1,
        dynamic_alpha_tanh: bool = False,
        dynamic_alpha_sigmoid: bool = False,
        dynamic_alpha_rank: int = 8,
        additive_plan_kv: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.paired_cross_attn = bool(paired_cross_attn)
        self.regime_split_gated = bool(regime_split_gated)
        self.bounded_plan_kv = bool(bounded_plan_kv)
        self.p_live_delta_drop = float(p_live_delta_drop)
        self.soft_rms_delta_ca = bool(soft_rms_delta_ca)
        self.soft_rms_eps = float(soft_rms_eps)
        self.dynamic_alpha_tanh = bool(dynamic_alpha_tanh)
        self.dynamic_alpha_sigmoid = bool(dynamic_alpha_sigmoid)
        assert not (
            self.dynamic_alpha_tanh and self.dynamic_alpha_sigmoid
        ), "Choose at most one of dynamic_alpha_tanh or dynamic_alpha_sigmoid!"
        self.additive_plan_kv = bool(additive_plan_kv)
        assert self.soft_rms_eps > 0.0, f"soft_rms_eps must be > 0, got {self.soft_rms_eps}"
        assert 0.0 <= self.p_live_delta_drop < 1.0, f"Invalid p_live_delta_drop={self.p_live_delta_drop}"
        assert not (
            self.regime_split_gated and (not self.paired_cross_attn)
        ), "regime_split_gated=True requires paired_cross_attn=True!"
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=attn_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm_kv = nn.LayerNorm(d_model)
        if self.paired_cross_attn:
            ca_drop = 0.0 if cross_attn_drop is None else float(cross_attn_drop)
            assert ca_drop == 0.0, f"paired_cross_attn requires cross_attn_drop==0.0, got {ca_drop}!"
        else:
            ca_drop = float(attn_drop if cross_attn_drop is None else cross_attn_drop)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=ca_drop, batch_first=True)
        if self.regime_split_gated:
            if self.dynamic_alpha_tanh:
                self.paired_gain_cond = nn.Linear(d_cond, d_model)
                nn.init.zeros_(self.paired_gain_cond.weight)
                nn.init.constant_(self.paired_gain_cond.bias, 0.15)
            elif self.dynamic_alpha_sigmoid:
                a0 = float(paired_gain_init)
                assert 0.0 < a0 < 1.0, f"paired_gain_init must lie in (0, 1), got {a0}"
                logit_a0 = -2.2 if abs(a0 - 0.09975048911968513) < 1e-09 else math.log(a0 / (1.0 - a0))
                rk = max(1, int(dynamic_alpha_rank))
                self.paired_gain_down = nn.Linear(d_cond, rk)
                self.paired_gain_up = nn.Linear(rk, d_model, bias=False)
                nn.init.zeros_(self.paired_gain_up.weight)
                self.paired_gain_bias = nn.Parameter(torch.full((d_model,), logit_a0))
            else:
                a0 = float(paired_gain_init)
                assert 0.0 < a0 < 1.0, f"paired_gain_init must lie in (0, 1), got {a0}"
                logit_a0 = -2.2 if abs(a0 - 0.09975048911968513) < 1e-09 else math.log(a0 / (1.0 - a0))
                self.paired_gain_logit = nn.Parameter(torch.full((d_model,), logit_a0))
        elif self.paired_cross_attn:
            self.paired_gain = nn.Parameter(torch.ones(d_model))
        if self.bounded_plan_kv:
            if self.additive_plan_kv:
                self.norm_plan_kv = nn.LayerNorm(d_model)
                self.plan_cross_attn = nn.MultiheadAttention(
                    d_model, num_heads, dropout=ca_drop, batch_first=True
                )
                self.plan_gain_logit = nn.Parameter(torch.full((d_model,), 0.1))
            else:
                b0 = float(plan_kv_beta_init)
                assert 0.0 < b0 < 1.0, f"plan_kv_beta_init must lie in (0, 1), got {b0}"
                logit0 = math.log(b0 / (1.0 - b0))
                self.plan_gain_logit = nn.Parameter(torch.full((d_model,), logit0))
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = SwiGLU(d_model, ffn_hidden, drop=ffn_drop)
        self.adaln_proj = nn.Linear(d_cond, 9 * d_model)
        nn.init.normal_(self.adaln_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.adaln_proj.bias)
        with torch.no_grad():
            self.adaln_proj.bias[2 * d_model : 3 * d_model].fill_(gate_bias_init)
            self.adaln_proj.bias[5 * d_model : 6 * d_model].fill_(gate_bias_init)
            self.adaln_proj.bias[8 * d_model : 9 * d_model].fill_(gate_bias_init)

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(
        self,
        q: torch.Tensor,
        cond_emb: torch.Tensor,
        kv: torch.Tensor,
        sa_attn_mask: Optional[torch.Tensor] = None,
        kv_anchor: Optional[torch.Tensor] = None,
        kv_plan_local: Optional[torch.Tensor] = None,
        plan_key_padding_mask: Optional[torch.Tensor] = None,
        plan_keep_gate: Optional[torch.Tensor] = None,
        live_delta_keep_gate: Optional[torch.Tensor] = None,
        disable_plan_kv_delta: bool = False,
        override_paired_gain: Optional[float] = None,
        override_plan_gain: Optional[float] = None,
        role_live_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.adaln_proj(cond_emb).chunk(9, dim=-1)
        q_sa = self._modulate(self.norm1(q), s1, sc1)
        sa_out, _ = self.self_attn(q_sa, q_sa, q_sa, attn_mask=sa_attn_mask, need_weights=False)
        q = q + g1.unsqueeze(1) * sa_out
        q_ca = self._modulate(self.norm2(q), s2, sc2)
        if self.paired_cross_attn:
            assert kv_anchor is not None, "paired_cross_attn=True requires kv_anchor!"
            kv_anc_n = self.norm_kv(kv_anchor)
            kv_now_n = self.norm_kv(kv)
            ca_anc, _ = self.cross_attn(q_ca, kv_anc_n, kv_anc_n, need_weights=False)
            ca_now, _ = self.cross_attn(q_ca, kv_now_n, kv_now_n, need_weights=False)
            if self.regime_split_gated:
                if override_paired_gain is not None:
                    alpha = torch.full(
                        (1, 1, self.d_model),
                        float(override_paired_gain),
                        device=q_ca.device,
                        dtype=ca_anc.dtype,
                    )
                elif self.dynamic_alpha_tanh:
                    alpha = torch.tanh(self.paired_gain_cond(cond_emb)).unsqueeze(1)
                elif self.dynamic_alpha_sigmoid:
                    dyn_delta = self.paired_gain_up(F.silu(self.paired_gain_down(cond_emb))).unsqueeze(1)
                    alpha = torch.sigmoid(self.paired_gain_bias.view(1, 1, -1) + dyn_delta)
                else:
                    alpha = torch.sigmoid(self.paired_gain_logit).view(1, 1, -1)
                if role_live_mask is None:
                    role_live_mask = _live_mask(q_ca.shape[1], ca_anc.device)
                role_live_mask = role_live_mask.to(dtype=ca_anc.dtype)
                delta_ca = ca_now - ca_anc
                if self.soft_rms_delta_ca:
                    rms = torch.sqrt(delta_ca.pow(2).mean(dim=-1, keepdim=True) + self.soft_rms_eps**2)
                    delta_ca = delta_ca / rms
                if live_delta_keep_gate is not None:
                    delta_ca = delta_ca * live_delta_keep_gate.to(delta_ca.dtype)
                elif self.training and self.p_live_delta_drop > 0.0:
                    keep_ld = (
                        torch.rand(q_ca.shape[0], 1, 1, device=q_ca.device) >= self.p_live_delta_drop
                    ).to(delta_ca.dtype)
                    delta_ca = delta_ca * keep_ld
                ca_out = ca_anc + role_live_mask * alpha * delta_ca
            else:
                g_pair = (
                    torch.full(
                        (1, 1, self.d_model),
                        float(override_paired_gain),
                        device=q_ca.device,
                        dtype=ca_anc.dtype,
                    )
                    if override_paired_gain is not None
                    else self.paired_gain.view(1, 1, -1)
                )
                ca_out = ca_anc + g_pair * (ca_now - ca_anc)
        else:
            kv_norm = self.norm_kv(kv)
            ca_out, _ = self.cross_attn(q_ca, kv_norm, kv_norm, need_weights=False)
        if self.bounded_plan_kv and kv_plan_local is not None and (not disable_plan_kv_delta):
            if self.additive_plan_kv:
                kv_p_n = self.norm_plan_kv(kv_plan_local)
                ca_plan, _ = self.plan_cross_attn(
                    q_ca, kv_p_n, kv_p_n, key_padding_mask=plan_key_padding_mask, need_weights=False
                )
                beta = (
                    torch.full(
                        (1, 1, self.d_model),
                        float(override_plan_gain),
                        device=q_ca.device,
                        dtype=ca_out.dtype,
                    )
                    if override_plan_gain is not None
                    else torch.tanh(self.plan_gain_logit).view(1, 1, -1)
                )
                w_p = beta * plan_keep_gate.to(beta.dtype) if plan_keep_gate is not None else beta
                ca_out = ca_out + w_p * ca_plan
            else:
                kv_p_n = self.norm_kv(kv_plan_local)
                ca_plan, _ = self.cross_attn(
                    q_ca, kv_p_n, kv_p_n, key_padding_mask=plan_key_padding_mask, need_weights=False
                )
                beta = (
                    torch.full(
                        (1, 1, self.d_model),
                        float(override_plan_gain),
                        device=q_ca.device,
                        dtype=ca_out.dtype,
                    )
                    if override_plan_gain is not None
                    else torch.sigmoid(self.plan_gain_logit).view(1, 1, -1)
                )
                w_p = beta * plan_keep_gate.to(beta.dtype) if plan_keep_gate is not None else beta
                ca_out = ca_out + w_p * (ca_plan - ca_out)
        q = q + g2.unsqueeze(1) * ca_out
        q_ff = self._modulate(self.norm3(q), s3, sc3)
        q = q + g3.unsqueeze(1) * self.ffn(q_ff)
        return q


class FastCompensator(nn.Module):

    def __init__(self, cfg: FastCompensatorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        num_layers, d_model, num_heads, ffn_hidden, ctx_bot = cfg.resolved_dims()
        self.d_model = d_model
        self.vis_dim = int(cfg.vis_dim) if cfg.vis_dim is not None else int(cfg.vlm_dim)
        self.mode = cfg.mode
        self.use_wrist_vis = bool(cfg.use_wrist_vis) and self.mode != "proprio_only"
        self.visual_readout_mode = str(cfg.visual_readout_mode)
        self.vis_bottleneck_rank = int(cfg.vis_bottleneck_rank)
        assert self.visual_readout_mode in (
            "live_kv",
            "anchor_kv",
            "rcwr_contrast",
            "riper_paired",
            "regime_split_gated",
        ), f"Unsupported visual_readout_mode: {self.visual_readout_mode}"
        assert (
            self.vis_bottleneck_rank >= 0
        ), f"vis_bottleneck_rank must be >= 0, got {self.vis_bottleneck_rank}"
        if not self.use_wrist_vis and self.visual_readout_mode in ("rcwr_contrast", "riper_paired"):
            raise ValueError(f"visual_readout_mode='{self.visual_readout_mode}' requires use_wrist_vis=True!")
        if self.visual_readout_mode in ("rcwr_contrast", "riper_paired", "regime_split_gated"):
            assert (
                float(cfg.p_vis_tok_drop) == 0.0
            ), f"visual_readout_mode='{self.visual_readout_mode}' requires p_vis_tok_drop=0.0 to guarantee exact zero delta when V_t==V_a!"
        if self.mode == "linear_same_input":
            assert (
                self.use_wrist_vis
            ), "linear_same_input requires use_wrist_vis=True (fail fast before eval!)."
            assert (
                self.visual_readout_mode == "live_kv"
            ), "linear_same_input supports visual_readout_mode='live_kv' only!"
            assert not cfg.use_gripper_head, "linear_same_input does not support use_gripper_head!"
            assert not cfg.role_attn_mask, "linear_same_input does not support role_attn_mask!"
            assert cfg.free_bound_std is None, "linear_same_input does not support free_bound_std!"
            assert self.vis_bottleneck_rank == 0, "linear_same_input does not support vis_bottleneck_rank!"
            assert not cfg.use_plan_kv, "linear_same_input does not support use_plan_kv!"
            assert (
                cfg.p_vis_tok_drop == 0.0 and cfg.p_ctx_drop == 0.0 and (cfg.p_proprio_drop == 0.0)
            ), "linear_same_input requires structured dropouts == 0.0!"
            self.lin_vis_proj = nn.Linear(self.vis_dim, d_model, bias=False)
            self.lin_ct_proj = nn.Linear(cfg.vlm_dim, d_model, bias=False)
            self.lin_cv_proj = nn.Linear(cfg.vlm_dim, d_model, bias=False)
            in_dim = d_model * 3 + cfg.cond_in_dim + cfg.max_horizon
            self.linear_head = nn.Linear(in_dim, 6)
            nn.init.zeros_(self.linear_head.weight)
            nn.init.zeros_(self.linear_head.bias)
            return
        if cfg.ctx_direct_proj:
            self.c_text_proj = nn.Sequential(nn.LayerNorm(cfg.vlm_dim), nn.Linear(cfg.vlm_dim, d_model))
            self.c_vis_proj = nn.Sequential(nn.LayerNorm(cfg.vlm_dim), nn.Linear(cfg.vlm_dim, d_model))
        else:
            self.c_text_proj = nn.Sequential(
                nn.LayerNorm(cfg.vlm_dim),
                nn.Linear(cfg.vlm_dim, ctx_bot),
                nn.SiLU(),
                nn.Linear(ctx_bot, d_model),
            )
            self.c_vis_proj = nn.Sequential(
                nn.LayerNorm(cfg.vlm_dim),
                nn.Linear(cfg.vlm_dim, ctx_bot),
                nn.SiLU(),
                nn.Linear(ctx_bot, d_model),
            )
        self.ctx_type_emb = nn.Parameter(torch.zeros(1, 2, d_model))
        nn.init.normal_(self.ctx_type_emb, std=0.02)
        if self.use_wrist_vis:
            self.vis_norm = nn.LayerNorm(self.vis_dim)
            if self.vis_bottleneck_rank > 0:
                self.vis_down = nn.Linear(self.vis_dim, self.vis_bottleneck_rank, bias=False)
                self.vis_up = nn.Linear(self.vis_bottleneck_rank, d_model, bias=True)
            else:
                self.vis_proj = nn.Linear(self.vis_dim, d_model)
            self.vis_pos_emb = nn.Parameter(torch.zeros(1, cfg.num_vis_tokens, d_model))
            nn.init.normal_(self.vis_pos_emb, std=0.02)
            if cfg.use_fourier_pos:
                gs = int(round(math.sqrt(int(cfg.num_vis_tokens))))
                assert gs * gs == int(
                    cfg.num_vis_tokens
                ), f"use_fourier_pos requires square num_vis_tokens, got {cfg.num_vis_tokens}"
                coords = torch.linspace(-1.0, 1.0, gs)
                gy, gx = torch.meshgrid(coords, coords, indexing="ij")
                feats = [gx, gy]
                for freq in (1.0, 2.0, 4.0):
                    feats.extend(
                        [
                            torch.sin(math.pi * freq * gx),
                            torch.cos(math.pi * freq * gx),
                            torch.sin(math.pi * freq * gy),
                            torch.cos(math.pi * freq * gy),
                        ]
                    )
                phi = torch.stack(feats, dim=-1).reshape(1, cfg.num_vis_tokens, -1)
                self.register_buffer("fourier_pos_phi", phi, persistent=True)
                self.fourier_pos_proj = nn.Linear(phi.shape[-1], d_model, bias=False)
                self.fourier_pos_gamma = nn.Parameter(torch.zeros(()))
            if self.visual_readout_mode == "rcwr_contrast":
                self.rcwr_gamma = nn.Parameter(torch.zeros(()))
        if cfg.use_plan_kv:
            H = int(cfg.max_horizon)
            self.plan_proj = nn.Linear(int(cfg.plan_dim), d_model)
            self.plan_rel_emb = nn.Embedding(2 * H - 1, d_model)
            self.plan_type_emb = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.plan_rel_emb.weight, std=0.02)
            nn.init.normal_(self.plan_type_emb, std=0.02)
        cond_eff_in_dim = int(cfg.cond_in_dim) + (7 if cfg.use_motion_shortfall else 0)
        self.cond_in_proj = nn.Linear(cond_eff_in_dim, cfg.d_cond)
        self.step_emb = nn.Embedding(cfg.max_horizon, cfg.d_cond)
        if getattr(cfg, "use_cond_resmlp", False):
            self.cond_mlp = nn.Sequential(
                _CondResBlock(cfg.d_cond, drop=float(cfg.ffn_drop)),
                _CondResBlock(cfg.d_cond, drop=float(cfg.ffn_drop)),
                nn.LayerNorm(cfg.d_cond),
            )
        else:
            self.cond_mlp = nn.Sequential(nn.SiLU(), nn.Linear(cfg.d_cond, cfg.d_cond), nn.SiLU())
        self.num_r1_queries = max(1, int(cfg.num_r1_queries))
        self.idx_q = 0
        self.idx_r0 = 1
        self.idx_r1_start = 2
        self.idx_r1_end = 2 + self.num_r1_queries
        self.idx_g: Optional[int] = self.idx_r1_end if cfg.use_gripper_head else None
        num_queries = self.idx_r1_end + (1 if cfg.use_gripper_head else 0)
        self.readout_queries = nn.Parameter(torch.zeros(1, num_queries, d_model))
        nn.init.normal_(self.readout_queries, std=0.02)
        if self.num_r1_queries > 1:
            self.r1_pool_score = nn.Linear(d_model, 1, bias=False)
        want_r0_sa_isolation = self.visual_readout_mode == "regime_split_gated"
        is_regime_split = self.use_wrist_vis and want_r0_sa_isolation
        is_paired = self.use_wrist_vis and self.visual_readout_mode in ("riper_paired", "regime_split_gated")
        self.register_buffer("role_live_mask", _live_mask(num_queries) if is_regime_split else None, persistent=False)
        if cfg.role_attn_mask or want_r0_sa_isolation:
            rm = torch.zeros((num_queries, num_queries), dtype=torch.bool)
            if cfg.role_attn_mask:
                rm.fill_(True)
                rm[0, 0] = False
                rm[1, 0] = False
                rm[1, 1] = False
                for r in range(self.idx_r1_start, self.idx_r1_end):
                    rm[r, 0] = False
                    rm[r, self.idx_r1_start : self.idx_r1_end] = False
                if self.idx_g is not None:
                    rm[self.idx_g, 0] = False
                    rm[self.idx_g, self.idx_g] = False
            if want_r0_sa_isolation and num_queries > 1:
                rm[1, :] = True
                rm[1, 1] = False
                if self.idx_g is not None:
                    rm[: self.idx_g, self.idx_g] = True
            self.register_buffer("role_sa_mask", rm, persistent=True)
        else:
            self.register_buffer("role_sa_mask", None, persistent=False)
        if cfg.free_bound_std is not None:
            fb = torch.tensor(cfg.free_bound_std, dtype=torch.float32)
            valid_shape = (
                fb.ndim == 1
                and fb.shape == (6,)
                or (fb.ndim == 2 and fb.shape[0] >= 1 and (fb.shape[1] == 6))
            )
            assert (
                valid_shape and bool((fb > 0.0).all()) and bool(torch.isfinite(fb).all())
            ), f"free_bound_std must be shape (6,) or (R, 6) of strictly positive finite floats, got shape={tuple(fb.shape)}"
            self.register_buffer("free_bound_std_t", fb, persistent=True)
        else:
            self.register_buffer("free_bound_std_t", None, persistent=False)
        is_bounded_plan_kv = bool(cfg.use_plan_kv) and str(cfg.plan_kv_mode) in (
            "bounded_local_delta",
            "bounded_local_raw",
        )
        self.is_bounded_plan_kv = is_bounded_plan_kv
        assert str(cfg.plan_kv_mode) in (
            "legacy_full",
            "bounded_local_delta",
            "bounded_local_raw",
        ), f"Unsupported plan_kv_mode: {cfg.plan_kv_mode}"
        assert 0.0 <= float(cfg.p_plan_drop) < 1.0, f"Invalid p_plan_drop={cfg.p_plan_drop}"
        self.blocks = nn.ModuleList(
            [
                AdaLNZeroDecoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_hidden=ffn_hidden,
                    d_cond=cfg.d_cond,
                    attn_drop=cfg.attn_drop,
                    ffn_drop=cfg.ffn_drop,
                    paired_cross_attn=is_paired,
                    regime_split_gated=is_regime_split,
                    bounded_plan_kv=is_bounded_plan_kv,
                    plan_kv_beta_init=float(cfg.plan_kv_beta_init),
                    p_live_delta_drop=float(cfg.p_live_delta_drop),
                    cross_attn_drop=cfg.cross_attn_drop,
                    paired_gain_init=float(cfg.paired_gain_init),
                    soft_rms_delta_ca=bool(cfg.soft_rms_delta_ca),
                    soft_rms_eps=float(cfg.soft_rms_eps),
                    dynamic_alpha_tanh=bool(cfg.dynamic_alpha_tanh),
                    dynamic_alpha_sigmoid=bool(cfg.dynamic_alpha_sigmoid),
                    dynamic_alpha_rank=int(cfg.dynamic_alpha_rank),
                    additive_plan_kv=bool(cfg.additive_plan_kv),
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        if getattr(cfg, "use_final_adaln", False):
            self.out_adaln = nn.Linear(cfg.d_cond, 2 * num_queries * d_model)
            nn.init.zeros_(self.out_adaln.weight)
            nn.init.zeros_(self.out_adaln.bias)
        self.head_q = nn.Linear(d_model, 1)
        self.head_r0 = nn.Linear(d_model, 6)
        self.head_r1 = nn.Linear(d_model, 6)
        nn.init.zeros_(self.head_r0.weight)
        nn.init.zeros_(self.head_r0.bias)
        nn.init.zeros_(self.head_r1.weight)
        nn.init.zeros_(self.head_r1.bias)
        if cfg.use_gripper_head:
            self.head_g = nn.Linear(d_model, 1)
            nn.init.zeros_(self.head_g.weight)
            nn.init.zeros_(self.head_g.bias)

    def _apply_structured_dropouts(
        self,
        cond_39d: torch.Tensor,
        ctx_tokens: torch.Tensor,
        vis_tokens: Optional[torch.Tensor],
        scale_vis_drop: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        B = cond_39d.shape[0]
        device = cond_39d.device
        keep_prop_bool = torch.ones((B,), device=device, dtype=torch.bool)
        if not self.training:
            return (cond_39d, ctx_tokens, vis_tokens, keep_prop_bool)
        if self.cfg.p_proprio_drop > 0.0:
            keep_prop_bool = torch.rand(B, device=device) >= self.cfg.p_proprio_drop
            cond_39d = cond_39d.clone()
            cond_39d[:, 9:33] = cond_39d[:, 9:33] * keep_prop_bool.float().unsqueeze(-1)
        if self.cfg.p_ctx_drop > 0.0:
            keep_ctx = (torch.rand(B, 1, 1, device=device) >= self.cfg.p_ctx_drop).float()
            ctx_tokens = ctx_tokens * keep_ctx
        if vis_tokens is not None and self.cfg.p_vis_tok_drop > 0.0:
            p = self.cfg.p_vis_tok_drop
            keep_v = (torch.rand(B, vis_tokens.shape[1], 1, device=device) >= p).float()
            if scale_vis_drop and p < 1.0:
                keep_v = keep_v / (1.0 - p)
            vis_tokens = vis_tokens * keep_v
        return (cond_39d, ctx_tokens, vis_tokens, keep_prop_bool)

    def _vis_pos_total(self) -> torch.Tensor:
        if getattr(self.cfg, "use_fourier_pos", False):
            return self.vis_pos_emb + self.fourier_pos_gamma * self.fourier_pos_proj(self.fourier_pos_phi)
        return self.vis_pos_emb

    def project_vis_tokens(self, v: torch.Tensor) -> torch.Tensor:
        assert (
            v.ndim == 3 and v.shape[1] == self.cfg.num_vis_tokens and (v.shape[2] == self.vis_dim)
        ), f"Wrist token shape mismatch: got {tuple(v.shape)}, expected (*, {self.cfg.num_vis_tokens}, {self.vis_dim})!"
        x = self.vis_norm(v.float())
        if self.vis_bottleneck_rank > 0:
            return self.vis_up(self.vis_down(x))
        return self.vis_proj(x)

    def _build_cond_emb(
        self,
        cond_f: torch.Tensor,
        h_idx: torch.Tensor,
        plan_f: Optional[torch.Tensor] = None,
        obs_step_h: Optional[torch.Tensor] = None,
        keep_prop_mask: Optional[torch.Tensor] = None,
        *,
        device_h_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = cond_f.shape[0]
        H = int(self.cfg.max_horizon)
        device = cond_f.device
        if device_h_idx is None:
            device_h_idx = h_idx.to(device=device, non_blocking=True)
        if self.cfg.use_motion_shortfall:
            assert plan_f is not None
            if obs_step_h is not None and obs_step_h.device != h_idx.device:
                h_idx = device_h_idx
            obs_h = h_idx if obs_step_h is None else obs_step_h.long().to(device=h_idx.device)
            if obs_h.shape != (B,):
                raise ValueError(f"obs_step_h must have shape ({B},), got {tuple(obs_h.shape)}")
            out_of_range, future = torch.stack((
                ((obs_h < 0) | (obs_h >= H)).any(), (obs_h > h_idx).any()
            )).tolist()
            if out_of_range:
                raise ValueError(f"obs_step_h out of range [0, {H - 1}]!")
            if future:
                raise ValueError("Causal violation: obs_step_h > step_h!")
            obs_h = device_h_idx if obs_h is h_idx else obs_h.to(device=device, non_blocking=True)
            b_idx_sf = torch.arange(B, device=device)
            prev_idx = (obs_h - 1).clamp_min(0)
            prev_plan = plan_f[b_idx_sf, prev_idx, :6]
            kp = (
                torch.ones((B,), device=device, dtype=torch.bool)
                if keep_prop_mask is None
                else keep_prop_mask
            )
            avail = (obs_h >= 1) & kp
            if self.cfg.zero_dm_hist:
                avail = torch.zeros_like(avail)
            if self.cfg.shortfall_mode == "motion_delta":
                sf = 2.0 * torch.tanh((cond_f[:, 27:33] - prev_plan) / 2.0)
            elif self.cfg.shortfall_mode == "cmd_prev_plan":
                sf = 2.0 * torch.tanh(prev_plan / 2.0)
            else:
                raise ValueError(f"Unsupported shortfall_mode: {self.cfg.shortfall_mode}")
            avail_f = avail.to(cond_f.dtype).unsqueeze(-1)
            cond_in = torch.cat([cond_f, sf * avail_f, avail_f], dim=-1)
        else:
            cond_in = cond_f
        return self.cond_mlp(self.cond_in_proj(cond_in) + self.step_emb(device_h_idx))

    def forward(
        self,
        vis_tokens: Optional[torch.Tensor],
        c_text: torch.Tensor,
        c_vis: torch.Tensor,
        cond_39d: torch.Tensor,
        step_h: torch.Tensor,
        plan_chunk_norm: Optional[torch.Tensor] = None,
        vis_anchor_tokens: Optional[torch.Tensor] = None,
        override_q_value: Optional[float] = None,
        disable_rcwr_delta: bool = False,
        disable_plan_kv_delta: bool = False,
        robot_idx: Optional[torch.Tensor] = None,
        override_paired_gain: Optional[float] = None,
        override_plan_gain: Optional[float] = None,
        obs_step_h: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = cond_39d.shape[0]
        H = int(self.cfg.max_horizon)
        device = cond_39d.device
        assert cond_39d.ndim == 2 and cond_39d.shape[1] == int(
            self.cfg.cond_in_dim
        ), f"cond_39d shape mismatch: got {tuple(cond_39d.shape)}, expected ({B}, {self.cfg.cond_in_dim})!"
        h_idx = step_h.long()
        if h_idx.shape != (B,):
            raise ValueError(f"step_h must have shape ({B},), got {tuple(h_idx.shape)}")
        if bool(((h_idx < 0) | (h_idx >= H)).any()):
            raise ValueError(
                f"step_h out of valid range [0, {H - 1}]: min={int(h_idx.min())}, max={int(h_idx.max())}"
            )
        source_h_idx = h_idx
        h_idx = h_idx.to(device=device, non_blocking=True)
        cond_f = cond_39d.float()
        plan_f: Optional[torch.Tensor] = None
        if self.cfg.use_plan_kv or self.cfg.use_motion_shortfall:
            if plan_chunk_norm is None:
                raise ValueError("use_plan_kv or use_motion_shortfall requires plan_chunk_norm [B, H, 7]!")
            if plan_chunk_norm.shape != (B, H, int(self.cfg.plan_dim)):
                raise ValueError(
                    f"Expected plan_chunk_norm shape {(B, H, int(self.cfg.plan_dim))}, got {tuple(plan_chunk_norm.shape)}"
                )
            plan_f = plan_chunk_norm.float()
            if self.cfg.use_plan_kv and (not self.is_bounded_plan_kv):
                batch_idx = torch.arange(B, device=device)
                cur_plan = plan_f[batch_idx, h_idx]
                cond_f = torch.cat([cur_plan, cond_f[:, 7:]], dim=-1)
        if self.cfg.zero_dm_hist:
            cond_f = cond_f.clone()
            cond_f[:, 9:33] = 0.0
        c_text_in = torch.zeros_like(c_text, dtype=torch.float32) if self.cfg.zero_vlm_ctx else c_text.float()
        c_vis_in = (
            torch.zeros_like(c_vis, dtype=torch.float32)
            if self.cfg.zero_c_vis or self.cfg.zero_vlm_ctx
            else c_vis.float()
        )
        if self.mode == "linear_same_input":
            assert vis_tokens is not None
            v_lin = self.lin_vis_proj(vis_tokens.float())
            ct_lin = self.lin_ct_proj(c_text_in)
            cv_lin = self.lin_cv_proj(c_vis_in)
            v_pool = v_lin.mean(dim=1)
            h_onehot = F.one_hot(h_idx, H).float()
            feat = torch.cat([v_pool, ct_lin, cv_lin, cond_f, h_onehot], dim=-1)
            r_lin = self.linear_head(feat)
            zeros_q = torch.zeros(B, device=device, dtype=torch.float32)
            ones_p = torch.ones(B, device=device, dtype=torch.float32)
            return {
                "r0_std": r_lin,
                "r1_std": r_lin,
                "q_logit": zeros_q,
                "q_prob": ones_p,
                "r_mix_std": r_lin,
            }
        c_t = self.c_text_proj(c_text_in)
        c_v = self.c_vis_proj(c_vis_in)
        ctx_tokens = torch.stack([c_t, c_v], dim=1) + self.ctx_type_emb
        v_live_proj: Optional[torch.Tensor] = None
        v_anc_proj: Optional[torch.Tensor] = None
        dv_vis: Optional[torch.Tensor] = None
        v_kv_main: Optional[torch.Tensor] = None
        v_kv_anc: Optional[torch.Tensor] = None
        if self.use_wrist_vis:
            v_pos = self._vis_pos_total()
            if self.visual_readout_mode == "live_kv":
                assert vis_tokens is not None
                v_live_proj = self.project_vis_tokens(vis_tokens)
                v_kv_main = v_live_proj + v_pos
            elif self.visual_readout_mode == "anchor_kv":
                assert (
                    vis_anchor_tokens is not None
                ), "visual_readout_mode='anchor_kv' strictly requires vis_anchor_tokens (no silent live fallback)!"
                v_anc_proj = self.project_vis_tokens(vis_anchor_tokens)
                v_kv_main = v_anc_proj + v_pos
            elif self.visual_readout_mode == "rcwr_contrast":
                assert (
                    vis_tokens is not None and vis_anchor_tokens is not None
                ), "rcwr_contrast requires BOTH vis_tokens (current) and vis_anchor_tokens (chunk anchor)!"
                v_anc_proj = self.project_vis_tokens(vis_anchor_tokens)
                v_live_proj = self.project_vis_tokens(vis_tokens)
                dv_vis = v_live_proj - v_anc_proj
                v_kv_main = v_anc_proj + v_pos
            elif self.visual_readout_mode in ("riper_paired", "regime_split_gated"):
                assert (
                    vis_tokens is not None and vis_anchor_tokens is not None
                ), f"{self.visual_readout_mode} requires BOTH vis_tokens (current) and vis_anchor_tokens (chunk anchor)!"
                v_anc_proj = self.project_vis_tokens(vis_anchor_tokens)
                v_live_proj = self.project_vis_tokens(vis_tokens)
                v_kv_anc = v_anc_proj + v_pos
                v_kv_main = v_live_proj + v_pos
            else:
                raise ValueError(f"Unknown visual_readout_mode: {self.visual_readout_mode}")
        cond_f, ctx_tokens, v_kv_main, keep_prop_mask = self._apply_structured_dropouts(
            cond_f, ctx_tokens, v_kv_main, scale_vis_drop=False
        )
        cond_emb = self._build_cond_emb(
            cond_f=cond_f,
            h_idx=source_h_idx,
            plan_f=plan_f,
            obs_step_h=None if obs_step_h is step_h else obs_step_h,
            keep_prop_mask=keep_prop_mask,
            device_h_idx=h_idx,
        )
        plan_tok: Optional[torch.Tensor] = None
        kv_plan_local: Optional[torch.Tensor] = None
        plan_kpm: Optional[torch.Tensor] = None
        plan_keep_gate: Optional[torch.Tensor] = None
        if self.cfg.use_plan_kv:
            assert plan_f is not None
            j = torch.arange(H, device=device)
            rel_idx = j[None, :] - h_idx[:, None] + (H - 1)
            if self.is_bounded_plan_kv:
                if str(self.cfg.plan_kv_mode) == "bounded_local_delta":
                    b_idx = torch.arange(B, device=device)
                    p_in = plan_f - plan_f[b_idx, h_idx].unsqueeze(1)
                else:
                    p_in = plan_f
                kv_plan_local = self.plan_proj(p_in) + self.plan_rel_emb(rel_idx) + self.plan_type_emb
                w_b = max(0, int(self.cfg.plan_window_back))
                w_f = max(0, int(self.cfg.plan_window_fwd))
                plan_kpm = (j[None, :] < h_idx[:, None] - w_b) | (j[None, :] > h_idx[:, None] + w_f)
                if self.training and float(self.cfg.p_plan_drop) > 0.0:
                    p_d = float(self.cfg.p_plan_drop)
                    plan_keep_gate = (torch.rand(B, 1, 1, device=device) >= p_d).float()
            else:
                plan_tok = self.plan_proj(plan_f) + self.plan_rel_emb(rel_idx) + self.plan_type_emb
        live_delta_keep_gate: Optional[torch.Tensor] = None
        if (
            self.training
            and self.use_wrist_vis
            and (self.visual_readout_mode == "regime_split_gated")
            and (float(self.cfg.p_live_delta_drop) > 0.0)
        ):
            live_delta_keep_gate = (
                torch.rand(B, 1, 1, device=device) >= float(self.cfg.p_live_delta_drop)
            ).float()
        kv_parts = []
        if v_kv_main is not None:
            kv_parts.append(v_kv_main)
        if plan_tok is not None:
            kv_parts.append(plan_tok)
        kv_parts.append(ctx_tokens)
        kv = torch.cat(kv_parts, dim=1)
        kv_anc: Optional[torch.Tensor] = None
        if self.use_wrist_vis and self.visual_readout_mode in ("riper_paired", "regime_split_gated"):
            assert v_kv_anc is not None
            anc_parts = [v_kv_anc]
            if plan_tok is not None:
                anc_parts.append(plan_tok)
            anc_parts.append(ctx_tokens)
            kv_anc = torch.cat(anc_parts, dim=1)
        q = self.readout_queries.expand(B, -1, -1)
        sa_mask = self.role_sa_mask
        if self.training and sa_mask is not None and sa_mask.dtype == torch.bool and not torch.is_autocast_enabled():
            sa_mask = torch.zeros_like(sa_mask, dtype=q.dtype).masked_fill_(sa_mask, float("-inf"))
        for blk in self.blocks:
            q = blk(
                q,
                cond_emb=cond_emb,
                kv=kv,
                sa_attn_mask=sa_mask,
                role_live_mask=self.role_live_mask,
                kv_anchor=kv_anc,
                kv_plan_local=kv_plan_local,
                plan_key_padding_mask=plan_kpm,
                plan_keep_gate=plan_keep_gate,
                live_delta_keep_gate=live_delta_keep_gate,
                disable_plan_kv_delta=disable_plan_kv_delta,
                override_paired_gain=override_paired_gain,
                override_plan_gain=override_plan_gain,
            )
        q = self.out_norm(q)
        if getattr(self.cfg, "use_final_adaln", False):
            sh_f, sc_f = self.out_adaln(cond_emb).view(B, q.shape[1], 2, self.d_model).unbind(dim=2)
            q = q * (1.0 + sc_f) + sh_f
        z_q, z_0 = (q[:, self.idx_q], q[:, self.idx_r0])
        if self.num_r1_queries > 1:
            z1_all = q[:, self.idx_r1_start : self.idx_r1_end]
            pi_r1 = torch.softmax(self.r1_pool_score(z1_all).squeeze(-1), dim=-1)
            z_1 = torch.einsum("bm,bmd->bd", pi_r1, z1_all)
        else:
            z_1 = q[:, self.idx_r1_start]
        q_base_logit = self.head_q(z_q).squeeze(-1)
        q_delta_logit = torch.zeros_like(q_base_logit)
        contrast_l1: Optional[torch.Tensor] = None
        if self.use_wrist_vis and self.visual_readout_mode == "rcwr_contrast":
            assert v_kv_main is not None and dv_vis is not None
            keys_a = F.layer_norm(v_kv_main.float(), (self.d_model,))
            scale = 1.0 / math.sqrt(float(self.d_model))
            a0 = torch.softmax(torch.einsum("bd,bnd->bn", z_0, keys_a) * scale, dim=-1)
            a1 = torch.softmax(torch.einsum("bd,bnd->bn", z_1, keys_a) * scale, dim=-1)
            w_contrast = a1 - a0
            delta_vis = torch.einsum("bn,bnd->bd", w_contrast, dv_vis)
            contrast_l1 = w_contrast.abs().sum(dim=-1)
            if not disable_rcwr_delta:
                q_delta_logit = self.rcwr_gamma * (z_q * delta_vis).sum(dim=-1) * scale
        q_logit = q_base_logit + q_delta_logit
        q_prob = torch.sigmoid(q_logit)
        if override_q_value is not None:
            q_ov = float(override_q_value)
            assert (
                math.isfinite(q_ov) and 0.0 <= q_ov <= 1.0
            ), f"override_q_value must be finite in [0.0, 1.0], got {override_q_value}!"
            q_prob = torch.full_like(q_prob, q_ov)
        r0_raw = self.head_r0(z_0)
        tau0_out: Optional[torch.Tensor] = None
        if self.free_bound_std_t is not None:
            if self.free_bound_std_t.ndim == 1:
                tau0 = self.free_bound_std_t.view(1, 6)
            else:
                if robot_idx is None:
                    raise ValueError(
                        f"Per-robot free_bound_std_t (shape {tuple(self.free_bound_std_t.shape)}) requires robot_idx [B]!"
                    )
                r_idx = robot_idx.long().to(device=device)
                if r_idx.shape != (B,):
                    raise ValueError(f"robot_idx must have shape ({B},), got {tuple(r_idx.shape)}")
                if bool(((r_idx < 0) | (r_idx >= self.free_bound_std_t.shape[0])).any()):
                    raise ValueError(f"robot_idx out of bounds [0, {self.free_bound_std_t.shape[0] - 1}]!")
                tau0 = self.free_bound_std_t.index_select(0, r_idx)
            r0_std = tau0 * torch.tanh(r0_raw / tau0)
            tau0_out = tau0
        else:
            r0_std = r0_raw
        r1_std = self.head_r1(z_1)
        q_for_mix = q_prob.detach() if self.cfg.detach_gate_in_mix and self.training else q_prob
        if self.mode in ("dual_gated", "dual_gated_e2e", "proprio_only"):
            r_mix_std = (1.0 - q_for_mix).unsqueeze(-1) * r0_std + q_for_mix.unsqueeze(-1) * r1_std
        elif self.mode == "ungated":
            r_mix_std = r1_std
        elif self.mode == "single_contact_gated":
            r_mix_std = q_for_mix.unsqueeze(-1) * r1_std
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")
        out = {
            "r0_std": r0_std,
            "r0_raw_std": r0_raw,
            "r1_std": r1_std,
            "q_logit": q_logit,
            "q_base_logit": q_base_logit,
            "q_delta_logit": q_delta_logit,
            "q_prob": q_prob,
            "r_mix_std": r_mix_std,
        }
        if tau0_out is not None:
            out["free_bound_std"] = tau0_out
        if contrast_l1 is not None:
            out["contrast_l1"] = contrast_l1
        if self.cfg.use_gripper_head:
            assert self.idx_g is not None
            delta_g = self.head_g(q[:, self.idx_g]).squeeze(-1)
            g_logit = float(self.cfg.gripper_kappa) * cond_f[:, 6] + delta_g
            out["delta_g_logit"] = delta_g
            out["g_logit"] = g_logit
        return out

    def compose_command(
        self,
        b_t: torch.Tensor,
        out: Dict[str, torch.Tensor],
        sigma_tilde: torch.Tensor,
        clip_bounds: bool = True,
    ) -> torch.Tensor:
        s_t = sigma_tilde.to(device=b_t.device, dtype=torch.float32)
        if s_t.ndim == 1:
            assert s_t.shape == (6,), f"Expected 1D sigma_tilde (6,), got {tuple(s_t.shape)}"
            s_t = s_t.view(1, 6)
        else:
            assert s_t.shape == tuple(b_t.shape) or s_t.shape == (
                1,
                6,
            ), f"Expected 2D sigma_tilde matching b_t {tuple(b_t.shape)}, got {tuple(s_t.shape)}"
        delta_cmd = out["r_mix_std"].float() * s_t
        u_hat = b_t.float() + delta_cmd
        if clip_bounds:
            u_hat = u_hat.clamp(-1.0, 1.0)
        return u_hat

    def param_groups_decoupled_wd(self, lr: float, weight_decay: float = 0.05) -> list:
        decay_params, no_decay_params, gain_params = ([], [], [])
        gain_mult = float(getattr(self.cfg, "paired_gain_lr_mult", 1.0))
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if gain_mult != 1.0 and (name.endswith("paired_gain_logit") or name.endswith("paired_gain_bias")):
                gain_params.append(p)
            elif (
                p.ndim < 2
                or "norm" in name
                or "emb" in name
                or ("queries" in name)
                or ("head_r0" in name)
                or ("head_r1" in name)
                or ("head_q" in name)
                or ("head_g" in name)
                or ("linear_head" in name)
                or ("rcwr_gamma" in name)
                or ("fourier_pos_gamma" in name)
                or name.endswith("paired_gain_logit")
                or name.endswith("paired_gain_bias")
                or ("plan_gain" in name)
            ):
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        groups = [
            {"params": decay_params, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay_params, "lr": lr, "weight_decay": 0.0},
        ]
        if gain_params:
            groups.append({"params": gain_params, "lr": lr * gain_mult, "weight_decay": 0.0})
        return groups


def compute_stage2_fast_loss(
    out: Dict[str, torch.Tensor],
    r_target_std: torch.Tensor,
    z_star: torch.Tensor,
    w_valid: torch.Tensor,
    mode: str,
    lambda_q: float = 0.05,
    lambda_branch: float = 0.0,
    g_demo: Optional[torch.Tensor] = None,
    g_valid: Optional[torch.Tensor] = None,
    lambda_g: float = 0.0,
    lambda_z_weight: float = 0.0,
    training_step: Optional[tuple[int, int]] = None,
    *,
    _training_checks: Optional[list[torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    B = r_target_std.shape[0]
    assert r_target_std.shape == (B, 6), f"Bad r_target_std shape: {tuple(r_target_std.shape)}"
    assert z_star.shape == (B,), f"Bad z_star shape: {tuple(z_star.shape)}"
    assert w_valid.shape == (B,), f"Bad w_valid shape: {tuple(w_valid.shape)}"
    assert out["r_mix_std"].shape == (B, 6), f"Bad r_mix_std shape: {tuple(out['r_mix_std'].shape)}"
    assert out["q_logit"].shape == (B,), f"Bad q_logit shape: {tuple(out['q_logit'].shape)}"
    w = w_valid.float()
    valid_mask = w > 0.0
    checks = [
        torch.isfinite(w).all() & ((w >= 0.0) & (w <= 1.0)).all(),
        ((~valid_mask[:, None]) | torch.isfinite(r_target_std)).all(),
        ((~valid_mask) | torch.isfinite(z_star)).all(),
    ]
    denom = w.sum().clamp(min=1.0)
    z = torch.where(valid_mask, z_star.float(), torch.zeros_like(z_star.float())).clamp(0.0, 1.0)
    r_tar = torch.where(
        valid_mask.unsqueeze(-1), r_target_std.float(), torch.zeros_like(r_target_std.float())
    )
    lz = float(lambda_z_weight)
    assert math.isfinite(lz) and lz >= 0.0, f"Invalid lambda_z_weight={lambda_z_weight}"
    w_res = w * (1.0 + lz * z) if lz > 0.0 else w
    denom_res = w_res.sum().clamp(min=1.0)
    loss_branch = torch.zeros((), device=r_tar.device, dtype=torch.float32)
    if mode in ("dual_gated", "proprio_only"):
        mse0 = ((out["r0_std"].float() - r_tar) ** 2).mean(dim=-1)
        mse1 = ((out["r1_std"].float() - r_tar) ** 2).mean(dim=-1)
        res_per_sample = (1.0 - z) * mse0 + z * mse1
        loss_res = (w_res * res_per_sample).sum() / denom_res
        bce = F.binary_cross_entropy_with_logits(out["q_logit"].float(), z, reduction="none")
        loss_gate = (w * bce).sum() / denom
        total = loss_res + lambda_q * loss_gate
    elif mode == "dual_gated_e2e":
        mse_mix = ((out["r_mix_std"].float() - r_tar) ** 2).mean(dim=-1)
        loss_res = (w_res * mse_mix).sum() / denom_res
        total = loss_res
        if lambda_branch > 0.0:
            if "free_bound_std" in out:
                tau0 = out["free_bound_std"].float().detach()
                r0_tar = torch.clamp(r_tar, min=-0.95 * tau0, max=0.95 * tau0)
            else:
                r0_tar = r_tar
            mse0 = ((out["r0_std"].float() - r0_tar) ** 2).mean(dim=-1)
            mse1 = ((out["r1_std"].float() - r_tar) ** 2).mean(dim=-1)
            loss_branch = (w_res * ((1.0 - z) * mse0 + z * mse1)).sum() / denom_res
            total = total + float(lambda_branch) * loss_branch
        if lambda_q > 0.0:
            bce = F.binary_cross_entropy_with_logits(out["q_logit"].float(), z, reduction="none")
            loss_gate = (w * bce).sum() / denom
            total = total + lambda_q * loss_gate
        else:
            loss_gate = torch.zeros((), device=r_tar.device, dtype=torch.float32)
    elif mode == "single_contact_gated":
        mse_mix = ((out["r_mix_std"].float() - r_tar) ** 2).mean(dim=-1)
        loss_res = (w_res * mse_mix).sum() / denom_res
        total = loss_res
        if lambda_branch > 0.0:
            mse1 = ((out["r1_std"].float() - r_tar) ** 2).mean(dim=-1)
            loss_branch = (w_res * (z * mse1)).sum() / denom_res
            total = total + float(lambda_branch) * loss_branch
        bce = F.binary_cross_entropy_with_logits(out["q_logit"].float(), z, reduction="none")
        loss_gate = (w * bce).sum() / denom
        total = total + lambda_q * loss_gate
    elif mode in ("ungated", "linear_same_input"):
        mse = ((out["r_mix_std"].float() - r_tar) ** 2).mean(dim=-1)
        loss_res = (w_res * mse).sum() / denom_res
        loss_gate = torch.zeros((), device=r_tar.device, dtype=torch.float32)
        total = loss_res
    else:
        raise ValueError(f"Unknown mode: {mode}")
    loss_grip = torch.zeros((), device=r_tar.device, dtype=torch.float32)
    if lambda_g > 0.0 and "g_logit" in out:
        assert g_demo is not None, "lambda_g > 0 with use_gripper_head requires g_demo!"
        assert g_demo.shape == (B,), f"Bad g_demo shape: {tuple(g_demo.shape)}"
        assert out["g_logit"].shape == (B,), f"Bad g_logit shape: {tuple(out['g_logit'].shape)}"
        finite_g = torch.isfinite(g_demo.float())
        gv = w * finite_g.float()
        if g_valid is not None:
            assert g_valid.shape == (B,), f"g_valid must have shape ({B},), got {tuple(g_valid.shape)}"
            checks.append(torch.isfinite(g_valid).all())
            gv = gv * g_valid.float().clamp(0.0, 1.0)
        g_safe = torch.where(finite_g, g_demo.float(), torch.zeros_like(g_demo.float()))
        g_tar = (g_safe > 0.0).float()
        g_bce = F.binary_cross_entropy_with_logits(out["g_logit"].float(), g_tar, reduction="none")
        loss_grip = (gv * g_bce).sum() / gv.sum().clamp(min=1.0)
        total = total + float(lambda_g) * loss_grip
    if training_step is not None:
        checks.append(torch.isfinite(total.detach()))
    if _training_checks is None:
        _validate_fast_loss(torch.stack(checks).tolist(), training_step)
    else:
        assert training_step is not None
        _training_checks.extend(checks)
    return {
        "loss": total,
        "loss_res": loss_res,
        "loss_branch": loss_branch,
        "loss_gate": loss_gate,
        "loss_grip": loss_grip,
    }


def _validate_fast_loss(valid, training_step):
    if training_step is not None:
        finite_loss = valid.pop()
    assert valid[0], "Invalid w_valid values!"
    assert valid[1], "Non-finite r_target_std on valid samples!"
    assert valid[2], "Non-finite z_star on valid samples!"
    assert len(valid) == 3 or valid[3], "Non-finite g_valid!"
    if training_step is not None and not finite_loss:
        ep, step = training_step
        raise FloatingPointError(f"Non-finite Stage-2 loss at ep={ep} step={step}")


class ModelEMA:

    def __init__(self, model: nn.Module, decay: float = 0.999, use_warmup: bool = False, *, fixed_fast=False) -> None:
        self.decay = float(decay)
        self.use_warmup = bool(use_warmup)
        self.update_count: int = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self._fixed = None
        if fixed_fast:
            self._fixed = ([p.detach() for p in self.shadow.parameters()], [p.detach() for p in model.parameters()])

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.update_count += 1
        d = (
            min(self.decay, (1.0 + self.update_count) / (10.0 + self.update_count))
            if self.use_warmup
            else self.decay
        )
        if self._fixed is not None:
            shadow, source = self._fixed
            torch._foreach_mul_(shadow, d)
            torch._foreach_add_(shadow, source, alpha=1.0 - d)
            return
        s_params = [p.data for p in self.shadow.parameters()]
        m_params = [p.data for p in model.parameters()]
        if s_params:
            ref_dev = s_params[0].device
            ref_dt = s_params[0].dtype
            if len(s_params) == len(m_params) and all(
                sp.device == ref_dev and mp.device == ref_dev and sp.dtype == ref_dt and mp.dtype == ref_dt
                for sp, mp in zip(s_params, m_params)
            ):
                torch._foreach_mul_(s_params, d)
                torch._foreach_add_(s_params, m_params, alpha=1.0 - d)
            else:
                for sp, mp in zip(s_params, m_params):
                    sp.mul_(d).add_(mp, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(mb)


class ActionModelFP32EMA:

    def __init__(self, action_model: nn.Module, decay: float = 0.999, use_warmup: bool = False) -> None:
        self.decay = float(decay)
        self.use_warmup = bool(use_warmup)
        assert 0.0 <= self.decay < 1.0, f"Invalid EMA decay: {self.decay}"
        self.update_count: int = 0
        self.shadow_params: Dict[str, torch.Tensor] = {
            k: v.detach().clone().to(dtype=torch.float32) for k, v in action_model.named_parameters()
        }
        self.shadow_buffers: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in action_model.named_buffers()
        }

    @torch.no_grad()
    def update(self, action_model: nn.Module) -> None:
        self.update_count += 1
        d = (
            min(self.decay, (1.0 + self.update_count) / (10.0 + self.update_count))
            if self.use_warmup
            else self.decay
        )
        one_minus_d = 1.0 - d
        for k, mp in action_model.named_parameters():
            sp = self.shadow_params[k]
            if sp.device != mp.device:
                sp = sp.to(device=mp.device)
                self.shadow_params[k] = sp
            sp.mul_(d).add_(mp.detach().float(), alpha=one_minus_d)
        for k, mb in action_model.named_buffers():
            sb = self.shadow_buffers[k]
            if sb.device != mb.device:
                sb = sb.to(device=mb.device)
                self.shadow_buffers[k] = sb
            sb.copy_(mb.detach())

    def state_dict(self) -> Dict[str, object]:
        return {
            "decay": self.decay,
            "use_warmup": bool(self.use_warmup),
            "update_count": int(self.update_count),
            "shadow_params": {k: v.detach().cpu().float() for k, v in self.shadow_params.items()},
            "shadow_buffers": {k: v.detach().cpu() for k, v in self.shadow_buffers.items()},
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.decay = float(state["decay"])
        self.use_warmup = bool(state.get("use_warmup", self.use_warmup))
        self.update_count = int(state["update_count"])
        sp_in = state["shadow_params"]
        sb_in = state["shadow_buffers"]
        assert isinstance(sp_in, dict) and isinstance(sb_in, dict)
        assert set(sp_in.keys()) == set(self.shadow_params.keys()), "ActionModelFP32EMA param key mismatch!"
        assert set(sb_in.keys()) == set(self.shadow_buffers.keys()), "ActionModelFP32EMA buffer key mismatch!"
        for k, v in sp_in.items():
            self.shadow_params[k] = (
                v.detach().clone().to(device=self.shadow_params[k].device, dtype=torch.float32)
            )
        for k, v in sb_in.items():
            self.shadow_buffers[k] = v.detach().clone().to(device=self.shadow_buffers[k].device)

    def apply_to_base_state_dict(
        self, clean_base_sd: Dict[str, torch.Tensor], *, preserve_fp32: bool = False
    ) -> Dict[str, torch.Tensor]:
        out = dict(clean_base_sd)
        replaced = 0
        for k, sp in self.shadow_params.items():
            full_k = f"action_model.{k}"
            assert full_k in out, f"EMA key '{full_k}' not found in base state_dict!"
            export_dtype = torch.float32 if preserve_fp32 else out[full_k].dtype
            out[full_k] = sp.detach().cpu().to(dtype=export_dtype).clone()
            replaced += 1
        for k, sb in self.shadow_buffers.items():
            full_k = f"action_model.{k}"
            if full_k in out:
                buf_dtype = (
                    torch.float32
                    if preserve_fp32 and sb.is_floating_point() and (sb.dtype == torch.float32)
                    else out[full_k].dtype
                )
                out[full_k] = sb.detach().cpu().to(dtype=buf_dtype).clone()
        assert replaced == len(self.shadow_params) and replaced > 0
        return out
