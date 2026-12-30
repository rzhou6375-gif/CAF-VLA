from __future__ import annotations
import errno
import gc
import os
import pickle
from functools import lru_cache
from PIL import Image
from caf_vla.ckpt_io import is_nas_path, stage_ckpt_for_load
import hashlib
from collections import Counter
from typing import Dict, List, Literal, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from caf_vla.fast_compensator import (
    QWEN3_IM_END_ID,
    QWEN3_IM_START_ID,
    QWEN3_IMAGE_PAD_ID,
    QWEN3_VISION_END_ID,
    QWEN3_VISION_PAD_ID,
    QWEN3_VISION_START_ID,
    DeepStackWristExtractor,
    masked_dual_pool_vlm_hidden,
)


def get_vlm_hidden_size(vlm_model: nn.Module) -> int:
    cfg = vlm_model.config
    hs = getattr(cfg, "hidden_size", None)
    if hs is not None:
        return int(hs)
    return int(cfg.text_config.hidden_size)


def compute_shared_fm_loss(
    action_model: nn.Module,
    vl_embs: torch.Tensor,
    actions: torch.Tensor,
    state: Optional[torch.Tensor],
    encoder_attention_mask: Optional[torch.Tensor],
    action_valid_mask: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
    t_cont: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert (
        actions.ndim == 3
        and actions.shape[1] == action_model.action_horizon
        and (actions.shape[2] == action_model.action_dim)
    ), f"Expected actions shape [B, {action_model.action_horizon}, {action_model.action_dim}], got {tuple(actions.shape)}"
    device = vl_embs.device
    B_rep, H, _ = actions.shape
    p_dtype = next(action_model.parameters()).dtype
    act_f = actions.float()
    noise_f = (
        torch.randn(act_f.shape, device=device, dtype=torch.float32)
        if noise is None
        else noise.to(device=device, dtype=torch.float32)
    )
    t_1d = (
        action_model.sample_time(B_rep, device=device, dtype=torch.float32)
        if t_cont is None
        else t_cont.to(device=device, dtype=torch.float32)
    )
    t = t_1d[:, None, None]
    noisy_traj_f = (1.0 - t) * noise_f + t * act_f
    velocity_f = act_f - noise_f
    t_discretized = (
        (t_1d * action_model.num_timestep_buckets).long().clamp(0, action_model.num_timestep_buckets - 1)
    )
    with torch.autocast("cuda", enabled=False):
        vl_in = vl_embs.to(dtype=p_dtype)
        traj_in = noisy_traj_f.to(dtype=p_dtype)
        st_in = state.to(dtype=p_dtype) if state is not None else None
        action_features = action_model.action_encoder(traj_in, t_discretized)
        state_features = action_model.state_encoder(st_in) if st_in is not None else None
        if action_model.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            action_features = action_features + action_model.position_embedding(pos_ids).unsqueeze(0).to(
                dtype=p_dtype
            )
        future_tokens = action_model.future_tokens.weight.unsqueeze(0).expand(B_rep, -1, -1).to(dtype=p_dtype)
        sa_embs = (
            torch.cat((state_features, future_tokens, action_features), dim=1)
            if state_features is not None
            else torch.cat((future_tokens, action_features), dim=1)
        )
        if encoder_attention_mask is not None and encoder_attention_mask.dtype != torch.bool:
            encoder_attention_mask = encoder_attention_mask.to(dtype=torch.bool)
        model_output = action_model.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_in,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,
        )
        pred = action_model.action_decoder(model_output)
        pred_actions_f = pred[:, -H:].float()
    sq_err = (pred_actions_f - velocity_f) ** 2
    per_step_mse = sq_err.mean(dim=-1)
    if action_valid_mask is None:
        w_valid = torch.ones((B_rep, H), device=device, dtype=torch.float32)
    else:
        w_valid = action_valid_mask.to(device=device, dtype=torch.float32)
        assert w_valid.shape == (B_rep, H)
    if sample_weights is None:
        w_step = torch.ones((B_rep, H), device=device, dtype=torch.float32)
    else:
        sw = sample_weights.detach().to(device=device, dtype=torch.float32)
        if sw.ndim == 1:
            assert sw.shape == (B_rep,)
            w_step = sw.unsqueeze(1).expand(B_rep, H)
        elif sw.ndim == 2:
            assert sw.shape == (B_rep, H), f"Expected per-step CSDW weights [B_rep, H], got {tuple(sw.shape)}"
            w_step = sw
        else:
            raise ValueError(f"Unsupported sample_weights shape: {tuple(sw.shape)}")
    num = (per_step_mse * w_valid * w_step).sum()
    denom = w_valid.sum().clamp(min=1.0)
    return num / denom


@torch.no_grad()
def euler_rollout_tau0_fp32(
    action_model: nn.Module,
    vl_embs: torch.Tensor,
    state: Optional[torch.Tensor],
    encoder_attention_mask: Optional[torch.Tensor],
    generator: Optional[torch.Generator] = None,
    initial_noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    was_training = action_model.training
    action_model.eval()
    try:
        B = vl_embs.shape[0]
        device = vl_embs.device
        H = int(action_model.action_horizon)
        D_act = int(action_model.action_dim)
        num_steps = int(action_model.num_inference_timesteps)
        dt = 1.0 / float(num_steps)
        p_dtype = next(action_model.parameters()).dtype
        with torch.autocast("cuda", enabled=False):
            vl_in = vl_embs.to(dtype=p_dtype)
            st_in = state.to(dtype=p_dtype) if state is not None else None
            if initial_noise is None:
                actions_f = torch.randn(
                    (B, H, D_act), device=device, dtype=torch.float32, generator=generator
                )
            else:
                if initial_noise.shape != (B, H, D_act):
                    raise ValueError("Invalid per-sample rollout noise")
                actions_f = initial_noise.to(device=device, dtype=torch.float32)
            state_features = action_model.state_encoder(st_in) if st_in is not None else None
            for step_idx in range(num_steps):
                t_cont = step_idx / float(num_steps)
                t_disc = min(
                    int(t_cont * action_model.num_timestep_buckets), action_model.num_timestep_buckets - 1
                )
                timesteps_tensor = torch.full((B,), fill_value=t_disc, device=device, dtype=torch.long)
                action_features = action_model.action_encoder(actions_f.to(dtype=p_dtype), timesteps_tensor)
                if action_model.config.add_pos_embed:
                    pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                    action_features = action_features + action_model.position_embedding(pos_ids).unsqueeze(
                        0
                    ).to(dtype=p_dtype)
                future_tokens = (
                    action_model.future_tokens.weight.unsqueeze(0).expand(B, -1, -1).to(dtype=p_dtype)
                )
                sa_embs = (
                    torch.cat((state_features, future_tokens, action_features), dim=1)
                    if state_features is not None
                    else torch.cat((future_tokens, action_features), dim=1)
                )
                if encoder_attention_mask is not None and encoder_attention_mask.dtype != torch.bool:
                    encoder_attention_mask = encoder_attention_mask.to(dtype=torch.bool)
                model_output = action_model.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_in,
                    encoder_attention_mask=encoder_attention_mask,
                    timestep=timesteps_tensor,
                )
                pred = action_model.action_decoder(model_output)
                pred_velocity_f = pred[:, -H:].float()
                actions_f = actions_f + dt * pred_velocity_f
        return actions_f
    finally:
        action_model.train(was_training)


def compute_module_state_sha256(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        raw_u8 = t.as_strided((t.numel(),), (1,)).view(torch.uint8)
        h.update(memoryview(raw_u8.numpy()))
    return h.hexdigest()


def _compute_file_sha256(path: str, chunk_mb: int = 8) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        buf = memoryview(bytearray(chunk_mb * 1024 * 1024))
        while n := f.readinto(buf):
            h.update(buf[:n])
    return h.hexdigest()


def _load_cpu_weights(path, *, weights_only, phase, allow_nas_mmap=False):
    if os.environ.get("CAF_LOCAL_FAST_TRAIN") == "1" and (allow_nas_mmap or not is_nas_path(path)):
        try:
            return torch.load(path, map_location="cpu", weights_only=weights_only, mmap=True)
        except OSError as exc:
            if exc.errno not in {errno.ENOSYS, errno.EOPNOTSUPP, errno.ENODEV, errno.EINVAL}:
                raise
        except (TypeError, RuntimeError) as exc:
            reason = str(exc).lower()
            if "mmap" not in reason and "unable to map" not in reason:
                raise
        print(f"[PERF] phase={phase}_mmap_unavailable", flush=True)
    return torch.load(path, map_location="cpu", weights_only=weights_only)


def _load_vlact_weights(path):
    return _load_cpu_weights(path, weights_only=True, phase="vlact", allow_nas_mmap=True)


def load_vlact_shared_backbone(
    qwen_groot: nn.Module, ckpt_path: str, expected_sha256: Optional[str] = None
) -> Dict[str, object]:
    ckpt_path = stage_ckpt_for_load(ckpt_path)
    file_sha = None
    raw = None
    if os.environ.get("CAF_FAST_VERIFY", "1") == "1":
        if os.stat(ckpt_path).st_size <= 0:
            raise ValueError("Empty VLAct checkpoint")
        try:
            raw = _load_vlact_weights(ckpt_path)
        except pickle.UnpicklingError:
            if not expected_sha256:
                raise
    if raw is None:
        file_sha = _compute_file_sha256(ckpt_path)
        if expected_sha256 and file_sha != str(expected_sha256).lower():
            raise ValueError(f"VLAct checkpoint SHA-256 mismatch! got={file_sha}, expected={expected_sha256}")
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        if "model_state_dict" in raw and isinstance(raw["model_state_dict"], dict):
            sd = raw["model_state_dict"]
        elif "state_dict" in raw and isinstance(raw["state_dict"], dict):
            sd = raw["state_dict"]
        elif "model" in raw and isinstance(raw["model"], dict):
            sd = raw["model"]
        else:
            sd = raw
    else:
        raise TypeError(f"Unexpected VLAct checkpoint type: {type(raw)}")
    vlm_sd: Dict[str, torch.Tensor] = {}
    dropped_prefixes: Counter = Counter()
    dropped_count = 0
    for k, v in sd.items():
        clean_k = k
        if clean_k.startswith("module."):
            clean_k = clean_k[len("module.") :]
        if clean_k.startswith("base."):
            clean_k = clean_k[len("base.") :]
        if clean_k.startswith("qwen_vl_interface."):
            sub_k = clean_k[len("qwen_vl_interface.") :]
            vlm_sd[sub_k] = v
        else:
            dropped_count += 1
            dropped_prefixes[clean_k.split(".")[0]] += 1
    assert len(vlm_sd) > 0, f"No 'qwen_vl_interface.*' keys found in VLAct checkpoint: {ckpt_path}"
    assert (
        dropped_count > 0
    ), f"Expected pretraining action-head keys to discard in VLAct checkpoint, found 0! keys sample={list(sd.keys())[:5]}"
    tgt_sd = qwen_groot.qwen_vl_interface.state_dict()
    sliced_vocab_keys: Dict[str, dict] = {}
    for k in list(vlm_sd.keys()):
        if k not in tgt_sd:
            continue
        src_t = vlm_sd[k]
        tgt_t = tgt_sd[k]
        if tuple(src_t.shape) != tuple(tgt_t.shape):
            is_vocab_w = k.endswith("embed_tokens.weight") or k.endswith("lm_head.weight")
            if (
                is_vocab_w
                and src_t.ndim == 2
                and (tgt_t.ndim == 2)
                and (src_t.shape[1] == tgt_t.shape[1])
                and (src_t.shape[0] > tgt_t.shape[0])
            ):
                vlm_sd[k] = src_t[: tgt_t.shape[0]].contiguous()
                sliced_vocab_keys[k] = {"src_shape": list(src_t.shape), "tgt_shape": list(tgt_t.shape)}
            else:
                raise ValueError(
                    f"VLAct backbone shape mismatch on non-vocab tensor '{k}': src={tuple(src_t.shape)} vs tgt={tuple(tgt_t.shape)}"
                )
    vlm_root = qwen_groot.qwen_vl_interface.model
    vcfg = getattr(vlm_root, "config", None)
    embed_mod = vlm_root.get_input_embeddings() if hasattr(vlm_root, "get_input_embeddings") else None
    lm_head_mod = getattr(vlm_root, "lm_head", None)
    phys_tied = (
        embed_mod is not None
        and lm_head_mod is not None
        and hasattr(embed_mod, "weight")
        and hasattr(lm_head_mod, "weight")
        and (lm_head_mod.weight is embed_mod.weight)
    )
    tied_flag = bool(
        phys_tied
        or getattr(vcfg, "tie_word_embeddings", False)
        or getattr(getattr(vcfg, "text_config", None), "tie_word_embeddings", False)
    )
    emb_lm_equal: Optional[bool] = None
    emb_candidates = [k for k in vlm_sd if k.endswith("embed_tokens.weight")]
    if tied_flag and "model.lm_head.weight" in tgt_sd and (len(emb_candidates) == 1):
        emb_k = emb_candidates[0]
        fresh_fast = (os.environ.get("CAF_LOCAL_FAST_TRAIN") == "1"
                      and os.environ.get("CAF_FRESH_INPUTS") == "1")
        if not fresh_fast and "model.lm_head.weight" in vlm_sd:
            emb_lm_equal = bool(torch.equal(vlm_sd[emb_k], vlm_sd["model.lm_head.weight"]))
        vlm_sd["model.lm_head.weight"] = vlm_sd[emb_k]
    missing, unexpected = qwen_groot.qwen_vl_interface.load_state_dict(vlm_sd, strict=True)
    assert not missing and (
        not unexpected
    ), f"VLAct strict=True load failed! missing={missing[:10]}, unexpected={unexpected[:10]}"
    if tied_flag and hasattr(vlm_root, "tie_weights"):
        vlm_root.tie_weights()
    if tied_flag and embed_mod is not None and (lm_head_mod is not None):
        assert (
            lm_head_mod.weight is embed_mod.weight
        ), "Tied lm_head / embed_tokens link broken after VLAct load!"
    n_loaded = int(len(vlm_sd))
    del raw, sd, vlm_sd
    gc.collect()
    return {
        "pretrained_checkpoint": str(ckpt_path),
        "pretrained_checkpoint_sha256": file_sha,
        "pretrained_checkpoint_expected_sha256": expected_sha256,
        "loaded_vlm_keys": n_loaded,
        "dropped_non_vlm_keys": int(dropped_count),
        "dropped_prefixes": dict(dropped_prefixes),
        "sliced_vocab_keys": sliced_vocab_keys,
        "tied_embeddings": tied_flag,
        "source_emb_lm_equal": emb_lm_equal,
    }


DITB_BOUNDARY_PREFIXES: Tuple[str, ...] = (
    "state_encoder.layer1.",
    "action_encoder.layer1.",
    "action_decoder.layer2.",
)


def is_ditb_boundary_param_name(param_name: str) -> bool:
    clean = param_name
    if clean.startswith("base.action_model."):
        clean = clean[len("base.action_model.") :]
    elif clean.startswith("action_model."):
        clean = clean[len("action_model.") :]
    return any((clean.startswith(pfx) for pfx in DITB_BOUNDARY_PREFIXES))


def resolve_vision_train_mode(
    vision_train_mode: Optional[str] = None, unfreeze_vit_last_n: int = 0
) -> Literal["frozen", "tail", "full"]:
    unfreeze_n = int(unfreeze_vit_last_n)
    if vision_train_mode is None or str(vision_train_mode).strip() == "":
        return "tail" if unfreeze_n > 0 else "frozen"
    mode = str(vision_train_mode).strip().lower()
    assert mode in (
        "frozen",
        "tail",
        "full",
    ), f"Unsupported vision_train_mode='{mode}' (expected frozen/tail/full)"
    if mode == "full":
        assert (
            unfreeze_n == 0
        ), f"Conflicting config: vision_train_mode='full' with unfreeze_vit_last_n={unfreeze_n}!"
    elif mode == "frozen":
        assert (
            unfreeze_n == 0
        ), f"Conflicting config: vision_train_mode='frozen' with unfreeze_vit_last_n={unfreeze_n}!"
    elif mode == "tail":
        assert unfreeze_n > 0, "vision_train_mode='tail' requires unfreeze_vit_last_n > 0!"
    return mode


def freeze_visual_and_lm_head(
    qwen_groot_model: nn.Module,
    min_vit_params: int = 300000000,
    min_llm_params: int = 3000000000,
    min_act_params: int = 10000000,
    unfreeze_vit_last_n: int = 0,
    vision_train_mode: Optional[str] = None,
) -> Dict[str, object]:
    vlm_root = qwen_groot_model.qwen_vl_interface.model
    mode = resolve_vision_train_mode(
        vision_train_mode=vision_train_mode, unfreeze_vit_last_n=unfreeze_vit_last_n
    )
    for p in qwen_groot_model.parameters():
        p.requires_grad_(True)
    vis_module = getattr(getattr(vlm_root, "model", vlm_root), "visual", None)
    assert vis_module is not None, "Could not locate Qwen3-VL visual tower on qwen_vl_interface.model"
    unfrozen_vit_params = 0
    unfrozen_block_range: Optional[List[int]] = None
    ds0_frozen_verified = False
    unfreeze_vit_last_n = int(unfreeze_vit_last_n)
    if mode == "full":
        for p in vis_module.parameters():
            p.requires_grad_(True)
        vis_module.train()
        unfrozen_vit_params = sum((p.numel() for p in vis_module.parameters() if p.requires_grad))
        vis_blocks = getattr(vis_module, "blocks", None)
        if vis_blocks is not None and len(vis_blocks) > 0:
            unfrozen_block_range = [0, len(vis_blocks) - 1]
    else:
        for p in vis_module.parameters():
            p.requires_grad_(False)
        vis_module.eval()
        if hasattr(vis_module, "gradient_checkpointing"):
            vis_module.gradient_checkpointing = False
        ds0_frozen_verified = True
        if mode == "tail":
            vis_blocks = getattr(vis_module, "blocks", None)
            assert (
                vis_blocks is not None and len(vis_blocks) > 0
            ), "Could not locate visual.blocks for partial ViT unfreezing!"
            n_blocks = len(vis_blocks)
            vcfg = getattr(getattr(vlm_root, "config", None), "vision_config", None)
            ds_indexes = (
                list(getattr(vcfg, "deepstack_visual_indexes", [5, 11, 17]))
                if vcfg is not None
                else [5, 11, 17]
            )
            ds0_block_idx = int(ds_indexes[0])
            first_unfrozen = n_blocks - unfreeze_vit_last_n
            assert (
                first_unfrozen > ds0_block_idx
            ), f"DS0 INVARIANCE VIOLATION: unfreeze_vit_last_n={unfreeze_vit_last_n} unfreezes block {first_unfrozen} <= DS0 exit block {ds0_block_idx}! Max safe unfreeze_vit_last_n is {n_blocks - ds0_block_idx - 1}."
            for idx in range(first_unfrozen, n_blocks):
                for p in vis_blocks[idx].parameters():
                    p.requires_grad_(True)
            final_merger = getattr(vis_module, "merger", None)
            if final_merger is not None:
                for p in final_merger.parameters():
                    p.requires_grad_(True)
            ds_mergers = getattr(vis_module, "deepstack_merger_list", None)
            if ds_mergers is not None:
                for m_idx, ds_blk in enumerate(ds_indexes):
                    if m_idx < len(ds_mergers) and int(ds_blk) >= first_unfrozen:
                        for p in ds_mergers[m_idx].parameters():
                            p.requires_grad_(True)
                if len(ds_mergers) > 0:
                    assert all(
                        (not p.requires_grad for p in ds_mergers[0].parameters())
                    ), "DS0 merger accidentally unfrozen!"
            for idx in range(0, ds0_block_idx + 1):
                assert all(
                    (not p.requires_grad for p in vis_blocks[idx].parameters())
                ), f"DS0 block {idx} accidentally unfrozen!"
            unfrozen_vit_params = sum((p.numel() for p in vis_module.parameters() if p.requires_grad))
            unfrozen_block_range = [first_unfrozen, n_blocks - 1]
    vit_frozen_params = sum((p.numel() for p in vis_module.parameters() if not p.requires_grad))
    embed_mod = vlm_root.get_input_embeddings() if hasattr(vlm_root, "get_input_embeddings") else None
    tied_embed_ids = {id(p) for p in embed_mod.parameters()} if embed_mod is not None else set()
    lm_head = getattr(vlm_root, "lm_head", None)
    lm_head_frozen_params = 0
    if lm_head is not None:
        for p in lm_head.parameters():
            if id(p) not in tied_embed_ids:
                p.requires_grad_(False)
                lm_head_frozen_params += p.numel()
    if embed_mod is not None:
        for p in embed_mod.parameters():
            assert p.requires_grad, "Tied input embed_tokens was accidentally frozen!"
    vis_param_ids = {id(p) for p in vis_module.parameters()}
    seen_llm = set()
    trainable_llm = 0
    for p in qwen_groot_model.qwen_vl_interface.parameters():
        if p.requires_grad and id(p) not in vis_param_ids and (id(p) not in seen_llm):
            seen_llm.add(id(p))
            trainable_llm += p.numel()
    trainable_act = sum((p.numel() for p in qwen_groot_model.action_model.parameters() if p.requires_grad))
    if mode == "frozen":
        assert (
            vit_frozen_params >= min_vit_params
        ), f"Visual tower freeze mismatch: only {vit_frozen_params} params frozen!"
    elif mode == "full":
        assert (
            vit_frozen_params == 0
        ), f"Full ViT fine-tuning violation: {vit_frozen_params} visual params remained frozen!"
        assert (
            unfrozen_vit_params >= min_vit_params
        ), f"Full ViT fine-tuning mismatch: only {unfrozen_vit_params} visual params trainable!"
    else:
        assert vit_frozen_params > 0 and unfrozen_vit_params > 0
    assert (
        trainable_llm >= min_llm_params
    ), f"LLM Full-FT mismatch: only {trainable_llm} LLM params trainable!"
    assert trainable_act >= min_act_params, f"Action expert freeze mismatch: only {trainable_act} trainable!"
    return {
        "vision_train_mode": mode,
        "frozen_vit_params": vit_frozen_params,
        "unfrozen_vit_params": unfrozen_vit_params,
        "unfreeze_vit_last_n": unfreeze_vit_last_n,
        "unfrozen_vit_block_range": unfrozen_block_range,
        "ds0_frozen_verified": ds0_frozen_verified,
        "frozen_untied_lm_head_params": lm_head_frozen_params,
        "trainable_llm_params": trainable_llm,
        "trainable_action_expert_params": trainable_act,
        "embed_tokens_trainable": bool(
            embed_mod is not None and all((p.requires_grad for p in embed_mod.parameters()))
        ),
    }


def make_language_tokenizer(interface, views):
    placeholders = [Image.new("RGB", (256, 256)) for _ in range(views)]

    @lru_cache(4096)
    def tokenize(lang_str):
        if not isinstance(lang_str, str) or not lang_str.strip():
            raise ValueError("Missing instruction")
        inputs = interface.build_qwenvl_inputs(images=[placeholders], instructions=[lang_str])
        return {
            name: inputs[name][0].detach().cpu().clone()
            for name in ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids")
            if name in inputs
        }

    return tokenize


def left_pad_tokens(tokens, pad_id, device):
    width = max(row["input_ids"].numel() for row in tokens)
    result = {}
    for name in tokens[0]:
        values = [row[name] for row in tokens]
        batch = values[0].new_full((len(values), width), pad_id if name == "input_ids" else 0)
        for i, value in enumerate(values):
            batch[i, -len(value) :] = value
        result[name] = batch.to(device=device, non_blocking=True)
    return result


def pack_slow_training_examples(examples: List[dict]) -> dict:
    def stack(name: str) -> torch.Tensor:
        return torch.from_numpy(np.asarray([example[name] for example in examples], dtype=np.float32))

    packed = {
        "langs": [example["lang"] for example in examples],
        "actions": stack("action"),
        "states": stack("state"),
    }
    if "action_valid_mask" in examples[0]:
        packed["action_valid_mask"] = stack("action_valid_mask")
    if "csdw_weight_chunk" in examples[0]:
        packed["csdw_weight_chunk"] = stack("csdw_weight_chunk")
    elif "csdw_weight" in examples[0]:
        packed["csdw_weight"] = stack("csdw_weight")
    return packed


class QwenGR00TCAFSlow(nn.Module):

    def __init__(
        self,
        qwen_groot: nn.Module,
        expected_action_horizon: int = 16,
        expected_action_dim: int = 7,
        expected_state_dim: int = 11,
        expected_num_views: int = 2,
        deepstack_idx: int = 0,
        unfreeze_vit_last_n: int = 0,
        vision_train_mode: Optional[str] = None,
        visual_tap: Literal["deepstack", "pre_merger"] = "deepstack",
    ) -> None:
        super().__init__()
        self.base = qwen_groot
        self.expected_action_horizon = int(expected_action_horizon)
        self.expected_action_dim = int(expected_action_dim)
        self.expected_state_dim = int(expected_state_dim)
        self.expected_num_views = int(expected_num_views)
        self.unfreeze_vit_last_n = int(unfreeze_vit_last_n)
        self.vision_train_mode = resolve_vision_train_mode(
            vision_train_mode=vision_train_mode, unfreeze_vit_last_n=self.unfreeze_vit_last_n
        )
        self.visual_tap = str(visual_tap)
        self._checked_vis_tokens = False
        vlm_root = self.base.qwen_vl_interface.model
        self._vis_module = getattr(getattr(vlm_root, "model", vlm_root), "visual", None)
        assert self._vis_module is not None
        if self.expected_num_views not in (2, 3):
            raise ValueError("Expected two or three RGB views")
        processor = self.base.qwen_vl_interface.processor
        image_processor = processor.image_processor
        self.pad_id = int(processor.tokenizer.pad_token_id)
        self.language_tokens = make_language_tokenizer(self.base.qwen_vl_interface, self.expected_num_views)
        self.deepstack = DeepStackWristExtractor(
            self._vis_module,
            image_mean=tuple(image_processor.image_mean),
            image_std=tuple(image_processor.image_std),
            deepstack_idx=deepstack_idx,
            freeze_all_visual=self.vision_train_mode == "frozen",
            manage_freeze=self.vision_train_mode != "full",
            visual_tap=self.visual_tap,
        )
        vcfg = getattr(vlm_root, "config", None)
        tok = getattr(getattr(self.base.qwen_vl_interface, "processor", None), "tokenizer", None)
        self.vision_start_id = int(getattr(vcfg, "vision_start_token_id", QWEN3_VISION_START_ID))
        self.vision_end_id = int(getattr(vcfg, "vision_end_token_id", QWEN3_VISION_END_ID))
        self.image_pad_id = int(getattr(vcfg, "image_token_id", QWEN3_IMAGE_PAD_ID))
        self.vision_pad_id = (
            int(tok.convert_tokens_to_ids("<|vision_pad|>"))
            if tok is not None and tok.convert_tokens_to_ids("<|vision_pad|>") is not None
            else QWEN3_VISION_PAD_ID
        )
        self.im_start_id = (
            int(tok.convert_tokens_to_ids("<|im_start|>"))
            if tok is not None and tok.convert_tokens_to_ids("<|im_start|>") is not None
            else QWEN3_IM_START_ID
        )
        self.im_end_id = (
            int(tok.convert_tokens_to_ids("<|im_end|>"))
            if tok is not None and tok.convert_tokens_to_ids("<|im_end|>") is not None
            else QWEN3_IM_END_ID
        )

    def train(self, mode: bool = True) -> "QwenGR00TCAFSlow":
        super().train(mode)
        if self.vision_train_mode == "full":
            return self
        if self.vision_train_mode == "frozen":
            self._vis_module.eval()
        else:
            vis_blocks = getattr(self._vis_module, "blocks", [])
            first_unfrozen = max(0, len(vis_blocks) - self.unfreeze_vit_last_n)
            for attr in ("patch_embed", "pos_embed", "rotary_pos_emb"):
                sub = getattr(self._vis_module, attr, None)
                if sub is not None:
                    sub.eval()
            for idx in range(first_unfrozen):
                vis_blocks[idx].eval()
            ds_mergers = getattr(self._vis_module, "deepstack_merger_list", None)
            vcfg = getattr(getattr(self.base.qwen_vl_interface.model, "config", None), "vision_config", None)
            ds_indexes = (
                list(getattr(vcfg, "deepstack_visual_indexes", [5, 11, 17]))
                if vcfg is not None
                else [5, 11, 17]
            )
            if ds_mergers is not None:
                for m_idx, ds_blk in enumerate(ds_indexes):
                    if m_idx < len(ds_mergers) and int(ds_blk) < first_unfrozen:
                        ds_mergers[m_idx].eval()
        if hasattr(self._vis_module, "gradient_checkpointing"):
            self._vis_module.gradient_checkpointing = False
        return self

    def _encode_vlm(self, batch_images, instructions: list) -> Tuple[torch.Tensor, dict]:
        device = next(self._vis_module.parameters()).device
        if torch.is_tensor(batch_images):
            rgb = batch_images
        else:
            rgb = torch.from_numpy(np.stack([
                images if isinstance(images, np.ndarray) else np.stack([np.asarray(i) for i in images])
                for images in batch_images
            ]))
        if rgb.shape != (len(instructions), self.expected_num_views, 256, 256, 3):
            raise ValueError("Bad RGB batch dimensions")
        pixels, grid = self.deepstack.gpu_patchify_256(rgb.to(device=device, non_blocking=True))
        tokens = [self.language_tokens(instruction) for instruction in instructions]
        qwen_inputs = left_pad_tokens(tokens, self.pad_id, device)
        qwen_inputs.update(pixel_values=pixels, image_grid_thw=grid)
        if not self._checked_vis_tokens:
            n_vis_per_sample = (qwen_inputs["input_ids"] == self.image_pad_id).sum(dim=1)
            expected_total = 64 * self.expected_num_views
            assert torch.all(
                n_vis_per_sample == expected_total
            ), f"Expected {expected_total} visual tokens ({self.expected_num_views}x64 @ 256^2), got {n_vis_per_sample.tolist()}! Check obs_image_size=[256, 256]!"
            self._checked_vis_tokens = True
        vlm_root = self.base.qwen_vl_interface.model
        inner_vlm = getattr(vlm_root, "model", None)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            if inner_vlm is not None:
                outputs = inner_vlm(
                    **qwen_inputs,
                    use_cache=False,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                last_hidden = outputs.last_hidden_state
            else:
                qwenvl_outputs = self.base.qwen_vl_interface(
                    **qwen_inputs, output_attentions=False, output_hidden_states=True, return_dict=True
                )
                last_hidden = qwenvl_outputs.hidden_states[-1]
        return (last_hidden, qwen_inputs)

    def forward(self, examples: List[dict] | dict) -> Dict[str, torch.Tensor]:
        if isinstance(examples, dict):
            batch_images = examples["rgb"]
            packed = examples if "actions" in examples else pack_slow_training_examples(examples["examples"])
        else:
            batch_images = [ex["image"] for ex in examples]
            packed = pack_slow_training_examples(examples)
        actions, states = packed["actions"], packed["states"]
        B = actions.shape[0]
        assert actions.shape == (
            B,
            self.expected_action_horizon,
            self.expected_action_dim,
        ), f"Hard contract violation: actions shape {actions.shape}"
        if states.ndim == 2:
            states = states[:, None, :]
        assert states.shape == (
            B,
            1,
            self.expected_state_dim,
        ), f"Hard contract violation: slow state shape {states.shape}"
        last_hidden, qwen_inputs = self._encode_vlm(batch_images, packed["langs"])
        device = last_hidden.device
        backbone_attn_mask = qwen_inputs.get("attention_mask", None)
        rep = int(self.base.config.framework.action_model.get("repeated_diffusion_steps", 8))
        actions_t = actions.to(device=device, dtype=torch.float32, non_blocking=True)
        state_t = states.to(device=device, dtype=torch.float32, non_blocking=True)
        actions_rep = actions_t.repeat(rep, 1, 1)
        state_rep = state_t.repeat(rep, 1, 1)
        hidden_rep = last_hidden.repeat(rep, 1, 1)
        mask_rep = (
            backbone_attn_mask.repeat(rep, 1).to(dtype=torch.bool) if backbone_attn_mask is not None else None
        )
        valid_mask_rep = None
        if "action_valid_mask" in packed:
            valid_mask = packed["action_valid_mask"]
            assert valid_mask.shape == (B, self.expected_action_horizon)
            valid_mask_rep = valid_mask.to(device=device, non_blocking=True).repeat(rep, 1)
        sample_w_rep = None
        if "csdw_weight_chunk" in packed:
            sample_weights = packed["csdw_weight_chunk"]
            assert sample_weights.shape == (B, self.expected_action_horizon)
            sample_w_rep = sample_weights.to(device=device, non_blocking=True).repeat(rep, 1)
        elif "csdw_weight" in packed:
            sample_w_rep = packed["csdw_weight"].to(device=device, non_blocking=True).repeat(rep)
        action_loss = compute_shared_fm_loss(
            action_model=self.base.action_model,
            vl_embs=hidden_rep,
            actions=actions_rep,
            state=state_rep,
            encoder_attention_mask=mask_rep,
            action_valid_mask=valid_mask_rep,
            sample_weights=sample_w_rep,
        )
        return {"action_loss": action_loss}

    @torch.no_grad()
    def extract_slow_anchor_bundle(
        self,
        examples: List[dict],
        num_rollouts_k: int = 1,
        rng_seed: Optional[int] = None,
        detach_context: bool = True,
        rollout_seeds: Optional[List[List[int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        was_training = self.training
        needs_eval = (
            any(module.training for module in self.modules())
            or getattr(self._vis_module, "gradient_checkpointing", False) is not False
        )
        if needs_eval:
            self.eval()
        try:
            batch_images = [ex["image"] for ex in examples]
            instructions = [ex["lang"] for ex in examples]
            state_np = np.asarray([ex["state"] for ex in examples], dtype=np.float32)
            if state_np.ndim == 2:
                state_np = state_np[:, None, :]
            B = state_np.shape[0]
            assert state_np.shape == (B, 1, self.expected_state_dim)
            last_hidden, qwen_inputs = self._encode_vlm(batch_images, instructions)
            device = last_hidden.device
            attn_mask = qwen_inputs["attention_mask"].to(dtype=torch.bool)
            input_ids = qwen_inputs["input_ids"]
            c_text, c_vis = masked_dual_pool_vlm_hidden(
                last_hidden,
                input_ids,
                attn_mask,
                detach=detach_context,
                vision_start_id=self.vision_start_id,
                vision_end_id=self.vision_end_id,
                vision_pad_id=self.vision_pad_id,
                image_pad_id=self.image_pad_id,
                im_start_id=self.im_start_id,
                im_end_id=self.im_end_id,
            )
            state_t = torch.from_numpy(state_np).to(device=device, dtype=torch.float32)
            gen = None
            if rng_seed is not None:
                gen = torch.Generator(device=device)
                gen.manual_seed(int(rng_seed))
            rollouts = []
            if rollout_seeds is not None:
                if (
                    rng_seed is not None
                    or len(rollout_seeds) != B
                    or any(len(row) != num_rollouts_k for row in rollout_seeds)
                ):
                    raise ValueError("Expected per-frame and per-rollout RNG seeds")
            for k in range(num_rollouts_k):
                noise = None
                if rollout_seeds is not None:
                    shape = (self.expected_action_horizon, self.expected_action_dim)
                    noise = torch.stack(
                        [
                            torch.randn(
                                shape,
                                dtype=torch.float32,
                                device=device,
                                generator=torch.Generator(device=device).manual_seed(int(row[k])),
                            )
                            for row in rollout_seeds
                        ]
                    )
                pred_norm = euler_rollout_tau0_fp32(
                    action_model=self.base.action_model,
                    vl_embs=last_hidden,
                    state=state_t,
                    encoder_attention_mask=attn_mask,
                    generator=gen,
                    initial_noise=noise,
                )
                rollouts.append(pred_norm)
            pred_stack = torch.stack(rollouts, dim=1)
            return {"pred_norm_chunks": pred_stack, "c_text": c_text, "c_vis": c_vis}
        finally:
            if needs_eval:
                self.train(was_training)
