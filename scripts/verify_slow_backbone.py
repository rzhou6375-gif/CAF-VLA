from __future__ import annotations

import gc
import hashlib
import os
from pathlib import Path

import torch


_CONFIGS = {
    "12d": "caf_robocasa_12d.yaml",
    "7d": "caf_singletask_100d.yaml",
}
_SEED = 42
_HASH_CHUNK_BYTES = 8 << 20


def _tensor_identity(tensor, *, require_finite=False):
    values = tensor.detach().reshape(-1)
    digest = hashlib.sha256()
    chunk_size = max(1, _HASH_CHUNK_BYTES // values.element_size())
    has_nonzero = False
    for chunk in values.split(chunk_size):
        piece = chunk.cpu()
        if require_finite:
            if not torch.isfinite(piece).all().item():
                raise FloatingPointError("non-finite training value")
            if not has_nonzero:
                has_nonzero = bool(torch.count_nonzero(piece).item())
        digest.update(memoryview(piece.view(torch.uint8).numpy()))
    return (str(tensor.dtype), tuple(tensor.shape), digest.hexdigest()), has_nonzero


def _module_identity(module):
    records = {}
    for kind, entries in (
        ("parameter", module.named_parameters(remove_duplicate=False)),
        ("buffer", module.named_buffers(remove_duplicate=False)),
    ):
        seen = {}
        for name, tensor in entries:
            canonical = seen.get(id(tensor))
            if canonical is None:
                seen[id(tensor)] = name
                identity, _ = _tensor_identity(tensor)
                records[kind, name] = (identity, tensor.requires_grad)
            else:
                records[kind, name] = ("alias", canonical)
    return records


def _embedding_binding(policy):
    vlm = policy.base.qwen_vl_interface.model
    return vlm.get_input_embeddings().weight is vlm.lm_head.weight


def _synthetic_batch(policy):
    generator = torch.Generator(device="cpu").manual_seed(_SEED)
    views = policy.expected_num_views
    horizon = policy.expected_action_horizon
    return {
        "rgb": torch.randint(0, 256, (1, views, 256, 256, 3), dtype=torch.uint8, generator=generator),
        "actions": torch.randn((1, horizon, policy.expected_action_dim), generator=generator),
        "states": torch.randn((1, 1, policy.expected_state_dim), generator=generator),
        "langs": ["Pick up the object and place it in the container."],
        "action_valid_mask": torch.ones((1, horizon)),
    }


def _training_identity(policy, batch):
    gradients = {name: None for name, param in policy.named_parameters() if param.requires_grad}
    handles = []
    nonzero = set()

    def capture(name):
        def collect(param):
            if gradients[name] is not None:
                raise RuntimeError(f"gradient accumulated more than once for {name}")
            try:
                identity, has_nonzero = _tensor_identity(param.grad, require_finite=True)
            except FloatingPointError as exc:
                raise FloatingPointError(f"non-finite gradient for {name}") from exc
            gradients[name] = identity
            if has_nonzero:
                nonzero.add(name)
            param.grad = None

        return collect

    try:
        for name, param in policy.named_parameters():
            if param.requires_grad:
                handles.append(param.register_post_accumulate_grad_hook(capture(name)))
        loss = policy(batch)["action_loss"]
        if loss.ndim != 0:
            raise ValueError(f"expected scalar Slow action loss, got shape {tuple(loss.shape)}")
        loss_identity, _ = _tensor_identity(loss, require_finite=True)
        loss.backward()
    finally:
        for handle in handles:
            handle.remove()
    for prefix in ("base.qwen_vl_interface.", "base.action_model."):
        if not any(name.startswith(prefix) for name in nonzero):
            raise RuntimeError(f"Slow forward did not produce a nonzero gradient for {prefix}")
    return loss_identity, gradients


def _load_policy(config_name, source, vlact):
    from omegaconf import OmegaConf
    from caf_vla.starvla_slow import (
        QwenGR00TCAFSlow,
        freeze_visual_and_lm_head,
        load_vlact_shared_backbone,
    )
    from scripts.init_action_head import build_seeded_framework
    from starVLA.model.framework.share_tools import apply_config_compat

    config_file = Path(__file__).resolve().parents[1] / "configs" / config_name
    cfg = apply_config_compat(OmegaConf.load(config_file))
    cfg.framework.qwenvl.base_vlm = str(source)
    framework = build_seeded_framework(cfg, _SEED)
    audit = None
    if vlact is not None:
        audit = load_vlact_shared_backbone(
            qwen_groot=framework,
            ckpt_path=str(vlact),
            expected_sha256=str(cfg.framework.vlact_expected_sha256),
        )
    vlm = framework.qwen_vl_interface.model
    vlm.config.use_cache = False
    if cfg.trainer.gradient_checkpointing and config_name == _CONFIGS["7d"]:
        vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vision_mode = str(cfg.trainer.vision_train_mode)
    unfreeze_last = int(cfg.trainer.unfreeze_vit_last_n)
    freeze_visual_and_lm_head(
        framework, unfreeze_vit_last_n=unfreeze_last, vision_train_mode=vision_mode
    )
    action = cfg.framework.action_model
    policy = QwenGR00TCAFSlow(
        qwen_groot=framework,
        expected_action_horizon=int(action.action_horizon),
        expected_action_dim=int(action.action_dim),
        expected_state_dim=int(action.state_dim),
        expected_num_views=int(cfg.datasets.vla_data.num_views),
        deepstack_idx=int(cfg.framework.deepstack_idx),
        unfreeze_vit_last_n=unfreeze_last,
        vision_train_mode=vision_mode,
        visual_tap=str(cfg.framework.visual_tap),
    )
    return policy, audit


def _inspect_candidate(config_name, source, vlact, device):
    policy, audit = _load_policy(config_name, source, vlact)
    tied = _embedding_binding(policy)
    if audit is not None and tied != audit["tied_embeddings"]:
        raise ValueError("VLAct audit and physical input/output embedding binding disagree")
    state = _module_identity(policy)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    policy.to(device=device, dtype=dtype).train()
    if _embedding_binding(policy) != tied:
        raise ValueError("moving the Slow policy changed its embedding binding")
    torch.manual_seed(_SEED)
    loss, gradients = _training_identity(policy, _synthetic_batch(policy))
    return (tied, state, loss, gradients), audit


def _assert_same(recipe, original, candidate):
    old_tied, old_state, old_loss, old_gradients = original
    new_tied, new_state, new_loss, new_gradients = candidate
    if old_tied != new_tied:
        raise ValueError(f"{recipe} input/output embedding binding differs")
    for label, old, new in (("state", old_state, new_state), ("gradient", old_gradients, new_gradients)):
        if old.keys() != new.keys():
            missing = sorted(old.keys() - new.keys())
            extra = sorted(new.keys() - old.keys())
            raise ValueError(f"{recipe} {label} inventory differs: missing={missing[:5]}, extra={extra[:5]}")
        for name, identity in old.items():
            if identity != new[name]:
                raise ValueError(f"{recipe} {label} differs for {name}")
    if old_loss != new_loss:
        raise ValueError(f"{recipe} Slow action loss differs")


def verify_export(qwen: Path, vlact: Path, exported: Path, *, device: str) -> dict:
    from caf_vla.precision import enforce_strict_fp32_no_tf32

    qwen, vlact, exported = (path.resolve(strict=True) for path in (qwen, vlact, exported))
    if not qwen.is_dir() or not vlact.is_file() or not exported.is_dir() or qwen == exported:
        raise ValueError("expected distinct Qwen source and export directories and a VLAct checkpoint file")
    target = torch.device(device)
    if target.type not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported Slow verification device: {target}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch_devices = []
    if target.type == "cuda":
        with torch.cuda.device(target):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"Slow verification requires native CUDA BF16 on {target}")
            torch_devices.append(torch.cuda.current_device())
    enforce_strict_fp32_no_tf32()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    audits = {}
    try:
        with torch.random.fork_rng(devices=torch_devices):
            for recipe, config_name in _CONFIGS.items():
                original, audit = _inspect_candidate(config_name, qwen, vlact, target)
                gc.collect()
                if target.type == "cuda":
                    torch.cuda.empty_cache()
                candidate, _ = _inspect_candidate(config_name, exported, None, target)
                _assert_same(recipe, original, candidate)
                if not isinstance(audit, dict):
                    raise RuntimeError(f"{recipe} did not produce a VLAct load audit")
                audits[recipe] = audit
                gc.collect()
                if target.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)
    return audits
