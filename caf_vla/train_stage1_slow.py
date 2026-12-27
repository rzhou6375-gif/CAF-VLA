from __future__ import annotations
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import argparse
from datetime import timedelta
import hashlib
import tempfile
import json
from contextlib import contextmanager, nullcontext
import random
import socket
import stat
import sys
import time
import uuid
from pathlib import Path
from typing import List, Optional
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as tmp_mp
from torch.utils.data import DataLoader, Sampler

try:
    tmp_mp.set_sharing_strategy("file_system")
except Exception:
    pass
from caf_vla.ckpt_io import _key_lock, stage_ckpt_for_load
from scripts.init_action_head import _file_sha256, _state_dict_sha256, verify_init_payload
from caf_vla.precision import enforce_strict_fp32_no_tf32
from caf_vla.data_pack import MimicGenStage1Dataset
from caf_vla.starvla_slow import (
    QwenGR00TCAFSlow,
    compute_module_state_sha256,
    freeze_visual_and_lm_head,
    is_ditb_boundary_param_name,
    load_vlact_shared_backbone,
    resolve_vision_train_mode,
)


def collate_starvla_list(batch: List[dict]) -> dict:
    rgb = torch.from_numpy(np.stack([ex["image"] for ex in batch])).contiguous()
    if rgb.dtype != torch.uint8 or rgb.ndim != 5 or rgb.shape[1] not in (2, 3) or rgb.shape[2:] != (256, 256, 3):
        raise ValueError("Invalid training RGB batch")
    return {"rgb": rgb, "examples": [{k: v for k, v in item.items() if k != "image"} for item in batch]}


def validate_global_batch(global_batch, expected_batch, smoke):
    if expected_batch is not None and not smoke and global_batch != int(expected_batch):
        raise ValueError(f"global_batch={global_batch} != expected_global_batch={expected_batch}")


def validate_kitchen_registry(tasks, smoke):
    from caf_vla.robocasa_adapter import RC24_TASKS, RC10_TASKS

    if tuple(tasks) not in (RC24_TASKS, RC10_TASKS) and not (
        smoke and len(tasks) == 1 and tasks[0] in RC24_TASKS
    ):
        raise ValueError("Unrecognized kitchen registry")


def schedule_identity(trainer, max_grad_norm, weights):
    return {
        "lr_scheduler_type": str(trainer.lr_scheduler_type),
        "scheduler_specific_kwargs": dict(trainer.scheduler_specific_kwargs),
        "max_grad_norm": float(max_grad_norm),
        "csdw_weights_sha256": hashlib.sha256(weights.tobytes()).hexdigest() if weights is not None else None,
    }


def _seed_dataloader_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2:
        return True
    low = name.lower()
    return any(
        (
            tok in low
            for tok in (
                ".bias",
                "norm",
                "embed",
                "pos_embed",
                "position_embedding",
                "future_tokens",
                "rotary",
            )
        )
    )


def freeze_smoke_language(interface, stats):
    root = interface.model
    vision = getattr(root, "model", root).visual
    visual_ids = {id(p) for p in vision.parameters()}
    for param in interface.parameters():
        if id(param) not in visual_ids:
            param.requires_grad_(False)
            if param.is_floating_point():
                param.data = param.data.to(dtype=torch.bfloat16)
    stats.update(trainable_llm_params=0, embed_tokens_trainable=False, smoke_frozen_language=True)


def build_canonical_param_groups(
    model: QwenGR00TCAFSlow,
    lr_vlm: float,
    lr_act: float,
    wd: float,
    lr_vit: float = 5e-06,
    decoupled_wd: bool = False,
    lr_dit_trunk: Optional[float] = None,
    wd_dit_trunk: Optional[float] = None,
    smoke: bool = False,
) -> list:
    vis_mod = model._vis_module
    vis_ids = {id(p) for p in vis_mod.parameters()}

    def _split(named_iter, exclude_ids: Optional[set] = None, name_pred=None):
        dec, nodec = ([], [])
        seen = set()
        for name, p in named_iter:
            if not p.requires_grad:
                continue
            if name_pred is not None and (not bool(name_pred(name))):
                continue
            pid = id(p)
            if pid in seen or (exclude_ids is not None and pid in exclude_ids):
                continue
            seen.add(pid)
            if decoupled_wd and _is_no_decay_param(name, p):
                nodec.append(p)
            else:
                dec.append(p)
        return (dec, nodec)

    vlm_dec, vlm_nodec = _split(model.base.qwen_vl_interface.named_parameters(), exclude_ids=vis_ids)
    vit_dec, vit_nodec = _split(vis_mod.named_parameters())
    use_trunk_split = lr_dit_trunk is not None or wd_dit_trunk is not None
    eff_lr_trunk = float(lr_act if lr_dit_trunk is None else lr_dit_trunk)
    eff_wd_trunk = float(wd if wd_dit_trunk is None else wd_dit_trunk)
    if use_trunk_split:
        act_bnd_dec, act_bnd_nodec = _split(
            model.base.action_model.named_parameters(), name_pred=is_ditb_boundary_param_name
        )
        act_trk_dec, act_trk_nodec = _split(
            model.base.action_model.named_parameters(), name_pred=lambda n: not is_ditb_boundary_param_name(n)
        )
        assert len(act_bnd_dec) + len(act_bnd_nodec) > 0 and len(act_trk_dec) + len(act_trk_nodec) > 0
        act_dec, act_nodec = ([], [])
    else:
        act_dec, act_nodec = _split(model.base.action_model.named_parameters())
        act_bnd_dec, act_bnd_nodec, act_trk_dec, act_trk_nodec = ([], [], [], [])
        assert len(act_dec) + len(act_nodec) > 0
    if bool(vlm_dec or vlm_nodec) == smoke:
        raise ValueError("Unexpected language model training mode")
    if model.vision_train_mode in ("full", "tail"):
        assert (
            len(vit_dec) + len(vit_nodec) > 0
        ), f"vision_train_mode='{model.vision_train_mode}' produced 0 trainable ViT params!"
    groups = []
    if decoupled_wd:
        if vlm_dec:
            groups.append(
                {"name": "qwen_vl_interface_decay", "params": vlm_dec, "lr": lr_vlm, "weight_decay": wd}
            )
        if vlm_nodec:
            groups.append(
                {"name": "qwen_vl_interface_no_decay", "params": vlm_nodec, "lr": lr_vlm, "weight_decay": 0.0}
            )
        if use_trunk_split:
            if act_trk_dec:
                groups.append(
                    {
                        "name": "action_model_trunk_decay",
                        "params": act_trk_dec,
                        "lr": eff_lr_trunk,
                        "weight_decay": eff_wd_trunk,
                    }
                )
            if act_trk_nodec:
                groups.append(
                    {
                        "name": "action_model_trunk_no_decay",
                        "params": act_trk_nodec,
                        "lr": eff_lr_trunk,
                        "weight_decay": 0.0,
                    }
                )
            if act_bnd_dec:
                groups.append(
                    {
                        "name": "action_model_boundary_decay",
                        "params": act_bnd_dec,
                        "lr": lr_act,
                        "weight_decay": wd,
                    }
                )
            if act_bnd_nodec:
                groups.append(
                    {
                        "name": "action_model_boundary_no_decay",
                        "params": act_bnd_nodec,
                        "lr": lr_act,
                        "weight_decay": 0.0,
                    }
                )
        else:
            if act_dec:
                groups.append(
                    {"name": "action_model_decay", "params": act_dec, "lr": lr_act, "weight_decay": wd}
                )
            if act_nodec:
                groups.append(
                    {"name": "action_model_no_decay", "params": act_nodec, "lr": lr_act, "weight_decay": 0.0}
                )
        if vit_dec:
            groups.append({"name": "vit_unfrozen_decay", "params": vit_dec, "lr": lr_vit, "weight_decay": wd})
        if vit_nodec:
            groups.append(
                {"name": "vit_unfrozen_no_decay", "params": vit_nodec, "lr": lr_vit, "weight_decay": 0.0}
            )
    else:
        if vlm_dec:
            groups.append({"name": "qwen_vl_interface", "params": vlm_dec, "lr": lr_vlm, "weight_decay": wd})
        if use_trunk_split:
            groups.append(
                {
                    "name": "action_model_trunk",
                    "params": act_trk_dec,
                    "lr": eff_lr_trunk,
                    "weight_decay": eff_wd_trunk,
                }
            )
            groups.append(
                {"name": "action_model_boundary", "params": act_bnd_dec, "lr": lr_act, "weight_decay": wd}
            )
        else:
            groups.append({"name": "action_model", "params": act_dec, "lr": lr_act, "weight_decay": wd})
        if vit_dec:
            groups.append({"name": "vit_unfrozen", "params": vit_dec, "lr": lr_vit, "weight_decay": wd})
    all_ids = [id(p) for g in groups for p in g["params"]]
    assert len(all_ids) == len(set(all_ids)), "Duplicate parameter detected across optimizer param groups!"
    req_ids = {id(p) for p in model.base.parameters() if p.requires_grad}
    assert (
        set(all_ids) == req_ids
    ), f"Optimizer param groups mismatch trainable base params: groups={len(all_ids)} vs trainable={len(req_ids)}"
    return groups


def build_resolved_deepspeed_dict(
    ds_json_path: str, per_device_batch_size: int, grad_accum: int, world_size: int, max_grad_norm: float
) -> dict:
    ds_dict = json.loads(Path(ds_json_path).read_text(encoding="utf-8"))
    assert (
        int(ds_dict.get("zero_optimization", {}).get("stage", -1)) == 2
    ), f"Expected DeepSpeed ZeRO stage 2 in {ds_json_path}!"
    assert (
        "optimizer" not in ds_dict and "scheduler" not in ds_dict
    ), f"DeepSpeed JSON {ds_json_path} must NOT declare optimizer/scheduler (managed in Python)!"
    ds_dict["train_micro_batch_size_per_gpu"] = int(per_device_batch_size)
    ds_dict["gradient_accumulation_steps"] = int(grad_accum)
    ds_dict["train_batch_size"] = int(per_device_batch_size * grad_accum * max(world_size, 1))
    ds_dict["gradient_clipping"] = float(max_grad_norm)
    return ds_dict


def extract_clean_base_state_dict(full_state_dict: dict) -> dict:
    out = {}
    for k, v in full_state_dict.items():
        if k.startswith("base."):
            out[k[len("base.") :]] = v.detach().to(
                device="cpu", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype
            )
    assert len(out) > 0, "Extracted empty 'base.' state_dict!"
    return out


class ResumeSampler(Sampler):
    block_size = 8192

    def __init__(self, weights, seed, consumed):
        self.weights = weights
        self.seed = seed
        self.consumed = consumed

    def __iter__(self):
        block, offset = divmod(self.consumed, self.block_size)
        while True:
            generator = torch.Generator().manual_seed(self.seed + 1000003 * block)
            indices = torch.multinomial(self.weights, self.block_size, replacement=True, generator=generator)
            yield from indices[offset:].tolist()
            offset = 0
            block += 1


@contextmanager
def host_save_lock():
    uid_s = f"_{os.geteuid()}" if hasattr(os, "geteuid") else ""
    path = Path(os.environ.get("CAF_LOCAL_LOCK_DIR", tempfile.gettempdir())) / f"caf_vla_zero2_save{uid_s}.lock"
    with _key_lock(path):
        yield


def _sync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _sync_file(path):
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def durable_replace(src, dst):
    from scripts.cluster import job_fence

    if not src.is_symlink():
        _sync_file(src)
    with job_fence():
        os.replace(src, dst)
        _sync_dir(dst.parent)


_RESUME_STAGING_MARKER = ".caf_staging"


def _is_real_path(path) -> bool:
    return isinstance(path, Path)


def _lstat_or_none(path):
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _sync_rank_error(local_err: Optional[str]) -> None:
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local_err)
        errs = [f"rank={i}: {msg}" for i, msg in enumerate(gathered) if msg]
        if errs:
            raise RuntimeError("Cross-rank resume/state verification failed: " + " | ".join(errs[:4]))
    elif local_err:
        raise RuntimeError(local_err)


def _managed_resume_target(link, *, retries: int = 3, retry_delay: float = 0.2):
    if _is_real_path(link):
        last_exc = None
        for attempt in range(max(1, int(retries))):
            try:
                st = _lstat_or_none(link)
                if st is None:
                    return None
                if not stat.S_ISLNK(st.st_mode):
                    raise RuntimeError("Refusing to overwrite a non-managed resume path")
                target = link.resolve(strict=True)
                parent_resolved = link.parent.resolve(strict=True)
                if not target.is_dir() or target.parent != parent_resolved or not target.name.startswith(".resume-"):
                    raise RuntimeError("Unexpected resume target")
                return target
            except RuntimeError:
                raise
            except (FileNotFoundError, OSError) as exc:
                last_exc = exc
                if attempt + 1 < max(1, int(retries)):
                    time.sleep(retry_delay)
        raise RuntimeError(
            f"Broken or unreadable resume_state symlink at {link}: {last_exc}; "
            "refusing to unlink symlink or restart from step 0"
        ) from last_exc
    if not link.is_symlink():
        if link.exists():
            raise RuntimeError("Refusing to overwrite a non-managed resume path")
        return None
    if not link.exists():
        raise RuntimeError(
            f"Broken or unreadable resume_state symlink at {link}; "
            "refusing to unlink symlink or restart from step 0"
        )
    target = link.resolve(strict=True)
    if target.parent != link.parent.resolve() or not target.name.startswith(".resume-"):
        raise RuntimeError("Unexpected resume target")
    return target


def _is_checkpoint_artifact_name(name: str) -> bool:
    low = name.lower()
    if low in ("resume_meta.json", "model.safetensors", "pytorch_model.bin", "optimizer.bin"):
        return True
    if low.endswith(("model_states.pt", "optim_states.pt")):
        return True
    if low.startswith("random_states_") and low.endswith(".pkl"):
        return True
    if low.startswith("custom_checkpoint_") and low.endswith(".pkl"):
        return True
    return False


def _slot_has_meta_or_unknown(slot, *, protect_artifacts: bool = True) -> bool:
    meta_p = slot / "resume_meta.json"
    if _is_real_path(slot):
        try:
            st = _lstat_or_none(meta_p)
            if st is not None:
                return True
        except OSError:
            return True
    else:
        try:
            if meta_p.is_file() or meta_p.exists():
                return True
        except OSError:
            return True
    if protect_artifacts:
        try:
            for p in slot.rglob("*"):
                if _is_checkpoint_artifact_name(p.name):
                    return True
        except OSError:
            return True
    return False


def _validate_resume_slot_files(
    slot: Path,
    rmeta: dict,
    *,
    expected_world_size: Optional[int] = None,
    no_deepspeed: bool = False,
    require_in_manifest: bool = False,
) -> None:
    if not isinstance(rmeta, dict):
        raise ValueError("resume_meta.json must be a JSON object")
    files = rmeta.get("slot_files")
    if not isinstance(files, list) or not files or any(not isinstance(v, str) or not v for v in files):
        raise ValueError("Invalid or empty slot_files in resume_meta.json")
    if len(set(files)) != len(files):
        raise ValueError("Duplicate entries in resume_meta.json slot_files")
    slot_res = slot.resolve(strict=True)
    norm_files = []
    for rel in files:
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise RuntimeError(f"Unsafe relative path in slot_files: {rel!r}")
        fp = slot / rel_p
        if fp.is_symlink() or not fp.resolve(strict=True).is_relative_to(slot_res) or not fp.is_file():
            raise FileNotFoundError(f"Missing or unsafe resume artifact declared in slot_files: {rel}")
        if fp.stat().st_size <= 0:
            raise ValueError(f"Empty resume artifact declared in slot_files: {rel}")
        norm_files.append(rel_p.as_posix())
    if expected_world_size is not None:
        ws = int(expected_world_size)
        check_files = set(norm_files)
        if not require_in_manifest:
            for dp in slot_res.rglob("*"):
                if dp.is_file() and (not dp.is_symlink()) and dp.stat().st_size > 0:
                    check_files.add(dp.relative_to(slot_res).as_posix())
        if not any(Path(f).name.startswith("custom_checkpoint_") and f.endswith(".pkl") for f in check_files):
            raise RuntimeError("Resume slot missing registered LR scheduler checkpoint (custom_checkpoint_*.pkl)")
        for r_idx in range(ws):
            rng_name = f"random_states_{r_idx}.pkl"
            if not any(f == rng_name or f.endswith("/" + rng_name) for f in check_files):
                raise RuntimeError(f"Resume slot missing per-rank RNG file: {rng_name}")
        if not no_deepspeed:
            model_dirs = {Path(f).parent.as_posix() for f in check_files if f.endswith("model_states.pt")}
            if not model_dirs:
                raise RuntimeError("DeepSpeed resume slot missing model_states.pt")
            matched_dir = False
            for mdir in model_dirs:
                dir_opts = [
                    Path(f).name
                    for f in check_files
                    if Path(f).parent.as_posix() == mdir and f.endswith("optim_states.pt")
                ]
                if all(any(f"_rank_{r_idx}_" in name for name in dir_opts) for r_idx in range(ws)):
                    matched_dir = True
                    break
            if not matched_dir:
                raise RuntimeError(
                    f"DeepSpeed resume slot missing complete per-rank optim_states.pt shards (0..{ws - 1}) alongside model_states.pt"
                )
        else:
            has_model = any(
                (Path(f).name in ("model.safetensors", "pytorch_model.bin")
                 or (
                     f.endswith((".safetensors", ".bin", ".pt"))
                     and "optim" not in Path(f).name.lower()
                     and "sched" not in Path(f).name.lower()
                 ))
                for f in check_files
            )
            has_opt = any("optimizer" in Path(f).name.lower() or "optim" in Path(f).name.lower() for f in check_files)
            if not (has_model and has_opt):
                raise RuntimeError("DDP resume slot missing model or optimizer state files")


def _max_logged_step(out_dir) -> int:
    if not _is_real_path(out_dir):
        return 0
    log_p = out_dir / "train_log.jsonl"
    try:
        st = _lstat_or_none(log_p)
    except OSError as exc:
        raise RuntimeError(f"Cannot inspect {log_p}: {exc}") from exc
    if st is None or st.st_size == 0:
        return 0
    max_step = 0
    try:
        lines = log_p.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Cannot read {log_p}: {exc}") from exc
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        if isinstance(rec, dict) and type(rec.get("step")) is int and rec["step"] > max_step:
            max_step = rec["step"]
    return max_step


def _slot_is_provably_staging_only(slot) -> bool:
    if slot.is_symlink() or not slot.is_dir():
        return False
    if _slot_has_meta_or_unknown(slot):
        return False
    marker = slot / _RESUME_STAGING_MARKER
    try:
        if not marker.is_file() or marker.is_symlink() or marker.read_text(encoding="utf-8") != slot.name:
            return False
    except OSError:
        return False
    try:
        files = list(slot.rglob("*"))
    except OSError:
        return False
    if any(p.name == "resume_meta.json" for p in files):
        return False
    return True


def discover_resume_state(out_dir, *, resume_save_every_steps: Optional[int] = None, retries: int = 3):
    current = _managed_resume_target(out_dir / "resume_state", retries=retries)
    if current is not None:
        if _is_real_path(current):
            try:
                rmeta = json.loads((current / "resume_meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Active resume_state target {current} has unreadable resume_meta.json: {exc}") from exc
            _validate_resume_slot_files(current, rmeta)
        return current
    try:
        siblings = sorted(out_dir.glob(".resume-*"), key=lambda p: p.name)
    except OSError as exc:
        raise RuntimeError(f"Cannot enumerate resume slots under {out_dir}: {exc}") from exc
    protected = []
    for slot in siblings:
        if not _slot_is_provably_staging_only(slot):
            protected.append(slot.name)
    if protected:
        raise RuntimeError(
            f"resume_state symlink is missing in {out_dir}, but {len(protected)} recoverable or unknown "
            f".resume-* slot(s) exist ({', '.join(protected[:6])}); refusing to delete candidates, guess by mtime, "
            "or silently restart from step 0"
        )
    if resume_save_every_steps is not None and int(resume_save_every_steps) > 0:
        max_step = _max_logged_step(out_dir)
        if max_step >= int(resume_save_every_steps):
            raise RuntimeError(
                f"Prior train_log.jsonl in {out_dir} reached step={max_step} (>= resume_save_every_steps="
                f"{int(resume_save_every_steps)}), but no resume_state symlink exists; refusing to silently restart from step 0"
            )
    return None


def _snapshot_rng_state() -> dict:
    snap = {
        "random_state": random.getstate(),
        "numpy_random_seed": np.random.get_state(),
        "torch_manual_seed": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        snap["torch_cuda_manual_seed"] = [t.clone() for t in torch.cuda.get_rng_state_all()]
    return snap


def _restore_rng_state(snap: dict) -> None:
    random.setstate(snap["random_state"])
    np.random.set_state(snap["numpy_random_seed"])
    torch.set_rng_state(snap["torch_manual_seed"])
    if torch.cuda.is_available() and "torch_cuda_manual_seed" in snap:
        torch.cuda.set_rng_state_all(snap["torch_cuda_manual_seed"])


def _numpy_rng_equal(a, b) -> bool:
    if not (isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b)):
        return False
    for xa, xb in zip(a, b):
        if isinstance(xa, np.ndarray) or isinstance(xb, np.ndarray):
            if not (isinstance(xa, np.ndarray) and isinstance(xb, np.ndarray) and xa.dtype == xb.dtype and np.array_equal(xa, xb)):
                return False
        elif xa != xb:
            return False
    return True


def _verify_restored_training_state(
    accelerator,
    res_p: Path,
    rmeta: dict,
    model,
    optimizer,
    lr_scheduler,
    expected_num_groups: int,
    rank: int,
    no_deepspeed: bool,
) -> None:
    succ = int(rmeta["successful_steps"])
    live_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    sched_lrs = [float(x) for x in lr_scheduler.get_last_lr()]
    if len(live_lrs) != int(expected_num_groups) or len(sched_lrs) != int(expected_num_groups):
        raise RuntimeError(
            f"Restored param_group count mismatch: optimizer={len(live_lrs)}, scheduler={len(sched_lrs)}, expected={expected_num_groups}"
        )
    if not np.allclose(live_lrs, sched_lrs, rtol=1e-05, atol=1e-12):
        raise RuntimeError(f"Restored LR mismatch before step {succ + 1}: optimizer={live_lrs} vs scheduler={sched_lrs}")
    sched_epoch = getattr(lr_scheduler, "last_epoch", None)
    if sched_epoch is None or int(sched_epoch) != succ:
        raise RuntimeError(f"Restored lr_scheduler.last_epoch={sched_epoch!r} != successful_steps={succ}")
    inner_opt = getattr(optimizer, "optimizer", optimizer)
    base_opt = getattr(inner_opt, "optimizer", inner_opt)
    opt_state = getattr(base_opt, "state", None)
    if not isinstance(opt_state, dict) or len(opt_state) == 0:
        raise RuntimeError("Restored optimizer state is empty after load_state")
    matched_succ_step = False
    for idx_s, st_entry in enumerate(opt_state.values()):
        if not isinstance(st_entry, dict):
            continue
        st_step = st_entry.get("step")
        if st_step is not None:
            step_val = int(round(float(st_step.item()))) if torch.is_tensor(st_step) else int(round(float(st_step)))
            if not no_deepspeed:
                if step_val != succ:
                    raise RuntimeError(f"Restored optimizer state[{idx_s}].step={step_val} != successful_steps={succ}")
                matched_succ_step = True
            else:
                if not (0 < step_val <= succ):
                    raise RuntimeError(f"Restored DDP optimizer state[{idx_s}].step={step_val} out of (0, {succ}]")
                if step_val == succ:
                    matched_succ_step = True
        for k_m in ("exp_avg", "exp_avg_sq"):
            t_m = st_entry.get(k_m)
            if t_m is None or (not torch.is_tensor(t_m)) or t_m.dtype != torch.float32 or (not bool(torch.isfinite(t_m).all().item())):
                raise RuntimeError(f"Restored optimizer state[{idx_s}].{k_m} invalid (dtype={getattr(t_m, 'dtype', None)})")
    if not matched_succ_step:
        raise RuntimeError(f"No restored optimizer state entry matched successful_steps={succ}")
    if not no_deepspeed:
        fp32_parts = getattr(inner_opt, "single_partition_of_fp32_groups", None)
        if not isinstance(fp32_parts, (list, tuple)) or len(fp32_parts) == 0:
            raise RuntimeError("Restored DeepSpeed ZeRO-2 missing FP32 master partitions")
        for idx_p, part_t in enumerate(fp32_parts):
            if (not torch.is_tensor(part_t)) or part_t.dtype != torch.float32 or (not bool(torch.isfinite(part_t).all().item())):
                raise RuntimeError(f"Restored DeepSpeed FP32 partition[{idx_p}] invalid or non-finite")
    else:
        for pname, pval in model.named_parameters():
            if pval.requires_grad and (not bool(torch.isfinite(pval.detach()).all().item())):
                raise RuntimeError(f"Restored model parameter non-finite: {pname}")
    rng_path = res_p / f"random_states_{rank}.pkl"
    if not rng_path.is_file():
        raise FileNotFoundError(f"Missing per-rank RNG file during post-load verification: {rng_path}")
    exp_rng = torch.load(rng_path, map_location="cpu", weights_only=False)
    if not isinstance(exp_rng, dict):
        raise RuntimeError(f"Corrupt RNG state file {rng_path}")
    if "random_state" not in exp_rng or random.getstate() != exp_rng["random_state"]:
        raise RuntimeError(f"Python RNG state did not match {rng_path.name} after load_state")
    if "numpy_random_seed" not in exp_rng or not _numpy_rng_equal(np.random.get_state(), exp_rng["numpy_random_seed"]):
        raise RuntimeError(f"NumPy RNG state did not match {rng_path.name} after load_state")
    exp_cpu = exp_rng.get("torch_manual_seed")
    if not torch.is_tensor(exp_cpu) or not torch.equal(torch.get_rng_state(), exp_cpu):
        raise RuntimeError(f"Torch CPU RNG state did not match {rng_path.name} after load_state")
    if torch.cuda.is_available():
        exp_cuda = exp_rng.get("torch_cuda_manual_seed")
        if exp_cuda is None:
            raise RuntimeError(f"Missing torch_cuda_manual_seed in {rng_path.name}")
        live_cuda = torch.cuda.get_rng_state_all()
        if isinstance(exp_cuda, list):
            if len(live_cuda) != len(exp_cuda) or not all(
                torch.is_tensor(a) and torch.is_tensor(b) and torch.equal(a, b) for a, b in zip(live_cuda, exp_cuda)
            ):
                raise RuntimeError(f"Torch CUDA RNG state_all did not match {rng_path.name} after load_state")
        elif torch.is_tensor(exp_cuda):
            if not torch.equal(torch.cuda.get_rng_state(accelerator.device), exp_cuda):
                raise RuntimeError(f"Torch CUDA RNG state did not match {rng_path.name} after load_state")
        else:
            raise RuntimeError(f"Unexpected torch_cuda_manual_seed type in {rng_path.name}")


def _retire_slot(slot):
    receipt = slot / "resume_meta.json"
    owned = json.loads(receipt.read_text(encoding="utf-8"))["slot_files"]
    slot_res = slot.resolve()
    directories = {slot}
    for name in owned:
        path = slot / name
        if not path.resolve().is_relative_to(slot_res) or path.is_symlink():
            raise RuntimeError("Unsafe resume artifact")
        directories.update(parent for parent in path.parents if parent.is_relative_to(slot))
        path.unlink(missing_ok=True)
    for extra in list(slot.rglob("*")):
        if extra.is_symlink():
            raise RuntimeError("Unsafe resume artifact")
        if extra.is_file() and _is_checkpoint_artifact_name(extra.name):
            if not extra.resolve().is_relative_to(slot_res):
                raise RuntimeError("Unsafe resume artifact")
            directories.update(parent for parent in extra.parents if parent.is_relative_to(slot))
            extra.unlink(missing_ok=True)
    receipt.unlink(missing_ok=True)
    (slot / _RESUME_STAGING_MARKER).unlink(missing_ok=True)
    for directory in sorted(directories, key=lambda x: len(x.parts), reverse=True):
        directory.rmdir()


def publish_resume(staging, link, *, expected_world_size: Optional[int] = None, no_deepspeed: bool = False):
    from scripts.cluster import job_fence

    old = _managed_resume_target(link)
    if (
        staging.parent != link.parent
        or not staging.name.startswith(".resume-")
        or not (staging / "resume_meta.json").is_file()
    ):
        raise ValueError("Incomplete resume slot")
    meta_doc = json.loads((staging / "resume_meta.json").read_text(encoding="utf-8"))
    if not isinstance(meta_doc, dict) or "slot_files" not in meta_doc:
        raise ValueError("Incomplete resume slot metadata")
    exp_ws = expected_world_size
    if exp_ws is None and type(meta_doc.get("world_size")) is int and meta_doc["world_size"] > 0:
        exp_ws = int(meta_doc["world_size"])
    eff_no_ds = bool(no_deepspeed or meta_doc.get("no_deepspeed", False) or meta_doc.get("smoke_run", False))
    _validate_resume_slot_files(
        staging,
        meta_doc,
        expected_world_size=exp_ws,
        no_deepspeed=eff_no_ds,
        require_in_manifest=True,
    )
    for directory, subdirs, files in os.walk(staging, topdown=False):
        folder = Path(directory)
        if any((folder / name).is_symlink() for name in files + subdirs):
            raise RuntimeError("Unexpected link in resume export")
        for name in files:
            _sync_file(folder / name)
        _sync_dir(folder)
    _sync_dir(staging.parent)
    temporary = link.with_name(f".link-{uuid.uuid4().hex}")
    temporary.symlink_to(staging.name, target_is_directory=True)
    try:
        durable_replace(temporary, link)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    if old is not None and old != staging.resolve():
        with job_fence():
            _retire_slot(old)


def discard_resume(out_dir):
    from scripts.cluster import job_fence

    if not (out_dir / "TRAINING_COMPLETE.json").is_file():
        raise RuntimeError("Missing completion marker")
    link = out_dir / "resume_state"
    target = _managed_resume_target(link)
    if target is not None:
        with job_fence():
            link.unlink()
            _sync_dir(link.parent)
            _retire_slot(target)


def retire_interrupted_saves(out_dir, *, protected_slot=None):
    current = _managed_resume_target(out_dir / "resume_state")
    if protected_slot is not None:
        prot_res = protected_slot.resolve() if hasattr(protected_slot, "resolve") else protected_slot
        if current is None or current != prot_res:
            return
    completed = False
    try:
        completed = (out_dir / "TRAINING_COMPLETE.json").is_file()
    except OSError:
        completed = False
    protect_artifacts = (protected_slot is None) and (current is None) and (not completed)
    protected_targets = set()
    if current is not None:
        protected_targets.add(current)
    if protected_slot is not None:
        protected_targets.add(protected_slot.resolve() if hasattr(protected_slot, "resolve") else protected_slot)
    for slot in out_dir.glob(".resume-*"):
        if slot.is_symlink() or not slot.is_dir() or slot.resolve() in protected_targets:
            continue
        if _slot_has_meta_or_unknown(slot, protect_artifacts=protect_artifacts):
            continue
        marker = slot / _RESUME_STAGING_MARKER
        try:
            if not marker.is_file() or marker.is_symlink() or marker.read_text(encoding="utf-8") != slot.name:
                continue
        except OSError:
            continue
        files = list(slot.rglob("*"))
        if any(p.name == "resume_meta.json" or (protect_artifacts and _is_checkpoint_artifact_name(p.name)) for p in files):
            continue
        if any(p.is_symlink() or not p.resolve().is_relative_to(slot.resolve()) for p in files):
            raise RuntimeError("Unexpected link in interrupted resume slot")
        for path in sorted(files, key=lambda p: len(p.parts), reverse=True):
            if path.is_dir():
                path.rmdir()
            elif path != marker:
                path.unlink()
        marker.unlink()
        slot.rmdir()


def save_resume(accelerator, out_dir, meta, *, no_deepspeed: bool = False):
    from scripts.cluster import job_fence

    tag = [uuid.uuid4().hex if accelerator.is_main_process else None]
    if dist.is_initialized():
        dist.broadcast_object_list(tag, src=0)
    staging = out_dir / (".resume-" + tag[0])
    lock_cm = None
    prep_err = None
    if accelerator.is_main_process:
        try:
            lock_cm = host_save_lock()
            lock_cm.__enter__()
            with job_fence():
                staging.mkdir()
                (staging / _RESUME_STAGING_MARKER).write_text(staging.name, encoding="utf-8")
        except BaseException as exc:
            prep_err = f"save_resume staging init failed: {type(exc).__name__}: {exc}"
    try:
        _sync_rank_error(prep_err)
        accelerator.wait_for_everyone()
        accelerator.save_state(str(staging))
        accelerator.wait_for_everyone()
        pub_err = None
        if accelerator.is_main_process:
            try:
                meta["slot_files"] = [
                    str(p.relative_to(staging))
                    for p in staging.rglob("*")
                    if p.is_file() and p.name != _RESUME_STAGING_MARKER
                ]
                if not meta["slot_files"]:
                    raise RuntimeError("Empty resume export")
                if no_deepspeed:
                    meta.setdefault("no_deepspeed", True)
                exp_ws = int(meta["world_size"]) if (type(meta.get("world_size")) is int and meta["world_size"] > 0) else None
                eff_no_ds = bool(no_deepspeed or meta.get("no_deepspeed", False) or meta.get("smoke_run", False))
                _validate_resume_slot_files(
                    staging,
                    meta,
                    expected_world_size=exp_ws,
                    no_deepspeed=eff_no_ds,
                    require_in_manifest=True,
                )
                tmp_meta = staging / f".resume_meta.{uuid.uuid4().hex[:8]}.tmp"
                try:
                    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                    with job_fence():
                        os.replace(tmp_meta, staging / "resume_meta.json")
                finally:
                    tmp_meta.unlink(missing_ok=True)
                publish_resume(staging, out_dir / "resume_state")
            except BaseException as exc:
                pub_err = f"save_resume publish failed: {type(exc).__name__}: {exc}"
        _sync_rank_error(pub_err)
        accelerator.wait_for_everyone()
    finally:
        if lock_cm is not None:
            lock_cm.__exit__(None, None, None)


def main() -> None:
    from scripts.cluster import job_fence

    enforce_strict_fp32_no_tf32()
    default_ds = str(Path(__file__).resolve().parent.parent / "configs" / "deepspeed_zero2.json")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, required=True)
    parser.add_argument("--pack_dir", type=str, required=True)
    parser.add_argument("--target_type", type=str, choices=["cmd", "motion"], required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deepspeed_config", type=str, default=default_ds)
    parser.add_argument("--no_deepspeed", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--use_csdw_weights", action="store_true")
    parser.add_argument("--csdw_weights_path", type=str, default=None)
    parser.add_argument("--fold_indices_json", type=str, default=None)
    parser.add_argument("--max_steps_override", type=int, default=None)
    parser.add_argument("--stop_at_step", type=int, default=None)
    parser.add_argument("--per_device_batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--vlact_pretrained_ckpt", type=str, default=None)
    parser.add_argument("--vlact_expected_sha256", type=str, default=None)
    parser.add_argument("--load_vlact_pretrained_ditb", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ditb_boundary_init_std", type=float, default=None)
    parser.add_argument("--lr_dit_trunk", type=float, default=None)
    parser.add_argument("--wd_dit_trunk", type=float, default=None)
    parser.add_argument("--init_action_head_ckpt", type=str, default=None)
    parser.add_argument("--unfreeze_vit_last_n", type=int, default=None)
    parser.add_argument("--vision_train_mode", type=str, default=None, choices=["frozen", "tail", "full"])
    parser.add_argument("--fit_stats_file", type=str, default=None)
    parser.add_argument("--sampling_alpha", type=float, default=None)
    parser.add_argument("--augment_train", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--aug_p_crop", type=float, default=None)
    parser.add_argument("--aug_p_color", type=float, default=None)
    parser.add_argument("--action_ema_decay", type=float, default=None)
    parser.add_argument("--action_ema_warmup", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--weight_decay_override", type=float, default=None)
    parser.add_argument("--warmup_steps_override", type=int, default=None)
    parser.add_argument("--task_override", type=str, default=None)
    parser.add_argument("--logging_frequency_override", type=int, default=None)
    parser.add_argument("--resume_save_every_steps", type=int, default=2000)
    parser.add_argument("--resume_from_state_dir", type=str, default=None)
    parser.add_argument(
        "--starvla_root", type=str, default=os.environ.get("STARVLA_ROOT", "third_party/starVLA")
    )
    args = parser.parse_args()
    if args.starvla_root not in sys.path:
        sys.path.insert(0, args.starvla_root)
    from accelerate import Accelerator, DataLoaderConfiguration, DeepSpeedPlugin
    from accelerate.utils import DistributedType, InitProcessGroupKwargs, set_seed
    from omegaconf import OmegaConf
    from transformers import get_scheduler
    from starVLA.model.framework.base_framework import build_framework
    from starVLA.model.framework.share_tools import apply_config_compat

    cfg = apply_config_compat(OmegaConf.load(args.config_yaml))
    if os.environ.get("CAF_BASE_VLM"):
        cfg.framework.qwenvl.base_vlm = os.environ["CAF_BASE_VLM"]
    if os.environ.get("CAF_VLACT_CKPT") and args.vlact_pretrained_ckpt is None:
        cfg.framework.vlact_pretrained_ckpt = os.environ["CAF_VLACT_CKPT"]
    cfg.framework.qwenvl.base_vlm = str(stage_ckpt_for_load(cfg.framework.qwenvl.base_vlm))
    if cfg.eval.get("allow_tf32", False) is not False or cfg.framework.qwenvl.attn_implementation != "sdpa":
        raise ValueError("Unsupported precision or attention configuration")
    if args.resume_save_every_steps <= 0:
        raise ValueError("Resume interval must be positive")
    assert "CoT_prompt" not in cfg.datasets.vla_data, "Forbidden CoT_prompt detected in YAML!"
    assert list(cfg.datasets.vla_data.obs_image_size) == [256, 256], "Hard contract: 256x256 only!"
    action_horizon = int(cfg.framework.action_model.action_horizon)
    action_dim = int(cfg.framework.action_model.action_dim)
    state_dim = int(cfg.framework.action_model.state_dim)
    num_views = int(cfg.datasets.vla_data.get("num_views", 2))
    assert action_horizon == 16
    assert int(cfg.framework.action_model.repeated_diffusion_steps) == 8
    if (
        state_dim != 11
        or num_views not in (2, 3)
        or action_dim not in (7, 12)
        or int(cfg.framework.action_model.num_inference_timesteps) not in (4, 8)
        or int(cfg.framework.action_model.action_hidden_dim) != 1024
        or int(cfg.framework.action_model.diffusion_model_cfg.output_dim) != 1024
        or cfg.framework.action_model.action_model_type != "DiT-B"
    ):
        raise ValueError("Invalid slow architecture")
    max_steps = int(
        args.max_steps_override if args.max_steps_override is not None else cfg.trainer.max_train_steps
    )
    stop_at_step = int(args.stop_at_step) if args.stop_at_step is not None else max_steps
    assert 1 <= stop_at_step <= max_steps, f"Invalid stop_at_step={stop_at_step} > max_steps={max_steps}!"
    per_dev_bs = int(
        args.per_device_batch_size
        if args.per_device_batch_size is not None
        else cfg.datasets.vla_data.per_device_batch_size
    )
    grad_accum = int(
        args.grad_accum if args.grad_accum is not None else cfg.trainer.gradient_accumulation_steps
    )
    max_grad_norm = float(cfg.trainer.get("max_grad_norm", 1.0))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    global_batch = int(per_dev_bs * grad_accum * max(world_size, 1))
    expected_gb = cfg.trainer.get("expected_global_batch", None)
    validate_global_batch(global_batch, expected_gb, args.smoke)
    vlact_ckpt = (
        args.vlact_pretrained_ckpt
        if args.vlact_pretrained_ckpt is not None
        else cfg.framework.get("vlact_pretrained_ckpt", None)
    )
    vlact_sha = (
        args.vlact_expected_sha256
        if args.vlact_expected_sha256 is not None
        else cfg.framework.get("vlact_expected_sha256", None)
    )
    load_vlact_ditb = bool(
        args.load_vlact_pretrained_ditb
        if args.load_vlact_pretrained_ditb is not None
        else cfg.framework.get("load_vlact_pretrained_ditb", False)
    )
    ditb_bnd_std = float(
        args.ditb_boundary_init_std
        if args.ditb_boundary_init_std is not None
        else cfg.framework.get("ditb_boundary_init_std", 0.02)
    )
    raw_lr_trunk = (
        args.lr_dit_trunk
        if args.lr_dit_trunk is not None
        else cfg.trainer.learning_rate.get("action_model_trunk", None)
    )
    lr_dit_trunk: Optional[float] = None if raw_lr_trunk is None else float(raw_lr_trunk)
    raw_wd_trunk = (
        args.wd_dit_trunk
        if args.wd_dit_trunk is not None
        else cfg.trainer.optimizer.get("weight_decay_dit_trunk", None)
    )
    wd_dit_trunk: Optional[float] = None if raw_wd_trunk is None else float(raw_wd_trunk)
    unfreeze_vit_last_n = int(
        args.unfreeze_vit_last_n
        if args.unfreeze_vit_last_n is not None
        else cfg.trainer.get("unfreeze_vit_last_n", 0)
    )
    raw_vmode = (
        args.vision_train_mode
        if args.vision_train_mode is not None
        else cfg.trainer.get("vision_train_mode", None)
    )
    vision_train_mode = resolve_vision_train_mode(
        vision_train_mode=raw_vmode, unfreeze_vit_last_n=unfreeze_vit_last_n
    )
    visual_tap = str(cfg.framework.get("visual_tap", "deepstack"))
    fit_stats_file = str(
        args.fit_stats_file
        if args.fit_stats_file is not None
        else cfg.datasets.vla_data.get("fit_stats_file", "fit_stats_singletask.json")
    )
    sampling_alpha = float(
        args.sampling_alpha
        if args.sampling_alpha is not None
        else cfg.datasets.vla_data.get("sampling_alpha", 0.0)
    )
    augment_train = bool(
        args.augment_train
        if args.augment_train is not None
        else cfg.datasets.vla_data.get("augment_train", False)
    )
    aug_pad_ag = int(cfg.datasets.vla_data.get("aug_pad_agentview", 0))
    aug_pad_wr = int(cfg.datasets.vla_data.get("aug_pad_wrist", 0))
    aug_p_crop = float(
        args.aug_p_crop if args.aug_p_crop is not None else cfg.datasets.vla_data.get("aug_p_crop", 0.0)
    )
    aug_p_color = float(
        args.aug_p_color if args.aug_p_color is not None else cfg.datasets.vla_data.get("aug_p_color", 0.0)
    )
    action_ema_decay = float(
        args.action_ema_decay
        if args.action_ema_decay is not None
        else cfg.trainer.get("action_ema_decay", 0.0)
    )
    action_ema_warmup = bool(
        args.action_ema_warmup
        if args.action_ema_warmup is not None
        else cfg.trainer.get("action_ema_warmup", False)
    )
    if (
        not vlact_ckpt
        or not vlact_sha
        or load_vlact_ditb
        or vision_train_mode != "full"
        or action_ema_decay != 0.0
        or action_ema_warmup
        or augment_train
        or any((aug_pad_ag, aug_pad_wr, aug_p_crop, aug_p_color))
    ):
        raise ValueError("Expected full visual tuning, scratch action head, raw export and no augmentation")
    decoupled_wd = bool(cfg.trainer.optimizer.get("decoupled_weight_decay", False))
    if args.weight_decay_override is not None:
        cfg.trainer.optimizer.weight_decay = float(args.weight_decay_override)
    if args.warmup_steps_override is not None:
        cfg.trainer.num_warmup_steps = int(args.warmup_steps_override)
    cfg.trainer.save_milestones = [max_steps]
    if args.task_override is not None:
        cfg.datasets.vla_data.tasks = [str(args.task_override).strip()]
    cfg.trainer.max_train_steps = int(max_steps)
    cfg.datasets.vla_data.per_device_batch_size = int(per_dev_bs)
    cfg.trainer.gradient_accumulation_steps = int(grad_accum)
    cfg.trainer.unfreeze_vit_last_n = int(unfreeze_vit_last_n)
    cfg.trainer.vision_train_mode = str(vision_train_mode)
    cfg.datasets.vla_data.fit_stats_file = str(fit_stats_file)
    cfg.datasets.vla_data.sampling_alpha = float(sampling_alpha)
    cfg.datasets.vla_data.augment_train = bool(augment_train)
    cfg.datasets.vla_data.aug_p_crop = float(aug_p_crop)
    cfg.datasets.vla_data.aug_p_color = float(aug_p_color)
    cfg.trainer.action_ema_decay = float(action_ema_decay)
    cfg.trainer.action_ema_warmup = bool(action_ema_warmup)
    if vlact_ckpt is not None:
        cfg.framework.vlact_pretrained_ckpt = str(vlact_ckpt)
    if vlact_sha is not None:
        cfg.framework.vlact_expected_sha256 = str(vlact_sha)
    cfg.framework.load_vlact_pretrained_ditb = bool(load_vlact_ditb)
    cfg.framework.ditb_boundary_init_std = float(ditb_bnd_std)
    if lr_dit_trunk is not None:
        cfg.trainer.learning_rate.action_model_trunk = float(lr_dit_trunk)
    if wd_dit_trunk is not None:
        cfg.trainer.optimizer.weight_decay_dit_trunk = float(wd_dit_trunk)
    dl_cfg = DataLoaderConfiguration(dispatch_batches=False)
    pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=60))
    if args.no_deepspeed:
        accelerator = Accelerator(
            mixed_precision="bf16",
            gradient_accumulation_steps=grad_accum,
            dataloader_config=dl_cfg,
            kwargs_handlers=[pg_kwargs],
        )
    else:
        if "LOCAL_RANK" not in os.environ:
            raise RuntimeError(
                "DeepSpeed Stage-1 requires torchrun or `accelerate launch --config_file configs/accelerate_zero2.yaml` (LOCAL_RANK missing). Pass --no_deepspeed for single-GPU/DDP fallback."
            )
        ds_dict = build_resolved_deepspeed_dict(
            ds_json_path=args.deepspeed_config,
            per_device_batch_size=per_dev_bs,
            grad_accum=grad_accum,
            world_size=world_size,
            max_grad_norm=max_grad_norm,
        )
        ds_plugin = DeepSpeedPlugin(hf_ds_config=ds_dict)
        accelerator = Accelerator(
            deepspeed_plugin=ds_plugin,
            mixed_precision="bf16",
            gradient_accumulation_steps=grad_accum,
            dataloader_config=dl_cfg,
            kwargs_handlers=[pg_kwargs],
        )
    rank = accelerator.process_index
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    discovery_payload = [None, None, False]
    if accelerator.is_main_process:
        try:
            if (out_dir / "TRAINING_COMPLETE.json").exists():
                discovery_payload[2] = True
            else:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                if args.resume_from_state_dir is None:
                    with host_save_lock(), job_fence():
                        found_slot = discover_resume_state(
                            out_dir, resume_save_every_steps=args.resume_save_every_steps
                        )
                        retire_interrupted_saves(out_dir, protected_slot=found_slot)
                    if found_slot is not None:
                        discovery_payload[0] = str(found_slot)
        except BaseException as exc:
            discovery_payload[1] = f"{type(exc).__name__}: {exc}"
    if dist.is_initialized():
        dist.broadcast_object_list(discovery_payload, src=0)
    if discovery_payload[2]:
        raise FileExistsError("This training run is complete")
    if discovery_payload[1] is not None:
        raise RuntimeError(discovery_payload[1])
    if args.resume_from_state_dir is None and discovery_payload[0] is not None:
        args.resume_from_state_dir = str(discovery_payload[0])
    qwen_groot = build_framework(cfg)
    enforce_strict_fp32_no_tf32()
    vlact_audit = None
    if vlact_ckpt:
        vlact_audit = load_vlact_shared_backbone(
            qwen_groot=qwen_groot,
            ckpt_path=str(vlact_ckpt),
            expected_sha256=str(vlact_sha) if vlact_sha else None,
        )
        if accelerator.is_main_process:
            print(f"[Stage-1 VLAct Transfer] {json.dumps(vlact_audit)}", flush=True)
    act_hidden_dim = int(
        cfg.framework.action_model.get(
            "action_hidden_dim", cfg.framework.action_model.get("hidden_size", 1024)
        )
    )
    expected_init_meta = {
        "load_vlact_pretrained_ditb": bool(load_vlact_ditb),
        "vlact_pretrained_sha256": None,
        "ditb_boundary_init_std": float(ditb_bnd_std) if load_vlact_ditb else None,
        "seed": int(args.seed),
        "action_hidden_dim": int(act_hidden_dim),
        "action_dim": int(action_dim),
        "state_dim": int(state_dim),
    }
    if args.init_action_head_ckpt:
        config_sha = _file_sha256(Path(args.config_yaml))
        init_head_p = Path(args.init_action_head_ckpt)
        if accelerator.is_main_process and (not init_head_p.exists()):
            init_head_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_hp = init_head_p.with_name(
                f".{init_head_p.name}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            )
            payload = {
                "__caf_init_meta__": expected_init_meta,
                "state_dict": {k: v.detach().cpu() for k, v in qwen_groot.action_model.state_dict().items()},
            }
            expected_init_meta.update(
                config_sha256=config_sha,
                state_sha256=compute_module_state_sha256(qwen_groot.action_model),
                pt_state_sha256=_state_dict_sha256(payload["state_dict"]),
            )
            torch.save(payload, tmp_hp)
            try:
                os.link(tmp_hp, init_head_p)
                os.unlink(tmp_hp)
                print(f"[Stage-1 InitHead] Saved metadata-bound DiT-B init -> {init_head_p}", flush=True)
            except FileExistsError:
                os.unlink(tmp_hp)
            except OSError:
                if init_head_p.exists():
                    os.unlink(tmp_hp)
                else:
                    os.replace(tmp_hp, init_head_p)
                    print(f"[Stage-1 InitHead] Saved metadata-bound DiT-B init -> {init_head_p}", flush=True)
        accelerator.wait_for_everyone()
        raw_init = torch.load(stage_ckpt_for_load(init_head_p), map_location="cpu", weights_only=True)
        if isinstance(raw_init, dict) and "__caf_init_meta__" in raw_init:
            got_meta = verify_init_payload(raw_init, config_sha, args.seed)
            for mk, mv in expected_init_meta.items():
                assert (
                    got_meta.get(mk) == mv
                ), f"INIT PROVENANCE MISMATCH on '{mk}' in {init_head_p}: file={got_meta.get(mk)} vs expected={mv}! Refusing to overwrite action_model with stale/cross-track init!"
            head_sd = raw_init["state_dict"]
        else:
            raise ValueError("Refusing an unverified action initialization")
        qwen_groot.action_model.load_state_dict(head_sd, strict=True)
        if accelerator.is_main_process:
            print(f"[Stage-1 InitHead] Loaded verified DiT-B init from {init_head_p}", flush=True)
    shared_backbone_sha = (
        vlact_audit["shared_backbone_sha256"]
        if (isinstance(vlact_audit, dict) and vlact_audit.get("shared_backbone_sha256"))
        else compute_module_state_sha256(qwen_groot.qwen_vl_interface)
    )
    action_head_init_sha = compute_module_state_sha256(qwen_groot.action_model)
    if args.init_action_head_ckpt and got_meta["state_sha256"] != action_head_init_sha:
        raise RuntimeError("Action initialization module SHA mismatch")
    set_seed(args.seed + 1009 * rank)
    vlm_root = qwen_groot.qwen_vl_interface.model
    if hasattr(vlm_root, "config"):
        vlm_root.config.use_cache = False
    if bool(cfg.trainer.get("gradient_checkpointing", True)):
        vlm_root.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    freeze_stats = freeze_visual_and_lm_head(
        qwen_groot, unfreeze_vit_last_n=unfreeze_vit_last_n, vision_train_mode=vision_train_mode
    )
    if args.smoke:
        freeze_smoke_language(qwen_groot.qwen_vl_interface, freeze_stats)
    if accelerator.is_main_process:
        print(f"[Stage-1 Freeze Audit] {json.dumps(freeze_stats)}", flush=True)
    if args.no_deepspeed:
        for p in qwen_groot.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        assert all(
            (p.dtype == torch.float32 for p in qwen_groot.parameters() if p.requires_grad)
        ), "DDP --no_deepspeed requires FP32 master weights on all trainable parameters!"
        if accelerator.is_main_process:
            print(
                "[Stage-1 DDP] Upcast all trainable params to FP32 master weights (bf16 autocast active).",
                flush=True,
            )
    model = QwenGR00TCAFSlow(
        qwen_groot=qwen_groot,
        expected_action_horizon=action_horizon,
        expected_action_dim=action_dim,
        expected_state_dim=state_dim,
        expected_num_views=num_views,
        deepstack_idx=int(cfg.framework.get("deepstack_idx", 0)),
        unfreeze_vit_last_n=unfreeze_vit_last_n,
        vision_train_mode=vision_train_mode,
        visual_tap=visual_tap,
    )
    if vision_train_mode == "full":
        assert all(
            (p.requires_grad for p in model._vis_module.parameters())
        ), "Some visual parameters were silently re-frozen after QwenGR00TCAFSlow init!"
    fold_keep = None
    if args.fold_indices_json:
        fold_keep = np.asarray(
            json.loads(Path(args.fold_indices_json).read_text(encoding="utf-8")), dtype=np.int64
        )
    cur_fold_tag = "fold_subset" if args.fold_indices_json else "full"
    cur_fold_ep_ids = fold_keep.tolist() if fold_keep is not None else None
    dataset = MimicGenStage1Dataset(
        pack_dir=args.pack_dir,
        target_type=args.target_type,
        split="fit",
        action_horizon=16,
        use_csdw_weights=args.use_csdw_weights,
        csdw_weights_path=args.csdw_weights_path,
        fold_keep_indices=fold_keep,
        fit_stats_file=fit_stats_file,
        sampling_alpha=sampling_alpha,
        augment_train=augment_train,
        aug_pad_agentview=aug_pad_ag,
        aug_pad_wrist=aug_pad_wr,
        aug_p_crop=aug_p_crop,
        aug_p_color=aug_p_color,
    )
    assert (
        dataset.state_dim == state_dim
    ), f"Stats state_dim={dataset.state_dim} ({fit_stats_file}) != YAML action_model.state_dim={state_dim}!"
    if dataset.num_views != num_views or dataset.action_dim != action_dim:
        raise ValueError("Pack and model dimensions disagree")
    if num_views == 3:
        validate_kitchen_registry(dataset.manifest["tasks"], args.smoke)
        cfg.datasets.vla_data.tasks = dataset.manifest["tasks"]
    assert list(cfg.datasets.vla_data.tasks) == list(
        dataset.manifest["tasks"]
    ), f"YAML tasks {list(cfg.datasets.vla_data.tasks)} != pack manifest tasks {dataset.manifest['tasks']}!"
    if "n_fit_per_task" in dataset.manifest and cfg.datasets.vla_data.get("n_fit_per_task", None) is not None:
        assert int(dataset.manifest["n_fit_per_task"]) == int(
            cfg.datasets.vla_data.n_fit_per_task
        ), f"pack n_fit_per_task={dataset.manifest['n_fit_per_task']} != YAML n_fit_per_task={cfg.datasets.vla_data.n_fit_per_task}!"
    param_groups = build_canonical_param_groups(
        model=model,
        smoke=args.smoke,
        lr_vlm=float(cfg.trainer.learning_rate.qwen_vl_interface),
        lr_act=float(cfg.trainer.learning_rate.action_model),
        wd=float(cfg.trainer.optimizer.weight_decay),
        lr_vit=float(cfg.trainer.learning_rate.get("vit_unfrozen", 5e-06)),
        decoupled_wd=decoupled_wd,
        lr_dit_trunk=lr_dit_trunk,
        wd_dit_trunk=wd_dit_trunk,
    )
    if args.no_deepspeed:
        for grp in param_groups:
            assert all((p.dtype == torch.float32 for p in grp["params"])), "Non-FP32 trainable param in DDP!"
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=float(cfg.trainer.learning_rate.base),
        betas=tuple(cfg.trainer.optimizer.betas),
        eps=float(cfg.trainer.optimizer.eps),
        weight_decay=float(cfg.trainer.optimizer.weight_decay),
        fused=torch.cuda.is_available(),
    )
    sched_kw = dict(cfg.trainer.scheduler_specific_kwargs)
    if "min_lr_rate" in sched_kw and "min_lr" in sched_kw:
        raise ValueError("Cannot specify both min_lr_rate and min_lr in scheduler_specific_kwargs!")
    lr_scheduler = get_scheduler(
        name=str(cfg.trainer.lr_scheduler_type),
        optimizer=optimizer,
        num_warmup_steps=int(cfg.trainer.num_warmup_steps),
        num_training_steps=max_steps,
        scheduler_specific_kwargs=sched_kw,
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    accelerator.register_for_checkpointing(lr_scheduler)
    enforce_strict_fp32_no_tf32()
    allow_tf32_cfg = False
    training_identity = {
        **schedule_identity(cfg.trainer, max_grad_norm, dataset.csdw_weights),
        "smoke_run": bool(args.smoke),
        "smoke_frozen_language": bool(args.smoke),
        "use_csdw_weights": bool(args.use_csdw_weights),
    }
    resume_identity = {
        **training_identity,
        "world_size": int(world_size),
        "max_steps": max_steps,
        "target_type": args.target_type,
        "seed": int(args.seed),
        "fold_tag": cur_fold_tag,
        "fold_train_episode_ids": cur_fold_ep_ids,
        "allow_tf32": False,
        "manifest_sha256": dataset.manifest["manifest_sha256"],
        "normalizer_sha256": dataset.normalizer_sha256,
        "action_head_init_sha256": action_head_init_sha,
        "shared_backbone_sha256": shared_backbone_sha,
        "per_device_batch_size": per_dev_bs,
        "gradient_accumulation_steps": grad_accum,
        "optimizer": OmegaConf.to_container(cfg.trainer.optimizer, resolve=True),
        "learning_rate": OmegaConf.to_container(cfg.trainer.learning_rate, resolve=True),
        "num_warmup_steps": int(cfg.trainer.num_warmup_steps),
        "sampling_alpha": sampling_alpha,
        "checkpoint_format": "raw_bf16",
        "ema_applied": False,
    }
    attempted_steps = successful_steps = skipped_steps = 0
    post_resume_rng_snapshot = None
    if args.resume_from_state_dir:
        import shutil
        from caf_vla.ckpt_io import _dir_size_bytes, _local_cache_root, prune_unpinned_cache, unpin_ckpt_for_pid

        resume_lock_cm = None
        resume_lock_err = None
        if accelerator.is_main_process:
            try:
                resume_lock_cm = host_save_lock()
                resume_lock_cm.__enter__()
            except BaseException as exc:
                resume_lock_cm = None
                resume_lock_err = f"resume host_save_lock failed: {type(exc).__name__}: {exc}"
        try:
            _sync_rank_error(resume_lock_err)
            accelerator.wait_for_everyone()
            res_src = Path(args.resume_from_state_dir)
            req_nastk = os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1"
            use_direct_flag = [False]
            if accelerator.is_main_process and (not req_nastk) and res_src.exists():
                try:
                    cache_root = _local_cache_root()
                    cache_root.mkdir(parents=True, exist_ok=True)
                    need_b = _dir_size_bytes(res_src.resolve())
                    free_b = shutil.disk_usage(cache_root).free
                    if free_b < max(2 * need_b, 20 << 30):
                        use_direct_flag[0] = True
                        print(
                            f"[WARN] Local cache free {free_b / (1024**3):.1f} GiB < 2x resume_state {need_b / (1024**3):.1f} GiB; loading resume_state directly from {res_src}.",
                            flush=True,
                        )
                except OSError:
                    pass
            if dist.is_initialized():
                dist.broadcast_object_list(use_direct_flag, src=0)
            use_direct_resume = bool(use_direct_flag[0])
            stage_err = None
            res_p = None
            try:
                res_p = res_src.resolve(strict=True) if use_direct_resume else stage_ckpt_for_load(args.resume_from_state_dir)
            except BaseException as exc:
                stage_err = f"staging resume_state failed: {type(exc).__name__}: {exc}"
            _sync_rank_error(stage_err)
            try:
                pre_err = None
                rmeta = None
                try:
                    rmeta = json.loads((res_p / "resume_meta.json").read_text(encoding="utf-8"))
                    if not isinstance(rmeta, dict):
                        raise ValueError("resume_meta.json must be a JSON object")
                    for key, value in resume_identity.items():
                        if key not in rmeta or type(rmeta[key]) is not type(value) or rmeta[key] != value:
                            raise RuntimeError(f"Resume identity mismatch: {key}")
                    _validate_resume_slot_files(
                        res_p, rmeta, expected_world_size=world_size, no_deepspeed=bool(args.no_deepspeed)
                    )
                    successful_steps = int(rmeta["successful_steps"])
                    attempted_steps = int(rmeta["attempted_steps"])
                    skipped_steps = int(rmeta["skipped_steps"])
                    if not (0 < successful_steps <= stop_at_step and attempted_steps == successful_steps + skipped_steps):
                        raise ValueError("Invalid resume progress")
                except BaseException as exc:
                    pre_err = f"pre-load validation failed: {type(exc).__name__}: {exc}"
                _sync_rank_error(pre_err)
                load_err = None
                try:
                    accelerator.load_state(str(res_p))
                except BaseException as exc:
                    load_err = f"accelerator.load_state failed: {type(exc).__name__}: {exc}"
                _sync_rank_error(load_err)
                post_err = None
                try:
                    _verify_restored_training_state(
                        accelerator,
                        res_p,
                        rmeta,
                        model,
                        optimizer,
                        lr_scheduler,
                        expected_num_groups=len(param_groups),
                        rank=rank,
                        no_deepspeed=bool(args.no_deepspeed),
                    )
                    post_resume_rng_snapshot = _snapshot_rng_state()
                except BaseException as exc:
                    post_err = f"post-load verification failed: {type(exc).__name__}: {exc}"
                _sync_rank_error(post_err)
                accelerator.wait_for_everyone()
            finally:
                if (not use_direct_resume) and res_p is not None:
                    unpin_ckpt_for_pid(res_p)
            accelerator.wait_for_everyone()
            if accelerator.is_main_process and not use_direct_resume:
                prune_unpinned_cache()
            accelerator.wait_for_everyone()
        finally:
            if resume_lock_cm is not None:
                resume_lock_cm.__exit__(None, None, None)
    num_workers = 0 if args.smoke else int(cfg.datasets.vla_data.get("num_workers", 2))
    if not 0 <= num_workers <= 2:
        raise ValueError("Use zero to two loader workers")
    sampler = ResumeSampler(
        dataset.build_task_balanced_sample_weights(),
        args.seed + 1009 * rank,
        attempted_steps * per_dev_bs * grad_accum,
    )
    loader = DataLoader(
        dataset,
        batch_size=per_dev_bs,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=_seed_dataloader_worker,
        generator=torch.Generator().manual_seed(args.seed + 1009 * rank),
        collate_fn=collate_starvla_list,
        drop_last=True,
    )
    run_attempt_uuid = uuid.uuid4().hex
    if accelerator.is_main_process:
        tmp_cfg_p = (
            out_dir / f".config_locked.yaml.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        )
        OmegaConf.save(cfg, tmp_cfg_p, resolve=True)
        os.replace(tmp_cfg_p, out_dir / "config_locked.yaml")
        run_manifest = {
            **training_identity,
            "run_attempt_uuid": run_attempt_uuid,
            "target_type": args.target_type,
            "seed": int(args.seed),
            "fold_tag": cur_fold_tag,
            "fold_train_episode_ids": cur_fold_ep_ids,
            "fold_indices_json": args.fold_indices_json,
            "pack_dir": str(args.pack_dir),
            "manifest_sha256": dataset.manifest["manifest_sha256"],
            "dataset_num_windows": int(len(dataset)),
            "world_size": int(world_size),
            "per_device_batch_size": int(per_dev_bs),
            "gradient_accumulation_steps": int(grad_accum),
            "global_batch": int(global_batch),
            "max_steps": int(max_steps),
            "stop_at_step": int(stop_at_step),
            "target_effective_exposures": round(float(stop_at_step * global_batch) / max(len(dataset), 1), 4),
            "save_milestones": [max_steps],
            "resume_save_every_steps": int(args.resume_save_every_steps),
            "loss_reduction": "per_rank_valid_mean_ddp_avg",
            "shared_backbone_sha256": shared_backbone_sha,
            "action_head_init_sha256": action_head_init_sha,
            "normalizer_sha256": dataset.normalizer_sha256,
            "fit_stats_file": fit_stats_file,
            "sampling_alpha": sampling_alpha,
            "augment_train": augment_train,
            "aug_p_crop": aug_p_crop,
            "aug_p_color": aug_p_color,
            "vision_train_mode": vision_train_mode,
            "visual_tap": visual_tap,
            "action_ema_decay": action_ema_decay,
            "allow_tf32": bool(allow_tf32_cfg),
            "decoupled_wd": decoupled_wd,
            "load_vlact_pretrained_ditb": load_vlact_ditb,
            "lr_dit_trunk": lr_dit_trunk,
            "wd_dit_trunk": wd_dit_trunk,
            "vlact_audit": vlact_audit,
            "freeze_stats": freeze_stats,
            "csdw_weights_path": args.csdw_weights_path,
        }
        (out_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    from scripts.cluster import OptionalWandbRun

    wb = OptionalWandbRun(
        project="caf_stage1",
        name=f"{out_dir.parent.name}_{out_dir.name}",
        log_dir=out_dir,
        config={"target_type": args.target_type, "seed": int(args.seed), "max_steps": int(max_steps)},
        enabled=bool(accelerator.is_main_process and (not args.smoke)),
    )
    log_every = int(
        args.logging_frequency_override
        if args.logging_frequency_override is not None
        else cfg.trainer.get("logging_frequency", 50)
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train()
    t_start = time.perf_counter()
    start_succ_steps = successful_steps
    running_loss = 0.0
    n_loss = 0
    data_iter = iter(loader)
    if post_resume_rng_snapshot is not None:
        _restore_rng_state(post_resume_rng_snapshot)

    def _next_batch() -> dict:
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            return next(data_iter)

    consecutive_skips = 0
    try:
        while successful_steps < stop_at_step:
            batch = _next_batch()
            with accelerator.accumulate(model):
                out = model(batch)
                loss = out["action_loss"]
                loss_finite = torch.isfinite(loss.detach()).to(device=accelerator.device, dtype=torch.int32)
                if dist.is_initialized():
                    dist.all_reduce(loss_finite, op=dist.ReduceOp.MIN)
                if not bool(loss_finite.item()):
                    raise FloatingPointError(
                        f"Non-finite Stage-1 loss at rank={rank}, successful={successful_steps}, attempted={attempted_steps}: {loss}"
                    )
                accelerator.backward(loss)
                if accelerator.sync_gradients and accelerator.distributed_type != DistributedType.DEEPSPEED:
                    accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                step_skipped = (
                    bool(accelerator.optimizer_step_was_skipped) if accelerator.sync_gradients else False
                )
                if accelerator.sync_gradients and (not step_skipped):
                    lr_scheduler.step()
                optimizer.zero_grad()
            running_loss += loss.detach().double()
            n_loss += 1
            if accelerator.sync_gradients:
                attempted_steps += 1
                if step_skipped:
                    skipped_steps += 1
                    consecutive_skips += 1
                    if consecutive_skips >= 20:
                        raise RuntimeError(
                            f"Aborting Stage-1: {consecutive_skips} consecutive skipped optimizer steps at step={successful_steps}!"
                        )
                    continue
                consecutive_skips = 0
                successful_steps += 1
                if successful_steps % log_every == 0 or successful_steps == start_succ_steps + 1:
                    alloc_gb = (
                        float(torch.cuda.max_memory_allocated()) / 1024.0**3 if torch.cuda.is_available() else 0.0
                    )
                    res_gb = (
                        float(torch.cuda.max_memory_reserved()) / 1024.0**3 if torch.cuda.is_available() else 0.0
                    )
                    if dist.is_initialized() and torch.cuda.is_available():
                        mem_t = torch.tensor([alloc_gb, res_gb], device=accelerator.device, dtype=torch.float32)
                        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
                        alloc_gb, res_gb = (float(mem_t[0].item()), float(mem_t[1].item()))
                    if accelerator.is_main_process:
                        elapsed = time.perf_counter() - t_start
                        s_per_step = elapsed / max(successful_steps - start_succ_steps, 1)
                        lrs = lr_scheduler.get_last_lr()
                        lr_by_name = {
                            str(g.get("name", f"g{i}")): float(lr_v)
                            for i, (g, lr_v) in enumerate(zip(optimizer.param_groups, lrs))
                        }
                        lr_vlm_v = next(
                            (v for k, v in lr_by_name.items() if k.startswith("qwen_vl_interface")), 0.0
                        )
                        lr_act_v = next(
                            (
                                v
                                for k, v in lr_by_name.items()
                                if k.startswith("action_model_boundary")
                                or k in ("action_model", "action_model_decay")
                            ),
                            float(lrs[-1]),
                        )
                        lr_trunk_v = next(
                            (v for k, v in lr_by_name.items() if k.startswith("action_model_trunk")), None
                        )
                        lr_vit_v = next((v for k, v in lr_by_name.items() if k.startswith("vit_unfrozen")), 0.0)
                        rec = {
                            "step": successful_steps,
                            "attempted_steps": attempted_steps,
                            "skipped_steps": skipped_steps,
                            "effective_exposures": round(
                                float(successful_steps * global_batch) / max(len(dataset), 1), 4
                            ),
                            "consumed_exposures": round(
                                float(attempted_steps * global_batch) / max(len(dataset), 1), 4
                            ),
                            "loss": round(float(running_loss) / max(n_loss, 1), 6),
                            "lr_vlm": lr_vlm_v,
                            "lr_vit": lr_vit_v,
                            "lr_act": lr_act_v,
                            **({"lr_dit_trunk": lr_trunk_v} if lr_trunk_v is not None else {}),
                            "ema_updates": 0,
                            "max_mem_alloc_gib": round(alloc_gb, 2),
                            "max_mem_res_gib": round(res_gb, 2),
                            "sec_per_step": round(s_per_step, 3),
                        }
                        print(f"[Stage-1] {json.dumps(rec)}", flush=True)
                        with open(out_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")
                        wb.log(rec, step=successful_steps)
                    running_loss = 0.0
                    n_loss = 0
                if successful_steps < max_steps and (
                    successful_steps % args.resume_save_every_steps == 0 or successful_steps == stop_at_step
                ):
                    save_resume(
                        accelerator,
                        out_dir,
                        {
                            **resume_identity,
                            "successful_steps": successful_steps,
                            "attempted_steps": attempted_steps,
                            "skipped_steps": skipped_steps,
                        },
                        no_deepspeed=bool(args.no_deepspeed),
                    )
                if successful_steps == max_steps:
                    accelerator.wait_for_everyone()
                    live_lrs = [float(g["lr"]) for g in optimizer.param_groups]
                    sched_lrs = [float(x) for x in lr_scheduler.get_last_lr()]
                    if len(live_lrs) == len(sched_lrs):
                        assert np.allclose(
                            live_lrs, sched_lrs, rtol=1e-05, atol=1e-12
                        ), f"LR scheduler desync! live={live_lrs} vs sched={sched_lrs}"
                    full_sd = accelerator.get_state_dict(model)
                    if accelerator.is_main_process:
                        clean_sd = extract_clean_base_state_dict(full_sd)
                        unwrapped_save = accelerator.unwrap_model(model)
                        trained_vis_prefix_sha = unwrapped_save.deepstack.compute_prefix_weights_sha256()
                        base_meta = {
                            **training_identity,
                            "step": successful_steps,
                            "attempted_steps": attempted_steps,
                            "skipped_steps": skipped_steps,
                            "scheduler_total_steps": max_steps,
                            "target_type": args.target_type,
                            "seed": args.seed,
                            "fold_tag": "fold_subset" if args.fold_indices_json else "full",
                            "fold_train_episode_ids": fold_keep.tolist() if fold_keep is not None else None,
                            "manifest_sha256": dataset.manifest["manifest_sha256"],
                            "normalizer_sha256": dataset.normalizer_sha256,
                            "fit_stats_file": fit_stats_file,
                            "sampling_alpha": sampling_alpha,
                            "shared_backbone_sha256": shared_backbone_sha,
                            "action_head_init_sha256": action_head_init_sha,
                            "trained_visual_prefix_sha256": trained_vis_prefix_sha,
                            "vlact_pretrained_sha256": (
                                vlact_audit["pretrained_checkpoint_sha256"] if vlact_audit else None
                            ),
                            "load_vlact_pretrained_ditb": bool(load_vlact_ditb),
                            "vlact_ditb_init_sha256": None,
                            "ditb_boundary_init_std": float(ditb_bnd_std) if load_vlact_ditb else None,
                            "lr_dit_trunk": lr_dit_trunk,
                            "wd_dit_trunk": wd_dit_trunk,
                            "action_hidden_dim": int(act_hidden_dim),
                            "vision_train_mode": vision_train_mode,
                            "visual_tap": visual_tap,
                            "unfreeze_vit_last_n": unfreeze_vit_last_n,
                            "ema_decay": action_ema_decay,
                            "ema_update_count": 0,
                            "allow_tf32": bool(allow_tf32_cfg),
                        }
                        base_meta.update(
                            run_attempt_uuid=run_attempt_uuid,
                            checkpoint_format="raw_bf16",
                            num_inference_timesteps=int(cfg.framework.action_model.num_inference_timesteps),
                            ema_applied=False,
                            action_dim=action_dim,
                            state_dim=state_dim,
                            num_views=num_views,
                        )
                        ckpt_path = ckpt_dir / f"steps_{successful_steps}_pytorch_model.pt"
                        tmp_ckpt = ckpt_dir / f".{ckpt_path.name}.{run_attempt_uuid}.tmp"
                        torch.save({**base_meta, "model_state_dict": clean_sd}, tmp_ckpt)
                        durable_replace(tmp_ckpt, ckpt_path)
                    accelerator.wait_for_everyone()
    finally:
        wb.finish()
    assert successful_steps == stop_at_step, f"Stage-1 exited early: {successful_steps} != {stop_at_step}!"
    if accelerator.is_main_process and successful_steps == max_steps:
        done_tag = f"{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        tmp_done = out_dir / f".TRAINING_COMPLETE.json.{done_tag}.tmp"
        tmp_done.write_text(
            json.dumps(
                {
                    **training_identity,
                    "final_ckpt_sha256": _file_sha256(ckpt_path),
                    "final_ckpt_size": int(ckpt_path.stat().st_size),
                    "run_attempt_uuid": run_attempt_uuid,
                    "successful_steps": successful_steps,
                    "attempted_steps": attempted_steps,
                    "skipped_steps": skipped_steps,
                    "max_steps": max_steps,
                    "target_type": args.target_type,
                    "seed": int(args.seed),
                    "fold_tag": cur_fold_tag,
                    "fold_train_episode_ids": cur_fold_ep_ids,
                    "allow_tf32": bool(allow_tf32_cfg),
                    "manifest_sha256": dataset.manifest["manifest_sha256"],
                    "normalizer_sha256": dataset.normalizer_sha256,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        durable_replace(tmp_done, out_dir / "TRAINING_COMPLETE.json")
        with job_fence():
            discard_resume(out_dir)
    if dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
