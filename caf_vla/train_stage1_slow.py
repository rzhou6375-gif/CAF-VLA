from __future__ import annotations
import os
import pickle

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import argparse
import errno
from contextlib import contextmanager
from datetime import timedelta
import hashlib
import io
import json
import random
import re
import socket
import stat
import struct
import sys
import time
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as tmp_mp
from torch.utils.data import DataLoader, Sampler

try:
    tmp_mp.set_sharing_strategy("file_system")
except Exception:
    pass
from caf_vla.ckpt_io import is_nas_path, reject_staged_resume, stage_ckpt_for_load
from scripts.init_action_head import (
    _file_sha256, _state_dict_sha256, build_seeded_framework, init_payload_metadata, published_init_metadata, verify_init_payload,
)
from caf_vla.precision import enforce_strict_fp32_no_tf32
from caf_vla.data_pack import MimicGenStage1Dataset
from caf_vla.starvla_slow import (
    QwenGR00TCAFSlow,
    compute_module_state_sha256,
    freeze_visual_and_lm_head,
    is_ditb_boundary_param_name,
    load_vlact_shared_backbone,
    pack_slow_training_examples,
    resolve_vision_train_mode,
)


def collate_starvla_list(batch: List[dict]) -> dict:
    rgb = torch.from_numpy(np.stack([ex["image"] for ex in batch])).contiguous()
    if rgb.dtype != torch.uint8 or rgb.ndim != 5 or rgb.shape[1] not in (2, 3) or rgb.shape[2:] != (256, 256, 3):
        raise ValueError("Invalid training RGB batch")
    examples = [{k: v for k, v in item.items() if k != "image"} for item in batch]
    result = {"rgb": rgb, "examples": examples}
    if "action" in examples[0] or "state" in examples[0]:
        result.update(pack_slow_training_examples(examples))
    return result


def resolve_gradient_checkpointing(
    mode: str, configured: bool, device_memory_bytes: List[int], *, world_size: int, per_dev_bs: int
) -> bool:
    mode = mode.strip().lower()
    if mode == "0":
        return False
    if mode == "1":
        return True
    if mode != "auto":
        raise ValueError("CAF_GRAD_CKPT must be auto, 0, or 1")
    return configured and (
        world_size < 8 or per_dev_bs > 8 or not device_memory_bytes or min(device_memory_bytes) < (70 << 30)
    )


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


def _sync_read_fd(fd):
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP):
            return
        if exc.errno in (errno.EBADF, errno.EROFS):
            return
        raise


def _sync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            _sync_read_fd(fd)
        finally:
            os.close(fd)


def _sync_file(path):
    with path.open("rb") as handle:
        _sync_read_fd(handle.fileno())


def durable_replace(src, dst, *, expected_text=None, fence=None):
    from scripts.cluster import job_fence

    if not src.is_symlink():
        if expected_text is None:
            _sync_file(src)
        else:
            _retry_resume_io(_sync_file, src)
    with (fence or job_fence)():
        try:
            os.replace(src, dst)
        except OSError as exc:
            if expected_text is None or exc.errno not in _RESUME_IO_ERRNOS:
                raise
            if not _retry_resume_read(_did_replace_receipt, src, dst, expected_text):
                raise
        if expected_text is None:
            _sync_dir(dst.parent)
        else:
            _retry_resume_io(_sync_dir, dst.parent)


def _did_replace_receipt(src, dst, expected_text):
    if _lstat_or_none(src) is not None:
        return False
    dst_stat = _lstat_or_none(dst)
    return dst_stat is not None and stat.S_ISREG(dst_stat.st_mode) and dst.read_bytes() == expected_text.encode("utf-8")


_RESUME_STAGING_MARKER = ".caf_staging"
_RESUME_IO_ERRNOS = frozenset((errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN))
_RESUME_IO_ATTEMPTS = 5


def _is_real_path(path) -> bool:
    return isinstance(path, Path)


def _lstat_or_none(path):
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _retry_resume_read(operation, *args, **kwargs):
    return _retry_resume_io(operation, *args, **kwargs)


def _retry_resume_io(operation, *args, **kwargs):
    for attempt in range(_RESUME_IO_ATTEMPTS):
        try:
            return operation(*args, **kwargs)
        except OSError as exc:
            if exc.errno not in _RESUME_IO_ERRNOS or attempt == _RESUME_IO_ATTEMPTS - 1:
                raise
            time.sleep(0.2)


def _sync_rank_error(local_err: Optional[str]) -> None:
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local_err)
        errs = [f"rank={i}: {msg}" for i, msg in enumerate(gathered) if msg]
        if errs:
            raise RuntimeError("Cross-rank resume/state verification failed: " + " | ".join(errs[:4]))
    elif local_err:
        raise RuntimeError(local_err)


def _gather_resume_values(value):
    if not dist.is_initialized():
        return [value]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def _sync_main_publication(held_lease, error):
    status = [(held_lease, error)]
    if dist.is_initialized():
        dist.broadcast_object_list(status, src=0)
    held_lease, error = status[0]
    if error is not None:
        raise RuntimeError(error)
    return held_lease


class _ResumeContractMismatch(ValueError):
    pass


def _validate_resume_for_load(
    path, source, identity, *, world_size, no_deepspeed, rank_filter, stop_at_step,
    verify_source=False, prelaunch=False, contract_error=ValueError, parent_verified=False, full_payloads=True,
):
    meta_path = path / "resume_meta.json"
    if _retry_resume_read(meta_path.is_symlink):
        raise ValueError("Unexpected resume_meta.json symlink")
    payload = _retry_resume_read(meta_path.read_bytes)
    if path != source:
        source_meta = source / "resume_meta.json"
        if _retry_resume_read(source_meta.is_symlink) or _retry_resume_read(source_meta.read_bytes) != payload:
            raise ValueError("Staged resume metadata differs from the source")
    meta = json.loads(payload.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("resume_meta.json must be a JSON object")
    for key, value in identity.items():
        if key not in meta or type(meta[key]) is not type(value) or meta[key] != value:
            raise contract_error(f"Resume identity mismatch: {key}")
    fmt_ver = int(meta.get("slot_format_version", 1)) if type(meta.get("slot_format_version", 1)) is int else 1
    if verify_source and (fmt_ver < 2 or fmt_ver == 3):
        raise ValueError("Source resume requires a full SHA-256 manifest")
    if fmt_ver >= 2:
        _verify_complete_resume_manifest(path, meta)
    _validate_resume_slot_files(
        path,
        meta,
        expected_world_size=world_size,
        no_deepspeed=no_deepspeed,
        verify_payloads=True,
        require_in_manifest=fmt_ver >= 2,
        parent_verified=parent_verified,
        require_latest=(not no_deepspeed) and fmt_ver >= 2,
        expected_slot_name=source.name,
        rank_filter=rank_filter,
        prelaunch=prelaunch,
        full_payloads=full_payloads,
    )
    succeeded, attempted, skipped = (meta[key] for key in ("successful_steps", "attempted_steps", "skipped_steps"))
    if any(type(steps) is not int for steps in (succeeded, attempted, skipped)) or not (
        0 < succeeded <= stop_at_step and skipped >= 0 and attempted == succeeded + skipped
    ):
        raise contract_error("Invalid resume progress")
    return meta


def _verify_complete_resume_manifest(path, meta):
    declared = meta.get("slot_files")
    if not isinstance(declared, list) or any(not isinstance(name, str) for name in declared):
        raise ValueError("Resume slot has an invalid slot_files manifest")
    actual = set()
    for entry in _retry_resume_read(lambda: list(path.rglob("*"))):
        mode = _retry_resume_read(entry.lstat).st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"Unexpected resume artifact type: {entry}")
        relative = entry.relative_to(path).as_posix()
        if relative not in ("resume_meta.json", _RESUME_STAGING_MARKER):
            actual.add(relative)
    if actual != set(declared):
        raise ValueError("Resume slot files differ from the SHA-256 manifest")


def _select_validated_resume(
    source, staged, identity, *, world_size, rank, no_deepspeed, stop_at_step,
    allow_direct_source=True, verified_local=None, full_payloads=True,
):
    locations = _gather_resume_values((str(source), socket.gethostname(), str(staged)))
    if any(item[0] != str(source) for item in locations):
        raise RuntimeError("Resume ranks resolved different source slots")
    shared_payloads = len(set(locations)) == 1 or all(item[0] == item[2] for item in locations)
    rank_filter = rank if len(locations) > 1 and shared_payloads else None

    def validate(path, owner, *, verify_source=False):
        options = {} if allow_direct_source else {
            "contract_error": _ResumeContractMismatch,
            "parent_verified": verified_local == staged and shared_payloads and staged != source and not no_deepspeed,
        }
        return _validate_resume_for_load(
            path, source, identity, world_size=world_size, no_deepspeed=no_deepspeed,
            rank_filter=owner, stop_at_step=stop_at_step, verify_source=verify_source, full_payloads=full_payloads, **options,
        )

    meta = None
    error = None
    bad_stage = False
    try:
        meta = validate(staged, rank_filter)
    except BaseException as exc:
        error = f"pre-load validation failed: {type(exc).__name__}: {exc}"
        bad_stage = (
            staged != source
            and isinstance(exc, (ValueError, RuntimeError, FileNotFoundError, EOFError, KeyError, pickle.UnpicklingError))
            and (allow_direct_source or not isinstance(exc, _ResumeContractMismatch))
        )
    reports = _gather_resume_values((error, bad_stage, meta))
    failures = [f"rank={i}: {msg}" for i, (msg, _, _) in enumerate(reports) if msg]
    if not failures:
        if any(rmeta != meta for _, _, rmeta in reports):
            raise RuntimeError("Resume ranks validated different checkpoint metadata")
        return staged, meta

    def reject_bad_stage():
        if bad_stage:
            try:
                _retry_resume_io(reject_staged_resume, staged, source)
            except BaseException as exc:
                return f"Could not isolate invalid checkpoint cache entry: {type(exc).__name__}: {exc}"
        return None

    if not allow_direct_source:
        _sync_rank_error(reject_bad_stage())
        raise RuntimeError("Prepared local resume failed verification: " + " | ".join(failures[:4]))

    nas_source = is_nas_path(source)
    nas_sources = _gather_resume_values(nas_source)
    if (
        not all(recoverable for msg, recoverable, _ in reports if msg)
        or not source.name.startswith(".resume-")
        or not all(nas_sources)
    ):
        raise RuntimeError(" | ".join(failures[:4]))

    source_error = None
    try:
        meta = validate(source, rank if len(locations) > 1 else None, verify_source=True)
    except BaseException as exc:
        source_error = f"source resume validation failed: {type(exc).__name__}: {exc}"
    _sync_rank_error(source_error)
    if any(rmeta != meta for rmeta in _gather_resume_values(meta)):
        raise RuntimeError("Resume ranks validated different source metadata")

    reject_error = reject_bad_stage()
    if reject_error is None and os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1":
        reject_error = "CAF_REQUIRE_NASTK=1 prohibits loading the validated source resume directly: " + " | ".join(failures[:4])
    _sync_rank_error(reject_error)
    if rank == 0:
        print(f"[WARN] Isolated invalid local resume cache entries; loading validated source {source}: " + " | ".join(failures[:4]), flush=True)
    return source, meta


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
            except OSError as exc:
                last_exc = exc
                if not isinstance(exc, FileNotFoundError) and exc.errno not in _RESUME_IO_ERRNOS:
                    break
                if attempt + 1 < max(1, int(retries)):
                    time.sleep(retry_delay)
        raise _UnreadableResumeLink(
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


class _UnreadableResumeLink(RuntimeError):
    pass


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


def _verify_zip_pt_archive(path: Path, *, check_crc: bool = True) -> None:
    _retry_resume_read(_read_zip_pt_archive, path, check_crc=check_crc)


class _ZipSeekError(Exception):
    pass


class _CheckpointZipReader:
    def __init__(self, handle):
        self.handle = handle

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def seek(self, *args):
        try:
            return self.handle.seek(*args)
        except OSError as exc:
            if exc.errno in _RESUME_IO_ERRNOS:
                raise _ZipSeekError from exc
            raise


def _read_zip_pt_archive(path: Path, *, check_crc: bool) -> None:
    fsize = int(path.stat().st_size)
    try:
        with path.open("rb") as handle, zipfile.ZipFile(_CheckpointZipReader(handle), "r") as zf:
            infos = zf.infolist()
            if not infos:
                raise ValueError(f"Empty PyTorch ZIP archive: {path.name}")
            data_pkl = None
            for info in infos:
                if int(info.header_offset) < 0 or (int(info.header_offset) + int(info.compress_size)) > fsize:
                    raise ValueError(f"Truncated ZIP member {info.filename} in {path.name}")
                if info.filename == "data.pkl" or info.filename.endswith("/data.pkl"):
                    data_pkl = info
            if data_pkl is None or int(data_pkl.file_size) <= 0:
                raise ValueError(f"PyTorch ZIP archive missing non-empty data.pkl: {path.name}")
            with zf.open(data_pkl, "r") as fh:
                if not fh.read(4):
                    raise ValueError(f"Unreadable data.pkl in {path.name}")
            if check_crc:
                bad_member = zf.testzip()
                if bad_member is not None:
                    raise ValueError(f"Corrupt ZIP CRC-32 for member {bad_member} in {path.name}")
    except _ZipSeekError as exc:
        raise exc.__cause__ from None
    except zipfile.BadZipFile as exc:
        io_error = exc.__context__
        if isinstance(io_error, OSError):
            raise io_error from None
        raise ValueError(f"Bad ZIP archive {path.name}: {exc}") from exc


def _verify_safetensors_header(path: Path) -> None:
    fsize = int(path.stat().st_size)
    if fsize < 16:
        raise ValueError(f"Truncated safetensors file: {path.name}")
    with path.open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        if hlen <= 0 or hlen > (64 << 20) or (8 + hlen) > fsize:
            raise ValueError(f"Invalid safetensors header length {hlen} in {path.name}")
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"Invalid safetensors header JSON in {path.name}")
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(v, dict) or "data_offsets" not in v:
            raise ValueError(f"Invalid safetensors tensor entry {k!r} in {path.name}")
        offs = v["data_offsets"]
        if not (isinstance(offs, list) and len(offs) == 2 and 0 <= int(offs[0]) <= int(offs[1]) and (8 + hlen + int(offs[1])) <= fsize):
            raise ValueError(f"Truncated safetensors tensor {k!r} in {path.name}")


def _load_resume_payload(path: Path):
    payload = _retry_resume_read(path.read_bytes)
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)


def _verify_rng_pkl(path: Path, *, require_cuda: bool = False, prelaunch_cuda_devices: Optional[int] = None) -> None:
    obj = _load_resume_payload(path)
    if not isinstance(obj, dict) or not all(k in obj for k in ("random_state", "numpy_random_seed", "torch_manual_seed")):
        raise ValueError(f"Invalid RNG state payload in {path.name}")
    try:
        random.Random().setstate(obj["random_state"])
    except Exception as exc:
        raise ValueError(f"Invalid python random_state in {path.name}: {exc}") from exc
    try:
        np.random.RandomState().set_state(obj["numpy_random_seed"])
    except Exception as exc:
        raise ValueError(f"Invalid numpy_random_seed in {path.name}: {exc}") from exc
    cpu_s = obj.get("torch_manual_seed")
    if not (torch.is_tensor(cpu_s) and cpu_s.dtype == torch.uint8 and cpu_s.ndim == 1 and cpu_s.numel() > 0):
        raise ValueError(f"Invalid torch_manual_seed tensor in {path.name}")
    try:
        torch.Generator(device="cpu").set_state(cpu_s)
    except Exception as exc:
        raise ValueError(f"Unusable torch_manual_seed generator state in {path.name}: {exc}") from exc
    cuda_s = obj.get("torch_cuda_manual_seed")
    if require_cuda or cuda_s is not None:
        if isinstance(cuda_s, list):
            if not cuda_s or not all(torch.is_tensor(t) and t.dtype == torch.uint8 and t.ndim == 1 and t.numel() >= 16 for t in cuda_s):
                raise ValueError(f"Invalid or empty torch_cuda_manual_seed list in {path.name}")
            device_count = prelaunch_cuda_devices
            if device_count is None and torch.cuda.is_available():
                device_count = torch.cuda.device_count()
            if device_count is not None and len(cuda_s) != device_count:
                raise ValueError(f"torch_cuda_manual_seed count {len(cuda_s)} != device_count {device_count} in {path.name}")
            if prelaunch_cuda_devices is None and torch.cuda.is_available():
                for dev_i, t_c in enumerate(cuda_s):
                    try:
                        torch.Generator(device=f"cuda:{dev_i}").set_state(t_c)
                    except Exception as exc:
                        raise ValueError(f"Unusable CUDA RNG state for device {dev_i} in {path.name}: {exc}") from exc
        elif torch.is_tensor(cuda_s) and cuda_s.dtype == torch.uint8 and cuda_s.ndim == 1 and cuda_s.numel() >= 16:
            if prelaunch_cuda_devices is None and torch.cuda.is_available():
                try:
                    torch.Generator(device="cuda:0").set_state(cuda_s)
                except Exception as exc:
                    raise ValueError(f"Unusable CUDA RNG state in {path.name}: {exc}") from exc
        else:
            raise ValueError(f"Missing or invalid torch_cuda_manual_seed in {path.name}")


def _verify_scheduler_pkl(
    path: Path, *, expected_step: Optional[int] = None, require_lr_lambdas: bool = False
) -> None:
    obj = _load_resume_payload(path)
    if not isinstance(obj, dict) or "last_epoch" not in obj or "base_lrs" not in obj:
        raise ValueError(f"Invalid LR scheduler payload in {path.name}")
    if type(obj["last_epoch"]) is not int:
        raise ValueError(f"Non-integer LR scheduler last_epoch={obj['last_epoch']!r} in {path.name}")
    if expected_step is not None and obj["last_epoch"] != int(expected_step):
        raise ValueError(
            f"LR scheduler last_epoch={obj['last_epoch']!r} != expected successful_steps={int(expected_step)} in {path.name}"
        )
    base_lrs = obj["base_lrs"]
    if not isinstance(base_lrs, (list, tuple)) or not base_lrs:
        raise ValueError(f"Invalid LR scheduler base_lrs in {path.name}")
    if require_lr_lambdas or "lr_lambdas" in obj:
        lr_lambdas = obj.get("lr_lambdas")
        if (
            not isinstance(lr_lambdas, (list, tuple))
            or len(lr_lambdas) != len(base_lrs)
            or any(state is not None and not isinstance(state, dict) for state in lr_lambdas)
        ):
            raise ValueError(f"Invalid LR scheduler lr_lambdas in {path.name}")


def _rank_owns_slot_file(rel_s: str, rank_filter: int, no_deepspeed: bool) -> bool:
    if rel_s == f"random_states_{rank_filter}.pkl":
        return True
    if not no_deepspeed:
        if rel_s == f"pytorch_model/bf16_zero_pp_rank_{rank_filter}_mp_rank_00_optim_states.pt":
            return True
        if rank_filter == 0 and (
            not (rel_s.startswith("random_states_") and rel_s.endswith(".pkl"))
            and not (rel_s.startswith("pytorch_model/bf16_zero_pp_rank_") and rel_s.endswith("_mp_rank_00_optim_states.pt"))
        ):
            return True
        return False
    return rank_filter == 0


def _validate_resume_slot_files(
    slot: Path,
    rmeta: dict,
    *,
    expected_world_size: Optional[int] = None,
    no_deepspeed: bool = False,
    require_in_manifest: bool = False,
    verify_payloads: bool = False,
    require_latest: bool = False,
    expected_slot_name: Optional[str] = None,
    rank_filter: Optional[int] = None,
    preverified_shas: Optional[Dict[str, str]] = None,
    prelaunch: bool = False,
    parent_verified: bool = False,
    full_payloads: bool = True,
) -> None:
    if not isinstance(rmeta, dict):
        raise ValueError("resume_meta.json must be a JSON object")
    files = rmeta.get("slot_files")
    if not isinstance(files, list) or not files or any(not isinstance(v, str) or not v for v in files):
        raise ValueError("Invalid or empty slot_files in resume_meta.json")
    if len(set(files)) != len(files):
        raise ValueError("Duplicate entries in resume_meta.json slot_files")
    slot_res = _retry_resume_read(slot.resolve, strict=True)
    fmt_ver = int(rmeta.get("slot_format_version", 1)) if isinstance(rmeta.get("slot_format_version", 1), int) and not isinstance(rmeta.get("slot_format_version", 1), bool) else 1
    if fmt_ver >= 2 and _is_real_path(slot):
        w_tok = rmeta.get("slot_write_token")
        if not isinstance(w_tok, str) or not w_tok:
            raise RuntimeError(f"Resume slot missing valid slot_write_token for {slot.name}: {w_tok!r}")
        check_name = expected_slot_name if expected_slot_name is not None else slot.name
        if check_name.startswith(".resume-"):
            exact_ok = check_name == f".resume-{w_tok}"
            staged_ok = (expected_slot_name is None) and bool(
                re.fullmatch(rf"\.resume-{re.escape(w_tok)}_[0-9a-f]{{20}}", check_name)
            )
            if not (exact_ok or staged_ok):
                raise RuntimeError(f"Resume slot write token mismatch for {check_name}: {w_tok!r}")
        if expected_slot_name is not None and slot.name.startswith(".resume-") and slot.name != expected_slot_name:
            if not re.fullmatch(rf"\.resume-{re.escape(w_tok)}_[0-9a-f]{{20}}", slot.name):
                raise RuntimeError(f"Staged resume directory token mismatch for {slot.name}: {w_tok!r}")
    norm_files = []
    live_sizes = {}
    for rel in files:
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise RuntimeError(f"Unsafe relative path in slot_files: {rel!r}")
        fp = slot / rel_p
        if (
            _retry_resume_read(fp.is_symlink)
            or not _retry_resume_read(fp.resolve, strict=True).is_relative_to(slot_res)
            or not _retry_resume_read(fp.is_file)
        ):
            raise FileNotFoundError(f"Missing or unsafe resume artifact declared in slot_files: {rel}")
        sz = int(_retry_resume_read(fp.stat).st_size)
        if sz <= 0:
            raise ValueError(f"Empty resume artifact declared in slot_files: {rel}")
        rel_s = rel_p.as_posix()
        norm_files.append(rel_s)
        live_sizes[rel_s] = sz
    raw_sizes = rmeta.get("slot_file_sizes")
    if fmt_ver >= 2 or raw_sizes is not None:
        if not isinstance(raw_sizes, dict) or set(raw_sizes.keys()) != set(norm_files):
            raise ValueError("Resume slot_file_sizes missing or mismatched with slot_files")
        for rel_s, exp_sz in raw_sizes.items():
            if type(exp_sz) is not int or exp_sz <= 0 or live_sizes.get(rel_s) != exp_sz:
                raise ValueError(f"Resume artifact size mismatch for {rel_s}: live={live_sizes.get(rel_s)} != expected={exp_sz}")
    verified_file_shas: Dict[str, str] = {}
    file_shas = rmeta.get("slot_file_sha256")
    if fmt_ver == 3:
        expected_small = {rel for rel in norm_files if rel == "latest" or rel.endswith(".pkl")}
        if not isinstance(rmeta.get("slot_small_sha256"), dict) or set(rmeta["slot_small_sha256"]) != expected_small:
            raise ValueError("Missing small-file digests in fast resume slot")
    if (fmt_ver >= 2 and fmt_ver != 3) or file_shas is not None:
        if not isinstance(file_shas, dict) or set(file_shas.keys()) != set(norm_files):
            raise ValueError("Resume slot_file_sha256 missing or mismatched with slot_files")
        for rel_s, exp_sha in file_shas.items():
            if not isinstance(exp_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", exp_sha):
                raise ValueError(f"Invalid slot_file_sha256 entry: {rel_s}")
        if verify_payloads and _is_real_path(slot):
            for rel_s, exp_sha in file_shas.items():
                if rank_filter is not None and not _rank_owns_slot_file(rel_s, int(rank_filter), no_deepspeed):
                    continue
                if (parent_verified or not full_payloads) and rel_s.endswith(("model_states.pt", "optim_states.pt")):
                    continue
                if preverified_shas is not None and preverified_shas.get(rel_s) == exp_sha:
                    continue
                if _retry_resume_read(_file_sha256, slot / rel_s) != exp_sha:
                    raise ValueError(f"Resume artifact SHA-256 mismatch for {rel_s}")
                verified_file_shas[rel_s] = exp_sha
    small_shas = rmeta.get("slot_small_sha256")
    if small_shas is not None and _is_real_path(slot):
        if not isinstance(small_shas, dict):
            raise ValueError("Invalid slot_small_sha256 in resume_meta.json")
        for rel_s, exp_sha in small_shas.items():
            if rel_s not in live_sizes or not isinstance(exp_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", exp_sha):
                raise ValueError(f"Invalid slot_small_sha256 entry: {rel_s}")
            if rank_filter is not None and not _rank_owns_slot_file(rel_s, int(rank_filter), no_deepspeed):
                continue
            if preverified_shas is not None and preverified_shas.get(rel_s) == exp_sha:
                continue
            if rel_s in verified_file_shas:
                actual_sha = verified_file_shas[rel_s]
            else:
                actual_sha = _retry_resume_read(_file_sha256, slot / rel_s)
            if actual_sha != exp_sha:
                raise ValueError(f"Resume artifact SHA-256 mismatch for {rel_s}")
    if expected_world_size is not None:
        ws = int(expected_world_size)
        rng_options = {"prelaunch_cuda_devices": ws} if prelaunch else {}
        check_files = set(norm_files)
        if not require_in_manifest:
            for dp in _retry_resume_read(lambda: list(slot_res.rglob("*"))):
                if (
                    _retry_resume_read(dp.is_file)
                    and not _retry_resume_read(dp.is_symlink)
                    and _retry_resume_read(dp.stat).st_size > 0
                ):
                    check_files.add(dp.relative_to(slot_res).as_posix())
        nested_sched = [f for f in check_files if "/" in f and Path(f).name.startswith("custom_checkpoint_") and f.endswith(".pkl")]
        if nested_sched:
            raise RuntimeError(f"Misplaced scheduler checkpoint outside slot root: {nested_sched[0]}")
        root_sched = sorted(f for f in check_files if "/" not in f and f.startswith("custom_checkpoint_") and f.endswith(".pkl"))
        if root_sched != ["custom_checkpoint_0.pkl"]:
            raise RuntimeError(
                f"Resume slot must contain exactly root custom_checkpoint_0.pkl, got {root_sched!r}"
            )
        nested_rng = [f for f in check_files if "/" in f and Path(f).name.startswith("random_states_") and f.endswith(".pkl")]
        if nested_rng:
            raise RuntimeError(f"Misplaced RNG checkpoint outside slot root: {nested_rng[0]}")
        expected_rngs = sorted(f"random_states_{r_idx}.pkl" for r_idx in range(ws))
        root_rngs = sorted(f for f in check_files if "/" not in f and f.startswith("random_states_") and f.endswith(".pkl"))
        if root_rngs != expected_rngs:
            missing_rng = sorted(set(expected_rngs) - set(root_rngs))
            if missing_rng:
                raise RuntimeError(f"Resume slot missing per-rank RNG file: {missing_rng[0]}")
            raise RuntimeError(f"Unexpected per-rank RNG file set in resume slot: {root_rngs!r}")
        if not no_deepspeed:
            latest_p = slot / "latest"
            has_latest = ("latest" in check_files) or (_is_real_path(slot) and _retry_resume_read(latest_p.is_file))
            if has_latest:
                tag_txt = _retry_resume_read(latest_p.read_text, encoding="utf-8").strip()
                if tag_txt != "pytorch_model":
                    raise RuntimeError(f"DeepSpeed resume slot root latest tag mismatch: {tag_txt!r} != 'pytorch_model'")
            elif require_latest:
                raise RuntimeError("DeepSpeed resume slot missing root latest tag file")
            stray_ds = [
                f for f in check_files
                if f.endswith(("model_states.pt", "optim_states.pt")) and Path(f).parent.as_posix() != "pytorch_model"
            ]
            if stray_ds:
                raise RuntimeError(f"Misplaced DeepSpeed shard outside pytorch_model/: {stray_ds[0]}")
            if "pytorch_model/mp_rank_00_model_states.pt" not in check_files:
                raise RuntimeError("DeepSpeed resume slot missing pytorch_model/mp_rank_00_model_states.pt")
            opt_files = sorted(
                f for f in check_files
                if Path(f).parent.as_posix() == "pytorch_model" and f.endswith("optim_states.pt")
            )
            expected_opts = sorted(f"pytorch_model/bf16_zero_pp_rank_{r_idx}_mp_rank_00_optim_states.pt" for r_idx in range(ws))
            if opt_files != expected_opts:
                missing_opt = sorted(set(expected_opts) - set(opt_files))
                if missing_opt:
                    raise RuntimeError(
                        f"DeepSpeed resume slot missing BF16 optim_states.pt shard: {missing_opt[0]} (expected 0..{ws - 1})"
                    )
                raise RuntimeError(f"DeepSpeed resume slot has unexpected optim_states.pt set: {opt_files!r}")
            if verify_payloads and _is_real_path(slot):
                exp_step = rmeta.get("successful_steps") if isinstance(rmeta.get("successful_steps"), int) and not isinstance(rmeta.get("successful_steps"), bool) else None
                req_cuda = bool(torch.cuda.is_available())
                if rank_filter is None or int(rank_filter) == 0:
                    _verify_scheduler_pkl(
                        slot / "custom_checkpoint_0.pkl",
                        expected_step=exp_step,
                        require_lr_lambdas=rmeta.get("lr_scheduler_type") == "cosine_with_min_lr",
                    )
                    if not parent_verified and (preverified_shas is None or "pytorch_model/mp_rank_00_model_states.pt" not in preverified_shas):
                        _verify_zip_pt_archive(slot / "pytorch_model/mp_rank_00_model_states.pt", check_crc=full_payloads)
                for r_idx in range(ws):
                    if rank_filter is not None and int(rank_filter) != r_idx:
                        continue
                    _verify_rng_pkl(slot / f"random_states_{r_idx}.pkl", require_cuda=req_cuda, **rng_options)
                    opt_rel = f"pytorch_model/bf16_zero_pp_rank_{r_idx}_mp_rank_00_optim_states.pt"
                    if not parent_verified and (preverified_shas is None or opt_rel not in preverified_shas):
                        _verify_zip_pt_archive(slot / opt_rel, check_crc=full_payloads)
        else:
            if "optimizer.bin" not in check_files:
                raise RuntimeError("DDP resume slot missing optimizer.bin at slot root")
            has_single_model = ("model.safetensors" in check_files) or ("pytorch_model.bin" in check_files)
            if not has_single_model:
                raise RuntimeError("DDP resume slot missing model state files at slot root")
            if verify_payloads and _is_real_path(slot):
                exp_step = rmeta.get("successful_steps") if isinstance(rmeta.get("successful_steps"), int) and not isinstance(rmeta.get("successful_steps"), bool) else None
                req_cuda = bool(torch.cuda.is_available())
                if rank_filter is None or int(rank_filter) == 0:
                    _verify_scheduler_pkl(
                        slot / "custom_checkpoint_0.pkl",
                        expected_step=exp_step,
                        require_lr_lambdas=rmeta.get("lr_scheduler_type") == "cosine_with_min_lr",
                    )
                    if "model.safetensors" in check_files:
                        _retry_resume_read(_verify_safetensors_header, slot / "model.safetensors")
                    elif "pytorch_model.bin" in check_files:
                        if preverified_shas is None or "pytorch_model.bin" not in preverified_shas:
                            _verify_zip_pt_archive(slot / "pytorch_model.bin", check_crc=True)
                    if preverified_shas is None or "optimizer.bin" not in preverified_shas:
                        _verify_zip_pt_archive(slot / "optimizer.bin", check_crc=True)
                for r_idx in range(ws):
                    if rank_filter is not None and int(rank_filter) != r_idx:
                        continue
                    _verify_rng_pkl(slot / f"random_states_{r_idx}.pkl", require_cuda=req_cuda, **rng_options)


def _append_jsonl_resilient(path: Path, rec: dict, pending: List[str], *, max_pending: int = 200) -> None:
    line = json.dumps(rec) + "\n"
    first_record = int(pending[:1] == ["\n"])
    if len(pending) - first_record >= max_pending:
        del pending[first_record : len(pending) - max_pending + 1]
    pending.append(line)
    payload = "".join(pending)
    fh = None
    try:
        fh = open(path, "a", encoding="utf-8")
    except OSError as exc:
        print(f"[LOG WARN] Transient error opening {path.name} (training continues): {exc}", file=sys.stderr, flush=True)
        return
    try:
        if fh.write(payload) != len(payload):
            raise OSError(errno.EIO, "Short training log write")
        fh.flush()
        fh.close()
        fh = None
        pending.clear()
    except OSError as exc:
        pending[:] = ["\n"]
        print(f"[LOG WARN] Transient error writing {path.name} (training continues): {exc}", file=sys.stderr, flush=True)
    finally:
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass


def _max_logged_step(out_dir) -> int:
    if not _is_real_path(out_dir):
        return 0
    log_p = out_dir / "train_log.jsonl"
    try:
        st = _retry_resume_read(_lstat_or_none, log_p)
    except OSError as exc:
        raise RuntimeError(f"Cannot inspect {log_p}: {exc}") from exc
    if st is None or st.st_size == 0:
        return 0
    max_step = 0
    try:
        lines = _retry_resume_read(log_p.read_text, encoding="utf-8").splitlines()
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


def discover_resume_state(
    out_dir,
    *,
    resume_save_every_steps: Optional[int] = None,
    resume_first_save_steps: Optional[int] = None,
    retries: int = 3,
    expected_world_size: Optional[int] = None,
    no_deepspeed: Optional[bool] = None,
    verify_payloads: bool = False,
):
    current = _managed_resume_target(out_dir / "resume_state", retries=retries)
    if current is not None:
        if _is_real_path(current):
            try:
                rmeta = json.loads(_retry_resume_read((current / "resume_meta.json").read_text, encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Active resume_state target {current} has unreadable resume_meta.json: {exc}") from exc
            ws_eff = expected_world_size
            if ws_eff is None and type(rmeta.get("world_size")) is int and rmeta["world_size"] > 0:
                ws_eff = int(rmeta["world_size"])
            no_ds_eff = (
                bool(no_deepspeed)
                if no_deepspeed is not None
                else bool(rmeta.get("no_deepspeed", False) or rmeta.get("smoke_run", False))
            )
            fmt_ver = int(rmeta.get("slot_format_version", 1)) if type(rmeta.get("slot_format_version", 1)) is int else 1
            _validate_resume_slot_files(
                current,
                rmeta,
                expected_world_size=ws_eff,
                no_deepspeed=no_ds_eff,
                verify_payloads=verify_payloads,
                require_latest=(verify_payloads and (not no_ds_eff) and fmt_ver >= 2),
            )
        return current
    try:
        siblings = _retry_resume_read(lambda: sorted(
            (p for p in out_dir.glob(".*") if p.name.startswith((".resume-", ".unpublished-"))),
            key=lambda p: p.name,
        ))
    except OSError as exc:
        raise RuntimeError(f"Cannot enumerate resume slots under {out_dir}: {exc}") from exc
    protected = []
    for slot in siblings:
        if slot.name.startswith(".unpublished-") or not _slot_is_provably_staging_only(slot):
            protected.append(slot.name)
    if protected:
        raise RuntimeError(
            f"resume_state symlink is missing in {out_dir}, but {len(protected)} recoverable or unknown "
            f".resume-* slot(s) exist ({', '.join(protected[:6])}); refusing to delete candidates, guess by mtime, "
            "or silently restart from step 0"
        )
    first_save = resume_first_save_steps if resume_first_save_steps is not None else resume_save_every_steps
    if first_save is not None and int(first_save) > 0:
        max_step = _max_logged_step(out_dir)
        if max_step >= int(first_save):
            raise RuntimeError(
                f"Prior train_log.jsonl in {out_dir} reached step={max_step} (>= first resume save step {int(first_save)}), "
                "but no resume_state symlink exists; refusing to silently restart from step 0"
            )
    return None


def _prepared_resume_args(args):
    source = args.prepared_resume_source
    staged = args.prepared_resume_local
    owner_pid = args.prepared_resume_parent
    if args.expect_no_resume and any(value is not None for value in (source, staged, owner_pid, args.resume_from_state_dir)):
        raise ValueError("expect_no_resume cannot be combined with prepared or explicit resume")
    if source is None and staged is None and owner_pid is None:
        return None
    if source is None or staged is None or owner_pid is None or owner_pid <= 0:
        raise ValueError("Prepared resume requires source, local checkpoint and a positive parent PID")
    if not source.is_absolute() or not staged.is_absolute() or source == staged:
        raise ValueError("Prepared resume requires distinct absolute source and local paths")
    if args.resume_from_state_dir is not None:
        raise ValueError("Prepared resume cannot override an explicit resume_from_state_dir")
    return source, staged, owner_pid


def _require_prepared_resume_source(out_dir, source):
    if _managed_resume_target(out_dir / "resume_state") != source:
        raise RuntimeError(f"Prepared resume source is no longer the active checkpoint in {out_dir}")


def _require_no_resume(out_dir, source):
    if source is not None:
        raise RuntimeError(f"A resume checkpoint appeared after launch preparation in {out_dir}; retry pre-launch preparation")


def _should_save_resume(step, stop_at_step, max_steps, first_save, interval):
    return step < max_steps and (step == stop_at_step or (step >= first_save and (step - first_save) % interval == 0))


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
    expected_base_lrs: Optional[List[float]] = None,
    expected_group_names: Optional[List[str]] = None,
    expected_group_wds: Optional[List[float]] = None,
) -> None:
    succ = int(rmeta["successful_steps"])
    live_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    sched_lrs = [float(x) for x in lr_scheduler.get_last_lr()]
    if len(live_lrs) != int(expected_num_groups) or len(sched_lrs) != int(expected_num_groups):
        raise RuntimeError(
            f"Restored param_group count mismatch: optimizer={len(live_lrs)}, scheduler={len(sched_lrs)}, expected={expected_num_groups}"
        )
    if expected_group_names is not None:
        live_names = [str(g.get("name", f"g{i}")) for i, g in enumerate(optimizer.param_groups)]
        if live_names != list(expected_group_names):
            raise RuntimeError(f"Restored param_group names mismatch: {live_names} != {list(expected_group_names)}")
    if expected_group_wds is not None:
        live_wds = [float(g.get("weight_decay", 0.0)) for g in optimizer.param_groups]
        if not np.allclose(live_wds, [float(x) for x in expected_group_wds], rtol=1e-06, atol=1e-12):
            raise RuntimeError(f"Restored param_group weight_decay mismatch: {live_wds} != {list(expected_group_wds)}")
    if not np.allclose(live_lrs, sched_lrs, rtol=1e-05, atol=1e-12):
        raise RuntimeError(f"Restored LR mismatch before step {succ + 1}: optimizer={live_lrs} vs scheduler={sched_lrs}")
    sched_epoch = getattr(lr_scheduler, "last_epoch", None)
    if sched_epoch is None or int(sched_epoch) != succ:
        raise RuntimeError(f"Restored lr_scheduler.last_epoch={sched_epoch!r} != successful_steps={succ}")
    raw_base_lrs = getattr(lr_scheduler, "base_lrs", None)
    if not isinstance(raw_base_lrs, (list, tuple)) or len(raw_base_lrs) != int(expected_num_groups):
        raise RuntimeError(f"Restored lr_scheduler.base_lrs invalid: {raw_base_lrs!r}")
    sched_base_lrs = [float(x) for x in raw_base_lrs]
    if expected_base_lrs is not None:
        exp_b = [float(x) for x in expected_base_lrs]
        if len(exp_b) != int(expected_num_groups) or not np.allclose(sched_base_lrs, exp_b, rtol=1e-06, atol=1e-12):
            raise RuntimeError(f"Restored lr_scheduler.base_lrs={sched_base_lrs} != expected={exp_b}")
        ref_base_lrs = exp_b
    else:
        ref_base_lrs = sched_base_lrs
    lr_lambdas = getattr(lr_scheduler, "lr_lambdas", None)
    if isinstance(lr_lambdas, (list, tuple)) and len(lr_lambdas) == int(expected_num_groups) and all(callable(fn) for fn in lr_lambdas):
        exp_step_lrs = [float(b) * float(fn(succ)) for b, fn in zip(ref_base_lrs, lr_lambdas)]
        if not np.allclose(live_lrs, exp_step_lrs, rtol=1e-05, atol=1e-12) or not np.allclose(sched_lrs, exp_step_lrs, rtol=1e-05, atol=1e-12):
            raise RuntimeError(
                f"Restored LR diverges from schedule formula at step {succ}: live={live_lrs}, sched={sched_lrs}, expected={exp_step_lrs}"
            )
    inner_opt = getattr(optimizer, "optimizer", optimizer)
    base_opt = getattr(inner_opt, "optimizer", inner_opt)
    opt_state = getattr(base_opt, "state", None)
    if not isinstance(opt_state, dict) or len(opt_state) == 0:
        raise RuntimeError("Restored optimizer state is empty after load_state")
    matched_succ_step = False
    for idx_s, (p_key, st_entry) in enumerate(opt_state.items()):
        if not isinstance(st_entry, dict):
            raise RuntimeError(f"Restored optimizer state[{idx_s}] is not a dict: {type(st_entry).__name__}")
        st_step = st_entry.get("step")
        if st_step is None:
            raise RuntimeError(f"Restored optimizer state[{idx_s}] missing step")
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
            if torch.is_tensor(p_key) and t_m.shape != p_key.shape:
                raise RuntimeError(f"Restored optimizer state[{idx_s}].{k_m} shape {tuple(t_m.shape)} != param shape {tuple(p_key.shape)}")
    if not matched_succ_step:
        raise RuntimeError(f"No restored optimizer state entry matched successful_steps={succ}")
    base_groups = getattr(base_opt, "param_groups", None)
    if isinstance(base_groups, list):
        for g_idx, grp in enumerate(base_groups):
            g_params = [
                p for p in grp.get("params", ())
                if torch.is_tensor(p) and ((not no_deepspeed) or getattr(p, "requires_grad", True))
            ]
            if g_params and not all(p in opt_state for p in g_params):
                raise RuntimeError(f"Restored optimizer state missing Adam entries for param_group[{g_idx}]")
    if not no_deepspeed:
        fp32_parts = getattr(inner_opt, "single_partition_of_fp32_groups", None)
        if fp32_parts is None:
            fp32_parts = getattr(inner_opt, "fp32_groups_flat_partition", None)
        if not isinstance(fp32_parts, (list, tuple)) or len(fp32_parts) != int(expected_num_groups):
            raise RuntimeError(
                f"Restored DeepSpeed ZeRO-2 FP32 master partition count mismatch: {0 if fp32_parts is None else len(fp32_parts)} != {expected_num_groups}"
            )
        bf16_part_groups = getattr(inner_opt, "bf16_partitioned_groups", None)
        bit16_flat_groups = getattr(inner_opt, "bit16_groups_flat", None)
        if bit16_flat_groups is None:
            bit16_flat_groups = getattr(inner_opt, "fp16_groups_flat", None)
        real_dp_pgs = getattr(inner_opt, "real_dp_process_group", None)
        dp_pg = getattr(inner_opt, "dp_process_group", None)
        for idx_p, part_t in enumerate(fp32_parts):
            if (not torch.is_tensor(part_t)) or part_t.dtype != torch.float32 or (not bool(torch.isfinite(part_t).all().item())):
                raise RuntimeError(f"Restored DeepSpeed FP32 partition[{idx_p}] invalid or non-finite")
            if part_t not in opt_state:
                raise RuntimeError(f"Restored DeepSpeed optimizer state missing FP32 partition[{idx_p}]")
            st_p = opt_state[part_t]
            for k_m in ("exp_avg", "exp_avg_sq"):
                if st_p[k_m].numel() != part_t.numel():
                    raise RuntimeError(f"Restored DeepSpeed partition[{idx_p}].{k_m} numel mismatch")
            lp_slice = None
            if isinstance(bf16_part_groups, (list, tuple)) and idx_p < len(bf16_part_groups):
                parts_i = bf16_part_groups[idx_p]
                if isinstance(parts_i, (list, tuple)) and parts_i:
                    pg_i = real_dp_pgs[idx_p] if (isinstance(real_dp_pgs, (list, tuple)) and idx_p < len(real_dp_pgs)) else dp_pg
                    dp_idx = dist.get_rank(group=pg_i) if (dist.is_initialized() and pg_i is not None) else (rank if rank < len(parts_i) else 0)
                    lp_slice = parts_i[dp_idx]
            elif isinstance(bit16_flat_groups, (list, tuple)) and idx_p < len(bit16_flat_groups):
                flat_i = bit16_flat_groups[idx_p]
                if torch.is_tensor(flat_i):
                    dp_idx = dist.get_rank(group=dp_pg) if (dist.is_initialized() and dp_pg is not None) else rank
                    p_len = part_t.numel()
                    if (dp_idx + 1) * p_len <= flat_i.numel():
                        lp_slice = flat_i.narrow(0, dp_idx * p_len, p_len)
            if lp_slice is not None and torch.is_tensor(lp_slice):
                if lp_slice.numel() != part_t.numel():
                    raise RuntimeError(f"Restored DeepSpeed BF16/FP32 partition[{idx_p}] size mismatch")
                if not torch.equal(lp_slice.detach(), part_t.detach().to(lp_slice.dtype)):
                    raise RuntimeError(
                        f"Restored DeepSpeed model weights disagree with FP32 master partition[{idx_p}]"
                    )
    for pname, pval in model.named_parameters():
        if torch.is_floating_point(pval) and pval.numel() > 0 and (not bool(torch.isfinite(pval.detach()).all().item())):
            raise RuntimeError(f"Restored model parameter non-finite: {pname}")
    rng_path = res_p / f"random_states_{rank}.pkl"
    if not _retry_resume_read(rng_path.is_file):
        raise FileNotFoundError(f"Missing per-rank RNG file during post-load verification: {rng_path}")
    exp_rng = _load_resume_payload(rng_path)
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


def _remove_empty_resume_dir(directory):
    try:
        directory.rmdir()
    except FileNotFoundError:
        pass


def _write_resume_text(path, text):
    if path.write_text(text, encoding="utf-8", newline="\n") != len(text):
        raise OSError(errno.EIO, f"Short write: {path}")


def _retire_slot(slot, *, link=None):
    receipt = slot / "resume_meta.json"
    if not stat.S_ISREG(_retry_resume_read(receipt.lstat).st_mode):
        raise RuntimeError("Unsafe resume metadata")
    owned = json.loads(_retry_resume_read(receipt.read_text, encoding="utf-8"))["slot_files"]
    if not isinstance(owned, list) or any(not isinstance(name, str) or not name for name in owned):
        raise ValueError("Invalid slot_files while retiring resume slot")
    slot_res = _retry_resume_read(slot.resolve, strict=True)
    marker = slot / _RESUME_STAGING_MARKER
    directories = {slot}
    artifacts = set()
    for name in owned:
        path = slot / name
        rel = Path(name)
        if rel.is_absolute() or not rel.parts or ".." in rel.parts or path in (receipt, marker):
            raise RuntimeError("Unsafe resume artifact")
        if not _retry_resume_read(path.resolve).is_relative_to(slot_res) or _retry_resume_read(path.is_symlink):
            raise RuntimeError("Unsafe resume artifact")
        entry = _retry_resume_read(_lstat_or_none, path)
        if entry is not None and not stat.S_ISREG(entry.st_mode):
            raise RuntimeError("Unsafe resume artifact")
        directories.update(parent for parent in path.parents if parent.is_relative_to(slot))
        artifacts.add(path)
    for extra in _retry_resume_read(lambda: list(slot.rglob("*"))):
        if _retry_resume_read(extra.is_symlink):
            raise RuntimeError("Unsafe resume artifact")
        if _retry_resume_read(extra.is_file) and extra not in (receipt, marker) and (
            _is_checkpoint_artifact_name(extra.name) or extra.name in ("latest", "zero_to_fp32.py")
        ):
            if not _retry_resume_read(extra.resolve).is_relative_to(slot_res):
                raise RuntimeError("Unsafe resume artifact")
            directories.update(parent for parent in extra.parents if parent.is_relative_to(slot))
            artifacts.add(extra)
    _retry_resume_io(_write_resume_text, marker, slot.name)
    if link is not None:
        _retry_resume_io(link.unlink, missing_ok=True)
        _retry_resume_io(_sync_dir, link.parent)
    _retry_resume_io(receipt.unlink, missing_ok=True)
    for path in sorted(artifacts):
        _retry_resume_io(path.unlink, missing_ok=True)
    _retry_resume_io(marker.unlink, missing_ok=True)
    for directory in sorted(directories, key=lambda x: len(x.parts), reverse=True):
        _retry_resume_io(_remove_empty_resume_dir, directory)


def publish_resume(
    staging,
    link,
    *,
    expected_world_size: Optional[int] = None,
    no_deepspeed: bool = False,
    verify_payloads: bool = False,
    preverified_shas: Optional[Dict[str, str]] = None,
    verified_shards=None,
):
    from scripts.cluster import job_fence

    old = _managed_resume_target(link)
    if (
        staging.parent != link.parent
        or not staging.name.startswith(".resume-")
        or not _retry_resume_read((staging / "resume_meta.json").is_file)
    ):
        raise ValueError("Incomplete resume slot")
    meta_doc = json.loads(_retry_resume_read((staging / "resume_meta.json").read_text, encoding="utf-8"))
    if not isinstance(meta_doc, dict) or "slot_files" not in meta_doc:
        raise ValueError("Incomplete resume slot metadata")
    exp_ws = expected_world_size
    if exp_ws is None and type(meta_doc.get("world_size")) is int and meta_doc["world_size"] > 0:
        exp_ws = int(meta_doc["world_size"])
    eff_no_ds = bool(no_deepspeed or meta_doc.get("no_deepspeed", False) or meta_doc.get("smoke_run", False))
    fmt_ver = int(meta_doc.get("slot_format_version", 1)) if type(meta_doc.get("slot_format_version", 1)) is int else 1
    def checked_shas():
        if not verified_shards:
            return None
        from caf_vla.ckpt_io import _stat_sig

        shas = {}
        for rel, (digest, identity) in verified_shards.items():
            if (meta_doc.get("slot_file_sha256", {}).get(rel) != digest
                    or _retry_resume_read(_stat_sig, staging / rel) != identity):
                raise RuntimeError(f"DeepSpeed shard changed before publication: {rel}")
            shas[rel] = digest
        return shas

    _validate_resume_slot_files(
        staging,
        meta_doc,
        expected_world_size=exp_ws,
        no_deepspeed=eff_no_ds,
        require_in_manifest=True,
        verify_payloads=verify_payloads,
        require_latest=((verify_payloads or fmt_ver == 3) and (not eff_no_ds) and fmt_ver >= 2),
        preverified_shas=(checked_shas() if verify_payloads else preverified_shas),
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
        if verified_shards:
            checked_shas()
        with job_fence():
            durable_replace(temporary, link)
            if old is not None and old != staging.resolve():
                _retire_slot(old)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def discard_resume(out_dir, *, after_completion=False):
    from scripts.cluster import job_fence

    link = out_dir / "resume_state"
    completed = after_completion
    try:
        if not _retry_resume_read((out_dir / "TRAINING_COMPLETE.json").is_file):
            raise RuntimeError("Missing completion marker")
        completed = True
        with job_fence():
            target = _managed_resume_target(link, retries=_RESUME_IO_ATTEMPTS)
            if target is not None:
                _retire_slot(target, link=link)
    except (OSError, _UnreadableResumeLink) as exc:
        if not completed or not _transient_cleanup_error(exc):
            raise
        _warn_resume_cleanup(out_dir, exc)


def _transient_cleanup_error(exc):
    error = exc.__cause__ if isinstance(exc, _UnreadableResumeLink) else exc
    return isinstance(error, OSError) and error.errno in _RESUME_IO_ERRNOS


def _warn_resume_cleanup(out_dir, exc):
    print(f"[WARN] Could not finish resume cleanup after completion in {out_dir}: {exc}", file=sys.stderr, flush=True)


def _publish_training_completion(out_dir: Path, receipt: dict, *, checkpoint=None) -> None:
    from contextlib import nullcontext
    from scripts.cluster import job_fence

    if checkpoint is not None:
        pending_ckpt, final_ckpt = checkpoint
        _sync_file(pending_ckpt)
        final_stat = _retry_resume_read(pending_ckpt.stat)
        receipt = dict(
            receipt,
            final_ckpt_size=int(final_stat.st_size),
            final_ckpt_mtime_ns=int(final_stat.st_mtime_ns),
            final_ckpt_name=final_ckpt.name,
        )
    done_tag = f"{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp_done = out_dir / f".TRAINING_COMPLETE.json.{done_tag}.tmp"
    published = False
    try:
        payload = json.dumps(receipt, indent=2)
        _retry_resume_io(_write_resume_text, tmp_done, payload)
        with job_fence():
            if checkpoint is None:
                durable_replace(tmp_done, out_dir / "TRAINING_COMPLETE.json", expected_text=payload)
            else:
                os.replace(pending_ckpt, final_ckpt)
                _sync_dir(final_ckpt.parent)
                durable_replace(tmp_done, out_dir / "TRAINING_COMPLETE.json", expected_text=payload, fence=nullcontext)
            published = True
            discard_resume(out_dir, after_completion=True)
    finally:
        if not published:
            try:
                _retry_resume_io(tmp_done.unlink, missing_ok=True)
            except OSError as exc:
                print(f"[WARN] Could not remove incomplete receipt {tmp_done}: {exc}", file=sys.stderr, flush=True)


def _finish_training_export(out_dir, pending_ckpt, final_ckpt, receipt, held_lease):
    from scripts.cluster import LeaseLost

    if held_lease:
        try:
            _publish_training_completion(out_dir, receipt, checkpoint=(pending_ckpt, final_ckpt))
            return True
        except LeaseLost:
            if not pending_ckpt.is_file():
                raise
    attempt = out_dir / f".unpublished-{receipt['run_attempt_uuid']}"
    attempt.mkdir()
    retained = attempt / final_ckpt.name
    _sync_file(pending_ckpt)
    os.replace(pending_ckpt, retained)
    _sync_dir(attempt)
    _sync_dir(out_dir)
    print(f"[WARN] Retained unpublished Stage-1 weights at {retained}", file=sys.stderr, flush=True)
    return False


def retire_interrupted_saves(out_dir, *, protected_slot=None, after_completion=False):
    try:
        if after_completion and not _retry_resume_read((out_dir / "TRAINING_COMPLETE.json").is_file):
            raise RuntimeError("Missing completion marker")
        _retire_interrupted_saves(out_dir, protected_slot=protected_slot, after_completion=after_completion)
    except (OSError, _UnreadableResumeLink) as exc:
        if not after_completion or not _transient_cleanup_error(exc):
            raise
        _warn_resume_cleanup(out_dir, exc)


def _retire_interrupted_saves(out_dir, *, protected_slot, after_completion):
    current = _managed_resume_target(out_dir / "resume_state", retries=_RESUME_IO_ATTEMPTS if after_completion else 3)
    if protected_slot is not None:
        prot_res = protected_slot.resolve() if hasattr(protected_slot, "resolve") else protected_slot
        if current is None or current != prot_res:
            return
    completed = after_completion
    if not completed:
        try:
            completed = (out_dir / "TRAINING_COMPLETE.json").is_file()
        except OSError:
            completed = False
    protect_artifacts = after_completion or ((protected_slot is None) and (current is None) and (not completed))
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
                _retry_resume_io(_remove_empty_resume_dir, path)
            elif path != marker:
                _retry_resume_io(path.unlink, missing_ok=True)
        _retry_resume_io(marker.unlink, missing_ok=True)
        _retry_resume_io(_remove_empty_resume_dir, slot)


def save_resume(accelerator, out_dir, meta, *, no_deepspeed: bool = False, verify_payloads: bool = False) -> Optional[bool]:
    from scripts.cluster import LeaseLost, LeaseUnavailable, job_fence

    tag = [uuid.uuid4().hex if accelerator.is_main_process else None]
    if dist.is_initialized():
        dist.broadcast_object_list(tag, src=0)
    staging = out_dir / (".resume-" + tag[0])
    prep_err = None
    held_lease = True
    if accelerator.is_main_process:
        try:
            with job_fence():
                staging.mkdir()
                (staging / _RESUME_STAGING_MARKER).write_text(staging.name, encoding="utf-8")
        except LeaseLost as exc:
            held_lease = None if isinstance(exc, LeaseUnavailable) else False
        except BaseException as exc:
            prep_err = f"save_resume staging init failed: {type(exc).__name__}: {exc}"
    held_lease = _sync_main_publication(held_lease, prep_err)
    if not held_lease:
        return held_lease
    accelerator.wait_for_everyone()
    write_error = None
    try:
        accelerator.save_state(str(staging))
    except Exception as exc:
        write_error = f"save_state failed in {staging}: {type(exc).__name__}: {exc}"
    _sync_rank_error(write_error)
    exp_ws = int(meta["world_size"]) if (type(meta.get("world_size")) is int and meta["world_size"] > 0) else None
    eff_no_ds = bool(no_deepspeed or meta.get("no_deepspeed", False) or meta.get("smoke_run", False))
    post_save_err = None
    local_shas: Dict[str, str] = {}
    local_verified = {}
    fast_slot = not verify_payloads and not eff_no_ds and exp_ws is not None
    if exp_ws is not None and _is_real_path(staging):
        try:
            my_rank = int(getattr(accelerator, "process_index", dist.get_rank() if dist.is_initialized() else 0))
            rng_rel = f"random_states_{my_rank}.pkl"
            rng_p = staging / rng_rel
            if (
                _retry_resume_read(rng_p.is_symlink)
                or not _retry_resume_read(rng_p.is_file)
                or _retry_resume_read(rng_p.stat).st_size <= 0
            ):
                raise FileNotFoundError(f"Missing or empty per-rank RNG file after save_state: {rng_p.name}")
            if verify_payloads or fast_slot:
                _verify_rng_pkl(rng_p, require_cuda=bool(torch.cuda.is_available()))
            local_shas[rng_rel] = _retry_resume_read(_file_sha256, rng_p)
            if not eff_no_ds:
                opt_rel = f"pytorch_model/bf16_zero_pp_rank_{my_rank}_mp_rank_00_optim_states.pt"
                opt_p = staging / opt_rel
                if (
                    _retry_resume_read(opt_p.is_symlink)
                    or not _retry_resume_read(opt_p.is_file)
                    or _retry_resume_read(opt_p.stat).st_size <= 0
                ):
                    raise FileNotFoundError(f"Missing or empty DeepSpeed BF16 optim shard for rank {my_rank}: {opt_rel}")
                shards = [(opt_rel, opt_p)]
                if my_rank == 0:
                    mod_rel = "pytorch_model/mp_rank_00_model_states.pt"
                    mod_p = staging / mod_rel
                    if (
                        _retry_resume_read(mod_p.is_symlink)
                        or not _retry_resume_read(mod_p.is_file)
                        or _retry_resume_read(mod_p.stat).st_size <= 0
                    ):
                        raise FileNotFoundError(f"Missing or empty DeepSpeed model shard: {mod_rel}")
                    shards.insert(0, (mod_rel, mod_p))
                for rel, shard in shards:
                    if fast_slot:
                        _verify_zip_pt_archive(shard, check_crc=False)
                        continue
                    if verify_payloads:
                        from caf_vla.ckpt_io import _stat_sig

                        identity = _retry_resume_read(_stat_sig, shard)
                        _verify_zip_pt_archive(shard, check_crc=True)
                    local_shas[rel] = _retry_resume_read(_file_sha256, shard)
                    if verify_payloads:
                        if _retry_resume_read(_stat_sig, shard) != identity:
                            raise RuntimeError(f"DeepSpeed shard changed during verification: {rel}")
                        local_verified[rel] = (local_shas[rel], identity)
            elif my_rank == 0:
                for rel_ddp in ("optimizer.bin", "pytorch_model.bin", "model.safetensors"):
                    fp_d = staging / rel_ddp
                    if _retry_resume_read(fp_d.is_file) and not _retry_resume_read(fp_d.is_symlink):
                        if verify_payloads:
                            if rel_ddp.endswith(".safetensors"):
                                _retry_resume_read(_verify_safetensors_header, fp_d)
                            else:
                                _verify_zip_pt_archive(fp_d, check_crc=True)
                        local_shas[rel_ddp] = _retry_resume_read(_file_sha256, fp_d)
        except BaseException as exc:
            post_save_err = f"post-save rank check failed: {type(exc).__name__}: {exc}"
    _sync_rank_error(post_save_err)
    gathered_shas: Dict[str, str] = {}
    verified_shards = {}
    if dist.is_initialized():
        ws_dist = dist.get_world_size()
        sha_list = [None] * ws_dist
        dist.all_gather_object(sha_list, (local_shas, local_verified))
        if accelerator.is_main_process:
            for shas, checks in sha_list:
                gathered_shas.update(shas)
                verified_shards.update(checks)
    else:
        gathered_shas.update(local_shas)
        verified_shards.update(local_verified)
    pub_err = None
    if accelerator.is_main_process:
        try:
            slot_file_paths = _retry_resume_read(
                lambda: sorted(
                    p for p in staging.rglob("*")
                    if p.is_file() and (not p.is_symlink()) and p.name != _RESUME_STAGING_MARKER
                )
            )
            meta["slot_files"] = [p.relative_to(staging).as_posix() for p in slot_file_paths]
            if not meta["slot_files"]:
                raise RuntimeError("Empty resume export")
            meta["slot_format_version"] = 3 if fast_slot else 2
            meta["slot_write_token"] = str(tag[0])
            meta["slot_file_sizes"] = {
                p.relative_to(staging).as_posix(): int(_retry_resume_read(p.stat).st_size) for p in slot_file_paths
            }
            file_shas: Dict[str, str] = {}
            small_shas: Dict[str, str] = {}
            for p in slot_file_paths:
                rel_s = p.relative_to(staging).as_posix()
                if fast_slot and rel_s != "latest" and not rel_s.endswith(".pkl"):
                    continue
                sha_v = gathered_shas.get(rel_s) or _retry_resume_read(_file_sha256, p)
                file_shas[rel_s] = sha_v
                if rel_s in ("latest", "custom_checkpoint_0.pkl") or (
                    "/" not in rel_s and rel_s.startswith("random_states_") and rel_s.endswith(".pkl")
                ):
                    small_shas[rel_s] = sha_v
            if fast_slot:
                _verify_scheduler_pkl(
                    staging / "custom_checkpoint_0.pkl",
                    expected_step=meta.get("successful_steps"),
                    require_lr_lambdas=meta.get("lr_scheduler_type") == "cosine_with_min_lr",
                )
                meta.pop("slot_file_sha256", None)
                small_shas = file_shas
            else:
                meta["slot_file_sha256"] = file_shas
            if small_shas:
                meta["slot_small_sha256"] = small_shas
            if no_deepspeed:
                meta.setdefault("no_deepspeed", True)
            _validate_resume_slot_files(
                staging,
                meta,
                expected_world_size=exp_ws,
                no_deepspeed=eff_no_ds,
                require_in_manifest=True,
                verify_payloads=verify_payloads,
                require_latest=((verify_payloads or fast_slot) and (not eff_no_ds) and exp_ws is not None),
                preverified_shas=file_shas,
            )
            tmp_meta = staging / f".resume_meta.{uuid.uuid4().hex[:8]}.tmp"
            try:
                tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                with job_fence():
                    os.replace(tmp_meta, staging / "resume_meta.json")
            finally:
                tmp_meta.unlink(missing_ok=True)
            if verify_payloads:
                publish_resume(
                    staging,
                    out_dir / "resume_state",
                    expected_world_size=exp_ws,
                    no_deepspeed=eff_no_ds,
                    verify_payloads=True,
                    verified_shards=verified_shards,
                )
            else:
                publish_resume(staging, out_dir / "resume_state")
        except LeaseLost as exc:
            held_lease = None if isinstance(exc, LeaseUnavailable) else False
            try:
                unpublished = staging.with_name(f".unpublished-resume-{tag[0]}")
                _retry_resume_io(os.replace, staging, unpublished)
            except OSError as exc:
                try:
                    print(f"[WARN] Unpublished checkpoint remains at {staging}: {exc}", file=sys.stderr, flush=True)
                except OSError:
                    pass
        except BaseException as exc:
            pub_err = f"save_resume publish failed: {type(exc).__name__}: {exc}"
    return _sync_main_publication(held_lease, pub_err)


def _save_with_digest(payload, path):
    final_hash = hashlib.sha256()
    stream = path.open("xb")
    try:
        with stream as output:
            class DigestWriter:
                def write(self, buf):
                    count = output.write(buf)
                    final_hash.update(buf)
                    return count

                def flush(self):
                    output.flush()

            torch.save(payload, DigestWriter())
    except BaseException:
        if path.name.endswith(".tmp"):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return final_hash.hexdigest()


def _publish_initial_head(path, model, expected, config_sha, *, local=None, action_config=None):
    import shutil
    from scripts.cluster import _lease_guard, job_fence, write_json

    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if action_config is not None:
        meta = dict(expected, action_config=action_config, publication_id=uuid.uuid4().hex)
    else:
        meta = dict(expected, config_sha256=config_sha, state_sha256=compute_module_state_sha256(model),
                    pt_state_sha256=_state_dict_sha256(state))
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")

    def publish():
        with job_fence():
            if path.exists():
                return
            try:
                os.link(tmp, path)
            except FileExistsError:
                return
            except OSError as exc:
                if exc.errno not in {errno.ENOSYS, errno.EOPNOTSUPP, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP), errno.EXDEV, errno.EPERM, errno.EMLINK, errno.EINVAL}:
                    raise
                with _lease_guard(path):
                    if path.exists():
                        return
                    os.replace(tmp, path)
                    write_json(path.with_suffix(".meta.json"), meta)
                return True
            write_json(path.with_suffix(".meta.json"), meta)
            return True

    candidate = None
    try:
        if local is not None:
            local.parent.mkdir(parents=True, exist_ok=True)
            candidate = local.with_name(tmp.name)
        torch.save({"__caf_init_meta__": meta, "state_dict": state}, candidate or tmp)
        if candidate is not None:
            _retry_resume_io(shutil.copyfile, candidate, tmp)
        if _retry_resume_io(publish) and candidate is not None:
            os.replace(candidate, local)
    finally:
        _retry_resume_io(tmp.unlink, missing_ok=True)
        if candidate is not None:
            candidate.unlink(missing_ok=True)


def _backbone_identity(model, audit, qwen_dir, resume_dir, fast):
    use_source = fast
    if resume_dir:
        manifest = Path(resume_dir) / "resume_meta.json"
        meta = json.loads(_retry_resume_read(manifest.read_bytes))
        use_source = "backbone_source_identity" in meta
        if use_source == ("shared_backbone_sha256" in meta):
            raise ValueError("Missing or ambiguous resume backbone identity")
    if not use_source:
        return {"shared_backbone_sha256": compute_module_state_sha256(model)}
    legacy_config = resume_dir and meta["backbone_source_identity"].get("schema") == 1
    config = Path(qwen_dir) / "config.json"
    return {"backbone_source_identity": {
        "schema": 1 if legacy_config else 2,
        "vlact_expected_sha256": audit["pretrained_checkpoint_expected_sha256"],
        "vlact_bytes": Path(audit["pretrained_checkpoint"]).stat().st_size,
        **({"qwen_config_sha256": _file_sha256(config)} if legacy_config else {"qwen_config_bytes": config.stat().st_size}),
        "loaded_vlm_keys": audit["loaded_vlm_keys"],
        "sliced_vocab_keys": audit["sliced_vocab_keys"],
        "tied_embeddings": audit["tied_embeddings"],
    }}


@contextmanager
def _shared_initial_head_input(path, primary):
    from caf_vla.ckpt_io import launch_checkpoint_pin

    with launch_checkpoint_pin():
        distributed = dist.is_initialized()
        if distributed and os.environ.get("LOCAL_WORLD_SIZE") != str(dist.get_world_size()):
            yield None
            return

        selected = [None, None]
        if primary:
            try:
                selected[0] = str(stage_ckpt_for_load(path))
            except Exception as exc:
                selected[1] = f"Action init staging failed: {type(exc).__name__}: {exc}"
        if distributed:
            dist.broadcast_object_list(selected, src=0)
        if selected[1] is not None:
            raise RuntimeError(selected[1])
        yield Path(selected[0])


def _load_initial_head(path, model, expected, config_sha, primary, *, local=None, shared_local=False, config_path=None, action_config=None):
    from scripts.cluster import job_fence, write_json

    raw = _retry_resume_read(lambda: torch.load(local or stage_ckpt_for_load(path), map_location="cpu", weights_only=True))
    if not isinstance(raw, dict) or "__caf_init_meta__" not in raw:
        raise ValueError("Refusing an unverified action initialization")
    if action_config is not None and "publication_id" in raw["__caf_init_meta__"]:
        meta = published_init_metadata(raw, action_config, expected["seed"])
    else:
        read_meta = init_payload_metadata if shared_local and local is not None else verify_init_payload
        meta = read_meta(raw, config_sha or _file_sha256(config_path), expected["seed"])
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"INIT PROVENANCE MISMATCH on '{key}' in {path}")
    model.load_state_dict(raw["state_dict"], strict=True)
    if primary and not path.with_suffix(".meta.json").exists():
        write_json(path.with_suffix(".meta.json"), meta, fence=job_fence)
    return meta


def main() -> None:
    launch_start = time.perf_counter()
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
    parser.add_argument("--resume_first_save_steps", type=int, default=None)
    parser.add_argument("--resume_from_state_dir", type=str, default=None)
    parser.add_argument("--prepared_resume_source", type=Path, default=None)
    parser.add_argument("--prepared_resume_local", type=Path, default=None)
    parser.add_argument("--prepared_resume_parent", type=int, default=None)
    parser.add_argument("--expect_no_resume", action="store_true")
    parser.add_argument(
        "--starvla_root", type=str, default=os.environ.get("STARVLA_ROOT", "third_party/starVLA")
    )
    args = parser.parse_args()
    prepared_resume = _prepared_resume_args(args)
    verify_resume = os.environ.get("CAF_VERIFY_RESUME_PAYLOADS", "0") == "1"
    direct_resume = (prepared_resume is None and os.environ.get("CAF_STAGE_RESUME", "0") != "1"
                     and os.environ.get("CAF_REQUIRE_NASTK", "0") != "1")
    first_resume_save_step = args.resume_save_every_steps if args.resume_first_save_steps is None else args.resume_first_save_steps
    if args.resume_save_every_steps <= 0 or first_resume_save_step <= 0:
        raise ValueError("Resume interval and first save step must be positive")
    if args.starvla_root not in sys.path:
        sys.path.insert(0, args.starvla_root)
    from accelerate import Accelerator, DataLoaderConfiguration, DeepSpeedPlugin
    from accelerate.utils import DistributedType, InitProcessGroupKwargs, set_seed
    from omegaconf import OmegaConf
    from transformers import get_scheduler
    from starVLA.model.framework.base_framework import build_framework
    from starVLA.model.framework.share_tools import apply_config_compat

    cfg = apply_config_compat(OmegaConf.load(args.config_yaml))
    action_config = OmegaConf.to_container(cfg.framework.action_model, resolve=True)
    if os.environ.get("CAF_BASE_VLM"):
        cfg.framework.qwenvl.base_vlm = os.environ["CAF_BASE_VLM"]
    cfg.framework.qwenvl.base_vlm = str(stage_ckpt_for_load(cfg.framework.qwenvl.base_vlm))
    inline_init = (args.init_action_head_ckpt and os.environ.get("CAF_FRESH_INPUTS") == "1"
                   and os.environ.get("CAF_LOCAL_FAST_TRAIN") == "1")
    source_vlm = os.environ.get("CAF_SOURCE_VLM")
    if inline_init or source_vlm:
        from copy import deepcopy
    if inline_init:
        init_cfg = deepcopy(cfg)
    if os.environ.get("CAF_VLACT_CKPT") and args.vlact_pretrained_ckpt is None:
        cfg.framework.vlact_pretrained_ckpt = os.environ["CAF_VLACT_CKPT"]
    if cfg.eval.get("allow_tf32", False) is not False or cfg.framework.qwenvl.attn_implementation != "sdpa":
        raise ValueError("Unsupported precision or attention configuration")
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
    if os.environ.get("RANK", "0") == "0":
        print(f"[PERF] phase=accelerator_init elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
    dl_cfg = DataLoaderConfiguration(dispatch_batches=False)
    ddp_timeout_s = max(5, int(float(os.environ.get("CAF_DDP_TIMEOUT_S", "1800"))))
    pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=ddp_timeout_s))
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
    discovery_payload = [None, None, False, False]
    if accelerator.is_main_process:
        print(f"[PERF] phase=discover_resume elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
        try:
            if _retry_resume_read((out_dir / "TRAINING_COMPLETE.json").exists):
                discovery_payload[2] = True
            else:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                if args.resume_from_state_dir is None:
                    with job_fence():
                        found_slot = discover_resume_state(
                            out_dir,
                            resume_save_every_steps=args.resume_save_every_steps,
                            resume_first_save_steps=args.resume_first_save_steps,
                            expected_world_size=world_size,
                            no_deepspeed=bool(args.no_deepspeed),
                            verify_payloads=False,
                        )
                        if args.expect_no_resume:
                            _require_no_resume(out_dir, found_slot)
                        if prepared_resume is not None and found_slot != prepared_resume[0]:
                            raise RuntimeError(f"Prepared resume source is no longer the active checkpoint in {out_dir}")
                        retire_interrupted_saves(out_dir, protected_slot=found_slot)
                    if found_slot is not None:
                        discovery_payload[0] = str(found_slot)
                    elif inline_init:
                        discovery_payload[3] = not _retry_resume_read(Path(args.init_action_head_ckpt).exists)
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
    if accelerator.is_main_process:
        print(f"[PERF] phase=build_model resume={int(bool(args.resume_from_state_dir))} elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
    qwen_groot = build_seeded_framework(init_cfg, args.seed) if discovery_payload[3] else build_framework(cfg)
    if accelerator.is_main_process:
        print(f"[PERF] phase=qwen_loaded elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
    enforce_strict_fp32_no_tf32()
    vlact_audit = None
    if vlact_ckpt:
        if os.environ.get("CAF_VERIFIED_BACKBONE"):
            from scripts.prepare_slow_backbone import prepared_audit
            vlact_audit = prepared_audit(cfg.framework.qwenvl.base_vlm, vlact_ckpt, vlact_sha, action_dim)
        else:
            vlact_audit = load_vlact_shared_backbone(
                qwen_groot=qwen_groot,
                ckpt_path=str(vlact_ckpt),
                expected_sha256=str(vlact_sha) if vlact_sha else None,
            )
        if accelerator.is_main_process:
            print(f"[PERF] phase=vlact_loaded elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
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
    local_fast = os.environ.get("CAF_LOCAL_FAST_TRAIN") == "1"
    if args.init_action_head_ckpt:
        config_path = Path(args.config_yaml)
        config_sha = None if inline_init else _file_sha256(config_path)
        init_head_p = Path(args.init_action_head_ckpt)
        init_error = None
        if accelerator.is_main_process:
            try:
                if not init_head_p.exists():
                    if args.resume_from_state_dir or (inline_init and not discovery_payload[3]):
                        raise FileNotFoundError(f"Missing shared initialization for resume: {init_head_p}")
                    _publish_initial_head(
                        init_head_p, qwen_groot.action_model, expected_init_meta, config_sha,
                        action_config=action_config if inline_init else None,
                    )
            except Exception as exc:
                init_error = f"Action init publication failed: {type(exc).__name__}: {exc}"
        _sync_rank_error(init_error)
        with _shared_initial_head_input(init_head_p, accelerator.is_main_process) as local_init:
            try:
                got_meta = _load_initial_head(
                    init_head_p, qwen_groot.action_model, expected_init_meta, config_sha, accelerator.is_main_process,
                    local=local_init, config_path=config_path,
                    shared_local=bool(
                        inline_init and not args.resume_from_state_dir and not accelerator.is_main_process
                        and local_init is not None and not is_nas_path(local_init)
                    ),
                    action_config=action_config if local_fast or args.resume_from_state_dir else None,
                )
            except Exception as exc:
                init_error = f"Action init load failed: {type(exc).__name__}: {exc}"
            _sync_rank_error(init_error)
        if accelerator.is_main_process:
            print(f"[PERF] phase=init_head_ready elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
    module_hashes = [None, None, None]
    if accelerator.is_main_process:
        try:
            module_hashes[0] = _backbone_identity(
                qwen_groot.qwen_vl_interface, vlact_audit, cfg.framework.qwenvl.base_vlm,
                args.resume_from_state_dir, fast=local_fast,
            )
            if args.init_action_head_ckpt and "publication_id" in got_meta:
                module_hashes[1] = {"action_head_init_id": got_meta["publication_id"]}
            elif inline_init and not args.resume_from_state_dir:
                module_hashes[1] = {"action_head_init_sha256": got_meta["state_sha256"]}
            else:
                module_hashes[1] = {"action_head_init_sha256": compute_module_state_sha256(qwen_groot.action_model)}
        except Exception as exc:
            module_hashes[2] = f"Model digest failed: {type(exc).__name__}: {exc}"
    if dist.is_initialized():
        dist.broadcast_object_list(module_hashes, src=0)
    backbone_identity, head_identity, digest_error = module_hashes
    if digest_error:
        raise RuntimeError(digest_error)
    if vlact_audit is not None:
        vlact_audit.update(**backbone_identity, **head_identity)
    if args.init_action_head_ckpt:
        observed = ({"action_head_init_id": got_meta["publication_id"]} if "publication_id" in got_meta
                    else {"action_head_init_sha256": got_meta["state_sha256"]})
        if observed != head_identity:
            raise RuntimeError("Action initialization identity mismatch")
    if accelerator.is_main_process:
        print(f"[PERF] phase=identity_ready elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
    set_seed(args.seed + 1009 * rank)
    vlm_root = qwen_groot.qwen_vl_interface.model
    if hasattr(vlm_root, "config"):
        vlm_root.config.use_cache = False
    checkpoint_mode = os.environ.get("CAF_GRAD_CKPT", "auto")
    cuda_memory_bytes = [torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())]
    grad_checkpointing = resolve_gradient_checkpointing(
        checkpoint_mode, bool(cfg.trainer.get("gradient_checkpointing", True)), cuda_memory_bytes,
        world_size=world_size, per_dev_bs=per_dev_bs,
    )
    if grad_checkpointing:
        vlm_root.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif bool(getattr(vlm_root, "is_gradient_checkpointing", False)):
        vlm_root.gradient_checkpointing_disable()
    cfg.trainer.gradient_checkpointing = grad_checkpointing
    if accelerator.is_main_process:
        print(f"[Stage-1] gradient_checkpointing={int(grad_checkpointing)} mode={checkpoint_mode} "
              f"world_size={world_size} per_device_batch_size={per_dev_bs}", flush=True)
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
    expected_base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    expected_group_names = [str(g.get("name", f"g{i}")) for i, g in enumerate(optimizer.param_groups)]
    expected_group_wds = [float(g.get("weight_decay", 0.0)) for g in optimizer.param_groups]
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
    if accelerator.is_main_process:
        print(f"[PERF] phase=accelerator_prepare elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
    model, optimizer = accelerator.prepare(model, optimizer)
    if accelerator.is_main_process:
        print(f"[PERF] phase=model_ready elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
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
        **head_identity,
        **backbone_identity,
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
    if args.expect_no_resume:
        unexpected_resume_error = None
        try:
            _require_no_resume(out_dir, args.resume_from_state_dir or _managed_resume_target(out_dir / "resume_state"))
        except BaseException as exc:
            unexpected_resume_error = f"{type(exc).__name__}: {exc}"
        _sync_rank_error(unexpected_resume_error)
    if args.resume_from_state_dir:
        import shutil
        from caf_vla.ckpt_io import _dir_size_bytes, _local_cache_root, pin_prepared_resume, prune_unpinned_cache, unpin_ckpt_for_pid

        accelerator.wait_for_everyone()
        res_src = Path(args.resume_from_state_dir)
        req_nastk = os.environ.get("CAF_REQUIRE_NASTK", "0").strip() == "1"
        use_direct_flag = [direct_resume]
        if accelerator.is_main_process and prepared_resume is None and not req_nastk and not direct_resume:
            try:
                if _retry_resume_read(res_src.exists):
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
        source_slot = None
        try:
            source_slot = _retry_resume_read(res_src.resolve, strict=True)
            if prepared_resume is not None:
                prepared_source, prepared_local, prepared_parent = prepared_resume
                _require_prepared_resume_source(out_dir, prepared_source)
                if source_slot != prepared_source:
                    raise RuntimeError(f"Resume source no longer matches the prepared checkpoint in {out_dir}")
                res_p = pin_prepared_resume(prepared_source, prepared_local, owner_pid=prepared_parent)
            else:
                res_p = source_slot if use_direct_resume else stage_ckpt_for_load(source_slot)
        except BaseException as exc:
            stage_err = f"staging resume_state failed: {type(exc).__name__}: {exc}"
        try:
            _sync_rank_error(stage_err)
            load_path, rmeta = _select_validated_resume(
                source_slot, res_p, resume_identity, world_size=world_size, rank=rank,
                no_deepspeed=bool(args.no_deepspeed), stop_at_step=stop_at_step,
                allow_direct_source=prepared_resume is None,
                verified_local=prepared_resume[1] if prepared_resume is not None else None,
                full_payloads=verify_resume or not direct_resume,
            )
            successful_steps = rmeta["successful_steps"]
            attempted_steps = rmeta["attempted_steps"]
            skipped_steps = rmeta["skipped_steps"]
            load_start = time.perf_counter()
            if accelerator.is_main_process:
                print(f"[PERF] phase=resume_load_start step={successful_steps}", flush=True)
            accelerator.load_state(str(load_path))
            postcheck_start = time.perf_counter()
            if accelerator.is_main_process:
                print(f"[PERF] phase=resume_load_done step={successful_steps} load_s={postcheck_start - load_start:.2f}", flush=True)
            post_err = None
            try:
                _verify_restored_training_state(
                    accelerator,
                    load_path,
                    rmeta,
                    model,
                    optimizer,
                    lr_scheduler,
                    expected_num_groups=len(param_groups),
                    rank=rank,
                    no_deepspeed=bool(args.no_deepspeed),
                    expected_base_lrs=expected_base_lrs,
                    expected_group_names=expected_group_names,
                    expected_group_wds=expected_group_wds,
                )
                post_resume_rng_snapshot = _snapshot_rng_state()
            except BaseException as exc:
                post_err = f"post-load verification failed: {type(exc).__name__}: {exc}"
            _sync_rank_error(post_err)
            if accelerator.is_main_process:
                print(f"[PERF] phase=resume_postcheck_done step={successful_steps} verify_s={time.perf_counter() - postcheck_start:.2f}", flush=True)
            accelerator.wait_for_everyone()
        finally:
            if (not use_direct_resume) and res_p is not None:
                try:
                    unpin_ckpt_for_pid(res_p)
                except OSError as unpin_exc:
                    print(f"[WARN] Non-fatal unpin_ckpt_for_pid error for {res_p}: {unpin_exc}", flush=True)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process and load_path != source_slot:
            try:
                prune_unpinned_cache()
            except OSError as prune_exc:
                print(f"[WARN] Non-fatal prune_unpinned_cache error: {prune_exc}", flush=True)
        accelerator.wait_for_everyone()
    raw_nw = os.environ.get("CAF_NUM_WORKERS", "").strip()
    num_workers = 0 if args.smoke else int(raw_nw or "8")
    if not 0 <= num_workers <= 8:
        raise ValueError("CAF_NUM_WORKERS must be between zero and eight")
    raw_pf = os.environ.get("CAF_PREFETCH_FACTOR", "").strip()
    prefetch_factor = int(raw_pf or "8") if num_workers > 0 else None
    if prefetch_factor is not None and prefetch_factor <= 0:
        raise ValueError("CAF_PREFETCH_FACTOR must be positive")
    if num_workers > 1 and dataset._enable_lowdim_cache:
        import multiprocessing

        if multiprocessing.get_start_method() == "fork":
            dataset.preload_worker_columns()
    cfg.datasets.vla_data.num_workers = num_workers
    cfg.datasets.vla_data.prefetch_factor = prefetch_factor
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
        prefetch_factor=prefetch_factor,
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
        saved_cfg = cfg
        if source_vlm:
            saved_cfg = deepcopy(cfg)
            saved_cfg.framework.qwenvl.base_vlm = source_vlm
            if args.vlact_pretrained_ckpt is None:
                saved_cfg.framework.vlact_pretrained_ckpt = os.environ["CAF_SOURCE_VLACT"]
                vlact_audit["pretrained_checkpoint"] = os.environ["CAF_SOURCE_VLACT"]
        OmegaConf.save(saved_cfg, tmp_cfg_p, resolve=True)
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
            **backbone_identity,
            **head_identity,
            "normalizer_sha256": dataset.normalizer_sha256,
            "fit_stats_file": fit_stats_file,
            "sampling_alpha": sampling_alpha,
            "augment_train": augment_train,
            "aug_p_crop": aug_p_crop,
            "aug_p_color": aug_p_color,
            "vision_train_mode": vision_train_mode,
            "gradient_checkpointing": grad_checkpointing,
            "num_workers": num_workers,
            "prefetch_factor": prefetch_factor,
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
            "slow_lowdim_cache": bool(dataset._enable_lowdim_cache),
        }
        if args.resume_first_save_steps is not None:
            run_manifest["resume_first_save_steps"] = args.resume_first_save_steps
        (out_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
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
    resume_published_step = start_succ_steps
    window_start = t_start
    window_step = start_succ_steps
    data_wait = 0.0
    save_time = 0.0
    last_log_s = 0.0
    first_batch = True
    if accelerator.is_main_process:
        print(f"[PERF] phase=loader step={successful_steps} elapsed_s={t_start - launch_start:.2f}", flush=True)
    running_loss = 0.0
    n_loss = 0
    _jsonl_pending: List[str] = []
    held_lease = True
    iter_start = time.perf_counter()
    data_iter = iter(loader)
    if accelerator.is_main_process:
        print(f"[PERF] phase=iterator_ready init_s={time.perf_counter() - iter_start:.2f}", flush=True)
    if post_resume_rng_snapshot is not None:
        _restore_rng_state(post_resume_rng_snapshot)

    from scripts.cluster import OptionalWandbRun

    wb = OptionalWandbRun(
        project="caf_stage1",
        name=f"{out_dir.parent.name}_{out_dir.name}",
        log_dir=out_dir,
        config={
            "target_type": args.target_type, "seed": int(args.seed), "max_steps": int(max_steps),
            "world_size": world_size, "per_device_batch_size": per_dev_bs, "grad_accum": grad_accum,
            "num_workers": num_workers, "prefetch_factor": prefetch_factor, "resume_step": start_succ_steps,
            "loader_ready_seconds": round(t_start - launch_start, 2),
        },
        enabled=bool(accelerator.is_main_process and (not args.smoke)),
    )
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
            fetch_start = time.perf_counter()
            batch = _next_batch()
            data_wait += time.perf_counter() - fetch_start
            if first_batch and accelerator.is_main_process:
                print(f"[PERF] phase=first_batch fetch_s={data_wait:.3f} elapsed_s={time.perf_counter() - launch_start:.2f}", flush=True)
            first_batch = False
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
                training_record = None
                if successful_steps % log_every == 0 or successful_steps == start_succ_steps + 1:
                    alloc_gb = (
                        float(torch.cuda.max_memory_allocated()) / 1024.0**3 if torch.cuda.is_available() else 0.0
                    )
                    res_gb = (
                        float(torch.cuda.max_memory_reserved()) / 1024.0**3 if torch.cuda.is_available() else 0.0
                    )
                    max_fetch = data_wait
                    if dist.is_initialized() and torch.cuda.is_available():
                        mem_t = torch.tensor([alloc_gb, res_gb, data_wait], device=accelerator.device, dtype=torch.float32)
                        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
                        alloc_gb, res_gb, max_fetch = mem_t.tolist()
                    if accelerator.is_main_process:
                        now = time.perf_counter()
                        if successful_steps == start_succ_steps + 1:
                            print(f"[PERF] phase=first_optimizer_step step={successful_steps} elapsed_s={now - launch_start:.2f}", flush=True)
                        elapsed = now - t_start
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
                            "window_sec_per_step": round((now - window_start) / (successful_steps - window_step), 4),
                            "window_steps": successful_steps - window_step,
                            "window_rank0_fetch_s": round(data_wait, 4),
                            "window_max_rank_fetch_s": round(max_fetch, 4),
                            "window_resume_save_s": round(save_time, 4),
                            "previous_log_s": round(last_log_s, 4),
                        }
                        window_start = now
                        window_step = successful_steps
                        training_record = rec
                    data_wait = save_time = 0.0
                    running_loss = 0.0
                    n_loss = 0
                if held_lease and _should_save_resume(
                    successful_steps, stop_at_step, max_steps, first_resume_save_step, args.resume_save_every_steps
                ):
                    save_start = time.perf_counter()
                    if accelerator.is_main_process:
                        print(f"[PERF] phase=resume_save_start step={successful_steps}", flush=True)
                    saved = save_resume(
                        accelerator,
                        out_dir,
                        {
                            **resume_identity,
                            "successful_steps": successful_steps,
                            "attempted_steps": attempted_steps,
                            "skipped_steps": skipped_steps,
                        },
                        no_deepspeed=bool(args.no_deepspeed),
                        verify_payloads=verify_resume,
                    )
                    held_lease = saved if successful_steps == stop_at_step else saved is not False
                    save_elapsed = time.perf_counter() - save_start
                    save_time += save_elapsed
                    if accelerator.is_main_process:
                        if saved:
                            resume_published_step = successful_steps
                            print(f"[PERF] phase=resume_save_done step={successful_steps} save_s={save_elapsed:.2f}", flush=True)
                        else:
                            print(f"[WARN] Stage-1 checkpoint not published at step {successful_steps}. Continuing training.",
                                  file=sys.stderr, flush=True)
                if training_record is not None:
                    training_record["resume_published_step"] = resume_published_step
                    log_start = time.perf_counter()
                    print(f"[Stage-1] {json.dumps(training_record)}", flush=True)
                    wb.log(training_record, step=successful_steps)
                    if held_lease and successful_steps < max_steps:
                        _append_jsonl_resilient(out_dir / "train_log.jsonl", training_record, _jsonl_pending)
                    last_log_s = time.perf_counter() - log_start
                if successful_steps == max_steps:
                    final_start = time.perf_counter()
                    if accelerator.is_main_process:
                        print(f"[PERF] phase=final_save_start step={successful_steps}", flush=True)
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
                        trained_vis_prefix_sha = None
                        if not local_fast:
                            trained_vis_prefix_sha = accelerator.unwrap_model(model).deepstack.compute_prefix_weights_sha256()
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
                            **backbone_identity,
                            **head_identity,
                            **({"trained_visual_prefix_sha256": trained_vis_prefix_sha} if trained_vis_prefix_sha else {}),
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
    finally:
        wb.finish()
    assert successful_steps == stop_at_step, f"Stage-1 exited early: {successful_steps} != {stop_at_step}!"
    completion_error = None
    published = False
    if accelerator.is_main_process and successful_steps == max_steps:
        try:
            final_digest = _save_with_digest({**base_meta, "model_state_dict": clean_sd}, tmp_ckpt)
            published = _finish_training_export(
                out_dir,
                tmp_ckpt,
                ckpt_path,
                {
                    **training_identity,
                    "final_ckpt_sha256": final_digest,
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
                held_lease,
            )
            if published:
                print(f"[PERF] phase=final_saved save_s={time.perf_counter() - final_start:.2f}", flush=True)
                if training_record is not None:
                    _append_jsonl_resilient(out_dir / "train_log.jsonl", training_record, _jsonl_pending)
        except Exception as exc:
            if not dist.is_initialized():
                raise
            completion_error = f"Training completion failed: {type(exc).__name__}: {exc}"
    if successful_steps == max_steps:
        if not _sync_main_publication(published, completion_error):
            raise RuntimeError("Stage-1 reached its final step after losing its publishing lease")
    elif not held_lease:
        raise RuntimeError("Stage-1 reached its stop step without publishing a resume checkpoint")
    elif dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
