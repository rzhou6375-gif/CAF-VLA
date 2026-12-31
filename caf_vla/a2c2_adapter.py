from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from enum import Enum
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from caf_vla.ckpt_io import save_result_checkpoint, prepared_fast_input, stage_ckpt_for_load
from caf_vla.local_features import _reserve_local_features
from caf_vla.data_pack import context_rows, resident_context, read_manifest, MIMICGEN_CLEAN_INSTRUCTIONS, load_rgb_frames, resolve_stats_path
from caf_vla.geometry import resolve_stats_bundle
from caf_vla.precision import enforce_strict_fp32_no_tf32, peak10_milestones
from caf_vla.spindle import raw_osc_action


IMAGENET_STATS = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
CHUNK_SIZE = 16
GRAD_CLIP_NORM = 10.0


class FeatureType(str, Enum):
    STATE = "STATE"
    ACTION = "ACTION"
    CONTEXT = "CONTEXT"


FEATURES = {"state_11d": FeatureType.STATE, "action": FeatureType.ACTION, "vlm_hidden": FeatureType.CONTEXT}
NORMALIZATION = {
    FeatureType.STATE: "MEAN_STD",
    FeatureType.ACTION: "MEAN_STD",
    FeatureType.CONTEXT: "IDENTITY",
}


@lru_cache(maxsize=8)
def _imagenet_stats(pid, device):
    return torch.tensor([IMAGENET_STATS["mean"], IMAGENET_STATS["std"]], device=device, dtype=torch.float32).unbind()


def imagenet_normalize(images):
    if images.dtype != torch.uint8 or images.shape[-1] != 3:
        raise ValueError("Expected raw uint8 RGB")
    pixels = images.float() / 255.0
    mean, std = _imagenet_stats(os.getpid(), pixels.device)
    return ((pixels - mean) / std).movedim(-1, -3)


def _training_offset(offset, device):
    if np.any((offset < 0) | (offset >= CHUNK_SIZE)):
        raise ValueError("Offset outside command chunk")
    return _to_device(offset, device)


def time_feature(h, *, _checked=False):
    if not _checked and torch.any((h < 0) | (h >= CHUNK_SIZE)):
        raise ValueError("Offset outside command chunk")
    phase = h.float() * (2 * math.pi / (CHUNK_SIZE - 1))
    return torch.stack((phase.sin(), phase.cos()), -1)


def context(c_text, c_vis):
    cat = torch.cat((c_text.float(), c_vis.float()), dim=-1)
    if cat.ndim != 2 or cat.shape[-1] != 5120 or NORMALIZATION[FEATURES["vlm_hidden"]] != "IDENTITY":
        raise ValueError("Expected unscaled 5120D context")
    return cat


def _preverified_resnet():
    return os.environ.get("CAF_LOCAL_FAST_TRAIN") == "1" and (
        os.environ.get("CAF_FRESH_INPUTS") == "1"
        or os.environ.get("CAF_RESUME_PREBUILT") == "1"
    )


def frozen_encoder(device):
    from torchvision.models import ResNet18_Weights, resnet18
    from torchvision.models._utils import IntermediateLayerGetter
    from torchvision.ops.misc import FrozenBatchNorm2d

    weight = ResNet18_Weights.IMAGENET1K_V1
    asset = Path("DATA") / Path(weight.url).name
    local = stage_ckpt_for_load(os.environ.get("CAF_RESNET18_CKPT") or asset)
    source = local
    if not _preverified_resnet():
        data = local.read_bytes()
        if not hashlib.sha256(data).hexdigest().startswith("f37072fd"):
            raise ValueError("Expected ResNet18 IMAGENET1K_V1")
        source = io.BytesIO(data)
    state = torch.load(source, map_location="cpu", weights_only=True)
    backbone = resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
    backbone.load_state_dict(state)
    encoder = IntermediateLayerGetter(backbone, return_layers={"layer4": "features"})
    return encoder.requires_grad_(False).eval().to(device=device, dtype=torch.float32)


@torch.no_grad()
def layer4(encoder, rgb):
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise RuntimeError("Expected frozen eval encoder")
    with torch.autocast(rgb.device.type, enabled=False):
        b, views = rgb.shape[:2]
        feats = encoder(imagenet_normalize(rgb.flatten(0, 1)))["features"]
        if feats.dtype != torch.float32:
            raise ValueError("layer4 must stay FP32")
        return feats.reshape(b, views, *feats.shape[1:])


def _allocate_feature_maps(shape, device):
    if torch.device(device).type != "cuda":
        return None
    size = math.prod(shape) * 4
    if size > 40 * (1 << 30) or torch.cuda.mem_get_info(device)[0] < size + 16 * (1 << 30):
        return None
    try:
        return torch.empty(shape, device=device, dtype=torch.float32)
    except torch.cuda.OutOfMemoryError:
        return None


def _resident_feature_maps(encoder, rgb, device, batch_size):
    cache = _allocate_feature_maps((*rgb.shape[:2], 512, 8, 8), device)
    if cache is not None:
        try:
            _fill_feature_maps(encoder, rgb, device, batch_size, cache, "hbm")
        except torch.cuda.OutOfMemoryError:
            print("[PERF] phase=a2c2_maps resident=0 reason=cuda_oom", flush=True)
        else:
            return cache
    return None


def build_feature_cache(encoder, rgb, path, device, batch_size=32, *, resident=False):
    if resident:
        cache = _resident_feature_maps(encoder, rgb, device, batch_size)
        if cache is not None:
            return cache
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.npy")
    try:
        cache = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=(*rgb.shape[:2], 512, 8, 8))
        try:
            _fill_feature_maps(encoder, rgb, device, batch_size, cache, "shared")
        finally:
            cache._mmap.close()
        tmp.replace(path)
        return np.load(path, mmap_mode="r", allow_pickle=False)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def _training_feature_maps(encoder, rgb, path, device, batch_size=32):
    resident = _resident_feature_maps(encoder, rgb, device, batch_size)
    if resident is not None:
        yield resident
        return
    shape = (*rgb.shape[:2], 512, 8, 8)
    backing = _reserve_local_features(math.prod(shape) * 4)
    if backing is not None:
        with backing:
            try:
                local = np.memmap(backing, dtype="float32", mode="r+", shape=shape)
            except OSError:
                local = None
            if local is not None:
                try:
                    _fill_feature_maps(encoder, rgb, device, batch_size, local, "local")
                    yield local
                finally:
                    local._mmap.close()
                return
    shared = build_feature_cache(encoder, rgb, path, device, batch_size)
    try:
        yield shared
    finally:
        shared._mmap.close()


def _rgb_slots(rgb, batch_size, device):
    if torch.device(device).type != "cuda" or not len(rgb):
        return []
    shape = (min(batch_size, len(rgb)), *rgb.shape[1:])
    try:
        return [torch.empty(shape, dtype=torch.uint8, device="cpu", pin_memory=True)
                for _ in range(min(2, math.ceil(len(rgb) / batch_size)))]
    except (MemoryError, RuntimeError):
        return []


def _rgb_batches(rgb, batch_size, device="cpu"):
    slots = _rgb_slots(rgb, batch_size, device)
    ready = [None] * len(slots)

    def read(start, slot, event):
        frames = rgb[start : start + batch_size]
        if slot is None:
            return torch.from_numpy(np.array(frames, copy=True, order="C"))
        if event is not None:
            event.synchronize()
        batch = slot[:len(frames)]
        np.copyto(batch.numpy(), frames, casting="no")
        return batch

    def submit(start):
        if not slots:
            return pool.submit(read, start, None, None)
        index = (start // batch_size) % len(slots)
        return pool.submit(read, start, slots[index], ready[index])

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = submit(0)
        for start in range(0, len(rgb), batch_size):
            host = future.result()
            if start + batch_size < len(rgb):
                future = submit(start + batch_size)
            pixels = host.to(device=device, non_blocking=True)
            if slots and start + 2 * batch_size < len(rgb):
                ready[(start // batch_size) % len(slots)] = torch.cuda.current_stream(device).record_event()
            yield start, pixels


def _fill_feature_maps(encoder, rgb, device, batch_size, cache, storage):
    on_device = torch.is_tensor(cache)
    started = time.perf_counter()
    with closing(_rgb_batches(rgb, batch_size, device)) as batches:
        for start, pixels in batches:
            features = layer4(encoder, pixels)
            cache[start : start + len(pixels)] = features if on_device else features.cpu().numpy()
    if not on_device:
        cache.flush()
    if not _preverified_resnet():
        for i in {0, len(rgb) // 2, len(rgb) - 1}:
            online = layer4(encoder, torch.tensor(rgb[i : i + 1], device=device))
            actual = cache[i : i + 1].cpu() if on_device else torch.tensor(cache[i : i + 1])
            torch.testing.assert_close(online.cpu(), actual, atol=1e-4, rtol=1e-4)
    print(f"[PERF] phase=a2c2_maps resident={int(on_device)} storage={storage} bytes={math.prod(cache.shape) * 4} "
          f"elapsed_s={time.perf_counter() - started:.2f}", flush=True)


def _to_device(array, device):
    return torch.from_numpy(array).to(device=device, non_blocking=True)


def _sample_rows(batches, rng, rollout_count):
    for anchor, offset, current in batches:
        k = rng.integers(rollout_count, size=len(anchor))
        yield anchor, offset, current, k


def _training_batches(batches, rng, rollout_count, steps, maps, *, device=None, prefetch_depth=1, preview=None):
    samples = _sample_rows(batches, rng, rollout_count)
    if maps is None or torch.is_tensor(maps):
        for _ in range(steps):
            yield (*next(samples), None)
        return
    if not 1 <= prefetch_depth <= 4:
        raise ValueError("A2C2 prefetch depth must be between 1 and 4")
    pin = device is not None and torch.device(device).type == "cuda"
    staging = _sample_rows(*preview, rollout_count) if preview is not None else samples

    def read(rows):
        if not pin:
            return maps[rows]
        if maps.dtype != np.float32:
            return torch.from_numpy(maps[rows]).pin_memory()
        batch = torch.empty((len(rows), *maps.shape[1:]), dtype=torch.float32, pin_memory=True)
        out = batch.numpy()
        for i, row in enumerate(rows):
            out[i] = maps[row]
        return batch

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = deque()
        submitted = 0
        try:
            for _ in range(steps):
                while submitted < steps and len(pending) < prefetch_depth:
                    row = next(staging)
                    pending.append((row, pool.submit(read, row[2])))
                    submitted += 1
                row, future = pending.popleft()
                host_maps = future.result()
                if submitted < steps:
                    upcoming = next(staging)
                    pending.append((upcoming, pool.submit(read, upcoming[2])))
                    submitted += 1
                if preview is not None:
                    row = next(samples)
                yield (*row, host_maps)
        finally:
            for _, future in pending:
                future.cancel()


def positions(n, width):
    angles = torch.arange(n).float()[:, None] * torch.exp(
        torch.arange(0, width, 2).float() * (-math.log(10000) / width)
    )
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


def task_scalar(name):
    return int.from_bytes(hashlib.sha1(name.encode()).digest()[:4], "little") / 0xFFFFFFFF


class ResidualTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_proj = nn.Conv2d(512, 512, 1)
        self.state_proj = nn.Linear(11, 512)
        self.action_proj = nn.Linear(7, 512)
        self.time_proj = nn.Linear(2, 512)
        self.vlm_hidden_proj = nn.Linear(5120, 512)
        self.task_proj = nn.Linear(1, 512)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 512))
        block = nn.TransformerEncoderLayer(512, 8, 2048, dropout=0.1, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(block, 6)
        self.out_norm = nn.LayerNorm(512)
        self.residual_head = nn.Sequential(
            nn.Linear(512 + 7 + 2 + 11, 1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 7),
        )
        xy = positions(8, 256)
        spatial = torch.cat((xy.repeat_interleave(8, dim=0), xy.repeat(8, 1)), dim=-1)
        self.register_buffer("xy", spatial, persistent=False)
        self.register_buffer("pos", positions(5 + CHUNK_SIZE, 512), persistent=False)

    def forward(self, maps, state, chunk, hidden, h, task, *, _checked=False):
        if chunk.shape[1:] != (CHUNK_SIZE, 7) or maps.shape[2:] != (512, 8, 8):
            raise ValueError("Invalid layer4 map or action chunk")
        assert self.vlm_hidden_proj is not None
        b, v = maps.shape[:2]
        phase = time_feature(h, _checked=_checked)
        tokens = [self.cls_token.expand(b, -1, -1)]
        for proj, feature in (
            (self.time_proj, phase),
            (self.state_proj, state),
            (self.vlm_hidden_proj, hidden),
            (self.task_proj, task),
        ):
            tokens.append(proj(feature).unsqueeze(1))
        tokens.append(self.action_proj(chunk))
        seq = torch.cat(tokens, dim=1) + self.pos
        image = self.image_proj(maps.flatten(0, 1)).flatten(2).transpose(1, 2) + self.xy
        seq = torch.cat((seq, image.reshape(b, v * 64, 512)), dim=1)
        cls = self.out_norm(self.encoder(seq)[:, 0])
        base = chunk[torch.arange(b, device=h.device), h]
        return self.residual_head(torch.cat((cls, base, phase, state), dim=-1))


class A2C2Adapter(nn.Module):
    def __init__(self, state_mean, state_std, action_mean, action_std):
        super().__init__()
        self.model = ResidualTransformer()
        assert self.model.vlm_hidden_proj is not None
        for name, v in (
            ("state_mean", state_mean),
            ("state_std", state_std),
            ("action_mean", action_mean),
            ("action_std", action_std),
        ):
            tensor = torch.as_tensor(v, dtype=torch.float32)
            if (
                tensor.shape != ((11,) if name.startswith("state") else (7,))
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError("Invalid normalization statistics")
            self.register_buffer(name, tensor)

    def normalize_action(self, raw):
        return (raw - self.action_mean) / (self.action_std + 1e-8)

    def denormalize_action(self, value):
        return value * (self.action_std + 1e-8) + self.action_mean

    def forward(self, maps, state, raw, hidden, h, task, target=None, mask=None, *, _checked=False):
        with torch.autocast(state.device.type, enabled=False):
            x = (state - self.state_mean) / (self.state_std + 1e-8)
            chunk = self.normalize_action(raw)
            base = chunk[torch.arange(len(h), device=h.device), h]
            residual = self.model(maps, x, chunk, hidden, h, task, _checked=_checked)
            if target is not None:
                err = (residual - (self.normalize_action(target) - base)).square().mean(dim=-1)
                if mask is not None:
                    w = mask.float()
                    return (err * w).sum() / w.sum().clamp(min=1.0)
                return err.mean()
            return self.denormalize_action(base + residual)

    @torch.inference_mode()
    def issue(self, encoder, rgb, state, plan, normalizer, c_text, c_vis, h, language):
        device = self.action_mean.device
        maps = layer4(encoder, torch.tensor(np.stack(rgb)[None], device=device))
        raw = torch.tensor(raw_osc_action(plan, normalizer)[None, :, :7], device=device)
        u = self(
            maps,
            torch.tensor(state[None], device=device),
            raw,
            context(c_text, c_vis),
            torch.tensor([h], device=device),
            torch.tensor([[task_scalar(language)]], device=device),
        )
        return u[0].clamp(-1, 1).cpu().numpy()

    @classmethod
    def load(cls, path, manifest_sha, slow_sha, device, *, num_inference_timesteps,
             forbid_smoke=True, require_final=True):
        source = path if isinstance(path, io.BytesIO) else stage_ckpt_for_load(path)
        record = torch.load(source, map_location="cpu", weights_only=True)
        if record.get("smoke_run") is not (not forbid_smoke):
            raise PermissionError("A2C2 smoke identity mismatch")
        if require_final and (
            record.get("final") is not True
            or record.get("seed") != 42
            or record.get("global_step") is None
            or record.get("total_steps") is None
            or record.get("global_step") != record.get("total_steps")
        ):
            raise PermissionError("Blind evaluation requires final A2C2 weights")
        if (
            record.get("allow_tf32") is not False
            or record.get("num_inference_timesteps") != 4
            or record["num_inference_timesteps"] != num_inference_timesteps
        ):
            raise ValueError("A2C2 precision or Euler step mismatch")
        if record["manifest_sha256"] != manifest_sha or record["slow_ckpt_sha256"] != slow_sha:
            raise ValueError("A2C2 checkpoint provenance mismatch")
        state = record["model"]
        model = cls(*(state[k] for k in ("state_mean", "state_std", "action_mean", "action_std")))
        model.load_state_dict(state)
        return model.to(device).eval()


def anchor_batches(episode_lengths, rng, batch_size=64):
    lengths = np.asarray(episode_lengths, dtype=np.int64) - 1
    if lengths.ndim != 1 or not len(lengths) or (lengths < 1).any() or batch_size < 1:
        raise ValueError("Invalid transition counts or batch size")
    ends = np.cumsum(lengths)
    while True:
        order = rng.permutation(ends[-1])
        for start in range(0, len(order), batch_size):
            anchor = order[start : start + batch_size]
            stop = ends[np.searchsorted(ends, anchor, side="right")]
            offset = rng.integers(np.minimum(CHUNK_SIZE, stop - anchor))
            yield anchor, offset, anchor + offset


def optimizer_step(model, optimizer, loss, grad_clip_norm=GRAD_CLIP_NORM):
    try:
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=False)
        loss_val, norm_val = torch.stack([loss.detach(), norm]).tolist()
        if not math.isfinite(loss_val):
            raise FloatingPointError("Non-finite A2C2 loss")
        if not math.isfinite(norm_val):
            raise RuntimeError("A2C2 gradient norm is non-finite")
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        raise
    optimizer.step()
    return loss_val


def prepare_data(pack, anchor, *, smoke=False):
    manifest = read_manifest(pack)
    sha = manifest["manifest_sha256"]
    is_12d = int(manifest.get("action_dim", 7)) == 12
    if is_12d:
        stats_p = pack / "fit_stats_singletask.json"
        if not stats_p.is_file():
            stats_p = pack / "fit_stats.json"
        if not stats_p.is_file():
            raise FileNotFoundError(f"12D A2C2 requires fit_stats json under {pack}")
        st_doc = json.loads(stats_p.read_text(encoding="utf-8"))
        b1_diag = st_doc.get("b1_diagnostics") or {}
        req_robs = set(manifest.get("robot_names") or ())
        if (
            int(st_doc.get("schema_version", 0)) < 63
            or (not b1_diag)
            or (not req_robs.issubset(set(b1_diag.keys())))
            or (not all(isinstance(d, dict) and d.get("b1_arm_active_only") is True for d in b1_diag.values()))
        ):
            raise ValueError("12D A2C2 requires schema_version>=63 with b1_arm_active_only=True")
    states, actions, task, arm_flags = [], [], [], []
    with h5py.File(prepared_fast_input(pack / "fit_256.hdf5"), "r") as f:
        for i, key in enumerate(manifest["fit_episode_keys"]):
            n = manifest["fit_episode_lengths"][i] - 1
            ep = f["episodes"][key]
            states.append(ep["state_11d"][:n])
            actions.append(ep["actions_cmd_7d"][:n, :7])
            if is_12d:
                if "base_action" not in ep:
                    raise ValueError(f"12D A2C2 episode {key} missing required base_action dataset")
                ba = ep["base_action"][:n]
                if ba.shape != (n, 5) or (not np.isfinite(ba).all()):
                    raise ValueError(f"12D A2C2 episode {key} has invalid base_action shape/values: {ba.shape}")
                arm_flags.append((ba[:, 4] <= 0.0).astype(np.float32))
            else:
                arm_flags.append(np.ones((n,), dtype=np.float32))
            langs = manifest.get("fit_episode_langs")
            language = langs[i] if langs else MIMICGEN_CLEAN_INSTRUCTIONS[manifest["fit_episode_tasks"][i]]
            task.append(np.full((n, 1), task_scalar(language), np.float32))
    x, y, tasks, arm_active = [np.concatenate(a) for a in (states, actions, task, arm_flags)]
    x, y = x.astype(np.float32), y.astype(np.float32)
    with h5py.File(prepared_fast_input(anchor), "r") as f:
        attrs = f.attrs
        for k, expected in dict(
            complete=True,
            seed=42,
            checkpoint_format="raw_bf16",
            ema_applied=False,
            allow_tf32=False,
            target_type="cmd",
            use_csdw_weights=False,
            smoke_run=smoke,
            manifest_sha256=sha,
            num_inference_timesteps=4,
            action_param_dtype="torch.bfloat16",
        ).items():
            if attrs.get(k) != expected or (k == "smoke_run" and not isinstance(attrs[k], (bool, np.bool_))):
                raise ValueError(f"Invalid command anchor cache {k}")
        slow_sha = str(attrs["slow_ckpt_sha256"])
        stats = json.loads(resolve_stats_path(pack, str(attrs["fit_stats_file"])).read_text())
        sb = resolve_stats_bundle(stats, expected_manifest_sha256=sha)
        if len(slow_sha) != 64 or attrs["normalizer_sha256"] != sb["normalizer_sha256"]:
            raise ValueError("Command cache provenance mismatch")
        chunks = raw_osc_action(f["pred_norm_chunks"][:, :, :, :7], sb["u_norm"])
        hidden = context(torch.from_numpy(f["c_text"][:]), torch.from_numpy(f["c_vis"][:]))
    if len(x) != len(chunks) or len(x) != len(hidden) or chunks.shape[2:] != (16, 7):
        raise ValueError("Unaligned training caches")
    return x, y, tasks, chunks, hidden, manifest, slow_sha, arm_active


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack_dir", type=Path, required=True)
    parser.add_argument("--anchor_cache_h5", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--save_peak10_milestones", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    enforce_strict_fp32_no_tf32()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    loading_start = time.perf_counter()
    x, y, tasks, plans, hidden, manifest, slow_sha, arm_active = prepare_data(
        args.pack_dir, args.anchor_cache_h5, smoke=args.smoke
    )
    batches = anchor_batches(manifest["fit_episode_lengths"], rng, batch_size=4 if args.smoke else 64)
    rgb, _ = load_rgb_frames(args.pack_dir, manifest, fit_only=True)
    steps = (
        args.steps if args.steps is not None else int(np.clip(math.ceil(240 * len(x) / 64), 40000, 200000))
    )
    if args.smoke:
        steps = 2
    milestones = peak10_milestones(steps) if (args.save_peak10_milestones and not args.smoke) else (steps,)
    prefetch_depth = int(os.environ.get("CAF_A2C2_PREFETCH_DEPTH", "4" if device.type == "cuda" else "1"))
    if not 1 <= prefetch_depth <= 4:
        raise ValueError("A2C2 prefetch depth must be between 1 and 4")
    print(f"[PERF] phase=a2c2_inputs elapsed_s={time.perf_counter() - loading_start:.2f}", flush=True)
    encoder = frozen_encoder(device)
    with ExitStack() as resources:
        maps = None if args.smoke else resources.enter_context(
            _training_feature_maps(encoder, rgb, out / "layer4.npy", device)
        )
        arm_bool = arm_active > 0.5
        if not np.any(arm_bool):
            raise ValueError("No arm-active transitions for A2C2 statistics")
        model = A2C2Adapter(x[arm_bool].mean(0), x[arm_bool].std(0), y[arm_bool].mean(0), y[arm_bool].std(0)).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-5, weight_decay=1e-5, fused=bool(device.type == "cuda")
        )
        from scripts.cluster import OptionalWandbRun
        import re as _re_sl

        _clean_out = _re_sl.sub(r"^\.[0-9a-f]{16,}\.", "", out.name)
        wb = OptionalWandbRun(
            project="caf_a2c2",
            name=f"{Path(args.pack_dir).name}_{_clean_out}",
            log_dir=out,
            config={"steps": steps, "lr": 1e-5},
            enabled=not args.smoke,
        )
        log_every = 1 if args.smoke else 500
        running_loss = 0.0
        n_log = 0
        fetch_s = 0.0
        ctx_tables = resident_context(device, hidden) if not args.smoke else None
        preview = None
        if maps is not None and not torch.is_tensor(maps):
            preview_rng = copy.deepcopy(rng)
            preview = (anchor_batches(manifest["fit_episode_lengths"], preview_rng, batch_size=64), preview_rng)
        samples = _training_batches(
            batches, rng, plans.shape[1], steps, maps,
            device=device, prefetch_depth=prefetch_depth, preview=preview,
        )
        window_start = time.perf_counter()
        try:
            for step in range(1, steps + 1):
                before_fetch = time.perf_counter()
                anchor, offset, current, k, host_maps = next(samples)
                if args.smoke:
                    features = layer4(encoder, torch.as_tensor(rgb[current], device=device))
                elif host_maps is None:
                    features = maps.index_select(0, _to_device(current, device))
                elif torch.is_tensor(host_maps):
                    features = host_maps.to(device=device, non_blocking=True)
                else:
                    features = _to_device(host_maps, device)
                fetch_s += time.perf_counter() - before_fetch
                optimizer.zero_grad(set_to_none=True)
                loss = model(
                    features,
                    _to_device(x[current], device),
                    _to_device(plans[anchor, k], device),
                    (context_rows(ctx_tables, torch.from_numpy(anchor))[0] if ctx_tables is not None
                     else hidden[anchor].to(device, non_blocking=True)),
                    _training_offset(offset, device),
                    _to_device(tasks[anchor], device),
                    target=_to_device(y[current], device),
                    mask=_to_device(arm_active[current], device),
                    _checked=True,
                )
                running_loss += optimizer_step(model, optimizer, loss)
                if step == 1:
                    print(f"[PERF] phase=a2c2_step1 elapsed_s={time.perf_counter() - loading_start:.2f}", flush=True)
                n_log += 1
                if step % log_every == 0 or step == steps:
                    now = time.perf_counter()
                    rec = {"step": step, "loss": round(running_loss / max(n_log, 1), 6),
                           "window_map_fetch_s": round(fetch_s, 4), "window_s": round(now - window_start, 4)}
                    window_start, fetch_s = now, 0.0
                    with open(out / "a2c2_train_log.jsonl", "a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec) + "\n")
                    wb.log(rec, step=step)
                    running_loss = 0.0
                    n_log = 0
                if step in milestones:
                    j = milestones.index(step)
                    save_result_checkpoint(
                        dict(
                            model=model.state_dict(),
                            seed=42,
                            final=step == steps,
                            global_step=step,
                            total_steps=steps,
                            manifest_sha256=manifest["manifest_sha256"],
                            num_inference_timesteps=4,
                            allow_tf32=False,
                            grad_clip_norm=GRAD_CLIP_NORM,
                            smoke_run=args.smoke,
                            slow_ckpt_sha256=slow_sha,
                        ),
                        out / ("final.pt" if step == steps else f"peak_{j}.pt"),
                    )
        finally:
            samples.close()
            wb.finish()


if __name__ == "__main__":
    main()
