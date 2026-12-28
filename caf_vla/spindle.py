from __future__ import annotations

import argparse
import gc
import json
import os
import uuid
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from caf_vla.ckpt_io import stage_ckpt_for_load
from caf_vla.geometry import so3_log_torch
from caf_vla.precision import enforce_strict_fp32_no_tf32


K = 10


def rotation_matrix(x):
    a, b = x[..., 3:6], x[..., 6:9]
    an, bn = (v.norm(dim=-1, keepdim=True) for v in (a, b))
    eps = 1e-6
    if (
        not torch.isfinite(x).all()
        or not torch.isfinite(an).all()
        or not torch.isfinite(bn).all()
        or (an <= eps).any()
        or (bn <= eps).any()
    ):
        raise ValueError("Degenerate rotation columns")
    a = a / an
    v = b - (a * b).sum(-1, keepdim=True) * a
    vn = v.norm(dim=-1, keepdim=True)
    if (vn <= eps * bn).any() or not torch.isfinite(vn).all():
        raise ValueError("Collinear rotation columns")
    c = F.normalize(torch.linalg.cross(a, v / vn), dim=-1)
    b = torch.linalg.cross(c, a)
    return torch.stack((a, b, c), dim=-1)


def project_state(x):
    r = rotation_matrix(x)
    return torch.cat((x[..., :3], r[..., 0], r[..., 1], x[..., 9:]), dim=-1)


def displacement(x, y):
    r = rotation_matrix(y) @ rotation_matrix(x).transpose(-1, -2)
    return torch.cat((y[..., :3] - x[..., :3], so3_log_torch(r), y[..., 9:] - x[..., 9:]), dim=-1)


def check_gains(g):
    if g.shape != (8,) or not torch.isfinite(g).all() or torch.any(g[:6].abs() < 1e-4):
        raise ValueError("Unidentifiable diagonal gains")
    return g


def fit_gains(x, u, y):
    x, u, y = (torch.as_tensor(v, dtype=torch.float32) for v in (x, u, y))
    if x.ndim != 2 or x.shape != y.shape or x.shape[1] != 11 or u.shape != (len(x), 7):
        raise ValueError("Expected paired 11D states and issued 7D commands")
    design = torch.cat((u, u[:, -1:]), dim=-1)
    return check_gains((design * displacement(x, y)).sum(0) / design.square().sum(0))


def analytic_next(x, u, gains):
    dp = u[..., :3] * gains[:3]
    w = u[..., 3:6] * gains[3:6]
    a, b, c = w.unbind(-1)
    z = torch.zeros_like(a)
    skew = torch.stack((z, -c, b, c, z, -a, -b, a, z), dim=-1).reshape(*w.shape[:-1], 3, 3)
    theta = w.norm(dim=-1)[..., None, None]
    sinc = torch.sinc(theta / torch.pi)
    cosc = 0.5 * torch.sinc(theta / (2 * torch.pi)).square()
    r = (torch.eye(3, device=x.device) + sinc * skew + cosc * (skew @ skew)) @ rotation_matrix(x)
    return torch.cat((x[..., :3] + dp, r[..., 0], r[..., 1], x[..., 9:] + u[..., 6:7] * gains[6:]), dim=-1)


def raw_osc_action(plan, normalizer):
    out = np.asarray(plan, dtype=np.float32).copy()
    if out.shape[-1] not in (7, 12):
        raise ValueError("Expected 7D or 12D action")
    out[..., :6] = normalizer.unnormalize(out[..., :6])
    return out


class ResidualMLP(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(180, 384), nn.GELU(), nn.Linear(384, 288), nn.GELU(), nn.Linear(288, 11))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


class Spindle(nn.Module):
    def __init__(self, gains, mean, std):
        super().__init__()
        self.register_buffer("gains", check_gains(torch.as_tensor(gains, dtype=torch.float32)))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        if (
            self.mean.shape != (18,)
            or self.std.shape != (18,)
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.std).all()
            or torch.any(self.std <= 0)
        ):
            raise ValueError("Invalid calibration statistics")
        self.mlp = ResidualMLP()
        self.history = deque(maxlen=K)
        self.reset()

    def reset(self):
        self.history.clear()
        self.replan()

    def replan(self):
        self.pending = None

    def forward(self, history):
        last = history[..., -1, :]
        forecast = analytic_next(last[..., :11], last[..., 11:], self.gains)
        residual = self.mlp(((history - self.mean) / self.std).flatten(-2))
        return project_state(forecast + self.std[:11] * residual)

    @torch.inference_mode()
    def issue(self, state, command, *, replan=False):
        if replan:
            self.replan()
        x = torch.as_tensor(state, dtype=torch.float32, device=self.gains.device)
        u = torch.as_tensor(command, dtype=torch.float32, device=self.gains.device).clone()
        if x.shape != (11,) or u.shape not in ((7,), (12,)):
            raise ValueError("Invalid observation or command shape")
        if u.shape == (12,) and float(u[11]) > 0.0:
            self.reset()
            if not torch.isfinite(u).all():
                raise FloatingPointError("Non-finite base command")
            u[:6].clamp_(-1, 1)
            return u.cpu().numpy()
        if self.pending is not None:
            u[:6] += displacement(x, self.pending)[:6] / self.gains[:6]
        u[:6].clamp_(-1, 1)
        if not torch.isfinite(u).all():
            raise FloatingPointError("Non-finite corrected command")
        self.history.append(torch.cat((x, u[:7])))
        self.pending = self(torch.stack(tuple(self.history))) if len(self.history) == K else None
        return u.cpu().numpy()

    @classmethod
    def load(cls, path, robot, slow_sha, device, *, forbid_smoke=True, expected_mode=None):
        payload = torch.load(stage_ckpt_for_load(path), map_location="cpu", weights_only=True)
        if payload.get("smoke_run") is not (not forbid_smoke):
            raise PermissionError("Smoke identity mismatch for SPINDLE calibration")
        if payload["robot"] != robot or slow_sha not in payload["slow_hashes"] or not payload["final"]:
            raise ValueError("SPINDLE calibration does not match robot or frozen command policy")
        if robot == "PandaOmron" and payload.get("calibration_split") != "A":
            raise ValueError("SPINDLE RoboCasa calibration must use split A")
        calib_mode = str(payload.get("calibration_mode", "online_split_a"))
        if calib_mode not in ("online_split_a", "offline_pack"):
            raise ValueError(f"Unknown SPINDLE calibration_mode: {calib_mode}")
        if expected_mode is not None and calib_mode != str(expected_mode):
            raise ValueError(f"SPINDLE calibration_mode mismatch: got {calib_mode}, expected {expected_mode}")
        weights = payload["model"]
        model = cls(weights["gains"], weights["mean"], weights["std"])
        model.load_state_dict(weights)
        return model.to(device).eval()


def _split_calibration_segments(episodes):
    segments = []
    for rows in episodes:
        if isinstance(rows, np.ndarray) or torch.is_tensor(rows):
            t = torch.as_tensor(rows, dtype=torch.float32)
            if len(t):
                segments.append(t)
            continue
        buf = []
        for item in rows:
            if item is None:
                if buf:
                    segments.append(torch.as_tensor(np.asarray(buf), dtype=torch.float32))
                    buf = []
            else:
                buf.append(item)
        if buf:
            segments.append(torch.as_tensor(np.asarray(buf), dtype=torch.float32))
    return segments


def train_spindle(episodes, device, *, smoke=False):
    enforce_strict_fp32_no_tf32()
    torch.manual_seed(42)
    triples = _split_calibration_segments(episodes)
    if not triples:
        raise ValueError("No calibration transitions available")
    flat = torch.cat(triples)
    gains = fit_gains(flat[:, :11], flat[:, 11:18], flat[:, 18:])
    model = Spindle(gains, flat[:, :18].mean(0), flat[:, :18].std(0, unbiased=False).clamp_min(1e-8))
    windows = [ep.unfold(0, K, 1).transpose(1, 2) for ep in triples if len(ep) >= K]
    if not windows:
        raise ValueError("No full calibration history windows")
    rows = torch.cat(windows)
    x, u, y = rows[:, -1, :11], rows[:, -1, 11:18], rows[:, -1, 18:]
    features = ((rows[..., :18] - model.mean) / model.std).flatten(1).to(device)
    labels = ((y - analytic_next(x, u, gains)) / model.std[:11]).to(device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
        fused=bool(str(device).startswith("cuda") and torch.cuda.is_available()),
    )
    with torch.autocast(torch.device(device).type, enabled=False):
        for _ in range(1 if smoke else 50):
            for idx in torch.randperm(len(rows), device=device).split(256):
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(model.mlp(features[idx]), labels[idx])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Diverged dynamics calibration")
                loss.backward()
                optimizer.step()
    return model.cpu().eval()


def fit_spindle_offline_from_packs(pack_entries, robot, device, *, smoke=False):
    import h5py
    from caf_vla.data_pack import resolve_robot_by_task

    episodes = []
    seen_packs = set()
    for pack, manifest in pack_entries:
        pack_key = Path(pack).resolve()
        if pack_key in seen_packs:
            continue
        seen_packs.add(pack_key)
        is_12d = int(manifest.get("action_dim", 7)) == 12
        if is_12d:
            st_p = Path(pack) / "fit_stats_singletask.json"
            if not st_p.is_file():
                st_p = Path(pack) / "fit_stats.json"
            if not st_p.is_file():
                raise FileNotFoundError(f"12D offline SPINDLE requires fit_stats json under {pack}")
            st_doc = json.loads(st_p.read_text(encoding="utf-8"))
            b1_diag = st_doc.get("b1_diagnostics") or {}
            req_robs = set(manifest.get("robot_names") or ())
            if (
                int(st_doc.get("schema_version", 0)) < 63
                or (not b1_diag)
                or (not req_robs.issubset(set(b1_diag.keys())))
                or (not all(isinstance(d, dict) and d.get("b1_arm_active_only") is True for d in b1_diag.values()))
            ):
                raise ValueError("12D offline SPINDLE requires schema_version>=63 with b1_arm_active_only=True")
        robot_map = resolve_robot_by_task(manifest)
        with h5py.File(Path(pack) / "fit_256.hdf5", "r") as handle:
            for key, task in zip(manifest["fit_episode_keys"], manifest["fit_episode_tasks"]):
                if robot_map.get(task, "Panda") != robot:
                    continue
                grp = handle["episodes"][key]
                st = grp["state_11d"][:].astype(np.float32)
                act = grp["actions_cmd_7d"][:].astype(np.float32)
                if is_12d:
                    if "base_action" not in grp:
                        raise ValueError(f"12D offline SPINDLE episode {key} missing required base_action dataset")
                    ba = grp["base_action"][:]
                    if ba.shape != (len(st), 5) or (not np.isfinite(ba).all()):
                        raise ValueError(f"12D offline SPINDLE episode {key} has invalid base_action shape/values: {ba.shape}")
                    base_mode = ba[:, 4]
                else:
                    base_mode = None
                rows = []
                for t in range(len(st) - 1):
                    if base_mode is not None and float(base_mode[t]) > 0.0:
                        if rows and rows[-1] is not None:
                            rows.append(None)
                        continue
                    rows.append(np.concatenate((st[t], act[t], st[t + 1])).astype(np.float32))
                if rows:
                    episodes.append(rows)
                if smoke and len(episodes) >= 2:
                    break
            if smoke and len(episodes) >= 2:
                break
    return train_spindle(episodes, device, smoke=smoke)


def main():
    from caf_vla.cache_builder import load_slow_wrapper_from_ckpt
    from scripts.cluster import slow_checkpoint_sha
    from caf_vla.data_pack import read_manifest, resolve_robot_by_task, resolve_stats_path
    from caf_vla.eval_parallel import EvalPolicySpec, MIMICGEN_OFFICIAL_EVAL_MAX_STEPS, SEED_POOLS
    from caf_vla.eval_parallel import (
        _make_eval_env_from_manifest,
        run_single_episode_lockstep,
        verify_simulator,
    )
    from caf_vla.geometry import resolve_stats_bundle
    from caf_vla.robocasa_adapter import RC_HORIZONS

    parser = argparse.ArgumentParser()
    parser.add_argument("--pack_dir", type=Path, nargs="+", required=True)
    parser.add_argument("--slow_ckpt", nargs="+", required=True)
    parser.add_argument("--config_yaml", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--rc_action_mode", choices=("7d", "12d"), default="12d")
    parser.add_argument("--fit_stats_file", default="fit_stats_singletask.json")
    parser.add_argument("--offline_pack_only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    enforce_strict_fp32_no_tf32()
    groups = defaultdict(list)
    for pack, ckpt in zip(args.pack_dir, args.slow_ckpt, strict=True):
        manifest = read_manifest(pack)
        if not args.offline_pack_only:
            verify_simulator(manifest)
        for task, robot in resolve_robot_by_task(manifest).items():
            groups[robot].append((pack, ckpt, manifest, task))
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for robot, tasks in groups.items():
        hashes = []
        if args.offline_pack_only:
            from caf_vla.ckpt_io import prune_unpinned_cache, unpin_ckpt_for_pid

            seen_ckpts = set()
            for _, ckpt, manifest_o, _ in tasks:
                if int(manifest_o.get("num_views", 2)) == 3 and args.rc_action_mode:
                    if int(manifest_o.get("action_dim", 7)) != int(args.rc_action_mode[:-1]):
                        raise ValueError("Offline SPINDLE pack action_dim mismatch")
                if ckpt not in seen_ckpts:
                    seen_ckpts.add(ckpt)
                    staged = stage_ckpt_for_load(ckpt)
                    try:
                        digest = slow_checkpoint_sha(staged)
                    finally:
                        unpin_ckpt_for_pid(staged)
                    if digest not in hashes:
                        hashes.append(digest)
            if os.environ.get("CAF_STAGE_CKPT", "0").strip().lower() not in ("0", "off", "false", "no"):
                prune_unpinned_cache()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = fit_spindle_offline_from_packs(
                [(pack, manifest) for pack, _, manifest, _ in tasks], robot, dev, smoke=args.smoke
            )
            seeds = []
            calib_mode = "offline_pack"
        else:
            if not args.smoke:
                from caf_vla.build_pack import _verify_hardware_renderer

                _verify_hardware_renderer(active_context=False)
            verified_gl = False
            episodes, seeds = [], []
            previous = None
            wrapper = None
            for i, (pack, ckpt, manifest, task) in enumerate(tasks):
                if (pack, ckpt) != previous:
                    del wrapper
                    wrapper = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    previous = (pack, ckpt)
                    stats = json.loads(resolve_stats_path(pack, args.fit_stats_file).read_text())
                    sb = resolve_stats_bundle(stats, expected_manifest_sha256=manifest["manifest_sha256"])
                    digest = slow_checkpoint_sha(stage_ckpt_for_load(ckpt))
                    if digest not in hashes:
                        hashes.append(digest)
                    wrapper = load_slow_wrapper_from_ckpt(
                        args.config_yaml,
                        ckpt,
                        os.environ.get("STARVLA_ROOT", "third_party/starVLA"),
                        expected_target_type="cmd",
                        expected_use_csdw_weights=False,
                        forbid_smoke=not args.smoke,
                        expected_seed=42,
                        expected_manifest_sha256=manifest["manifest_sha256"],
                        expected_normalizer_sha256=sb["normalizer_sha256"],
                    )
                horizon = (RC_HORIZONS if robot == "PandaOmron" else MIMICGEN_OFFICIAL_EVAL_MAX_STEPS)[task]
                eff_rc_mode = args.rc_action_mode if robot == "PandaOmron" else "7d"
                if int(manifest.get("action_dim", 7)) != int(eff_rc_mode[:-1]):
                    raise ValueError("Pack action width does not match calibration action mode")
                if args.smoke:
                    horizon = min(horizon, 64)
                for index in range(i, 2 if args.smoke else 80, len(tasks)):
                    seed = 700000 + index
                    if any(lo <= seed <= hi for lo, hi in SEED_POOLS.values()):
                        raise ValueError("Calibration seed collides with evaluation")
                    env = _make_eval_env_from_manifest(
                        manifest, task, max_steps=horizon, seed=seed, purpose="calibration"
                    )
                    rows = []
                    try:
                        run_single_episode_lockstep(
                            env,
                            task,
                            seed,
                            horizon,
                            EvalPolicySpec("vla_cmd", rc_action_mode=eff_rc_mode),
                            wrapper,
                            None,
                            sb["u_norm"],
                            None,
                            sb["dm_norm"],
                            state_encoder=sb["state_encoder"],
                            robot_name=robot,
                            robot_names=tuple(sb["robot_names"]),
                            calibration_rows=rows,
                        )
                        if (not verified_gl) and (not args.smoke) and hasattr(env, "sim"):
                            from caf_vla.build_pack import _verify_hardware_renderer

                            _verify_hardware_renderer(active_context=True)
                            verified_gl = True
                    finally:
                        env.close()
                    episodes.append(rows)
                    seeds.append(seed)
            del wrapper
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = train_spindle(episodes, dev, smoke=args.smoke)
            calib_mode = "online_split_a"
        path = args.output_dir / f"{robot}.pt"
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        torch.save(
            dict(
                model=model.state_dict(),
                final=True,
                robot=robot,
                slow_hashes=hashes,
                calibration_seeds=seeds,
                calibration_mode=calib_mode,
                calibration_split="A" if robot == "PandaOmron" else "mg",
                smoke_run=args.smoke,
            ),
            tmp,
        )
        tmp.replace(path)


if __name__ == "__main__":
    main()
