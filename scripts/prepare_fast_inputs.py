from __future__ import annotations

import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from caf_vla.ckpt_io import CkptStageError, _local_cache_root, is_nas_path, pin_prepared_wrist, stage_ckpt_for_load
from caf_vla.local_features import _available_bytes, _local_disk, wrist_capacity
from caf_vla.local_features import cmd_wrist_finished
from scripts.download_assets import QWEN, RESNET, VLACT
from scripts.prepare_slow_backbone import verified_bundle
from scripts.cluster import matches_resume_data, verify_job_outputs
from scripts.run_pipeline import MG12, _fast_resume_hint, _motion_train_keys, parse_candidates_spec


def prepare(root, tag):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", tag):
        raise ValueError("Invalid resume tag")
    data = Path(os.environ.get("BASELINE_DATA_DIR") or root / "baselines_data").resolve(strict=True)
    run = root.with_name(f"{root.name}_{tag}") / "baselines_work" / tag
    contract = json.loads((run / "contract.json").read_text(encoding="utf-8"))
    if not matches_resume_data(contract.get("data_dir"), data, run) or not (run / "packs").is_dir():
        raise ValueError("Original offline run and packs are required")
    os.environ.setdefault("CAF_STAGE_CKPT", "auto")
    if os.environ["CAF_STAGE_CKPT"].strip().lower() in ("0", "off", "false", "no"):
        raise ValueError("Data preparation requires local checkpoint staging")
    os.environ["CAF_REQUIRE_NASTK"] = "0"
    os.environ.setdefault("CAF_LOCAL_CKPT_MAX_GB", "250")
    stop = threading.Event()

    def stage(path, *, optional=False):
        local = stage_ckpt_for_load(path, allow_direct_fallback=optional, stop=stop)
        if not optional or not is_nas_path(local):
            print(f"[PREPARE] ready {local}", flush=True)
            return True
        return False

    in_fast = _fast_resume_hint(run / "cluster_queue", (*MG12, "rc24"))
    weights = []
    if not in_fast:
        if contract.get("data_dir") != str(data) and os.environ.get("CAF_FAST_VERIFY", "1") == "1":
            bundle = verified_bundle(data, relocated=True)
        else:
            bundle = verified_bundle(data)
        weights = [bundle[0]] if bundle else [data / QWEN, data / VLACT]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(stage, weights))
        stage(data / RESNET)
        if in_fast:
            anchors, wrists = _rc_inputs(run, contract)
            wrist = pool.submit(_prepare_wrist, run, in_fast, stage, wrists)
            _prepare_features(run, stage, anchors)
            wrist.result()
        else:
            _prepare_wrist(run, in_fast, stage)


def _rc_inputs(run, contract):
    control = run / "cluster_queue"
    anchors, wrists = set(), set()

    def done(job, *stages):
        return any(verify_job_outputs(control / stage / f"{job}.done", sizes_only=True) for stage in stages)

    if not cmd_wrist_finished(run):
        wrists.add("cmd")
    if "cmd" in wrists or not done("a2c2", "kitchen_train", "kitchen_cmd_train"):
        anchors.add("cmd")
    try:
        portfolio = parse_candidates_spec(contract.get("candidates", "all"))
    except (ValueError, AttributeError):
        return anchors | {"motion"}, wrists | {"motion"}
    if (any(not done(job, "kitchen_train", "kitchen_motion_42_train")
            for job in _motion_train_keys(portfolio) if job != "no_wrist")
            or not done("motion_rpred", "kitchen_post_train") or not done("diag_qfixed", "kitchen_post_train")):
        wrists.add("motion")
    if ("motion" in wrists or not done("no_wrist", "kitchen_train", "kitchen_motion_42_train")
            or not done("diag_parity", "kitchen_post_train")):
        anchors.add("motion")
    return anchors, wrists


def _prepare_features(run, stage, anchors):
    rc = run / "features" / "rc24"
    paths = [rc / f"{kind}_42" / "anchor.h5" for kind in ("motion", "cmd") if kind in anchors]
    pending = []
    for task in MG12:
        try:
            if not (run / "cluster_queue" / "benchmark_train" / f"{task}.done").is_file():
                pending.append(task)
        except OSError:
            continue
    paths.extend(run / "packs" / task / "fit_256.hdf5" for task in ("rc24", *pending))
    paths.extend(run / "features" / task / kind / name
                 for name in ("anchor.h5", "wrist.npy") for kind in ("motion_42", "cmd_42") for task in pending)
    remaining = 32 << 30
    for path in paths:
        try:
            if not path.is_file() or not is_nas_path(path):
                continue
            size = path.stat().st_size
            if not size or (path.name == "fit_256.hdf5" and size > 256 << 20):
                continue
            extra = path.parent.parent.name in MG12
            if extra and (size > remaining or (path.name == "wrist.npy" and not path.with_suffix(".json").is_file())):
                continue
            if _has_room(size):
                copied = stage(path, optional=True)
                if copied and extra:
                    remaining -= size
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[PREPARE] Using source {path} ({type(exc).__name__})", flush=True)


def _has_room(size):
    if not hasattr(os, "O_DIRECTORY"):
        return False
    cache = _local_cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(cache, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return _local_disk(directory_fd) and _available_bytes(directory_fd) >= size + (80 << 30)
    finally:
        os.close(directory_fd)


def _prepare_wrist(run, in_fast, stage, wrists=None):
    if wrists is not None and not wrists:
        print("[PREPARE] No pending RC24 bulk wrist reads.", flush=True)
        return
    rc = run / "features" / "rc24"
    for kind in ("cmd", "motion"):
        if wrists is not None and kind not in wrists:
            continue
        wrist = rc / f"{kind}_42" / "wrist.npy"
        marker = wrist.with_suffix(".json")
        if not wrist.is_file() or not marker.is_file() or (wrists is None and kind == "cmd" and cmd_wrist_finished(run)):
            continue
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            continue
        if not isinstance(meta, dict) or meta.get("complete") is not True or meta.get("target_type") != kind:
            continue
        size = wrist.stat().st_size
        if size:
            break
    else:
        print("[PREPARE] No published RC24 wrist cache yet. Training will handle it.", flush=True)
        return
    if (not hasattr(os, "preadv") or not is_nas_path(wrist) or not size
            or wrist_capacity(size, os.environ) < size):
        print("[PREPARE] Wrist outside full local staging settings. Training will handle it.", flush=True)
        return
    if not in_fast and os.environ.get("CAF_STAGE_RESUME", "0").lower() not in ("0", "off", "false", "no"):
        print("[PREPARE] Local Slow resume still pending. Deferring wrist.", flush=True)
        return
    try:
        cached = pin_prepared_wrist(wrist)
    except (OSError, ValueError, CkptStageError):
        cached = None
    if cached:
        print(f"[PREPARE] ready {cached}", flush=True)
        return
    if not _has_room(size):
        print("[PREPARE] No suitable disk for full wrist. Keeping NAS input.", flush=True)
        return
    try:
        stage(wrist)
    except CkptStageError as exc:
        if "Insufficient local cache space" not in str(exc):
            raise
        print("[PREPARE] Full wrist exceeds local staging budget. Training will handle it.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-run", required=True)
    args = parser.parse_args()
    prepare(Path(os.environ["WORK_ROOT"]).expanduser().absolute(), args.resume_run)
