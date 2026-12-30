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
from scripts.download_assets import QWEN, RESNET, VLACT
from scripts.prepare_slow_backbone import verified_bundle
from scripts.run_pipeline import MG12, _fast_resume_hint


def prepare(root, tag):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", tag):
        raise ValueError("Invalid resume tag")
    data = Path(os.environ.get("BASELINE_DATA_DIR") or root / "baselines_data").resolve(strict=True)
    run = root.with_name(f"{root.name}_{tag}") / "baselines_work" / tag
    contract = json.loads((run / "contract.json").read_text(encoding="utf-8"))
    if contract.get("data_dir") != str(data) or not (run / "packs").is_dir():
        raise ValueError("Original offline run and packs are required")
    os.environ.setdefault("CAF_STAGE_CKPT", "auto")
    if os.environ["CAF_STAGE_CKPT"].strip().lower() in ("0", "off", "false", "no"):
        raise ValueError("Data preparation requires local checkpoint staging")
    os.environ["CAF_REQUIRE_NASTK"] = "0"
    os.environ.setdefault("CAF_LOCAL_CKPT_MAX_GB", "250")
    stop = threading.Event()

    def stage(path):
        local = stage_ckpt_for_load(path, allow_direct_fallback=False, stop=stop)
        print(f"[PREPARE] ready {local}", flush=True)

    bundle = verified_bundle(data)
    weights = [bundle[0] if bundle else data / QWEN]
    in_fast = _fast_resume_hint(run / "cluster_queue", (*MG12, "rc24"))
    if not bundle and not in_fast:
        weights.append(data / VLACT)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(stage, weights))
    stage(data / RESNET)
    wrist = run / "features" / "rc24" / "motion_42" / "wrist.npy"
    if not wrist.is_file() or not wrist.with_suffix(".json").is_file():
        print("[PREPARE] No published motion wrist cache yet. Training will handle it.", flush=True)
        return
    meta = json.loads(wrist.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("complete") is not True or meta.get("target_type") != "motion":
        raise ValueError("Missing completed motion wrist metadata")
    size = wrist.stat().st_size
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
    cache = _local_cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(cache, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if not _local_disk(directory_fd) or _available_bytes(directory_fd) < size + (80 << 30):
            print("[PREPARE] No suitable disk for full wrist. Keeping NAS input.", flush=True)
            return
    finally:
        os.close(directory_fd)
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
