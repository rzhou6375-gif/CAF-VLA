from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from caf_vla.build_pack import bind_fit_trajectories, fit_pack_statistics, score_pack, verified_trajectory_sha256
from caf_vla.geometry import compute_split_sha256


def slice_all_singletask_packs(master_pack_dir, out_root, tasks_filter=None):
    master, output = Path(master_pack_dir).resolve(), Path(out_root)
    meta = json.loads((master / "manifest.json").read_text(encoding="utf-8"))
    if meta.pop("manifest_sha256") != compute_split_sha256(meta):
        raise ValueError("Invalid master manifest digest")
    verified_trajectory_sha256(master, meta)
    output.mkdir(parents=True, exist_ok=True)
    offsets = np.load(master / "episode_offsets.npy", mmap_mode="r", allow_pickle=False)
    summaries = {}
    for task in tasks_filter or meta["tasks"]:
        if task not in meta["tasks"] or Path(task).name != task:
            raise ValueError(task)
        dest = output / task
        if dest.exists():
            raise FileExistsError(dest)
        subset = dict(meta, tasks=[task], robot_names=[meta["robot_by_task"][task]])
        for field in ("env_args_by_task", "robot_by_task", "num_valid_transitions_by_task"):
            subset[field] = {task: meta[field][task]}
        with tempfile.TemporaryDirectory(dir=output, prefix=".slice-") as temp:
            directory = Path(temp) / task
            directory.mkdir()
            frame_offsets = []
            for split in ("fit", "holdout"):
                first = 0 if split == "fit" else len(meta["fit_episode_keys"])
                indices = [i for i, name in enumerate(meta[f"{split}_episode_tasks"]) if name == task]
                if len(indices) != meta[f"n_{split}_per_task"]:
                    raise ValueError("Unexpected episode count")
                frame_offsets.extend(offsets[first + np.asarray(indices, dtype=np.int64)])
                for field in ("keys", "tasks", "langs", "lengths"):
                    key = f"{split}_episode_{field}"
                    subset[key] = [meta[key][i] for i in indices]
                filename = f"{split}_256.hdf5"
                with (
                    h5py.File(master / filename, "r") as source,
                    h5py.File(directory / filename, "w") as target,
                ):
                    groups = target.create_group("episodes")
                    for key in subset[f"{split}_episode_keys"]:
                        src = source["episodes"][key]
                        dst = groups.create_group(key)
                        for name in (
                            "actions_cmd_7d",
                            "actions_motion_7d",
                            "state_11d",
                            "eef_pos",
                            "eef_quat",
                            "base_action",
                        ):
                            if name in src:
                                src.copy(name, dst)
            subset["shared_rgb"] = True
            bind_fit_trajectories(directory, subset)
            np.save(
                directory / "episode_offsets.npy", np.asarray(frame_offsets + [offsets[-1]], dtype=np.int64)
            )
            (directory / "episode_offsets.npy").chmod(0o444)
            os.symlink(os.path.relpath(master / "rgb.npy", dest), directory / "rgb.npy")
            stats = fit_pack_statistics(directory, subset)
            score_pack(directory)
            os.rename(directory, dest)
            summaries[task] = dict(
                manifest_sha256=subset["manifest_sha256"], normalizer_sha256=stats["normalizer_sha256"]
            )
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master_pack_dir", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--tasks", nargs="+")
    args = parser.parse_args()
    print(slice_all_singletask_packs(args.master_pack_dir, args.out_root, args.tasks))


if __name__ == "__main__":
    main()
