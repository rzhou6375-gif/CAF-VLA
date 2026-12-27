from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import h5py
import numpy as np

from caf_vla.build_pack import bind_fit_trajectories, fit_pack_statistics, score_pack
from caf_vla.robocasa_adapter import tasks_for_mode


_NPY_HEADER_TOTAL = 128


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def _verify_archive_sidecar(archive_path, *, strict_sidecar: bool = False, require_sidecar: bool = False):
    sidecar = archive_path.with_name(archive_path.name.removesuffix(".tar.zst") + ".sha256.json")
    if not sidecar.is_file():
        if require_sidecar:
            raise FileNotFoundError(f"Missing required archive SHA-256 sidecar: {sidecar.name}")
        return
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid sidecar JSON for {archive_path.name}")
    exp = meta.get("archive_sha256")
    if not isinstance(exp, str) or len(exp) != 64 or any(c not in "0123456789abcdefABCDEF" for c in exp):
        if strict_sidecar or (not exp):
            raise ValueError(f"Missing or invalid archive_sha256 in {sidecar.name}")
    if _sha256(archive_path).lower() != str(exp).lower():
        raise ValueError(f"Archive SHA-256 mismatch for {archive_path.name}")


def _extract_tar_zst(archive_path, dest_dir):
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("zstd") and shutil.which("tar"):
        p1 = subprocess.Popen(["zstd", "-dc", str(archive_path)], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(["tar", "-xf", "-", "-C", str(dest_dir)], stdin=p1.stdout)
        assert p1.stdout is not None
        p1.stdout.close()
        rc2 = p2.wait()
        rc1 = p1.wait()
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"Failed extracting {archive_path} (zstd={rc1}, tar={rc2})")
        return
    import zstandard as zstd

    with Path(archive_path).open("rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|*") as tf:
                for member in tf:
                    rel = Path(member.name)
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError(f"Unsafe tar entry: {member.name}")
                    tf.extract(member, dest_dir)


def _find_extracted_pack_root(stage_dir):
    stage_dir = Path(stage_dir)
    if (stage_dir / "manifest.json").is_file():
        return stage_dir
    for child in sorted(stage_dir.iterdir()):
        if child.is_dir() and (child / "manifest.json").is_file():
            return child
    raise FileNotFoundError(f"No manifest.json found after extracting into {stage_dir}")


def _make_npy_v1_header(shape):
    header_dict = f"{{'descr': '|u1', 'fortran_order': False, 'shape': {tuple(int(x) for x in shape)!r}, }}"
    prefix_len = 10
    body = header_dict.encode("latin1")
    pad_len = _NPY_HEADER_TOTAL - prefix_len - len(body) - 1
    if pad_len < 0:
        raise ValueError(f"Header exceeds fixed {_NPY_HEADER_TOTAL} bytes for shape {shape}")
    header_bytes = body + (b" " * pad_len) + b"\n"
    full = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_bytes)) + header_bytes
    if len(full) != _NPY_HEADER_TOTAL:
        raise RuntimeError(f"Unexpected header length {len(full)}")
    return full


def _read_npy_payload_offset_and_shape(npy_path):
    with Path(npy_path).open("rb") as fh:
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
        else:
            shape, fortran, dtype = np.lib.format._read_array_header(fh, version)
        offset = fh.tell()
    if fortran or dtype != np.dtype(np.uint8):
        raise ValueError(f"Unexpected shard rgb.npy layout: fortran={fortran}, dtype={dtype}")
    return offset, tuple(int(x) for x in shape)


def _mark_readonly_posix(path):
    if os.name != "nt" and Path(path).is_file():
        os.chmod(path, 0o444)


def _valid_zstd_tar_stream(archive_path):
    ap = Path(archive_path)
    try:
        import zstandard as zstd

        class _TrackReader:
            def __init__(self, inner):
                self._inner = inner
                self.total = 0
                self.last_nonzero_pos = -1

            def read(self, n=-1):
                b = self._inner.read(n)
                if b:
                    stripped = b.rstrip(b"\x00")
                    if stripped:
                        self.last_nonzero_pos = self.total + len(stripped)
                    self.total += len(b)
                return b

        with ap.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh, read_across_frames=True) as raw_r:
                tr = _TrackReader(raw_r)
                with tarfile.open(fileobj=tr, mode="r|*") as tf:
                    count = 0
                    last_end = 0
                    for _member in tf:
                        count += 1
                        last_end = _member.offset_data + ((_member.size + 511) // 512) * 512
                    if count == 0:
                        return False
                while tr.read(65536):
                    pass
                if tr.total % 512 != 0 or tr.total < last_end or tr.last_nonzero_pos > last_end:
                    return False
        return True
    except ImportError:
        if shutil.which("zstd") and shutil.which("tar"):
            p1 = subprocess.Popen(["zstd", "-dc", str(ap)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            p2 = subprocess.Popen(["tar", "-tf", "-"], stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            assert p1.stdout is not None
            p1.stdout.close()
            out, _ = p2.communicate()
            rc1 = p1.wait()
            return rc1 == 0 and p2.returncode == 0 and bool(out.strip())
        return False
    except Exception:
        return False


def _archive_candidate_valid(archive_path, *, verify_sidecar=True):
    ap = Path(archive_path)
    try:
        if not ap.is_file():
            return False
        if ap.stat().st_size < 16:
            return False
        with ap.open("rb") as fh:
            magic = fh.read(4)
        if magic != b"\x28\xb5\x2f\xfd":
            return False
        if verify_sidecar:
            _verify_archive_sidecar(ap, strict_sidecar=True, require_sidecar=True)
        return _valid_zstd_tar_stream(ap)
    except (OSError, ValueError, TypeError):
        return False


def archive_dir_covers(
    sub,
    *,
    missing_mg_tasks=(),
    need_rc=False,
    rc_mode="rc24",
    require_mg=False,
    require_files=False,
):
    sub = Path(sub)
    mg_dir = sub / "mg12"
    rc_dir = sub / "rc24_shards"
    need_mg = bool(require_mg or missing_mg_tasks)
    if need_mg:
        if not mg_dir.is_dir():
            return False
        if require_files:
            if missing_mg_tasks:
                if not all(_archive_candidate_valid(mg_dir / f"{t}.tar.zst") for t in missing_mg_tasks):
                    return False
            elif not any(_archive_candidate_valid(p) for p in mg_dir.glob("*.tar.zst")):
                return False
    if need_rc:
        if not rc_dir.is_dir():
            return False
        if require_files:
            rc_tasks = list(tasks_for_mode(rc_mode))
            if not all(_archive_candidate_valid(rc_dir / f"{t}.tar.zst") for t in rc_tasks):
                return False
    if not need_mg and not need_rc:
        has_mg = mg_dir.is_dir() and ((not require_files) or any(_archive_candidate_valid(p) for p in mg_dir.glob("*.tar.zst")))
        has_rc = rc_dir.is_dir() and ((not require_files) or any(_archive_candidate_valid(p) for p in rc_dir.glob("*.tar.zst")))
        return bool(has_mg or has_rc)
    return True


def _resolve_archive_root(
    archive_root,
    *,
    require_rc=False,
    require_mg=False,
    missing_mg_tasks=(),
    rc_mode="rc24",
    require_files=False,
):
    root = Path(archive_root)
    sub = root / "v63_hw_egl_256"
    if missing_mg_tasks or require_files or require_mg:
        if archive_dir_covers(
            root,
            missing_mg_tasks=missing_mg_tasks,
            need_rc=require_rc,
            rc_mode=rc_mode,
            require_mg=require_mg,
            require_files=require_files,
        ):
            return root
        if archive_dir_covers(
            sub,
            missing_mg_tasks=missing_mg_tasks,
            need_rc=require_rc,
            rc_mode=rc_mode,
            require_mg=require_mg,
            require_files=require_files,
        ):
            return sub
    root_mg = (root / "mg12").is_dir()
    root_rc = (root / "rc24_shards").is_dir()
    sub_mg = (sub / "mg12").is_dir()
    sub_rc = (sub / "rc24_shards").is_dir()
    if root_mg and root_rc:
        return root
    if sub_mg and sub_rc:
        return sub
    if require_rc:
        if root_rc:
            return root
        if sub_rc:
            return sub
    if root_mg or root_rc:
        return root
    if sub_mg or sub_rc:
        return sub
    return root


_REQUIRED_PACK_FILES = (
    "manifest.json",
    "rgb.npy",
    "episode_offsets.npy",
    "fit_256.hdf5",
    "holdout_256.hdf5",
    "fit_stats_singletask.json",
    "csdw_weights_gamma0p37.npz",
)


def _sweep_stale_staging(out_root):
    root = Path(out_root)
    if not root.is_dir():
        return
    for item in root.iterdir():
        if item.is_dir() and (item.name.startswith(".unpack-") or item.name.startswith(".assemble-")):
            shutil.rmtree(item, ignore_errors=True)


def _pack_ready(dst, *, expected_action_dim=None, expected_views=None):
    dst = Path(dst)
    if not all((dst / fn).is_file() for fn in _REQUIRED_PACK_FILES):
        return False
    try:
        man = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
        if expected_action_dim is not None and int(man.get("action_dim", 0)) != int(expected_action_dim):
            return False
        if expected_views is not None and int(man.get("num_views", 0)) != int(expected_views):
            return False
        if man.get("hardware_egl_verified") is False:
            return False
        if int(man.get("action_dim", 7)) == 12:
            st = json.loads((dst / "fit_stats_singletask.json").read_text(encoding="utf-8"))
            if int(st.get("schema_version", 0)) < 63:
                return False
            diag = st.get("b1_diagnostics") or {}
            if not diag or not all(bool(v.get("b1_arm_active_only")) for v in diag.values() if isinstance(v, dict)):
                return False
    except (OSError, ValueError, TypeError):
        return False
    return True


def unpack_mg12_archive(archive_path, out_root, *, verify_sha=True):
    archive_path = Path(archive_path)
    task = archive_path.name.removesuffix(".tar.zst")
    dst = Path(out_root) / task
    _sweep_stale_staging(out_root)
    if _pack_ready(dst, expected_action_dim=7, expected_views=2):
        return dst
    if verify_sha:
        _verify_archive_sidecar(archive_path)
    Path(out_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=Path(out_root), prefix=f".unpack-{task}-") as td:
        _extract_tar_zst(archive_path, td)
        src = _find_extracted_pack_root(td)
        for ro_fn in ("rgb.npy", "episode_offsets.npy"):
            _mark_readonly_posix(src / ro_fn)
        if not (src / "csdw_weights_gamma0p37.npz").is_file():
            score_pack(src)
        if not _pack_ready(src, expected_action_dim=7, expected_views=2):
            raise RuntimeError(f"Unpacked MG12 archive failed schema validation: {task}")
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            shutil.rmtree(dst)
        os.rename(src, dst)
    return dst


def assemble_rc_from_shards(shards_dir, out_root, *, rc_mode="rc24", action_dim=12, verify_sha=True):
    shards_dir = Path(shards_dir)
    dst = Path(out_root) / rc_mode
    _sweep_stale_staging(out_root)
    if _pack_ready(dst, expected_action_dim=action_dim, expected_views=3):
        return dst
    tasks = list(tasks_for_mode(rc_mode))
    archives = []
    for task in tasks:
        ap = shards_dir / f"{task}.tar.zst"
        if not ap.is_file():
            raise FileNotFoundError(f"Missing RC shard archive: {ap}")
        if verify_sha:
            _verify_archive_sidecar(ap)
        archives.append((task, ap))
    Path(out_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=Path(out_root), prefix=f".assemble-{rc_mode}-") as td:
        td_p = Path(td)
        out_dir = td_p / rc_mode
        out_dir.mkdir()
        first = None
        fit_keys = []
        fit_tasks = []
        fit_lengths = []
        fit_langs = []
        valid_by_task = {}
        robot_by_task = {}
        env_args_by_task = {}
        gl_renderers = set()
        hw_verified = True
        cursor = 0
        rgb_path = out_dir / "rgb.npy"
        with (
            rgb_path.open("wb") as rgb_out,
            h5py.File(out_dir / "fit_256.hdf5", "w") as h5_fit,
            h5py.File(out_dir / "holdout_256.hdf5", "w") as h5_ho,
        ):
            rgb_out.write(b"\x00" * _NPY_HEADER_TOTAL)
            ep_grp = h5_fit.create_group("episodes")
            h5_ho.create_group("episodes")
            for task, ap in archives:
                s_stage = td_p / f"shard_{task}"
                _extract_tar_zst(ap, s_stage)
                try:
                    s_root = _find_extracted_pack_root(s_stage)
                    sm = json.loads((s_root / "manifest.json").read_text(encoding="utf-8"))
                    if sm.get("tasks") != [task]:
                        raise ValueError(f"Shard manifest task mismatch for {task}: {sm.get('tasks')!r}")
                    if not isinstance(sm.get("env_args_by_task"), dict) or task not in sm["env_args_by_task"]:
                        raise ValueError(f"Shard manifest missing env_args_by_task[{task!r}]")
                    if first is None:
                        first = sm
                    elif not np.allclose(np.asarray(sm["output_max"], dtype=np.float64), np.asarray(first["output_max"], dtype=np.float64), atol=1e-7):
                        raise ValueError(f"Shard output_max mismatch for {task}")
                    fit_keys.extend(sm["fit_episode_keys"])
                    fit_tasks.extend(sm["fit_episode_tasks"])
                    fit_lengths.extend(sm["fit_episode_lengths"])
                    fit_langs.extend(sm["fit_episode_langs"])
                    valid_by_task.update(sm["num_valid_transitions_by_task"])
                    robot_by_task.update(sm.get("robot_by_task") or {task: "PandaOmron"})
                    env_args_by_task[task] = sm["env_args_by_task"][task]
                    if sm.get("hardware_egl_verified") is not True:
                        hw_verified = False
                    gl_renderers.update(sm.get("gl_renderers") or [])
                    s_rgb_p = s_root / "rgb.npy"
                    hdr_off, s_shape = _read_npy_payload_offset_and_shape(s_rgb_p)
                    if len(s_shape) != 5 or s_shape[1:] != (3, 256, 256, 3):
                        raise ValueError(f"Unexpected shard rgb.npy shape for {task}: {s_shape}")
                    expected_bytes = int(np.prod(s_shape, dtype=np.int64))
                    with s_rgb_p.open("rb") as s_in:
                        s_in.seek(hdr_off)
                        rem = expected_bytes
                        while rem > 0:
                            buf = s_in.read(min(16 << 20, rem))
                            if not buf:
                                raise RuntimeError(f"Truncated shard rgb.npy for {task}")
                            rgb_out.write(buf)
                            rem -= len(buf)
                    cursor += int(s_shape[0])
                    with h5py.File(s_root / "fit_256.hdf5", "r") as h5_in:
                        for k_ep in sm["fit_episode_keys"]:
                            g_in = h5_in["episodes"][k_ep]
                            g_out = ep_grp.create_group(k_ep)
                            for ds_name in g_in:
                                if ds_name == "z_star":
                                    continue
                                g_out.create_dataset(ds_name, data=g_in[ds_name][:])
                finally:
                    shutil.rmtree(s_stage, ignore_errors=True)
            offsets = np.cumsum([0] + [int(length) - 1 for length in fit_lengths])
            if cursor != int(offsets[-1]):
                raise RuntimeError(f"Assembled RGB frame count mismatch: {cursor} != {int(offsets[-1])}")
            rgb_out.seek(0)
            rgb_out.write(_make_npy_v1_header((cursor, 3, 256, 256, 3)))
            rgb_out.flush()
        np.save(out_dir / "episode_offsets.npy", offsets)
        check_arr = np.load(rgb_path, mmap_mode="r")
        if tuple(check_arr.shape) != (cursor, 3, 256, 256, 3) or check_arr.dtype != np.uint8:
            raise RuntimeError(f"Invalid assembled rgb.npy: shape={check_arr.shape}, dtype={check_arr.dtype}")
        del check_arr
        assert first is not None
        manifest = {
            "schema_version": first.get("schema_version", "caf_rgb_1"),
            "tasks": list(tasks),
            "image_size": 256,
            "num_views": 3,
            "action_dim": int(action_dim),
            "action_horizon": int(first.get("action_horizon", 16)),
            "n_fit_per_task": int(first.get("n_fit_per_task", 50)),
            "n_holdout_per_task": 0,
            "fit_episode_keys": fit_keys,
            "fit_episode_tasks": fit_tasks,
            "fit_episode_lengths": fit_lengths,
            "fit_episode_langs": fit_langs,
            "holdout_episode_keys": [],
            "holdout_episode_tasks": [],
            "holdout_episode_lengths": [],
            "holdout_episode_langs": [],
            "num_valid_transitions_by_task": valid_by_task,
            "robot_by_task": robot_by_task,
            "robot_names": sorted(set(robot_by_task.values())),
            "output_max": first["output_max"],
            "env_args_by_task": env_args_by_task,
            "hardware_egl_verified": bool(hw_verified),
            "gl_renderers": sorted(gl_renderers),
        }
        for filename in ("rgb.npy", "episode_offsets.npy"):
            _mark_readonly_posix(out_dir / filename)
        bind_fit_trajectories(out_dir, manifest)
        fit_pack_statistics(out_dir, manifest)
        score_pack(out_dir)
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            shutil.rmtree(dst)
        os.rename(out_dir, dst)
    return dst


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--rc-mode", choices=("rc24", "rc10"), default="rc24")
    parser.add_argument("--rc-action-mode", choices=("7d", "12d"), default="12d")
    parser.add_argument("--mg-only", action="store_true")
    parser.add_argument("--rc-only", action="store_true")
    parser.add_argument("--mg-tasks", type=str, default="")
    parser.add_argument("--skip-sha", action="store_true")
    args = parser.parse_args(argv)
    if args.mg_only and args.rc_only:
        raise ValueError("Cannot specify both --mg-only and --rc-only")
    req_mg_tasks = tuple(t.strip() for t in str(args.mg_tasks or "").split(",") if t.strip())
    archive_root = _resolve_archive_root(
        args.archive_root,
        require_rc=not args.mg_only,
        require_mg=bool(req_mg_tasks) or (args.mg_only and not args.rc_only),
        missing_mg_tasks=req_mg_tasks,
        rc_mode=args.rc_mode,
        require_files=bool(req_mg_tasks or args.rc_only),
    )
    mg_dir = archive_root / "mg12"
    rc_dir = archive_root / "rc24_shards"
    did_work = False
    if not args.rc_only:
        if req_mg_tasks:
            if not mg_dir.is_dir():
                raise FileNotFoundError(f"Missing mg12/ under {archive_root}")
            for task_name in req_mg_tasks:
                ap = mg_dir / f"{task_name}.tar.zst"
                if not ap.is_file():
                    raise FileNotFoundError(f"Missing MG12 archive: {ap}")
                unpack_mg12_archive(ap, args.out_root, verify_sha=not args.skip_sha)
                did_work = True
        elif mg_dir.is_dir():
            for ap in sorted(mg_dir.glob("*.tar.zst")):
                unpack_mg12_archive(ap, args.out_root, verify_sha=not args.skip_sha)
                did_work = True
        elif args.mg_only:
            raise FileNotFoundError(f"Missing mg12/ under {archive_root}")
    if not args.mg_only:
        if not rc_dir.is_dir():
            raise FileNotFoundError(f"Missing rc24_shards/ under {archive_root}")
        assemble_rc_from_shards(
            rc_dir,
            args.out_root,
            rc_mode=args.rc_mode,
            action_dim=int(args.rc_action_mode[:-1]),
            verify_sha=not args.skip_sha,
        )
        did_work = True
    if not did_work:
        raise FileNotFoundError(f"No mg12/*.tar.zst or rc24_shards/ found under {archive_root}")


if __name__ == "__main__":
    main()
