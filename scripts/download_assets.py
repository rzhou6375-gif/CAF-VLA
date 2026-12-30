from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from zipfile import ZipFile

DATASET = "ZHOURU1/CAF-VLA"
VLACT = "VLAct_Qwen3_Pretrain/checkpoints/steps_100000_pytorch_model.pt"
VLACT_SHA256 = "5da4b96f9c923eabf35b7ac4c8928bef847266a044dbb8a239e3696aa305095d"
QWEN = "Qwen3-VL-4B-Instruct"
RUA = "Fast-RUA-27B-SFT"
RESNET = "resnet18-f37072fd.pth"
RESNET_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
_SHA256_CACHE = {}
_SHA256_LOCK = threading.Lock()
_SHA256_MEMO_MIN_BYTES = 64 << 20


def _asset_identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def sha256_file(path, *, stop=None):
    p = Path(path)
    st = p.stat()
    if stop is not None and stop.is_set():
        raise InterruptedError("Asset verification cancelled")
    cache_key = None
    cached = None
    digest = hashlib.sha256()
    with p.open("rb") as stream:
        if st.st_size >= _SHA256_MEMO_MIN_BYTES or (
            p.suffix == ".pt" and (
                os.environ.get("CAF_FRESH_INPUTS") == "1"
                or (os.environ.get("CAF_RESUME_INPUTS") == "1" and os.environ.get("CAF_FAST_VERIFY", "1") == "1")
            )
        ):
            opened = _asset_identity(os.fstat(stream.fileno()))
            if opened[:4] != _asset_identity(st)[:4]:
                raise OSError(f"Asset changed before verification: {p.name}")
            cache_key = (os.path.realpath(str(p)), opened)
            with _SHA256_LOCK:
                cached = _SHA256_CACHE.get(cache_key)
        if cached is None:
            buf = memoryview(bytearray(min(8 << 20, max(4096, st.st_size))))
            while n := stream.readinto(buf):
                if stop is not None and stop.is_set():
                    raise InterruptedError("Asset verification cancelled")
                digest.update(buf[:n])
        if cache_key is not None and (
            _asset_identity(os.fstat(stream.fileno())) != cache_key[1]
            or _asset_identity(p.stat()) != _asset_identity(st)
            or os.path.realpath(str(p)) != cache_key[0]
        ):
            raise OSError(f"Asset changed during verification: {p.name}")
        if cached is not None:
            return cached
    hex_val = digest.hexdigest()
    if cache_key is not None:
        with _SHA256_LOCK:
            if len(_SHA256_CACHE) > 2048:
                _SHA256_CACHE.clear()
            _SHA256_CACHE[cache_key] = hex_val
    return hex_val


def dataset_root(data_dir):
    path = Path(data_dir) / "CAF-VLA"
    if (path.is_symlink() or getattr(path, "is_junction", lambda: False)()) and not path.exists():
        raise FileNotFoundError("Broken DATA/CAF-VLA symlink. Repair the dataset mount first.")
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(path)
    return path.resolve()


def _is_valid_revision(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _git_blob_sha1(path):
    raw = Path(path).read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def _parse_expected_size(entry):
    size = entry.get("size_bytes", entry.get("size"))
    if size is None:
        return None
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("Invalid size in manifest")
    return size


def _check_required_groups(checked):
    mg = sum(len(p.parts) == 2 and p.parts[0] == "mimicgen_120d" and p.suffix == ".hdf5" for p in checked)
    rc = sum(
        len(p.parts) == 3 and p.parts[0] == "robocasa_v02_human_raw" and p.parts[2] == "demo.hdf5"
        for p in checked
    )
    seeds = sum(len(p.parts) == 2 and p.parts[0] == "eval_seeds" and p.suffix == ".json" for p in checked)
    zip_names = {
        p.parts[1]
        for p in checked
        if len(p.parts) == 2 and p.parts[0] == "robocasa_v02_kitchen_assets" and p.suffix == ".zip"
    }
    want_zips = {"textures.zip", "fixtures.zip", "generative_textures.zip", "objaverse.zip", "aigen_objs.zip"}
    for label, got, want in (
        ("mimicgen_120d/*.hdf5", mg, 12),
        ("robocasa_v02_human_raw/*/demo.hdf5", rc, 24),
        ("eval_seeds/*.json", seeds, 7),
    ):
        if got != want:
            raise ValueError(f"Incomplete dataset for {label}")
    if zip_names != want_zips:
        raise ValueError("Incomplete dataset for robocasa_v02_kitchen_assets/*.zip")


def _model_receipt_paths(directory):
    d = Path(directory)
    in_dir = d / "verified_model_sha256.json"
    sidecar = d.parent / f".verified_model_sha256.{d.name}.json"
    return (in_dir, sidecar)


def _all_model_receipt_candidates(directory):
    d = Path(directory)
    in_dir, sidecar = _model_receipt_paths(d)
    cands = []
    writable = _dir_is_writable(d)
    resolved_sidecar = None
    try:
        rd = d.resolve()
        if rd != d:
            rs = rd.parent / f".verified_model_sha256.{rd.name}.json"
            if rs != sidecar:
                resolved_sidecar = rs
    except OSError:
        resolved_sidecar = None
    sidecars = [p for p in (sidecar, resolved_sidecar) if p is not None and p.is_file()]
    sidecars.sort(key=lambda p: p.stat().st_mtime_ns if p.is_file() else -1, reverse=True)
    has_in = in_dir.is_file()
    if sidecars and has_in:
        if not writable:
            cands.extend(sidecars)
            cands.append(in_dir)
        else:
            best_sc = sidecars[0]
            try:
                if best_sc.stat().st_mtime_ns >= in_dir.stat().st_mtime_ns:
                    cands.extend(sidecars)
                    cands.append(in_dir)
                else:
                    cands.append(in_dir)
                    cands.extend(sidecars)
            except OSError:
                cands.append(in_dir)
                cands.extend(sidecars)
    elif has_in:
        cands.append(in_dir)
    elif sidecars:
        cands.extend(sidecars)
    return cands


def _find_model_receipt(directory):
    cands = _all_model_receipt_candidates(directory)
    if not cands:
        return None
    for cand in cands:
        try:
            doc = json.loads(cand.read_text(encoding="utf-8"))
            if (
                isinstance(doc, dict)
                and _is_valid_revision(doc.get("revision"))
                and isinstance(doc.get("files"), dict)
                and bool(doc["files"])
            ):
                return cand
        except (OSError, ValueError):
            continue
    return cands[0]


def verify_raw(raw, *, fast_verify=False):
    manifest = json.loads((raw / "manifest_sha256.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    entries = files.items() if isinstance(files, dict) else ((None, item) for item in files)
    checked = set()
    to_hash = []
    for key, entry in entries:
        if isinstance(entry, str):
            entry = {"sha256": entry}
        if not isinstance(entry, dict) or "sha256" not in entry or not isinstance(entry["sha256"], str):
            raise ValueError("Invalid manifest entry")
        name = key or next(
            entry[k] for k in ("path", "relpath", "relative_path", "file", "path_in_repo") if k in entry
        )
        rel = Path(str(name).removeprefix("raw_datasets/"))
        if rel.is_absolute() or ".." in rel.parts or rel in checked:
            raise ValueError("Invalid asset path in manifest")
        target = raw / rel
        size = _parse_expected_size(entry)
        observed_size = target.stat().st_size if size is not None or fast_verify else None
        if size is not None and observed_size != size:
            raise ValueError(f"Dataset length mismatch for {rel}")
        checked.add(rel)
        if fast_verify and not target.is_file():
            raise ValueError(f"Dataset asset is not a file: {rel}")
        if not fast_verify or observed_size < _SHA256_MEMO_MIN_BYTES:
            to_hash.append((rel, target, entry["sha256"]))
    with ThreadPoolExecutor(max_workers=8) as ex:
        digests = list(ex.map(lambda item: sha256_file(item[1]), to_hash))
    for (rel, _, exp_sha), got_sha in zip(to_hash, digests):
        if got_sha != exp_sha:
            raise ValueError(f"Dataset checksum mismatch for {rel}")
    _check_required_groups(checked)


def _file_crc32(path):
    import zlib

    crc = 0
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1 << 20):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def _is_macos_archive_junk(filename):
    rel = Path(filename)
    return bool(rel.parts) and (
        rel.parts[0] == "__MACOSX"
        or any(part == "__MACOSX" for part in rel.parts)
        or rel.name == ".DS_Store"
        or rel.name.startswith("._")
    )


def unpack_kitchen(raw, assets):
    for name in ("textures", "fixtures", "generative_textures", "objaverse", "aigen_objs"):
        archive = raw / "robocasa_v02_kitchen_assets" / (name + ".zip")
        dest = assets / "objects" if name in ("objaverse", "aigen_objs") else assets
        ready = dest / name / ".caf_ready"
        if not archive.is_file():
            if ready.is_file() and (dest / name).is_dir() and any(p != ready for p in (dest / name).iterdir()):
                continue
            raise FileNotFoundError(f"Missing kitchen archive {archive} and unpacked assets at {dest / name}")
        archive_sha = sha256_file(archive)
        if ready.is_file() and ready.read_text(encoding="utf-8") == archive_sha:
            with ZipFile(archive) as source:
                intact = all(
                    (dest / item.filename).is_file()
                    and (dest / item.filename).stat().st_size == item.file_size
                    and _file_crc32(dest / item.filename) == (item.CRC & 0xFFFFFFFF)
                    for item in source.infolist()
                    if (not item.is_dir()) and (not _is_macos_archive_junk(item.filename))
                )
            if intact:
                continue
        with ZipFile(archive) as source:
            for item in source.infolist():
                if _is_macos_archive_junk(item.filename):
                    continue
                rel = Path(item.filename)
                if (
                    not rel.parts
                    or rel.parts[0] != name
                    or not (dest / rel).resolve().is_relative_to((dest / name).resolve())
                ):
                    raise ValueError("Unsafe or unexpected kitchen archive layout")
                source.extract(item, dest)
        ready.write_text(archive_sha, encoding="utf-8")


def check_model(directory):
    cfg_p = directory / "config.json"
    if not cfg_p.is_file():
        raise FileNotFoundError(cfg_p)
    try:
        cfg_doc = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid config.json in {directory}") from exc
    if not isinstance(cfg_doc, dict):
        raise ValueError(f"Invalid config.json in {directory}")
    index = directory / "model.safetensors.index.json"
    shards = (
        set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    )
    if not shards or any(
        Path(name).name != name
        or not name.endswith(".safetensors")
        or not (directory / name).is_file()
        or (directory / name).stat().st_size == 0
        for name in shards
    ):
        raise ValueError(f"Incomplete checkpoint in {directory}")
    if shards != {p.name for p in directory.glob("model*.safetensors")}:
        raise ValueError(f"Unexpected shard inventory in {directory}")
    return shards


_OFFLINE_ALLOW_MISSING_RECEIPT = False


def _is_valid_safetensors_file(path, *, exact_payload=False):
    import struct

    if not path.is_file():
        return False
    sz = int(path.stat().st_size)
    if sz <= 16:
        return False
    with path.open("rb") as fh:
        hdr_len = int(struct.unpack("<Q", fh.read(8))[0])
        if hdr_len <= 2 or hdr_len > (64 << 20) or (8 + hdr_len) >= sz:
            return False
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        return False
    data_sz = sz - (8 + hdr_len)
    n_tensors = 0
    data_end = 0
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(v, dict) or "data_offsets" not in v:
            return False
        offs = v["data_offsets"]
        if (not isinstance(offs, list)) or len(offs) != 2:
            return False
        a, b = int(offs[0]), int(offs[1])
        if a < 0 or b < a or b > data_sz:
            return False
        data_end = max(data_end, b)
        n_tensors += 1
    return n_tensors > 0 and (not exact_payload or data_end == data_sz)


def verify_model(directory, repo, api=None, revision=None, *, allow_missing_receipt=False):
    shards = check_model(directory)
    in_dir_receipt, sidecar_receipt = _model_receipt_paths(directory)
    existing_receipt = _find_model_receipt(directory)
    eff_allow_missing = bool(allow_missing_receipt or _OFFLINE_ALLOW_MISSING_RECEIPT)
    if api is None and existing_receipt is None:
        if not eff_allow_missing:
            raise FileNotFoundError(f"Missing verified model SHA-256 receipt for {repo}: {in_dir_receipt}")
        for sname in sorted(shards):
            if not _is_valid_safetensors_file(directory / sname):
                raise ValueError(f"Corrupted safetensors header in {directory / sname}")
        print(
            f"[WARN] Missing verified model SHA-256 receipt for {repo}; offline structural verification passed (set STRICT_MODEL_RECEIPT=1 to require receipt).",
            file=sys.stderr,
            flush=True,
        )
        return
    names = shards | {
        path.name for path in directory.iterdir()
        if path.is_file() and path.suffix in {".json", ".txt", ".model", ".jinja"} and path != in_dir_receipt
    }
    expected = {}
    expected_blob_sha1 = {}
    if api is None:
        saved = json.loads(existing_receipt.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError(f"Model inventory mismatch for {repo}")
        expected = saved.get("files")
        if (
            saved.get("repo") != repo
            or not _is_valid_revision(saved.get("revision"))
            or not isinstance(expected, dict)
            or set(expected) != names
        ):
            raise ValueError(f"Model inventory mismatch for {repo}")
    else:
        if not _is_valid_revision(revision):
            raise ValueError(f"Invalid revision for {repo}: {revision!r}")
        entries = {
            entry.path: entry for entry in api.list_repo_tree(repo, revision=revision, recursive=True, expand=True)
        }
        remote = {
            name for name in entries
            if name.startswith("model") and name.endswith(".safetensors") and "/" not in name
        }
        if shards != remote:
            raise ValueError(f"Remote shard inventory mismatch for {repo}")
        for name in shards:
            lfs = getattr(entries[name], "lfs", None)
            if not lfs:
                raise ValueError(f"Missing LFS identity for {name}")
            expected[name] = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
        prior_files = {}
        for cand_receipt in _all_model_receipt_candidates(directory):
            try:
                prior = json.loads(cand_receipt.read_text(encoding="utf-8"))
                if (
                    isinstance(prior, dict)
                    and prior.get("repo") == repo
                    and prior.get("revision") == revision
                    and isinstance(prior.get("files"), dict)
                ):
                    for k_p, v_p in prior["files"].items():
                        if isinstance(k_p, str) and isinstance(v_p, str) and k_p not in prior_files:
                            prior_files[k_p] = v_p
            except (OSError, ValueError):
                continue
        remote_nonshards = {
            name
            for name in entries
            if "/" not in name
            and Path(name).suffix in {".json", ".txt", ".model", ".jinja"}
            and name != "verified_model_sha256.json"
        }
        missing_remote = remote_nonshards - names
        if missing_remote:
            raise ValueError(f"Missing required model files for {repo}: {sorted(missing_remote)}")
        if prior_files:
            missing_prior = set(prior_files) - names
            if missing_prior:
                raise ValueError(f"Missing model files relative to verified receipt for {repo}: {sorted(missing_prior)}")
        for name in names - shards:
            checked_remote = False
            if name in entries:
                ent = entries[name]
                lfs = getattr(ent, "lfs", None)
                if lfs:
                    expected[name] = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
                    checked_remote = True
                else:
                    for attr in ("blob_id", "oid"):
                        blob_id = getattr(ent, attr, None)
                        if (
                            isinstance(blob_id, str)
                            and len(blob_id) == 40
                            and all(c in "0123456789abcdef" for c in blob_id.lower())
                        ):
                            expected_blob_sha1[name] = blob_id.lower()
                            checked_remote = True
                            break
            if (not checked_remote) and name in prior_files:
                expected[name] = prior_files[name]
    files = {}
    sorted_names = sorted(names)
    with ThreadPoolExecutor(max_workers=4) as ex:
        digests = list(ex.map(lambda n: sha256_file(directory / n), sorted_names))
    for name, digest in zip(sorted_names, digests):
        if name in expected and digest != expected[name]:
            raise ValueError(f"Model checksum mismatch for {repo}/{name}")
        if name in expected_blob_sha1 and _git_blob_sha1(directory / name) != expected_blob_sha1[name]:
            raise ValueError(f"Model checksum mismatch for {repo}/{name}")
        files[name] = digest
    if api is not None:
        writable_dir = _dir_is_writable(directory)
        if writable_dir:
            target_receipt = in_dir_receipt
        elif _dir_is_writable(directory.parent):
            target_receipt = sidecar_receipt
        else:
            raise PermissionError(f"Cannot persist verified model SHA-256 receipt for {repo} under {directory}")
        record = {"repo": repo, "revision": revision, "files": files}
        payload = json.dumps(record, sort_keys=True) + "\n"
        if target_receipt.is_file() and target_receipt.read_text(encoding="utf-8") == payload:
            if writable_dir:
                try:
                    sidecar_receipt.unlink(missing_ok=True)
                except OSError:
                    pass
            return
        tmp = target_receipt.with_name(f".{target_receipt.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(payload, encoding="utf-8", newline="\n")
            os.replace(tmp, target_receipt)
        finally:
            tmp.unlink(missing_ok=True)
        if writable_dir:
            try:
                sidecar_receipt.unlink(missing_ok=True)
            except OSError:
                pass


def _dir_is_writable(path):
    d = Path(path)
    if not d.is_dir():
        return False
    probe = d / f".write_probe.{uuid.uuid4().hex}.tmp"
    try:
        fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _raw_is_complete(raw):
    manifest_p = Path(raw) / "manifest_sha256.json"
    if not manifest_p.is_file():
        return False
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        files = manifest["files"]
        entries = files.items() if isinstance(files, dict) else ((None, item) for item in files)
        checked = set()
        for key, entry in entries:
            if isinstance(entry, str):
                entry = {"sha256": entry}
            if not isinstance(entry, dict):
                return False
            name = key or next(
                entry[k] for k in ("path", "relpath", "relative_path", "file", "path_in_repo") if k in entry
            )
            rel = Path(str(name).removeprefix("raw_datasets/"))
            if rel.is_absolute() or ".." in rel.parts or rel in checked:
                return False
            target = Path(raw) / rel
            if not target.is_file():
                return False
            size = _parse_expected_size(entry)
            if size is not None and target.stat().st_size != size:
                return False
            checked.add(rel)
        if not checked:
            return False
        _check_required_groups(checked)
        return True
    except (OSError, ValueError, KeyError, TypeError, StopIteration, OverflowError):
        return False


def _corrupt_raw_files(raw):
    manifest_p = Path(raw) / "manifest_sha256.json"
    if not manifest_p.is_file():
        return None
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        files = manifest["files"]
        entries = files.items() if isinstance(files, dict) else ((None, item) for item in files)
        checked = set()
        bad = []
        for key, entry in entries:
            if isinstance(entry, str):
                entry = {"sha256": entry}
            if not isinstance(entry, dict) or "sha256" not in entry or not isinstance(entry["sha256"], str):
                return None
            name = key or next(
                entry[k] for k in ("path", "relpath", "relative_path", "file", "path_in_repo") if k in entry
            )
            rel = Path(str(name).removeprefix("raw_datasets/"))
            if rel.is_absolute() or ".." in rel.parts or rel in checked:
                return None
            target = Path(raw) / rel
            size = _parse_expected_size(entry)
            if (
                not target.is_file()
                or (size is not None and target.stat().st_size != size)
                or sha256_file(target) != entry["sha256"]
            ):
                bad.append(rel)
            checked.add(rel)
        _check_required_groups(checked)
        return bad
    except (OSError, ValueError, KeyError, TypeError, StopIteration, OverflowError):
        return None


def _delta_is_verified(delta_raw, *, fast_verify=False):
    if not _raw_is_complete(delta_raw):
        return False
    marker = Path(delta_raw) / ".verified_raw.json"
    manifest_p = Path(delta_raw) / "manifest_sha256.json"
    try:
        if not marker.is_file():
            return False
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            return False
        if saved.get("manifest_sha256") != sha256_file(manifest_p):
            return False
        files_meta = saved.get("files")
        if not isinstance(files_meta, dict) or not files_meta:
            return False
        for rel_s, pair in files_meta.items():
            p = Path(delta_raw) / rel_s
            st = p.stat()
            if [st.st_size, st.st_mtime_ns] != pair:
                return False
        if fast_verify:
            verify_raw(delta_raw, fast_verify=True)
        else:
            verify_raw(delta_raw)
        return True
    except (OSError, ValueError, TypeError):
        return False


def _mark_delta_verified(raw, *, source_mount_manifest_sha=None):
    marker = Path(raw) / ".verified_raw.json"
    manifest_p = Path(raw) / "manifest_sha256.json"
    if not _dir_is_writable(raw) or not manifest_p.is_file():
        return
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    files = manifest["files"]
    entries = files.items() if isinstance(files, dict) else ((None, item) for item in files)
    meta = {}
    for key, entry in entries:
        if isinstance(entry, str):
            entry = {"sha256": entry}
        if not isinstance(entry, dict) or "sha256" not in entry:
            raise ValueError("Invalid manifest entry")
        name = key or next(
            entry[k] for k in ("path", "relpath", "relative_path", "file", "path_in_repo") if k in entry
        )
        rel = Path(str(name).removeprefix("raw_datasets/"))
        st = (Path(raw) / rel).stat()
        meta[rel.as_posix()] = [st.st_size, st.st_mtime_ns]
    doc = {"manifest_sha256": sha256_file(manifest_p), "files": meta}
    if source_mount_manifest_sha is not None:
        doc["source_mount_manifest_sha256"] = str(source_mount_manifest_sha)
    payload = json.dumps(doc, sort_keys=True) + "\n"
    tmp = marker.with_name(f".{marker.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(payload, encoding="utf-8", newline="\n")
        os.replace(tmp, marker)
    finally:
        tmp.unlink(missing_ok=True)


def _delta_supersedes_mount(delta_raw, mount_raw, *, fast_verify=False):
    if not _delta_is_verified(delta_raw, fast_verify=fast_verify):
        return False
    marker = Path(delta_raw) / ".verified_raw.json"
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            return False
        bound_src = saved.get("source_mount_manifest_sha256")
        if not isinstance(bound_src, str):
            return False
        m_man = Path(mount_raw) / "manifest_sha256.json"
        cur_src = sha256_file(m_man) if m_man.is_file() else ""
        return bound_src == cur_src
    except (OSError, ValueError, TypeError):
        return False


def resolve_raw_dir(data_dir, *, fast_verify=False):
    data = Path(data_dir)
    local_raw = dataset_root(data) / "raw_datasets"
    delta_raw = data / "CAF-VLA_delta" / "raw_datasets"
    ordered = (delta_raw, local_raw) if _delta_supersedes_mount(delta_raw, local_raw, fast_verify=fast_verify) else (local_raw, delta_raw)
    complete_candidates = []
    seen = set()
    for cand in ordered:
        try:
            key = cand.resolve()
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        if cand.is_dir() and _raw_is_complete(cand):
            complete_candidates.append(key)
    if len(complete_candidates) == 1:
        return complete_candidates[0]
    for cand in complete_candidates:
        try:
            if fast_verify:
                verify_raw(cand, fast_verify=True)
            else:
                verify_raw(cand)
            return cand
        except (OSError, ValueError, KeyError, TypeError, StopIteration, OverflowError):
            continue
    if complete_candidates:
        return complete_candidates[0]
    return local_raw


def build_assets_provenance(data_dir, raw_dir, *, skip_rua=True, strict=True, skip_raw=False, allow_missing_receipt=False,
                            file_digest=None, check_headers=False, fast_verify=False):
    def size_and_digest(path):
        size = path.stat().st_size
        return size, sha256_file(path) if size < _SHA256_MEMO_MIN_BYTES else None

    file_digest = file_digest or (size_and_digest if fast_verify else sha256_file)
    data = Path(data_dir)
    raw = Path(raw_dir)
    if skip_raw:
        raw_manifest_sha = ""
    else:
        manifest_p = raw / "manifest_sha256.json"
        if manifest_p.is_file():
            if strict:
                if fast_verify:
                    verify_raw(raw, fast_verify=True)
                else:
                    verify_raw(raw)
            raw_manifest_sha = sha256_file(manifest_p)
        elif strict:
            raise FileNotFoundError(manifest_p)
        else:
            raw_manifest_sha = ""
    with ThreadPoolExecutor(max_workers=4) as pool:
        weights = []
        for path in (data / VLACT, data / RESNET):
            if path.is_file():
                weights.append(pool.submit(file_digest, path))
            elif strict:
                raise FileNotFoundError(path)
            else:
                weights.append(None)
        models_prov = _model_provenance(data, skip_rua, strict, allow_missing_receipt, pool, file_digest, check_headers,
                                       fast_verify)
        vlact, resnet = (job.result() if job is not None else "" for job in weights)
    prov = {
        "raw_manifest_sha256": raw_manifest_sha,
        "models": models_prov,
    }
    if fast_verify:
        prov["verification"] = "size_and_metadata"
        prov["weight_file_sizes"] = {}
        for name, result, sha_key in ((VLACT, vlact, "vlact_sha256"), (RESNET, resnet, "resnet_sha256")):
            if result:
                size, digest = result
                prov["weight_file_sizes"][name] = size
                if digest is not None:
                    prov[sha_key] = digest
    else:
        prov.update(vlact_sha256=vlact, resnet_sha256=resnet)
    return prov


def _model_provenance(data, skip_rua, strict, allow_missing_receipt, pool, file_digest, check_headers, fast_verify):
    models_spec = [("Qwen/" + QWEN, data / QWEN)]
    if not skip_rua:
        models_spec.append(("Haodong082399/" + RUA, data / RUA))
    models_prov = {}
    for repo, folder in models_spec:
        in_dir_receipt, _ = _model_receipt_paths(folder)
        receipt = _find_model_receipt(folder)
        if (folder / "config.json").is_file():
            shards = check_model(folder)
            if fast_verify or (check_headers and receipt is None and allow_missing_receipt):
                for name in sorted(shards):
                    if not _is_valid_safetensors_file(folder / name, exact_payload=fast_verify):
                        raise ValueError(f"Corrupted safetensors header in {folder / name}")
            names = shards | {
                p.name for p in folder.iterdir()
                if p.is_file() and p.suffix in {".json", ".txt", ".model", ".jinja"} and p != in_dir_receipt
            }
            sorted_names = sorted(names)
            if (check_headers or fast_verify) and receipt is None and strict and not allow_missing_receipt:
                raise FileNotFoundError(f"Missing verified model SHA-256 receipt for {repo}: {in_dir_receipt}")
            if (check_headers or fast_verify) and receipt is not None:
                before = json.loads(receipt.read_text(encoding="utf-8"))
                if (
                    not isinstance(before, dict)
                    or before.get("repo") != repo
                    or not _is_valid_revision(before.get("revision"))
                    or not isinstance(before.get("files"), dict)
                    or set(before["files"]) != names
                ):
                    raise ValueError(f"Model inventory mismatch for {repo}")
            files = dict(zip(sorted_names, pool.map(file_digest, (folder / n for n in sorted_names))))
            if fast_verify:
                sizes = {name: info[0] for name, info in files.items()}
                digests = {name: info[1] for name, info in files.items() if info[1] is not None}
                entry = {"repo": repo, "revision": "", "file_sizes": sizes, "small_file_sha256": digests}
                if receipt is not None:
                    if any(before["files"][name] != digest for name, digest in digests.items()):
                        raise ValueError(f"Model files differ from verified receipt for {repo}")
                    entry["revision"] = before["revision"]
                    entry["receipt_sha256"] = hashlib.sha256(
                        json.dumps(before, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest()
                models_prov[repo] = entry
                continue
            revision = ""
            if receipt is not None:
                saved = json.loads(receipt.read_text(encoding="utf-8"))
                if (
                    not isinstance(saved, dict)
                    or saved.get("repo") != repo
                    or not _is_valid_revision(saved.get("revision"))
                    or saved.get("files") != files
                ):
                    raise ValueError(f"Model files differ from verified receipt for {repo}")
                revision = str(saved["revision"])
            elif strict and not allow_missing_receipt:
                raise FileNotFoundError(f"Missing verified model SHA-256 receipt for {repo}: {in_dir_receipt}")
            elif strict and allow_missing_receipt:
                print(
                    f"[WARN] Missing verified model SHA-256 receipt for {repo}; using local files hash for provenance.",
                    file=sys.stderr,
                    flush=True,
                )
            files_sha = hashlib.sha256(
                json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            models_prov[repo] = {"repo": repo, "revision": revision, "files_sha256": files_sha}
        elif strict:
            raise FileNotFoundError(folder / "config.json")
        else:
            models_prov[repo] = {"repo": repo, "revision": "", "files_sha256": ""}
    return models_prov


def _model_ready_local(folder, repo, revision):
    if not _is_valid_revision(revision):
        return False
    try:
        shards = check_model(folder)
    except (OSError, ValueError):
        return False
    in_dir_receipt, _ = _model_receipt_paths(folder)
    receipt = _find_model_receipt(folder)
    if receipt is None:
        return not _dir_is_writable(folder)
    try:
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if (
            not isinstance(saved, dict)
            or saved.get("repo") != repo
            or not _is_valid_revision(saved.get("revision"))
            or saved.get("revision") != revision
        ):
            return False
        names = shards | {
            p.name for p in folder.iterdir()
            if p.is_file() and p.suffix in {".json", ".txt", ".model", ".jinja"} and p != in_dir_receipt
        }
        expected = saved.get("files")
        if not isinstance(expected, dict) or set(expected) != names:
            return False
        return all(sha256_file(folder / name) == expected[name] for name in names)
    except (OSError, ValueError):
        return False


def _prepare_data_links(data_dir):
    data = Path(data_dir)
    data.mkdir(parents=True, exist_ok=True)
    parent_data = Path(__file__).resolve().parents[1] / "DATA"
    shared_roots = []
    seen_roots = set()

    def _add_shared_root(cand_root):
        try:
            res = cand_root.resolve()
        except OSError:
            return
        if res.is_dir() and res != data.resolve() and res not in seen_roots:
            seen_roots.add(res)
            shared_roots.append(res)

    _add_shared_root(parent_data)
    for ds_probe in (parent_data / "CAF-VLA", data / "CAF-VLA"):
        if ds_probe.exists():
            try:
                ds_res = ds_probe.resolve()
                _add_shared_root(ds_res.parent)
                _add_shared_root(ds_res.parent.parent)
            except OSError:
                pass
    for shared_name in (QWEN, f".verified_model_sha256.{QWEN}.json", "VLAct_Qwen3_Pretrain", RUA, RESNET, "CAF-VLA", "CAF-VLA_delta", "sam3", "packs_v63", "packs"):
        dst_link = data / shared_name
        src_shared = next((r_dir / shared_name for r_dir in shared_roots if (r_dir / shared_name).exists()), None)
        if dst_link.is_symlink():
            if not dst_link.exists():
                if shared_name == "CAF-VLA" and src_shared is None:
                    continue
                dst_link.unlink(missing_ok=True)
            elif src_shared is not None:
                try:
                    if dst_link.resolve() != src_shared.resolve():
                        dst_link.unlink(missing_ok=True)
                except OSError:
                    dst_link.unlink(missing_ok=True)
        if (not dst_link.exists()) and src_shared is not None:
            try:
                dst_link.symlink_to(src_shared.resolve(), target_is_directory=src_shared.is_dir())
            except OSError:
                pass
    return data


def check_training_asset_snapshot(snapshot, *, stop):
    from scripts.cluster import _retry_control_io

    for path, identity in snapshot.items():
        if stop.is_set():
            raise InterruptedError("Model preparation cancelled")
        if _retry_control_io(lambda: _asset_identity(path.stat()), stop=stop) != identity:
            raise ValueError(f"Verified training asset changed before launch: {path.name}")


def verified_training_assets(
    data_dir, *, prepare_links, stop, snapshot=None, skip_rua=True, prebuilt_inputs=False, verify_small_models=False,
):
    from scripts.cluster import _retry_control_io

    data = _prepare_data_links(data_dir) if prepare_links else Path(data_dir)
    fast_verify = os.environ.get("CAF_FAST_VERIFY", "1").strip() == "1"
    prebuilt_inputs = prebuilt_inputs and fast_verify

    def digest(path):
        start = time.monotonic()
        identity = _retry_control_io(lambda: _asset_identity(path.stat()), stop=stop)
        size = identity[2]
        check_small = not prebuilt_inputs or (verify_small_models and path not in (data / VLACT, data / RESNET))
        if not fast_verify or (check_small and size < _SHA256_MEMO_MIN_BYTES):
            if size >= _SHA256_MEMO_MIN_BYTES:
                print(f"[PERF] phase=asset_digest_start file={path.name}", flush=True)
            result = _retry_control_io(lambda: sha256_file(path, stop=stop), stop=stop)
        else:
            result = None
        if snapshot is not None:
            with _SHA256_LOCK:
                snapshot[path] = identity
        if time.monotonic() - start >= 0.5:
            print(f"[PERF] phase=asset_digest file={path.name} duration_s={time.monotonic() - start:.2f}", flush=True)
        return (size, result) if fast_verify else result

    prov = build_assets_provenance(
        data, data, skip_rua=skip_rua, strict=True, skip_raw=True, check_headers=True,
        allow_missing_receipt=os.environ.get("STRICT_MODEL_RECEIPT", "0").strip() != "1",
        file_digest=digest, fast_verify=fast_verify,
    )
    for name, path, key, expected in (
        ("VLAct", VLACT, "vlact_sha256", VLACT_SHA256),
        ("ResNet-18", RESNET, "resnet_sha256", RESNET_SHA256),
    ):
        if fast_verify and not prov["weight_file_sizes"][path]:
            raise ValueError(f"{name} checkpoint is empty")
        if key in prov and prov[key] != expected:
            raise ValueError(f"{name} SHA-256 mismatch")
    if prebuilt_inputs:
        prov["prebuilt_inputs"] = True
        prov.pop("resnet_sha256", None)
        prov["resnet_expected_sha256"] = RESNET_SHA256
    return prov


def download_assets(data_dir, include_sam3=False, skip_rua=False, offline=False, kitchen=None, skip_raw=False):
    data = _prepare_data_links(data_dir)
    fast_verify = offline and os.environ.get("CAF_FAST_VERIFY", "0").strip() == "1"
    dataset = dataset_root(data)
    pre_mount_man = dataset / "raw_datasets/manifest_sha256.json"
    pre_mount_sha = sha256_file(pre_mount_man) if not skip_raw and pre_mount_man.is_file() else ""
    if not skip_raw or kitchen:
        raw = resolve_raw_dir(data, fast_verify=True) if fast_verify else resolve_raw_dir(data)
    else:
        raw = dataset / "benchmarks/robocasa_mimicgen"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    models = [("Qwen/" + QWEN, data / QWEN)]
    if not skip_rua:
        models.append(("Haodong082399/" + RUA, data / RUA))
    api = None
    revisions = {}
    wrote_delta = False
    if not offline:
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi()

        def fetch(repo_id, folder, **kwargs):
            snapshot_download(repo_id=repo_id, local_dir=str(folder), max_workers=6, **kwargs)

        if (not skip_raw) and (not _raw_is_complete(raw)):
            if not hasattr(api, "dataset_info"):
                raise ValueError(f"Cannot resolve dataset revision for {DATASET}")
            init_ds_rev = getattr(api.dataset_info(DATASET), "sha", None)
            if not _is_valid_revision(init_ds_rev):
                raise ValueError(f"Missing dataset revision for {DATASET}")
            target_ds = dataset
            if target_ds.exists() and not _dir_is_writable(target_ds):
                target_ds = data / "CAF-VLA_delta"
                wrote_delta = True
            fetch(
                DATASET,
                target_ds,
                repo_type="dataset",
                allow_patterns=["raw_datasets/**"],
                revision=init_ds_rev,
            )
            raw = target_ds / "raw_datasets"
        for repo, folder in models:
            revision = api.model_info(repo).sha
            if not _is_valid_revision(revision):
                raise ValueError(f"Missing model revision for {repo}")
            revisions[repo] = revision
            if not _model_ready_local(folder, repo, revision):
                if folder.is_symlink() and not _dir_is_writable(folder):
                    folder.unlink(missing_ok=True)
                if folder.exists() and not _dir_is_writable(folder):
                    continue
                fetch(repo, folder, revision=revision)
        vlact_file = data / VLACT
        if not (vlact_file.is_file() and sha256_file(vlact_file) == VLACT_SHA256):
            vlact_root = data / "VLAct_Qwen3_Pretrain"
            if vlact_root.is_symlink() and not _dir_is_writable(vlact_root):
                vlact_root.unlink(missing_ok=True)
            fetch(
                "StarVLA/VLAct_Qwen3_Pretrain",
                vlact_root,
                allow_patterns=["checkpoints/steps_100000_pytorch_model.pt"],
            )
        if include_sam3:
            try:
                fetch("facebook/sam3", data / "sam3", allow_patterns=["sam3.pt"])
            except Exception as exc:
                if (
                    getattr(getattr(exc, "response", None), "status_code", None) not in (401, 403)
                    and type(exc).__name__ != "GatedRepoError"
                ):
                    raise
                print(
                    "SAM3 access denied. Accept the license at https://huggingface.co/facebook/sam3 "
                    "and retry with authorized HF_TOKEN for Track C. Main benchmarks can proceed.",
                    file=sys.stderr,
                )
        if not (data / RESNET).exists():
            from torch.hub import download_url_to_file

            download_url_to_file(
                "https://download.pytorch.org/models/" + RESNET, str(data / RESNET), hash_prefix="f37072fd"
            )
    if not skip_raw:
        try:
            if fast_verify:
                verify_raw(raw, fast_verify=True)
            else:
                verify_raw(raw)
        except (ValueError, FileNotFoundError):
            if offline:
                raise
            bad = _corrupt_raw_files(raw)
            can_patch = (
                bool(bad)
                and _dir_is_writable(raw)
                and (raw.parent / "raw_datasets").resolve() == raw.resolve()
                and all(_dir_is_writable((raw / rel).parent) for rel in bad)
            )
            if not hasattr(api, "dataset_info"):
                raise ValueError(f"Cannot resolve dataset revision for {DATASET}")
            ds_rev = getattr(api.dataset_info(DATASET), "sha", None)
            if not _is_valid_revision(ds_rev):
                raise ValueError(f"Missing dataset revision for {DATASET}")
            if can_patch:
                import shutil

                stage_ds = data / f".raw_heal_{uuid.uuid4().hex}"
                try:
                    fetch(
                        DATASET,
                        stage_ds,
                        repo_type="dataset",
                        allow_patterns=[f"raw_datasets/{p.as_posix()}" for p in bad],
                        force_download=True,
                        revision=ds_rev,
                    )
                    manifest = json.loads((raw / "manifest_sha256.json").read_text(encoding="utf-8"))
                    files_m = manifest["files"]
                    entries_m = files_m.items() if isinstance(files_m, dict) else ((None, item) for item in files_m)
                    expected_shas = {}
                    for k_m, ent_m in entries_m:
                        if isinstance(ent_m, str):
                            ent_m = {"sha256": ent_m}
                        nm = k_m or next(
                            ent_m[k] for k in ("path", "relpath", "relative_path", "file", "path_in_repo") if k in ent_m
                        )
                        expected_shas[Path(str(nm).removeprefix("raw_datasets/"))] = ent_m["sha256"]
                    staged_raw = stage_ds / "raw_datasets"
                    for rel in bad:
                        src_f = staged_raw / rel
                        if not src_f.is_file() or sha256_file(src_f) != expected_shas.get(rel):
                            raise ValueError(f"Healed dataset checksum mismatch for {rel}")
                    for rel in bad:
                        dst_f = raw / rel
                        tmp_f = dst_f.with_name(f".{dst_f.name}.{uuid.uuid4().hex}.tmp")
                        try:
                            shutil.copyfile(staged_raw / rel, tmp_f)
                            os.replace(tmp_f, dst_f)
                        finally:
                            tmp_f.unlink(missing_ok=True)
                finally:
                    shutil.rmtree(stage_ds, ignore_errors=True)
            else:
                target_ds = data / "CAF-VLA_delta"
                fetch(
                    DATASET,
                    target_ds,
                    repo_type="dataset",
                    allow_patterns=["raw_datasets/**"],
                    force_download=True,
                    revision=ds_rev,
                )
                raw = target_ds / "raw_datasets"
                wrote_delta = True
            verify_raw(raw)
        if (not offline) and wrote_delta and raw.resolve() == (data / "CAF-VLA_delta" / "raw_datasets").resolve():
            _mark_delta_verified(raw, source_mount_manifest_sha=pre_mount_sha)
        elif (not offline) and (not wrote_delta) and raw.resolve() == (dataset / "raw_datasets").resolve():
            if (data / "CAF-VLA").is_symlink() and dataset_root(data) != dataset:
                raise ValueError("Dataset mount changed during asset preparation; retry to verify current mount")
            stale_delta_marker = data / "CAF-VLA_delta" / "raw_datasets" / ".verified_raw.json"
            if stale_delta_marker.is_file() and _dir_is_writable(stale_delta_marker.parent):
                try:
                    stale_delta_marker.unlink(missing_ok=True)
                except OSError:
                    pass
    if fast_verify:
        verified_training_assets(data, prepare_links=False, stop=threading.Event(), skip_rua=skip_rua)
    else:
        if sha256_file(data / VLACT) != VLACT_SHA256:
            raise ValueError("VLAct SHA-256 mismatch")
        if sha256_file(data / RESNET) != RESNET_SHA256:
            raise ValueError("ResNet-18 checksum mismatch")
        global _OFFLINE_ALLOW_MISSING_RECEIPT
        prev_allow = _OFFLINE_ALLOW_MISSING_RECEIPT
        _OFFLINE_ALLOW_MISSING_RECEIPT = bool(offline and os.environ.get("STRICT_MODEL_RECEIPT", "0").strip() != "1")
        try:
            for repo, folder in models:
                verify_model(folder, repo, api, revisions.get(repo))
        finally:
            _OFFLINE_ALLOW_MISSING_RECEIPT = prev_allow
    if kitchen:
        unpack_kitchen(raw, Path(kitchen))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("DATA"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--skip-rua", action="store_true")
    parser.add_argument("--include-sam3", action="store_true")
    parser.add_argument("--skip-raw", action="store_true")
    parser.add_argument("--kitchen", type=Path)
    args = parser.parse_args()
    try:
        download_assets(**vars(args))
    except Exception as exc:
        from scripts.cluster import redact

        raise SystemExit(redact(f"Asset preparation failed ({type(exc).__name__}): {exc}")) from None


if __name__ == "__main__":
    main()
