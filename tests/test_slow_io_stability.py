"""CPU fault injection for Slow checkpoint validation without model imports."""

import ast
from collections import Counter
from contextlib import nullcontext
import errno
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import random
import re
import shutil
import socket
import stat
import struct
import sys
from types import SimpleNamespace
import uuid
import zipfile

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'caf_vla/train_stage1_slow.py'
HASH_SOURCE = ROOT / 'scripts/init_action_head.py'


@pytest.fixture
def slow(monkeypatch):
    functions = {
        "_append_jsonl_resilient",
        "_file_sha256",
        "_is_checkpoint_artifact_name",
        "_is_real_path",
        "_did_replace_receipt",
        "_load_resume_payload",
        "_lstat_or_none",
        "_max_logged_step",
        "_managed_resume_target",
        "_publish_training_completion",
        "_read_zip_pt_archive",
        "_rank_owns_slot_file",
        "_remove_empty_resume_dir",
        "_retire_slot",
        "_retire_interrupted_saves",
        "_retry_resume_io",
        "_retry_resume_read",
        "_gather_resume_values",
        "_validate_resume_for_load",
        "_select_validated_resume",
        "_sync_rank_error",
        "_sync_dir",
        "_sync_file",
        "_slot_has_meta_or_unknown",
        "_transient_cleanup_error",
        "_verify_complete_resume_manifest",
        "_validate_resume_slot_files",
        "_verify_rng_pkl",
        "_verify_safetensors_header",
        "_verify_scheduler_pkl",
        "_verify_zip_pt_archive",
        "_warn_resume_cleanup",
        "_write_resume_text",
        "discard_resume",
        "discover_resume_state",
        "durable_replace",
        "publish_resume",
        "retire_interrupted_saves",
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    scope = dict(globals(), retry_delays=[])
    scope["time"] = SimpleNamespace(sleep=scope["retry_delays"].append)
    scope["dist"] = SimpleNamespace(is_initialized=lambda: False)
    for source in (SOURCE, HASH_SOURCE):
        parsed = ast.parse(source.read_text(encoding="utf-8"))
        nodes = [
            node for node in parsed.body
            if (isinstance(node, ast.FunctionDef) and node.name in functions)
            or (isinstance(node, ast.ClassDef) and node.name in {"_ZipSeekError", "_CheckpointZipReader", "_UnreadableResumeLink"})
            or (isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in {
                    "_RESUME_IO_ERRNOS", "_RESUME_IO_ATTEMPTS", "_RESUME_STAGING_MARKER",
                } for target in node.targets
            ))
            or (isinstance(node, ast.ImportFrom) and node.module == "__future__")
        ]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)
    return scope


def _export_slot(path, *, schedule_state=None):
    tag = path / "pytorch_model"
    tag.mkdir(parents=True)
    (path / "latest").write_text("pytorch_model", encoding="utf-8")
    param = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([param], lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    scheduler.last_epoch = 12
    state = scheduler.state_dict()
    if schedule_state is not None:
        schedule_state(state)
    torch.save(state, path / "custom_checkpoint_0.pkl")
    torch.save({
        "random_state": random.getstate(),
        "numpy_random_seed": np.random.get_state(),
        "torch_manual_seed": torch.get_rng_state(),
    }, path / "random_states_0.pkl")
    torch.save({"module": {"w": torch.ones(4)}}, tag / "mp_rank_00_model_states.pt")
    torch.save({"optimizer_state_dict": {"step": 12}}, tag / "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt")
    files = sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file())
    shas = {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in files}
    meta = {
        "world_size": 1,
        "successful_steps": 12,
        "lr_scheduler_type": "cosine_with_min_lr",
        "slot_files": files,
        "slot_format_version": 2,
        "slot_write_token": path.name.removeprefix(".resume-"),
        "slot_file_sizes": {name: (path / name).stat().st_size for name in files},
        "slot_file_sha256": shas,
        "slot_small_sha256": {name: shas[name] for name in files if "/" not in name},
    }
    (path / "resume_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _strict_validate(slow, slot, meta):
    slow["_validate_resume_slot_files"](
        slot, meta, expected_world_size=1, verify_payloads=True, require_latest=True,
    )


def test_discover_retries_eio_and_checks_every_payload_once(slow, tmp_path, monkeypatch):
    slot = tmp_path / ".resume-good"
    meta = _export_slot(slot)
    slow["_managed_resume_target"] = lambda link, **kwargs: slot
    reads = Counter()
    sha256 = slow["_file_sha256"]
    read_text = Path.read_text
    read_bytes = Path.read_bytes
    # Fail inside zipfile's footer reader, where it wraps the OSError as BadZipFile.
    zip_footer = zipfile._EndRecData

    def read_meta(path, *args, **kwargs):
        if path.name == "resume_meta.json":
            reads["meta"] += 1
            if reads["meta"] == 1:
                raise OSError(errno.EIO, "checkpoint metadata read")
        return read_text(path, *args, **kwargs)

    def hash_read(path):
        name = path.relative_to(slot).as_posix()
        reads[name] += 1
        if name == "latest" and reads[name] == 1:
            raise OSError(errno.EIO, "checkpoint SHA read")
        return sha256(path)

    def read_rng(path):
        if path.name == "random_states_0.pkl":
            reads["rng"] += 1
            if reads["rng"] == 1:
                raise OSError(errno.EIO, "checkpoint RNG read")
        return read_bytes(path)

    def read_zip_footer(handle):
        reads["footer"] += 1
        if reads["footer"] == 1:
            raise OSError(errno.EIO, "checkpoint ZIP read")
        return zip_footer(handle)

    monkeypatch.setattr(Path, "read_text", read_meta)
    monkeypatch.setattr(Path, "read_bytes", read_rng)
    monkeypatch.setattr(zipfile, "_EndRecData", read_zip_footer)
    slow["_file_sha256"] = hash_read

    assert slow["discover_resume_state"](tmp_path, verify_payloads=True) == slot
    assert reads["meta"] == reads["rng"] == 2
    assert reads["footer"] == 3  # Model first attempt, model retry, optimizer.
    assert reads["latest"] == 2
    assert all(reads[name] == 1 for name in meta["slot_files"] if name != "latest")
    assert slow["retry_delays"] == [0.2] * 4


@pytest.mark.parametrize(("failure", "attempts"), [
    (errno.EIO, 5), (errno.ESTALE, 5), (errno.ETIMEDOUT, 5), (errno.EAGAIN, 5), (errno.EACCES, 1),
])
def test_persistent_and_permanent_io_fail_closed(slow, tmp_path, failure, attempts):
    slot = tmp_path / ".resume-good"
    meta = _export_slot(slot)
    calls = []

    def fail(path):
        calls.append(path)
        raise OSError(failure, "unreadable checkpoint")

    slow["_file_sha256"] = fail
    with pytest.raises(OSError, match="unreadable checkpoint") as caught:
        _strict_validate(slow, slot, meta)
    assert caught.value.errno == failure
    assert len(calls) == attempts


def test_conflicting_small_digest_is_rejected(slow, tmp_path):
    slot = tmp_path / ".resume-good"
    meta = _export_slot(slot)
    meta["slot_small_sha256"]["latest"] = "f" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch for latest"):
        _strict_validate(slow, slot, meta)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda state: state.update(lr_lambdas=None),
        lambda state: state.update(lr_lambdas=[]),
        lambda state: state.update(lr_lambdas=["invalid"]),
        lambda state: state.pop("lr_lambdas"),
    ],
)
def test_bad_scheduler_cannot_replace_good_slot(slow, tmp_path, monkeypatch, corrupt):
    old = tmp_path / ".resume-old"
    _export_slot(old)
    invalid = tmp_path / ".resume-new"
    _export_slot(invalid, schedule_state=corrupt)
    link = tmp_path / "resume_state"
    slow["_managed_resume_target"] = lambda path: old
    publication = []
    slow["durable_replace"] = lambda *args: publication.append("replace")
    slow["_retire_slot"] = lambda *args: publication.append("retire")
    monkeypatch.setitem(sys.modules, "scripts.cluster", SimpleNamespace(job_fence=nullcontext))

    with pytest.raises(ValueError, match="LR scheduler lr_lambdas"):
        slow["publish_resume"](invalid, link, verify_payloads=True)
    assert not publication
    assert old.is_dir()


@pytest.mark.parametrize("operation", ["open", "write", "short", "flush", "close"])
def test_log_io_fault_does_not_merge_or_duplicate_rows(slow, tmp_path, operation):
    path = tmp_path / "train_log.jsonl"
    append = slow["_append_jsonl_resilient"]
    pending = []
    append(path, {"step": 1}, pending)

    class BrokenLog:
        def write(self, payload):
            if operation in ("write", "short"):
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(payload[:5])
                if operation == "write":
                    raise OSError(errno.EIO, "log write")
                return 5
            with path.open("a", encoding="utf-8") as stream:
                return stream.write(payload)

        def flush(self):
            if operation == "flush":
                raise OSError(errno.EIO, "log flush")

        def close(self):
            if operation == "close":
                raise OSError(errno.EIO, "log close")

    def refuse_open(*args, **kwargs):
        raise OSError(errno.EIO, "log open")

    slow["open"] = refuse_open if operation == "open" else lambda *args, **kwargs: BrokenLog()
    append(path, {"step": 2}, pending)
    if operation in ("write", "short"):
        # Another failed open and queue eviction still keep the partial row separate.
        slow["open"] = refuse_open
        append(path, {"step": 3}, pending, max_pending=1)
    del slow["open"]
    append(path, {"step": 4}, pending, max_pending=1 if operation in ("write", "short") else 200)

    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.endswith("}")]
    expected = [1, 4] if operation in ("write", "short") else [1, 2, 4]
    assert [record["step"] for record in rows] == expected
    assert slow["_max_logged_step"](tmp_path) == 4
    assert not pending


def test_zip_crc_is_still_checked_when_sha_is_valid(slow, tmp_path):
    slot = tmp_path / ".resume-good"
    meta = _export_slot(slot)
    relative = next(name for name in meta["slot_files"] if name.endswith("optim_states.pt"))
    archive = slot / relative
    data = bytearray(archive.read_bytes())
    with zipfile.ZipFile(archive) as opened:
        member = next(info for info in opened.infolist() if info.filename.endswith(".data/serialization_id"))
    name_size, extra_size = struct.unpack_from("<HH", data, member.header_offset + 26)
    data[member.header_offset + 30 + name_size + extra_size] ^= 1
    archive.write_bytes(data)
    meta["slot_file_sha256"][relative] = hashlib.sha256(data).hexdigest()

    with pytest.raises(ValueError, match="CRC-32"):
        _strict_validate(slow, slot, meta)
    assert not slow["retry_delays"]


@pytest.mark.parametrize("cancel", ["single_eio", "persistent_eio", "requested"])
def test_training_receipt_uses_cancel_fence_and_cleans_temp(slow, monkeypatch, tmp_path, cancel):
    source = HASH_SOURCE.with_name("cluster.py")
    spec = importlib.util.spec_from_file_location("_slow_receipt_test_cluster", source)
    cluster = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, cluster)
    monkeypatch.syspath_prepend(str(source.parent.parent))
    assets_spec = importlib.util.spec_from_file_location("scripts.download_assets", source.with_name("download_assets.py"))
    assets = importlib.util.module_from_spec(assets_spec)
    monkeypatch.setitem(sys.modules, assets_spec.name, assets)
    assets_spec.loader.exec_module(assets)
    spec.loader.exec_module(cluster)
    monkeypatch.setitem(sys.modules, "scripts.cluster", cluster)
    # The module runs the real guards on a local synthetic cancellation path.
    monkeypatch.setenv("CAF_CANCEL_FILE", str(tmp_path / "cancel.json"))
    monkeypatch.delenv("CAF_JOB_LEASE", raising=False)
    monkeypatch.delenv("CAF_SLOW_LEASE", raising=False)
    monkeypatch.setattr(cluster, "time", SimpleNamespace(sleep=lambda delay: None))
    cancel_path = tmp_path / "cancel.json"
    if cancel == "requested":
        cancel_path.write_text("{}", encoding="utf-8")
    checks = 0
    stat_path = Path.stat

    def stat_with_fault(path, *args, **kwargs):
        nonlocal checks
        if path == cancel_path:
            checks += 1
            if cancel == "persistent_eio" or (cancel == "single_eio" and checks == 2):
                raise OSError(errno.EIO, "cancel probe")
        return stat_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_with_fault)
    receipt = tmp_path / "TRAINING_COMPLETE.json"
    receipt.write_text('{"successful_steps": 10}', encoding="utf-8")
    removed = []
    slow["discard_resume"] = lambda folder, *, after_completion: removed.append(folder) if after_completion else pytest.fail()
    if os.name == "nt":
        # Windows rejects fsync on the read-only descriptor used on the training OS.
        slow["_sync_file"] = lambda path: None
    publish = slow["_publish_training_completion"]
    if cancel == "single_eio":
        publish(tmp_path, {"successful_steps": 12})
        assert json.loads(receipt.read_text())["successful_steps"] == 12
        assert removed == [tmp_path]
        assert checks == 3
    else:
        expected = InterruptedError if cancel == "requested" else OSError
        with pytest.raises(expected):
            publish(tmp_path, {"successful_steps": 12})
        assert json.loads(receipt.read_text())["successful_steps"] == 10
        assert not removed
    assert not list(tmp_path.glob(".TRAINING_COMPLETE.json.*.tmp"))


@pytest.mark.parametrize("source_ok, required", [(True, False), (False, False), (True, True)])
def test_same_size_bad_stage_can_only_recover_from_verified_source(slow, tmp_path, monkeypatch, source_ok, required):
    spec = importlib.util.spec_from_file_location("local_stage_test", SOURCE.with_name("ckpt_io.py"))
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    fake_nas = tmp_path / "source"
    source = fake_nas / ".resume-good"
    _export_slot(source)
    receipt = source / "resume_meta.json"
    meta = json.loads(receipt.read_text())
    meta.update(attempted_steps=12, skipped_steps=0, target_type="cmd")
    receipt.write_text(json.dumps(meta), encoding="utf-8")
    cache = tmp_path / "cache"
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(fake_nas))
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto")
    monkeypatch.delenv("CAF_REQUIRE_NASTK", raising=False)
    monkeypatch.setattr(stage, "resolve_nastk_bin", lambda: None)
    reclaimed = []

    def retain_fixture(path, *args, **kwargs):
        assert path.parent == cache / "entries"
        saved = tmp_path / f"reclaimed-{len(reclaimed)}"
        path.rename(saved)
        reclaimed.append(saved)

    monkeypatch.setattr(stage.shutil, "rmtree", retain_fixture)

    def copy(src, dest, signature, nastk):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
        return "nastk cp" if nastk else "test copy"

    monkeypatch.setattr(stage, "_copy_one_file", copy)
    staged = stage.stage_ckpt_for_load(source)
    assert staged != source
    slot_bytes = stage._dir_size_bytes(staged)
    monkeypatch.setattr(stage, "local_cache_cap_gb", lambda *args: slot_bytes / (1024**3))
    disk = shutil.disk_usage(cache)

    def one_slot_free(path):
        used = stage._dir_size_bytes(cache / "entries")
        return disk._replace(free=(2 << 30) + slot_bytes - used)

    monkeypatch.setattr(stage.shutil, "disk_usage", one_slot_free)
    assert stage.stage_ckpt_for_load(source) == staged
    model_path = "pytorch_model/mp_rank_00_model_states.pt"
    original = (source / model_path).read_bytes()
    bad = bytes([original[0] ^ 1]) + original[1:]
    (staged / model_path).write_bytes(bad)
    if not source_ok:
        (source / model_path).write_bytes(bad)
    else:
        assert stage.stage_ckpt_for_load(source) == staged
    if required:
        monkeypatch.setenv("CAF_REQUIRE_NASTK", "1")
    slow["is_nas_path"] = stage.is_nas_path
    slow["reject_staged_resume"] = lambda staged_path, source_path: stage.reject_staged_resume(staged_path, source_path)
    ready = next((cache / "meta").glob("*.ready.json"))
    current_pin = next((cache / "meta").glob(f"*.pid.{os.getpid()}"))
    select = slow["_select_validated_resume"]
    if not source_ok or required:
        with pytest.raises(RuntimeError, match="source resume|CAF_REQUIRE_NASTK"):
            select(source, staged, {"target_type": "cmd"}, world_size=1, rank=0, no_deepspeed=False, stop_at_step=20)
    else:
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            _strict_validate(slow, staged, meta)
        path, recovered = select(source, staged, {"target_type": "cmd"}, world_size=1, rank=0, no_deepspeed=False, stop_at_step=20)
        assert path == source and recovered == meta
        assert stage.stage_ckpt_for_load(source) == source
    assert ready.is_file() is (not source_ok)
    assert current_pin.is_file() and staged.is_dir()
    assert (staged / model_path).read_bytes() == bad
    assert (source / model_path).read_bytes() == (original if source_ok else bad)
    if not source_ok:
        return
    rejected = next((cache / "meta").glob("*.rejected.json"))
    with monkeypatch.context() as disabled:
        disabled.setenv("CAF_STAGE_CKPT", "off")
        with pytest.raises(stage.CkptStageError, match="Rejected local checkpoint entry"):
            stage.stage_ckpt_for_load(staged)
    foreign_pid = os.getpid() + 1
    foreign_pin = current_pin.with_name(current_pin.name.rsplit(".", 1)[0] + f".{foreign_pid}")
    foreign_pin.write_text(json.dumps({"pid": foreign_pid}), encoding="utf-8")
    assert stage.unpin_ckpt_for_pid(staged)
    monkeypatch.setattr(stage, "_pid_is_alive", lambda pid, **kwargs: pid == foreign_pid)
    with pytest.raises(stage.CkptStageError, match="Cannot replace active checkpoint entry"):
        stage.stage_ckpt_for_load(source, force=True)
    assert foreign_pin.exists() and rejected.exists() and (staged / model_path).read_bytes() == bad
    monkeypatch.setattr(stage, "_pid_is_alive", lambda pid, **kwargs: False)
    monkeypatch.setattr(stage, "resolve_nastk_bin", lambda: "test-nastk")

    def corrupt_copy(src, dest, signature, nastk):
        method = copy(src, dest, signature, nastk)
        if src.name == Path(model_path).name:
            dest.write_bytes(bad)
        return method

    monkeypatch.setattr(stage, "_copy_one_file", corrupt_copy)
    with pytest.raises(stage.CkptStageError, match="Rebuilt checkpoint differs from its source"):
        stage.stage_ckpt_for_load(source, force=True)
    assert rejected.exists() and not ready.exists()
    monkeypatch.setattr(stage, "_copy_one_file", copy)
    assert stage.stage_ckpt_for_load(source) == staged
    assert ready.exists() and not rejected.exists()
    assert (staged / model_path).read_bytes() == original
    assert list(staged.parent.iterdir()) == [staged]
    assert len(reclaimed) == 2 and (reclaimed[0] / model_path).read_bytes() == bad
    (staged / "model.safetensors").write_bytes(b"unlisted preferred model")
    (source / "extra").write_bytes(b"unlisted source file")
    for candidate in (staged, source):
        with pytest.raises(RuntimeError, match="differ from the SHA-256 manifest"):
            select(source, candidate, {"target_type": "cmd"}, world_size=1, rank=0, no_deepspeed=False, stop_at_step=20)


def test_direct_legacy_resume_keeps_v1_validation(slow, tmp_path):
    source = tmp_path / ".resume-v1"
    meta = _export_slot(source)
    for key in ("slot_write_token", "slot_file_sizes", "slot_file_sha256"):
        del meta[key]
    meta.update(slot_format_version=1, attempted_steps=12, skipped_steps=0)
    (source / "resume_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert slow["_select_validated_resume"](
        source, source, {}, world_size=1, rank=0, no_deepspeed=False, stop_at_step=20,
    ) == (source, meta)


def test_staged_metadata_cannot_downgrade_v2_validation(slow, tmp_path):
    source = tmp_path / ".resume-v2"
    staged = tmp_path / f"{source.name}_0123456789abcdef0123"
    meta = _export_slot(source)
    meta.update(attempted_steps=12, skipped_steps=0)
    receipt = source / "resume_meta.json"
    receipt.write_text(json.dumps(meta), encoding="utf-8")
    shutil.copytree(source, staged)
    staged_meta = staged / receipt.name
    staged_meta.write_bytes(staged_meta.read_bytes().replace(b'"slot_format_version": 2', b'"slot_format_version": 1'))
    rejected = []
    slow["is_nas_path"] = lambda path: path == source
    slow["reject_staged_resume"] = lambda *args: rejected.append(args)
    assert slow["_select_validated_resume"](
        source, staged, {}, world_size=1, rank=0, no_deepspeed=False, stop_at_step=20,
    ) == (source, meta)
    assert rejected == [(staged, source)]


def test_only_failed_hosts_quarantine_and_all_ranks_use_validated_source(slow, tmp_path):
    source = tmp_path / ".resume-test"
    staged = tmp_path / "staged"
    source_meta = {"world_size": 2, "successful_steps": 12}
    events = []
    slow["is_nas_path"] = lambda path: True
    slow["reject_staged_resume"] = lambda *args: pytest.fail("healthy host quarantined its cache")

    def validate(path, *args, **kwargs):
        events.append((path, kwargs["rank_filter"], kwargs["verify_source"]))
        return source_meta

    def gather(values, value):
        values[0] = value
        if isinstance(value, tuple) and all(isinstance(item, str) for item in value):
            values[1] = (str(source), "second-host", str(staged))
        elif isinstance(value, tuple):
            values[1] = ("SHA-256 mismatch", True, None)
        elif isinstance(value, bool):
            values[1] = True
        elif isinstance(value, dict):
            values[1] = source_meta
        else:
            values[1] = None

    slow["_validate_resume_for_load"] = validate
    slow["dist"] = SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 2, all_gather_object=gather)
    path, meta = slow["_select_validated_resume"](
        source, staged, {}, world_size=2, rank=0, no_deepspeed=False, stop_at_step=20,
    )
    assert path == source and meta == source_meta
    assert events == [(staged, None, False), (source, 0, True)]


@pytest.mark.parametrize("cleanup", ["discard_resume", "retire_interrupted_saves"])
@pytest.mark.parametrize("failure", [errno.EIO, errno.EACCES])
def test_committed_cleanup_distinguishes_transient_and_permission_faults(slow, tmp_path, monkeypatch, capsys, cleanup, failure):
    _local_publication(slow, monkeypatch)
    (tmp_path / "TRAINING_COMPLETE.json").write_text("{}", encoding="utf-8")
    link = tmp_path / "resume_state"
    slot = tmp_path / ".resume-untouched"
    _export_slot(slot)
    lstat = os.lstat
    attempts = []

    def fail_resume(path, *args, **kwargs):
        if Path(path) == link:
            attempts.append(path)
            raise OSError(failure, "cleanup resume link lookup")
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", fail_resume)
    kwargs = {"after_completion": True} if cleanup == "retire_interrupted_saves" else {}
    if failure == errno.EIO:
        slow[cleanup](tmp_path, **kwargs)
        assert "Could not finish resume cleanup after completion" in capsys.readouterr().err
    else:
        with pytest.raises(RuntimeError, match="cleanup resume link lookup"):
            slow[cleanup](tmp_path, **kwargs)
    assert len(attempts) == (5 if failure == errno.EIO else 1)
    assert (slot / "resume_meta.json").is_file()


@pytest.mark.parametrize("persistent", [False, True])
def test_committed_cleanup_retries_unlink_only(slow, tmp_path, monkeypatch, capsys, persistent):
    _local_publication(slow, monkeypatch)
    (tmp_path / "TRAINING_COMPLETE.json").write_text("{}", encoding="utf-8")
    source = tmp_path / ".resume-current"
    source.mkdir()
    receipt = source / "resume_meta.json"
    receipt.write_text('{"slot_files": ["optimizer.bin"]}', encoding="utf-8")
    artifact = source / "optimizer.bin"
    artifact.write_bytes(b"optimizer checkpoint")
    link = tmp_path / "resume_state"
    link.write_text("placeholder", encoding="utf-8")
    slow["_managed_resume_target"] = lambda *args, **kwargs: source
    unlink = Path.unlink
    attempts = []

    def fail_artifact(path, **kwargs):
        if path == artifact:
            attempts.append(path)
            if persistent or len(attempts) < 5:
                raise OSError(errno.ETIMEDOUT, "cleanup artifact unlink")
        return unlink(path, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_artifact)
    slow["discard_resume"](tmp_path)
    assert not link.exists()
    assert len(attempts) == 5
    assert source.exists() is persistent
    assert ("Could not finish resume cleanup after completion" in capsys.readouterr().err) is persistent


def test_corrupt_cleanup_manifest_preserves_resume_link(slow, tmp_path, monkeypatch):
    _local_publication(slow, monkeypatch)
    (tmp_path / "TRAINING_COMPLETE.json").write_text("{}", encoding="utf-8")
    source = tmp_path / ".resume-current"
    source.mkdir()
    (source / "resume_meta.json").write_text('{"slot_files": ["../outside"]}', encoding="utf-8")
    link = tmp_path / "resume_state"
    link.write_text("placeholder", encoding="utf-8")
    slow["_managed_resume_target"] = lambda *args, **kwargs: source
    with pytest.raises(RuntimeError, match="Unsafe resume artifact"):
        slow["discard_resume"](tmp_path)
    assert link.exists() and (source / "resume_meta.json").exists()


@pytest.mark.parametrize("cleanup", ["discard_resume", "retire_interrupted_saves"])
@pytest.mark.parametrize("failure", [errno.ESTALE, errno.EACCES])
def test_cleanup_after_confirmed_publication_handles_receipt_probe(slow, tmp_path, monkeypatch, capsys, cleanup, failure):
    _local_publication(slow, monkeypatch)
    done = tmp_path / "TRAINING_COMPLETE.json"
    done.write_text("{}", encoding="utf-8")
    is_file = Path.is_file
    calls = []

    def fail_probe(path):
        if path == done:
            calls.append(path)
            raise OSError(failure, "completion receipt check")
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", fail_probe)
    if failure == errno.ESTALE:
        slow[cleanup](tmp_path, after_completion=True)
        assert "Could not finish resume cleanup after completion" in capsys.readouterr().err
    else:
        with pytest.raises(OSError, match="completion receipt check"):
            slow[cleanup](tmp_path, after_completion=True)
    assert len(calls) == (5 if failure == errno.ESTALE else 1)


@pytest.mark.parametrize("lost", [False, True])
def test_discard_after_confirmed_publication_distinguishes_transient_fence(slow, tmp_path, monkeypatch, capsys, lost):
    (tmp_path / "TRAINING_COMPLETE.json").write_text("{}", encoding="utf-8")

    class LeaseLost(RuntimeError):
        pass

    def fail_fence():
        if lost:
            raise LeaseLost("lost lease")
        raise OSError(errno.EIO, "cleanup fence retries exhausted")

    monkeypatch.setitem(sys.modules, "scripts.cluster", SimpleNamespace(job_fence=fail_fence))
    if lost:
        with pytest.raises(LeaseLost, match="lost lease"):
            slow["discard_resume"](tmp_path, after_completion=True)
    else:
        slow["discard_resume"](tmp_path, after_completion=True)
        assert "Could not finish resume cleanup after completion" in capsys.readouterr().err


@pytest.mark.parametrize("failure", [errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN])
def test_zip_footer_read_recovers_after_four_failures(slow, tmp_path, monkeypatch, failure):
    checkpoint = tmp_path / "sample.pt"
    torch.save({"weight": torch.ones(2)}, checkpoint)
    read_footer = zipfile._EndRecData
    attempts = []

    def fail_footer(handle):
        attempts.append(handle)
        if len(attempts) < 5:
            raise OSError(failure, "archive footer")
        return read_footer(handle)

    monkeypatch.setattr(zipfile, "_EndRecData", fail_footer)
    slow["_verify_zip_pt_archive"](checkpoint)
    assert len(attempts) == 5


def _local_publication(slow, monkeypatch):
    monkeypatch.setitem(sys.modules, "scripts.cluster", SimpleNamespace(job_fence=nullcontext))
    if os.name == "nt":
        slow["_sync_file"] = lambda path: None


def test_completion_retries_partial_temporary_write(slow, tmp_path, monkeypatch):
    _local_publication(slow, monkeypatch)
    write_text = Path.write_text
    writes = []

    def partial_write(path, payload, *args, **kwargs):
        if path.name.startswith(".TRAINING_COMPLETE.json."):
            writes.append(path)
            if len(writes) < 5:
                write_text(path, payload[:4], *args, **kwargs)
                raise OSError(errno.ESTALE, "partial temporary receipt")
        return write_text(path, payload, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", partial_write)
    slow["discard_resume"] = lambda folder, **kwargs: None
    receipt = {"successful_steps": 12}
    slow["_publish_training_completion"](tmp_path, receipt)
    assert len(writes) == 5 and len(set(writes)) == 1
    assert json.loads((tmp_path / "TRAINING_COMPLETE.json").read_text()) == receipt


@pytest.mark.parametrize("landed", [True, False])
def test_completion_verifies_ambiguous_replace_without_replacing_twice(slow, tmp_path, monkeypatch, landed):
    _local_publication(slow, monkeypatch)
    done = tmp_path / "TRAINING_COMPLETE.json"
    receipt = {"successful_steps": 12}
    done.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    replace = os.replace
    attempted = []

    def ambiguous_replace(source, dest):
        attempted.append(dest)
        if landed:
            replace(source, dest)
        raise OSError(errno.EIO, "ambiguous receipt replacement")

    discarded = []
    monkeypatch.setattr(os, "replace", ambiguous_replace)
    slow["discard_resume"] = lambda folder, *, after_completion: discarded.append(folder) if after_completion else pytest.fail()
    if landed:
        slow["_publish_training_completion"](tmp_path, receipt)
        assert discarded == [tmp_path]
    else:
        with pytest.raises(OSError, match="ambiguous receipt replacement"):
            slow["_publish_training_completion"](tmp_path, receipt)
        assert not discarded
    assert attempted == [done]
    assert not list(tmp_path.glob(".TRAINING_COMPLETE.json.*.tmp"))
