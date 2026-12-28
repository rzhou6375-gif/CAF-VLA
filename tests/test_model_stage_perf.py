import errno
import json
import os
import subprocess
from pathlib import Path
from threading import Barrier, Event, Lock
from types import SimpleNamespace

import pytest

from caf_vla import ckpt_io


@pytest.fixture
def resume(tmp_path, monkeypatch):
    nas = tmp_path / "nas-private"
    source = nas / ".resume-2000"
    source.mkdir(parents=True)
    (source / "first.pt").write_bytes(b"first shard")
    (source / "second.pt").write_bytes(b"second shard")
    (source / "resume_meta.json").write_text('{"slot_format_version": 1}', encoding="utf-8")
    cache = tmp_path / "local-private"
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto")
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(nas))
    monkeypatch.delenv("CAF_REQUIRE_NASTK", raising=False)
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    return source, cache


def _ready_path(cache, staged):
    return cache / "meta" / f"{staged.name.rsplit('_', 1)[1]}.ready.json"


@pytest.mark.parametrize("failure", ["spawn", "exit", "size", "timeout"])
def test_optional_nastk_failure_switches_remaining_stage_to_mount(resume, monkeypatch, failure):
    source, cache = resume
    monkeypatch.setenv("CAF_RESUME_STAGE_COPY_WORKERS", "2")
    attempts = []

    def copy(args, timeout_s, stop):
        attempts.append(args[2])
        if failure == "spawn":
            raise OSError(errno.ENOENT, "nastk disappeared")
        (Path(args[3]) / Path(args[2]).name).write_bytes(b"partial")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, timeout_s)
        return 1 if failure == "exit" else 0

    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(ckpt_io, "_run_nastk_copy", copy)
    staged = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False, stop=Event())
    assert len(attempts) == 1
    assert all((staged / p.name).read_bytes() == p.read_bytes() for p in source.iterdir())
    assert not json.loads(_ready_path(cache, staged).read_text())["used_nastk"]
    assert ckpt_io.unpin_ckpt_for_pid(staged)


@pytest.mark.parametrize("cancel", [False, True])
def test_running_nastk_is_killed_and_reaped_on_timeout_or_cancel(monkeypatch, capsys, cancel):
    stop = Event()
    args = ["nastk", "cp", "source", "target"]
    actions = []

    class Child:
        returncode = None

        def wait(self, timeout):
            actions.append(("wait", timeout))
            if actions == [("wait", 0.25)]:
                if cancel:
                    stop.set()
                raise subprocess.TimeoutExpired(args, timeout)
            self.returncode = -9
            return self.returncode

        def kill(self):
            actions.append(("kill",))

    def start(argv, **kwargs):
        assert argv == args
        assert kwargs["stdout"] == subprocess.DEVNULL
        kwargs["stderr"].write(b"relative path rejected, password=synthetic-secret")
        kwargs["stderr"].flush()
        return Child()

    monkeypatch.setattr(ckpt_io.subprocess, "Popen", start)
    monkeypatch.setattr(ckpt_io, "time", SimpleNamespace(monotonic=lambda: 30.0 if actions else 0.0))
    with pytest.raises(InterruptedError if cancel else subprocess.TimeoutExpired):
        ckpt_io._run_nastk_copy(args, 30.0, stop)
    assert actions == [("wait", 0.25), ("kill",), ("wait", 2.0)]
    diagnostic = capsys.readouterr().err
    assert "relative path" in diagnostic
    assert "synthetic-secret" not in diagnostic


def test_nastk_failure_reports_only_safe_diagnostics_from_stderr_prefix(monkeypatch, capsys):
    args = ["nastk", "cp", "source", "target"]

    def run(argv, *, stdout, stderr, timeout):
        assert argv == args and stdout == subprocess.DEVNULL and timeout == 30
        stderr.write(
            b"Permission denied: https://example.invalid/object?Signature=example-secret "
            b"Bearer fake-credential " + b"x" * 200 + b" no space left on device"
        )
        stderr.flush()
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(ckpt_io.subprocess, "run", run)
    assert ckpt_io._run_nastk_copy(args, 30, None) == 1
    diagnostic = capsys.readouterr().err
    assert "permission denied" in diagnostic
    assert "no space left on device" not in diagnostic
    assert "example.invalid" not in diagnostic
    assert "example-secret" not in diagnostic
    assert "fake-credential" not in diagnostic


def test_default_returns_source_without_scanning_and_force_still_stages(resume, monkeypatch):
    source, cache = resume
    monkeypatch.delenv("CAF_STAGE_CKPT", raising=False)
    with monkeypatch.context() as guarded:
        guarded.setattr(ckpt_io, "_collect_files", lambda *args: pytest.fail("collected NAS files"))
        guarded.setattr(ckpt_io, "resolve_nastk_bin", lambda: pytest.fail("resolved nastk"))
        assert ckpt_io.stage_ckpt_for_load(source) == source
        assert not cache.exists()
    staged = ckpt_io.stage_ckpt_for_load(source, force=True, allow_direct_fallback=False, stop=Event())
    assert all((staged / p.name).read_bytes() == p.read_bytes() for p in source.iterdir())
    assert not json.loads(_ready_path(cache, staged).read_text())["used_nastk"]
    assert ckpt_io.unpin_ckpt_for_pid(staged)


def test_required_nastk_still_stages_without_fallback(resume, monkeypatch):
    source, cache = resume
    stop = Event()
    waits = []
    attempts = []
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "1")
    monkeypatch.delenv("CAF_STAGE_CKPT", raising=False)
    monkeypatch.setattr(stop, "wait", waits.append)
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")

    def copy(args, timeout_s, stop):
        attempts.append(args[2])
        return 1

    monkeypatch.setattr(ckpt_io, "_run_nastk_copy", copy)
    with pytest.raises(ckpt_io.CkptStageError, match="nastk cp failed"):
        ckpt_io.stage_ckpt_for_load(source, stop=stop)
    assert attempts == [str(source / "first.pt")] * 3
    assert waits == [1.5, 3.0]
    assert not list((cache / "meta").glob("*.ready.json"))


@pytest.mark.parametrize("failure", ["cancel", "mutation", "commit"])
def test_optional_nastk_preserves_other_staging_errors(resume, monkeypatch, failure):
    source, cache = resume
    stop = Event()
    original = Path.open
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")

    def copy(args, timeout_s, stop):
        src, target = map(Path, args[2:])
        with original(target / src.name, "wb") as out:
            out.write(src.read_bytes())
        if failure == "cancel":
            stop.set()
            return 1
        if failure == "mutation":
            src.write_bytes(b"changed source")
            return 1
        return 0

    def opened(self, mode="r", *args, **kwargs):
        if mode == "wb" and self.parent.name.startswith(".nastk_tmp_"):
            pytest.fail("Unexpected mounted retry")
        return original(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(ckpt_io, "_run_nastk_copy", copy)
    if failure == "commit":
        def replace(src, dst):
            raise OSError(errno.ENOSPC, "local staging disk full")

        monkeypatch.setattr(ckpt_io.os, "replace", replace)
    error = InterruptedError if failure == "cancel" else ckpt_io.CkptStageError
    match = {"cancel": "cancelled", "mutation": "mutated", "commit": "OSError"}[failure]
    with pytest.raises(error, match=match):
        ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False, stop=stop)
    assert not list((cache / "meta").glob("*.ready.json"))


@pytest.mark.parametrize("err", [errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN])
def test_mounted_transient_copy_retries_into_local_cache(resume, monkeypatch, err):
    source, _ = resume
    original = Path.open
    attempts = []
    def opened(self, *args, **kwargs):
        if self == source / "first.pt" and args == ("rb",):
            attempts.append(self)
            if len(attempts) == 1:
                raise OSError(err, "transient read failure")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", opened)
    staged = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False, stop=Event())
    assert len(attempts) == 2 and (staged / "first.pt").read_bytes() == b"first shard"
    assert ckpt_io.unpin_ckpt_for_pid(staged)


def test_cancel_mid_copy_never_publishes_or_falls_back(resume, monkeypatch):
    source, cache = resume
    stop = Event()
    original = ckpt_io.shutil.copystat
    def cancel(*args, **kwargs):
        original(*args, **kwargs)
        stop.set()
    monkeypatch.setattr(ckpt_io.shutil, "copystat", cancel)
    with pytest.raises(InterruptedError, match="cancelled"):
        ckpt_io.stage_ckpt_for_load(source, stop=stop)
    assert not list((cache / "meta").glob("*.ready.json"))
    assert not list((cache / "meta").glob("*.pid.*"))


def test_prepared_resume_pins_existing_snapshot_without_stage_or_allocation(resume, monkeypatch):
    source, cache = resume
    staged = ckpt_io.stage_ckpt_for_load(source)
    ready_path = _ready_path(cache, staged)
    assert "staged_files" not in json.loads(ready_path.read_text(encoding="utf-8"))
    (staged / "first.pt").write_bytes(b"wrong shard")
    with pytest.raises(ckpt_io.CkptStageError, match="active checkpoint"):
        ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    assert ckpt_io.unpin_ckpt_for_pid(staged)
    assert ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False) == staged
    assert (staged / "first.pt").read_bytes() == (source / "first.pt").read_bytes()
    assert len(json.loads(ready_path.read_text(encoding="utf-8"))["staged_files"]) == 3

    def unexpected(*args, **kwargs):
        pytest.fail("Prepared resume reopened NAS or entered the allocation path")

    monkeypatch.setattr(ckpt_io, "_collect_files", unexpected)
    monkeypatch.setattr(ckpt_io, "_pin_cache_hit", unexpected)
    def only_cache_root(path):
        assert Path(path) == cache
        return False

    monkeypatch.setattr(ckpt_io, "is_nas_path", only_cache_root)
    assert ckpt_io.pin_prepared_resume(source, staged, owner_pid=os.getpid()) == staged


def test_prepared_resume_requires_live_owner_and_matching_source(resume):
    source, _ = resume
    staged = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    with pytest.raises(ckpt_io.CkptStageError, match="source"):
        ckpt_io.pin_prepared_resume(source.with_name(".resume-other"), staged, owner_pid=os.getpid())
    assert ckpt_io.unpin_ckpt_for_pid(staged)
    with pytest.raises(ckpt_io.CkptStageError, match="owner pin"):
        ckpt_io.pin_prepared_resume(source, staged, owner_pid=os.getpid())


def test_prepared_resume_rejects_same_size_local_replacement(resume):
    source, _ = resume
    staged = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    victim = staged / "first.pt"
    changed = victim.with_name("modified.pt")
    changed.write_bytes(b"other shard")
    assert changed.stat().st_size == victim.stat().st_size
    os.replace(changed, victim)
    with pytest.raises(ckpt_io.CkptStageError, match="snapshot"):
        ckpt_io.pin_prepared_resume(source, staged, owner_pid=os.getpid())
    with pytest.raises(ckpt_io.CkptStageError, match="active checkpoint"):
        ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    assert ckpt_io.unpin_ckpt_for_pid(staged)
    assert ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False) == staged
    assert victim.read_bytes() == (source / "first.pt").read_bytes()


def test_strict_staging_preserves_default_fallback_but_never_uses_it(resume, monkeypatch):
    source, _ = resume

    def fail(*args, **kwargs):
        raise ckpt_io.CkptStageError("injected staging failure")

    with monkeypatch.context() as scope:
        scope.setattr(ckpt_io, "_stage", fail)
        assert ckpt_io.stage_ckpt_for_load(source) == source
        with pytest.raises(ckpt_io.CkptStageError, match="injected"):
            ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    monkeypatch.setenv("CAF_STAGE_CKPT", "off")
    with pytest.raises(ckpt_io.CkptStageError, match="direct NAS"):
        ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)


def test_resume_copy_workers_are_bounded_and_do_not_reread_nas(resume, monkeypatch, capsys):
    source, _ = resume
    monkeypatch.setenv("CAF_RESUME_STAGE_COPY_WORKERS", "2")
    copied = []
    active = set()
    peak = 0
    guard = Lock()
    both = Barrier(2, timeout=5)

    def copy(src, dst, signature, nastk_bin):
        nonlocal peak
        with guard:
            copied.append(src.name)
            active.add(src.name)
            peak = max(peak, len(active))
        if src.suffix == ".pt":
            both.wait()
        dst.write_bytes(src.read_bytes())
        with guard:
            active.remove(src.name)
        return "test copy"

    def unexpected_hash(path):
        pytest.fail(f"Fresh legacy resume performed extra SHA pass for {Path(path).name}")

    monkeypatch.setattr(ckpt_io, "_copy_one_file", copy)
    monkeypatch.setattr(ckpt_io, "_checkpoint_file_sha256", unexpected_hash)
    staged = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    assert sorted(copied) == ["first.pt", "resume_meta.json", "second.pt"]
    assert peak == 2
    assert (staged / "second.pt").read_bytes() == (source / "second.pt").read_bytes()
    progress = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[CKPT_STAGE][PROGRESS]")]
    assert len(progress) >= 6
    assert all("private" not in line for line in progress)


@pytest.mark.parametrize("mode", ["nastk", "missing", "failed", "shared"])
def test_fresh_local_model_inputs_use_absolute_paths(tmp_path, monkeypatch, mode):
    from scripts import cluster, run_pipeline as pipeline

    source = tmp_path / "nas folder"
    qwen = source / pipeline.QWEN
    vlact = source / pipeline.VLACT
    qwen.mkdir(parents=True)
    vlact.parent.mkdir(parents=True)
    (qwen / "config.json").write_bytes(b"{}")
    (qwen / "model.safetensors").write_bytes(b"qwen")
    vlact.write_bytes(b"vlact")
    calls = []

    def cp(argv, timeout_s, stop):
        binary, command, src, dst = argv
        assert binary == "nastk" and command == "cp"
        assert Path(src).is_absolute() and Path(dst).is_absolute()
        assert Path(dst).is_relative_to(tmp_path) and not Path(dst).is_relative_to(source)
        assert Path(dst).is_dir() and dst.endswith(os.sep)
        output = Path(dst) / Path(src).name
        calls.append(Path(src).name)
        if mode == "failed":
            output.write_bytes(b"x")
            return 1
        output.write_bytes(Path(src).read_bytes())
        return 0

    monkeypatch.delenv("CAF_REQUIRE_NASTK", raising=False)
    cache = tmp_path / "node-cache"
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto" if mode == "shared" else "0")
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None if mode == "missing" else "nastk")
    monkeypatch.setattr(ckpt_io, "_run_nastk_copy", cp)
    if mode != "shared":
        monkeypatch.setattr(ckpt_io, "_key_lock", lambda *a, **kw: pytest.fail("unexpected per-rank lock"))
    monkeypatch.setattr(ckpt_io, "_checkpoint_file_sha256", lambda *a: pytest.fail("unexpected payload SHA"))
    env = dict(CAF_BASE_VLM=str(qwen), CAF_VLACT_CKPT=str(vlact))
    q = SimpleNamespace(env=env, stop=Event())
    env["CAF_SKIP_EGL_ENV"] = "1"
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(source))
    provenance = {"weight_file_sizes": {pipeline.VLACT: 5},
                  "models": {"Qwen/" + pipeline.QWEN: {"file_sizes": {"model.safetensors": 4}}}}
    with pipeline._local_slow_models(q, provenance, tmp_dir=tmp_path):
        assert q.env["CAF_SOURCE_VLM"] == str(qwen)
        assert q.env["CAF_SOURCE_VLACT"] == str(vlact)
        assert q.env is not env
        root = Path(q.env["CAF_NODE_MODELS"])
        assert root.is_absolute() and root.parent == tmp_path
        for i in range(8):
            child = cluster.slot_env([str(i)], i, q.env)
            model = ckpt_io.stage_ckpt_for_load(child["CAF_BASE_VLM"])
            weights = ckpt_io.stage_ckpt_for_load(child["CAF_VLACT_CKPT"])
            expected_root = cache if mode == "shared" else root
            assert model.is_relative_to(expected_root) and weights.is_relative_to(expected_root)
            assert (model / "config.json").read_bytes() == b"{}"
            assert (model / "model.safetensors").read_bytes() == b"qwen"
            assert weights.read_bytes() == b"vlact"
        assert sorted(calls) == ([] if mode == "missing" else sorted(["model.safetensors", vlact.name]))
    if mode == "shared":
        with pipeline._local_slow_models(q, provenance, tmp_dir=tmp_path):
            assert Path(q.env["CAF_BASE_VLM"]) == model
            assert Path(q.env["CAF_VLACT_CKPT"]) == weights
        assert sorted(calls) == sorted(["model.safetensors", vlact.name])
    assert q.env is env and vlact.read_bytes() == b"vlact"


def test_fresh_backbone_identity_avoids_vlm_scan_and_preserves_resume(tmp_path, monkeypatch):
    from caf_vla import train_stage1_slow as train

    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    (tmp_path / "config.json").write_bytes(b"{}")
    audit = dict(pretrained_checkpoint=str(checkpoint), pretrained_checkpoint_expected_sha256="a" * 64,
                 loaded_vlm_keys=5, sliced_vocab_keys={}, tied_embeddings=True)
    seen = []
    monkeypatch.setattr(train, "compute_module_state_sha256", lambda model: seen.append(model) or "b" * 64)
    model = object()
    result = train._backbone_identity(model, audit, tmp_path, None, True)
    assert "shared_backbone_sha256" not in result
    assert result["backbone_source_identity"]["vlact_expected_sha256"] == "a" * 64
    meta = tmp_path / "resume_meta.json"
    meta.write_text(json.dumps(result))
    assert train._backbone_identity(model, audit, tmp_path, tmp_path, False) == result
    checkpoint.write_bytes(b"changed size")
    changed = train._backbone_identity(model, audit, tmp_path, tmp_path, True)
    with pytest.raises(ValueError, match="Resume identity mismatch: backbone_source_identity"):
        train._validate_resume_for_load(tmp_path, tmp_path, changed, world_size=1, no_deepspeed=True,
                                        rank_filter=None, stop_at_step=100)
    assert not seen
    legacy = {"shared_backbone_sha256": "b" * 64}
    meta.write_text(json.dumps(legacy))
    assert train._backbone_identity(model, audit, tmp_path, tmp_path, True) == legacy
    assert train._backbone_identity(model, audit, tmp_path, None, False) == legacy
    assert seen == [model, model]
    meta.write_text(json.dumps(dict(result, **legacy)))
    with pytest.raises(ValueError, match="ambiguous"):
        train._backbone_identity(model, audit, tmp_path, tmp_path, True)
