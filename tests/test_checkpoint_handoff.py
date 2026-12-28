import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from caf_vla import ckpt_io
from scripts import cluster


@pytest.fixture
def cache_setup(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    nas.mkdir()
    cache = tmp_path / "cache"
    monkeypatch.setattr(cluster, "ROOT", tmp_path)
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto")
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "0")
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("CAF_OVERRIDE_DEFAULT_NAS", "1")
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("HOME", str(nas))
    monkeypatch.setenv("USERPROFILE", str(nas))
    monkeypatch.delenv("CAF_PREPARED_INPUTS", raising=False)
    monkeypatch.delenv("CAF_DIRECT_INPUTS", raising=False)
    env = dict(os.environ, CAF_LOCAL_FAST_TRAIN="1",
               PYTHONPATH=str(Path(ckpt_io.__file__).resolve().parents[1]))
    return SimpleNamespace(nas=nas, cache=cache, env=env)


def child_command(module, args, code="pass", *extra):
    return SimpleNamespace(venv="train", module=module, args=args, ranks=1,
                           argv=lambda env: [sys.executable, "-B", "-c", code, *args, *extra])


def launch_pin(cache, local):
    entry = Path(local).relative_to(cache / "entries").parts[0]
    return cache / "meta" / f"{entry.rsplit('_', 1)[-1]}.pid.launch.{os.getpid()}"


def test_prepares_every_weight_input_before_spawn_without_rewriting_cli(tmp_path, monkeypatch, cache_setup):
    nas, cache, env = cache_setup.nas, cache_setup.cache, cache_setup.env
    for name in ("a", "b", "fast", "cache", "ref", "rua", "sam", "init", "output"):
        (nas / name).write_text(name, encoding="ascii")
    (nas / "folder").mkdir()
    (tmp_path / "local").write_bytes(b"local")
    args = ("--slow_ckpt", "nas/a", "~/b", "nas/../nas/a", "nas/missing", "nas/folder", "local", "--fast_ckpt=nas/fast",
            "--ckpt_path", "~/cache", "--reference_fast", "nas/ref", "--rua_ckpt", "nas/rua",
            "--sam3_ckpt", "nas/sam", "--init_action_head_ckpt", "nas/init", "--out_pt", "nas/output")
    expected_names = ("a", "b", "fast", "cache", "ref", "rua", "sam")
    expected_sources = [str(nas / name) for name in expected_names]
    env = dict(env, CAF_DIRECT_INPUTS=json.dumps(expected_sources[:1]))
    staged = []
    original_stage = ckpt_io.stage_ckpt_for_load
    original_popen = cluster.subprocess.Popen
    cancelled = threading.Event()

    def stage(path, *, allow_direct_fallback, stop):
        assert allow_direct_fallback is True
        assert stop is cancelled
        staged.append(str(path))
        return original_stage(path, allow_direct_fallback=allow_direct_fallback, stop=stop)

    def popen(argv, **kwargs):
        assert tuple(argv[4:]) == args
        mapping = json.loads(kwargs["env"]["CAF_PREPARED_INPUTS"])
        assert list(mapping) == staged == expected_sources
        assert all(launch_pin(cache, local).is_file() for local in mapping.values())
        assert "CAF_DIRECT_INPUTS" not in kwargs["env"]
        return original_popen(argv, **kwargs)

    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", stage)
    monkeypatch.setattr(cluster.subprocess, "Popen", popen)
    code = """
import json, os
from pathlib import Path
from caf_vla import ckpt_io
paths = json.loads(os.environ['CAF_PREPARED_INPUTS'])
for source, local in paths.items():
    staged = ckpt_io.stage_ckpt_for_load(source)
    assert staged == Path(local)
    assert staged.read_text() == Path(source).name
"""
    cmd = child_command("caf_vla.spindle", args, code)
    cluster.run_streaming(cmd, env, tmp_path / "child.log", cancelled)
    assert not list((cache / "meta").glob("*.pid.launch.*"))
    assert "CAF_PREPARED_INPUTS" not in env


@pytest.mark.parametrize(
    "module,args,stage_mode",
    [
        ("test.spindle", ("--slow_ckpt", "nas/weights", "--offline_pack_only"), "auto"),
        ("caf_vla.cache_builder", ("--mode=stitch_2fold", "--ckpt_path", "nas/weights"), "auto"),
        ("caf_vla.eval_parallel", ("--slow_ckpt", "nas/weights"), "off"),
    ],
)
def test_skips_unneeded_preparation(tmp_path, monkeypatch, cache_setup, module, args, stage_mode):
    (cache_setup.nas / "weights").write_bytes(b"ckpt")
    env = dict(cache_setup.env, CAF_STAGE_CKPT=stage_mode, CAF_PREPARED_INPUTS="unverified")
    stage = Mock(side_effect=AssertionError("unexpected prelaunch copy"))
    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", stage)
    cmd = child_command(module, args, "import os; assert 'CAF_PREPARED_INPUTS' not in os.environ")
    cluster.run_streaming(cmd, env, tmp_path / "skip.log", threading.Event())
    stage.assert_not_called()


@pytest.mark.parametrize("also_prepared,valid_inherited", [(False, True), (True, True), (False, False)])
def test_direct_fallback_skips_child_retry_and_preserves_inherited_paths(
    tmp_path, monkeypatch, cache_setup, also_prepared, valid_inherited,
):
    nas, env = cache_setup.nas, cache_setup.env
    direct = nas / "direct"
    inherited = nas / "model"
    prepared = nas / "prepared"
    for source in (direct, inherited, prepared):
        source.write_text(source.name, encoding="ascii")
    inherited_paths = [str(inherited), *((str(prepared),) if also_prepared else ())]
    env = dict(env, CAF_DIRECT_INPUTS=json.dumps(inherited_paths) if valid_inherited else "malformed")
    original_stage = ckpt_io._stage

    def stage(path, **kwargs):
        if path == direct:
            raise ckpt_io.CkptStageError("synthetic failed NAS copy")
        return original_stage(path, **kwargs)

    monkeypatch.setattr(ckpt_io, "_stage", stage)
    args = ("--slow_ckpt", str(direct), *((str(prepared),) if also_prepared else ()))
    code = """
import json, os, sys
from pathlib import Path
from caf_vla import ckpt_io
original = ckpt_io._stage
def stage(path, **kwargs):
    assert not ckpt_io.is_nas_path(path), path
    return original(path, **kwargs)
ckpt_io._stage = stage
inputs = json.loads(os.environ['CAF_DIRECT_INPUTS'])
assert inputs == json.loads(sys.argv[-1])
for path in inputs:
    assert ckpt_io.stage_ckpt_for_load(path) == Path(path).resolve()
if len(sys.argv) > 4:
    paths = json.loads(os.environ['CAF_PREPARED_INPUTS'])
    assert paths == {sys.argv[3]: str(ckpt_io.stage_ckpt_for_load(sys.argv[3]))}
else:
    assert 'CAF_PREPARED_INPUTS' not in os.environ
"""
    expected = [str(inherited), str(direct)] if valid_inherited else [str(direct)]
    cluster.run_streaming(child_command("caf_vla.spindle", args, code, json.dumps(expected)),
                          env, tmp_path / "fallback.log", threading.Event())


def test_required_nastk_blocks_launch_after_failed_copy(tmp_path, monkeypatch, cache_setup):
    source = cache_setup.nas / "weights"
    source.write_bytes(b"ckpt")
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "1")
    spawn = Mock(side_effect=AssertionError("spawned without required nastk"))
    stage = Mock(wraps=ckpt_io.stage_ckpt_for_load)
    monkeypatch.setattr(cluster.subprocess, "Popen", spawn)
    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", stage)
    env = dict(cache_setup.env, CAF_REQUIRE_NASTK="1")
    cancelled = threading.Event()
    with pytest.raises(ckpt_io.CkptStageError, match="nastk binary not found"):
        cluster.run_streaming(child_command("caf_vla.spindle", ("--slow_ckpt", str(source))),
                              env, tmp_path / "strict.log", cancelled)
    stage.assert_called_once_with(source, allow_direct_fallback=False, stop=cancelled)
    spawn.assert_not_called()


@pytest.mark.parametrize("error", [OSError, RuntimeError])
@pytest.mark.parametrize("required", [False, True])
def test_unresolvable_input_only_blocks_required_preparation(tmp_path, monkeypatch, cache_setup, error, required):
    source = cache_setup.nas / "weights"
    original = Path.resolve

    def resolve(path, *args, **kwargs):
        if path == source:
            raise error("synthetic path resolution failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    stage = Mock(side_effect=AssertionError("unexpected prelaunch copy"))
    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", stage)
    env = dict(cache_setup.env, CAF_REQUIRE_NASTK="1" if required else "0")
    cmd = child_command("caf_vla.spindle", ("--slow_ckpt", str(source)))
    if required:
        with pytest.raises(error, match="synthetic path resolution failure"):
            cluster.run_streaming(cmd, env, tmp_path / "strict_path.log", threading.Event())
    else:
        cluster.run_streaming(cmd, env, tmp_path / "optional_path.log", threading.Event())
    stage.assert_not_called()


@pytest.mark.parametrize("cancel_at", ["before", "copy", "argv"])
def test_dispatch_cancel_before_spawn_releases_any_launch_pin(tmp_path, monkeypatch, cache_setup, cancel_at):
    source = cache_setup.nas / "weights"
    source.write_bytes(b"ckpt")
    cancelled = threading.Event()
    spawn = Mock(side_effect=AssertionError("spawned after dispatch cancel"))
    original_stage = ckpt_io.stage_ckpt_for_load
    calls = []

    def stage(path, **kwargs):
        calls.append(path)
        result = original_stage(path, **kwargs)
        if cancel_at == "copy":
            cancelled.set()
        return result

    def argv(env):
        if cancel_at == "argv":
            cancelled.set()
        return [sys.executable, "-B", "-c", "pass"]

    if cancel_at == "before":
        cancelled.set()
    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", stage)
    monkeypatch.setattr(cluster.subprocess, "Popen", spawn)
    cmd = child_command("caf_vla.spindle", ("--slow_ckpt", str(source)))
    cmd.argv = argv
    with pytest.raises(InterruptedError):
        cluster.run_streaming(cmd, cache_setup.env, tmp_path / "cancel.log", cancelled)
    assert calls == ([] if cancel_at == "before" else [source])
    assert not list((cache_setup.cache / "meta").glob("*.pid.launch.*"))
    spawn.assert_not_called()


def test_spawn_failure_releases_launch_pin_and_preserves_ordinary_pin(tmp_path, monkeypatch, cache_setup):
    source = cache_setup.nas / "weights"
    source.write_bytes(b"ckpt")
    local = ckpt_io.stage_ckpt_for_load(source)
    pin = launch_pin(cache_setup.cache, local)

    def spawn(*args, **kwargs):
        assert pin.is_file()
        raise OSError("synthetic spawn failure")

    monkeypatch.setattr(cluster.subprocess, "Popen", spawn)
    cmd = child_command("caf_vla.spindle", ("--slow_ckpt", str(source)))
    with pytest.raises(OSError, match="synthetic spawn failure"):
        cluster.run_streaming(cmd, cache_setup.env, tmp_path / "failure.log", threading.Event())
    assert not pin.exists()
    assert ckpt_io.prune_unpinned_cache() == (0, 0)
    assert ckpt_io.unpin_ckpt_for_pid(local)
    assert ckpt_io.prune_unpinned_cache() == (1, 4)


@pytest.mark.parametrize("pause_second_stage", [False, True])
def test_shared_pin_survives_other_child_exit_and_dispatch_cancel(
    tmp_path, monkeypatch, cache_setup, pause_second_stage,
):
    source = cache_setup.nas / "weights"
    source.write_bytes(b"weights")
    first_stop, second_stop = threading.Event(), threading.Event()
    first_release, second_release = tmp_path / "first.release", tmp_path / "second.release"
    first_spawn, second_spawn = threading.Event(), threading.Event()
    second_pinned, second_continue = threading.Event(), threading.Event()
    original_stage = ckpt_io.stage_ckpt_for_load
    original_popen = cluster.subprocess.Popen
    local_paths = []

    def stage(path, *, allow_direct_fallback, stop):
        local = original_stage(path, allow_direct_fallback=allow_direct_fallback, stop=stop)
        local_paths.append(local)
        if stop is second_stop:
            second_pinned.set()
            if pause_second_stage:
                assert second_continue.wait(10)
        return local

    def spawn(argv, **kwargs):
        child = original_popen(argv, **kwargs)
        if argv[-1] == str(first_release):
            first_spawn.set()
        else:
            second_stop.set()
            second_spawn.set()
        return child

    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", stage)
    monkeypatch.setattr(cluster.subprocess, "Popen", spawn)
    code = """
import json, os, sys, time
from pathlib import Path
deadline = time.monotonic() + 15
while not Path(sys.argv[-1]).exists():
    assert time.monotonic() < deadline
    time.sleep(.01)
paths = json.loads(os.environ['CAF_PREPARED_INPUTS'])
assert Path(paths[str(Path(sys.argv[2]).resolve())]).read_bytes() == b'weights'
print('finished', flush=True)
"""

    def run(log, stop, release):
        cmd = child_command("caf_vla.spindle", ("--slow_ckpt", "nas/weights"), code, str(release))
        cluster.run_streaming(cmd, cache_setup.env, log, stop)

    first_log, second_log = tmp_path / "first.log", tmp_path / "second.log"
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run, first_log, first_stop, first_release)
        try:
            assert first_spawn.wait(5)
            first_stop.set()
            second = pool.submit(run, second_log, second_stop, second_release)
            assert second_pinned.wait(5)
            if pause_second_stage:
                assert not second_spawn.is_set()
            else:
                assert second_spawn.wait(5)
            first_release.touch()
            first.result(timeout=5)
            assert first_log.read_text().strip() == "finished"
            assert local_paths[0] == local_paths[1]
            pin = launch_pin(cache_setup.cache, local_paths[0])
            assert pin.is_file()
            assert ckpt_io.prune_unpinned_cache() == (0, 0)
            second_continue.set()
            assert second_spawn.wait(5)
            assert pin.is_file()
            second_release.touch()
            second.result(timeout=5)
            assert second_log.read_text().strip() == "finished"
            assert not pin.exists()
            assert ckpt_io.prune_unpinned_cache() == (1, 7)
        finally:
            first_release.touch()
            second_release.touch()
            second_continue.set()
