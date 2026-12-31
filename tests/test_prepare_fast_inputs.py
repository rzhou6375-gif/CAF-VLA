import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from caf_vla import ckpt_io, local_features as lf
from scripts import prepare_fast_inputs as prep


TAG = "h100_f8d9769377a6404e8dabfe747e2d59c5_w8p8_retry1"


@pytest.fixture
def offline(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    root = nas / "work_h100"
    data = root / "baselines_data"
    run = nas / f"work_h100_{TAG}" / "baselines_work" / TAG
    (run / "packs").mkdir(parents=True)
    for f in [data / prep.QWEN / "model.safetensors", data / prep.VLACT, data / prep.RESNET]:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"input")
    (run / "contract.json").write_text(json.dumps({"data_dir": str(data.resolve())}))
    wrist = run / "features" / "rc24" / "motion_42" / "wrist.npy"
    wrist.parent.mkdir(parents=True)
    monkeypatch.setenv("WORK_ROOT", str(root))
    monkeypatch.delenv("BASELINE_DATA_DIR", raising=False)
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", "1")
    monkeypatch.setenv("CAF_WRIST_LOCAL_GIB", "164")
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto")
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda _: SimpleNamespace(free=450 << 30))
    monkeypatch.setattr(lf, "_WRIST_MIN", 1)
    monkeypatch.setattr(prep, "_local_disk", lambda fd: True)
    monkeypatch.setattr(prep, "_available_bytes", lambda fd: 450 << 30)
    return root, data, wrist


def publish(path, kind="motion"):
    np.save(path, np.arange(96, dtype=np.uint16).reshape(6, 2, 8))
    path.with_suffix(".json").write_text(json.dumps({"complete": True, "target_type": kind}))


def launch(path):
    cmd = SimpleNamespace(module="caf_vla.train_stage2_fast",
                          args=("--preload_ram", "--deepstack_cache_h5", str(path)))
    pool = lf.WristPool()
    return pool, pool.for_command(cmd, dict(os.environ), path.parent)


def test_unpublished_wrist_keeps_models_and_no_fake_cache(offline, monkeypatch):
    root, data, path = offline
    prep.prepare(root, TAG)
    assert not path.exists()
    monkeypatch.setattr(ckpt_io, "_copy_one_file", lambda *a, **k: pytest.fail("second weight copy"))
    for name in [prep.QWEN, prep.VLACT, prep.RESNET]:
        assert not ckpt_io.is_nas_path(ckpt_io.stage_ckpt_for_load(data / name))


def test_bundle_takes_priority(offline, monkeypatch):
    root, data, path = offline
    bundle = data / "prepared_slow_v1" / prep.QWEN
    bundle.mkdir(parents=True)
    (bundle / "model.safetensors").write_bytes(b"merged")
    monkeypatch.setattr(prep, "verified_bundle", lambda _: (bundle, {}))
    prep.prepare(root, TAG)
    cached = ckpt_io.stage_ckpt_for_load(bundle)
    assert (cached / "model.safetensors").read_bytes() == b"merged"
    assert not list(cached.parent.parent.glob("steps*"))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux local file handoff")
@pytest.mark.parametrize("changed", ["none", "input", "local", "missing", "busy"])
def test_wrist_lifetime_and_never_recopy_in_training(offline, monkeypatch, changed):
    root, data, path = offline
    publish(path)
    prep.prepare(root, TAG)
    local = ckpt_io.stage_ckpt_for_load(path)
    ckpt_io.unpin_ckpt_for_pid(local)
    monkeypatch.setattr(ckpt_io, "_copy_one_file", lambda *a, **k: pytest.fail("unexpected copy"))
    prep.prepare(root, TAG)
    ckpt_io.unpin_ckpt_for_pid(local)
    if changed in ("input", "local"):
        other = root / "other.npy"
        np.save(other, np.zeros((6, 2, 8), dtype=np.uint16))
        other.replace(path if changed == "input" else local)
    if changed == "missing":
        local.unlink()
    if changed == "busy":
        from contextlib import contextmanager

        @contextmanager
        def busy(lock, *, nonblocking):
            assert nonblocking
            yield False
        monkeypatch.setattr(ckpt_io, "_key_lock", busy)
    monkeypatch.setattr(lf, "_reserve_local_features", lambda *a, **kw: None)
    pool, env = launch(path)
    try:
        if changed != "none":
            assert "CAF_PREPARED_WRIST" not in env
            return
        assert lf._WRIST_ENV not in env
        monkeypatch.setenv("CAF_PREPARED_WRIST", env["CAF_PREPARED_WRIST"])
        array, rows = lf.mapped_wrist(path)
        assert rows is None and array.mode == "r" and Path(array.filename) == local
        np.testing.assert_array_equal(array, np.load(path))
        assert list((ckpt_io._local_cache_root() / "meta").glob(f"*.pid.{os.getpid()}"))
        replacement = root / "replacement.npy"
        np.save(replacement, np.zeros_like(array))
        replacement.replace(path)
        current, _ = lf.mapped_wrist(path)
        assert Path(current.filename) == path and not current.any()
    finally:
        pool.close()
    assert not ckpt_io.unpin_ckpt_for_pid(local)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux separate CLI")
def test_two_process_handoff(offline, monkeypatch):
    root, data, path = offline
    publish(path)
    project = Path(__file__).resolve().parents[1]
    setup = """
import runpy
from caf_vla import ckpt_io, local_features
ckpt_io.resolve_nastk_bin = lambda: None
local_features._local_disk = lambda fd: True
local_features._available_bytes = lambda fd: 450 << 30
local_features._WRIST_MIN = 1
runpy.run_module("scripts.prepare_fast_inputs", run_name="__main__")
"""
    subprocess.run([sys.executable, "-B", "-c", setup, "--resume-run", TAG],
                   cwd=project, check=True, timeout=30)
    monkeypatch.setattr(ckpt_io, "_copy_one_file", lambda *a, **kw: pytest.fail("weight restaging"))
    assert not ckpt_io.is_nas_path(ckpt_io.stage_ckpt_for_load(data / prep.QWEN))
    monkeypatch.setattr(lf, "_reserve_local_features", lambda *a, **kw: pytest.fail("double reservation"))
    pool, env = launch(path)
    code = """
import sys
from pathlib import Path
import numpy as np
from caf_vla.local_features import mapped_wrist
source = Path(sys.argv[1])
arr, rows = mapped_wrist(source)
assert rows is None and Path(arr.filename) != source and arr.mode == "r"
np.testing.assert_array_equal(arr, np.load(source))
"""
    try:
        subprocess.run([sys.executable, "-B", "-c", code, str(path)],
                       cwd=project, env=env, check=True, timeout=30)
    finally:
        pool.close()

@pytest.mark.parametrize("why", ["disabled", "small_limit", "low_space", "off", "pending"])
def test_skips_unusable_full_copy(offline, monkeypatch, why):
    root, data, path = offline
    publish(path)
    if why == "pending":
        monkeypatch.setenv("CAF_STAGE_RESUME", "1")
    else:
        (path.parents[3] / "cluster_queue" / "benchmark_train").mkdir(parents=True)
    if why == "off":
        monkeypatch.setenv("CAF_FAST_MMAP_PREFETCH", "0")
    if why == "disabled":
        monkeypatch.setenv("CAF_WRIST_LOCAL_GIB", "0")
    if why == "small_limit":
        monkeypatch.setattr(prep, "wrist_capacity", lambda size, env: size - 1)
    if why == "low_space":
        monkeypatch.setattr(prep, "_available_bytes", lambda fd: 30 << 30)
    staged = []
    monkeypatch.setattr(prep, "stage_ckpt_for_load", lambda p, **kw: staged.append(p))
    prep.prepare(root, TAG)
    assert path not in staged
    assert (data / prep.VLACT in staged) == (why == "pending")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux wrist staging")
def test_prepare_can_rebuild_a_missing_copy(offline):
    root, data, source = offline
    publish(source)
    prep.prepare(root, TAG)
    local = ckpt_io.pin_prepared_wrist(source)
    assert local and ckpt_io.unpin_ckpt_for_pid(local)
    local.unlink()
    prep.prepare(root, TAG)
    assert local.read_bytes() == source.read_bytes()

def test_fast_inputs_prepare_and_pin_selected_hdf5(offline, monkeypatch):
    monkeypatch.setattr(prep, "_has_room", lambda size: True)
    root, _, wrist = offline
    run = wrist.parents[3]
    anchors = [wrist.parent / "anchor.h5", wrist.parent.parent / "cmd_42" / "anchor.h5"]
    inputs = [*anchors, *(run / "packs" / task / "fit_256.hdf5" for task in ("rc24", prep.MG12[0]))]
    for i, path in enumerate(inputs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes([1 + i]) * 10)
    prep.prepare(root, TAG)
    for path in inputs:
        assert ckpt_io.prepared_fast_input(path) == path
    (run / "cluster_queue" / "benchmark_train").mkdir(parents=True)
    prep.prepare(root, TAG)
    monkeypatch.setattr(ckpt_io, "_copy_one_file", lambda *a, **k: pytest.fail("unexpected training copy"))
    for path in inputs:
        local = ckpt_io.prepared_fast_input(path)
        assert local != path and local.read_bytes() == path.read_bytes()
        assert ckpt_io.unpin_ckpt_for_pid(local)
    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", "0")
    assert ckpt_io.prepared_fast_input(anchors[0]) == anchors[0]


@pytest.mark.parametrize("why", ["changed", "local", "missing", "busy"])
def test_fast_hdf5_cold_read_skips_recopier(offline, monkeypatch, why):
    _, _, wrist = offline
    path = wrist.parent / "anchor.h5"
    path.write_bytes(b"original")
    local = ckpt_io.stage_ckpt_for_load(path)
    ckpt_io.unpin_ckpt_for_pid(local)
    if why in ("changed", "local"):
        replacement = path.with_suffix(".new")
        replacement.write_bytes(b"replaced")
        replacement.replace(path if why == "changed" else local)
    elif why == "missing":
        local.unlink()
    else:
        from contextlib import contextmanager

        @contextmanager
        def busy(lock, *, nonblocking):
            assert nonblocking
            yield False

        monkeypatch.setattr(ckpt_io, "_key_lock", busy)
    monkeypatch.setattr(ckpt_io, "_copy_one_file", lambda *a, **k: pytest.fail("unexpected training copy"))
    assert ckpt_io.prepared_fast_input(path) == path


def test_fast_preparation_respects_space_and_small_packs(offline, monkeypatch):
    root, _, wrist = offline
    run = wrist.parents[3]
    (run / "cluster_queue" / "benchmark_train").mkdir(parents=True)
    h5 = run / "packs" / "rc24" / "fit_256.hdf5"
    h5.parent.mkdir(parents=True)
    h5.write_bytes(b"fit")
    rgb = h5.with_name("rgb.npy")
    rgb.write_bytes(b"rgb")
    anchor = wrist.parent / "anchor.h5"
    anchor.write_bytes(b"anchor")
    stages = []
    monkeypatch.setattr(prep, "stage_ckpt_for_load", lambda p, **kw: stages.append(p) or p)
    monkeypatch.setattr(prep, "_has_room", lambda size: False)
    prep.prepare(root, TAG)
    assert not any(p in stages for p in (h5, rgb, anchor))
    monkeypatch.setattr(prep, "_has_room", lambda size: True)
    stat = Path.stat

    def oversized(path, *args, **kwargs):
        info = stat(path, *args, **kwargs)
        if path == h5:
            return SimpleNamespace(st_size=(256 << 20) + 1, st_mode=info.st_mode)
        return info

    monkeypatch.setattr(Path, "stat", oversized)
    prep.prepare(root, TAG)
    assert anchor in stages and h5 not in stages and rgb not in stages


def test_only_pending_mg_features_use_local_inputs(offline, monkeypatch):
    root, data, wrist = offline
    run = wrist.parents[3]
    markers = run / "cluster_queue" / "benchmark_train"
    markers.mkdir(parents=True)
    pending, done = prep.MG12[:2]
    (markers / f"{done}.done").write_text("{}")
    monkeypatch.setattr(prep, "_has_room", lambda size: True)
    for task in (pending, done):
        folder = run / "features" / task / "motion_42"
        folder.mkdir(parents=True)
        (folder / "anchor.h5").write_bytes(b"test")
        publish(folder / "wrist.npy")
    prep.prepare(root, TAG)
    monkeypatch.setattr(ckpt_io, "_copy_one_file", lambda *a, **k: pytest.fail("training must never stage features"))
    for task in (pending, done):
        for file in ("anchor.h5", "wrist.npy"):
            path = run / "features" / task / "motion_42" / file
            local = Path(ckpt_io.prepared_fast_input(path))
            assert (local != path) == (task == pending)
            assert local.read_bytes() == path.read_bytes()


def test_optional_cache_failure_does_not_consume_feature_budget(offline, monkeypatch):
    root, _, wrist = offline
    run = wrist.parents[3]
    (run / "cluster_queue" / "benchmark_train").mkdir(parents=True)
    inputs = [run / "features" / task / "motion_42" / "wrist.npy" for task in prep.MG12[:4]]
    for p in inputs:
        p.parent.mkdir(parents=True)
        publish(p)
    stat = Path.stat
    seen = []

    def sized(path, *args, **kwargs):
        info = stat(path, *args, **kwargs)
        return SimpleNamespace(st_size=20 << 30, st_mode=info.st_mode) if path in inputs else info

    def stage(path, **kwargs):
        if path not in inputs:
            return path
        seen.append(path)
        if path == inputs[0]:
            raise RuntimeError("unresolvable optional input")
        if path == inputs[1]:
            return path
        return root.parent.parent / "local" / path.name

    monkeypatch.setattr(prep, "stage_ckpt_for_load", stage)
    monkeypatch.setattr(prep, "_has_room", lambda size: True)
    monkeypatch.setattr(Path, "stat", sized)
    prep.prepare(root, TAG)
    assert seen == inputs[:3]


def test_local_pin_contention_does_not_restage_or_rescan_source(offline, monkeypatch):
    from contextlib import contextmanager

    _, _, wrist = offline
    source = wrist.parent / "anchor.h5"
    source.write_bytes(b"a")
    local = ckpt_io.stage_ckpt_for_load(source)
    ckpt_io.unpin_ckpt_for_pid(local)
    collect = ckpt_io._collect_files
    calls = []
    attempts = []

    def scan(path):
        calls.append(path)
        return collect(path)

    @contextmanager
    def contend(lock, *, nonblocking):
        assert nonblocking
        attempts.append(lock)
        yield len(attempts) > 7

    monkeypatch.setattr(ckpt_io, "_collect_files", scan)
    monkeypatch.setattr(ckpt_io, "_key_lock", contend)
    monkeypatch.setattr(ckpt_io, "_copy_one_file", lambda *a, **k: pytest.fail("duplicate copy"))
    assert ckpt_io.prepared_fast_input(source) == local
    assert len(attempts) == 8 and calls == [source]


@pytest.mark.parametrize("state", ["pending", "one", "both", "partial", "missing", "wrong", "broken", "empty"])
def test_rc24_wrist_priority(offline, monkeypatch, state):
    root, data, motion = offline
    run = motion.parents[3]
    queue = run / "cluster_queue"
    (queue / "benchmark_train").mkdir(parents=True)
    cmd = motion.parent.parent / "cmd_42" / "wrist.npy"
    cmd.parent.mkdir()
    publish(motion)
    publish(cmd, "cmd")
    if state == "partial":
        cmd.with_suffix(".json").write_text('{"complete": false, "target_type": "cmd"}')
    if state == "missing":
        cmd.with_suffix(".json").unlink()
    if state == "wrong":
        publish(cmd)
    if state == "empty":
        cmd.write_bytes(b"")
    for stage, job in (("kitchen_train", "cmd_fresh"), ("kitchen_cmd_train", "cmd_stale_trained")):
        marker = queue / stage / f"{job}.done"
        marker.parent.mkdir()
        if state == "both" or (state == "one" and job == "cmd_fresh"):
            marker.write_text(json.dumps({"outputs": {"contract.json": (run / "contract.json").stat().st_size}}))
        if state == "broken":
            marker.write_text("{")
    monkeypatch.setattr(os, "preadv", None, raising=False)
    monkeypatch.setattr(prep, "_has_room", lambda size: True)
    monkeypatch.setattr(prep, "pin_prepared_wrist", lambda p: None)
    staged = []
    monkeypatch.setattr(prep, "stage_ckpt_for_load", lambda p, **kw: staged.append(p) or p)
    prep.prepare(root, TAG)
    expected = cmd if state in ("pending", "one", "broken") else motion
    assert [p for p in staged if p.name == "wrist.npy"] == [expected]
    assert data / prep.VLACT not in staged


def test_fast_wrist_and_anchor_overlap(offline, monkeypatch):
    root, _, motion = offline
    run = motion.parents[3]
    (run / "cluster_queue" / "benchmark_train").mkdir(parents=True)
    publish(motion)
    anchor = motion.parent / "anchor.h5"
    anchor.write_bytes(b"anchor")
    barrier = threading.Barrier(2, timeout=5)
    seen = []

    def stage(path, **kwargs):
        if path in (motion, anchor):
            seen.append(path)
            barrier.wait()
        return path

    monkeypatch.setattr(os, "preadv", None, raising=False)
    monkeypatch.setattr(prep, "_has_room", lambda size: True)
    monkeypatch.setattr(prep, "pin_prepared_wrist", lambda p: None)
    monkeypatch.setattr(prep, "stage_ckpt_for_load", stage)
    prep.prepare(root, TAG)
    assert set(seen) == {motion, anchor}


@pytest.mark.parametrize("pending", ["diag_parity", "no_wrist", "diag_qfixed", "motion_rpred", "none"])
def test_prepare_skips_finished_rc24_bulk_features(offline, monkeypatch, pending):
    root, _, wrist = offline
    run = wrist.parents[3]
    queue = run / "cluster_queue"
    (queue / "benchmark_train").mkdir(parents=True)
    for kind in ("cmd", "motion"):
        folder = wrist.parent.parent / f"{kind}_42"
        folder.mkdir(exist_ok=True)
        publish(folder / "wrist.npy", kind)
        (folder / "anchor.h5").write_bytes(b"anchor")
    for stage, keys in [
        ("kitchen_cmd_train", ("cmd_fresh", "cmd_stale_trained", "a2c2")),
        ("kitchen_motion_42_train", prep._motion_train_keys(prep.parse_candidates_spec("all"))),
        ("kitchen_post_train", ("motion_rpred", "diag_parity", "diag_qfixed")),
    ]:
        (queue / stage).mkdir()
        for job in keys:
            if job != pending:
                (queue / stage / f"{job}.done").write_text(json.dumps({
                    "outputs": {"contract.json": (run / "contract.json").stat().st_size}
                }))
    monkeypatch.setattr(os, "preadv", None, raising=False)
    monkeypatch.setattr(prep, "_has_room", lambda n: True)
    monkeypatch.setattr(prep, "pin_prepared_wrist", lambda p: None)
    staged = []
    monkeypatch.setattr(prep, "stage_ckpt_for_load", lambda p, **kw: staged.append(p) or p)
    prep.prepare(root, TAG)
    assert [p for p in staged if p.name == "wrist.npy"] == ([wrist] if pending in ("diag_qfixed", "motion_rpred") else [])
    assert [p for p in staged if p.name == "anchor.h5"] == ([wrist.parent / "anchor.h5"] if pending != "none" else [])


@pytest.mark.parametrize("state", ["entry", "rejected", "ready"])
def test_no_recopy_when_local_adoption_would_fail(offline, monkeypatch, state):
    root, _, wrist = offline
    src = wrist.parent / "anchor.h5"
    src.write_bytes(b"anchor")
    local = ckpt_io._local_cache_root()
    (local / "meta").mkdir(parents=True)
    _, key, entry = lf._feature_entry(ckpt_io, local, src.resolve(), ckpt_io._stat_sig(src))
    if state == "entry":
        entry.mkdir(parents=True)
    else:
        (local / "meta" / f"{key}.{state}.json").write_text("{}")
    monkeypatch.setattr(ckpt_io, "pin_prepared_feature", lambda p: None)
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(ckpt_io, "_copy_one_file", lambda *a, **kw: pytest.fail("unusable local copy"))
    cmd = SimpleNamespace(module="caf_vla.train_stage2_fast", args=["--anchor_cache_h5", str(src)])
    lf.stage_group_inputs(cmd, root, set(), threading.Event())


def test_already_in_fast_defers_unused_backbone(offline, monkeypatch):
    root, data, wrist = offline
    run = wrist.parents[3]
    finished = run / "cluster_queue/benchmark_train"
    finished.mkdir(parents=True)
    done_task = prep.MG12[0]
    (finished / f"{done_task}.done").write_text("{}")
    fit = run / "packs" / done_task / "fit_256.hdf5"
    fit.parent.mkdir(parents=True)
    fit.write_bytes(b"completed")
    seen = []
    monkeypatch.setattr(prep, "verified_bundle", lambda *_: pytest.fail("unused backbone"))
    monkeypatch.setattr(prep, "_has_room", lambda size: True)
    monkeypatch.setattr(prep, "stage_ckpt_for_load", lambda path, **kw: seen.append(path) or path)
    prep.prepare(root, TAG)
    assert data / prep.QWEN not in seen and data / prep.VLACT not in seen
    assert fit not in seen


def test_portable_resume_prepare_is_opt_in(offline, monkeypatch):
    root, data, path = offline
    contract = path.parents[3] / "contract.json"
    doc = dict(data_dir=str(root.parent / "storage" / "inputs"), local_only="True", smoke="False",
               rc_mode="rc24", rc_action_mode="12d")
    contract.write_text(json.dumps(doc))
    monkeypatch.delenv("CAF_ALLOW_RELOCATED_DATA", raising=False)
    with pytest.raises(ValueError, match="Original offline run"):
        prep.prepare(root, TAG)
    monkeypatch.setenv("CAF_ALLOW_RELOCATED_DATA", "1")
    prep.prepare(root, TAG)
    assert json.loads(contract.read_text()) == doc
    contract.write_text(json.dumps(dict(doc, smoke="True")))
    with pytest.raises(ValueError, match="Original offline run"):
        prep.prepare(root, TAG)
