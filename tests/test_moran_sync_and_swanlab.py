from __future__ import annotations

import concurrent.futures
import errno
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from caf_vla import ckpt_io, train_stage1_slow as train
from scripts import cluster


def test_swanlab_log_dir_mkdir_and_init_io_error_fall_back_to_local_tmp(tmp_path, monkeypatch, capsys):
    calls = []

    class FakeRun:
        def log(self, data, step=None):
            pass

        def finish(self):
            pass

    fake_sl = SimpleNamespace(
        init=lambda **kw: (calls.append(dict(kw)), FakeRun())[1],
        get_run=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "swanlab", fake_sl)
    monkeypatch.setenv("SWANLAB_MODE", "offline")
    monkeypatch.delenv("SWANLAB_ASYNC", raising=False)
    bad_base = tmp_path / "nas_swanlog"
    monkeypatch.setenv("SWANLAB_LOG_DIR", str(bad_base))

    orig_mkdir = Path.mkdir

    def fail_nas_mkdir(self, *args, **kwargs):
        if str(self).startswith(str(bad_base)):
            raise OSError(errno.EIO, "Bytenas EIO")
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_nas_mkdir)
    wb = cluster.OptionalWandbRun(project="caf_stage1", name="rc24_motion_42", log_dir=tmp_path, enabled=True)
    wb.finish()
    assert len(calls) == 1
    assert "swanlab_fallback_" in calls[0]["log_dir"]
    assert "state=log_dir_fallback" in capsys.readouterr().out

    # Also verify filesystem OSError raised inside swanlab.init() switches to local /tmp fallback.
    monkeypatch.setattr(Path, "mkdir", orig_mkdir)
    init_calls = []

    def init_with_eio(**kw):
        init_calls.append(dict(kw))
        if "swanlab_fallback_" not in str(kw.get("log_dir", "")):
            raise OSError(errno.EIO, "Bytenas sqlite EIO")
        return FakeRun()

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=init_with_eio, get_run=lambda: None))
    wb2 = cluster.OptionalWandbRun(project="caf_stage1", name="rc24_motion_42", log_dir=tmp_path, enabled=True)
    wb2.finish()
    assert len(init_calls) == 2
    assert "swanlab_fallback_" in init_calls[1]["log_dir"]


def test_swanlab_network_oserror_subclasses_never_divert_log_dir_to_tmp(tmp_path, monkeypatch):
    import ssl

    class FakeRequestsHTTPError(OSError):
        __module__ = "requests.exceptions"

        def __init__(self):
            super().__init__("401 Unauthorized")
            self.response = SimpleNamespace(status_code=401)

    for net_exc in (FakeRequestsHTTPError(), ssl.SSLError(1, "handshake failed")):
        calls = []

        def init_net_fail(**kw):
            calls.append(dict(kw))
            if kw.get("mode") == "online":
                raise net_exc
            return SimpleNamespace(log=lambda *a, **k: None, finish=lambda: None)

        monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=init_net_fail, get_run=lambda: None))
        monkeypatch.setenv("SWANLAB_MODE", "online")
        monkeypatch.setenv("SWANLAB_API_KEY", "dummy")
        monkeypatch.setenv("SWANLAB_LOG_DIR", str(tmp_path / "persistent_swanlog"))
        monkeypatch.delenv("SWANLAB_ASYNC", raising=False)
        wb = cluster.OptionalWandbRun(project="caf_stage1", name="rc24_motion_42", log_dir=tmp_path, enabled=True)
        wb.finish()
        assert [c["mode"] for c in calls] == ["online", "offline"]
        assert all("swanlab_fallback_" not in str(c["log_dir"]) for c in calls)
        assert all("persistent_swanlog" in str(c["log_dir"]) for c in calls)


def test_swanlab_async_activates_when_api_key_set_without_mode(tmp_path, monkeypatch):
    from scripts.async_tracking import AsyncTracker

    monkeypatch.delenv("SWANLAB_MODE", raising=False)
    monkeypatch.setenv("SWANLAB_API_KEY", "dummy_key")
    monkeypatch.setenv("SWANLAB_ASYNC", "1")
    monkeypatch.setenv("SWANLAB_SKIP_NET_PROBE", "1")
    fake_sl = SimpleNamespace(
        init=lambda **kw: SimpleNamespace(log=lambda *a, **k: None, finish=lambda: None),
        get_run=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "swanlab", fake_sl)
    wb = cluster.OptionalWandbRun(project="caf_stage1", name="rc24_motion_42", log_dir=tmp_path, enabled=True)
    assert isinstance(wb, AsyncTracker)
    wb.finish()


def test_publish_initial_head_enosys_link_no_cancel_file_has_single_winner(tmp_path, monkeypatch):
    monkeypatch.delenv("CAF_CANCEL_FILE", raising=False)
    monkeypatch.delenv("CAF_JOB_LEASE", raising=False)
    monkeypatch.delenv("CAF_SLOW_LEASE", raising=False)
    shared = tmp_path / "nas_init" / "rc_12d_42.pt"
    local_paths = [tmp_path / f"node_{i}" / shared.name for i in range(2)]
    models = [torch.nn.Linear(11, 12) for _ in range(2)]
    expected = dict(seed=42, action_dim=12, state_dim=11)
    cfg = dict(action_dim=12, state_dim=11, hidden_size=1024)

    def enosys_link(*_args, **_kwargs):
        raise OSError(errno.ENOSYS, "hardlink unsupported on NAS")

    barrier = threading.Barrier(2, timeout=10)
    orig_save = torch.save

    def synced_save(*args, **kwargs):
        orig_save(*args, **kwargs)
        barrier.wait()

    monkeypatch.setattr(train.os, "link", enosys_link)
    monkeypatch.setattr(torch, "save", synced_save)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(
                train._publish_initial_head,
                shared,
                m,
                expected,
                None,
                local=lp,
                action_config=cfg,
            )
            for m, lp in zip(models, local_paths)
        ]
        for fut in futs:
            fut.result(timeout=20)

    winners = [lp for lp in local_paths if lp.is_file()]
    assert len(winners) == 1
    shared_payload = torch.load(shared, map_location="cpu", weights_only=True)
    winner_payload = torch.load(winners[0], map_location="cpu", weights_only=True)
    assert shared_payload["__caf_init_meta__"]["publication_id"] == winner_payload["__caf_init_meta__"]["publication_id"]
    sidecar = json.loads(shared.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert sidecar["publication_id"] == shared_payload["__caf_init_meta__"]["publication_id"]


def test_parallel_shard_sibling_abort_never_masks_real_error_or_direct_fallback(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    model = nas / "Qwen"
    model.mkdir(parents=True)
    (model / "a.safetensors").write_bytes(b"aaaa")
    (model / "b.safetensors").write_bytes(b"bbbb")
    cache = tmp_path / "local"
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto")
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "0")

    sibling_exited = threading.Event()
    started = threading.Barrier(2, timeout=5)

    def slow_fail_copy(src_real, dst_file, expected_sig, nastk_bin, *, stop=None, **kw):
        started.wait()
        if src_real.name == "a.safetensors":
            raise OSError(errno.ENOSPC, "simulated local disk full")
        assert stop is not None and stop.wait(5.0)
        sibling_exited.set()
        raise InterruptedError("Checkpoint staging cancelled")

    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    monkeypatch.setattr(ckpt_io, "_copy_one_file", slow_fail_copy)
    staged = ckpt_io.stage_ckpt_for_load(model, allow_direct_fallback=True, stop=threading.Event())
    assert staged == model.resolve()
    assert sibling_exited.is_set()
    sibling_exited.clear()
    with pytest.raises(ckpt_io.CkptStageError, match="disk full|ENOSPC|OSError"):
        ckpt_io.stage_ckpt_for_load(model, allow_direct_fallback=False, stop=threading.Event())
    assert sibling_exited.is_set()


def test_slow_and_fast_dataloader_defaults():
    slow_src = Path(train.__file__).read_text(encoding="utf-8")
    assert 'os.environ.get("CAF_NUM_WORKERS", "").strip()' in slow_src
    assert 'int(raw_nw or "8")' in slow_src
    assert 'os.environ.get("CAF_PREFETCH_FACTOR", "").strip()' in slow_src
    assert 'int(raw_pf or "8")' in slow_src
    fast_src = (Path(train.__file__).parent / "train_stage2_fast.py").read_text(encoding="utf-8")
    assert 'os.environ.get("CAF_PREFETCH_FACTOR", "").strip()' in fast_src
    assert 'int(raw_pf or "8")' in fast_src
