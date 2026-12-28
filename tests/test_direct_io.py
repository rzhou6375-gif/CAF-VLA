import hashlib
import json
import os
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from caf_vla import train_stage1_slow as slow
from scripts import cluster
from scripts.async_tracking import AsyncTracker


def test_train_only_uuid_no_smi(monkeypatch):
    monkeypatch.setattr(cluster.subprocess, "check_output", lambda *a, **kw: pytest.fail("called nvidia-smi"))
    monkeypatch.setattr(cluster, "find_free_port_block", lambda: 23990)
    ids = ["GPU-01234567-0000-0000-0000-000000000000", "GPU-0abc4567-0000-0000-0000-000000000000"]
    env = {"CAF_SKIP_EGL_ENV": "1"}
    assert cluster.slot_env(ids, 0, env)["CUDA_VISIBLE_DEVICES"] == ",".join(ids)
    assert cluster.slot_env(["6", "2"], 1, env)["CUDA_VISIBLE_DEVICES"] == "6,2"
    with pytest.raises(ValueError):
        cluster.slot_env([ids[0], ids[0]], 0, env)
    with pytest.raises(ValueError):
        cluster.slot_env(["GPU-unknown"], 0, env)


def test_slow_export_uses_stream_digest_then_unchanged_receipt(tmp_path, monkeypatch):
    out = tmp_path / "slow/rc24/cmd_42"
    folder = out / "checkpoints"
    folder.mkdir(parents=True)
    path = folder / "steps_75000_pytorch_model.pt"
    digest = slow._save_with_digest({"x": torch.arange(128)}, path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert torch.equal(torch.load(path, weights_only=True)["x"], torch.arange(128))
    receipt = out / "TRAINING_COMPLETE.json"
    st = path.stat()
    receipt.write_text(json.dumps(dict(final_ckpt_name=path.name, final_ckpt_sha256=digest,
                                       final_ckpt_size=st.st_size, final_ckpt_mtime_ns=st.st_mtime_ns)))
    done = tmp_path / "queue/done/test.json"
    done.parent.mkdir(parents=True)
    rel = path.relative_to(tmp_path).as_posix()
    done.write_text(json.dumps(dict(outputs={rel: st.st_size}, output_sha256={rel: digest})))
    calls = []
    real = cluster.sha256_file
    def count(file):
        calls.append(file)
        return real(file)
    monkeypatch.setattr(cluster, "sha256_file", count)
    assert cluster.output_shas(tmp_path, [path]) == {rel: digest}
    assert cluster.verify_job_outputs(done)
    assert cluster.slow_checkpoint_sha(str(path)) == digest
    sync = cluster.HuggingFaceResultsSync(tmp_path, "fresh", enabled=False)
    assert sync.finish(complete=True, execution_mode="train_only")
    assert calls == []
    path.write_bytes(bytes(st.st_size))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2000000000))
    assert not cluster.verify_job_outputs(done)
    assert calls == [path]


@pytest.mark.parametrize("case", ["strict", "no_record", "wrong_name", "wrong_size", "wrong_time", "bad_sha"])
def test_slow_checkpoint_falls_back_to_actual_payload(tmp_path, monkeypatch, case):
    path = tmp_path / "checkpoints/last.pt"
    path.parent.mkdir()
    path.write_bytes(b"real bytes")
    st = path.stat()
    receipt = dict(final_ckpt_name=path.name, final_ckpt_size=st.st_size, final_ckpt_mtime_ns=st.st_mtime_ns,
                   final_ckpt_sha256="a" * 64)
    monkeypatch.setenv("CAF_FAST_VERIFY", "0" if case == "strict" else "1")
    receipt.update({"wrong_name": {"final_ckpt_name": "other.pt"}, "wrong_size": {"final_ckpt_size": 1},
                    "wrong_time": {"final_ckpt_mtime_ns": 0}, "bad_sha": {"final_ckpt_sha256": "bad"}}.get(case, {}))
    if case != "no_record":
        (tmp_path / "TRAINING_COMPLETE.json").write_text(json.dumps(receipt))
    assert cluster.slow_checkpoint_sha(str(path)) == hashlib.sha256(b"real bytes").hexdigest()


@pytest.mark.parametrize("fault", [None, "latest", "truncate"])
def test_fast_slot_save_and_direct_load_no_large_sha_or_crc(tmp_path, monkeypatch, fault):
    def save(folder):
        slot = Path(folder)
        model = slot / "pytorch_model"
        model.mkdir()
        torch.save(slow._snapshot_rng_state(), slot / "random_states_0.pkl")
        torch.save({"last_epoch": 5000, "base_lrs": [1e-4]}, slot / "custom_checkpoint_0.pkl")
        if fault != "latest":
            (slot / "latest").write_text("pytorch_model")
        torch.save({"module": {"w": torch.ones(8)}}, model / "mp_rank_00_model_states.pt")
        torch.save({"state": torch.ones(16)}, model / "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt")

    calls = []
    real = slow._file_sha256
    def small(path):
        assert path.suffix != ".pt"
        return real(path)
    monkeypatch.setattr(slow, "_file_sha256", small)
    monkeypatch.setattr(zipfile.ZipFile, "testzip", lambda *a: pytest.fail("unexpected full ZIP CRC"))
    monkeypatch.setenv("CAF_LOCAL_LOCK_DIR", str(tmp_path / "unused"))
    monkeypatch.setattr(slow, "_managed_resume_target", lambda *a, **k: None)
    monkeypatch.setattr(Path, "symlink_to", lambda self, *a, **k: None)
    monkeypatch.setattr(slow, "durable_replace", lambda temp, dest: calls.append(dest))
    monkeypatch.setattr(slow, "_sync_file", lambda p: None)
    monkeypatch.setattr(slow, "_sync_dir", lambda p: None)
    accel = SimpleNamespace(is_main_process=True, process_index=0, wait_for_everyone=lambda: None, save_state=save)
    meta = dict(world_size=1, successful_steps=5000, attempted_steps=5000, skipped_steps=0)
    if fault == "latest":
        with pytest.raises(RuntimeError, match="latest"):
            slow.save_resume(accel, tmp_path, meta)
        assert not calls
        return
    slow.save_resume(accel, tmp_path, meta)
    assert not (tmp_path / "unused").exists()
    assert calls == [tmp_path / "resume_state"]
    slot = next(tmp_path.glob(".resume-*"))
    def validate():
        return slow._select_validated_resume(slot, slot, {"world_size": 1}, world_size=1, rank=0,
                                             no_deepspeed=False, stop_at_step=75000, full_payloads=False)
    assert validate()[1]["successful_steps"] == 5000
    if fault == "truncate":
        (slot / "pytorch_model/mp_rank_00_model_states.pt").write_bytes(b"short")
        with pytest.raises(RuntimeError, match="size mismatch"):
            validate()


def test_tracker_delayed_init_does_not_block_training():
    gate = threading.Event()
    recorded = []
    def start():
        assert gate.wait(10)
        return SimpleNamespace(log=lambda m, step: recorded.append((m, step)), finish=lambda: recorded.append("done"))
    tracker = AsyncTracker(start, {})
    tracker.log({"loss": 0.1}, step=1)
    gate.set()
    tracker.finish()
    assert recorded == [({"loss": 0.1}, 1), "done"]
