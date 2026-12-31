import hashlib
import io
import json
import os
from pathlib import Path

import pytest
import torch

from caf_vla import ckpt_io, eval_parallel
from scripts import cluster, run_pipeline


def _unexpected(*args, **kwargs):
    raise AssertionError("Unexpected checkpoint reread")


def test_result_write_digest_reused_across_handoff_and_invalidated(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_FAST_VERIFY", "1")
    path = tmp_path / "results" / "test" / "fast_final.pt"
    path.parent.mkdir(parents=True)
    original = torch.arange(32, dtype=torch.bfloat16)
    ckpt_io.save_result_checkpoint({"x": original}, path)
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert torch.equal(torch.load(path, map_location="cpu", weights_only=True)["x"], original)
    rel = path.relative_to(tmp_path).as_posix()
    done = tmp_path / "cluster_queue" / "train" / "test.done"
    done.parent.mkdir(parents=True)
    done.write_text(json.dumps({"outputs": {rel: len(raw)}, "output_sha256": {rel: sha}}))
    with monkeypatch.context() as mp:
        mp.setattr(cluster, "sha256_file", _unexpected)
        mp.setattr(run_pipeline, "sha256_file", _unexpected)
        assert run_pipeline._fast_ckpt_sha256(path) == sha
        assert cluster.output_shas(tmp_path, [path]) == {rel: sha}
        assert cluster.verify_job_outputs(done)
    old = path.stat()
    path.write_bytes(b"X" * len(raw))
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 2000000000))
    assert not cluster.verify_job_outputs(done)
    ckpt_io.save_result_checkpoint({"x": original + 1}, path)
    assert run_pipeline._fast_ckpt_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_optional_result_receipt_failure_never_loses_model(tmp_path, monkeypatch):
    path = tmp_path / "final.pt"
    replace = os.replace

    def publish(source, dest):
        if str(dest).endswith(".sha256"):
            raise OSError("metadata unavailable")
        replace(source, dest)

    monkeypatch.setattr(os, "replace", publish)
    ckpt_io.save_result_checkpoint({"x": torch.ones(3)}, path)
    assert torch.equal(torch.load(path, weights_only=True)["x"], torch.ones(3))
    assert cluster._result_digest(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_eval_slow_parent_and_eight_workers_no_full_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_FAST_VERIFY", "1")
    path = tmp_path / "checkpoints" / "steps_75000_pytorch_model.pt"
    path.parent.mkdir()
    path.write_bytes(b"checkpoint")
    shown = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {"final_ckpt_sha256": shown, "final_ckpt_size": path.stat().st_size,
               "final_ckpt_mtime_ns": path.stat().st_mtime_ns, "final_ckpt_name": path.name}
    (tmp_path / "TRAINING_COMPLETE.json").write_text(json.dumps(receipt))
    path.with_name(f".{path.name}.sha256").write_text(json.dumps([ckpt_io._stat_sig(path), shown]))
    monkeypatch.setattr(cluster, "sha256_file", _unexpected)
    monkeypatch.setattr(eval_parallel, "stage_ckpt_for_load", _unexpected)
    digest, identity = eval_parallel._eval_slow_identity(path)
    job = {"slow_ckpt": str(path), "slow_ckpt_sha256": digest, "slow_source_stat": identity}
    for _ in range(8):
        assert eval_parallel._worker_slow_identity(job) == shown
    path.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="changed"):
        eval_parallel._worker_slow_identity(job)


def test_old_slow_once_in_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_FAST_VERIFY", "1")
    path = tmp_path / "old.pt"
    path.write_bytes(b"old")
    calls = []
    real = cluster.sha256_file
    monkeypatch.setattr(cluster, "sha256_file", lambda file: calls.append(file) or real(file))
    digest, identity = eval_parallel._eval_slow_identity(path)
    job = {"slow_ckpt": str(path), "slow_ckpt_sha256": digest, "slow_source_stat": identity}
    monkeypatch.setattr(eval_parallel, "stage_ckpt_for_load", _unexpected)
    assert eval_parallel._worker_slow_identity(job) == hashlib.sha256(b"old").hexdigest()
    assert calls == [path]


def test_replaced_eval_weight_with_same_size_and_timestamp(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_FAST_VERIFY", "1")
    path = tmp_path / "checkpoints" / "slow.pt"
    path.parent.mkdir()
    path.write_bytes(b"first")
    sig = ckpt_io._stat_sig(path)
    old = hashlib.sha256(b"first").hexdigest()
    path.with_name(f".{path.name}.sha256").write_text(json.dumps([sig, old]))
    receipt = dict(final_ckpt_name=path.name, final_ckpt_size=sig[2],
                   final_ckpt_mtime_ns=sig[3], final_ckpt_sha256=old)
    (tmp_path / "TRAINING_COMPLETE.json").write_text(json.dumps(receipt))
    new = tmp_path / "new.pt"
    new.write_bytes(b"other")
    os.utime(new, ns=(sig[3], sig[3]))
    os.replace(new, path)
    digest, _ = eval_parallel._eval_slow_identity(path)
    assert digest == hashlib.sha256(b"other").hexdigest()


def test_eval_baseline_bytes_reuse(tmp_path, monkeypatch):
    path = tmp_path / "baseline.pt"
    torch.save({"x": torch.ones(2)}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(eval_parallel, "stage_ckpt_for_load", Path)
    blob = eval_parallel._read_eval_weight(path, digest)
    for _ in range(2):
        assert torch.equal(torch.load(io.BytesIO(blob), weights_only=True)["x"], torch.ones(2))
    with pytest.raises(ValueError, match="changed"):
        eval_parallel._read_eval_weight(path, "f" * 64)



def test_offline_move_reuses_model_and_cache_without_open(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("CAF_FAST_VERIFY", "1")
    monkeypatch.setenv("CAF_RESUME_INPUTS", "1")
    job = run_pipeline.CompletedCommands(SimpleNamespace(root=tmp_path, robot="Panda"), _unexpected)
    model = tmp_path / "slow/rc24/cmd_42/checkpoints/steps_75000_pytorch_model.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"slow")
    signature = model.stat()
    digest = hashlib.sha256(b"slow").hexdigest()
    (model.parent.parent / "TRAINING_COMPLETE.json").write_text(json.dumps(dict(
        final_ckpt_name=model.name, final_ckpt_mtime_ns=signature.st_mtime_ns,
        final_ckpt_size=signature.st_size, final_ckpt_sha256=digest)))
    cache = tmp_path / "features/rc24/cmd_42/wrist.npy"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"wrist")
    cache.with_suffix(".json").write_text("{}")
    command = run_pipeline.command("train", "caf_vla.cache_builder", "--out_h5", cache,
                                   "--ckpt_path", model)
    job._record(command)
    folder = tmp_path / "results/rc24/cmd_fresh"
    folder.mkdir(parents=True)
    fast = run_pipeline.command("train", "caf_vla.train_stage2_fast", "--output_dir", folder,
                                "--save_peak10_milestones")
    weights = []
    for path in run_pipeline.command_artifacts(fast):
        path.write_bytes(b"{}" if path.suffix == ".json" else b"fast")
        if path.suffix == ".pt":
            weights.append(path)
    job._record(fast)
    done = tmp_path / "cluster_queue/kitchen_train/cmd_fresh.done"
    done.parent.mkdir(parents=True)
    done.write_text(json.dumps(dict(outputs=cluster.output_sizes(tmp_path, weights),
                                    output_sha256=cluster.output_shas(tmp_path, weights),
                                    contract_sha="original", inputs_sha="inputs")))
    for path in [model, cache, *weights]:
        st = path.stat()
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    assert not job.ready(command)
    monkeypatch.setenv("_CAF_RELOCATED_RUN", str(tmp_path))
    real_open = Path.open
    touched = []

    def opened(path, mode="r", *args, **kwargs):
        if "r" in mode and path.suffix in (".pt", ".npy", ".h5"):
            touched.append(path)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    assert cluster.slow_checkpoint_sha(model) == digest
    assert cluster.verify_job_outputs(done, "original", "inputs", reuse_fast=True)
    assert not cluster.verify_job_outputs(done, "other", "inputs", reuse_fast=True)
    assert not cluster.verify_job_outputs(done, "original", "other", reuse_fast=True)
    job(command)
    job(fast)
    assert touched == []
    cache.write_bytes(b"x")
    assert not job.ready(command)
    weights[0].unlink()
    assert not job.ready(fast)
    assert not cluster.verify_job_outputs(done, "original", "inputs", reuse_fast=True)
    monkeypatch.setenv("CAF_FAST_VERIFY", "0")
    assert cluster.slow_checkpoint_sha(model) == digest and touched == [model]


def test_copied_bundle_needs_neither_old_timestamps_nor_payload_reads(tmp_path, monkeypatch):
    from scripts import prepare_slow_backbone as prep

    cert = dict(files={"model.safetensors": [3, "abc"]}, vlact_bytes=5)
    cert_path = tmp_path / "certificate.json"
    cert_path.write_text(json.dumps(cert))
    monkeypatch.setattr(prep, "CERT", cert_path)
    vlact = tmp_path / prep.VLACT
    vlact.parent.mkdir(parents=True)
    vlact.write_bytes(b"vlact")
    out = prep.directory(tmp_path)
    out.mkdir(parents=True)
    weight = out / "model.safetensors"
    weight.write_bytes(b"old")
    (out / "READY.json").write_text(json.dumps(dict(certificate=cert, outputs={weight.name: [3, 0]})))
    with pytest.raises(ValueError):
        prep.verified_bundle(tmp_path)
    monkeypatch.setattr(prep, "_stats", _unexpected)
    assert prep.verified_bundle(tmp_path, relocated=True) == (out, cert)
    weight.write_bytes(b"no")
    with pytest.raises(ValueError, match="Incomplete"):
        prep.verified_bundle(tmp_path, relocated=True)
