from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_pipeline as pipeline


@pytest.mark.parametrize("module", ["caf_vla.train_stage2_fast", "caf_vla.a2c2_adapter"])
def test_only_incomplete_training_restarts(tmp_path, monkeypatch, module):
    monkeypatch.setenv("CAF_RESUME_INPUTS", "1")
    monkeypatch.setattr(pipeline, "check_cli", lambda c: None)
    recipe = SimpleNamespace(root=tmp_path, robot="Panda")
    good, partial = (pipeline.command("train", module, "--output_dir", tmp_path / key)
                     for key in ("good", "partial"))
    calls = []

    def run(cmd):
        calls.append(cmd)
        folder = Path(cmd.args[1])
        folder.mkdir(exist_ok=True)
        if cmd == partial and len(calls) == 2:
            (folder / "fast_peak_0.pt").write_bytes(b"unfinished")
            raise RuntimeError("worker stopped")
        for path in pipeline.command_artifacts(cmd):
            path.write_bytes(b"{}" if path.suffix == ".json" else b"new")

    first = pipeline.CompletedCommands(recipe, run)
    first(good)
    with pytest.raises(RuntimeError, match="worker stopped"):
        first(partial)
    assert not first.ready(partial)
    resume = pipeline.CompletedCommands(recipe, run)
    resume(good)
    resume(partial)
    assert calls == [good, partial, partial]
    assert resume.ready(good) and resume.ready(partial)
    for bad in (b"{", b"\xff", b"null"):
        resume.stamp(partial).write_bytes(bad)
        resume(good)
        resume(partial)
        assert resume.ready(partial)
    assert calls.count(good) == 1 and calls.count(partial) == 5

    def io_error(path):
        raise OSError("real I/O")

    monkeypatch.setattr(pipeline, "read_json", io_error)
    with pytest.raises(OSError, match="real I/O"):
        resume(good)
    assert calls.count(good) == 1


def test_missing_non_training_artifact_still_precedes_bad_receipt(tmp_path):
    cmd = pipeline.command("train", "caf_vla.cache_builder", "--out_h5", tmp_path / "wrist.npy")
    run = pipeline.CompletedCommands(SimpleNamespace(root=tmp_path, robot="Panda"), None)
    receipt = run.stamp(cmd)
    receipt.parent.mkdir(parents=True)
    receipt.write_bytes(b"{")
    assert not run.ready(cmd)


def test_partial_mg_resume_skips_previous_pt_reads_but_not_changed_inputs(tmp_path, monkeypatch):
    from scripts import cluster

    recipe = SimpleNamespace(root=tmp_path, robot="Panda")
    folder = tmp_path / "results" / "Stack_D1" / "cand" / "V5"
    cmd = pipeline.command("train", "caf_vla.train_stage2_fast", "--output_dir", folder,
                           "--save_peak10_milestones")
    paths = tuple(pipeline.command_artifacts(cmd))
    folder.mkdir(parents=True)
    for index, path in enumerate(paths):
        path.write_bytes(b"{}" if path.suffix == ".json" else bytes([index]) * 4096)
    run = pipeline.CompletedCommands(recipe, None)
    saved = run.snapshot(cmd)
    cluster.write_json(run.stamp(cmd), saved)
    record = dict(outputs=cluster.output_sizes(tmp_path, paths),
                  output_sha256=cluster.output_shas(tmp_path, paths), contract_sha="same", inputs_sha="data")
    done = tmp_path / "cluster_queue" / "benchmark_train" / "Stack_D1.done"
    cluster.write_json(done, record)
    observed = []
    real = cluster.sha256_file

    def trace(path):
        if Path(path).suffix == ".pt":
            observed.append(path)
        return real(path)

    for mod in (cluster, pipeline):
        monkeypatch.setattr(mod, "sha256_file", trace)
    assert cluster.verify_job_outputs(done, "same", "data", reuse_fast=True)
    assert not cluster.verify_job_outputs(done, "other", "data", reuse_fast=True)
    assert not cluster.verify_job_outputs(done, "same", "other", reuse_fast=True)
    token = cluster._resumed_weights.set({})
    try:
        assert run.ready(cmd)
        assert cluster.output_shas(tmp_path, paths) == record["output_sha256"]
        assert observed == []
        paths[0].write_bytes(b"[]")
        assert not run.ready(cmd)
        assert not cluster.verify_job_outputs(done, "same", "data", reuse_fast=True)
        paths[0].write_bytes(b"{}")
        paths[1].write_bytes(b"partial")
        assert not run.ready(cmd)
        assert not cluster.verify_job_outputs(done, "same", "data", reuse_fast=True)
        assert cluster.output_shas(tmp_path, paths) != record["output_sha256"]
    finally:
        cluster._resumed_weights.reset(token)
    observed.clear()
    paths[1].write_bytes(b"b" * 4096)
    assert not cluster.verify_job_outputs(done, "same", "data")
    assert observed


def test_old_refresh_record_is_not_opened_before_rerun(tmp_path, monkeypatch):
    from scripts import cluster

    q = cluster.Queue(tmp_path, ["0"], {})
    q.run_uuid = "now"
    q.contract_sha = "same"
    done = q.control / "kitchen_caches" / "motion_42.done"
    cluster.write_json(done, {"run_uuid": "older"})
    monkeypatch.setattr(cluster, "verify_job_outputs",
                        lambda *a, **kw: pytest.fail("obsolete cache record must not be verified"))
    path = tmp_path / "features" / "anchor.h5"

    def job(run):
        path.parent.mkdir()
        path.write_bytes(b"new")
        return [path]

    q.run_mixed([cluster.MixedJob("kitchen_caches", "motion_42", job, refresh=True)])
    assert cluster.read_json(done)["run_uuid"] == "now"
