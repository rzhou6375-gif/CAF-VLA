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
