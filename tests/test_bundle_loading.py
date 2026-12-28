import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from caf_vla import ckpt_io
from scripts import prepare_slow_backbone as pack, run_pipeline


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    data = tmp_path / "inputs"
    qwen = data / pack.QWEN
    vlact = data / pack.VLACT
    qwen.mkdir(parents=True)
    vlact.parent.mkdir(parents=True)
    vlact.write_bytes(b"original")
    name = "model.safetensors"
    (qwen / name).write_bytes(b"base")
    out = pack.directory(data)
    out.mkdir(parents=True)
    (out / name).write_bytes(b"converted")
    cert = dict(files={name: [9, "digest"]}, vlact_bytes=8, audits={
        d: {"pretrained_checkpoint_expected_sha256": "original_sha", "recipe": d}
        for d in ("12d", "7d")
    })
    cert_path = tmp_path / "certificate.json"
    cert_path.write_text(json.dumps(cert), encoding="ascii")
    monkeypatch.setattr(pack, "CERT", cert_path)
    receipt = dict(certificate=cert, sources=pack._stats(data, [pack.VLACT, f"{pack.QWEN}/{name}"]),
                   outputs=pack._stats(out, [name]))
    (out / "READY.json").write_text(json.dumps(receipt), encoding="ascii")
    env = dict(CAF_BASE_VLM=str(qwen), CAF_VLACT_CKPT=str(vlact),
               CAF_LOCAL_FAST_TRAIN="1", CAF_FRESH_INPUTS="1")
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto")
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(data))
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    return SimpleNamespace(env=env, stop=Event()), out, qwen, vlact


@pytest.mark.parametrize("mode", ["auto", "small", "off"])
@pytest.mark.parametrize("resume", [False, True])
def test_verified_stages_one_input_only(bundle, monkeypatch, mode, resume):
    queue, out, original, vlact = bundle
    if resume:
        queue.env["CAF_FRESH_INPUTS"] = ""
        queue.env["CAF_RESUME_INPUTS"] = "1"
    if mode == "small":
        monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", "0.000000001")
    if mode == "off":
        monkeypatch.setenv("CAF_STAGE_CKPT", "0")
    env = queue.env
    calls = []
    stage = ckpt_io.stage_ckpt_for_load

    def record(path, **kwargs):
        calls.append(path)
        return stage(path, **kwargs)

    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", record)
    provenance = {"models": {"Qwen/" + pack.QWEN: {"file_sizes": {"original.only": 42}}}}
    with run_pipeline._local_slow_models(queue, provenance):
        assert calls == [out]
        for key, value in queue.env.items():
            monkeypatch.setenv(key, value)
        active = Path(queue.env["CAF_BASE_VLM"])
        assert (active == out) == (mode != "auto")
        assert stage(active) == active
        assert queue.env["CAF_SOURCE_VLM"] == str(original)
        assert queue.env["CAF_SOURCE_VLACT"] == queue.env["CAF_VLACT_CKPT"] == str(vlact)
        for dim in (7, 12):
            audit = pack.prepared_audit(active, vlact, "original_sha", dim)
            assert audit["recipe"] == f"{dim}d" and audit["pretrained_checkpoint"] == str(vlact)
        for args in ((original, vlact, "original_sha"), (active, vlact, "wrong"), (active, original, "original_sha")):
            with pytest.raises(ValueError):
                pack.prepared_audit(*args, 12)
    assert queue.env is env


@pytest.mark.parametrize("disable", ["CAF_LOCAL_FAST_TRAIN", "CAF_FRESH_INPUTS", "absent"])
def test_fallback_uses_both_original_models(bundle, monkeypatch, disable):
    queue, out, original, vlact = bundle
    if disable == "absent":
        (out / "READY.json").rename(out / "unfinished.json")
    else:
        queue.env[disable] = "0"
    queue.env["CAF_VERIFIED_BACKBONE"] = str(out)
    monkeypatch.setenv("CAF_STAGE_CKPT", "0")
    with run_pipeline._local_slow_models(queue, {}):
        assert "CAF_VERIFIED_BACKBONE" not in queue.env
        assert queue.env["CAF_BASE_VLM"] == str(original)
        assert queue.env["CAF_VLACT_CKPT"] == str(vlact)


def test_shards_copy_in_parallel_and_reuse_only_intact_cache(bundle, monkeypatch):
    import os
    from threading import Barrier

    _, out, _, _ = bundle
    second = out / "other.safetensors"
    second.write_bytes(b"another")
    both = Barrier(2, timeout=8)
    calls = []

    def copy(argv, timeout_s, stop):
        _, _, src, dst = argv
        assert dst.endswith(os.sep)
        calls.append(Path(src).name)
        both.wait()
        (Path(dst) / Path(src).name).write_bytes(Path(src).read_bytes())
        return 0

    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(ckpt_io, "_run_nastk_copy", copy)
    stage = lambda: ckpt_io.stage_ckpt_for_load(out, stop=Event())
    local = stage()
    assert local != out and local == stage()
    assert sorted(calls) == ["model.safetensors", "other.safetensors"]
    assert ckpt_io.unpin_ckpt_for_pid(local)
    replacement = local / "changed"
    replacement.write_bytes(b"changed")
    replacement.replace(local / second.name)
    assert stage() == local
    assert (local / second.name).read_bytes() == b"another"
    assert len(calls) == 4
