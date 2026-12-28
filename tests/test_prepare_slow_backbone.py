import hashlib
import json
import struct

import pytest
import torch

from scripts import prepare_slow_backbone as backbone


_PREFIX = "qwen_vl_interface.model."
_EMBED = "model.language_model.embed_tokens.weight"
_VISION = "model.visual.weight"
_SHARD = "model-00001-of-00002.safetensors"
_OTHER_SHARD = "model-00002-of-00002.safetensors"
_INDEX = "model.safetensors.index.json"


def _shard(header, values):
    encoded = json.dumps(header).encode("ascii")
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + struct.pack(f"<{len(values)}H", *values)


@pytest.fixture
def synthetic_backbone(tmp_path, monkeypatch):
    data = tmp_path / "data"
    qwen = data / backbone.QWEN
    qwen.mkdir(parents=True)
    vlact = data / backbone.VLACT
    vlact.parent.mkdir(parents=True)
    checkpoint = {
        _PREFIX + _EMBED: torch.tensor([[1.0, -2.0]], dtype=torch.bfloat16),
        _PREFIX + _VISION: torch.tensor([3.0], dtype=torch.bfloat16),
        _PREFIX + "lm_head.weight": torch.tensor([[1.0, -2.0]], dtype=torch.bfloat16),
        "action_model.weight": torch.tensor([17.0]),
    }
    torch.save(checkpoint, vlact)

    metadata = {name: b"{}\n" for name in backbone.METADATA}
    metadata[_INDEX] = json.dumps({"weight_map": {_EMBED: _SHARD, _VISION: _OTHER_SHARD}}).encode("ascii")
    for name, content in metadata.items():
        (qwen / name).write_bytes(content)
    embed = {_EMBED: {"dtype": "BF16", "shape": [1, 2], "data_offsets": [0, 4]}}
    vision = {_VISION: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}
    (qwen / _SHARD).write_bytes(_shard(embed, (0, 0)))
    (qwen / _OTHER_SHARD).write_bytes(_shard(vision, (0,)))
    expected = {
        **metadata,
        _SHARD: _shard(embed, (0x3F80, 0xC000)),
        _OTHER_SHARD: _shard(vision, (0x4040,)),
    }
    cert = {
        "files": {name: [len(content), hashlib.sha256(content).hexdigest()] for name, content in expected.items()},
        "vlact_bytes": vlact.stat().st_size,
    }
    cert_path = tmp_path / "certificate.json"
    cert_path.write_text(json.dumps(cert), encoding="ascii")
    monkeypatch.setattr(backbone, "CERT", cert_path)
    return data, qwen, vlact, checkpoint, expected, cert


def test_export_files_writes_vlact_payload_and_preserves_qwen_metadata(synthetic_backbone, tmp_path):
    _, qwen, vlact, _, expected, cert = synthetic_backbone
    output = tmp_path / "export"
    output.mkdir()

    assert backbone.export_files(qwen, vlact, output) == cert["files"]
    assert {p.name: p.read_bytes() for p in output.iterdir()} == expected
    assert (qwen / _SHARD).read_bytes() != expected[_SHARD]


@pytest.mark.parametrize(
    ("invalid", "message"),
    [("missing", "tensor inventory"), ("extra", "tensor inventory"),
     ("dtype", "Unexpected source or target tensor"), ("shape", "Unexpected source or target tensor")],
)
def test_export_files_rejects_incompatible_vlact(synthetic_backbone, tmp_path, invalid, message):
    _, qwen, vlact, checkpoint, _, _ = synthetic_backbone
    key = _PREFIX + _EMBED
    if invalid == "missing":
        checkpoint.pop(key)
    elif invalid == "extra":
        checkpoint[_PREFIX + "unexpected.weight"] = checkpoint[key]
    elif invalid == "dtype":
        checkpoint[key] = checkpoint[key].float()
    else:
        checkpoint[key] = checkpoint[key].reshape(2, 1)
    torch.save(checkpoint, vlact)
    output = tmp_path / "invalid"
    output.mkdir()

    with pytest.raises(ValueError, match=message):
        backbone.export_files(qwen, vlact, output)


def test_prepare_is_idempotent_after_verification(synthetic_backbone, monkeypatch):
    data, _, _, _, expected, cert = synthetic_backbone
    assert backbone.verified_bundle(data) is None
    backbone.prepare(data)
    output, actual = backbone.verified_bundle(data)
    assert output == data / "prepared_slow_v1" / backbone.QWEN
    assert actual == cert
    assert {name: (output / name).read_bytes() for name in expected} == expected
    ready = output / "READY.json"
    ready_contents = ready.read_bytes()
    ready_mtime = ready.stat().st_mtime_ns

    def unexpected_export(*args):
        pytest.fail("A second prepare exported an already verified backbone")

    monkeypatch.setattr(backbone, "export_files", unexpected_export)
    backbone.prepare(data)

    assert ready.read_bytes() == ready_contents
    assert ready.stat().st_mtime_ns == ready_mtime
    assert backbone.verified_bundle(data) == (output, cert)


@pytest.mark.parametrize("changed", ["certificate", "receipt", "output", "source"])
def test_verified_bundle_rejects_inconsistency(synthetic_backbone, changed):
    data, _, vlact, _, _, _ = synthetic_backbone
    backbone.prepare(data)
    output, _ = backbone.verified_bundle(data)
    ready = output / "READY.json"
    if changed in ("certificate", "receipt"):
        receipt = json.loads(ready.read_bytes())
        if changed == "certificate":
            receipt["certificate"]["files"][_SHARD][1] = "0" * 64
        else:
            receipt["outputs"][_SHARD][0] += 1
        ready.write_text(json.dumps(receipt), encoding="ascii")
    elif changed == "output":
        with (output / _SHARD).open("ab") as stream:
            stream.write(b"invalid")
    else:
        with vlact.open("ab") as stream:
            stream.write(b"invalid")

    with pytest.raises(ValueError, match="has changed"):
        backbone.verified_bundle(data)


@pytest.mark.parametrize("failure", ["digest", "source_changed"])
def test_prepare_does_not_publish_failed_verification(synthetic_backbone, monkeypatch, failure):
    data, _, vlact, _, _, cert = synthetic_backbone
    if failure == "digest":
        cert["files"][_SHARD][1] = "0" * 64
        backbone.CERT.write_text(json.dumps(cert), encoding="ascii")
    else:
        real_export = backbone.export_files

        def export_then_change_source(*args):
            files = real_export(*args)
            with vlact.open("ab") as stream:
                stream.write(b"changed")
            return files

        monkeypatch.setattr(backbone, "export_files", export_then_change_source)

    with pytest.raises(ValueError, match="Export does not match"):
        backbone.prepare(data)

    assert not (data / "prepared_slow_v1" / backbone.QWEN).exists()
    assert backbone.verified_bundle(data) is None
