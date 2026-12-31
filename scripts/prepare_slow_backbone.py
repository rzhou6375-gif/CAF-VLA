from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path


QWEN = "Qwen3-VL-4B-Instruct"
VLACT = "VLAct_Qwen3_Pretrain/checkpoints/steps_100000_pytorch_model.pt"
CERT = Path(__file__).with_name("slow_backbone.json")
METADATA = ("config.json", "generation_config.json", "chat_template.json", "merges.txt",
            "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
            "video_preprocessor_config.json", "vocab.json", "model.safetensors.index.json")


def _read_json(path):
    return json.loads(path.read_bytes())


def _emit(parts, path):
    digest = hashlib.sha256()
    with path.open("xb") as f:
        for buf in parts:
            digest.update(buf)
            f.write(buf)
        return [f.tell(), digest.hexdigest()]


def _payload(path, weights):
    import torch

    with path.open("rb") as f:
        prefix = f.read(8)
        size, = struct.unpack("<Q", prefix)
        if not 0 < size <= 8 << 20:
            raise ValueError("Invalid safetensors header")
        header = f.read(size)
    fields = json.loads(header)
    fields.pop("__metadata__", None)
    yield prefix
    yield header
    offset = 0
    for key, spec in sorted(fields.items(), key=lambda item: item[1]["data_offsets"][0]):
        t = weights.pop(key)
        shape = spec["shape"]
        if (key == "model.language_model.embed_tokens.weight" and list(t.shape) == [153984, 2560]
                and shape == [151936, 2560]):
            t = t[:shape[0]]
        end = offset + math.prod(shape) * 2
        if (list(t.shape) != shape or spec["dtype"] != "BF16" or t.dtype != torch.bfloat16
                or spec["data_offsets"] != [offset, end]):
            raise ValueError(f"Unexpected source or target tensor: {key}")
        yield memoryview(t.detach().contiguous().view(torch.uint8).numpy()).cast("B")
        offset = end
    if path.stat().st_size != offset + 8 + size:
        raise ValueError(f"Unexpected safetensors length: {path.name}")


def export_files(qwen, vlact, out):
    import torch

    state = torch.load(vlact, map_location="cpu", mmap=True, weights_only=True)
    prefix = "qwen_vl_interface.model."
    weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    files = {name: _emit([(qwen / name).read_bytes()], out / name) for name in METADATA}
    index = _read_json(out / "model.safetensors.index.json")["weight_map"]
    shards = sorted(set(index.values()))
    if (not shards or not all(Path(n).name == n and n.startswith("model-") and n.endswith(".safetensors")
                              for n in shards) or set(weights) != set(index) | {"lm_head.weight"}
            or "lm_head.weight" in index):
        raise ValueError("Incompatible Qwen or VLAct tensor inventory")
    weights.pop("lm_head.weight")
    for name in shards:
        files[name] = _emit(_payload(qwen / name, weights), out / name)
    if weights:
        raise ValueError("Unconsumed backbone tensors")
    return files


def _stats(root, files):
    result = {}
    for name in files:
        st = (root / name).stat()
        result[name] = [st.st_size, st.st_mtime_ns]
    return result


def directory(data):
    return data / "prepared_slow_v1" / QWEN


def verified_bundle(data, *, relocated=False):
    out = directory(data)
    try:
        receipt = _read_json(out / "READY.json")
    except FileNotFoundError:
        return None
    cert = _read_json(CERT)
    if relocated and receipt["certificate"] == cert:
        if (all((out / name).stat().st_size == row[0] for name, row in cert["files"].items())
                and (data / VLACT).stat().st_size == cert["vlact_bytes"]):
            return out, cert
        raise ValueError("Incomplete relocated Slow backbone")
    if (receipt["certificate"] != cert or _stats(out, cert["files"]) != receipt["outputs"]
            or _stats(data, [VLACT, *(f"{QWEN}/{name}" for name in cert["files"])]) != receipt["sources"]):
        raise ValueError("The prepared Slow backbone or its source has changed")
    return out, cert


def prepared_audit(model_path, vlact, expected_sha, action_dim):
    model = Path(model_path)
    cert = _read_json(CERT)
    audit = cert["audits"][f"{action_dim}d"].copy()
    if (os.environ.get("CAF_LOCAL_FAST_TRAIN") != "1"
            or (os.environ.get("CAF_FRESH_INPUTS") != "1" and os.environ.get("CAF_RESUME_INPUTS") != "1")
            or str(model) != os.environ["CAF_VERIFIED_BACKBONE"]
            or str(vlact) != os.environ["CAF_SOURCE_VLACT"]
            or audit["pretrained_checkpoint_expected_sha256"] != expected_sha
            or _read_json(model / "READY.json")["certificate"] != cert):
        raise ValueError("Prepared backbone does not match this training configuration")
    audit["pretrained_checkpoint"] = str(vlact)
    return audit


def prepare(data):
    data = Path(data).resolve(strict=True)
    out = directory(data)
    if verified_bundle(data):
        print(f"[PREPARE] Already prepared: {out}", flush=True)
        return
    cert = _read_json(CERT)
    source_names = [VLACT, *(f"{QWEN}/{name}" for name in cert["files"])]
    sources = _stats(data, source_names)
    if sources[VLACT][0] != cert["vlact_bytes"]:
        raise ValueError("Unexpected VLAct size")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=out.parent) as workspace:
        tmp = Path(workspace) / QWEN
        tmp.mkdir()
        print(f"[PREPARE] Writing one backbone directly to {tmp}", flush=True)
        files = export_files(data / QWEN, data / VLACT, tmp)
        if files != cert["files"] or sources != _stats(data, source_names):
            raise ValueError("Export does not match the offline-validated model")
        receipt = dict(certificate=cert, sources=sources, outputs=_stats(tmp, files))
        (tmp / "READY.json").write_text(json.dumps(receipt, sort_keys=True), encoding="ascii")
        os.rename(tmp, out)
    print(f"[PREPARE] Ready: {out} ({sum(x[0] for x in files.values()) / 2**30:.3f} GiB)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    prepare(parser.parse_args().data_dir)
