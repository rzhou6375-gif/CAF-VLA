from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from caf_vla import starvla_slow
from scripts import init_action_head


def _legacy_module_digest(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        raw = tensor.reshape(-1).view(torch.uint8) if tensor.numel() else torch.empty(0, dtype=torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def _legacy_payload_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\x00")
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode("utf-8"))
            digest.update(str(tuple(tensor.shape)).encode("utf-8"))
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        else:
            digest.update(repr(value).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _module_with_tensor_layouts():
    module = torch.nn.Module()
    parameter = torch.nn.Parameter(torch.arange(24, dtype=torch.float32).reshape(4, 6))
    module.register_parameter("tied_a", parameter)
    module.register_parameter("tied_b", parameter)
    module.register_buffer("transpose", parameter.detach().t())
    module.register_buffer("strided", parameter.detach()[1:, 1::2])
    module.register_buffer("offset", parameter.detach().reshape(-1)[1:13])
    module.register_buffer("empty", torch.empty((3, 0), dtype=torch.float32))
    module.register_buffer("bf16_scalar", torch.tensor(-0.0, dtype=torch.bfloat16))
    module.register_buffer("bf16", torch.tensor([0.0, -0.0, float("inf"), float("nan")], dtype=torch.bfloat16))
    return module


def test_startup_tensor_digests_match_legacy():
    module = _module_with_tensor_layouts()
    assert module.tied_a is module.tied_b
    assert not module.transpose.is_contiguous()
    assert not module.strided.is_contiguous()
    assert module.offset.storage_offset() != 0
    assert starvla_slow.compute_module_state_sha256(module) == _legacy_module_digest(module)

    state = {"meta": ("scratch", 42), **module.state_dict()}
    assert init_action_head._state_dict_sha256(state) == _legacy_payload_digest(state)


@pytest.mark.parametrize("size", [0, 1])
def test_startup_tensor_digests_preserve_logical_value_for_degenerate_strides(size):
    module = torch.nn.Module()
    value = torch.arange(12, dtype=torch.bfloat16)[1:1 + 2 * size:2]
    assert value.numel() == size and value.stride() == (2,) and value.storage_offset() == 1
    module.register_buffer("value", value)
    canonical = torch.nn.Module()
    canonical.register_buffer("value", value.clone(memory_format=torch.contiguous_format))

    assert starvla_slow.compute_module_state_sha256(module) == _legacy_module_digest(canonical)
    assert init_action_head._state_dict_sha256(module.state_dict()) == _legacy_payload_digest(canonical.state_dict())


@pytest.mark.parametrize("target", [starvla_slow, init_action_head])
def test_startup_tensor_digests_pass_tensor_storage_as_buffers(monkeypatch, target):
    tensor = torch.arange(24, dtype=torch.float32)[5:20]
    tensor_bytes = tensor.numel() * tensor.element_size()
    seen_buffers = []

    class RecordingDigest:
        def __init__(self):
            self.digest = hashlib.sha256()

        def update(self, value):
            if memoryview(value).nbytes == tensor_bytes:
                seen_buffers.append(not isinstance(value, bytes))
            self.digest.update(value)

        def hexdigest(self):
            return self.digest.hexdigest()

    monkeypatch.setattr(target, "hashlib", SimpleNamespace(sha256=RecordingDigest))
    if target is starvla_slow:
        module = torch.nn.Module()
        module.register_buffer("value", tensor)
        assert target.compute_module_state_sha256(module) == _legacy_module_digest(module)
    else:
        assert target._state_dict_sha256({"value": tensor}) == _legacy_payload_digest({"value": tensor})
    assert seen_buffers == [True]


def test_legacy_init_payload_still_rejects_tensor_changes():
    module = _module_with_tensor_layouts()
    state = module.state_dict()
    meta = {
        "seed": 42,
        "config_sha256": "config",
        "state_sha256": _legacy_module_digest(module),
        "pt_state_sha256": _legacy_payload_digest(state),
    }
    payload = {"__caf_init_meta__": meta, "state_dict": state}
    assert init_action_head.verify_init_payload(payload, "config", 42) == meta
    state["tied_a"][0, 0] = -1
    with pytest.raises(RuntimeError, match="state_dict SHA mismatch"):
        init_action_head.verify_init_payload(payload, "config", 42)


@pytest.mark.parametrize(
    ("valid_mask", "weight_key"),
    [(False, None), (True, None), (True, "csdw_weight"), (True, "csdw_weight_chunk")],
)
@pytest.mark.parametrize("collated", [False, True])
def test_slow_forward_lowdim_transfers_match_blocking(monkeypatch, valid_mask, weight_key, collated):
    examples = []
    for i in range(2):
        example = {
            "image": f"image-{i}",
            "lang": f"task-{i}",
            "action": (np.arange(12, dtype=np.float32).reshape(3, 4) + i)[:, ::2],
            "state": np.array([i, i + 0.5], dtype=np.float32),
        }
        if valid_mask:
            example["action_valid_mask"] = np.array([True, True, i == 0])
        if weight_key == "csdw_weight":
            example[weight_key] = i + 0.5
        elif weight_key == "csdw_weight_chunk":
            example[weight_key] = np.array([i + 0.5, i + 0.75, i + 1.0], dtype=np.float32)
        examples.append(example)
    batch = {"rgb": [row["image"] for row in examples], "examples": examples} if collated else examples

    action_gain = torch.tensor(0.5, requires_grad=True)
    vision_gain = torch.tensor(0.25, requires_grad=True)
    received = {}

    def encode(images, instructions):
        assert images == [row["image"] for row in examples]
        assert instructions == [row["lang"] for row in examples]
        return vision_gain * torch.arange(8, dtype=torch.float32).reshape(2, 2, 2), {
            "attention_mask": torch.tensor([[1, 0], [1, 1]]),
        }

    def loss(action_model, vl_embs, actions, state, encoder_attention_mask, action_valid_mask, sample_weights):
        received.update(actions=actions, state=state, valid=action_valid_mask, weights=sample_weights)
        context = (vl_embs * encoder_attention_mask.unsqueeze(-1)).sum(dim=(1, 2))
        pred = action_model * state.sum(dim=(1, 2)) + context
        values = (pred[:, None, None] - actions).square().sum(dim=2)
        if action_valid_mask is not None:
            values = values * action_valid_mask
        if sample_weights is not None:
            values = values * sample_weights.reshape(len(actions), -1)
        return values.sum()

    policy = SimpleNamespace(
        base=SimpleNamespace(
            action_model=action_gain,
            config=SimpleNamespace(framework=SimpleNamespace(action_model={"repeated_diffusion_steps": 2})),
        ),
        expected_action_horizon=3,
        expected_action_dim=2,
        expected_state_dim=2,
        _encode_vlm=encode,
    )
    monkeypatch.setattr(starvla_slow, "compute_shared_fm_loss", loss)
    original_to = torch.Tensor.to
    transfer_flags = []

    def run(force_blocking):
        def track_to(tensor, *args, **kwargs):
            if "device" in kwargs:
                transfer_flags.append(kwargs.get("non_blocking", False))
                if force_blocking:
                    kwargs["non_blocking"] = False
            return original_to(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", track_to)
        action_loss = starvla_slow.QwenGR00TCAFSlow.forward(policy, batch)["action_loss"]
        gradients = torch.autograd.grad(action_loss, (action_gain, vision_gain))
        return action_loss, gradients, received.copy()

    expected = run(force_blocking=True)
    transfer_flags.clear()
    actual = run(force_blocking=False)
    assert transfer_flags == [True] * (2 + int(valid_mask) + int(weight_key is not None))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [7, 12])
def test_inline_head_publication_matches_seed_and_preserves_winner(tmp_path, monkeypatch, dim):
    import errno
    import json
    import sys
    from caf_vla import train_stage1_slow as train

    def build(cfg):
        torch.nn.Linear(9, 9)
        return SimpleNamespace(action_model=torch.nn.Linear(11, cfg.action_dim))

    monkeypatch.setitem(sys.modules, "accelerate.utils", SimpleNamespace(set_seed=torch.manual_seed))
    monkeypatch.setitem(sys.modules, "starVLA.model.framework.base_framework", SimpleNamespace(build_framework=build))
    monkeypatch.setenv("CAF_CANCEL_FILE", str(tmp_path / "cancel.json"))
    cfg = SimpleNamespace(action_dim=dim)
    torch.manual_seed(42)
    original = build(cfg).action_model
    model = init_action_head.build_seeded_framework(cfg, 42).action_model
    path = tmp_path / "init" / "shared.pt"
    expected = dict(seed=42, state_dim=11, action_dim=dim)

    def unsupported(*args):
        raise OSError(errno.ENOSYS, "hardlink unavailable")

    monkeypatch.setattr(train.os, "link", unsupported)
    replace = train.os.replace
    def ambiguous_replace(src, dst):
        replace(src, dst)
        if dst == path and dim == 12:
            raise OSError(errno.EIO, "committed before reply")

    monkeypatch.setattr(train.os, "replace", ambiguous_replace)
    train._publish_initial_head(path, model, expected, "cfg")
    restored = build(cfg).action_model
    train._load_initial_head(path, restored, expected, "cfg", True)
    assert _legacy_module_digest(restored) == _legacy_module_digest(original)
    train._publish_initial_head(path, build(cfg).action_model, expected, "cfg")
    assert "state_sha256" not in expected
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = init_action_head.verify_init_payload(saved, "cfg", 42)
    assert meta == json.loads(path.with_suffix(".meta.json").read_text())
    assert meta["state_sha256"] == _legacy_module_digest(original)
    assert meta["pt_state_sha256"] == _legacy_payload_digest(original.state_dict())
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize("kind", ["mmap", "old", "unsupported", "io_error"])
def test_fast_vlact_mmap_keeps_safe_loader(tmp_path, monkeypatch, kind):
    import errno
    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", "1")
    path = tmp_path / "test.pt"
    tensor = torch.arange(45, dtype=torch.bfloat16)
    torch.save({"base": tensor}, path, _use_new_zipfile_serialization=kind != "old")
    calls = []
    load = torch.load

    def observe(path, **kw):
        assert kw["weights_only"] is True and kw["map_location"] == "cpu"
        calls.append(kw.get("mmap", False))
        if calls[-1] and kind in {"unsupported", "io_error"}:
            raise OSError(errno.ENOSYS if kind == "unsupported" else errno.EIO, "io")
        return load(path, **kw)

    monkeypatch.setattr(torch, "load", observe)
    if kind == "io_error":
        with pytest.raises(OSError, match="io"):
            starvla_slow._load_vlact_weights(path)
    else:
        assert torch.equal(tensor, starvla_slow._load_vlact_weights(path)["base"])
    assert calls == ([True, False] if kind in {"old", "unsupported"} else [True])


@pytest.mark.parametrize("mode", ["CAF_FRESH_INPUTS", "CAF_RESUME_INPUTS"])
def test_launch_timeout_is_separate_from_training(monkeypatch, mode):
    from scripts import run_pipeline as pipeline

    monkeypatch.delenv("CAF_STARTUP_TIMEOUT_S", raising=False)
    monkeypatch.delenv("CAF_FRESH_INPUTS", raising=False)
    monkeypatch.delenv("CAF_RESUME_INPUTS", raising=False)
    monkeypatch.setenv(mode, "1")
    assert pipeline._startup_timeout() == 600
    monkeypatch.setenv("CAF_STARTUP_TIMEOUT_S", "37")
    assert pipeline._startup_timeout() == 37
    monkeypatch.setenv(mode, "0")
    assert pipeline._startup_timeout() is None


def test_fresh_explicit_attempt_does_not_inherit_worker_suffix(monkeypatch):
    from scripts import run_pipeline as pipeline

    monkeypatch.setenv("CAF_FRESH_INPUTS", "1")
    monkeypatch.setenv("ARNOLD_ATTEMPT_ID", "different-worker")
    monkeypatch.setenv("ACTIONSKETCH_ATTEMPT_UUID", "a" * 32)
    monkeypatch.delenv("CAF_ATTEMPT_ID", raising=False)
    assert pipeline._current_job_id() == "a" * 32
    monkeypatch.setenv("CAF_ATTEMPT_ID", "shared")
    assert pipeline._current_job_id() == "shared"


def test_local_init_publication_only_keeps_the_shared_winner(tmp_path, monkeypatch):
    import concurrent.futures
    import threading
    from caf_vla import train_stage1_slow as train
    from caf_vla.ckpt_io import copy_model_input

    monkeypatch.setenv("CAF_CANCEL_FILE", str(tmp_path / "cancel.json"))
    shared = tmp_path / "nas" / "rc_12d_42.pt"
    expected = dict(seed=42, action_dim=12)
    local = [tmp_path / f"node-{node}" / shared.name for node in range(2)]
    models = [torch.nn.Linear(11, 12) for _ in local]
    barrier = threading.Barrier(2)
    save = torch.save

    def paired(*args, **kwargs):
        save(*args, **kwargs)
        barrier.wait(timeout=15)

    monkeypatch.setattr(torch, "save", paired)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(train._publish_initial_head, shared, m, expected, "cfg", local=p)
                for p, m in zip(local, models)]
        for job in jobs:
            job.result(timeout=25)
    assert sum(p.exists() for p in local) == 1
    winner = torch.load(shared, map_location="cpu", weights_only=True)
    meta = init_action_head.verify_init_payload(winner, "cfg", 42)

    scans = []
    digest = init_action_head._state_dict_sha256

    def counted(state):
        scans.append(True)
        return digest(state)

    monkeypatch.setattr(init_action_head, "_state_dict_sha256", counted)
    for p in local:
        copied = not p.is_file()
        if copied:
            copy_model_input(shared, p, threading.Event())
        assert p.read_bytes() == shared.read_bytes()
        for rank in range(8):
            model = torch.nn.Linear(11, 12)
            got = train._load_initial_head(shared, model, expected, "cfg", rank == 0,
                                           local=p, shared_local=not (copied and rank == 0))
            assert got == meta
            for key, value in model.state_dict().items():
                assert torch.equal(value, winner["state_dict"][key])
        with pytest.raises(RuntimeError, match="seed/config"):
            train._load_initial_head(shared, model, expected, "wrong", False, local=p, shared_local=True)
    assert len(scans) == 1
    assert not list(tmp_path.rglob("*.tmp"))
    winner["state_dict"]["weight"][0, 0] += 1
    save(winner, local[0])
    with pytest.raises(RuntimeError, match="state_dict SHA mismatch"):
        train._load_initial_head(shared, model, expected, "cfg", True, local=local[0])


def test_fresh_shared_head_uses_published_identity_no_tensor_digest(tmp_path, monkeypatch):
    import threading
    from caf_vla import train_stage1_slow as train
    from caf_vla.ckpt_io import copy_model_input

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected initialization hash")

    monkeypatch.setattr(train, "compute_module_state_sha256", forbidden)
    monkeypatch.setattr(train, "_state_dict_sha256", forbidden)
    monkeypatch.setattr(train, "_file_sha256", forbidden)
    monkeypatch.setattr(init_action_head, "_state_dict_sha256", forbidden)
    monkeypatch.setenv("CAF_CANCEL_FILE", str(tmp_path / "cancel.json"))
    source = tmp_path / "nas" / "head.pt"
    mine, peer = (tmp_path / node / source.name for node in ("first", "second"))
    model = torch.nn.Linear(11, 12)
    expected = dict(seed=42, action_dim=12)
    cfg = dict(hidden_size=42, diffusion_model_cfg=dict(dropout=0.0))
    train._publish_initial_head(source, model, expected, None, local=mine, action_config=cfg)
    train._publish_initial_head(source, torch.nn.Linear(11, 12), expected, None, local=peer, action_config=cfg)
    assert mine.exists() and not peer.exists()
    copy_model_input(source, peer, threading.Event())
    ids = set()
    for path in (mine, peer):
        for rank in range(8):
            restored = torch.nn.Linear(11, 12)
            meta = train._load_initial_head(source, restored, expected, None, rank == 0,
                                            local=path, action_config=cfg)
            assert not ({"state_sha256", "pt_state_sha256", "config_sha256"} & set(meta))
            ids.add(meta["publication_id"])
            for key, tensor in model.state_dict().items():
                assert torch.equal(tensor, restored.state_dict()[key])
    assert len(ids) == 1
    with pytest.raises(RuntimeError, match="seed/config"):
        train._load_initial_head(source, model, expected, None, False, local=mine, action_config=dict(cfg, hidden_size=41))
    with pytest.raises(RuntimeError, match="seed/config"):
        train._load_initial_head(source, model, expected, "strict", False, local=mine)


@pytest.mark.parametrize("storage", ["staged", "nas", "strict", "legacy", "unsupported", "io_error"])
def test_slow_export_mmap_is_local_and_exact(tmp_path, monkeypatch, storage):
    import errno

    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", "0" if storage == "strict" else "1")
    monkeypatch.setattr(starvla_slow, "is_nas_path", lambda path: storage == "nas")
    path = tmp_path / "export.pt"
    model = torch.nn.Linear(6, 4).to(dtype=torch.bfloat16)
    torch.save({"model_state_dict": model.state_dict(), "fold_train_episode_ids": [1, 2]}, path,
               _use_new_zipfile_serialization=storage != "legacy")
    calls = []
    original = torch.load

    def observe(p, **kwargs):
        assert kwargs["map_location"] == "cpu" and kwargs["weights_only"] is False
        calls.append(kwargs.get("mmap", False))
        if calls[-1] and storage in ("unsupported", "io_error"):
            raise OSError(errno.EINVAL if storage == "unsupported" else errno.EIO, "io")
        return original(p, **kwargs)

    monkeypatch.setattr(torch, "load", observe)
    if storage == "io_error":
        with pytest.raises(OSError, match="io"):
            starvla_slow._load_cpu_weights(path, weights_only=False, phase="slow_export")
        assert calls == [True]
        return
    raw = starvla_slow._load_cpu_weights(path, weights_only=False, phase="slow_export")
    clone = torch.nn.Linear(6, 4).to(dtype=torch.bfloat16)
    clone.load_state_dict(raw["model_state_dict"], strict=True)
    assert raw["fold_train_episode_ids"] == [1, 2]
    del raw
    for actual, expected in zip(clone.parameters(), model.parameters()):
        assert torch.equal(actual, expected)
    assert calls == ([False] if storage in ("nas", "strict") else
                     [True, False] if storage in ("legacy", "unsupported") else [True])
