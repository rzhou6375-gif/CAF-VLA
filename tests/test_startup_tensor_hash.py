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
