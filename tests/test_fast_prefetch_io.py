import threading

import numpy as np
import pytest
import torch

from caf_vla.train_stage2_fast import (
    _mapped_wrist_prefetch_depth,
    _prefetch_ram_batches,
    _transfer_mapped_wrist_batch,
)


@pytest.mark.parametrize("depth", (1, 2, 4))
def test_prefetch_preserves_batches_and_rng(depth):
    indices = np.array([5, 2, 2, 0, 4, 3, 1, 5, 2, 4, 0, 1])
    rng = np.random.default_rng(21)
    reference_rng = np.random.default_rng(21)
    workers = set()

    def load(rows):
        workers.add(threading.get_ident())
        return rows, rng.integers(0, 4, len(rows))

    batches = list(_prefetch_ram_batches(load, indices, batch_size=2, batches=5, depth=depth))
    assert len(batches) == 5
    assert len(workers) == 1
    assert threading.get_ident() not in workers
    for index, (rows, values) in enumerate(batches):
        np.testing.assert_array_equal(rows, indices[index * 2 : index * 2 + 2])
        np.testing.assert_array_equal(values, reference_rng.integers(0, 4, len(rows)))
    assert rng.bit_generator.state == reference_rng.bit_generator.state


def test_prefetch_depth_configuration(monkeypatch):
    monkeypatch.delenv("CAF_FAST_MMAP_PREFETCH", raising=False)
    assert _mapped_wrist_prefetch_depth() == 2
    for value in (0, 4):
        monkeypatch.setenv("CAF_FAST_MMAP_PREFETCH", str(value))
        assert _mapped_wrist_prefetch_depth() == value
    monkeypatch.setenv("CAF_FAST_MMAP_PREFETCH", "5")
    with pytest.raises(ValueError, match="between 0 and 4"):
        _mapped_wrist_prefetch_depth()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires pinned CUDA transfers",
))])
def test_mapped_wrist_transfer_preserves_values_and_shared_storage(device):
    wrist = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3).bfloat16()
    step = torch.arange(2)
    if device == "cuda":
        wrist = wrist.pin_memory()
        assert wrist.is_pinned()
    batch = {"vis_tokens": wrist, "vis_anchor_tokens": wrist, "step_h": step, "unused": None}
    received = _transfer_mapped_wrist_batch(batch, device)
    assert received["vis_tokens"] is received["vis_anchor_tokens"]
    assert received["vis_tokens"].dtype == torch.float32
    torch.testing.assert_close(received["vis_tokens"].cpu(), wrist.float(), rtol=0, atol=0)
    torch.testing.assert_close(received["step_h"].cpu(), step, rtol=0, atol=0)
    assert received["unused"] is None
