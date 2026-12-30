import numpy as np
import pytest
import torch

from caf_vla import a2c2_adapter as adapter


def test_readonly_rgb_slot_reuse(monkeypatch):
    frames = np.arange(11 * 6, dtype=np.uint8).reshape(11, 2, 1, 1, 3)
    frames.flags.writeable = False
    slots = [torch.empty((2, *frames.shape[1:]), dtype=torch.uint8) for _ in range(2)]
    monkeypatch.setattr(adapter, "_rgb_slots", lambda *args: slots)
    waits = []

    class Event:
        def __init__(self, batch):
            self.batch = batch
            self.expected = batch.clone()

        def synchronize(self):
            assert torch.equal(self.batch, self.expected)
            waits.append(self.batch.data_ptr())

    class Stream:
        count = 0

        def record_event(self):
            event = Event(slots[self.count % 2])
            self.count += 1
            return event

    stream = Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    batches = [batch.clone() for _, batch in adapter._rgb_batches(frames, 2)]
    assert waits == [slot.data_ptr() for slot in slots] * 2
    np.testing.assert_array_equal(torch.cat(batches).numpy(), frames)


def test_pin_failure_keeps_read_errors(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("pinned memory unavailable")

    class Broken:
        shape = (3, 2, 1, 1, 3)

        def __len__(self):
            return 3

        def __getitem__(self, key):
            raise OSError("read failure")

    monkeypatch.setattr(torch, "empty", unavailable)
    assert adapter._rgb_slots(Broken(), 2, "cuda") == []
    with pytest.raises(OSError, match="read failure"):
        next(adapter._rgb_batches(Broken(), 2, "cuda"))


def test_normalization_reuses_device_stats(monkeypatch):
    images = torch.arange(24, dtype=torch.uint8).reshape(2, 2, 2, 3)
    mean, std = (images.float().new_tensor(adapter.IMAGENET_STATS[k]) for k in ("mean", "std"))
    expected = ((images.float() / 255.0 - mean) / std).movedim(-1, -3)
    adapter._imagenet_stats.cache_clear()
    for _ in range(2):
        assert torch.equal(adapter.imagenet_normalize(images), expected)
    assert adapter._imagenet_stats.cache_info().hits == 1
    monkeypatch.setattr(adapter.os, "getpid", lambda: 0)
    assert torch.equal(adapter.imagenet_normalize(images), expected)
    assert adapter._imagenet_stats.cache_info().misses == 2
