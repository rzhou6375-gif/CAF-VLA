from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.fit_qfixed import _qfixed_wrist_pair


class ReadTracker:
    def __init__(self, source):
        self.source = source
        self.calls = []

    def __getitem__(self, rows):
        self.calls.append(rows.copy())
        return self.source[rows]


@pytest.mark.parametrize("storage", ["mapped", "tensor"])
@pytest.mark.parametrize("horizon,batch_start,feedback", [
    (8, 0, "fresh"),
    (8, 256, "fresh"),
    (7, 256, "fresh"),
    (8, 256, "stale"),
])
def test_qfixed_wrist_inputs_match_legacy_bits(storage, horizon, batch_start, feedback, monkeypatch):
    bits = np.resize(np.array([0x8000, 0x7FC1, 0x7F80, 0x3F80, 0xBF80, 0x4100], dtype=np.uint16), (267, 2, 2))
    bits[:, 1, 1] = np.arange(len(bits), dtype=np.uint16)
    actual_rows = np.arange(batch_start, min(batch_start + 256, len(bits)), dtype=np.int64)
    anchor_rows = actual_rows // horizon * horizon
    obs_rows = anchor_rows if feedback == "stale" else actual_rows
    mapped = ReadTracker(bits) if storage == "mapped" else None
    ram = torch.from_numpy(bits) if storage == "tensor" else None
    ds = SimpleNamespace(_mapped_wrist=mapped, _ram_ds_u16_t=ram, feedback_mode=feedback)
    host_reads = []
    select = torch.index_select

    def checked_select(source, dim, rows):
        assert source.dtype != torch.uint16
        if source.dtype == torch.bfloat16:
            host_reads.append(rows.cpu().numpy().copy())
        return select(source, dim, rows)

    monkeypatch.setattr(torch, "index_select", checked_select)
    live, anchor = _qfixed_wrist_pair(ds, obs_rows, anchor_rows, "cpu")
    expected_live = torch.from_numpy(bits[obs_rows]).view(torch.bfloat16).float()
    expected_anchor = torch.from_numpy(bits[anchor_rows]).view(torch.bfloat16).float()
    assert torch.equal(live.view(torch.int32), expected_live.view(torch.int32))
    assert torch.equal(anchor.view(torch.int32), expected_anchor.view(torch.int32))
    assert live.is_contiguous() and anchor.is_contiguous()
    assert (live is anchor) is (feedback == "stale")
    actual_reads = mapped.calls if mapped is not None else host_reads
    expected_reads = [obs_rows, anchor_rows] if horizon == 7 else [obs_rows]
    assert len(actual_reads) == len(expected_reads)
    for actual, expected in zip(actual_reads, expected_reads, strict=True):
        np.testing.assert_array_equal(actual, expected)
