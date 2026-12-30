from pathlib import Path

import h5py
import numpy as np
import pytest

from caf_vla import data_pack, local_features
from caf_vla.geometry import ResidualScale6D
from test_caf_core import _synthetic_pack, cache


@pytest.mark.parametrize("hint", ["", "CAF_WRIST_BACKING", "CAF_PREPARED_WRIST"])
def test_large_wrist_uses_existing_local_copy_without_parent_hint(tmp_path, monkeypatch, hint):
    slow = _synthetic_pack(tmp_path)
    slow.checkpoint_identity["smoke_run"] = True
    anchor, wrist = tmp_path / "anchor.h5", tmp_path / "wrist.npy"
    cache.build_deepstack_wrist_cache(slow, tmp_path, wrist, device="cpu", slow_ckpt_sha256="slow")
    cache.build_anchor_cache_and_run_c1_audit(
        slow, tmp_path, "motion", anchor, tmp_path / "report.json", slow_ckpt_sha256="slow", run_c1_audit=False
    )
    ds = data_pack.Stage2CachedFastDataset(
        tmp_path, anchor, wrist, "r_gt", "fresh", ResidualScale6D(sigma=np.ones(6, dtype=np.float32)),
        fit_stats_file="fit_stats.json",
    )
    ds._expected_ds_shape = (331928, 256, 1024)
    monkeypatch.delenv("CAF_WRIST_BACKING", raising=False)
    monkeypatch.delenv("CAF_PREPARED_WRIST", raising=False)
    if hint:
        monkeypatch.setenv(hint, "parent")
    local = tmp_path / "local.npy"
    calls = []
    monkeypatch.setattr(data_pack, "prepared_fast_input", lambda p: calls.append(Path(p)) or local)
    mapped = []
    monkeypatch.setattr(local_features, "mapped_wrist", lambda p: (mapped.append(Path(p)), None))
    read = h5py.Dataset.__getitem__
    reads = []

    def observe(self, index):
        if self.name in ("/c_text", "/c_vis"):
            reads.append(self.name)
        return read(self, index)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", observe)
    ds.preload_caches_to_ram(zero_vlm_ctx=True)
    assert not reads and not ds._ram_cv.any() and not ds._ram_ct.any()
    assert calls == ([] if hint else [wrist])
    assert mapped == ([wrist] if hint else [local])
