import io

import h5py
import numpy as np
import pytest
import torch

from caf_vla import a2c2_adapter, cache_builder, data_pack, spindle


def test_oof_reads_only_out_of_fold_rows():
    mask = np.array([True, True, False, False, True, False])
    reads = []

    class Rows:
        shape = (len(mask), 2)
        dtype = np.dtype(np.float32)

        def __init__(self, fold):
            self.fold = fold

        def __getitem__(self, index):
            rows = np.arange(len(mask))[index]
            assert np.all(mask[rows] != self.fold)
            reads.extend(rows)
            return np.full((len(rows), 2), self.fold, self.dtype)

    result = cache_builder._stitch_fold_rows({"x": Rows(True)}, {"x": Rows(False)}, "x", mask)
    assert reads == list(range(len(mask)))
    np.testing.assert_array_equal(result, np.repeat((~mask)[:, None], 2, axis=1))


def test_worker_columns_reuse_closed_parent_file_and_invalidate(tmp_path):
    ds = data_pack.MimicGenStage1Dataset.__new__(data_pack.MimicGenStage1Dataset)
    ds.h5_path = str(tmp_path / "fit.h5")
    ds.manifest = {"manifest_sha256": "manifest"}
    ds.split = "fit"
    ds.target_type = "cmd"
    ds.action_dim = 7
    ds.ep_keys = ["ep"]
    ds.index_map = [(0, 0)]
    ds._enable_lowdim_cache = True
    ds._lowdim_cache = None
    ds._h5 = None
    with h5py.File(ds.h5_path, "w") as f:
        ep = f.create_group("episodes/ep")
        ep["state_11d"] = np.ones((2, 11))
        ep["actions_cmd_7d"] = np.zeros((1, 7))
    ds.preload_worker_columns()
    parent = ds._lowdim_cache
    assert not parent["ep"]["state_11d"].flags.writeable
    with ds._ensure_open() as child:
        assert ds._ensure_lowdim_cache(child) is parent
    with h5py.File(ds.h5_path, "a") as f:
        f["episodes/ep/state_11d"][0, 0] = 42
        f["extra"] = np.arange(1000)
    with h5py.File(ds.h5_path, "r") as changed:
        assert ds._ensure_lowdim_cache(changed)["ep"]["state_11d"][0, 0] == 42


@pytest.mark.parametrize("module", [spindle, a2c2_adapter])
def test_adapter_bytes_still_validate_identity(monkeypatch, module):
    monkeypatch.setattr(module, "stage_ckpt_for_load", lambda _: pytest.fail("staged input twice"))
    stream = io.BytesIO()
    torch.save({"smoke_run": True}, stream)
    stream.seek(0)
    with pytest.raises(PermissionError, match="mismatch"):
        if module is spindle:
            spindle.Spindle.load(stream, "Panda", "slow", "cpu")
        else:
            a2c2_adapter.A2C2Adapter.load(stream, "manifest", "slow", "cpu", num_inference_timesteps=4)


@pytest.mark.parametrize("fast, resume", [(1, 1), (0, 1), (1, 0)])
def test_csdw_resume_checks_trajectories_once(tmp_path, monkeypatch, fast, resume):
    from caf_vla import build_pack

    monkeypatch.setenv("CAF_FRESH_INPUTS", "0")
    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", str(fast))
    monkeypatch.setenv("CAF_RESUME_INPUTS", "1")
    monkeypatch.setenv("CAF_RESUME_PREBUILT", str(resume))
    local = tmp_path / "prepared" / "fit_256.hdf5"
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    reads = []
    manifest = {"trajectory_sha256": "trajectory"}

    def verify(parent, doc):
        reads.append(parent)
        assert doc is manifest
        return doc["trajectory_sha256"]

    monkeypatch.setattr(build_pack, "verified_trajectory_sha256", verify)
    for rank in range(8):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
        assert data_pack._csdw_trajectory_digest(local, manifest) == "trajectory"
    assert reads == [local.parent] * (1 if fast and resume else 8)


def test_fast_identity_uses_open_cache_attributes_only(monkeypatch):
    from types import SimpleNamespace
    from caf_vla.train_stage2_fast import _validate_cache_identity

    attrs = dict(seed=42, normalizer_sha256="n", manifest_sha256="m", slow_ckpt_sha256="s",
                 target_type="motion", smoke_run=False, use_csdw_weights=False,
                 checkpoint_format="raw_bf16", ema_applied=False, euler_accum_dtype="torch.float32")
    dataset = SimpleNamespace(anchor_identity=data_pack._cache_identity(attrs),
                              wrist_identity=data_pack._cache_identity(attrs),
                              anchor_action_param_dtype="torch.bfloat16", normalizer_sha256="n",
                              anchor_allow_tf32=False, wrist_allow_tf32=False)
    monkeypatch.setattr(h5py, "File", lambda *_: pytest.fail("anchor reopened"))
    monkeypatch.setattr(data_pack, "open_wrist_cache", lambda *_: pytest.fail("wrist reopened"))
    assert _validate_cache_identity(dataset) == 42
    dataset.wrist_identity["seed"] = 43
    with pytest.raises(RuntimeError, match="seed"):
        _validate_cache_identity(dataset)
