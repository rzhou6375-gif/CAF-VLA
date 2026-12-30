from types import SimpleNamespace

import numpy as np
import pytest
import torch

from caf_vla import data_pack
from caf_vla.data_pack import Stage2CachedFastDataset
from caf_vla.geometry import ResidualScale6D


def _mapped_wrist(tmp_path, monkeypatch):
    bits = torch.arange(40, dtype=torch.float32).reshape(5, 2, 4).bfloat16().view(torch.uint16).numpy()
    path = tmp_path / "wrist.npy"
    np.save(path, bits)
    ds = Stage2CachedFastDataset.__new__(Stage2CachedFastDataset)
    ds._mapped_wrist = np.load(path, mmap_mode="r", allow_pickle=False)
    ds._ram_ds_u16_t = None
    monkeypatch.setattr(data_pack, "_WRIST_PROMOTION_CHUNK_BYTES", 32)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16 * 1024**3 + bits.nbytes, 0))
    empty = torch.empty

    def cpu_empty(shape, *, dtype, device):
        assert device == torch.device("cuda:0")
        assert dtype == torch.uint16
        return empty(shape, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch, "empty", cpu_empty)
    return ds, bits


def test_mapped_wrist_promotion_copies_in_chunks(tmp_path, monkeypatch):
    ds, bits = _mapped_wrist(tmp_path, monkeypatch)
    seen_rows = []
    from_numpy = torch.from_numpy

    def record_chunk(chunk):
        seen_rows.append(len(chunk))
        assert chunk.flags.writeable and chunk.flags.c_contiguous
        return from_numpy(chunk)

    monkeypatch.setattr(torch, "from_numpy", record_chunk)
    assert ds.promote_wrist_cache_to_cuda(torch.device("cuda:0")) == bits.nbytes
    assert seen_rows == [2, 2, 1]
    assert ds._mapped_wrist is None
    np.testing.assert_array_equal(ds._ram_ds_u16_t.numpy(), bits)


def test_mapped_wrist_promotion_oom_keeps_source(tmp_path, monkeypatch, capsys):
    ds, bits = _mapped_wrist(tmp_path, monkeypatch)
    source = ds._mapped_wrist
    from_numpy = torch.from_numpy
    transfers = []

    def fail_second_chunk(chunk):
        transfers.append(len(chunk))
        if len(transfers) == 2:
            raise torch.cuda.OutOfMemoryError("test")
        return from_numpy(chunk)

    monkeypatch.setattr(torch, "from_numpy", fail_second_chunk)
    assert ds.promote_wrist_cache_to_cuda(torch.device("cuda:0")) == 0
    assert transfers == [2, 2]
    assert ds._ram_ds_u16_t is None
    assert ds._mapped_wrist is source
    np.testing.assert_array_equal(ds._mapped_wrist, bits)
    assert "keeping host cache" in capsys.readouterr().out


@pytest.mark.parametrize("cache_gib,free_bytes", [(41, 80 * 1024**3), (40, 56 * 1024**3 - 1)])
def test_mapped_wrist_promotion_respects_existing_limits(monkeypatch, cache_gib, free_bytes):
    ds = Stage2CachedFastDataset.__new__(Stage2CachedFastDataset)
    ds._ram_ds_u16_t = None
    source = SimpleNamespace(nbytes=cache_gib * 1024**3)
    ds._mapped_wrist = source
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free_bytes, 0))
    assert ds.promote_wrist_cache_to_cuda(torch.device("cuda:0")) == 0
    assert ds._mapped_wrist is source
    assert ds._ram_ds_u16_t is None


def test_ram_r_gt_without_baseline_matches_probe_batch_and_rng():
    ds = Stage2CachedFastDataset.__new__(Stage2CachedFastDataset)
    ds._ram_loaded = True
    ds._ram_chunks = np.arange(84, dtype=np.float32).reshape(3, 2, 2, 7)
    ds._ram_ct = np.arange(12, dtype=np.float32).reshape(3, 4)
    ds._ram_cv = ds._ram_ct + 1
    ds._anc_t0 = np.arange(3)
    ds._anc_n_valid = np.full(3, 3)
    ds._anc_ep_start = np.zeros(3, dtype=np.int64)
    ds._anc_robot_id = ds._anc_ep_start
    ds._anc_task_id = ds._anc_ep_start
    ds._b1_A_by_tid = np.eye(6, dtype=np.float64)[None]
    ds._b1_b_by_tid = np.zeros((1, 6), dtype=np.float64)
    ds._flat_u_cmd = np.arange(18, dtype=np.float32).reshape(3, 6)
    ds._flat_b1_dm_gt = ds._flat_u_cmd * 0.5
    ds._flat_g_demo = np.zeros(3, dtype=np.float32)
    ds._flat_grip_n = np.zeros((3, 2), dtype=np.float32)
    ds._flat_dm_hist_n = np.zeros((3, 24), dtype=np.float32)
    ds._flat_rot6d = np.zeros((3, 6), dtype=np.float32)
    ds._flat_z_star = np.zeros(3, dtype=np.float32)
    ds._flat_robot_oh = np.zeros((3, 1), dtype=np.float32)
    ds._flat_arm_active = np.ones(3, dtype=np.float32)
    ds.train_horizon = 2
    ds.num_rollouts_k = 2
    ds.deterministic_h = None
    ds.clamp_tail_anchor = False
    ds.k4_empirical_plan_noise = 0.0
    ds.feedback_mode = "fresh"
    ds.include_robot_id = False
    ds.is_per_robot_scale = False
    ds.use_wrist_vis = False
    ds.residual_target_mode = "r_gt"
    ds.residual_scale = ResidualScale6D(sigma=np.ones(6, dtype=np.float32))
    ds.dm_norm = SimpleNamespace(unnormalize=lambda values: values)

    rows = np.array([2, 0, 0, 1])
    probe_rng = np.random.default_rng(123)
    batch_rng = np.random.default_rng(123)
    probe = ds.get_batch_from_ram(rows, "cpu", probe_rng)

    def unexpected_b1(values):
        pytest.fail("r_gt without b_t should not compute the nominal prediction")

    ds.dm_norm = SimpleNamespace(unnormalize=unexpected_b1)
    batch = ds.get_batch_from_ram(rows, "cpu", batch_rng, include_bt=False)
    assert probe.pop("b_t").shape == (4, 6)
    assert batch.keys() == probe.keys()
    for key, expected in probe.items():
        if expected is None:
            assert batch[key] is None
        else:
            assert torch.equal(batch[key], expected), key
    assert batch_rng.bit_generator.state == probe_rng.bit_generator.state
