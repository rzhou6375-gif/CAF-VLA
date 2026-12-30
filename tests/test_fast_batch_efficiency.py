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


def _ram_r_gt_dataset():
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

    return ds


def test_ram_r_gt_without_baseline_matches_probe_batch_and_rng():
    ds = _ram_r_gt_dataset()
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

@pytest.mark.parametrize("readout,feedback", [
    ("regime_split_gated", "fresh"), ("regime_split_gated", "stale"),
    ("live_kv", "fresh"), ("anchor_kv", "fresh"),
])
def test_fast_wrist_batch_uses_once_per_source_row(tmp_path, monkeypatch, readout, feedback):
    from caf_vla.train_stage2_fast import _transfer_mapped_wrist_batch

    ds = _ram_r_gt_dataset()
    ds.use_wrist_vis = True
    ds.visual_readout_mode = readout
    ds.feedback_mode = feedback
    ds._ram_ds_u16_t = None
    bits = torch.arange(48).reshape(3, 2, 8).bfloat16().view(torch.uint16).numpy()
    path = tmp_path / "wrist.npy"
    np.save(path, bits)
    ds._mapped_wrist = np.load(path, mmap_mode="r")
    rows = np.array([0, 0, 1, 1, 0, 1, 2])
    reference_rng = np.random.default_rng(110)
    actual_rng = np.random.default_rng(110)
    expected = ds.get_batch_from_ram(rows, "cpu", reference_rng, include_bt=False)
    obs = rows + expected["obs_step_h"].numpy()
    sel = obs if readout == "live_kv" else rows if readout == "anchor_kv" else np.concatenate([obs, rows])
    reads = []
    source = ds._mapped_wrist

    class CountingRows:
        shape = source.shape

        def __getitem__(self, index):
            reads.append(int(index))
            return source[index]

    ds._mapped_wrist = CountingRows()
    warm = ds.get_batch_from_ram(rows, "cpu", np.random.default_rng(110), include_bt=False)
    assert reads == sorted(set(sel))
    for field in ("vis_tokens", "vis_anchor_tokens"):
        if expected[field] is not None:
            assert torch.equal(warm[field], expected[field])
    reads.clear()
    gather = data_pack._gather_wrist_rows

    def cpu_only(arr, idx, *, pinned, cache=None):
        assert pinned is True
        return gather(arr, idx, pinned=False)

    monkeypatch.setattr(data_pack, "_gather_wrist_rows", cpu_only)
    host = ds.get_batch_from_ram(rows, "cpu", actual_rng, pin_mapped_wrist=True, host_steps=True, include_bt=False)
    assert reads == sorted(set(sel))
    assert ("_wrist_pair" in host) == (feedback == "fresh" and readout == "regime_split_gated")
    received = _transfer_mapped_wrist_batch(host, "cpu", host_steps=True)
    assert set(received) == set(expected)
    for key, value in expected.items():
        if value is None:
            assert received[key] is None
        else:
            torch.testing.assert_close(received[key], value, rtol=0, atol=0, check_stride=True)
    assert actual_rng.bit_generator.state == reference_rng.bit_generator.state
    assert (received["vis_tokens"] is received["vis_anchor_tokens"]) == (feedback == "stale")
    for name, index in [("vis_tokens", obs), ("vis_anchor_tokens", rows)]:
        if received[name] is not None:
            assert received[name].is_contiguous()
            assert torch.equal(received[name], torch.from_numpy(bits[index]).view(torch.bfloat16).float())


def test_gather_wrist_bit_patterns_and_bounds():
    bits = np.arange(65536, dtype=np.uint16).reshape(64, 16, 64)
    rows = np.r_[np.arange(63, -1, -1), 0, 63, 10]
    got = data_pack._gather_wrist_rows(bits, rows, pinned=False)
    np.testing.assert_array_equal(got.view(torch.uint16).numpy(), bits[rows])
    with pytest.raises(IndexError):
        data_pack._gather_wrist_rows(bits, np.array([0, 64]), pinned=False)


@pytest.mark.parametrize("mapped", [False, True])
def test_cached_context_identical_batches_and_rng(mapped):
    from caf_vla.train_stage2_fast import _transfer_mapped_wrist_batch

    ds = _ram_r_gt_dataset()
    rows = np.array([2, 0, 0, 1])
    base, cached = np.random.default_rng(778), np.random.default_rng(778)
    tables = (torch.from_numpy(ds._ram_ct), torch.from_numpy(ds._ram_cv))
    for _ in range(3):
        expected = ds.get_batch_from_ram(rows, "cpu", base, include_bt=False, host_steps=True)
        batch = ds.get_batch_from_ram(rows, "cpu", cached, include_bt=False, host_steps=True, defer_context=True)
        assert "c_text" not in batch and "c_vis" not in batch
        if mapped:
            batch = _transfer_mapped_wrist_batch(batch, "cpu", host_steps=True)
        idx = batch.pop("_context_rows")
        batch["c_text"], batch["c_vis"] = data_pack.context_rows(tables, idx)
        torch.testing.assert_close(batch, expected, atol=0, rtol=0, check_stride=True)
        hidden = torch.cat(tables, dim=-1)
        selected, = data_pack.context_rows((hidden,), idx)
        assert torch.equal(selected, hidden[idx.numpy()])
    assert base.bit_generator.state == cached.bit_generator.state


def test_context_cache_reserves_headroom_and_keeps_host_on_oom(monkeypatch):
    table = torch.arange(96, dtype=torch.float32).reshape(3, 32)
    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", "1")
    monkeypatch.setenv("CAF_GPU_SHARED", "0")
    assert data_pack.resident_context("cpu", table) is None
    calls = []

    def transfer(tensor, device):
        calls.append(device)
        if len(calls) == 2:
            raise torch.cuda.OutOfMemoryError()
        return tensor

    monkeypatch.setattr(torch.Tensor, "to", transfer)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (24 * 1024**3, 0))
    assert data_pack.resident_context("cuda", table) is None
    assert not calls
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (78 * 1024**3, 0))
    assert data_pack.resident_context("cuda", table, table.numpy()) is None
    assert len(calls) == 2
    assert data_pack.resident_context("cuda", table)[0] is table
    monkeypatch.setenv("CAF_GPU_SHARED", "1")
    assert data_pack.resident_context("cuda", table) is None
    assert len(calls) == 3
