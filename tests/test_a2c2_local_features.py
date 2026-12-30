import io
import tempfile
from threading import get_ident
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from caf_vla import a2c2_adapter as adapter
from caf_vla import local_features


@pytest.mark.parametrize("fs,accepted", [("ext4", True), ("xfs", True), ("nfs4", False), ("overlay", False)])
def test_local_scratch_mount_id(fs, accepted, monkeypatch):
    class ProcFile:
        def __init__(self, path):
            self.path = path

        def read_text(self, **kwargs):
            assert self.path.endswith("/12")
            return "mnt_id:\t75\n"

        def open(self, **kwargs):
            assert self.path.endswith("/mountinfo")
            return io.StringIO("74 1 8:1 / / rw - ext4 /dev/sda rw\n"
                               f"75 74 0:43 / /tmp rw - {fs} scratch rw\n")

    monkeypatch.setattr(local_features, "Path", ProcFile)
    assert local_features._local_disk(12) is accepted


@pytest.mark.parametrize("condition", ["local", "network", "no_space", "unavailable", "sparse", "race"])
def test_reservation_requires_actual_blocks_and_headroom(condition, monkeypatch):
    size = 4096
    floor = 60 << 30
    backing = io.BytesIO()
    backing.fileno = lambda: 101
    closed_dirs = []
    checks = []
    created = []
    allocations = []

    def available(fd):
        assert fd == 100
        checks.append(fd)
        if len(checks) == 1:
            return floor + size - (condition == "no_space")
        return floor - (condition == "race")

    def allocate(fd, offset, requested):
        assert (fd, offset, requested) == (101, 0, size)
        allocations.append(requested)
        if condition == "unavailable":
            raise OSError("cannot reserve")

    def temporary(*, dir):
        assert dir == "/proc/self/fd/100"
        created.append(dir)
        return backing

    monkeypatch.setattr(local_features, "os", SimpleNamespace(
        O_RDONLY=0, O_DIRECTORY=1, open=lambda path, flags: 100, close=closed_dirs.append,
        fstat=lambda fd: SimpleNamespace(st_blocks=7 if condition == "sparse" else 8),
        posix_fallocate=allocate,
    ))
    monkeypatch.setattr(local_features, "_local_disk", lambda fd: condition != "network")
    monkeypatch.setattr(local_features, "_available_bytes", available)
    monkeypatch.setattr(local_features, "tempfile", SimpleNamespace(TemporaryFile=temporary))
    result = local_features._reserve_local_features(size)
    assert closed_dirs == [100]
    if condition in ("network", "no_space"):
        assert not created
        assert allocations == []
    else:
        assert allocations == [size]
    if condition == "local":
        assert result is backing and not backing.closed
        assert len(checks) == 2
        backing.close()
    else:
        assert result is None
        if created:
            assert backing.closed


@pytest.fixture
def rgb_features(monkeypatch):
    rgb = np.arange(5 * 2 * 8 * 8 * 3, dtype=np.uint8).reshape(5, 2, 8, 8, 3)

    def layer4(encoder, pixels):
        return pixels[..., 0].float().unsqueeze(2).expand(-1, -1, 512, -1, -1)

    monkeypatch.setattr(adapter, "layer4", layer4)
    return rgb


def test_training_local_maps_match_shared_and_close(tmp_path, monkeypatch, rgb_features):
    expected = adapter.build_feature_cache(None, rgb_features, tmp_path / "expected.npy", "cpu", 2)
    backing = tempfile.TemporaryFile(dir=tmp_path)
    backing.truncate(expected.nbytes)
    monkeypatch.setattr(adapter, "_reserve_local_features", lambda size: backing)
    output = tmp_path / "shared.npy"
    with adapter._training_feature_maps(None, rgb_features, output, "cpu", 2) as local:
        assert isinstance(local, np.memmap)
        np.testing.assert_array_equal(local, expected)
        assert not output.exists() and not backing.closed
    assert backing.closed and local._mmap.closed
    expected._mmap.close()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["expected.npy"]


def test_training_keeps_shared_fallback_and_cleans_on_error(tmp_path, monkeypatch, rgb_features):
    monkeypatch.setattr(adapter, "_reserve_local_features", lambda size: None)
    output = tmp_path / "shared.npy"
    with adapter._training_feature_maps(None, rgb_features, output, "cpu", 2) as shared:
        np.testing.assert_array_equal(shared[:, :, 0], rgb_features[..., 0])
    assert shared._mmap.closed and output.exists()

    def broken(encoder, pixels):
        raise ValueError("bad features")

    monkeypatch.setattr(adapter, "layer4", broken)
    with pytest.raises(ValueError, match="bad features"):
        adapter.build_feature_cache(None, rgb_features, output, "cpu", 2)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["shared.npy"]

    backing = tempfile.TemporaryFile(dir=tmp_path)
    backing.truncate(len(rgb_features) * 2 * 512 * 8 * 8 * 4)
    monkeypatch.setattr(adapter, "_reserve_local_features", lambda size: backing)
    with pytest.raises(ValueError, match="bad features"):
        with adapter._training_feature_maps(None, rgb_features, output, "cpu", 2):
            pytest.fail("invalid features were published")
    assert backing.closed
    assert sorted(path.name for path in tmp_path.iterdir()) == ["shared.npy"]


@pytest.mark.parametrize("consume", [1, 7])
def test_pinned_prefetch_only_commits_delivered_samples(consume, monkeypatch):
    main_thread = get_ident()
    pin_calls = []

    empty = torch.empty

    def allocate(*args, pin_memory=False, **kwargs):
        assert pin_memory
        pin_calls.append(get_ident())
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate)
    rng, preview_rng, expected_rng = (np.random.default_rng(42) for _ in range(3))
    lengths = [11, 8]
    batches = adapter.anchor_batches(lengths, rng, 3)
    preview = adapter.anchor_batches(lengths, preview_rng, 3), preview_rng
    reference = adapter.anchor_batches(lengths, expected_rng, 3)
    maps = np.arange(17 * 4, dtype=np.float32).reshape(17, 4)
    samples = adapter._training_batches(
        batches, rng, 4, 7, maps, device="cuda", prefetch_depth=4, preview=preview
    )
    for _ in range(consume):
        actual = next(samples)
        row = next(reference)
        k = expected_rng.integers(4, size=len(row[0]))
        for result, expected in zip(actual, (*row, k, maps[row[2]]), strict=True):
            np.testing.assert_array_equal(result, expected)
        assert rng.bit_generator.state == expected_rng.bit_generator.state
    samples.close()
    assert rng.bit_generator.state == expected_rng.bit_generator.state
    assert consume <= len(pin_calls) <= 7
    assert len(set(pin_calls)) == 1 and main_thread not in pin_calls


def test_pinned_a2c2_reads_only_selected_rows_and_preserves_bits(tmp_path, monkeypatch):
    bits = np.array([0x80000000, 0x7FC0ABCD, 0x3F800000, 0x00000001,
                     0xFF800000, 0x00000000], dtype=np.uint32).reshape(3, 2)
    path = tmp_path / "cache.npy"
    np.save(path, bits.view(np.float32))
    maps = np.load(path, mmap_mode="r")

    class RowReads:
        dtype = maps.dtype
        shape = maps.shape

        def __getitem__(self, row):
            assert isinstance(row, np.integer)
            return maps[row]

    empty = torch.empty
    allocated = []

    def allocate(*args, pin_memory=False, **kwargs):
        assert pin_memory
        allocated.append(empty(*args, **kwargs))
        return allocated[-1]

    monkeypatch.setattr(torch, "empty", allocate)
    rows = np.array([2, 0, 2, -2, 1], dtype=np.int64)
    starts = iter([(rows, rows, rows)])
    with adapter.closing(adapter._training_batches(
        starts, np.random.default_rng(1), 1, 1, RowReads(), device="cuda"
    )) as batches:
        actual = next(batches)[-1]
        assert allocated == [actual]
        np.testing.assert_array_equal(actual.numpy().view(np.uint32), bits[rows])

    for invalid in (3, -4):
        rows = np.array([0, invalid], dtype=np.int64)
        starts = iter([(rows, rows, rows)])
        with adapter.closing(adapter._training_batches(
            starts, np.random.default_rng(1), 1, 1, RowReads(), device="cuda"
        )) as batches:
            with pytest.raises(IndexError):
                next(batches)
    maps._mmap.close()


@pytest.mark.parametrize("local,fresh,resume,expected", [
    ("1", "1", "0", True), ("1", "0", "1", True), ("1", "0", "0", False), ("0", "1", "1", False),
])
def test_resnet_fast_validation_requires_preverified_launcher(local, fresh, resume, expected, monkeypatch):
    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", local)
    monkeypatch.setenv("CAF_FRESH_INPUTS", fresh)
    monkeypatch.setenv("CAF_RESUME_PREBUILT", resume)
    assert adapter._preverified_resnet() is expected


def test_reject_unbounded_map_prefetch():
    samples = adapter._training_batches(iter(()), None, 1, 1, np.zeros(1), prefetch_depth=5)
    with pytest.raises(ValueError, match="between 1 and 4"):
        next(samples)
