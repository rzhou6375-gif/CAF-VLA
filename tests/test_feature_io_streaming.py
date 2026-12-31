from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from caf_vla import cache_builder as cache


class _Wrist:
    num_tokens_256 = 1
    out_dim = 2
    deepstack_idx = 0
    visual_tap = "pre_merger"
    token_layout = "row_major"

    def compute_prefix_weights_sha256(self):
        return "prefix"

    def __call__(self, rgb):
        pixels = rgb[:, 0, 0, 0].float()
        return torch.stack((pixels, 1 + pixels / 8), dim=-1).unsqueeze(1)


class _Slow:
    expected_state_dim = 11
    checkpoint_identity = {"seed": 42}

    def __init__(self):
        action_model = torch.nn.Linear(1, 1)
        action_model.num_inference_timesteps = 4
        self.base = SimpleNamespace(action_model=action_model, qwen_vl_interface=SimpleNamespace(model=None))
        self.deepstack = _Wrist()
        self.calls = []

    def eval(self):
        pass

    def extract_slow_anchor_bundle(self, examples, num_rollouts_k, rollout_seeds):
        rows = [int(ex["image"][-1, 0, 0, 0]) for ex in examples]
        langs = [ex["lang"] for ex in examples]
        self.calls.append((rows, langs, rollout_seeds))
        states = torch.tensor([float(ex["state"][0, 0]) for ex in examples])
        row_ids = torch.tensor(rows, dtype=torch.float32)
        seeds = torch.tensor(rollout_seeds).remainder(1024).float()
        preds = (seeds + row_ids[:, None])[:, :, None, None].expand(-1, num_rollouts_k, 16, 7)
        return {
            "pred_norm_chunks": preds,
            "c_text": torch.stack((row_ids, states), dim=1),
            "c_vis": torch.stack((states, row_ids), dim=1),
        }


@pytest.fixture
def feature_pack(tmp_path, monkeypatch):
    manifest = dict(
        fit_episode_keys=["fit_a", "fit_b"], fit_episode_tasks=["task", "task"],
        fit_episode_langs=["lift", "place"], fit_episode_lengths=[10, 9],
        holdout_episode_keys=["held"], holdout_episode_tasks=["task"],
        holdout_episode_langs=["push"], manifest_sha256="manifest",
    )
    offsets = np.array([0, 9, 17, 27])
    rgb_path = tmp_path / "rgb.npy"
    np.save(rgb_path, np.broadcast_to(np.arange(27, dtype=np.uint8)[:, None, None, None, None], (27, 2, 2, 2, 3)))

    def load_rgb(_path, _manifest, fit_only):
        frames = np.load(rgb_path, mmap_mode="r", allow_pickle=False)
        return (frames[:17], offsets[:3]) if fit_only else (frames, offsets)

    monkeypatch.setattr(cache, "read_manifest", lambda _: manifest)
    monkeypatch.setattr(cache, "load_rgb_frames", load_rgb)
    monkeypatch.setattr(cache, "resolve_robot_by_task", lambda _: {"task": "Panda"})
    monkeypatch.setattr(cache, "get_vlm_hidden_size", lambda _: 2)
    stats_file = tmp_path / "stats.json"
    stats_file.write_text("{}", encoding="ascii")
    monkeypatch.setattr(cache, "resolve_stats_path", lambda *_: stats_file)
    monkeypatch.setattr(cache, "resolve_stats_bundle", lambda *args, **kwargs: dict(
        state_encoder=SimpleNamespace(state_dim=11, encode_state=lambda state, _: state),
        u_norm=SimpleNamespace(normalize=lambda x: x), dm_norm=None, normalizer_sha256="norm",
    ))
    for split, keys in (("fit", ["fit_a", "fit_b"]), ("holdout", ["held"])):
        with h5py.File(tmp_path / f"{split}_256.hdf5", "w") as pack:
            for key in keys:
                episode = pack.create_group(f"episodes/{key}")
                index = ["fit_a", "fit_b", "held"].index(key)
                rows = np.arange(offsets[index], offsets[index + 1], dtype=np.float32)
                episode["state_11d"] = np.broadcast_to(-rows[:, None], (len(rows), 11))
                episode["actions_cmd_7d"] = np.zeros((len(rows), 7), dtype=np.float32)
                episode["z_star"] = np.ones((len(rows), 4), dtype=np.float32)
    return tmp_path


def _legacy_rgb_batches(prefetch, frames, frame_start, count, batch_size, *, wrist_only=False):
    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        selection = slice(frame_start + start, frame_start + end)
        rgb = frames[selection, -1].copy() if wrist_only else frames[selection]
        yield start, end, rgb


def test_streaming_cache_matches_serial_outputs_and_rollout_order(feature_pack, monkeypatch):
    reports = []

    def evaluate(*groups):
        reports.append([[value.tolist() for value in group["task"]] for group in groups])
        return {"c1_pass_two_stage_direct": True}

    monkeypatch.setattr(cache, "compute_stratified_c1_report", evaluate)

    def build(label):
        wrapper = _Slow()
        anchor = feature_pack / f"{label}.h5"
        wrist = feature_pack / f"{label}.npy"
        report = feature_pack / f"{label}-c1.json"
        cache.build_anchor_cache_and_run_c1_audit(
            wrapper, feature_pack, "cmd", anchor, report, batch_size=4, num_rollouts_k=3, rng_seed=97,
        )
        cache.build_deepstack_wrist_cache(wrapper, feature_pack, wrist, batch_size=4, device="cpu")
        return wrapper.calls, anchor, wrist, report

    with monkeypatch.context() as serial:
        serial.setattr(cache, "_rgb_batches", _legacy_rgb_batches)
        serial.setattr(cache, "_anchor_chunk_rows", lambda *args: 1)
        old_calls, old_anchor, old_wrist, old_report = build("old")
    calls, anchor, wrist, report = build("new")

    assert calls == old_calls
    assert [len(rows) for rows, _, _ in calls] == [4, 4, 1, 4, 4, 4, 4, 2]
    for rows, langs, seeds in calls:
        k = 1 if langs[0] == "push" else 3
        assert seeds == [[cache.rollout_seed(97, row, rollout) for rollout in range(k)] for row in rows]
    assert reports[0] == reports[1]
    with h5py.File(old_anchor, "r") as old, h5py.File(anchor, "r") as new:
        assert dict(new.attrs) == dict(old.attrs)
        for name in ("pred_norm_chunks", "c_text", "c_vis"):
            assert old[name].chunks[0] == 1
            assert new[name].chunks[0] == 17
            np.testing.assert_array_equal(new[name][:], old[name][:])
            np.testing.assert_array_equal(new[name][13], old[name][13])
    assert report.read_bytes() == old_report.read_bytes()
    assert wrist.with_suffix(".json").read_bytes() == old_wrist.with_suffix(".json").read_bytes()
    np.testing.assert_array_equal(np.load(wrist), np.load(old_wrist))
    assert cache._anchor_chunk_rows(2000, 448, 2560) == 32
    assert cache._anchor_chunk_rows(2000, 448, 32768) == 4


def test_one_rgb_batch_is_read_ahead():
    reads = []
    second = Event()

    class Frames:
        def __getitem__(self, selection):
            reads.append((selection.start, selection.stop, get_ident()))
            if selection.start == 2:
                second.set()
            return np.arange(selection.start, selection.stop, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=1) as prefetch:
        batches = cache._rgb_batches(prefetch, Frames(), 0, 5, 2)
        start, end, rgb = next(batches)
        assert (start, end, rgb.tolist()) == (0, 2, [0, 1])
        assert second.wait(timeout=3)
        assert [(start, end) for start, end, _ in reads] == [(0, 2), (2, 4)]
        assert [(start, end, rgb.tolist()) for start, end, rgb in batches] == [(2, 4, [2, 3]), (4, 5, [4])]
    first_thread, second_thread, third_thread = [thread_id for _, _, thread_id in reads]
    assert first_thread == get_ident() and second_thread == third_thread != first_thread


@pytest.mark.parametrize("kind", ["anchor", "wrist"])
def test_rgb_read_error_preserves_existing_cache(feature_pack, monkeypatch, kind):
    read_batch = cache._read_rgb_batch

    def fail(frames, start, end, wrist_only):
        if start == 4:
            raise OSError("injected RGB prefetch failure")
        return read_batch(frames, start, end, wrist_only)

    monkeypatch.setattr(cache, "_read_rgb_batch", fail)
    output = feature_pack / ("cache.h5" if kind == "anchor" else "cache.npy")
    metadata = feature_pack / ("c1.json" if kind == "anchor" else "cache.json")
    output.write_bytes(b"old cache")
    metadata.write_bytes(b"old metadata")
    with pytest.raises(OSError, match="injected RGB prefetch failure"):
        if kind == "anchor":
            cache.build_anchor_cache_and_run_c1_audit(
                _Slow(), feature_pack, "cmd", output, metadata, batch_size=4, run_c1_audit=False,
            )
        else:
            cache.build_deepstack_wrist_cache(_Slow(), feature_pack, output, batch_size=4, device="cpu")
    assert output.read_bytes() == b"old cache"
    assert metadata.read_bytes() == b"old metadata"
    assert not list(feature_pack.glob(f".{output.name}.*.tmp"))


@pytest.mark.parametrize("rows", [32, 64, 128, 256])
def test_anchor_chunk_override_only_changes_layout(tmp_path, monkeypatch, rows):
    monkeypatch.setenv("CAF_ANCHOR_CHUNK_ROWS", str(rows))
    values = np.random.default_rng(7).standard_normal((259, 2560), dtype=np.float32)
    n = cache._anchor_chunk_rows(len(values), 448, 2560)
    assert n == rows and cache._anchor_chunk_rows(17, 448, 2560) == 17
    with h5py.File(tmp_path / "anchor.h5", "w") as f:
        f.create_dataset("c_vis", data=values, chunks=(n, 2560))
    with h5py.File(tmp_path / "anchor.h5") as f:
        assert f["c_vis"][:].tobytes() == values.tobytes()
