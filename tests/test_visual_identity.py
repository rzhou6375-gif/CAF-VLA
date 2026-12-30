import json
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest

from caf_vla.visual_identity import cache_visual_source, require_online_visual, same_visual, visual_metadata, visual_source


SLOW = "a" * 64


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setenv("CAF_LOCAL_FAST_TRAIN", "1")
    monkeypatch.setenv("CAF_FAST_VERIFY", "1")
    return SimpleNamespace(
        visual_tap="pre_merger", token_layout="row_major", deepstack_idx=0, stop_layer=4,
        patch_size=16, merge_size=2, temporal_patch_size=2, num_tokens_256=256, out_dim=1024,
        img_mean=np.ones(3) / 2, img_std=np.ones(3) / 2,
        compute_prefix_weights_sha256=Mock(return_value="b" * 64),
    )


def test_new_cache_and_parity_do_not_digest_visual_tensors(tmp_path, model):
    anchor = visual_metadata(model, SLOW, tmp_path / "anchor.h5", anchor=True)
    with h5py.File(tmp_path / "anchor.h5", "w") as h:
        h.attrs.update(anchor)
    wrist = visual_metadata(model, SLOW, tmp_path / "wrist.npy", anchor=False)
    assert anchor == wrist == {"visual_source_v1": visual_source(model, SLOW)}
    (tmp_path / "wrist.json").write_text(json.dumps(wrist))
    assert visual_metadata(model, SLOW, tmp_path / "anchor.h5", anchor=True) == anchor
    with h5py.File(tmp_path / "anchor.h5", "r") as h:
        require_online_visual(model, SLOW, (h.attrs, "visual_prefix_sha256"), (wrist, "deepstack_visual_sha256"))
    with pytest.raises(ValueError):
        require_online_visual(model, "d" * 64, (anchor, "visual_prefix_sha256"))
    model.compute_prefix_weights_sha256.assert_not_called()


@pytest.mark.parametrize("key,value", [
    ("visual_tap", "deepstack"), ("token_layout", "merged_grid"), ("deepstack_idx", 1),
    ("stop_layer", 9), ("img_mean", np.zeros(3)), ("img_std", np.ones(3)), ("patch_size", 8),
])
def test_visual_source_includes_actual_processor_and_tap(model, key, value):
    source = visual_source(model, SLOW)
    setattr(model, key, value)
    assert not same_visual(source, "old", visual_source(model, SLOW), "old")
    with pytest.raises(ValueError):
        require_online_visual(model, SLOW, ({"visual_source_v1": source}, "missing"))


@pytest.mark.parametrize("old", ["anchor", "wrist", "candidate"])
def test_bridge_to_existing_output(tmp_path, model, old):
    folder = tmp_path / "features" / "rc24" / "motion_42"
    folder.mkdir(parents=True)
    if old == "anchor":
        with h5py.File(folder / "anchor.h5", "w") as f:
            f.attrs["visual_prefix_sha256"] = "b" * 64
    elif old == "wrist":
        (folder / "wrist.json").write_text(json.dumps({"deepstack_visual_sha256": "b" * 64}))
    else:
        path = tmp_path / "results" / "rc24" / "cand" / "test"
        path.mkdir(parents=True)
        (path / "STAGE2_COMPLETE.json").write_text("{}")
    anchor = old == "wrist"
    info = visual_metadata(model, SLOW, folder / (".attempt.anchor.h5" if anchor else ".attempt.wrist.npy"), anchor=anchor)
    sha = info["visual_prefix_sha256" if anchor else "deepstack_visual_sha256"]
    assert same_visual(info["visual_source_v1"], sha, None, "b" * 64)
    assert not same_visual(info["visual_source_v1"], sha, None, "c" * 64)
    model.compute_prefix_weights_sha256.assert_called_once_with()


def test_source_binding(model):
    attrs = {"visual_source_v1": visual_source(model, SLOW), "slow_ckpt_sha256": SLOW,
             "deepstack_idx": 0, "visual_tap": "pre_merger", "token_layout": "row_major"}
    assert cache_visual_source(attrs) == attrs["visual_source_v1"]
    for name in ("slow_ckpt_sha256", "deepstack_idx", "visual_tap", "token_layout"):
        with pytest.raises(ValueError, match=name):
            cache_visual_source({**attrs, name: "mismatch"})


def test_old_empty_schema_and_strict_mode(model, tmp_path, monkeypatch):
    assert same_visual(None, "", None, "")
    assert not same_visual(visual_source(model, SLOW), "", None, "")
    monkeypatch.setenv("CAF_FAST_VERIFY", "0")
    old = visual_metadata(model, SLOW, tmp_path / "wrist.npy", anchor=False)
    assert old == {"deepstack_visual_sha256": "b" * 64}
    model.compute_prefix_weights_sha256.reset_mock()
    require_online_visual(model, SLOW, *((old, "deepstack_visual_sha256"),) * 3)
    model.compute_prefix_weights_sha256.assert_called_once_with()
    with pytest.raises(ValueError):
        require_online_visual(model, SLOW, ({"deepstack_visual_sha256": "wrong"}, "deepstack_visual_sha256"))
