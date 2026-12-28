from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from caf_vla import ckpt_io
from caf_vla import train_stage1_slow as train


@pytest.mark.parametrize("mode", ["staged", "small_disk", "off"])
def test_published_head_uses_one_input_for_all_local_ranks(tmp_path, monkeypatch, mode):
    work = tmp_path / "work"
    cache = tmp_path / "cache"
    source = work / "init" / "head.pt"
    model = torch.nn.Linear(2, 3)
    expected = {"seed": 42}
    train._publish_initial_head(source, model, expected, "cfg")
    payload = source.read_bytes()

    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("CAF_LOCAL_CKPT_MAX_GB", "1")
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(work))
    monkeypatch.setenv("CAF_REQUIRE_NASTK", "0")
    monkeypatch.setenv("CAF_STAGE_CKPT", "0" if mode == "off" else "auto")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    monkeypatch.setattr(ckpt_io.shutil, "disk_usage", lambda _: SimpleNamespace(
        free=(2 if mode == "small_disk" else 10) << 30,
    ))

    shared_input = []
    attempts = []
    real_stage = train.stage_ckpt_for_load

    def stage(path):
        attempts.append(path)
        return real_stage(path)

    def broadcast(selection, src):
        assert src == 0
        if shared_input:
            selection[:] = shared_input
        else:
            shared_input.extend(selection)

    monkeypatch.setattr(train, "stage_ckpt_for_load", stage)
    monkeypatch.setattr(train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(train.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(train.dist, "broadcast_object_list", broadcast)

    with train._shared_initial_head_input(source, primary=True) as main_path:
        with train._shared_initial_head_input(source, primary=False) as peer_path:
            assert main_path == peer_path
            assert attempts == [source]
            assert main_path == Path(shared_input[0])
            if mode == "staged":
                assert main_path.is_relative_to(cache)
                assert list((cache / "meta").glob("*.pid.launch.*"))
                assert ckpt_io.prune_unpinned_cache() == (0, 0)
            else:
                assert main_path == source
                assert not list((cache / "entries").glob("*"))

            for rank, path in enumerate((main_path, peer_path)):
                restored = torch.nn.Linear(2, 3)
                train._load_initial_head(source, restored, expected, "cfg", rank == 0, local=path)
                for field, tensor in model.state_dict().items():
                    torch.testing.assert_close(restored.state_dict()[field], tensor)

    assert not list((cache / "meta").glob("*.pid.*"))
    assert source.read_bytes() == payload
    assert {path.name for path in source.parent.iterdir()} == {"head.pt", "head.meta.json"}
