import gc
import weakref

import pytest
import torch
from torch import nn

from scripts import verify_slow_backbone as verifier


class TinyVLM(nn.Module):
    def __init__(self, mismatch):
        super().__init__()
        self.embedding = nn.Embedding(4, 3)
        self.lm_head = nn.Linear(3, 4, bias=False)
        if mismatch == "embedding":
            self.lm_head.weight.data.copy_(self.embedding.weight.data)
        else:
            self.lm_head.weight = self.embedding.weight

    def get_input_embeddings(self):
        return self.embedding


class TinyPolicy(nn.Module):
    def __init__(self, mismatch):
        super().__init__()
        self.base = nn.Module()
        self.base.qwen_vl_interface = nn.Module()
        self.base.qwen_vl_interface.model = TinyVLM(mismatch)
        self.base.action_model = nn.Linear(3, 1)
        self.register_buffer("rotary", torch.tensor([1.0]), persistent=False)
        if mismatch == "head":
            self.base.action_model.bias.data[0] += 1
        if mismatch == "buffer":
            self.rotary[0] = 2
        self.expected_num_views = 2
        self.expected_action_horizon = 16
        self.expected_action_dim = 7
        self.expected_state_dim = 11
        self.mismatch = mismatch

    def forward(self, batch):
        features = self.base.qwen_vl_interface.model.embedding(torch.tensor([1, 2]))
        action = self.base.action_model(features).sum()
        if self.mismatch == "gradient":
            action = action + (action - action.detach())
        if self.mismatch == "loss":
            action = action + 1
        if self.mismatch == "nonfinite":
            action = action * torch.tensor(float("nan"))
        return {"action_loss": action}


@pytest.fixture
def assets(tmp_path):
    qwen = tmp_path / "qwen"
    qwen.mkdir()
    vlact = tmp_path / "vlact.pt"
    vlact.touch()
    exported = tmp_path / "exported"
    exported.mkdir()
    return qwen, vlact, exported


def _install_fake_load(monkeypatch, assets, mismatch=None):
    qwen, vlact, exported = assets
    calls = []
    previous = None

    def load(config, source, checkpoint):
        nonlocal previous
        gc.collect()
        if previous is not None:
            assert previous() is None
        assert source == (qwen if checkpoint is not None else exported)
        assert checkpoint in (vlact, None)
        calls.append((config, checkpoint))
        torch.manual_seed(42)
        injected = mismatch if checkpoint is None and "singletask" in config else None
        policy = TinyPolicy(injected)
        previous = weakref.ref(policy)
        audit = {"tied_embeddings": True, "config": config} if checkpoint is not None else None
        return policy, audit

    monkeypatch.setattr(verifier, "_load_policy", load)
    return calls


def test_verify_both_recipes_sequentially(assets, monkeypatch):
    calls = _install_fake_load(monkeypatch, assets)
    expected = [
        ("caf_robocasa_12d.yaml", assets[1]),
        ("caf_robocasa_12d.yaml", None),
        ("caf_singletask_100d.yaml", assets[1]),
        ("caf_singletask_100d.yaml", None),
    ]
    assert verifier.verify_export(*assets, device="cpu") == {
        "12d": {"tied_embeddings": True, "config": expected[0][0]},
        "7d": {"tied_embeddings": True, "config": expected[2][0]},
    }
    assert calls == expected


@pytest.mark.parametrize(
    ("mismatch", "error", "message"),
    [
        ("head", ValueError, "7d state differs for.*action_model.bias"),
        ("buffer", ValueError, "7d state differs for.*rotary"),
        ("embedding", ValueError, "7d input/output embedding binding differs"),
        ("loss", ValueError, "7d Slow action loss differs"),
        ("gradient", ValueError, "7d gradient differs for"),
        ("nonfinite", FloatingPointError, "non-finite training value"),
    ],
)
def test_verify_rejects_mismatch(assets, monkeypatch, mismatch, error, message):
    _install_fake_load(monkeypatch, assets, mismatch)
    with pytest.raises(error, match=message):
        verifier.verify_export(*assets, device="cpu")
