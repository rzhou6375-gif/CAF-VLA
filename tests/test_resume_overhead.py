import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from caf_vla import train_stage1_slow as slow


def test_resume_cadence_keeps_early_checkpoint_and_terminal_behavior():
    maximum = 75000
    rc = [s for s in range(1, maximum + 1) if slow._should_save_resume(s, maximum, maximum, 2000, 3000)]
    assert rc == list(range(2000, maximum, 3000))
    for previous in range(2000, maximum, 2000):
        following = next((step for step in rc if step > previous), maximum)
        assert 0 < following - previous <= 3000

    legacy = [s for s in range(1, 14001) if slow._should_save_resume(s, 14000, 14000, 2000, 2000)]
    assert legacy == list(range(2000, 14000, 2000))
    assert slow._should_save_resume(1275, 1275, maximum, 2000, 3000)
    assert slow._should_save_resume(6800, 6800, maximum, 2000, 3000)
    assert not slow._should_save_resume(maximum, maximum, maximum, 2000, 3000)


def test_missing_old_resume_remains_fail_closed_with_new_interval(tmp_path):
    log = tmp_path / "train_log.jsonl"
    log.write_text('{"step":1999}\n', encoding="utf-8")
    assert slow.discover_resume_state(tmp_path, resume_save_every_steps=3000, resume_first_save_steps=2000) is None
    log.write_text('{"step":2000}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="refusing to silently restart from step 0"):
        slow.discover_resume_state(tmp_path, resume_save_every_steps=3000, resume_first_save_steps=2000)


def test_prepared_resume_requires_complete_binding_and_active_source(tmp_path, monkeypatch):
    source = tmp_path / "run" / ".resume-old"
    staged = tmp_path / "cache" / "entry"
    args = SimpleNamespace(
        prepared_resume_source=source,
        prepared_resume_local=staged,
        prepared_resume_parent=42,
        resume_from_state_dir=None,
        expect_no_resume=False,
    )
    assert slow._prepared_resume_args(args) == (source, staged, 42)
    monkeypatch.setattr(slow, "_managed_resume_target", lambda link: source)
    slow._require_prepared_resume_source(source.parent, source)

    monkeypatch.setattr(slow, "_managed_resume_target", lambda link: source.with_name(".resume-replaced"))
    with pytest.raises(RuntimeError, match="no longer the active checkpoint"):
        slow._require_prepared_resume_source(source.parent, source)
    monkeypatch.setattr(slow, "_managed_resume_target", lambda link: None)
    with pytest.raises(RuntimeError, match="no longer the active checkpoint"):
        slow._require_prepared_resume_source(source.parent, source)

    args.prepared_resume_parent = None
    with pytest.raises(ValueError, match="positive parent PID"):
        slow._prepared_resume_args(args)
    args.prepared_resume_parent = 42
    args.prepared_resume_local = Path("relative")
    with pytest.raises(ValueError, match="absolute"):
        slow._prepared_resume_args(args)
    args.prepared_resume_local = staged
    args.resume_from_state_dir = str(source)
    with pytest.raises(ValueError, match="explicit resume_from_state_dir"):
        slow._prepared_resume_args(args)


def test_expect_no_resume_rejects_late_slot_and_conflicting_arguments(tmp_path):
    args = SimpleNamespace(
        prepared_resume_source=None, prepared_resume_local=None, prepared_resume_parent=None,
        resume_from_state_dir=None, expect_no_resume=True,
    )
    assert slow._prepared_resume_args(args) is None
    slow._require_no_resume(tmp_path, None)
    slot = tmp_path / ".resume-new"
    with pytest.raises(RuntimeError, match="appeared after launch preparation"):
        slow._require_no_resume(tmp_path, slot)
    args.resume_from_state_dir = str(slot)
    with pytest.raises(ValueError, match="expect_no_resume cannot be combined"):
        slow._prepared_resume_args(args)
    args.resume_from_state_dir = None
    args.prepared_resume_source = slot
    with pytest.raises(ValueError, match="expect_no_resume cannot be combined"):
        slow._prepared_resume_args(args)


def test_prelaunch_rng_uses_slot_width_without_opening_parent_cuda_contexts(tmp_path, monkeypatch):
    slot = tmp_path / ".resume-step-2000"
    shards = slot / "pytorch_model"
    shards.mkdir(parents=True)
    rng = slow._snapshot_rng_state()
    rng["torch_cuda_manual_seed"] = [torch.zeros(32, dtype=torch.uint8) for _ in range(2)]
    for rank in range(2):
        torch.save(rng, slot / f"random_states_{rank}.pkl")
        torch.save({"tensor": torch.ones(2)}, shards / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
    torch.save({"tensor": torch.ones(2)}, shards / "mp_rank_00_model_states.pt")
    torch.save({"last_epoch": 2000, "base_lrs": [0.01]}, slot / "custom_checkpoint_0.pkl")
    (slot / "latest").write_text("pytorch_model", encoding="utf-8")
    meta = dict(
        world_size=2, successful_steps=2000, skipped_steps=0, attempted_steps=2000,
        slot_files=[p.relative_to(slot).as_posix() for p in slot.rglob("*") if p.is_file()],
    )
    (slot / "resume_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    real_generator = torch.Generator
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)

    def generator(*, device):
        assert device == "cpu", "Prelaunch validation constructed a GPU generator on the parent"
        return real_generator(device=device)

    monkeypatch.setattr(torch, "Generator", generator)
    options = dict(world_size=2, no_deepspeed=False, rank_filter=None, stop_at_step=3000)
    assert slow._validate_resume_for_load(slot, slot, {}, prelaunch=True, **options) == meta
    with pytest.raises(ValueError, match="torch_cuda_manual_seed count 2 != device_count 8"):
        slow._validate_resume_for_load(slot, slot, {}, **options)
    with pytest.raises(ValueError, match="torch_cuda_manual_seed count 2 != device_count 4"):
        slow._verify_rng_pkl(slot / "random_states_0.pkl", require_cuda=True, prelaunch_cuda_devices=4)


@pytest.mark.parametrize(
    ("failure", "isolate"),
    [(ValueError("Corrupt ZIP CRC-32"), True), (slow._ResumeContractMismatch("Resume identity mismatch: seed"), False)],
)
def test_invalid_prepared_resume_never_falls_back_to_source(tmp_path, monkeypatch, failure, isolate):
    source = tmp_path / ".resume-source"
    staged = tmp_path / "local-cache"
    checked = []
    rejected = []

    def validate(path, *args, **kwargs):
        checked.append(path)
        raise failure

    def unexpected_nas_check(path):
        pytest.fail("Prepared resume reentered the direct NAS fallback")

    monkeypatch.setattr(slow, "_validate_resume_for_load", validate)
    monkeypatch.setattr(slow, "is_nas_path", unexpected_nas_check)
    monkeypatch.setattr(slow, "reject_staged_resume", lambda stage, src: rejected.append((stage, src)))
    with pytest.raises(RuntimeError, match=f"Prepared local resume failed verification.*{failure}"):
        slow._select_validated_resume(
            source, staged, {}, world_size=1, rank=0, no_deepspeed=False,
            stop_at_step=3000, allow_direct_source=False,
        )
    assert checked == [staged]
    assert rejected == ([(staged, source)] if isolate else [])
