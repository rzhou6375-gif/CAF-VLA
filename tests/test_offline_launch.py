import hashlib
import json
import os
from pathlib import Path
import struct
import threading
from types import SimpleNamespace

import pytest
import torch

from caf_vla import ckpt_io, train_stage1_slow as slow
from scripts import cluster, download_assets as assets, run_pipeline as pipeline


def _assets(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_FAST_VERIFY", "0")
    data = tmp_path / "data"
    model = data / assets.QWEN
    model.mkdir(parents=True)
    weights = data / assets.VLACT
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    (data / assets.RESNET).write_bytes(b"resnet")
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"test weights")
    monkeypatch.setattr(assets, "VLACT_SHA256", assets.sha256_file(weights))
    monkeypatch.setattr(assets, "RESNET_SHA256", assets.sha256_file(data / assets.RESNET))
    files = {name: assets.sha256_file(model / name) for name in ("model.safetensors", "config.json")}
    receipt = model / "verified_model_sha256.json"
    receipt.write_text(json.dumps(dict(files=files, revision="rev_1", repo="Qwen/" + assets.QWEN)))
    return data, receipt


def test_offline_primary_one_pass_keeps_provenance_and_cancel(tmp_path, monkeypatch):
    data, receipt = _assets(tmp_path, monkeypatch)
    expected = assets.build_assets_provenance(data, data, skip_raw=True)
    def forbidden(*args, **kwargs):
        pytest.fail("unused raw data was scanned, or a redundant child was started")
    monkeypatch.setattr(assets, "resolve_raw_dir", forbidden)
    monkeypatch.setattr(assets, "verify_raw", forbidden)
    monkeypatch.setattr(cluster, "_run_attempt", forbidden)
    monkeypatch.setattr(cluster, "slot_env", lambda *a: {})
    queue = cluster.Queue(tmp_path, list("01234567"), {})
    queue.run_uuid = "test"
    contract = tmp_path / "contract.json"
    contract.write_text("{}")
    counts = []
    old = assets.sha256_file

    def observed(p, **kwargs):
        counts.append(Path(p).name)
        return old(p, **kwargs)

    monkeypatch.setattr(assets, "sha256_file", observed)
    snapshot = {}
    result = pipeline._verify_local_training_assets(queue, data, contract, snapshot=snapshot)
    assets.check_training_asset_snapshot(snapshot, stop=queue.stop)
    assert result == expected
    assert counts.count(Path(assets.VLACT).name) == counts.count("model.safetensors") == 1
    assert (queue.control / "assets/download.done").is_file()
    (data / assets.VLACT).write_bytes(b"badfile")
    with pytest.raises(ValueError, match="asset changed"):
        assets.check_training_asset_snapshot(snapshot, stop=queue.stop)
    with pytest.raises(ValueError, match="VLAct"):
        assets.verified_training_assets(data, prepare_links=False, stop=queue.stop)
    (data / assets.VLACT).write_bytes(b"weights")
    (receipt.parent / "model.safetensors").write_bytes(b"test weightX")
    with pytest.raises(ValueError, match="receipt"):
        assets.verified_training_assets(data, prepare_links=False, stop=queue.stop)
    receipt.rename(receipt.with_suffix(".saved"))
    monkeypatch.setenv("STRICT_MODEL_RECEIPT", "0")
    with pytest.raises(ValueError, match="header"):
        assets.verified_training_assets(data, prepare_links=False, stop=queue.stop)
    monkeypatch.setenv("STRICT_MODEL_RECEIPT", "1")
    with pytest.raises(FileNotFoundError, match="receipt"):
        assets.verified_training_assets(data, prepare_links=False, stop=queue.stop)
    queue.stop.set()
    with pytest.raises(InterruptedError):
        assets.sha256_file(data / assets.VLACT, stop=queue.stop)


def test_fresh_validates_metadata_without_copy_or_large_body_hash(tmp_path, monkeypatch):
    data, receipt = _assets(tmp_path, monkeypatch)
    large = data / assets.VLACT
    large.write_bytes(b"w" * 128)
    shard = receipt.parent / "model.safetensors"
    header = json.dumps({"weights": {"data_offsets": [0, 128]}}).encode()
    shard.write_bytes(struct.pack("<Q", len(header)) + header + (b"x" * 128))
    receipt_data = json.loads(receipt.read_text())
    receipt_data["files"][shard.name] = assets.sha256_file(shard)
    receipt.write_text(json.dumps(receipt_data))
    queue = cluster.Queue(tmp_path, ["0"], dict(CAF_BASE_VLM=str(data / assets.QWEN),
                                                CAF_VLACT_CKPT=str(data / assets.VLACT)))
    queue.run_uuid = "new"
    contract = tmp_path / "contract.json"
    contract.write_text("{}")
    monkeypatch.setattr(cluster, "slot_env", lambda *a: {})
    monkeypatch.setattr(assets, "_prepare_data_links", lambda *a: pytest.fail("modified source links"))
    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", lambda *a, **k: pytest.fail("staged an asset"))
    monkeypatch.delenv("CAF_FAST_VERIFY")
    monkeypatch.setattr(assets, "_SHA256_MEMO_MIN_BYTES", 64)
    small_files = []
    sha256_file = assets.sha256_file

    def digest(path, **kwargs):
        assert path not in (large, shard)
        small_files.append(path.name)
        return sha256_file(path, **kwargs)

    monkeypatch.setattr(assets, "sha256_file", digest)
    snapshot = {}
    actual = pipeline._verify_local_training_assets(queue, data, contract, snapshot=snapshot, fresh=True)
    assert actual["verification"] == "size_and_metadata"
    assert actual["weight_file_sizes"][assets.VLACT] == 128
    assert "vlact_sha256" not in actual
    assert actual["resnet_expected_sha256"] == assets.RESNET_SHA256
    assert "resnet_sha256" not in actual
    assert not (queue.control / "assets").exists()
    checked = dict(actual)
    checked["resnet_sha256"] = checked.pop("resnet_expected_sha256")
    assert pipeline._merge_and_check_provenance(actual, checked) == actual
    assert pipeline._merge_and_check_provenance(checked, actual) == actual
    with pytest.raises(ValueError):
        pipeline._merge_and_check_provenance(dict(checked, resnet_sha256="wrong"), actual)
    assert pipeline._contract_provenance_sha(checked) == pipeline._contract_provenance_sha(actual)
    with pytest.raises(ValueError):
        pipeline._merge_and_check_provenance(actual, dict(checked, resnet_sha256="wrong"))
    model = actual["models"]["Qwen/" + assets.QWEN]
    assert model["file_sizes"][shard.name] == shard.stat().st_size
    assert model["small_file_sha256"] == {}
    assert "files_sha256" not in model
    assert small_files == []
    stats_path = tmp_path / "fit_stats_singletask.json"
    stats_path.write_text(json.dumps(dict(manifest_sha256="m" * 64, normalizer_sha256="n" * 64)))
    recipes = {"rc24": SimpleNamespace(pack=tmp_path)}
    actual["pack_ids"] = pipeline._prebuilt_pack_ids(recipes)
    checked = assets.verified_training_assets(data, prepare_links=False, stop=queue.stop)
    checked["pack_ids"] = pipeline._prebuilt_pack_ids(recipes)
    with pytest.raises(ValueError, match="split or normalization"):
        pipeline._merge_and_check_provenance(actual, dict(checked, pack_ids={"rc24": ["wrong", "stats"]}))
    checked["packs_manifest_sha256"] = {"rc24": {"manifest": "a" * 64, "fit_stats": "b" * 64}}
    merged = pipeline._merge_and_check_provenance(actual, checked)
    assert merged["models"]["Qwen/" + assets.QWEN]["small_file_sha256"] == {"config.json": receipt_data["files"]["config.json"]}
    assert pipeline._contract_provenance_sha(merged) == pipeline._contract_provenance_sha(actual)
    assert pipeline._merge_and_check_provenance(merged, checked) == merged
    for old, filenames in ((actual, []), (merged, ["config.json"])):
        small_files.clear()
        new = pipeline._verify_local_training_assets(queue, data, contract, fresh=True, resume_record=old)
        assert sorted(small_files) == sorted(filenames)
        new["pack_ids"] = old["pack_ids"]
        if "packs_manifest_sha256" in old:
            new["packs_manifest_sha256"] = old["packs_manifest_sha256"]
        current = pipeline._merge_and_check_provenance(old, new)
        assert pipeline._contract_provenance_sha(old) == pipeline._contract_provenance_sha(current)
        assert not (queue.control / "assets").exists()
    with pytest.raises(ValueError, match="provenance"):
        pipeline._merge_and_check_provenance(merged, dict(checked, packs_manifest_sha256={}))
    assets.check_training_asset_snapshot(snapshot, stop=queue.stop)
    large.write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset changed"):
        assets.check_training_asset_snapshot(snapshot, stop=queue.stop)
    large.write_bytes(b"w" * 128)
    (data / assets.RESNET).write_bytes(b"broken")
    small_files.clear()
    resumed = pipeline._verify_local_training_assets(queue, data, contract, fresh=True, resume_record=actual)
    assert small_files == []
    assert resumed["resnet_expected_sha256"] == assets.RESNET_SHA256 and "resnet_sha256" not in resumed
    with pytest.raises(ValueError, match="ResNet"):
        assets.verified_training_assets(data, prepare_links=False, stop=queue.stop)
    (data / assets.RESNET).write_bytes(b"")
    with pytest.raises(ValueError, match="ResNet-18 checkpoint is empty"):
        pipeline._verify_local_training_assets(queue, data, contract, fresh=True, resume_record=actual)
    (data / assets.RESNET).write_bytes(b"resnet")
    with shard.open("ab") as out:
        out.write(b"x")
    with pytest.raises(ValueError, match="header"):
        assets.verified_training_assets(data, prepare_links=False, stop=queue.stop)


def test_prefetch_runs_alongside_handshake_but_rechecks_changed_files(tmp_path, monkeypatch):
    data, receipt = _assets(tmp_path, monkeypatch)
    queue = SimpleNamespace(stop=threading.Event())
    warm = threading.Event()
    release = threading.Event()
    original = pipeline.verified_training_assets
    monkeypatch.setattr(assets, "_SHA256_MEMO_MIN_BYTES", 1)
    monkeypatch.setattr(assets, "_SHA256_CACHE", {})

    def warm_files(*args, **kwargs):
        result = original(*args, **kwargs)
        warm.set()
        assert release.wait(8)
        return result

    def barrier(q, rank, nodes, **kw):
        assert warm.wait(8)
        (receipt.parent / "model.safetensors").write_bytes(b"test weightX")
        release.set()
        return "current"

    monkeypatch.setattr(pipeline, "generation_barrier", barrier)
    monkeypatch.setattr(pipeline, "verified_training_assets", warm_files)
    assert pipeline._join_with_asset_prefetch(queue, data, 1, 2, prefetch=True) == "current"
    with pytest.raises(ValueError, match="receipt"):
        original(data, prepare_links=False, stop=queue.stop)


def test_barrier_failure_cancels_reader_without_new_launch(tmp_path, monkeypatch):
    started = threading.Event()
    ended = threading.Event()
    queue = SimpleNamespace(stop=threading.Event())

    def prefetch(data, *, prepare_links, stop):
        started.set()
        if stop.wait(4):
            ended.set()

    def cancelled(*args, **kwargs):
        assert started.wait(4)
        raise InterruptedError("remote cancelled")

    monkeypatch.setattr(pipeline, "verified_training_assets", prefetch)
    monkeypatch.setattr(pipeline, "generation_barrier", cancelled)
    with pytest.raises(InterruptedError, match="remote cancelled"):
        pipeline._join_with_asset_prefetch(queue, tmp_path, 1, 2, prefetch=True)
    assert ended.is_set()


def _job(tmp_path, monkeypatch, kind, modern):
    recipe = pipeline.Recipe(tmp_path / "nas", tmp_path, "rc24", 75000, "12d", 8, "PandaOmron")
    folder = recipe.slow_dir(kind, 42)
    source = folder / ".resume-batch2000"
    model = source / "pytorch_model"
    model.mkdir(parents=True)
    (source / "latest").write_text("pytorch_model")
    torch.save({"last_epoch": 2000, "base_lrs": [1e-4]}, source / "custom_checkpoint_0.pkl")
    torch.save({"module": {"w": torch.ones(2)}}, model / "mp_rank_00_model_states.pt")
    for i in range(8):
        torch.save(slow._snapshot_rng_state(), source / f"random_states_{i}.pkl")
        torch.save({"step": 2000, "exp_avg": torch.ones(16)}, model / f"bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt")
    files = sorted(p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file())
    meta = dict(world_size=8, max_steps=75000, target_type=kind, seed=42, slot_files=files,
                successful_steps=2000, attempted_steps=2000, skipped_steps=0)
    if modern:
        shas = {k: hashlib.sha256((source / k).read_bytes()).hexdigest() for k in files}
        meta.update(slot_format_version=2, slot_write_token="batch2000", slot_file_sha256=shas,
                    slot_file_sizes={k: (source / k).stat().st_size for k in files})
    (source / "resume_meta.json").write_text(json.dumps(meta))
    monkeypatch.setenv("CAF_LOCAL_CKPT_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CAF_STAGE_CKPT", "auto")
    monkeypatch.setenv("CAF_STAGE_RESUME", "1")
    monkeypatch.delenv("CAF_RESUME_SAVE_EVERY_STEPS", raising=False)
    monkeypatch.setenv("CAF_NAS_PREFIXES", str(tmp_path / "nas"))
    monkeypatch.delenv("CAF_REQUIRE_NASTK", raising=False)
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    monkeypatch.setattr(slow, "_managed_resume_target", lambda *a, **k: source.resolve())
    return recipe.slow(kind, 42), folder, source.resolve()


@pytest.mark.parametrize("kind", ["motion", "cmd"])
@pytest.mark.parametrize("modern", [False, True])
def test_prelaunch_one_stage_eight_readers_and_owner_cleanup(tmp_path, monkeypatch, kind, modern):
    cmd, folder, source = _job(tmp_path, monkeypatch, kind, modern)
    monkeypatch.setenv("CAF_STAGE_CKPT", "0")
    archives = []
    hashes = []
    real_archive = slow._verify_zip_pt_archive
    real_hash = slow._file_sha256
    def archive(path, **kwargs):
        archives.append(path.name)
        return real_archive(path, **kwargs)
    def digest(path):
        if path.suffix == ".pt":
            hashes.append(path.name)
        return real_hash(path)
    monkeypatch.setattr(slow, "_verify_zip_pt_archive", archive)
    monkeypatch.setattr(slow, "_file_sha256", digest)
    monkeypatch.setattr(slow, "_gather_resume_values", lambda value: [value] * 8)
    real_stage = ckpt_io.stage_ckpt_for_load
    calls = []

    def count(path, **kwargs):
        calls.append((path, kwargs))
        return real_stage(path, **kwargs)

    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", count)
    with pipeline._prepare_slow_launch(cmd, folder, 8) as launch:
        opt = lambda name: launch.args[launch.args.index("--" + name) + 1]
        assert launch.ranks == 8 and opt("resume_first_save_steps") == "5000" and opt("resume_save_every_steps") == "5000"
        assert int(opt("prepared_resume_parent")) == os.getpid()
        assert Path(opt("prepared_resume_source")) == source
        local = Path(opt("prepared_resume_local"))
        assert not ckpt_io.is_nas_path(local)
        for rank in range(8):
            assert ckpt_io.pin_prepared_resume(source, local, owner_pid=os.getpid()) == local
            load_path, meta = slow._select_validated_resume(
                source, local, {"target_type": kind}, world_size=8, rank=rank,
                no_deepspeed=False, stop_at_step=75000, allow_direct_source=False, verified_local=local,
            )
            assert load_path == local
            assert meta["successful_steps"] == 2000
    assert len(archives) == len(set(archives)) == 9
    assert len(hashes) == len(set(hashes)) == (9 if modern else 0)
    assert calls == [(source, {"force": True, "allow_direct_fallback": False, "stop": None})]
    assert not list((tmp_path / "cache/meta").glob("*.pid.*"))
    assert (source / "resume_meta.json").is_file()


@pytest.mark.parametrize("broken", [False, "crc", "changed"])
def test_save_reads_each_ds_archive_crc_once_and_never_publishes_corruption(tmp_path, monkeypatch, broken):
    visited = []
    hashes = []
    published = []
    actual_hash = slow._file_sha256
    def count_hash(path):
        if path.suffix == ".pt":
            hashes.append(path.name)
        return actual_hash(path)
    def sync(path):
        if broken == "changed" and path.name.endswith("optim_states.pt"):
            other = path.with_suffix(".replacement")
            other.write_bytes(bytes(path.stat().st_size))
            os.replace(other, path)
    actual = slow._verify_zip_pt_archive
    def verify(path, **kwargs):
        visited.append(path.name)
        return actual(path, **kwargs)
    def save(folder):
        slot = Path(folder)
        model = slot / "pytorch_model"
        model.mkdir()
        torch.save(slow._snapshot_rng_state(), slot / "random_states_0.pkl")
        torch.save({"last_epoch": 2000, "base_lrs": [1e-4]}, slot / "custom_checkpoint_0.pkl")
        (slot / "latest").write_text("pytorch_model")
        torch.save({"module": {"w": torch.ones(8)}}, model / "mp_rank_00_model_states.pt")
        shard = model / "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt"
        torch.save({"state": torch.ones(16)}, shard)
        if broken == "crc":
            shard.write_bytes(b"invalid optimizer archive")
    monkeypatch.setattr(slow, "_file_sha256", count_hash)
    monkeypatch.setattr(slow, "_verify_zip_pt_archive", verify)
    monkeypatch.setattr(slow, "_managed_resume_target", lambda *a, **k: None)
    monkeypatch.setattr(Path, "symlink_to", lambda self, *a, **k: None)
    monkeypatch.setattr(slow, "durable_replace", lambda temp, dest: published.append(dest))
    monkeypatch.setattr(slow, "_sync_file", sync)
    monkeypatch.setattr(slow, "_sync_dir", lambda p: None)
    accel = SimpleNamespace(is_main_process=True, process_index=0, wait_for_everyone=lambda: None, save_state=save)
    meta = dict(world_size=1, successful_steps=2000, attempted_steps=2000, skipped_steps=0)
    if broken:
        with pytest.raises(RuntimeError, match="Bad ZIP" if broken == "crc" else "changed before publication"):
            slow.save_resume(accel, tmp_path, meta, verify_payloads=True)
        assert not published
    else:
        slow.save_resume(accel, tmp_path, meta, verify_payloads=True)
        assert published == [tmp_path / "resume_state"]
        assert sorted(hashes) == sorted(visited)
    assert len(visited) == len(set(visited)) == 2


def test_no_direct_fallback_is_not_proof_of_prior_verification(tmp_path, monkeypatch):
    cmd, folder, source = _job(tmp_path, monkeypatch, "cmd", True)
    local = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    shard = local / "pytorch_model/mp_rank_00_model_states.pt"
    shard.write_bytes(bytes(shard.stat().st_size))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        slow._select_validated_resume(
            source, local, {"target_type": "cmd"}, world_size=8, rank=0,
            no_deepspeed=False, stop_at_step=75000, allow_direct_source=False,
        )
    assert ckpt_io.unpin_ckpt_for_pid(local)


def test_post_copy_slot_swap_does_not_start_or_unpin_early(tmp_path, monkeypatch):
    cmd, folder, source = _job(tmp_path, monkeypatch, "cmd", False)
    real_stage = ckpt_io.stage_ckpt_for_load
    current = [source]
    monkeypatch.setattr(slow, "_managed_resume_target", lambda *a, **k: current[0])

    def swap(*args, **kwargs):
        result = real_stage(*args, **kwargs)
        current[0] = source.with_name(".resume-next")
        return result

    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", swap)
    with pytest.raises(RuntimeError, match="changed"):
        with pipeline._prepare_slow_launch(cmd, folder, 8):
            pytest.fail("slot changed before launch")
    assert not list((tmp_path / "cache/meta").glob("*.pid.*"))


def test_corrupt_source_must_not_launch_or_replace_slot(tmp_path, monkeypatch):
    cmd, folder, source = _job(tmp_path, monkeypatch, "motion", True)
    shard = source / "pytorch_model/mp_rank_00_model_states.pt"
    shard.write_bytes(bytes(shard.stat().st_size))
    with pytest.raises(ValueError, match="SHA-256"):
        with pipeline._prepare_slow_launch(cmd, folder, 8):
            pytest.fail("corrupt resume")
    assert not list((tmp_path / "cache/meta").glob("*.pid.*"))
    assert not list((tmp_path / "cache/meta").glob("*.rejected.json"))


def test_legacy_source_changed_during_copy_refused_even_when_meta_matches(tmp_path, monkeypatch):
    cmd, folder, source = _job(tmp_path, monkeypatch, "motion", False)
    real_stage = ckpt_io.stage_ckpt_for_load

    def replace_earlier_file(*args, **kwargs):
        staged = real_stage(*args, **kwargs)
        shard = source / "pytorch_model/mp_rank_00_model_states.pt"
        replaced = source / "swap"
        replaced.write_bytes(bytes(shard.stat().st_size))
        os.replace(replaced, shard)
        return staged

    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", replace_earlier_file)
    with pytest.raises(ckpt_io.CkptStageError, match="source changed"):
        with pipeline._prepare_slow_launch(cmd, folder, 8):
            pytest.fail("changed source")
    assert not list((tmp_path / "cache/meta").glob("*.pid.*"))


def test_explicit_prelaunch_staging_preserves_absence_check(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_STAGE_RESUME", "1")
    recipe = pipeline.Recipe(tmp_path, tmp_path, "rc24", 75000, "12d", 8, "PandaOmron")
    with pipeline._prepare_slow_launch(recipe.slow("cmd", 42), recipe.slow_dir("cmd", 42), 8) as cmd:
        assert "--expect_no_resume" in cmd.args
        assert "--prepared_resume_source" not in cmd.args


def test_default_prelaunch_defers_resume_reads_to_worker(tmp_path, monkeypatch):
    monkeypatch.delenv("CAF_STAGE_RESUME", raising=False)
    monkeypatch.setattr(slow, "discover_resume_state", lambda *a, **k: pytest.fail("discovered resume"))
    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", lambda *a, **k: pytest.fail("staged resume"))
    recipe = pipeline.Recipe(tmp_path, tmp_path, "rc24", 75000, "12d", 8, "PandaOmron")
    cmd = recipe.slow("cmd", 42)
    with pipeline._prepare_slow_launch(cmd, recipe.slow_dir("cmd", 42), 8) as launch:
        assert launch is cmd


@pytest.mark.parametrize("kind", ["cmd", "motion", "csdw"])
@pytest.mark.parametrize("task,maximum,first,interval", [
    ("rc24", 75000, 5000, 10000),
    ("Stack_D1", 6000, 2000, 4000),
    ("Coffee_D2", 16000, 2000, 4000),
])
def test_resume_run_reduces_only_periodic_saves(tmp_path, monkeypatch, kind, task, maximum, first, interval):
    monkeypatch.delenv("CAF_RESUME_SAVE_EVERY_STEPS", raising=False)
    recipe = pipeline.Recipe(tmp_path, tmp_path, task, maximum, "12d", 8, "PandaOmron") if task == "rc24" else (
        pipeline.Recipe(tmp_path, tmp_path, task, maximum, "7d", 2, "Panda")
    )
    monkeypatch.setenv("CAF_RESUME_INPUTS", "")
    old = recipe.slow(kind)
    monkeypatch.setenv("CAF_RESUME_INPUTS", "1")
    new = recipe.slow(kind)
    assert int(new.args[new.args.index("--resume_first_save_steps") + 1]) == first
    assert int(new.args[new.args.index("--resume_save_every_steps") + 1]) == interval
    assert int(old.args[old.args.index("--resume_save_every_steps") + 1]) == first
    assert old.ranks == new.ranks
    def unchanged(args):
        values = list(args)
        for flag in ("--resume_first_save_steps", "--resume_save_every_steps"):
            if flag in values:
                i = values.index(flag)
                del values[i:i + 2]
        return values

    assert unchanged(old.args) == unchanged(new.args)
    saves = [s for s in range(1, maximum + 1) if slow._should_save_resume(s, maximum, maximum, first, interval)]
    assert saves == list(range(first, maximum, interval))
    for previous in range(first, maximum, first):
        assert 0 < next((s for s in saves if s > previous), maximum) - previous <= interval
    assert slow._should_save_resume(first + 123, first + 123, maximum, first, interval)
    history = tmp_path / "train_log.jsonl"
    history.write_text(json.dumps({"step": first - 1}))
    cadence = dict(resume_save_every_steps=interval, resume_first_save_steps=first)
    assert slow.discover_resume_state(tmp_path, **cadence) is None
    history.write_text(json.dumps({"step": first}))
    with pytest.raises(RuntimeError, match="refusing to silently restart"):
        slow.discover_resume_state(tmp_path, **cadence)


def test_resume_run_honors_override_and_leaves_smoke_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_RESUME_INPUTS", "1")
    monkeypatch.setenv("CAF_RESUME_SAVE_EVERY_STEPS", "7000")
    for smoke, expected in ((False, "7000"), (True, "1")):
        args = pipeline.Recipe(tmp_path, tmp_path, "rc24", 75000, "12d", 8, "PandaOmron", smoke=smoke).slow("cmd").args
        assert args[args.index("--resume_save_every_steps") + 1] == expected
        assert ("--resume_first_save_steps" in args) != smoke


def test_rc24_resume_interval_override_keeps_first_save_and_mg_schedule(tmp_path, monkeypatch):
    monkeypatch.setenv("CAF_RESUME_SAVE_EVERY_STEPS", "7000")
    rc = pipeline.Recipe(tmp_path, tmp_path, "rc24", 75000, "12d", 8, "PandaOmron").slow("cmd").args
    mg = pipeline.Recipe(tmp_path, tmp_path, "Stack_D1", 6000, "7d", 2, "Panda").slow("cmd").args
    assert rc[rc.index("--resume_first_save_steps") + 1] == "5000"
    assert rc[rc.index("--resume_save_every_steps") + 1] == "7000"
    assert mg[mg.index("--resume_save_every_steps") + 1] == "2000"
    assert "--resume_first_save_steps" not in mg


def test_asset_stop_checks_current_generation_only(tmp_path):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "current"
    queue.control.mkdir(exist_ok=True, parents=True)
    (queue.control / "cancel_previous.json").write_text("{}")
    assert not pipeline._AssetStop(queue).is_set()
    (queue.control / "cancel_current.json").write_text("{}")
    assert pipeline._AssetStop(queue).is_set()


def test_late_cancel_response_does_not_stop_next_generation(tmp_path, monkeypatch):
    queue = cluster.Queue(tmp_path, ["0"], {})
    queue.run_uuid = "previous"
    def response(*args, **kwargs):
        queue.run_uuid = "current"
        return "cancelled"
    monkeypatch.setattr(pipeline, "_check_cancel_state", response)
    assert not pipeline._AssetStop(queue).is_set()
