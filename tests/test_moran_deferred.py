import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from caf_vla.build_pack import TASK_TO_HDF5
from scripts import run_pipeline as p


def test_missing_motion_fails_before_first_command(tmp_path, monkeypatch):
    r = p.Recipe(tmp_path, tmp_path, "Stack_D1", 6000, "7d", 2, "Panda")
    monkeypatch.setattr(p, "_soft_require_space", lambda *a, **kw: None)
    with pytest.raises(FileNotFoundError) as exc:
        p.benchmark(
            r,
            ("Base",),
            False,
            False,
            SimpleNamespace(primary=True),
            lambda cmd: pytest.fail(cmd.module),
            eval_deferred=True,
        )
    for part in ("cmd_fresh", "cmd_stale_trained", "caf_stale_trained", "Base_s43", "Base_s44", "a2c2"):
        assert part in str(exc.value)


def test_deferred_readiness_checks_published_filename_and_smoke(tmp_path):
    def cmd(name):
        return SimpleNamespace(module="caf_vla." + name, args=["--output_dir", str(tmp_path)])

    a = cmd("a2c2_adapter")
    f = cmd("train_stage2_fast")
    marker = tmp_path / "STAGE2_COMPLETE.json"
    (tmp_path / "final.pt").write_bytes(b"")
    assert not p._deferred_trained_ready(a)
    (tmp_path / "final.pt").write_bytes(b"x")
    (tmp_path / "fast_final.pt").write_bytes(b"x")
    for text in (
        "{",
        "{}",
        '{"final_ckpt":"fast_final.pt","smoke_run":true}',
        '{"final_ckpt":"peak.pt","smoke_run":false}',
    ):
        marker.write_text(text, encoding="utf-8")
        assert not p._deferred_trained_ready(f)
    marker.write_text(json.dumps(dict(final_ckpt="fast_final.pt", smoke_run=False)), encoding="utf-8")
    p._require_deferred_files([a, f], "RC24")


def test_deferred_required_roster(tmp_path):
    for task, mode, robot in (("Stack_D1", "7d", "Panda"), ("RC24", "12d", "PandaOmron")):
        r = p.Recipe(tmp_path, tmp_path, task, 6000, mode, 2, robot)
        commands = p._deferred_main_commands(r, ("Base",))
        names = {Path(cmd.args[cmd.args.index("--output_dir") + 1]).name for cmd in commands}
        assert {
            "a2c2",
            "Base",
            "Base_s43",
            "Base_s44",
            "caf_stale_trained",
            "cmd_fresh",
            "cmd_stale_trained",
            "no_wrist",
            "ungated",
        } <= names
        assert ("zero_ctx" in names) == r.rc


def test_gt_raw_uses_task_to_hdf5_for_camel_case_tasks(tmp_path, monkeypatch):
    r = p.Recipe(tmp_path, tmp_path, "MugCleanup_D1", 6000, "7d", 2, "Panda")
    monkeypatch.setattr(p, "_soft_require_space", lambda *a, **kw: None)
    for sk in ("motion", "cmd", "csdw"):
        ck = r.ckpt(sk, 42)
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_bytes(b"slow")
    sp_pt = r.spindle / "Panda.pt"
    sp_pt.parent.mkdir(parents=True, exist_ok=True)
    sp_pt.write_bytes(b"sp")
    for cmd in p._deferred_main_commands(r, ("Base",)):
        out = Path(cmd.args[cmd.args.index("--output_dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        if cmd.module == "caf_vla.a2c2_adapter":
            (out / "final.pt").write_bytes(b"a2")
        else:
            (out / "fast_final.pt").write_bytes(b"ff")
            (out / "STAGE2_COMPLETE.json").write_text(
                json.dumps({"final_ckpt": "fast_final.pt", "smoke_run": False}), encoding="utf-8"
            )
    raw_h5 = tmp_path / "mimicgen_120d" / TASK_TO_HDF5["MugCleanup_D1"]
    assert raw_h5.name == "mug_cleanup_d1.hdf5"
    raw_h5.parent.mkdir(parents=True, exist_ok=True)
    raw_h5.write_bytes(b"h5")
    seen_mods = []

    def fake_run(cmd):
        seen_mods.append(cmd.module)
        if "--out_json" in cmd.args:
            out_j = Path(cmd.args[cmd.args.index("--out_json") + 1])
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text("{}", encoding="utf-8")
            if "space_style" in cmd.args:
                out_j.with_suffix(".space_calib.json").write_text("{}", encoding="utf-8")

    sync = SimpleNamespace(primary=True, archive=lambda *a, **kw: None)
    p.benchmark(r, ("Base",), False, False, sync, fake_run, eval_deferred=True)
    assert "scripts.gt_state_action_diag" in seen_mods
