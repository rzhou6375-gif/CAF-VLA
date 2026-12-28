import sys
import threading
from types import SimpleNamespace

import pytest

from scripts import cluster


@pytest.fixture
def online(monkeypatch, tmp_path):
    monkeypatch.setenv("SWANLAB_MODE", "online")
    monkeypatch.setenv("SWANLAB_ASYNC", "1")
    monkeypatch.setenv("SWANLAB_API_KEY", "synthetic")
    monkeypatch.delenv("SWANLAB_LOG_DIR", raising=False)
    monkeypatch.delenv("SWANLAB_DISABLED", raising=False)
    monkeypatch.delenv("WANDB_DISABLED", raising=False)
    monkeypatch.setattr(cluster, "_SWANLAB_RETRY_DELAYS", (0, 0))
    return dict(project="caf_stage1", name="rc24_motion_42", log_dir=tmp_path)


def test_online_retry_runs_off_thread_and_later_sends_use_same_run(online, monkeypatch, capsys):
    entered = threading.Event()
    release = threading.Event()
    calls = []
    submissions = []
    active = None

    def log(metrics, step):
        submissions.append((metrics, step))
        if step == 1:
            raise ConnectionError("synthetic-raw-send-error")

    def init(**options):
        nonlocal active
        calls.append((options, threading.current_thread()))
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
            raise TimeoutError("synthetic-raw-init-error")
        active = SimpleNamespace(log=log, finish=lambda: None)
        return active

    def get_run():
        if active is None:
            raise RuntimeError("SDK has no run")
        return active

    monkeypatch.setitem(
        sys.modules, "swanlab", SimpleNamespace(init=init, has_run=lambda: active is not None, get_run=get_run)
    )
    tracker = cluster.OptionalSwanLabRun(**online)
    try:
        assert entered.wait(2)
        tracker.log({"loss": 3}, step=1)
        tracker.log({"loss": 2}, step=2)
        assert submissions == []
    finally:
        release.set()
        tracker.finish()
    assert [options["mode"] for options, _ in calls] == ["online", "online"]
    assert all(options["name"] == "rc24_motion_42" for options, _ in calls)
    assert all(options["on_online_error"] == "raise" for options, _ in calls)
    assert all(thread is not threading.current_thread() for _, thread in calls)
    assert submissions == [({"loss": 3.0}, 1), ({"loss": 2.0}, 2)]
    output = capsys.readouterr().out
    assert "state=retrying" in output
    assert "state=send_failed" in output
    assert "state=send_recovered" in output
    assert "synthetic-raw" not in output


@pytest.mark.parametrize("error", [ConnectionError(), RuntimeError("522 origin timeout")])
def test_transient_init_attempts_are_bounded_before_offline(online, monkeypatch, capsys, error):
    modes = []

    def init(**options):
        modes.append(options["mode"])
        if modes[-1] == "online":
            raise error
        return SimpleNamespace(finish=lambda: None)

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=init, get_run=lambda: None))
    tracker = cluster.OptionalSwanLabRun(**online)
    tracker.finish()
    assert modes == ["online", "online", "online", "offline"]
    assert "state=initialized requested_mode=offline" in capsys.readouterr().out


def test_online_init_never_replaces_sdk_run_registered_before_error(online, monkeypatch, capsys):
    active = None
    modes = []
    finished = []

    def init(**options):
        nonlocal active
        modes.append(options["mode"])
        active = SimpleNamespace(finish=lambda: finished.append(True))
        raise TimeoutError()

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=init, get_run=lambda: active))
    tracker = cluster.OptionalSwanLabRun(**online)
    tracker.finish()
    another = cluster.OptionalSwanLabRun(**online)
    another.finish()
    assert modes == ["online"]
    assert not finished
    output = capsys.readouterr().out
    assert "reason=sdk_run_state" in output
    assert "reason=sdk_run_active" in output


@pytest.mark.parametrize(("mode", "expected"), [("offline", ["offline"]), ("disabled", [])])
def test_explicit_local_modes_do_not_try_online(online, mode, expected, monkeypatch):
    modes = []

    def init(**options):
        modes.append(options["mode"])
        return SimpleNamespace(finish=lambda: None)

    monkeypatch.setenv("SWANLAB_MODE", mode)
    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=init, get_run=lambda: None))
    tracker = cluster.OptionalSwanLabRun(**online)
    tracker.finish()
    assert modes == expected


def test_distinct_jobs_reuse_only_their_own_id_on_lost_response(online, monkeypatch):
    issued = {}

    def get_run():
        raise RuntimeError("No active Run. Call swanlab.init() first.")

    def init(**options):
        issued.setdefault(options["name"], []).append(options)
        if len(issued[options["name"]]) == 1:
            raise TimeoutError("522 after registration")
        return SimpleNamespace(finish=lambda: None)

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=init, get_run=get_run))
    monkeypatch.setenv("SWANLAB_RUN_ID", "shared_environment_id")
    for target in ("cmd", "motion"):
        tracker = cluster.OptionalSwanLabRun(**dict(online, name=f"rc24_{target}_42"))
        tracker.finish()
    assert len(issued) == 2
    for attempts in issued.values():
        assert len(attempts) == 2
        assert attempts[0]["id"] == attempts[1]["id"] != "shared_environment_id"
        assert all(a["resume"] == "allow" and a["mode"] == "online" for a in attempts)
    assert len({attempts[0]["id"] for attempts in issued.values()}) == 2


def test_unidentified_legacy_run_is_not_registered_twice(online, monkeypatch):
    requests = []

    def init(*, project, experiment_name, logdir, config, mode):
        requests.append(mode)
        if mode == "online":
            raise TimeoutError("response lost")
        return SimpleNamespace(finish=lambda: None)

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=init, get_run=lambda: None))
    tracker = cluster.OptionalSwanLabRun(**online)
    tracker.finish()
    assert requests == ["online", "offline"]
