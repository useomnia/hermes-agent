"""A process handle is useful only inside its launching session."""

import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from gateway.session_context import bound_session_id
from tools import process_registry as processes
from tools.private_run import PrivateRun, bind_run


@contextmanager
def _caller(session, credential="test-private-reference", binding=True):
    run = (
        PrivateRun(credential, owns_targeting=binding) if session is not None else None
    )
    with bind_run(run), bound_session_id(session):
        yield


def _tool(action, process=None, *, task="default"):
    args = {"action": action}
    if process:
        args["session_id"] = process.id
    return json.loads(processes._handle_process(args, task_id=task))


def _spawn(registry, session, *, host=False):
    with _caller(session), patch.object(processes.threading, "Thread"):
        if host:
            with patch.object(
                processes.subprocess, "Popen", return_value=SimpleNamespace(pid=913)
            ):
                return registry.spawn_local(
                    "sample", task_id="default", session_key="run-1"
                )
        backend = Mock()
        backend.execute.return_value = {"returncode": 0, "output": "914"}
        return registry.spawn_via_env(
            backend, "sample", task_id="default", session_key="run-1"
        )


@pytest.fixture
def registry(monkeypatch, tmp_path):
    instance = processes.ProcessRegistry()
    monkeypatch.setattr(processes, "process_registry", instance)
    monkeypatch.setattr(processes, "CHECKPOINT_PATH", tmp_path / "commands.json")
    monkeypatch.setattr(instance, "_safe_host_start_time", lambda _pid: 913)
    return instance


@pytest.mark.parametrize("binding", [True, False])
@pytest.mark.parametrize("finished", [True, False])
def test_commands_are_visible_only_in_the_session_that_launched_them(
    registry, binding, finished
):
    ours = _spawn(registry, "first")
    theirs = _spawn(registry, "other")
    ordinary = _spawn(registry, None)
    if finished:
        for command in (ours, theirs, ordinary):
            command.exited = True
            registry._move_to_finished(command)
    with _caller("first", "replacement-reference", binding):
        assert [p["session_id"] for p in _tool("list")["processes"]] == [ours.id]
        assert [
            p["session_id"] for p in _tool("list", task="new-task")["processes"]
        ] == [ours.id]
        assert _tool("log", ours).get("status") != "not_found"
    with _caller("other"):
        assert [p["session_id"] for p in _tool("list")["processes"]] == [theirs.id]
    with _caller(None):
        assert [p["session_id"] for p in _tool("list")["processes"]] == [ordinary.id]


@pytest.mark.parametrize(
    "action,method",
    [
        ("poll", "poll"),
        ("log", "read_log"),
        ("wait", "wait"),
        ("kill", "kill_process"),
        ("write", "write_stdin"),
        ("submit", "submit_stdin"),
        ("close", "close_stdin"),
    ],
)
@pytest.mark.parametrize("caller", ["another", "", None])
def test_a_handle_alone_does_not_authorize_an_operation(
    registry, action, method, caller
):
    job = _spawn(registry, "first")
    with patch.object(registry, method, return_value={"status": "ok"}) as operation:
        with _caller(caller):
            refused = _tool(action, job)
            assert refused == {
                "status": "not_found",
                "error": f"No process with ID {job.id}",
            }
            operation.assert_not_called()
        with _caller("first", "new-execution"):
            assert _tool(action, job) == {"status": "ok"}
            operation.assert_called_once()


def test_a_private_command_cannot_target_an_ordinary_process(registry):
    ordinary = _spawn(registry, None)
    with _caller("first"):
        assert _tool("log", ordinary)["status"] == "not_found"
        assert _tool("log", SimpleNamespace(id="missing"))["status"] == "not_found"


def test_an_unbound_private_request_cannot_start_or_discover_a_command(registry):
    _spawn(registry, None)
    backend = Mock()
    backend.execute.return_value = {"returncode": 0, "output": ""}
    with _caller(""):
        with pytest.raises(ValueError, match="session"):
            registry.spawn_via_env(backend, "sample")
        with patch.object(processes.subprocess, "Popen") as popen:
            with pytest.raises(ValueError, match="session"):
                registry.spawn_local("sample")
            popen.assert_not_called()
        backend.execute.assert_not_called()
        assert _tool("list")["processes"] == []


def test_a_restored_command_retains_a_session_without_retaining_a_run(
    registry, monkeypatch
):
    process = _spawn(registry, "first", host=True)
    assert "test-private-reference" not in processes.CHECKPOINT_PATH.read_text()
    restored = processes.ProcessRegistry()
    monkeypatch.setattr(
        restored, "_host_pid_is_ours", lambda pid, start: pid == start == 913
    )
    monkeypatch.setattr(restored, "_refresh_detached_session", lambda s: s)
    monkeypatch.setattr(processes, "process_registry", restored)
    assert restored.recover_from_checkpoint() == 1
    with _caller("other"):
        assert _tool("list")["processes"] == []
        assert _tool("log", process)["status"] == "not_found"
    with _caller("first", "a-fresh-binding"):
        assert [p["session_id"] for p in _tool("list")["processes"]] == [process.id]
