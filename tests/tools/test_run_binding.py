"""A run binding identifies every outbound request by its reference alone.

The process may have been launched for any Brand. A bound run must reach the
Toolbox, browser runner and durable-file hooks without that startup Brand,
and must fail rather than fall back to it.
"""

import io
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from weakref import WeakKeyDictionary

import pytest

from tools.private_run import PrivateRun, REFERENCE_HEADER, bind_run, bound_targeting, target_headers
from tools.thread_context import propagate_context_to_thread, propagate_origin_context_to_thread

LOCAL = "http://127.0.0.1:8642"


@pytest.fixture
def paired_env(monkeypatch):
    monkeypatch.setenv("OMNIO_TOOLBOX_URL", f"{LOCAL}/internal/toolbox")
    monkeypatch.setenv("OMNIO_TOOLBOX_BEARER", "pair-secret")
    monkeypatch.setenv("OMNIO_BROWSER_EXEC_URL", f"{LOCAL}/internal/toolbox/browser/exec")
    monkeypatch.setenv("OMNIO_TOOLBOX_BRAND", "startup-brand")
    monkeypatch.setenv("OMNIO_BRAND_ID", "startup-brand")
    monkeypatch.setenv("OMNIO_INTERNAL_TOKEN", "service-token")
    monkeypatch.setenv("OMNIO_FILE_FETCH_HOOK", f"{LOCAL}/internal/files/fetch")
    monkeypatch.setenv("OMNIO_FILE_SEARCH_HOOK", f"{LOCAL}/internal/files/search")
    monkeypatch.delenv("SPRITES_DISABLE_PROFILE_CACHE_SYNC", raising=False)


def _sprites(url=f"{LOCAL}/internal/toolbox"):
    from tools.environments.sprites import SpritesEnvironment

    env = SpritesEnvironment.__new__(SpritesEnvironment)
    env.toolbox_url = url
    env.bearer_token = "pair-secret"
    env.brand = "startup-brand"
    env.timeout = 60
    return env


def _all_identities(task_id="task"):
    """Every header set Hermes builds for a paired Toolbox or hook request."""
    from tools import browser_tool, browser_use_cli, file_tools

    browser = browser_tool._toolbox_browser_binding(task_id)
    _url, exec_headers, exec_error = browser_use_cli._omnio_remote_binding(task_id)
    return {
        "browser": browser[1] if browser else None,
        "browser_exec": exec_headers,
        "browser_exec_error": exec_error,
        "sprites": _sprites()._identity_headers(),
        "file_hook": file_tools._durable_hook_headers(f"{LOCAL}/internal/files/fetch"),
        "file_body": file_tools._durable_hook_brand(),
    }


def test_target_headers_follow_only_a_binding():
    ambient = {"X-Omnio-Brand": "startup-brand"}
    assert target_headers(LOCAL, ambient) == ambient
    with bind_run(PrivateRun("paired")):
        assert not bound_targeting()
        assert target_headers(LOCAL, ambient) == ambient
    with bind_run(PrivateRun("bound", owns_targeting=True)):
        assert bound_targeting()
        assert target_headers(LOCAL, ambient) == {REFERENCE_HEADER: "bound"}
        with pytest.raises(ValueError):
            target_headers("https://toolbox.example", ambient)
    assert not bound_targeting()


def test_unbound_runs_keep_the_startup_brand(paired_env):
    identities = _all_identities()
    for name in ("browser", "browser_exec", "sprites"):
        assert identities[name]["X-Omnio-Brand"] == "startup-brand"
        assert REFERENCE_HEADER not in identities[name]
    assert identities["file_body"] == {"brand": "startup-brand"}
    assert REFERENCE_HEADER not in identities["file_hook"]


def test_paired_private_run_keeps_its_brand_and_adds_the_reference_where_it_did(paired_env):
    with bind_run(PrivateRun("paired")):
        identities = _all_identities()
    assert identities["sprites"]["X-Omnio-Brand"] == "startup-brand"
    assert identities["sprites"][REFERENCE_HEADER] == "paired"
    assert identities["browser"]["X-Omnio-Brand"] == "startup-brand"
    assert identities["file_body"] == {"brand": "startup-brand"}


def test_bound_run_sends_only_its_reference(paired_env):
    with bind_run(PrivateRun("run-a", owns_targeting=True)):
        identities = _all_identities()
    for name in ("browser", "browser_exec", "sprites", "file_hook"):
        assert "X-Omnio-Brand" not in identities[name], name
        assert identities[name][REFERENCE_HEADER] == "run-a", name
    assert identities["sprites"]["Authorization"] == "Bearer pair-secret"
    assert identities["file_hook"]["X-Omnio-Service-Token"] == "service-token"
    assert identities["file_body"] == {}
    assert identities["browser_exec_error"] is None


@pytest.mark.parametrize("propagate", [propagate_context_to_thread, propagate_origin_context_to_thread])
def test_binding_follows_worker_threads_and_does_not_leak_into_reused_workers(paired_env, propagate):
    with bind_run(PrivateRun("run-a", owns_targeting=True)):
        child = propagate(lambda: _sprites()._identity_headers())
    with bind_run(PrivateRun("run-b", owns_targeting=True)), ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(child).result()[REFERENCE_HEADER] == "run-a"
        unbound = pool.submit(lambda: _sprites()._identity_headers()).result()
    assert unbound["X-Omnio-Brand"] == "startup-brand"
    assert REFERENCE_HEADER not in unbound


def test_bound_run_refuses_a_remote_toolbox_instead_of_using_the_startup_brand(paired_env, monkeypatch):
    from tools import browser_tool, browser_use_cli

    remote = "https://toolbox.example"
    monkeypatch.setenv("OMNIO_TOOLBOX_URL", remote)
    monkeypatch.setenv("OMNIO_BROWSER_EXEC_URL", f"{remote}/browser/exec")
    with bind_run(PrivateRun("run-a", owns_targeting=True)):
        assert browser_tool._toolbox_browser_binding("task") is None
        url, headers, error = browser_use_cli._omnio_remote_binding("task")
        assert url is None and headers is None and "Hermes host" in error
        path, error = browser_use_cli._fetch_remote_screenshot("/tmp/screenshots/shot.png", task_id="task")
        assert path is None and "Hermes host" in error
        with pytest.raises(ValueError):
            _sprites(remote)._identity_headers()


def test_bound_run_never_runs_browser_python_on_the_host(monkeypatch):
    from tools import browser_use_cli

    for key in ("OMNIO_BROWSER_EXEC_URL", "OMNIO_TOOLBOX_URL", "OMNIO_TOOLBOX_BRAND", "OMNIO_BRAND_ID",
                "BROWSER_CDP_URL_TEMPLATE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(browser_use_cli, "_find_cli", lambda: pytest.fail("host CLI reached"))
    with bind_run(PrivateRun("run-a", owns_targeting=True)):
        result = json.loads(browser_use_cli.browser_exec("print(page_info())", task_id="task"))
    assert "cannot run on the Hermes host" in result["error"]


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_durable_file_hooks_resolve_a_bound_run_by_reference(paired_env, monkeypatch):
    from tools import file_tools

    sent = []

    def urlopen(request, timeout=None):
        sent.append((request.full_url, dict(request.header_items()), json.loads(request.data)))
        if request.full_url.endswith("/search"):
            return _Response(json.dumps({"files": [{"path": "/brand/a.txt"}]}).encode())
        return _Response(json.dumps({"path": "/brand/a.txt", "size_bytes": 1}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with bind_run(PrivateRun("run-a", owns_targeting=True)):
        assert file_tools._durable_store_matches("a.txt", 5) == [{"path": "/brand/a.txt"}]
        file_tools._handle_fetch_file({"path": "/brand/a.txt"})
    assert [url.rsplit("/", 1)[1] for url, _, _ in sent] == ["search", "fetch"]
    for _url, headers, body in sent:
        assert headers["X-hermes-run-reference"] == "run-a"
        assert "brand" not in body


def test_durable_file_hooks_refuse_a_remote_hook_for_a_bound_run(paired_env, monkeypatch):
    from tools import file_tools

    monkeypatch.setenv("OMNIO_FILE_FETCH_HOOK", "https://files.example/fetch")
    monkeypatch.setenv("OMNIO_FILE_SEARCH_HOOK", "https://files.example/search")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("remote hook reached"))
    with bind_run(PrivateRun("run-a", owns_targeting=True)):
        assert file_tools._durable_store_matches("a.txt", 5) == []
        result = json.loads(file_tools._handle_fetch_file({"path": "/brand/a.txt"}))
    assert "not reachable for this run" in result["error"]


def test_a_bound_run_publishes_only_its_own_artifacts_on_a_shared_profile(paired_env, monkeypatch, tmp_path):
    from tools.credential_files import sprites_profile_cache_sync_disabled

    assert not sprites_profile_cache_sync_disabled()
    with bind_run(PrivateRun("run-a", owns_targeting=True)):
        assert sprites_profile_cache_sync_disabled()

    env = _sprites()
    env._cache_sync_lock = threading.Lock()
    env._run_cache_managers = WeakKeyDictionary()
    env._cache_sync_manager = None
    synced = []
    monkeypatch.setattr(
        type(env), "_profile_cache_manager",
        lambda self: pytest.fail("profile-wide cache sync reached for a bound run"),
    )
    run = PrivateRun("run-a", owns_targeting=True)
    with bind_run(run):
        manager = env._run_cache_manager(str(tmp_path / "report.txt"))
        monkeypatch.setattr(manager, "sync", lambda **kwargs: synced.append(kwargs))
        env.sync_cache_files()
    assert synced == [{"force": True, "raise_on_error": True}]


def test_bound_environment_leaves_the_skill_mount_to_the_gateway(paired_env, monkeypatch):
    from tools.environments.sprites import FileSyncManager, SpritesEnvironment

    synced = []
    monkeypatch.setattr(FileSyncManager, "sync", lambda self, **kwargs: synced.append(kwargs))
    monkeypatch.setattr(SpritesEnvironment, "init_session", lambda self: None)
    with bind_run(PrivateRun("a", owns_targeting=True)):
        env = SpritesEnvironment(LOCAL, "local", "startup")
        env.sync_projected_path("/skills/brief/SKILL.md")
        env.sync_skill_files()
    assert synced == []

    # The selection belongs to this run, even on a reused environment.
    with bind_run(PrivateRun("b")):
        env.sync_skill_files()
    assert synced == [{"force": True, "raise_on_error": True}]
    with bind_run(PrivateRun("c", owns_targeting=True)):
        env.sync_skill_files()
    assert len(synced) == 1


@pytest.mark.parametrize("kind", ["bound", "paired", "unbound"])
def test_background_command_keeps_its_own_run_and_session_after_dispatch(
    paired_env, monkeypatch, tmp_path, kind,
):
    import time
    from types import SimpleNamespace
    from gateway.session_context import bound_session_id
    from tools import process_registry as processes

    gate = threading.Event()
    checkpoint = tmp_path / "processes.json"
    monkeypatch.setattr(processes, "CHECKPOINT_PATH", checkpoint)
    # Let the parent submit both commands before either poller reads its first byte.
    monkeypatch.setattr(
        processes, "time",
        SimpleNamespace(time=time.time, sleep=lambda _: gate.wait(5)),
    )
    registry = processes.ProcessRegistry()
    sessions = []
    calls = {}
    for actor in ("a", "b"):
        headers = []
        calls[actor] = headers
        env = _sprites()
        replies = iter(["771", "", "2 0\nok", "0", "0", "2 2\n"])

        def execute(command, *, instance=env, seen=headers, answers=replies, **kwargs):
            seen.append((command, instance._identity_headers()))
            return {"output": next(answers), "returncode": 0}

        monkeypatch.setattr(env, "execute", execute)
        run = None if kind == "unbound" else PrivateRun(
            "command-private-" + actor, owns_targeting=kind == "bound",
        )
        with bind_run(run), bound_session_id("session-" + actor):
            session = registry.spawn_via_env(env, "echo ok", task_id=actor)
            sessions.append(session)

    try:
        log = checkpoint.read_text()
        assert {entry["session_id"] for entry in json.loads(log)} == {s.id for s in sessions}
        assert "command-private-" not in log
    finally:
        with bind_run(PrivateRun("unrelated", owns_targeting=True)), bound_session_id("other"):
            gate.set()
            for session in sessions:
                session._reader_thread.join(timeout=5)
                assert not session._reader_thread.is_alive()

    for actor, session in zip(("a", "b"), sessions):
        assert session.exit_code == 0
        assert session.output_buffer == "ok"
        requests = calls[actor]
        assert len(requests) == 6
        expected = {"Authorization": "Bearer pair-secret", "X-Hermes-Session-Id": "session-" + actor}
        if kind != "unbound":
            expected[REFERENCE_HEADER] = "command-private-" + actor
        if kind != "bound":
            expected["X-Omnio-Brand"] = "startup-brand"
        for command, actual in requests:
            assert "command-private-" not in command
            assert actual == expected


def test_private_command_read_refusal_never_retargets_or_persists_a_run(
    paired_env, monkeypatch, tmp_path,
):
    import time
    from types import SimpleNamespace
    from gateway.session_context import bound_session_id
    from tools import process_registry as processes
    from tools.private_run import current_run

    checkpoint = tmp_path / "processes.json"
    monkeypatch.setattr(processes, "CHECKPOINT_PATH", checkpoint)
    resume = threading.Event()
    monkeypatch.setattr(
        processes, "time",
        SimpleNamespace(time=time.time, sleep=lambda _: resume.wait(5)),
    )
    registry = processes.ProcessRegistry()
    env = _sprites()
    calls = []

    def execute(command, **kwargs):
        calls.append(env._identity_headers())
        if len(calls) == 1:
            return {"output": "119", "returncode": 0}
        raise PermissionError("execution unavailable")

    monkeypatch.setattr(env, "execute", execute)
    with bind_run(PrivateRun("original-run", owns_targeting=True)), bound_session_id("original"):
        session = registry.spawn_via_env(env, "echo ok")
    with bind_run(PrivateRun("later-run", owns_targeting=True)), bound_session_id("later"):
        resume.set()
        session._reader_thread.join(timeout=5)
        assert current_run().headers(LOCAL)[REFERENCE_HEADER] == "later-run"
    assert not session._reader_thread.is_alive()
    assert session.termination_source == "backend_lost"
    assert session.completion_reason == "lost"
    assert session.output_buffer == ""
    assert len(calls) == 4
    for headers in calls:
        assert headers == {
            REFERENCE_HEADER: "original-run",
            "X-Hermes-Session-Id": "original",
            "Authorization": "Bearer pair-secret",
        }
    assert "original-run" not in checkpoint.read_text()
    assert "later-run" not in checkpoint.read_text()
