"""A supervised worker only executes work admitted by its caller."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter

KEY = "disposable-worker-local-test-key-01852"
AUTH = {"Authorization": f"Bearer {KEY}"}
REFERENCE = {"X-Hermes-Run-Reference": "test-run-reference-1"}


@pytest.fixture
def worker(monkeypatch, tmp_path):
    from gateway.run_worker import RunWorkerAdapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = RunWorkerAdapter(
        PlatformConfig(enabled=True, extra={"key": KEY, "host": "127.0.0.1"})
    )
    adapter.gateway_runner = SimpleNamespace(
        config=SimpleNamespace(multiplex_profiles=False),
        _running=True,
        _draining=False,
        _external_drain_active=False,
    )
    yield adapter
    if adapter._response_store is not None:
        adapter._response_store.close()


@asynccontextmanager
async def serve(worker):
    app = web.Application()
    for method, path, handler in worker._http_route_table():
        app.router.add_route(method, path, handler)
    async with TestClient(TestServer(app)) as client:
        yield client


@pytest.mark.asyncio
async def test_worker_advertises_exactly_the_available_controls(worker):
    async with serve(worker) as client:
        assert (await client.get("/v1/capabilities")).status == 401
        result = await client.get("/v1/capabilities", headers=AUTH)
        assert result.status == 200
        doc = await result.json()
        assert doc["runtime"]["mode"] == "run_worker"
        features = doc["features"]
        assert features["run_binding"]["required"] is True
        assert features["run_stop"] and features["run_steer"]
        for name in (
            "responses_api",
            "chat_completions",
            "session_fork",
            "model_options",
            "mcp_reload",
            "session_resources",
            "session_chat",
            "private_run_context",
        ):
            assert not features.get(name)
        routes = {(m, path) for m, path, _ in worker._http_route_table()}
        for entry in doc["endpoints"].values():
            assert (entry["method"], entry["path"].split("?")[0]) in routes
        for route in (
            ("GET", "/health/detailed"),
            ("GET", "/v1/models"),
            ("GET", "/v1/skills"),
            ("POST", "/v1/skills/reload"),
            ("POST", "/v1/runs"),
            ("GET", "/v1/runs/{run_id}/events"),
            ("POST", "/v1/runs/{run_id}/approval"),
            ("GET", "/v1/runs/{run_id}/steers/{steer_id}"),
            ("POST", "/v1/omnio/tool-approval"),
            ("POST", "/v1/omnio/user-input"),
            ("GET", "/v1/omnio/quiescence"),
            ("PUT", "/api/sessions/{session_id}/messages"),
            ("GET", "/api/sessions/{session_id}/delegations"),
            ("POST", "/api/sessions/{session_id}/subagents/{subagent_id}/cancel"),
        ):
            assert route in routes
    assert APIServerAdapter.requires_run_binding is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/responses"),
        ("POST", "/api/sessions"),
        ("POST", "/api/sessions/foo/chat"),
        ("POST", "/api/sessions/foo/chat/stream"),
        ("DELETE", "/api/sessions/foo"),
        ("DELETE", "/api/sessions/foo/messages"),
        ("POST", "/api/cron/fire"),
        ("POST", "/api/jobs"),
        ("POST", "/api/jobs/foo/run"),
        ("POST", "/api/platforms/discord/events"),
        ("POST", "/v1/mcp/reload"),
    ],
)
async def test_no_other_turn_source_even_with_the_key(worker, method, path):
    async with serve(worker) as client:
        reply = await client.request(method, path, json={}, headers=AUTH)
        assert reply.status in (404, 405)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "body", "status"),
    [
        ({}, {"run_binding": {}}, 401),
        (AUTH, {}, 400),
        (AUTH | REFERENCE, {}, 400),
        (AUTH | REFERENCE, {"run_prompt": "old context"}, 400),
        (AUTH, {"run_binding": {}}, 400),
        (AUTH | REFERENCE, {"run_binding": {}, "previous_response_id": "old"}, 400),
        (AUTH | REFERENCE, {"run_binding": {}, "turn_id": ""}, 400),
        (AUTH | REFERENCE, {"run_binding": {}, "turn_id": None}, 400),
        (AUTH | REFERENCE, {"run_binding": {}, "session_id": None}, 400),
    ],
)
async def test_worker_requires_bound_input_and_session(
    worker, headers, body, status, monkeypatch
):
    make = Mock(side_effect=AssertionError("Unbound input reached the model"))
    monkeypatch.setattr(worker, "_create_agent", make)
    async with serve(worker) as client:
        response = await client.post(
            "/v1/runs",
            json={
                "input": "hello",
                "turn_id": "job-one",
                "session_id": "chat-one",
                "conversation_id": "conversation-one",
                **body,
            },
            headers=headers,
        )
        assert response.status == status
    make.assert_not_called()
    assert not worker._run_statuses


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["opening", "draining", "retired"])
async def test_worker_refuses_during_startup_and_drain(worker, state):
    runner = worker.gateway_runner
    runner._running = state != "opening"
    runner._draining = state == "draining"
    runner._external_drain_active = state == "retired"
    async with serve(worker) as client:
        response = await client.post(
            "/v1/runs",
            json={"input": "x", "run_binding": {}, "session_id": "s", "turn_id": "t"},
            headers=AUTH | REFERENCE,
        )
        assert response.status == 503
    assert not worker._run_statuses


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["0.0.0.0", "10.1.1.1", "127.0.0.1.example.org", ""])
async def test_worker_cannot_bind_outside_loopback(worker, bad, monkeypatch):
    worker._host = bad
    connect = AsyncMock(return_value=True)
    monkeypatch.setattr(APIServerAdapter, "connect", connect)
    assert not await worker.connect()
    connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_standing_grants_loaded(worker, monkeypatch):
    async def open_listener(*args, **kwargs):
        worker._start_omnio_approval_snapshot_refresh()
        return True

    reader = Mock(side_effect=AssertionError("Private grants came from profile"))
    monkeypatch.setattr(worker, "_omnia_approval_source", reader)
    monkeypatch.setattr(APIServerAdapter, "connect", open_listener)
    assert await worker.connect()
    reader.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fail", ["shutdown", "unavailable", "during", "running", "error"]
)
async def test_worker_lifetime(monkeypatch, fail):
    from gateway.run_worker import RunWorkerAdapter, serve_run_worker

    startup = asyncio.Event()
    release = asyncio.Event()
    runner = Mock()
    runner._running = False
    runner.adapters = {}
    runner.config.platforms = {
        Platform.API_SERVER: PlatformConfig(
            enabled=True, extra={"host": "127.0.0.1", "key": KEY}
        )
    }
    runner._abort_startup_if_shutdown_requested = AsyncMock(
        side_effect=[fail == "shutdown", fail == "during"]
    )

    async def connect(adapter, platform):
        assert isinstance(adapter, RunWorkerAdapter)
        assert platform == Platform.API_SERVER
        assert adapter.gateway_runner is runner
        assert not runner._running
        startup.set()
        await release.wait()
        if fail == "error":
            raise RuntimeError("connect failed")
        return fail != "unavailable"

    runner._connect_initial_adapter_with_timeout = AsyncMock(side_effect=connect)
    runner._safe_adapter_disconnect = AsyncMock()
    runner.wait_for_shutdown = AsyncMock()
    runner.should_exit_with_failure = False
    runner.exit_code = None
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", Mock())
    warmup = Mock()
    monkeypatch.setattr("gateway.run._start_agent_stack_warmup", warmup)
    lifetime = asyncio.create_task(serve_run_worker(runner))
    if fail != "shutdown":
        await asyncio.wait_for(startup.wait(), 2)
        assert not runner.adapters
        assert not runner._running
        warmup.assert_called_once_with()
    else:
        warmup.assert_not_called()
    release.set()
    if fail == "error":
        with pytest.raises(RuntimeError, match="connect failed"):
            await lifetime
    else:
        assert await lifetime is (fail != "unavailable")
    runner._stop_loop_liveness_guards.assert_called_once_with()
    if fail in {"error", "unavailable"}:
        runner._safe_adapter_disconnect.assert_awaited_once()
    if fail != "running":
        assert not runner.adapters
        assert not runner._running
        runner._spawn_supervised.assert_not_called()
        return
    assert runner._running
    assert set(runner.adapters) == {Platform.API_SERVER}
    watchers = {call.args[1] for call in runner._spawn_supervised.call_args_list}
    assert watchers == {"process_watcher_dispatcher", "async_delegation_watcher"}
    runner.wait_for_shutdown.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_must_not_replace_an_existing_process(monkeypatch):
    from gateway.run import start_gateway

    monkeypatch.setenv("HERMES_RUN_WORKER", "1")
    consult_pid = Mock(return_value=31337)
    monkeypatch.setattr("gateway.status.get_running_pid", consult_pid)
    terminate = Mock(side_effect=AssertionError("worker requested a takeover"))
    monkeypatch.setattr("gateway.status.terminate_pid", terminate)
    assert not await start_gateway(replace=True)
    terminate.assert_not_called()
    consult_pid.assert_not_called()


@pytest.mark.asyncio
async def test_listener_must_be_enabled(monkeypatch):
    from gateway.run_worker import serve_run_worker

    runner = Mock()
    runner.config.platforms = {}
    runner._running = False
    assert not await serve_run_worker(runner)
    runner.config.platforms = {Platform.API_SERVER: PlatformConfig(enabled=False)}
    assert not await serve_run_worker(runner)
    assert not runner._running
    runner._connect_initial_adapter_with_timeout.assert_not_called()


@pytest.mark.asyncio
async def test_worker_has_no_browser_origins(worker, monkeypatch):
    worker._cors_origins = ("*",)
    connect = AsyncMock(return_value=True)
    monkeypatch.setattr(APIServerAdapter, "connect", connect)
    assert not await worker.connect()
    connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_plugin_discovery_releases_watcher(monkeypatch):
    from gateway.run_worker import serve_run_worker

    runner = Mock()
    runner.config.platforms = {Platform.API_SERVER: PlatformConfig(enabled=True)}
    monkeypatch.setattr(
        "hermes_cli.plugins.discover_plugins",
        Mock(side_effect=RuntimeError("discovery")),
    )
    with pytest.raises(RuntimeError, match="discovery"):
        await serve_run_worker(runner)
    runner._start_loop_liveness_guards.assert_called_once()
    runner._stop_loop_liveness_guards.assert_called_once_with()
    runner._connect_initial_adapter_with_timeout.assert_not_called()


@pytest.mark.asyncio
async def test_worker_can_inspect_models_only_with_authority(worker):
    async with serve(worker) as client:
        assert (await client.get("/v1/models")).status == 401
        result = await client.get("/v1/models", headers=AUTH)
        assert result.status == 200
        models = (await result.json())["data"]
        assert models and all(m["object"] == "model" and m["id"] for m in models)
        assert (await client.post("/v1/models", headers=AUTH)).status == 405
