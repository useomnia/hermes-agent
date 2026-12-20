"""A worker may answer for one served profile or for the whole process."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import GatewayConfig, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.run_worker import RunWorkerAdapter
from hermes_constants import get_hermes_home

pytestmark = pytest.mark.asyncio
AUTH = {"Authorization": "Bearer profile-check"}
PROBE = "/v1/omnio/quiescence"


@pytest.fixture
def server(tmp_path, monkeypatch):
    homes = {name: tmp_path / name for name in ("default", "red", "blue")}
    for home in homes.values():
        home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(homes["default"]))
    monkeypatch.setattr(
        "hermes_cli.profiles.profiles_to_serve",
        lambda multiplex: list(homes.items()),
    )
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", homes.__getitem__)
    instance = RunWorkerAdapter(
        PlatformConfig(enabled=True, extra={"key": "profile-check"})
    )
    instance.gateway_runner = SimpleNamespace(
        config=GatewayConfig(multiplex_profiles=True),
    )
    yield instance
    for db in getattr(instance, "_session_dbs", {}).values():
        db.close()
    if instance._response_store is not None:
        instance._response_store.close()


@asynccontextmanager
async def serve(worker):
    app = web.Application(middlewares=[worker._make_profile_prefix_middleware()])
    for method, path, handler in worker._http_route_table():
        if path in {PROBE, "/v1/capabilities"}:
            for prefix in ("", "/p/{profile}"):
                app.router.add_route(method, prefix + path, handler)
    async with TestClient(TestServer(app)) as client:
        yield client


async def status(client, prefix):
    response = await client.get(prefix + PROBE, headers=AUTH)
    body = await response.json()
    assert response.status == (
        503 if not body["known"] else 409 if body["total"] else 200
    )
    return body


async def test_profile_verification_opens_just_its_own_usage_ledger(server, tmp_path):
    async with serve(server) as client:
        red = tmp_path / "red" / "state.db"
        assert not red.exists()
        assert (await client.get("/p/red/v1/capabilities")).status == 401
        assert (
            await client.get("/p/unknown/v1/capabilities", headers=AUTH)
        ).status == 404
        assert not red.exists()
        doc = await client.get("/p/red/v1/capabilities", headers=AUTH)
        assert doc.status == 200
        assert (await doc.json())["features"]["run_profile"] == {
            "apiVersion": 1,
            "name": "red",
            "storeReady": True,
            "scopedIdle": True,
        }
        assert red.is_file()
        assert not (tmp_path / "blue" / "state.db").exists()
        assert (await client.get("/p/red/v1/capabilities", headers=AUTH)).status == 200
        assert list(server._session_dbs) == [str(red.parent)]


async def test_does_not_confirm_a_profile_with_an_unavailable_store(
    server, monkeypatch
):
    opening = AsyncMock(return_value=None)
    monkeypatch.setattr(server, "_ensure_session_db_async", opening)
    async with serve(server) as client:
        root = await client.get("/v1/capabilities", headers=AUTH)
        assert root.status == 200
        assert "storeReady" not in (await root.json())["features"]["run_profile"]
        opening.assert_not_awaited()
        reply = await client.get("/p/red/v1/capabilities", headers=AUTH)
        assert reply.status == 503
        assert "features" not in await reply.json()
        opening.assert_awaited_once()


async def test_profile_never_confirms_a_different_session_store(
    server, tmp_path, monkeypatch
):
    opening = AsyncMock(
        return_value=SimpleNamespace(db_path=tmp_path / "blue" / "state.db")
    )
    monkeypatch.setattr(server, "_ensure_session_db_async", opening)
    async with serve(server) as client:
        reply = await client.get("/p/red/v1/capabilities", headers=AUTH)
        assert reply.status == 503
        assert "blue" not in await reply.text()


@pytest.mark.parametrize("owner", ["red", None, "", "   ", 99])
async def test_only_a_proven_other_active_run_can_be_excluded(
    server, owner, monkeypatch
):
    monkeypatch.setattr("tools.async_delegation.quiescence_work_count", lambda: 0)
    task = asyncio.get_running_loop().create_future()
    server._active_run_tasks["run"] = task
    if owner is not None:
        server._run_statuses["run"] = {"owner_profile": owner}
    async with serve(server) as client:
        for path in ("", "/p/red", "/p/blue", "/p/default"):
            result = await status(client, path)
            own = path in ("", "/p/red") or owner != "red"
            assert result["known"] and result["counts"]["api_runs"] == int(own)
            assert result["total"] == int(own)
            assert server.active_agent_work_count() == 1
        task.set_result(None)
        assert (await status(client, ""))["total"] == 0


@pytest.mark.parametrize(
    "counter",
    [
        "_pending_agent_requests",
        "_inflight_agent_runs",
        "_detached_api_work",
        "_background_agent_tasks",
    ],
)
async def test_unscoped_activity_blocks_every_profile(server, counter, monkeypatch):
    monkeypatch.setattr("tools.async_delegation.quiescence_work_count", lambda: 0)
    if counter in {"_detached_api_work", "_background_agent_tasks"}:
        getattr(server, counter).add(asyncio.get_running_loop().create_future())
    else:
        setattr(server, counter, 1)
    async with serve(server) as client:
        for path in ("", "/p/red", "/p/blue"):
            proof = await status(client, path)
            assert proof["known"] and proof["counts"]["api_runs"] == 1
            assert proof["total"] == 1


@pytest.mark.parametrize("blocked", [False, True])
async def test_whole_worker_counts_pending_results_in_every_profile(
    server, monkeypatch, tmp_path, blocked
):
    visited = []

    def deliveries():
        name = get_hermes_home().name
        visited.append(name)
        if name == "red":
            if blocked:
                raise RuntimeError("private reason")
            return 2
        return 0

    monkeypatch.setattr("tools.async_delegation.quiescence_work_count", deliveries)
    (tmp_path / "red" / "state.db").touch()
    async with serve(server) as client:
        only_blue = await status(client, "/p/blue")
        assert only_blue["known"] and only_blue["total"] == 0
        assert visited == ["blue"]
        visited.clear()
        for path in ("", "/p/red"):
            result = await status(client, path)
            assert result["known"] == (not blocked)
            if blocked:
                assert result["total"] > 0
                assert "private reason" not in str(result)
            else:
                assert result["counts"]["async_delegations"] == 2
                assert result["total"] == 2
        assert visited.count("red") == 2
        assert "default" in visited
        assert "blue" not in visited


async def test_missing_inventory_cannot_prove_a_shared_worker_idle(server, monkeypatch):
    def unavailable(**_):
        raise OSError("private reason")

    monkeypatch.setattr("hermes_cli.profiles.profiles_to_serve", unavailable)
    async with serve(server) as client:
        result = await status(client, "")
        assert not result["known"] and result["total"] > 0
        assert "private reason" not in str(result)


async def test_general_api_retains_whole_process_accounting(server, monkeypatch):
    monkeypatch.setattr("tools.async_delegation.quiescence_work_count", lambda: 0)
    regular = APIServerAdapter(
        PlatformConfig(enabled=True, extra={"key": "profile-check"})
    )
    regular.gateway_runner = server.gateway_runner
    regular._active_run_tasks["run"] = asyncio.get_running_loop().create_future()
    regular._run_statuses["run"] = {"owner_profile": "red"}
    async with serve(regular) as client:
        assert (await status(client, "/p/blue"))["total"] == 1
    if regular._response_store is not None:
        regular._response_store.close()


async def test_real_background_delivery_keeps_its_profile_busy_until_acknowledged(
    server,
):
    import time

    from tools import async_delegation as jobs

    event = {"delegation_id": "job_a", "status": "completed", "origin_turn_id": "first"}
    async with serve(server) as client:
        with server._profile_scope("red"):
            jobs._persist_dispatch({
                "delegation_id": "job_a",
                "dispatched_at": time.time(),
            })
        assert (await status(client, "/p/blue"))["total"] == 0
        assert (await status(client, "/p/red"))["counts"]["async_delegations"] == 1
        with server._profile_scope("red"):
            jobs._persist_completion(event, {"result": "ok"})
        assert (await status(client, ""))["counts"]["async_delegations"] == 1
        with server._profile_scope("red"):
            assert jobs.claim_completion_delivery("job_a", "receiver")
        assert (await status(client, "/p/blue"))["total"] == 0
        assert (await status(client, "/p/red"))["counts"]["async_delegations"] == 1
        assert (await status(client, ""))["counts"]["async_delegations"] == 1
        with server._profile_scope("red"):
            assert jobs.complete_completion_delivery("job_a", "receiver")
        assert (await status(client, ""))["total"] == 0
        assert (await status(client, "/p/red"))["total"] == 0
