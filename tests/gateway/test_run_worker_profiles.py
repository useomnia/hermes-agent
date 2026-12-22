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
            "apiVersion": 2,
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


@pytest.fixture
def serving(server):
    import threading
    from collections import OrderedDict

    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = server.gateway_runner.config
    runner._completion_delivery_lock = threading.Lock()
    runner._completion_deliveries_inflight = set()
    runner._completion_deliveries_delivered = OrderedDict()
    runner._completion_delivery_retention = 10
    runner._session_db = AsyncMock()
    runner._session_db.get_session.side_effect = AssertionError("Wrong ledger")
    runner._inject_watch_notification = AsyncMock(return_value=True)
    server.gateway_runner = runner
    return server


def save_result(server, name, job="same_id", *, parent=True):
    import time
    from tools import async_delegation as jobs

    with server._profile_scope(name):
        store = server._ensure_session_db()
        if parent:
            store.create_session("parent", "api_server")
        event = {
            "type": "async_delegation",
            "delegation_id": job,
            "parent_session_id": "parent",
            "origin_turn_id": name + "_turn",
            "status": "completed",
            "summary": name + "_result",
            "owner_home": "spoofed",
        }
        jobs._persist_dispatch({"delegation_id": job, "dispatched_at": time.time()})
        jobs._persist_completion(event, {"result": name})
        return event


def load_results(server):
    import queue

    queue_ = queue.Queue()
    server.restore_profile_completions(queue_)
    return [queue_.get_nowait() for _ in range(queue_.qsize())]


async def test_two_recovered_results_with_the_same_id_use_their_own_ledgers(serving, tmp_path):
    import json

    from tools import async_delegation as jobs

    for name in ("red", "blue"):
        save_result(serving, name)
    events = load_results(serving)
    assert len(events) == 2
    assert not (tmp_path / "default" / "state.db").exists()
    seen = []

    async def accept(text, evt):
        await asyncio.sleep(0)
        seen.append((get_hermes_home().name, text))
        assert str(tmp_path) not in json.dumps(evt)
        return True

    runner = serving.gateway_runner
    runner._inject_watch_notification.side_effect = accept

    async def deliver(evt):
        return await serving.deliver_profile_completion(evt["summary"], evt)

    assert await asyncio.gather(*(deliver(e) for e in events)) == [True, True]
    assert set(seen) == {("red", "red_result"), ("blue", "blue_result")}
    assert await asyncio.gather(*(deliver(e) for e in events)) == [None, None]
    assert runner._inject_watch_notification.await_count == 2
    runner._session_db.get_session.assert_not_called()
    assert load_results(serving) == []
    for name in ("red", "blue"):
        with serving._profile_scope(name):
            assert jobs.quiescence_work_count() == 0


async def test_unscoped_or_unserved_event_cannot_select_a_parent(serving, monkeypatch):
    event = save_result(serving, "red")
    [restored] = load_results(serving)
    assert await serving.deliver_profile_completion("wrong", event) is None
    monkeypatch.setattr("hermes_cli.profiles.profiles_to_serve", lambda multiplex: [])
    assert await serving.deliver_profile_completion("wrong", restored) is None
    serving.gateway_runner._inject_watch_notification.assert_not_awaited()


async def test_owned_completion_refuses_a_mismatched_store_or_no_store(serving, monkeypatch):
    save_result(serving, "red")
    [event] = load_results(serving)
    with serving._profile_scope("blue"):
        wrong = serving._ensure_session_db()
    monkeypatch.setattr(serving, "_ensure_session_db_async", AsyncMock(side_effect=[wrong, None]))
    for _ in range(2):
        assert await serving.deliver_profile_completion("reply", event) is False
    serving.gateway_runner._inject_watch_notification.assert_not_awaited()
    assert len(load_results(serving)) == 1


async def test_failed_or_claimed_delivery_stays_retryable_in_the_origin_store(serving):
    from tools import async_delegation as jobs

    save_result(serving, "red")
    [event] = load_results(serving)
    with serving._profile_scope("red"):
        assert jobs.claim_completion_delivery("same_id", "occupied")
    assert await serving.deliver_profile_completion("reply", event) is False
    runner = serving.gateway_runner
    runner._inject_watch_notification.assert_not_awaited()
    with serving._profile_scope("red"):
        assert jobs.release_completion_delivery("same_id", "occupied")
    runner._inject_watch_notification.side_effect = [False, True]
    assert await serving.deliver_profile_completion("reply", event) is False
    assert len(load_results(serving)) == 1
    assert await serving.deliver_profile_completion("reply", event) is True
    assert load_results(serving) == []


async def test_missing_ledger_entry_never_gets_the_legacy_implicit_claim(serving):
    save_result(serving, "red")
    [event] = load_results(serving)
    for job in ("", "not-persisted"):
        event["delegation_id"] = job
        assert await serving.deliver_profile_completion("reply", event) is None
    serving.gateway_runner._inject_watch_notification.assert_not_awaited()


async def test_missing_parent_drops_only_the_result_on_its_own_profile(serving):
    save_result(serving, "red", parent=False)
    save_result(serving, "blue")
    events = load_results(serving)
    red = next(e for e in events if e["origin_turn_id"] == "red_turn")
    assert await serving.deliver_profile_completion("red", red) is None
    assert [e["origin_turn_id"] for e in load_results(serving)] == ["blue_turn"]
    serving.gateway_runner._inject_watch_notification.assert_not_awaited()


@pytest.mark.parametrize("batch", [False, True])
async def test_completion_from_a_supervisor_thread_keeps_dispatch_scope(serving, batch, monkeypatch):
    import queue
    import time

    from tools import async_delegation as jobs
    from tools.process_registry import process_registry

    monkeypatch.setattr(process_registry, "completion_queue", queue.Queue())
    with serving._profile_scope("red"):
        saved = {
            "delegation_id": "forgotten",
            "_origin_home": str(get_hermes_home()),
            "origin_turn_id": "owner",
            "dispatched_at": time.time(),
            "goals": ["draft"],
        }
        jobs._persist_dispatch(saved)
    with serving._profile_scope("blue"):
        other = get_hermes_home()
        if batch:
            jobs._push_batch_completion_event(saved, {"results": []}, "stalled")
        else:
            jobs._push_completion_event(saved, {"status": "stalled"}, "stalled")
        assert get_hermes_home() == other
        assert not (other / "state.db").exists()
    event = process_registry.completion_queue.get_nowait()
    [restored] = load_results(serving)
    assert event.home == restored.home
    assert event["origin_turn_id"] == "owner"
    assert await serving.deliver_profile_completion("partial result", restored) is True
    assert load_results(serving) == []


async def test_an_expired_claim_can_finish_after_the_worker_restarts(serving, monkeypatch):
    from tools import async_delegation as jobs

    save_result(serving, "red")
    with serving._profile_scope("red"):
        assert jobs.claim_completion_delivery("same_id", "old-worker")
    [event] = load_results(serving)
    assert await serving.deliver_profile_completion("answer", event) is False
    current = jobs.time.time()
    monkeypatch.setattr(jobs, "time", SimpleNamespace(time=lambda: current + 301))
    assert await serving.deliver_profile_completion("answer", event) is True
    assert load_results(serving) == []


async def test_a_failed_receipt_write_can_finish_without_injecting_twice(serving, monkeypatch):
    from tools import async_delegation as jobs

    save_result(serving, "red")
    [event] = load_results(serving)
    finish = jobs.complete_completion_delivery

    def fail(*args):
        raise OSError("no receipt")

    monkeypatch.setattr(jobs, "complete_completion_delivery", fail)
    assert await serving.deliver_profile_completion("answer", event) is False
    monkeypatch.setattr(jobs, "complete_completion_delivery", finish)
    current = jobs.time.time()
    monkeypatch.setattr(jobs, "time", SimpleNamespace(time=lambda: current + 301))
    assert await serving.deliver_profile_completion("answer", event) is True
    serving.gateway_runner._inject_watch_notification.assert_awaited_once()
    assert load_results(serving) == []
