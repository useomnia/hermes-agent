"""HTTP admission under real SQLite contention; inference is isolated."""

import asyncio
import sqlite3
import time
from unittest.mock import MagicMock, patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from hermes_state import SessionDB
from tests.gateway.test_api_server_runs import _create_runs_app, _make_adapter


def _agent():
    agent = MagicMock()
    agent.run_conversation.return_value = {"final_response": "done"}
    agent.session_prompt_tokens = 0
    agent.session_completion_tokens = 0
    agent.session_total_tokens = 0
    return agent


@pytest.mark.asyncio
async def test_new_run_reports_monotonic_admission_stages(monkeypatch):
    adapter = _make_adapter(api_key="local-key")
    clock = MagicMock(wraps=time)
    clock.monotonic.return_value = 10.0
    monkeypatch.setattr("gateway.platforms.api_server.time", clock)
    monkeypatch.setattr("gateway.run_idempotency.time", clock)
    lock = adapter._run_admission_lock
    acquire_lock = lock.acquire
    history = adapter._conversation_history_for_session
    # Advance only the first transaction. Background status writes can also
    # run before the HTTP response is sent.
    first_commit = True

    async def acquire():
        clock.monotonic.return_value += 1
        return await acquire_lock()

    async def read_history(session_id):
        clock.monotonic.return_value += 2
        return await history(session_id)

    def advance_database_clock(statement):
        nonlocal first_commit
        if first_commit and statement == "BEGIN IMMEDIATE":
            clock.monotonic.return_value += 1
        if first_commit and statement == "COMMIT":
            clock.monotonic.return_value += 3
            first_commit = False

    monkeypatch.setattr(lock, "acquire", acquire)
    monkeypatch.setattr(adapter, "_conversation_history_for_session", read_history)
    adapter._run_idempotency._conn.set_trace_callback(advance_database_clock)
    monkeypatch.setattr(adapter, "_create_agent", MagicMock(return_value=_agent()))
    try:
        async with TestClient(TestServer(_create_runs_app(adapter))) as client:
            response = await client.post(
                "/v1/runs",
                headers={"Authorization": "Bearer local-key"},
                json={"input": "hello", "turn_id": "timed", "session_id": "private"},
            )
            assert response.status == 202
            assert response.headers["Server-Timing"] == (
                "hermes-total;dur=7000.00, hermes-lock;dur=1000.00, "
                "hermes-history;dur=2000.00, hermes-reserve;dur=4000.00, "
                "hermes-commit;dur=3000.00"
            )
            await asyncio.gather(*adapter._active_run_tasks.values())
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_no_session_or_turn_omits_unused_timings():
    adapter = _make_adapter()
    try:
        with patch.object(adapter, "_create_agent", return_value=_agent()):
            async with TestClient(TestServer(_create_runs_app(adapter))) as client:
                response = await client.post("/v1/runs", json={"input": "hello"})
                assert response.status == 202
                metrics = response.headers["Server-Timing"].split(", ")
                assert {m.split(";")[0] for m in metrics} == {"hermes-total", "hermes-lock"}
                await asyncio.gather(*adapter._active_run_tasks.values())
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_session_writer_still_allows_http_admission_and_status(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    session = SessionDB(tmp_path / "state.db")
    session.create_session("conversation", source="api_server")
    adapter = _make_adapter()
    adapter._session_db = session
    blocker = sqlite3.connect(session.db_path)
    try:
        blocker.execute("BEGIN IMMEDIATE")
        with patch.object(adapter, "_create_agent", return_value=_agent()):
            async with TestClient(TestServer(_create_runs_app(adapter))) as client:
                response = await client.post(
                    "/v1/runs",
                    json={
                        "input": "hello",
                        "turn_id": "session-pressure",
                        "session_id": "conversation",
                    },
                )
                assert response.status == 202
                run_id = (await response.json())["run_id"]
                status = await client.get(f"/v1/runs/{run_id}")
                assert status.status == 200
                blocker.rollback()
                await asyncio.gather(*adapter._active_run_tasks.values())
    finally:
        blocker.rollback()
        blocker.close()
        await adapter.disconnect()
        session.close()


@pytest.mark.asyncio
async def test_reservation_lock_refuses_without_starting_then_replays_once():
    adapter = _make_adapter()
    blocker = sqlite3.connect(adapter._run_idempotency.db_path)
    app = _create_runs_app(adapter)
    app.router.add_get("/v1/runs", adapter._handle_recoverable_runs)
    body = {"input": "hello", "turn_id": "pressure"}
    try:
        blocker.execute("BEGIN IMMEDIATE")
        with patch.object(adapter, "_create_agent", return_value=_agent()) as create:
            async with TestClient(TestServer(app)) as client:
                response = await client.post("/v1/runs", json=body)
                assert response.status == 503
                assert (await response.json())["error"][
                    "code"
                ] == "run_reservation_busy"
                assert response.headers["Retry-After"] == "1"
                assert "Server-Timing" not in response.headers
                assert adapter._run_idempotency.get("pressure") is None
                create.assert_not_called()
                blocker.rollback()
                accepted = await client.post("/v1/runs", json=body)
                replay = await client.post("/v1/runs", json=body)
                assert accepted.status == replay.status == 202
                assert "hermes-reserve;dur=" in accepted.headers["Server-Timing"]
                assert "hermes-history" not in accepted.headers["Server-Timing"]
                assert "Server-Timing" not in replay.headers
                assert (await accepted.json())["run_id"] == (await replay.json())[
                    "run_id"
                ]
                await asyncio.gather(*adapter._active_run_tasks.values())
                create.assert_called_once()
    finally:
        blocker.rollback()
        blocker.close()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_inventory_stays_incomplete_during_off_loop_reservation():
    adapter = _make_adapter()
    blocker = sqlite3.connect(adapter._run_idempotency.db_path)
    app = _create_runs_app(adapter)
    app.router.add_get("/v1/runs", adapter._handle_recoverable_runs)
    try:
        blocker.execute("BEGIN IMMEDIATE")
        async with TestClient(TestServer(app)) as client:
            pending = asyncio.create_task(
                client.post("/v1/runs", json={"input": "hello", "turn_id": "pending"})
            )
            async with asyncio.timeout(5):
                while not adapter._run_admission_tasks:
                    await asyncio.sleep(0)
                inventory = await client.get("/v1/runs?recoverable=1")
                assert (await inventory.json())["inventory"]["complete"] is False
                assert not pending.done()
                health = await client.get("/v1/capabilities")
                assert health.status == 200
            assert (await pending).status == 503
            inventory = await client.get("/v1/runs?recoverable=1")
            assert (await inventory.json())["inventory"]["complete"] is True
    finally:
        blocker.rollback()
        blocker.close()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_disconnected_admission_publishes_one_run_for_same_id_recovery():
    adapter = _make_adapter()
    blocker = sqlite3.connect(adapter._run_idempotency.db_path)
    request = MagicMock()
    request.headers = {}
    from unittest.mock import AsyncMock

    request.json = AsyncMock(return_value={"input": "hello", "turn_id": "disconnect"})
    try:
        blocker.execute("BEGIN IMMEDIATE")
        with patch.object(adapter, "_create_agent", return_value=_agent()) as create:
            pending = asyncio.create_task(adapter._handle_runs(request))
            async with asyncio.timeout(5):
                while not adapter._run_admission_tasks:
                    await asyncio.sleep(0)
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                assert adapter.quiescence_agent_work_count() > 0
                blocker.rollback()
                await asyncio.gather(*adapter._run_admission_tasks)
                response = await adapter._handle_runs(request)
                assert response.status == 202
                await asyncio.gather(*adapter._active_run_tasks.values())
                create.assert_called_once()
                record = await adapter._run_reservation_io(None, "get", "disconnect")
                assert record.run_id in adapter._run_statuses
    finally:
        blocker.rollback()
        blocker.close()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_reserved_turn_replays_while_reservation_writer_is_busy():
    adapter = _make_adapter()
    blocker = sqlite3.connect(adapter._run_idempotency.db_path)
    body = {"input": "hello", "turn_id": "accepted-before-contention"}
    try:
        with patch.object(adapter, "_create_agent", return_value=_agent()) as create:
            async with TestClient(TestServer(_create_runs_app(adapter))) as client:
                accepted = await client.post("/v1/runs", json=body)
                assert accepted.status == 202
                run_id = (await accepted.json())["run_id"]
                await asyncio.gather(*adapter._active_run_tasks.values())
                await adapter._run_reservation_io(None, "get", body["turn_id"])
                blocker.execute("BEGIN IMMEDIATE")
                replay = await client.post("/v1/runs", json=body)
                assert replay.status == 202
                assert (await replay.json())["run_id"] == run_id
                conflict = await client.post("/v1/runs", json={**body, "input": "different"})
                assert conflict.status == 409
                create.assert_called_once()
    finally:
        blocker.rollback()
        blocker.close()
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_unreadable_reservation_cannot_claim_no_execution():
    adapter = _make_adapter()
    adapter._run_idempotency._conn.execute("PRAGMA journal_mode=DELETE")
    adapter._run_idempotency._conn.execute("PRAGMA busy_timeout=50")
    blocker = sqlite3.connect(adapter._run_idempotency.db_path)
    try:
        blocker.execute("BEGIN EXCLUSIVE")
        with patch.object(adapter, "_create_agent", return_value=_agent()) as create:
            async with TestClient(TestServer(_create_runs_app(adapter))) as client:
                response = await client.post(
                    "/v1/runs", json={"input": "hello", "turn_id": "unknown-under-lock"},
                )
                # An unclassified 500 keeps the proxy's ambiguous-start recovery.
                assert response.status == 500
                create.assert_not_called()
    finally:
        blocker.rollback()
        blocker.close()
        await adapter.disconnect()
