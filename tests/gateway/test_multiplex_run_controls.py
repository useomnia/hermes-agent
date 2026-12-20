"""The same session id can name unrelated work on two served profiles."""

import asyncio
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import GatewayConfig, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from tools import async_delegation, user_input


pytestmark = pytest.mark.asyncio

AUTH = {"Authorization": "Bearer loopback-test"}
RUN = "run_one"
SESSION = "common-session"


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    homes = {name: tmp_path / name for name in ("default", "red", "blue")}
    for home in homes.values():
        home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(homes["default"]))
    monkeypatch.setattr(
        "hermes_cli.profiles.profiles_to_serve",
        lambda multiplex: list(homes.items()),
    )
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", homes.__getitem__)
    server = APIServerAdapter(
        PlatformConfig(enabled=True, extra={"key": "loopback-test"})
    )
    server.gateway_runner = SimpleNamespace(
        config=GatewayConfig(multiplex_profiles=True)
    )
    server._turn_event_logs.create_run(RUN, SESSION, owner_profile="red")
    server._set_run_status(RUN, "running", session_id=SESSION, owner_profile="red")
    server._run_steer_outcomes[RUN] = {"accepted": "steered"}
    return server


@asynccontextmanager
async def client(server):
    app = web.Application(middlewares=[server._make_profile_prefix_middleware()])
    for method, path, handler in server._http_route_table():
        if path.startswith((
            "/v1/runs",
            "/v1/omnio/user-input",
            "/v1/capabilities",
            "/v1/skills",
            "/api/sessions/",
        )):
            for prefix in ("", "/p/{profile}"):
                app.router.add_route(method, prefix + path, handler)
    async with TestClient(TestServer(app)) as cli:
        yield cli


@pytest.mark.parametrize("prefix", ["/p/blue", "", "/p/default"])
@pytest.mark.parametrize(
    ("method", "suffix"),
    [
        ("GET", ""),
        ("GET", "/events"),
        ("GET", "/steers/accepted"),
        ("POST", "/approval"),
        ("POST", "/stop"),
        ("POST", "/steer"),
        ("POST", "/user-input"),
    ],
)
async def test_other_profile_cannot_control_or_inspect_a_run(
    adapter, monkeypatch, prefix, method, suffix
):
    interrupt = Mock(return_value=True)
    monkeypatch.setattr(adapter, "_interrupt_run", interrupt)
    path = f"{prefix}/v1/runs/{RUN}{suffix}"
    async with client(adapter) as cli:
        assert (await cli.request(method, path)).status == 401
        result = await cli.request(method, path, headers=AUTH, json={})
        assert result.status == 404
        assert (await result.json())["error"]["code"] == "run_not_found"
        interrupt.assert_not_called()


async def test_receipt_uses_retained_owner_and_durable_fallback(adapter, monkeypatch):
    async with client(adapter) as cli:
        path = f"/p/red/v1/runs/{RUN}"
        response = await cli.get(path, headers=AUTH)
        assert response.status == 200
        assert (await response.json())["session_id"] == SESSION
        response = await cli.get(path + "/steers/accepted", headers=AUTH)
        assert (await response.json())["outcome"] == "steered"
        adapter._run_statuses.pop(RUN)
        response = await cli.get(f"/p/blue/v1/runs/{RUN}/steers/accepted", headers=AUTH)
        assert response.status == 404

        async def lookup(profile, method, run_id, *args):
            assert profile == "blue"
            assert run_id == "durable-only"
            assert method == "steer_outcome"
            return "queued"

        monkeypatch.setattr(adapter, "_run_reservation_io", lookup)
        response = await cli.get(
            "/p/blue/v1/runs/durable-only/steers/other", headers=AUTH
        )
        assert (await response.json())["outcome"] == "queued"


async def test_unowned_live_status_is_inaccessible_in_multiplex_mode(adapter):
    adapter._set_run_status("unowned", "running", session_id=SESSION)
    async with client(adapter) as cli:
        for prefix in ("", "/p/red"):
            response = await cli.get(prefix + "/v1/runs/unowned", headers=AUTH)
            assert response.status == 404


@pytest.mark.parametrize("surface", [SESSION, RUN])
async def test_legacy_answer_cannot_wake_another_profiles_waiter(adapter, surface):
    adapter._active_run_agents[RUN] = object()
    waiting = threading.Event()
    with adapter._profile_scope("red"):
        token = user_input.register_user_input_session(surface, waiting.set)
        answer = asyncio.create_task(
            asyncio.to_thread(user_input.await_user_input, surface, "q")
        )
    try:
        assert await asyncio.to_thread(waiting.wait, 2)
        async with client(adapter) as cli:
            for prefix, target, resolved in [
                ("/p/blue", SESSION, False),
                ("", RUN, False),
                ("/p/blue", RUN, False),
                ("/p/red", SESSION, True),
            ]:
                response = await cli.post(
                    prefix + "/v1/omnio/user-input",
                    headers={**AUTH, "X-Hermes-Session-Id": target},
                    json={"response": prefix, "toolCallId": "q"},
                )
                assert (await response.json())["resolved"] is resolved
        assert await asyncio.wait_for(answer, 2) == "/p/red"
    finally:
        with adapter._profile_scope("red"):
            user_input.unregister_user_input_session(surface, token)
        await asyncio.wait_for(answer, 2)


async def test_child_listing_and_cancel_use_the_dispatch_profile(adapter, monkeypatch):
    workers = Mock()
    monkeypatch.setattr(async_delegation, "_get_executor", lambda _: workers)
    monkeypatch.setattr(async_delegation, "_records", {})
    monkeypatch.setattr(async_delegation, "_persist_dispatch", Mock())
    monkeypatch.setattr(async_delegation, "_ensure_stale_monitor", Mock())
    monkeypatch.setattr(async_delegation, "_ensure_progress_monitor", Mock())
    interrupt = Mock()
    monkeypatch.setattr("tools.delegate_tool.interrupt_subagent", interrupt)
    args = dict(
        context=None,
        toolsets=None,
        model=None,
        role="worker",
        runner=Mock(),
        session_key=SESSION,
        origin_session_id=SESSION,
    )
    with adapter._profile_scope("red"):
        red = async_delegation.dispatch_async_delegation_batch(
            goals=["red"], subagent_ids=["child"], **args
        )["delegation_id"]
    with adapter._profile_scope("blue"):
        blue = async_delegation.dispatch_async_delegation(goal="blue", **args)[
            "delegation_id"
        ]
    session = f"/api/sessions/{SESSION}"
    async with client(adapter) as cli:
        for prefix, expected in [("/p/blue", [blue]), ("", []), ("/p/red", [red])]:
            response = await cli.get(prefix + session + "/delegations", headers=AUTH)
            records = (await response.json())["data"]
            assert [record["delegation_id"] for record in records] == expected
            assert all("_origin_home" not in record for record in records)
            path = prefix + session + "/subagents/child/cancel"
            response = await cli.post(path, headers=AUTH)
            if prefix == "/p/red":
                assert response.status == 202
                assert (await cli.post(path, headers=AUTH)).status == 202
                interrupt.assert_called_once_with("child")
            else:
                assert response.status == 404
                assert not async_delegation.is_subagent_cancel_requested("child")
                interrupt.assert_not_called()


async def test_profile_handshake_only_attests_to_active_routing(adapter):
    async with client(adapter) as cli:
        for path, profile in [("/p/blue", "blue"), ("/p/red", "red"), ("", "default")]:
            endpoint = path + "/v1/capabilities"
            assert (await cli.get(endpoint)).status == 401
            reply = await cli.get(endpoint, headers=AUTH)
            assert (await reply.json())["features"]["run_profile"] == {
                "apiVersion": 1,
                "name": profile,
            }
        assert (await cli.get("/p/missing/v1/capabilities", headers=AUTH)).status == 404
        adapter.gateway_runner.config.multiplex_profiles = False
        reply = await cli.get("/p/red/v1/capabilities", headers=AUTH)
        assert "run_profile" not in (await reply.json())["features"]


async def test_same_id_question_answers_and_supersession_are_independent(adapter):
    pending = {}
    tokens = {}
    parked = {profile: threading.Event() for profile in ("red", "blue")}
    try:
        for profile in parked:
            with adapter._profile_scope(profile):
                tokens[profile] = user_input.register_user_input_session(
                    SESSION, parked[profile].set
                )
                pending[profile] = asyncio.create_task(
                    asyncio.to_thread(user_input.await_user_input, SESSION, "same-call")
                )
            assert await asyncio.to_thread(parked[profile].wait, 2)
        with adapter._profile_scope("red"):
            cancelled = []
            assert user_input.supersede_user_input(SESSION, cancelled.append)
            assert cancelled == ["same-call"]
            assert await asyncio.wait_for(pending["red"], 2) is None
            user_input.clear_session("unused")
        with adapter._profile_scope("blue"):
            assert user_input.consume_user_input_completion_reason(SESSION) is None
            assert not pending["blue"].done()
            assert user_input.resolve_user_input(
                SESSION, "blue", "same-call", strict=True
            )
            assert await asyncio.wait_for(pending["blue"], 2) == "blue"
        with adapter._profile_scope("red"):
            assert (
                user_input.consume_user_input_completion_reason(SESSION) == "superseded"
            )
            user_input.clear_session(SESSION)
    finally:
        for profile, token in tokens.items():
            with adapter._profile_scope(profile):
                user_input.unregister_user_input_session(SESSION, token)
        await asyncio.wait_for(asyncio.gather(*pending.values()), 2)


async def test_skill_reload_scans_the_request_home_in_its_worker_thread(
    adapter, tmp_path
):
    for name in ("red", "blue", "default"):
        folder = tmp_path / name / "skills" / f"guide-{name}"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: guide-{name}\ndescription: private-{name}\n---\nInstructions.\n",
            encoding="utf-8",
        )
    async with client(adapter) as cli:
        replies = await asyncio.gather(
            *(
                cli.post(f"/p/{name}/v1/skills/reload", headers=AUTH)
                for name in ("red", "blue")
            )
        )
        for name, response in zip(("red", "blue"), replies):
            assert response.status == 200
            diff = await response.json()
            assert [
                item for item in diff["added"] if item["name"].startswith("guide-")
            ] == [{"name": f"guide-{name}", "description": f"private-{name}"}]
