"""Exercise connector approvals over the real MCP HTTP client."""

import asyncio
import json
import queue
import socket
import threading
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.session_context import clear_session_vars, set_session_vars
from tools import mcp_tool, tool_approval

SESSION = "conversation"
SURFACE = "run"
APPROVAL_ID = "d3ff2892-8d0d-4b22-99a1-ba1af8cce221"
ARGS = {"label": "example"}
WRITE_TOOL = mcp_tool.mcp_prefixed_tool_name("connectors", "write")
READ_TOOL = mcp_tool.mcp_prefixed_tool_name("connectors", "read")
MCP_META = "io.modelcontextprotocol/"
V2_PATH = "/api/agents/omnio/connectors-mcp-v2/brand"
ALREADY_STARTED = "This action already started."


def _tool_result(text, *, error=False, outcome=None, scope=None, approval_id=APPROVAL_ID):
    result = {
        "resultType": "complete",
        "content": [{"type": "text", "text": text}],
        "isError": error,
    }
    if outcome is not None:
        result["_meta"] = {"omnia/approval": {
            "approvalId": approval_id, "outcome": outcome, "scope": scope,
        }}
    return result


def _challenge(call_id, scopes=("once", "always"), approval_id=APPROVAL_ID):
    return {
        "resultType": "input_required",
        "inputRequests": {
            "omnia_approval": {
                "method": "elicitation/create",
                "params": {
                    "mode": "form",
                    "message": "Allow the example write?",
                    "requestedSchema": {"type": "object", "properties": {}},
                    "_meta": {
                        "omnia/approval": {
                            "approvalId": approval_id,
                            "toolCallId": call_id,
                            "scopes": list(scopes),
                        }
                    },
                },
            }
        },
        "requestState": approval_id,
    }


@pytest.fixture
def connectors(monkeypatch):
    if not hasattr(mcp_tool.ClientSession, "discover"):
        pytest.skip("server-enforced approval requires the pinned MCP 2.x SDK")
    monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 10)
    server_state = SimpleNamespace(
        calls=[], decisions={}, scopes=("once", "always"), read_arrived=threading.Event(),
        response=None, reply_gate=None, legacy=False, rolled_back=False,
        approval_ids={}, drop_replies={}, pending_reply_gate=None,
        awaiting_pending_reply=threading.Event(), omit_outcome=False, write_available=True,
        executions=[], awaiting_admitted_reply=threading.Event(), hold_reconcile=False,
    )
    admission_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = request["method"]
            params = request.get("params", {})
            if method == "server/discover":
                result = {
                    "supportedVersions": ["2026-07-28"],
                    "capabilities": {"tools": {}},
                    "_meta": {MCP_META + "serverInfo": {"name": "Omnia test", "version": "1"}},
                }
            elif method == "initialize":
                result = {
                    "protocolVersion": params["protocolVersion"],
                    "serverInfo": {"name": "Omnia test", "version": "1"},
                    "capabilities": {"tools": {}},
                }
            elif method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            elif method == "tools/list":
                result = {
                    "resultType": "complete",
                    "cacheScope": "private",
                    "ttlMs": 0,
                    "tools": [
                        {
                            "name": name,
                            "description": f"Example {name} tool",
                            "inputSchema": {"type": "object"},
                            "annotations": {"readOnlyHint": name == "read"},
                        }
                        for name in (("write", "read") if server_state.write_available else ("read",))
                    ],
                }
            elif method == "tools/call":
                server_state.calls.append((self.path, params))
                if server_state.rolled_back:
                    self.send_error(404)
                    return
                if server_state.legacy or params["name"] == "read":
                    result = _tool_result("ran", outcome="not_required", approval_id=None)
                elif server_state.response is not None:
                    result = server_state.response
                else:
                    call_id = params["_meta"]["omnia/toolCallId"]
                    approval_id = server_state.approval_ids.setdefault(
                        call_id, APPROVAL_ID if not server_state.approval_ids else f"approval-{call_id}",
                    )
                    if server_state.pending_reply_gate is not None and (
                        "inputResponses" in params
                        or (server_state.hold_reconcile and "requestState" in params)
                    ):
                        server_state.awaiting_pending_reply.set()
                        server_state.pending_reply_gate.wait(timeout=5)
                    # The relay and advisory inputResponses never record a decision.
                    decision = server_state.decisions.get(call_id)
                    if decision is None or "requestState" not in params:
                        result = _challenge(call_id, server_state.scopes, approval_id)
                    elif decision in {"superseded", "stopped"}:
                        result = _tool_result(
                            "The user moved on.", error=True, outcome=decision, approval_id=approval_id,
                        )
                    elif decision == "not_required":
                        result = _tool_result("ran", outcome=decision, approval_id=approval_id)
                    elif decision == "deny":
                        result = _tool_result(
                            "The user denied this action.", error=True,
                            outcome="denied", approval_id=approval_id,
                        )
                    elif not server_state.write_available:
                        result = _tool_result(
                            "The connector is unavailable.", error=True, outcome="allowed",
                            scope=decision, approval_id=approval_id,
                        )
                    else:
                        with admission_lock:
                            already_started = call_id in server_state.executions
                            if not already_started:
                                server_state.executions.append(call_id)
                        if not already_started and server_state.reply_gate is not None:
                            server_state.awaiting_admitted_reply.set()
                            server_state.reply_gate.wait(timeout=8)
                        result = _tool_result(
                            ALREADY_STARTED if already_started else "ran",
                            error=already_started,
                            outcome=None if server_state.omit_outcome else "allowed",
                            scope=decision, approval_id=approval_id,
                        )
                leg = "initial" if "requestState" not in params else "retry"
                if server_state.drop_replies.get(leg, 0):
                    server_state.drop_replies[leg] -= 1
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
            else:
                raise AssertionError(f"Unexpected MCP method {method}")
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            if method == "tools/call" and params["name"] == "read":
                server_state.read_arrived.set()

        def log_message(self, *_args):
            pass

    decisions = queue.Queue()
    notify_token = tool_approval.register_tool_approval_notify(
        SURFACE, decisions.put, grant_session_key=SESSION,
    )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http_server:
        thread = threading.Thread(target=lambda: http_server.serve_forever(poll_interval=0.05), daemon=True)
        thread.start()

        def start(*, timeout=2, legacy=False, write_available=True):
            server_state.legacy = legacy
            server_state.write_available = write_available
            path = "/api/agents/omnio/connectors-mcp/brand" if legacy else V2_PATH
            config = {
                "url": f"http://127.0.0.1:{http_server.server_port}{path}",
                "skip_preflight": True,
                "timeout": timeout,
                "supports_parallel_tool_calls": True,
                "supports_parallel_read_tool_calls": True,
                "sampling": {"enabled": False},
                "elicitation": {"enabled": False},
                "tools": {"prompts": False, "resources": False},
            }
            if not legacy:
                config.update(approvals="server", protocol="stateless")
            expected = {WRITE_TOOL, READ_TOOL} if write_available else {READ_TOOL}
            assert set(mcp_tool.register_mcp_servers({"connectors": config})) == expected

        try:
            yield server_state, start, decisions
        finally:
            tool_approval.unregister_tool_approval_notify(SURFACE, notify_token)
            tool_approval.clear_session(SESSION)
            mcp_tool.shutdown_mcp_servers()
            http_server.shutdown()
            thread.join(timeout=3)


@contextmanager
def _approval_context():
    session = tool_approval.set_current_tool_approval_session_key(SESSION)
    surface = tool_approval.set_current_tool_approval_surface_key(SURFACE)
    origin = set_session_vars(origin_turn_id="turn", origin_conversation_id=SESSION)
    try:
        yield
    finally:
        clear_session_vars(origin)
        tool_approval.reset_current_tool_approval_surface_key(surface)
        tool_approval.reset_current_tool_approval_session_key(session)


def _invoke(tool=WRITE_TOOL, call_id="write-call"):
    from model_tools import handle_function_call

    with _approval_context():
        return json.loads(handle_function_call(tool, ARGS, tool_call_id=call_id))


def _reply(scope, call_id="write-call"):
    return tool_approval.resolve_tool_approval(
        SESSION, WRITE_TOOL, scope, call_id, surface_key=SURFACE,
    )


def _record_and_reply(state, scope, call_id="write-call"):
    state.decisions[call_id] = scope
    return _reply(scope, call_id)


@pytest.mark.parametrize(
    ("scope", "action", "expected"),
    [
        ("once", "accept", {"result": "ran"}),
        ("always", "accept", {"result": "ran"}),
        ("deny", "decline", {"error": "The user denied this action."}),
    ],
)
def test_approval_round_retries_the_same_call(connectors, scope, action, expected):
    state, start, events = connectors
    start()
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        approval = events.get(timeout=3)["interaction"]["approval"]
        assert approval == {
            "tool": WRITE_TOOL,
            "tool_call_id": "write-call",
            "surface_id": SURFACE,
            "option_scopes": ["once", "always", "deny"],
            "skip_scope": True,
            "approval_id": APPROVAL_ID,
        }
        assert len(state.calls) == 1
        assert not _reply("session")
        assert not tool_approval.resolve_tool_approval(SESSION, WRITE_TOOL, scope, "write-call")
        assert _record_and_reply(state, scope)
        assert call.result(timeout=3) == expected

    (first_path, first), (retry_path, retry) = state.calls
    assert first_path == retry_path == V2_PATH
    assert first["arguments"] == retry["arguments"] == ARGS
    assert first["name"] == retry["name"] == "write"
    assert first["_meta"] == retry["_meta"]
    assert first["_meta"]["omnia/toolCallId"] == "write-call"
    assert first["_meta"]["omnia/originTurnId"] == "turn"
    assert first["_meta"]["omnia/originConversationId"] == SESSION
    assert first["_meta"][MCP_META + "clientCapabilities"]["elicitation"] == {"form": {}}
    assert retry["inputResponses"] == {"omnia_approval": {"action": action}}
    assert retry["requestState"] == APPROVAL_ID
    assert events.get(timeout=1)["interaction"]["answered"] == scope
    assert events.empty()


def _await_parked():
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if tool_approval._wait_registry.pending_count(SURFACE):
            return
        threading.Event().wait(0.01)
    pytest.fail("The same approval did not park again")


def test_pending_after_advisory_answer_reuses_one_card(connectors):
    state, start, events = connectors
    start()
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        assert events.get(timeout=3)["interaction"]["approval"]["approval_id"] == APPROVAL_ID
        assert _reply("once")
        _await_parked()
        # An advisory accept without a stored decision prompts no new RPC.
        assert len(state.calls) == 2
        assert not call.done()
        assert events.empty()
        assert _record_and_reply(state, "once")
        assert call.result(timeout=3) == {"result": "ran"}

    for _, retry in state.calls[1:]:
        assert retry["inputResponses"] == {"omnia_approval": {"action": "accept"}}
        assert retry["requestState"] == APPROVAL_ID
        assert retry["_meta"]["omnia/toolCallId"] == "write-call"
    assert events.get(timeout=1)["interaction"]["answered"] == "once"
    assert events.empty()


@pytest.mark.parametrize("decision", ["once", "deny"])
@pytest.mark.parametrize("drop_reconcile", [False, True])
def test_one_reconcile_recovers_a_recorded_decision_when_relay_is_lost(
    connectors, monkeypatch, decision, drop_reconcile,
):
    state, start, events = connectors
    if drop_reconcile:
        state.drop_replies["retry"] = 1
    start()
    monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 1)
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        events.get(timeout=3)
        state.decisions["write-call"] = decision
        if decision == "deny":
            expected = {"error": "The user denied this action."}
        elif drop_reconcile:
            expected = {"error": ALREADY_STARTED}
        else:
            expected = {"result": "ran"}
        assert call.result(timeout=3) == expected
    _, first = state.calls[0]
    assert [params for _, params in state.calls[1:]] == [
        {**first, "requestState": APPROVAL_ID},
    ] * (2 if drop_reconcile else 1)
    assert events.get(timeout=1)["interaction"] == {"timed_out": False, "answered": decision}
    assert events.empty()
    assert state.executions == (["write-call"] if decision == "once" else [])


@pytest.mark.parametrize("scopes", [(), ("once",), ("always",), ("always", "once")])
def test_card_offers_only_scopes_supported_by_omnia(connectors, scopes):
    state, start, events = connectors
    state.scopes = scopes
    start()
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        card = events.get(timeout=3)["interaction"]
        assert card["approval"]["option_scopes"] == [*scopes, "deny"]
        assert len(card["options"]) == len(scopes) + 1
        for omitted in {"once", "always"} - set(scopes):
            assert not _reply(omitted)
        assert _record_and_reply(state, "deny")
        assert call.result(timeout=3) == {"error": "The user denied this action."}


def test_parallel_reads_complete_while_the_write_waits(connectors):
    state, start, events = connectors
    start()
    assert mcp_tool.is_mcp_tool_parallel_read_safe(READ_TOOL)
    with ThreadPoolExecutor(max_workers=3) as workers:
        write = workers.submit(_invoke)
        events.get(timeout=3)
        try:
            reads = [
                workers.submit(_invoke, READ_TOOL, f"read-{index}")
                for index in range(2)
            ]
            assert [read.result(timeout=3) for read in reads] == [{"result": "ran"}] * 2
            assert [params["name"] for _, params in state.calls] == ["write", "read", "read"]
            assert not write.done()
        finally:
            _record_and_reply(state, "once")
        assert write.result(timeout=3) == {"result": "ran"}


def test_approval_outlives_rpc_timeout(connectors):
    state, start, events = connectors
    start(timeout=2)
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        events.get(timeout=3)
        try:
            with pytest.raises(TimeoutError):
                call.result(timeout=2.1)
        finally:
            _record_and_reply(state, "once")
        assert call.result(timeout=3) == {"result": "ran"}


def test_expired_approval_keeps_the_call_open(connectors, monkeypatch):
    state, start, events = connectors
    start()
    monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 0)
    assert _invoke()["status"] == "approval_no_response"
    assert events.get(timeout=1)["status"] == "running"
    assert events.get(timeout=1)["interaction"] == {"timed_out": True}
    (_, first), (_, reconcile) = state.calls
    assert reconcile == {**first, "requestState": APPROVAL_ID}
    assert not _reply("once")


@pytest.mark.parametrize(
    ("trigger", "recorded", "expected", "completion"),
    [
        ("steer", "once", {"result": "ran"}, {"timed_out": False, "answered": "once"}),
        ("steer", "superseded", {"error": "The user moved on."}, {"disposition": "supersede"}),
        ("steer", "stopped", {"error": "The user moved on."}, {"disposition": "supersede"}),
        ("steer", None, None, {"disposition": "supersede"}),
        ("skip", "superseded", {"error": "The user moved on."}, {"disposition": "supersede"}),
        ("surface_closed", "once", {"result": "ran"}, {"timed_out": False, "answered": "once"}),
    ],
)
def test_local_supersession_reconciles_once_with_omnia(
    connectors, batch_agent, trigger, recorded, expected, completion,
):
    state, start, events = connectors
    start()
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._active_run_agents[SURFACE] = batch_agent
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        events.get(timeout=3)
        # Omnia's decision and the sandbox's steer can arrive independently.
        if recorded is not None:
            state.decisions["write-call"] = recorded
        if trigger == "steer":
            assert batch_agent.steer("Keep the completed result")
            assert adapter._supersede_steered_question(SURFACE, batch_agent)
        elif trigger == "skip":
            assert _reply("skip")
        else:
            tool_approval.clear_session(SESSION)
        result = call.result(timeout=3)
    if expected is None:
        assert result["status"] == "approval_skipped"
    else:
        assert result == expected

    (_, first), (_, reconcile) = state.calls
    assert reconcile == {**first, "requestState": APPROVAL_ID}
    assert events.get(timeout=1)["interaction"] == completion
    assert events.empty()


def test_stop_does_not_reconcile_even_with_a_recorded_allow(connectors):
    state, start, events = connectors
    start()
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._active_run_agents[SURFACE] = SimpleNamespace(interrupt=lambda _message: None)
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        events.get(timeout=3)
        state.decisions["write-call"] = "once"
        assert adapter._interrupt_run(SURFACE, "Stop requested via API")
        assert not _reply("once")
        assert call.result(timeout=3)["status"] == "approval_skipped"
    assert len(state.calls) == 1
    assert events.get(timeout=1)["interaction"] == {
        "disposition": "supersede",
    }


def test_legacy_mount_keeps_local_gate_and_scope(connectors):
    state, start, events = connectors
    start(legacy=True)
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        approval = events.get(timeout=3)["interaction"]["approval"]
        assert "approval_id" not in approval
        assert approval["option_scopes"] == ["once", "session", "always", "deny"]
        assert not state.calls
        assert _reply("session")
        assert call.result(timeout=3) == {"result": "ran"}
    assert _invoke(call_id="granted-call") == {"result": "ran"}
    assert len(state.calls) == 2
    assert all("omnia/toolCallId" not in params["_meta"] for _, params in state.calls)


def test_rolled_back_server_stays_on_configured_path(connectors):
    state, start, events = connectors
    start()
    state.rolled_back = True
    assert "Not Found" in _invoke()["error"]
    assert [path for path, _ in state.calls] == [V2_PATH]
    assert events.empty()


def test_wrong_challenge_identity_does_not_open_a_card(connectors):
    state, start, events = connectors
    start()
    state.response = _challenge("different-call")
    assert _invoke() == {"error": "MCP tool returned a mismatched approval request"}
    assert len(state.calls) == 1
    assert events.empty()



def test_missing_surface_fails_without_retry(connectors):
    state, start, events = connectors
    start()
    from tools.approval import reset_current_observability_context, set_current_observability_context

    surface = tool_approval.set_current_tool_approval_surface_key("headless")
    call = set_current_observability_context(tool_call_id="headless-write")
    try:
        handler = mcp_tool._make_tool_handler("connectors", "write", 2)
        assert json.loads(handler(ARGS))["status"] == "approval_error"
    finally:
        reset_current_observability_context(call)
        tool_approval.reset_current_tool_approval_surface_key(surface)
    assert len(state.calls) == 1
    assert events.empty()


def test_other_embedded_input_does_not_open_the_connector_card(connectors):
    state, start, events = connectors
    start()
    state.response = _challenge("write-call")
    requests = state.response["inputRequests"]
    requests["other"] = requests.pop("omnia_approval")

    assert _invoke() == {"error": "MCP tool returned an unsupported approval request"}
    assert len(state.calls) == 1
    assert events.empty()


@pytest.fixture
def batch_agent(monkeypatch):
    import run_agent

    monkeypatch.setattr(
        "agent.model_metadata.fetch_model_metadata", lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(run_agent, "check_toolset_requirements", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(run_agent, "OpenAI", MagicMock())
    monkeypatch.setattr(run_agent, "get_tool_definitions", lambda *_args, **_kwargs: [])
    return run_agent.AIAgent(
        api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )


def _invoke_batch(agent, calls, messages=None):
    tool_calls = [
        SimpleNamespace(
            id=call_id, type="function",
            function=SimpleNamespace(name=tool, arguments=json.dumps(ARGS)),
        )
        for tool, call_id in calls
    ]
    if messages is None:
        messages = []
    with _approval_context():
        agent._execute_tool_calls(SimpleNamespace(tool_calls=tool_calls), messages, "task")
    results = {}
    for message in messages:
        if message["role"] != "tool":
            continue
        content = message["content"]
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            pass
        results[message["tool_call_id"]] = content
    return results


@pytest.fixture
def approval_output_proxy(monkeypatch):
    from aiohttp import web

    state = SimpleNamespace(attempts=[], committed={}, after_commit=None, failures=0)

    async def persist(request):
        assert request.headers["X-Omnio-Service-Token"] == "test-checkpoint-token"
        payload = await request.json()
        state.attempts.append(payload)
        key = payload["approval_id"]
        item = payload["item"]
        assert item["id"] == f"fco_{key}"
        assert item["type"] == "function_call_output"
        assert item["status"] == "completed"
        assert len(item["output"]) == 1
        assert item["output"][0]["type"] == "input_text"
        if state.committed.setdefault(key, item) != item:
            return web.json_response({"persisted": False}, status=409)
        if state.after_commit is not None:
            await state.after_commit(payload)
        if state.failures:
            state.failures -= 1
            return web.json_response({"persisted": False}, status=503)
        return web.json_response({"persisted": True})

    def register(app):
        app.router.add_post("/internal/connector-approval-output", persist)

    def bind(client):
        monkeypatch.setenv("OMNIO_INTERNAL_TOKEN", "test-checkpoint-token")
        monkeypatch.setenv(
            "OMNIO_CONNECTOR_APPROVAL_OUTPUT_HOOK",
            str(client.make_url("/internal/connector-approval-output")),
        )

    state.register = register
    state.bind = bind
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "executor", "expected"),
    [
        ("denied", "sequential", "The user denied this action."),
        ("superseded", "concurrent", "The user moved on."),
        ("stopped", "sequential", "The user moved on."),
        ("ack-failure", "sequential", "The user denied this action."),
        ("already-decided", "sequential", "The user denied this action."),
        ("wrong-approval", "sequential", "The user denied this action."),
    ],
)
async def test_live_approval_projects_the_exact_terminal_result_after_commit(
    connectors, batch_agent, approval_output_proxy, monkeypatch, tmp_path, outcome, executor, expected,
):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from gateway.run_idempotency import RunIdempotencyStore
    from hermes_state import SessionDB

    from tools.tool_search import ToolSearchConfig

    monkeypatch.setattr("tools.tool_search.load_config", lambda: ToolSearchConfig.from_raw(False))
    state, start, _ = connectors
    start()
    call_id = "live-write"
    authoritative = outcome != "wrong-approval"
    ack_failure = outcome == "ack-failure"
    if outcome == "already-decided":
        state.response = _tool_result(expected, error=True, outcome="denied")
    if ack_failure:
        approval_output_proxy.failures = 2
    db = SessionDB(tmp_path / "live-session.db")
    batch_agent.session_id = SESSION
    batch_agent._session_db = db
    batch_agent._session_db_created = True
    batch_agent.save_trajectories = False
    batch_agent.tools = [{
        "type": "function",
        "function": {"name": WRITE_TOOL, "parameters": {"type": "object"}},
    }]
    batch_agent.valid_tool_names = {WRITE_TOOL}
    if executor == "concurrent":
        batch_agent._execute_tool_calls = batch_agent._execute_tool_calls_concurrent
    db.create_session(SESSION, "api_server")

    before_ack = asyncio.Event()
    release_ack = asyncio.Event()

    async def hold_ack(payload):
        saved = [message for message in db.get_messages(SESSION) if message["role"] == "tool"]
        assert [message["tool_call_id"] for message in saved] == [call_id]
        assert saved[0]["content"] == payload["item"]["output"][0]["text"]
        before_ack.set()
        await release_ack.wait()

    approval_output_proxy.after_commit = hold_ack
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "test-key"}))
    adapter._session_db = db
    adapter._run_idempotency.close()
    adapter._run_idempotency = RunIdempotencyStore(tmp_path / "live-runs.db")

    def build_agent(**kwargs):
        for callback in ("tool_progress_callback", "tool_start_callback", "tool_complete_callback"):
            setattr(batch_agent, callback, kwargs[callback])
        return batch_agent

    monkeypatch.setattr(adapter, "_create_agent", build_agent)
    provider = batch_agent.client.chat.completions.create
    tool_call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=WRITE_TOOL, arguments=json.dumps(ARGS)),
    )
    provider.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=None, tool_calls=[tool_call]), finish_reason="tool_calls",
        )], model=batch_agent.model, usage=None),
        SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="Done", tool_calls=None), finish_reason="stop",
        )], model=batch_agent.model, usage=None),
    ]
    app = web.Application()
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_post("/v1/omnio/tool-approval", adapter._handle_omnio_tool_approval)
    app.router.add_get("/v1/runs/{run_id}/events", adapter._handle_run_events)
    approval_output_proxy.register(app)
    auth = {"Authorization": "Bearer test-key", "X-Hermes-Session-Id": SESSION}
    expected_json = {"error": expected}
    run_task = None
    try:
        async with TestClient(TestServer(app)) as client:
            approval_output_proxy.bind(client)
            response = await client.post("/v1/runs", headers=auth, json={
                "input": "Write it", "session_id": SESSION, "conversation_id": SESSION, "turn_id": "live-turn",
            })
            assert response.status == 202, await response.text()
            run_id = (await response.json())["run_id"]
            run_task = adapter._active_run_tasks[run_id]
            log = adapter._turn_event_logs.get_log(run_id)

            async def wait_for_card():
                while not log.terminal:
                    after = log.sequence_number_high_water
                    if any(b'"response.omnio.interaction"' in event.frame for event in log.events):
                        return
                    await log.wait_for_change(after, timeout=6)
                pytest.fail("the live run finished without an approval card")

            if outcome != "already-decided":
                await asyncio.wait_for(wait_for_card(), timeout=6)
                if authoritative:
                    state.decisions[call_id] = "deny" if outcome in {"denied", "ack-failure"} else outcome
                else:
                    state.response = _tool_result(expected, error=True, outcome="denied", approval_id="other")
                reply = await client.post("/v1/omnio/tool-approval", headers=auth, json={
                    "tool": WRITE_TOOL, "scope": "once", "toolCallId": call_id, "surfaceId": run_id,
                })
                assert (await reply.json())["recorded"]
            if authoritative:
                await asyncio.wait_for(before_ack.wait(), timeout=4)
                assert all(b'"function_call_output"' not in event.frame for event in log.events)
                assert provider.call_count == 1
                release_ack.set()
            stream = await client.get(f"/v1/runs/{run_id}/events", headers=auth)
            events = await asyncio.wait_for(stream.text(), timeout=5)

        if ack_failure:
            assert ": run.failed" in events
            assert provider.call_count == 1
            first, second = approval_output_proxy.attempts
            assert first == second
            assert '"function_call_output"' not in events
            return
        assert ": run.completed" in events
        frames = [
            json.loads(line.removeprefix("data: "))
            for line in events.splitlines()
            if line.startswith("data: {")
        ]
        outputs = [
            frame for frame in frames
            if frame.get("item", {}).get("type") == "function_call_output"
        ]
        saved = [message for message in db.get_messages(SESSION) if message["role"] == "tool"]
        model_results = [
            message for message in provider.call_args.kwargs["messages"] if message["role"] == "tool"
        ]
        assert [message["tool_call_id"] for message in saved] == [call_id]
        assert [message["tool_call_id"] for message in model_results] == [call_id]
        assert expected in model_results[0]["content"]
        assert provider.call_count == 2
        assert state.executions == []
        if authoritative:
            assert json.loads(saved[0]["content"]) == expected_json
            assert json.loads(model_results[0]["content"]) == expected_json
            assert [frame["type"] for frame in outputs] == [
                "response.output_item.added", "response.output_item.done",
            ]
            for frame in outputs:
                item = frame["item"]
                assert item["call_id"] == call_id
                assert item["status"] == "completed"
                assert item["output"] == [{"type": "input_text", "text": saved[0]["content"]}]
        else:
            assert outputs == []
            assert approval_output_proxy.attempts == []
    finally:
        release_ack.set()
        if run_task is not None and not run_task.done():
            batch_agent.interrupt("test cleanup")
            await asyncio.wait_for(run_task, timeout=8)
        adapter._run_idempotency.close()
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "recorded", "mount", "checkpoint", "expected"),
    [
        ("once", "once", "direct", None, "ran"),
        ("once", "once", "direct", "allow-result", "ran"),
        ("once", "once", "direct", "local-commit", "ran"),
        ("always", "always", "bridge", "staged", "ran"),
        ("deny", "deny", "direct", "staged", "The user denied this action."),
        ("deny", "deny", "missing", None, "The user denied this action."),
        ("deny", "deny", "missing", "result", "The user denied this action."),
        ("moved_on", "superseded", "missing", "staged", "The user moved on."),
        ("once", "once", "missing", None, "The connector is unavailable."),
        ("once", "superseded", "missing", None, "The user moved on."),
        ("once", "superseded", "direct", None, "The user moved on."),
        ("once", "stopped", "direct", None, "The user moved on."),
        ("once", None, "direct", None, "MCP server has no final result for the saved approval."),
        ("once", None, "old-server", None, "MCP server did not confirm the saved approval."),
        ("once", None, "legacy", None, "Could not reach Omnia's connector approval route."),
    ],
)
async def test_late_approval_continuation_uses_the_saved_round(
    connectors, batch_agent, approval_output_proxy, monkeypatch, tmp_path, scope, recorded, mount, checkpoint, expected,
):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    import model_tools
    from gateway.platforms.api_server import _parse_continuation
    from gateway.run_idempotency import RunIdempotencyStore
    from hermes_state import SessionDB

    state, start, _ = connectors
    start(legacy=mount == "legacy", write_available=mount != "missing")
    if mount == "missing":
        assert not mcp_tool.mcp_tool_uses_server_approvals(WRITE_TOOL)
    if mount == "old-server":
        state.response = _tool_result("unconfirmed")
    call_id = "write-call"
    state.approval_ids[call_id] = APPROVAL_ID
    state.decisions[call_id] = recorded
    terminal = scope in {"deny", "moved_on"}
    saved_allow = checkpoint in {"allow-result", "local-commit"}
    dispatches_mcp = mount != "legacy" and not terminal and not saved_allow
    allowed = dispatches_mcp and mount != "missing" and recorded in {"once", "always"}
    expects_checkpoint = terminal or saved_allow or (
        dispatches_mcp and recorded in {"once", "always", "superseded", "stopped"}
    )
    if allowed:
        state.reply_gate = threading.Event()
    assistant_tool = "tool_call" if mount == "bridge" else WRITE_TOOL
    # The stored model call can have a different outward-facing shape. The
    # durable round from Omnia carries the arguments that reached the server.
    assistant_args = {"label": "before middleware"}
    if mount == "bridge":
        assistant_args = {"name": WRITE_TOOL, "arguments": assistant_args}
        monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **_: [{
            "type": "function", "function": {"name": WRITE_TOOL},
        }])
    assistant_call = {
        "id": call_id, "type": "function",
        "function": {"name": assistant_tool, "arguments": json.dumps(assistant_args)},
    }

    db = SessionDB(tmp_path / "replacement-session.db")
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "test-key"}))
    adapter._session_db = db
    adapter._run_idempotency.close()
    adapter._run_idempotency = RunIdempotencyStore(tmp_path / "replacement-runs.db")
    db.create_session(SESSION, "api_server")
    db.append_message(SESSION, "user", "Write it")
    db.append_message(SESSION, "assistant", "", tool_calls=[assistant_call])
    batch_agent.session_id = SESSION
    batch_agent._session_db = db
    batch_agent._session_db_created = True
    batch_agent.save_trajectories = False
    model_response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content="Continued", tool_calls=None), finish_reason="stop",
        )],
        model=batch_agent.model, usage=None,
    )
    def exact_saved_result():
        rows = [message for message in db.get_messages(SESSION) if message["role"] == "tool"]
        assert len(rows) == 1
        assert rows[0]["tool_call_id"] == call_id
        assert expected in rows[0]["content"]
        return rows[0]["content"]

    def complete_model(**_kwargs):
        exact_saved_result()
        return model_response

    def build_agent(**kwargs):
        if terminal:
            assert json.loads(exact_saved_result()) == {"error": expected}
        batch_agent.tool_progress_callback = kwargs["tool_progress_callback"]
        return batch_agent

    provider = batch_agent.client.chat.completions.create
    provider.side_effect = complete_model
    create_agent = MagicMock(side_effect=build_agent)
    monkeypatch.setattr(adapter, "_create_agent", create_agent)
    app = web.Application()
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_get("/v1/runs/{run_id}/events", adapter._handle_run_events)
    approval_output_proxy.register(app)
    auth = {"Authorization": "Bearer test-key"}
    body = {
        "input": None, "session_id": SESSION, "conversation_id": SESSION, "turn_id": "continuation-turn",
        "continuation": {"close": {
            "kind": "approval", "tool_call_id": call_id, "scope": scope,
            "tool": WRITE_TOOL, "arguments": ARGS, "requestState": APPROVAL_ID,
        }},
    }
    if checkpoint == "staged" or saved_allow:
        # When only the staged round survives the halt, a terminal decision can
        # settle it on the replacement without making an MCP request.
        staged = _parse_continuation(body["continuation"])
        staged["content"] = None
        if scope == "moved_on":
            staged["scope"] = "once"
        status, _ = db.close_continuation_tail(
            SESSION,
            staged,
            interrupted_content="interrupted",
            is_interaction_tool=lambda name: name == "request_user_input",
            continuation_id="halted-turn",
        )
        assert status == "ok"
    if saved_allow:
        db.append_message(
            SESSION, "tool", json.dumps({"result": expected}),
            tool_call_id=call_id, tool_name=assistant_tool,
            display_metadata={"_omnio_approval_id": APPROVAL_ID},
        )
    if checkpoint == "allow-result":
        approval_output_proxy.committed[APPROVAL_ID] = {
            "id": f"fco_{APPROVAL_ID}",
            "type": "function_call_output",
            "status": "completed",
            "call_id": call_id,
            "output": [{"type": "input_text", "text": json.dumps({"result": expected})}],
        }
        monkeypatch.setattr("gateway.omnio_approval_output._APPROVAL_OUTPUT_TIMEOUT_SECONDS", 1.0)
        second_attempt = asyncio.Event()

        async def lose_first_ack(_payload):
            if len(approval_output_proxy.attempts) == 1:
                await second_attempt.wait()
            else:
                second_attempt.set()

        approval_output_proxy.after_commit = lose_first_ack
    elif checkpoint == "result":
        db.append_message(
            SESSION, "tool", json.dumps({"error": expected}),
            tool_call_id=call_id, tool_name=assistant_tool,
        )
    try:
        async with TestClient(TestServer(app)) as client:
            approval_output_proxy.bind(client)
            response = await client.post("/v1/runs", headers=auth, json=body)
            assert response.status == 202, await response.text()
            run_id = (await response.json())["run_id"]
            if allowed:
                try:
                    assert await asyncio.to_thread(state.awaiting_admitted_reply.wait, 4)
                    replay = await client.post("/v1/runs", headers=auth, json=body)
                    assert replay.status == 202, await replay.text()
                    assert (await replay.json())["run_id"] == run_id
                finally:
                    state.reply_gate.set()
            stream = await client.get(f"/v1/runs/{run_id}/events", headers=auth)
            events = await asyncio.wait_for(stream.text(), timeout=5)
            assert ": run.completed" in events
            frames = [
                json.loads(line.removeprefix("data: "))
                for line in events.splitlines()
                if line.startswith("data: {")
            ]
            event_types = {frame["type"] for frame in frames}
            assert "response.omnio.interaction" not in event_types
            assert "response.omnio.pending_call" not in event_types
            assert "response.omnio.interaction_completed" not in event_types
            outputs = [
                frame for frame in frames
                if frame.get("item", {}).get("type") == "function_call_output"
            ]
            if expects_checkpoint:
                assert [frame["type"] for frame in outputs] == [
                    "response.output_item.added", "response.output_item.done",
                ]
                for frame in outputs:
                    item = frame["item"]
                    assert item["call_id"] == call_id
                    assert item["status"] == "completed"
                    [part] = item["output"]
                    assert part == {"type": "input_text", "text": exact_saved_result()}
                replay = await client.post("/v1/runs", headers=auth, json=body)
                assert replay.status == 202, await replay.text()
                assert (await replay.json())["run_id"] == run_id
            else:
                assert outputs == []

        create_agent.assert_called_once()
        provider.assert_called_once()
        model_history = provider.call_args.kwargs["messages"]
        model_results = [message for message in model_history if message["role"] == "tool"]
        assert len(model_results) == 1
        assert "display_metadata" not in model_results[0]
        assert model_results[0]["tool_call_id"] == call_id
        assert expected in model_results[0]["content"]
        exact_saved_result()
        if checkpoint == "allow-result":
            first, second = approval_output_proxy.attempts
            assert first == second
        assert state.executions == ([call_id] if allowed else [])
        if not dispatches_mcp:
            assert state.calls == []
            return
        [(path, request)] = state.calls
        assert path == V2_PATH
        assert request["name"] == "write"
        assert request["arguments"] == ARGS
        assert request["requestState"] == APPROVAL_ID
        assert "inputResponses" not in request
        assert request["_meta"]["omnia/toolCallId"] == call_id
        assert request["_meta"]["omnia/originTurnId"] == "continuation-turn"
        assert request["_meta"]["omnia/originConversationId"] == SESSION
    finally:
        adapter._run_idempotency.close()
        db.close()


def test_batch_executor_excludes_approval_time_from_its_deadline(
    connectors, batch_agent, monkeypatch,
):
    state, start, events = connectors
    start()
    monkeypatch.setenv("HERMES_CONCURRENT_TOOL_TIMEOUT_S", "2")
    calls = [(WRITE_TOOL, "write-call"), (READ_TOOL, "read-call")]
    with ThreadPoolExecutor(max_workers=1) as workers:
        batch = workers.submit(_invoke_batch, batch_agent, calls)
        events.get(timeout=3)
        try:
            with pytest.raises(TimeoutError):
                batch.result(timeout=2.1)
        finally:
            _record_and_reply(state, "once")
        assert batch.result(timeout=4) == {
            "write-call": {"result": "ran"}, "read-call": {"result": "ran"},
        }


def test_batch_executor_resumes_its_deadline_during_the_reply_rpc(
    connectors, batch_agent, monkeypatch,
):
    state, start, events = connectors
    state.reply_gate = threading.Event()
    start(timeout=12)
    monkeypatch.setenv("HERMES_CONCURRENT_TOOL_TIMEOUT_S", "2")
    calls = [(WRITE_TOOL, "write-call"), (READ_TOOL, "read-call")]
    messages = []
    with ThreadPoolExecutor(max_workers=1) as workers:
        batch = workers.submit(_invoke_batch, batch_agent, calls, messages)
        try:
            events.get(timeout=3)
            with pytest.raises(TimeoutError):
                batch.result(timeout=2.1)
            assert _record_and_reply(state, "once")
            assert state.awaiting_admitted_reply.wait(timeout=2)
            result = batch.result(timeout=3.5)
            assert events.get(timeout=1)["interaction"] == {"answered": "deny", "timed_out": False}
            assert events.empty()
        finally:
            state.reply_gate.set()

    assert result["read-call"] == {"result": "ran"}
    write_result = str(result["write-call"]).lower()
    assert '"status": "timeout"' in write_result
    assert "timed out" in write_result and "outcome is unknown" in write_result
    write_message = next(msg for msg in messages if msg.get("tool_call_id") == "write-call")
    assert write_message["effect_disposition"] == "unknown"
    assert state.executions == ["write-call"]
    assert sum(params["name"] == "write" for _, params in state.calls) == 2


def test_batch_executor_preserves_write_order_and_a_slot_for_reads(
    connectors, batch_agent, monkeypatch,
):
    state, start, events = connectors
    start()
    monkeypatch.setattr("agent.tool_executor._MAX_TOOL_WORKERS", 3)
    writes = [(WRITE_TOOL, f"write-{i}") for i in range(3)]
    calls = [*writes, (READ_TOOL, "read-call")]
    with ThreadPoolExecutor(max_workers=1) as workers:
        batch = workers.submit(_invoke_batch, batch_agent, calls)
        try:
            first = events.get(timeout=3)
            assert first["toolCallId"] == "write-0"
            assert state.read_arrived.wait(timeout=2), "parked writes starved the read"
            for _, call_id in writes:
                assert first["toolCallId"] == call_id
                assert _record_and_reply(state, "once", call_id)
                assert events.get(timeout=3)["completed"]
                if call_id != writes[-1][1]:
                    first = events.get(timeout=3)
            assert batch.result(timeout=4) == {call_id: {"result": "ran"} for _, call_id in calls}
        finally:
            if not batch.done():
                batch_agent.interrupt("test cleanup")
                tool_approval.supersede_server_tool_approvals(SURFACE)
    write_ids = [
        params["_meta"]["omnia/toolCallId"] for _, params in state.calls
        if params["name"] == "write"
    ]
    assert write_ids == ["write-0", "write-0", "write-1", "write-1", "write-2", "write-2"]



@pytest.mark.parametrize("scopes", [None, ["session"], ["once", "once"]])
def test_invalid_scope_declaration_cannot_open_an_approval(connectors, scopes):
    state, start, events = connectors
    start()
    state.response = _challenge("write-call")
    metadata = state.response["inputRequests"]["omnia_approval"]["params"]["_meta"]
    metadata["omnia/approval"]["scopes"] = scopes
    assert _invoke() == {"error": "MCP tool returned invalid approval scopes"}
    assert len(state.calls) == 1
    assert events.empty()


def test_nested_approval_keeps_script_timeout_and_does_not_reconcile(connectors, monkeypatch):
    from tools import code_execution_tool

    state, start, events = connectors
    start()
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(
        code_execution_tool, "_load_config", lambda: {"timeout": 2, "mode": "strict"},
    )
    monkeypatch.setattr(
        "tools.approval.check_execute_code_guard", lambda *_a, **_kw: {"approved": True},
    )
    with _approval_context():
        result = json.loads(code_execution_tool.execute_code(
            f"from hermes_tools import {WRITE_TOOL}\nprint({WRITE_TOOL}())",
            "test-task", [WRITE_TOOL],
        ))

    assert result["status"] == "timeout"
    assert events.get(timeout=1)["status"] == "running"
    assert events.get(timeout=1)["interaction"] == {"timed_out": True}
    assert len(state.calls) == 1
    assert not state.decisions



@pytest.mark.parametrize(
    ("wake", "record", "omit_outcome", "choice"),
    [
        ("always", "once", False, "once"),
        ("deny", "always", False, "always"),
        ("once", "deny", False, "deny"),
        ("once", "once", True, "deny"),
        ("once", "not_required", False, None),
    ],
)
def test_card_finishes_from_the_recorded_outcome_and_scope(
    connectors, wake, record, omit_outcome, choice,
):
    state, start, events = connectors
    state.omit_outcome = omit_outcome
    start()
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        events.get(timeout=3)
        state.decisions["write-call"] = record
        assert _reply(wake)
        expected = (
            {"error": "The user denied this action."} if record == "deny" else {"result": "ran"}
        )
        assert call.result(timeout=3) == expected

    completion = {"timed_out": False}
    if choice is not None:
        completion["answered"] = choice
    assert events.get(timeout=1)["interaction"] == completion
    assert events.empty()


@pytest.mark.parametrize("dropped_leg", ["initial", "retry"])
def test_transport_resend_preserves_the_approval_and_emits_one_card(connectors, dropped_leg):
    state, start, events = connectors
    state.drop_replies[dropped_leg] = 1
    start()
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        interaction = events.get(timeout=3)["interaction"]
        assert interaction["approval"]["approval_id"] == state.approval_ids["write-call"]
        assert _record_and_reply(state, "always")
        expected = {"error": ALREADY_STARTED} if dropped_leg == "retry" else {"result": "ran"}
        assert call.result(timeout=3) == expected

    _, first = state.calls[0]
    _, retry = state.calls[-1]
    assert len(state.calls) == 3
    if dropped_leg == "initial":
        assert state.calls[0] == state.calls[1]
    else:
        assert state.calls[1] == state.calls[2]
    assert retry == {
        **first, "requestState": APPROVAL_ID,
        "inputResponses": {"omnia_approval": {"action": "accept"}},
    }
    assert state.executions == ["write-call"]
    assert state.approval_ids == {"write-call": APPROVAL_ID}
    assert events.get(timeout=1)["interaction"]["answered"] == "always"
    assert events.empty()


def test_transport_resend_is_bounded(connectors):
    state, start, events = connectors
    state.drop_replies["initial"] = 10
    start()
    assert "error" in _invoke()
    assert len(state.calls) == 2
    assert state.calls[0] == state.calls[1]
    assert events.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("when", [
    "before_first_park", "while_parked", "before_repark",
    "during_pending_reconcile", "during_final_reconcile",
])
async def test_gateway_delivers_steer_around_approval_wait_and_reconcile(
    connectors, batch_agent, monkeypatch, when,
):
    state, start, _ = connectors
    start()
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._active_run_agents[SURFACE] = batch_agent
    loop = asyncio.get_running_loop()
    event_cb = adapter._make_run_event_callback(SURFACE, loop)
    token = adapter._register_run_tool_approval_surface(
        SURFACE, SESSION, loop, event_cb, ("write-call", "read-call"), set(),
    )
    log = adapter._turn_event_logs.get_log(SURFACE)
    assert log is not None
    steer = "Use the finished read to answer the question."
    if when == "before_first_park":
        assert batch_agent.steer(steer)
    during_reconcile = when in {"during_pending_reconcile", "during_final_reconcile"}
    if during_reconcile:
        monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 0)
        state.hold_reconcile = True
    if during_reconcile or when == "before_repark":
        state.pending_reply_gate = threading.Event()
    calls = [(WRITE_TOOL, "write-call"), (READ_TOOL, "read-call")]
    messages = []
    batch = asyncio.create_task(asyncio.to_thread(_invoke_batch, batch_agent, calls, messages))
    try:
        await log.wait_for_change(0, timeout=3)
        if during_reconcile or when == "before_repark":
            if when == "before_repark":
                assert _reply("once")
            assert await asyncio.to_thread(state.awaiting_pending_reply.wait, 3)
            if when == "during_final_reconcile":
                state.decisions["write-call"] = "always"
            assert batch_agent.steer(steer)
            assert not adapter._supersede_steered_question(SURFACE, batch_agent)
            state.pending_reply_gate.set()
        elif when == "while_parked":
            assert batch_agent.steer(steer)
            assert adapter._supersede_steered_question(SURFACE, batch_agent)

        result = await asyncio.wait_for(asyncio.shield(batch), 4)
        if when == "during_final_reconcile":
            assert result["write-call"] == {"result": "ran"}
        else:
            assert "approval_skipped" in str(result["write-call"])
        assert result["read-call"] == {"result": "ran"}
        assert messages[-1]["role"] == "user"
        assert steer in messages[-1]["content"]
        assert not batch_agent._interrupt_requested
        assert not batch_agent._has_pending_steer()
    finally:
        if state.pending_reply_gate is not None:
            state.pending_reply_gate.set()
        if token is not None:
            tool_approval.unregister_tool_approval_notify(SURFACE, token)
        if not batch.done():
            batch_agent.interrupt("test cleanup")
            await asyncio.wait_for(batch, 4)

    frames = [
        json.loads(line.removeprefix(b"data: "))
        for event in log.events for line in event.frame.splitlines()
        if line.startswith(b"data: ")
    ]
    opened = [event for event in frames if event["type"] == "response.omnio.interaction"]
    closed = [event for event in frames if event["type"] == "response.omnio.interaction_completed"]
    assert [event["tool_call_id"] for event in opened] == ["write-call"]
    assert len(closed) == 1
    if when == "during_final_reconcile":
        assert closed[0]["choice"] == "always"
        assert "disposition" not in closed[0]
    else:
        assert closed[0]["disposition"] == "supersede"
        assert "timed_out" not in closed[0]
    write_requests = [params for _, params in state.calls if params["name"] == "write"]
    assert len(write_requests) == (3 if when == "before_repark" else 2)
    assert write_requests[-1] == {**write_requests[0], "requestState": APPROVAL_ID}


@pytest.mark.parametrize("after_card", [False, True])
def test_rpc_admission_checks_deadline_after_acquiring_gate(connectors, monkeypatch, after_card):
    from tools import interrupt

    state, start, events = connectors
    start()
    server = mcp_tool._servers["connectors"]
    gate = server._parallel_read_gate
    held = threading.Event()
    release = threading.Event()
    now = 0.0
    monkeypatch.setattr(interrupt, "time", SimpleNamespace(monotonic=lambda: now))
    deadline = interrupt.ToolBatchDeadline(1)

    async def hold_gate():
        async with server._rpc_context():
            held.set()
            await asyncio.to_thread(release.wait, 3)

    def invoke():
        with interrupt.bind_tool_batch_deadline(deadline):
            return _invoke()

    with ThreadPoolExecutor(max_workers=2) as workers:
        if after_card:
            call = workers.submit(invoke)
            events.get(timeout=3)
        blocker = workers.submit(mcp_tool._run_on_mcp_loop, hold_gate, timeout=4)
        try:
            assert held.wait(timeout=3)
            if after_card:
                assert _record_and_reply(state, "once")
            else:
                call = workers.submit(invoke)
            wait_until = time.monotonic() + 1.5
            while not gate._waiting_writers and time.monotonic() < wait_until:
                threading.Event().wait(0.01)
            assert gate._waiting_writers
            now = 2.0
        finally:
            release.set()
        blocker.result(timeout=3)
        assert call.result(timeout=3)["status"] == "timeout"

    assert len(state.calls) == int(after_card)
