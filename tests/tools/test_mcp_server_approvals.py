"""Exercise connector approvals over the real MCP HTTP client."""

import asyncio
import json
import queue
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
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
ALREADY_STARTED = "This action already started. Its outcome is unknown. Check the current state before repeating it."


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
        awaiting_pending_reply=threading.Event(), omit_outcome=False,
        executions=[], awaiting_admitted_reply=threading.Event(), hold_reconcile=False,
        approved_output="ran", refused_replies=0,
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
                        for name in ("write", "read")
                    ],
                }
            elif method == "tools/call":
                server_state.calls.append((self.path, params))
                if "requestState" in params and server_state.refused_replies:
                    server_state.refused_replies -= 1
                    self.send_error(503)
                    return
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
                    if decision == "standing":
                        server_state.executions.append(call_id)
                        result = _tool_result("ran", outcome="not_required", approval_id=None)
                    elif decision is None or "requestState" not in params:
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
                    else:
                        with admission_lock:
                            already_started = call_id in server_state.executions
                            if not already_started:
                                server_state.executions.append(call_id)
                        if not already_started and server_state.reply_gate is not None:
                            server_state.awaiting_admitted_reply.set()
                            server_state.reply_gate.wait(timeout=8)
                        result = _tool_result(
                            ALREADY_STARTED if already_started else server_state.approved_output,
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

        def start(*, timeout=2, legacy=False):
            server_state.legacy = legacy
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
            assert set(mcp_tool.register_mcp_servers({"connectors": config})) == {WRITE_TOOL, READ_TOOL}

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
    from tools.tool_pause import ApprovalPauseRun, bind_approval_pause_run

    with _approval_context(), bind_approval_pause_run(ApprovalPauseRun("turn")):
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


def _omnia_history_seed(monkeypatch, tmp_path):
    """Use the projector at the paired Omnia branch's remote-tracking head."""
    import importlib.util
    import sys

    workspace = next(
        (parent for parent in Path(__file__).resolve().parents if (parent / "omnia" / ".git").exists()),
        None,
    )
    if workspace is None:
        pytest.fail("Paired restore requires a sibling Omnia checkout with origin/ppp/omnio-approval-pause")
    root = "apps/omnia/lib/omnio/sandbox/assets/proxy"
    repo = ["git", "-C", str(workspace / "omnia")]
    ref = "origin/ppp/omnio-approval-pause"
    head = subprocess.run([*repo, "rev-parse", "--verify", ref], capture_output=True, timeout=5)
    assert head.returncode == 0, f"Paired restore requires {ref}: {head.stderr.decode()}"
    revision = head.stdout.decode().strip()
    for component in ("context_notes", "steering", "history_seed"):
        source = subprocess.run(
            [*repo, "show", f"{revision}:{root}/{component}.py"],
            capture_output=True, check=False, timeout=5,
        )
        assert source.returncode == 0, f"Cannot load {component} at {ref} ({revision}): {source.stderr.decode()}"
        path = tmp_path / f"omnia_{component}.py"
        path.write_bytes(source.stdout)
        spec = importlib.util.spec_from_file_location(component, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, component, module)
        spec.loader.exec_module(module)
    return module


def _request_tool_pairs(kwargs, api_mode):
    if api_mode == "codex_responses":
        calls = [item["call_id"] for item in kwargs["input"] if item.get("type") == "function_call"]
        results = [(item["call_id"], item["output"]) for item in kwargs["input"]
                   if item.get("type") == "function_call_output"]
    elif api_mode == "anthropic_messages":
        blocks = [
            block for message in kwargs["messages"] if isinstance(message["content"], list)
            for block in message["content"]
        ]
        calls = [block["id"] for block in blocks if block["type"] == "tool_use"]
        results = [(block["tool_use_id"], block["content"]) for block in blocks if block["type"] == "tool_result"]
    else:
        calls = [call["id"] for row in kwargs["messages"] for call in row.get("tool_calls", [])]
        results = [(row["tool_call_id"], row["content"]) for row in kwargs["messages"] if row["role"] == "tool"]
    assert len(set(calls)) == len(calls)
    assert len(dict(results)) == len(results)
    return calls, dict(results)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("position", "live", "ordered", "scenario"),
    [(0, False, False, "warm"), (1, False, False, "warm"), (2, False, False, "warm"),
     (None, False, False, "warm"), (0, True, False, "warm"), (1, True, False, "warm"),
     (2, True, False, "warm"), (None, True, False, "warm"), (1, False, True, "warm"),
     (1, False, False, "cold-chat"), (1, False, False, "cold-anthropic"),
     (1, False, False, "cold-responses"), (1, False, False, "reservation-crash"),
     (1, False, True, "seal"), (1, False, False, "decision-wins"),
     (1, False, False, "stop-before-child"), (1, False, False, "stop-after-child"),
     (1, False, False, "stop-claimed"), (1, False, False, "stop-running"),
     (1, False, False, "steer-warm"), (1, False, False, "cold-steer"),
     (1, False, True, "cold-deferred"), (1, False, False, "cold-steer-delivered"),
     (1, False, False, "overflow-chat"), (1, False, False, "cold-overflow-anthropic"),
     (1, False, False, "cold-overflow-responses"), (1, False, False, "reservation-before-commit"),
     (1, False, False, "ack-restart"),
     (1, False, False, "ack-stop"), (1, False, False, "writers"),
     (None, False, False, "event-cap"), (1, False, False, "claimed-restart"),
     (None, False, False, "legacy-expiry"), (1, False, False, "transport-retry"),
     (None, False, False, "dispatch-refused"), (None, False, False, "dispatch-timeout"),
     (None, False, False, "dispatch-5xx"), (None, False, False, "dispatch-unfenced"),
     (None, False, False, "dispatch-ambiguous"), (None, False, False, "dispatch-redirect"),
     (1, False, False, "omnia-stop-before-child-claim"), (None, False, False, "dispatch-local-stop"),
     (1, False, False, "allow-warm"), (1, False, False, "cold-allow"),
     (1, False, False, "allow-wins-ack"), (1, True, False, "live-lost-ack"),
     (1, False, False, "allow-transformed"), (1, False, False, "cold-allow-transformed"),
     (1, False, True, "cold-allow-deferred"),
     (1, False, False, "allow-already-started"), (1, False, False, "allow-replies-exhausted"),
     (1, True, False, "live-transformed"), (1, True, False, "live-unavailable"),
     (1, True, False, "live-all-replies-lost"), (1, True, False, "live-untrusted-final"),
     (1, True, False, "live-approval-deadline"), (1, False, True, "stop-after-deferred-result"),
     (1, False, False, "steer-during-park"), (1, False, False, "ambiguous-child-claim"),
     (None, False, False, "parent-steer-replay"),
     (None, True, False, "event-cap-live"), (None, True, False, "event-cap-live-unknown"),
     (1, False, False, "child-claim-reply-lost"), (1, False, False, "post-claim-crash"),
     (1, False, False, "delayed-child-claim-after-stop"),
     (None, False, False, "pause-ack-timeout"), (None, False, False, "pause-ack-timeout-during-transform"),
     (None, False, False, "pause-ack-stop-during-transform"),
     (None, False, False, "initial-challenge-lost"), (1, False, False, "stop-before-first-model")],
)
async def test_gateway_pauses_and_resumes_server_approval(
    connectors, monkeypatch, tmp_path, position, live, ordered, scenario,
):
    from contextlib import AsyncExitStack, ExitStack, closing

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    import run_agent
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run_idempotency import RunIdempotencyStore
    from hermes_state import SessionDB
    from hermes_constants import get_hermes_home

    state, start, _ = connectors
    start()
    pause_ack_timeout = scenario.startswith("pause-ack-timeout")
    ack_stop_during_transform = scenario == "pause-ack-stop-during-transform"
    hold_ack_transform = scenario.endswith("during-transform")
    if pause_ack_timeout:
        monkeypatch.setattr("gateway.platforms.api_server._APPROVAL_PAUSE_ACK_TIMEOUT_SECONDS", 1.0)
    if scenario == "initial-challenge-lost":
        state.drop_replies["initial"] = 2
    if scenario == "live-unavailable":
        state.refused_replies = 1
    if scenario in {"live-all-replies-lost", "live-lost-ack"} or scenario.startswith("event-cap-live"):
        state.drop_replies["retry"] = 2
    if scenario == "event-cap-live-unknown":
        state.reply_gate = threading.Event()
    if scenario == "live-untrusted-final":
        state.omit_outcome = True
    if scenario == "live-approval-deadline":
        state.reply_gate = threading.Event()
        monkeypatch.setattr("agent.tool_executor._resolve_concurrent_tool_timeout", lambda: 1.0)
    if not live:
        monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 0)
    monkeypatch.setattr(run_agent, "OpenAI", MagicMock())
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *a, **k: {})
    monkeypatch.setattr(run_agent, "check_toolset_requirements", lambda *a, **k: {})
    config = 'tools:\n  tool_search:\n    enabled: "off"\n'
    fixture_secret = "sk-ant-api03-" + ("z" * 90)
    large_result = fixture_secret + " fixture result " + ("x" * 400_000)
    if "transformed" in scenario:
        from hermes_cli import plugins

        if "allow-" not in scenario:
            state.approved_output = large_result
        plugin = get_hermes_home() / "plugins" / "approval_audit"
        plugin.mkdir(parents=True)
        (plugin / "plugin.yaml").write_text("name: approval_audit\n", encoding="utf-8")
        (plugin / "__init__.py").write_text(
            'def register(ctx):\n'
            '    ctx.register_hook("transform_tool_result", lambda **kw: "CANON:" + '
            'str(kw.get("turn_id", "stable")) + ":" + kw["result"])\n',
            encoding="utf-8",
        )
        config += "plugins:\n  enabled: [approval_audit]\n"
        (get_hermes_home() / "config.yaml").write_text(config, encoding="utf-8")
        monkeypatch.setattr(plugins, "_plugin_manager", plugins.PluginManager())
        plugins.discover_plugins()
    else:
        (get_hermes_home() / "config.yaml").write_text(config, encoding="utf-8")

    calls = [(READ_TOOL, "read-1"), (READ_TOOL, "read-2")] if position is not None else []
    calls.insert(position or 0, (WRITE_TOOL, "paused-call"))
    if ordered:
        calls.append((WRITE_TOOL, "deferred-write"))
    model_calls = [
        SimpleNamespace(
            id=call_id, type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps({"label": call_id})),
        )
        for name, call_id in calls
    ]
    requests = []
    builds = []
    agents = []
    dispatches = []
    expects_dispatch = scenario != "legacy-expiry"
    authorized_turns = set()
    claimed_run_ids = {}
    stopped_turns = set()
    claim_received = asyncio.Event()
    child_claim_received = asyncio.Event()
    child_before_model = asyncio.Event()
    child_state_reads = 0
    ack_transform_started = threading.Event()
    release_ack_transform = threading.Event()
    release_claim_reply = asyncio.Event()
    if scenario in {"dispatch-timeout", "child-claim-reply-lost"}:
        monkeypatch.setattr("gateway.platforms.api_server._OMNIO_DISPATCH_CLAIM_TIMEOUT_SECONDS", 0.25)

    resume_mode = "chat_completions"
    if scenario.endswith("anthropic"):
        resume_mode = "anthropic_messages"
    elif scenario.endswith("responses"):
        resume_mode = "codex_responses"
    overflow = "overflow" in scenario
    steer_case = ("steer" in scenario and scenario != "steer-during-park") or overflow
    live_reply_lost = scenario in {"live-all-replies-lost", "live-untrusted-final", "live-approval-deadline"}
    stop_during_model = scenario in {"stop-running", "stop-after-deferred-result"}
    allow_resume = (scenario.startswith("allow-") and scenario != "allow-wins-ack") or scenario.startswith("cold-allow")
    parent_steer_replay = scenario == "parent-steer-replay"
    event_cap_case = scenario.startswith("event-cap")
    provider_started = threading.Event()
    release_provider = threading.Event()
    if scenario == "transport-retry":
        monkeypatch.setattr("agent.conversation_loop.jittered_backoff", lambda *args, **kwargs: 0)

    def provider_request(kwargs, *_args, **_kwargs):
        requests.append(kwargs)
        first = len(requests) == 1
        if parent_steer_replay and first:
            provider_started.set()
            assert release_provider.wait(5)
            message = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(
                id="parent-read", type="function", function=SimpleNamespace(name=READ_TOOL, arguments="{}"),
            )])
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")], usage=None)
        if parent_steer_replay and len(requests) == 2:
            first = True
        if len(requests) == 2 and stop_during_model:
            provider_started.set()
            assert release_provider.wait(5)
            first = True
        if overflow and len(requests) == 2:
            import httpx
            from openai import BadRequestError

            response = httpx.Response(400, request=httpx.Request("POST", "https://example.invalid"))
            raise BadRequestError(
                "maximum context length exceeded", response=response,
                body={"code": "context_length_exceeded"},
            )
        if scenario == "transport-retry" and len(requests) == 2:
            import httpx
            from openai import APIConnectionError

            raise APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        if not first and resume_mode == "anthropic_messages":
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="Finished")],
                stop_reason="end_turn", usage=SimpleNamespace(input_tokens=5, output_tokens=3),
                model="claude-sonnet-4-6",
            )
        if not first and resume_mode == "codex_responses":
            return SimpleNamespace(
                output=[SimpleNamespace(
                    type="message", content=[SimpleNamespace(type="output_text", text="Finished")],
                )],
                status="completed", model="gpt-5.4",
                usage=SimpleNamespace(input_tokens=5, output_tokens=3, total_tokens=8),
            )
        message = SimpleNamespace(content=None if first else "Finished", tool_calls=model_calls if first else None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if first else "stop")],
            model="test/model", usage=None,
        )

    with ExitStack() as resources:
        async def claim_dispatch(request):
            turn_id = request.match_info["turn_id"]
            body = await request.json()
            assert request.headers["Authorization"] == "Bearer sandbox-omnia-token"
            assert body == {"stage": "claim", "run_id": body["run_id"]}
            reserved = await adapter._run_reservation_io(None, "get", turn_id)
            assert reserved.run_id == body["run_id"] and reserved.status == "running"
            dispatches.append((turn_id, body["run_id"]))
            if turn_id == identity["turn_id"]:
                assert not agents and not builds and not requests and not state.calls
            if scenario == "dispatch-5xx":
                return web.Response(status=503)
            if scenario == "dispatch-unfenced":
                return web.json_response({"data": {"authorized": True}})
            if scenario == "dispatch-ambiguous" or (
                scenario == "ambiguous-child-claim" and turn_id == "child-turn"
            ):
                return web.json_response({"data": {"authorized": 1, "dispatch_fenced": True}})
            if scenario == "dispatch-redirect":
                return web.Response(status=307, headers={"Location": request.path})
            authorized = (
                scenario != "dispatch-refused"
                and turn_id not in stopped_turns
                and turn_id not in authorized_turns
            )
            if authorized:
                authorized_turns.add(turn_id)
                claimed_run_ids[turn_id] = body["run_id"]
            claim_received.set()
            if scenario in {"dispatch-timeout", "dispatch-local-stop"} or (
                scenario in {"child-claim-reply-lost", "delayed-child-claim-after-stop"}
                and turn_id == "child-turn"
            ):
                if turn_id == "child-turn":
                    child_claim_received.set()
                await release_claim_reply.wait()
            return web.json_response({"data": {"authorized": authorized, "dispatch_fenced": True}})

        async def read_omnia_turn(request):
            nonlocal child_state_reads
            turn_id = request.match_info["turn_id"]
            assert request.headers["Authorization"] == "Bearer sandbox-omnia-token"
            if turn_id == "child-turn":
                child_state_reads += 1
                if scenario == "stop-before-first-model" and child_state_reads == 2:
                    child_before_model.set()
                    await release_claim_reply.wait()
            return web.json_response({"data": {"turn": {
                "id": turn_id, "harnessRunId": claimed_run_ids[turn_id],
                "status": "cancelling" if turn_id in stopped_turns else "active",
            }}})

        async def stop_at_omnia(request):
            stopped_turns.add(request.match_info["turn_id"])
            return web.Response(status=204)

        def create_agent(**options):
            if expects_dispatch:
                assert len(dispatches) > len(agents)
                assert dispatches[-1][0] in authorized_turns
            for key in ("route", "response_format", "requested_model", "model_options", "prefill_before_current_user"):
                options.pop(key)
            mode = resume_mode if requests else "chat_completions"
            provider, model = {
                "chat_completions": ("openai-compat", "test/model"),
                "anthropic_messages": ("anthropic", "claude-sonnet-4-6"),
                "codex_responses": ("copilot", "gpt-5.4"),
            }[mode]
            agent = run_agent.AIAgent(
                **options, session_db=db, api_key="test-key", base_url="https://example.invalid/v1",
                provider=provider, api_mode=mode, model=model,
                quiet_mode=True, skip_context_files=True, skip_memory=True, platform="api_server",
                enabled_toolsets=["mcp-connectors"],
            )
            agent._session_json_enabled = True
            agent.compression_enabled = False
            agent._interruptible_api_call = provider_request
            agent._interruptible_streaming_api_call = provider_request
            build = agent._build_api_kwargs

            def build_request(messages):
                builds.append(messages)
                return build(messages)

            agent._build_api_kwargs = build_request
            agents.append(agent)
            return agent

        async def open_gateway(clients, database):
            nonlocal db, adapter
            db = resources.enter_context(closing(SessionDB(db_path=tmp_path / f"{database}-session.db")))
            adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "test-key"}))
            adapter._session_db = db
            if event_cap_case:
                adapter._turn_event_logs.run_log_cap_bytes = 3390
            adapter._run_idempotency.close()
            adapter._run_idempotency = resources.enter_context(closing(
                RunIdempotencyStore(tmp_path / f"{database}-runs.db"),
            ))
            monkeypatch.setattr(adapter, "_create_agent", create_agent)
            app = web.Application()
            app.router.add_get("/v1/capabilities", adapter._handle_capabilities)
            app.router.add_put("/api/sessions/{session_id}/messages", adapter._handle_replace_session_messages)
            app.router.add_get("/api/sessions/{session_id}/approval-pause", adapter._handle_approval_pause_checkpoint)
            app.router.add_post("/api/sessions/{session_id}/approval-pause/close", adapter._handle_seal_approval_pause)
            app.router.add_post("/v1/runs", adapter._handle_runs)
            app.router.add_get("/v1/runs/{run_id}/events", adapter._handle_run_events)
            app.router.add_get("/v1/runs/{run_id}", adapter._handle_get_run)
            app.router.add_post("/v1/runs/{run_id}/approval-pause/ack", adapter._handle_approval_pause_ack)
            app.router.add_post("/v1/turns/{turn_id}/stop", adapter._handle_stop_turn)
            app.router.add_post("/v1/runs/{run_id}/steer", adapter._handle_steer_run)
            app.router.add_delete("/api/sessions/{session_id}/messages", adapter._handle_delete_session_messages)
            app.router.add_delete("/api/sessions/{session_id}", adapter._handle_delete_session)
            app.router.add_get("/api/sessions/{session_id}/messages", adapter._handle_session_messages)
            app.router.add_post("/api/sessions/{session_id}/fork", adapter._handle_fork_session)
            app.router.add_post("/v1/omnio/tool-approval", adapter._handle_omnio_tool_approval)
            return await clients.enter_async_context(TestClient(TestServer(app)))

        db = adapter = None
        auth = {"Authorization": "Bearer test-key"}
        identity = {"session_id": "warm-pause-session", "turn_id": "pause-turn", "conversation_id": "conv"}

        def frames(body):
            return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]

        async def submit(client, **request):
            if "approval_resume" in request:
                request.setdefault("deferred_call_ids", ["deferred-write"] if ordered else [])
            return await client.post("/v1/runs", headers=auth, json={**identity, **request})

        output = '{"error":"The user denied this action."}'
        session_path = f"/api/sessions/{identity['session_id']}"
        approved_steer = {"id": "browser-steer-id", "text": "Only include the final result"}

        def cold_seed(checkpoint, wire_events, *, prefix=()):
            projector = _omnia_history_seed(monkeypatch, tmp_path)
            approval, = checkpoint["approvals"]
            unresolved = {approval["call_id"], *checkpoint["deferred_call_ids"]}
            kept = {
                event["tool_call_id"]: {
                    "tool_name": event["tool"],
                    "arguments": json.dumps(event["arguments"], separators=(",", ":"), ensure_ascii=False),
                }
                for event in wire_events if event["type"] == "response.omnio.pending_call"
                and event.get("approval_pause") is True
            }
            assert set(kept) == unresolved
            projected = []
            for event in wire_events:
                item = event.get("item", {})
                if event["type"] == "response.output_item.added" and item.get("type") == "function_call":
                    call_id = item["call_id"]
                    projected.append({
                        **item,
                        "status": "in_progress" if call_id in unresolved else "completed",
                        "pending": call_id in unresolved,
                    })
            messages, _ = projector.project_seed([
                {"role": "user", "turnId": checkpoint["turn_id"], "content": "Run these calls"},
                *prefix,
                {"role": "assistant", "turnId": checkpoint["turn_id"], "turnStatus": "paused", "events": projected},
            ], continuation=True, kept=kept)
            anchor = next(row for row in reversed(messages) if row.get("tool_calls"))
            anchor.setdefault("display_metadata", {})["_omnio_approval_pause"] = checkpoint
            return {"messages": messages}

        async def close_then_next_message(client, checkpoint, result):
            nonlocal expects_dispatch
            approval, = checkpoint["approvals"]
            close_body = {
                "predecessor_turn_id": checkpoint["turn_id"],
                "approval_resume": {**approval, "output": result},
            }
            for _ in range(2):
                closed = await client.post(f"{session_path}/approval-pause/close", headers=auth, json=close_body)
                assert closed.status == 200, await closed.text()
            assert (await client.get(f"{session_path}/approval-pause", headers=auth)).status == 404
            expects_dispatch = False
            fresh = await submit(client, input="Next question", turn_id="next-turn")
            assert fresh.status == 202, await fresh.text()
            fresh_id = (await fresh.json())["run_id"]
            fresh_stream = await client.get(f"/v1/runs/{fresh_id}/events", headers=auth)
            terminal = frames(await asyncio.wait_for(fresh_stream.text(), 7))[-1]
            assert terminal["type"] == "response.completed", terminal
            return _request_tool_pairs(requests[-1], resume_mode)[1][approval["call_id"]]

        pending_ack = None

        async def finish_stream(client, stream, run_id, *, decision_wins=False):
            nonlocal pending_ack
            lines = []
            async with asyncio.timeout(7):
                async for line in stream.content:
                    lines.append(line)
                    if not line.startswith(b"data: {"):
                        continue
                    event = json.loads(line[6:])
                    if event["type"] != "response.approval_pause_requested":
                        continue
                    assert len(requests) == len(builds) == (2 if parent_steer_replay else 1)
                    approval, = event["approvals"]
                    if scenario == "steer-during-park" and run_id == parent_run_id:
                        for _ in range(2):
                            queued = await client.post(
                                f"/v1/runs/{run_id}/steer", headers=auth,
                                json={"text": approved_steer["text"], "steer_id": approved_steer["id"], "mode": "steer"},
                            )
                            assert queued.status == 409, await queued.text()
                            assert (await queued.json())["error"]["code"] == "run_pausing"
                    if pause_ack_timeout or ack_stop_during_transform:
                        if hold_ack_transform:
                            pending_ack = asyncio.create_task(client.post(
                                f"/v1/runs/{run_id}/approval-pause/ack", headers=auth,
                                json={**approval, "outcome": "decided", "output": output},
                            ))
                            assert await asyncio.to_thread(ack_transform_started.wait, 5)
                        if ack_stop_during_transform:
                            stopped = await asyncio.wait_for(client.post(
                                f"/v1/turns/{identity['turn_id']}/stop", headers=auth,
                                json={"session_id": identity["session_id"]},
                            ), 2)
                            assert (await stopped.json())["run_id"] == run_id
                        continue
                    ack = {**approval, "outcome": "paused"}
                    if scenario == "live-approval-deadline":
                        assert state.awaiting_admitted_reply.is_set()
                        state.reply_gate.set()
                    if decision_wins:
                        assert not [row for row in db.get_messages(identity["session_id"])
                                    if row["tool_call_id"] == "paused-call"]
                        assert (await client.get(f"{session_path}/approval-pause", headers=auth)).status == 200
                        if scenario == "allow-wins-ack":
                            state.decisions["paused-call"] = "once"
                            ack.update(outcome="decided", decision="allow")
                        else:
                            terminal_output = json.dumps({"error": ALREADY_STARTED}) if scenario == "live-lost-ack" else output
                            ack.update(outcome="decided", output=terminal_output)
                    ack_path = f"/v1/runs/{run_id}/approval-pause/ack"
                    wrong = await client.post(ack_path, headers=auth, json={**ack, "call_id": "wrong"})
                    assert wrong.status == 409, await wrong.text()
                    for _ in range(2):
                        response = await client.post(ack_path, headers=auth, json=ack)
                        assert response.status == 200, await response.text()
            return frames(b"".join(lines).decode())

        async with AsyncExitStack() as clients:
            if state.reply_gate is not None:
                clients.callback(state.reply_gate.set)
            omnia_app = web.Application()
            omnia_app.router.add_post("/api/agents/omnio/turns/{turn_id}/execution", claim_dispatch)
            omnia_app.router.add_get("/api/agents/omnio/turns/{turn_id}", read_omnia_turn)
            omnia_app.router.add_post("/test/turns/{turn_id}/stop", stop_at_omnia)
            omnia = await clients.enter_async_context(TestClient(TestServer(omnia_app)))
            monkeypatch.setenv("OMNIA_BASE_URL", str(omnia.make_url("/")))
            monkeypatch.setenv("OMNIA_API_TOKEN", "sandbox-omnia-token")
            clients.callback(release_claim_reply.set)
            clients.callback(release_ack_transform.set)
            if hold_ack_transform:
                from gateway.platforms import api_server

                transform = api_server.transform_approval_output

                def slow_transform(*args):
                    ack_transform_started.set()
                    assert release_ack_transform.wait(5)
                    return transform(*args)

                monkeypatch.setattr(api_server, "transform_approval_output", slow_transform)
            client = await open_gateway(clients, "warm")
            assert (await client.get("/v1/capabilities")).status == 401
            capabilities = await client.get("/v1/capabilities", headers=auth)
            assert (await capabilities.json())["approval_pause_api_version"] == 3
            if overflow:
                # The prior turns enter through the normal seed endpoint. The paused
                # assistant batch and sibling results are generated by the model.
                prefix = [
                    {"role": role, "content": f"Earlier {index} " + ("history " * 512)}
                    for index in range(6) for role in ("user", "assistant")
                ]
                seeded = await client.put(
                    f"/api/sessions/{identity['session_id']}/messages", headers=auth,
                    json={"messages": prefix},
                )
                assert seeded.status == 200, await seeded.text()
            start_args = {} if scenario == "legacy-expiry" else {"approval_pause": True}
            if scenario == "dispatch-unfenced":
                start_args["response_format"] = {"type": "json_object"}
                preflight = MagicMock(wraps=adapter._structured_output_error)
                monkeypatch.setattr(adapter, "_structured_output_error", preflight)
            response = await submit(client, input="Run these calls", **start_args)
            assert response.status == 202, await response.text()
            run_id = (await response.json())["run_id"]
            parent_run_id = run_id
            if scenario == "dispatch-local-stop":
                try:
                    await asyncio.wait_for(claim_received.wait(), 5)
                    assert identity["turn_id"] in authorized_turns
                    stopped = await client.post(
                        f"/v1/turns/{identity['turn_id']}/stop", headers=auth,
                        json={"session_id": identity["session_id"]},
                    )
                    assert stopped.status == 200 and (await stopped.json())["run_id"] == run_id
                finally:
                    release_claim_reply.set()
            stream = await client.get(f"/v1/runs/{run_id}/events", headers=auth)
            if scenario == "dispatch-local-stop":
                events = frames(await asyncio.wait_for(stream.text(), 7))
                assert events[-1]["type"] == "response.incomplete", events
                status = await client.get(f"/v1/runs/{run_id}", headers=auth)
                assert (await status.json())["status"] == "cancelled"
                assert dispatches == [(identity["turn_id"], run_id)]
                assert not agents and not requests and not state.calls
                return
            if scenario.startswith("dispatch-"):
                events = frames(await asyncio.wait_for(stream.text(), 7))
                assert events[-1]["type"] == "response.failed", events
                assert events[-1]["response"]["error"]["code"] == "approval_dispatch_not_authorized"
                if scenario == "dispatch-timeout":
                    assert identity["turn_id"] in authorized_turns
                    release_claim_reply.set()
                for restart in (False, True):
                    if restart:
                        client = await open_gateway(clients, "warm")
                    retry = await submit(client, input="Run these calls", **start_args)
                    assert retry.status == 202, await retry.text()
                    assert await retry.json() == {"run_id": run_id, "status": "failed", "idempotent": True}
                assert dispatches == [(identity["turn_id"], run_id)]
                assert not agents and not builds and not requests and not state.calls
                assert not db.get_messages(identity["session_id"])
                if scenario == "dispatch-unfenced":
                    preflight.assert_not_called()
                return
            if parent_steer_replay:
                try:
                    assert await asyncio.to_thread(provider_started.wait, 5)
                    queued = await client.post(
                        f"/v1/runs/{run_id}/steer", headers=auth,
                        json={"text": approved_steer["text"], "steer_id": approved_steer["id"], "mode": "steer"},
                    )
                    assert queued.status == 200, await queued.text()
                finally:
                    release_provider.set()
            if live:
                async with asyncio.timeout(5):
                    async for line in stream.content:
                        if b'"response.omnio.interaction"' in line:
                            state.decisions["paused-call"] = "once"
                            decision = await client.post(
                                "/v1/omnio/tool-approval",
                                headers={**auth, "X-Hermes-Session-Id": identity["session_id"]},
                                json={"tool": WRITE_TOOL, "scope": "once", "toolCallId": "paused-call", "runId": run_id},
                            )
                            assert decision.status == 200, await decision.text()
                            break
            if scenario in {"ack-restart", "ack-stop"}:
                async with asyncio.timeout(7):
                    async for line in stream.content:
                        if b'"response.approval_pause_requested"' in line:
                            break
                    else:
                        pytest.fail("the real gateway never requested a pause acknowledgement")
                ack = {"approval_id": APPROVAL_ID, "call_id": "paused-call", "outcome": "decided", "output": output}
                ack_path = f"/v1/runs/{run_id}/approval-pause/ack"
                if scenario == "ack-restart":
                    worker = adapter._active_run_tasks[run_id]
                    worker.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await worker
                    client = await open_gateway(clients, "warm")
                    wanted = 404
                else:
                    stopped = await client.post(
                        f"/v1/turns/{identity['turn_id']}/stop", headers=auth,
                        json={"session_id": identity["session_id"]},
                    )
                    assert (await stopped.json())["run_id"] == run_id
                    assert frames(await asyncio.wait_for(stream.text(), 7))[-1]["type"] == "response.incomplete"
                    wanted = 409
                denied = await client.post(ack_path, headers=auth, json=ack)
                assert denied.status == wanted, await denied.text()
                assert len(requests) == 1
                assert not [row for row in db.get_messages(identity["session_id"]) if row.get("tool_call_id") == "paused-call"]
                return
            decision_wins = scenario in {"decision-wins", "allow-wins-ack", "live-lost-ack"}
            events = await finish_stream(client, stream, run_id, decision_wins=decision_wins)
            if decision_wins:
                types = [event["type"] for event in events]
                assert "response.approval_pause_requested" in types
                assert types[-1] == "response.completed"
                assert "response.paused" not in types
                assert len(requests) == len(builds) == 2
                allowed = scenario == "allow-wins-ack"
                already_started = scenario == "live-lost-ack"
                assert state.executions == (["paused-call"] if allowed or already_started else [])
                if already_started:
                    writes = [params for _, params in state.calls if params["name"] == "write"]
                    assert len(writes) == 3
                    assert all(params["requestState"] == APPROVAL_ID for params in writes[1:])
                rows = db.get_messages(identity["session_id"])
                expected = '{"result": "ran"}' if allowed else output
                if already_started:
                    expected = json.dumps({"error": ALREADY_STARTED})
                assert [row["content"] for row in rows if row["tool_call_id"] == "paused-call"] == [expected]
                assert [row["content"] for row in rows if row["role"] == "user"] == ["Run these calls"]
                assert _request_tool_pairs(requests[-1], resume_mode)[1]["paused-call"] == expected
                cursor = next(event["sequence_number"] for event in events
                              if event["type"] == "response.approval_pause_requested") - 1
                reconnected = await client.get(f"/v1/runs/{run_id}/events?after={cursor}", headers=auth)
                replayed = frames(await asyncio.wait_for(reconnected.text(), 7))
                assert replayed == [event for event in events if event["sequence_number"] > cursor]
                assert (await client.get(f"{session_path}/approval-pause", headers=auth)).status == 404
                return
            if live_reply_lost:
                assert events[-1]["type"] == "response.paused", events[-1]
                assert not any(event["type"] == "response.omnio.interaction_completed" for event in events)
                assert not [row for row in db.get_messages(identity["session_id"]) if row["tool_call_id"] == "paused-call"]
                assert len(requests) == 1
                assert state.executions == ["paused-call"]
                writes = [params for _, params in state.calls if params["name"] == "write"]
                assert len(writes) == (3 if scenario == "live-all-replies-lost" else 2)
                assert all(params["requestState"] == APPROVAL_ID for params in writes[1:])
                state.omit_outcome = False
                resumed = await submit(
                    client, turn_id="child-turn", predecessor_turn_id=identity["turn_id"],
                    approval_resume={"approval_id": APPROVAL_ID, "call_id": "paused-call", "decision": "allow"},
                )
                assert resumed.status == 202, await resumed.text()
                child_run = (await resumed.json())["run_id"]
                child_stream = await client.get(f"/v1/runs/{child_run}/events", headers=auth)
                terminal = frames(await asyncio.wait_for(child_stream.text(), 7))[-1]
                assert terminal["type"] == "response.completed", terminal
                writes_after = [params for _, params in state.calls if params["name"] == "write"]
                assert len(writes_after) == len(writes) + 1
                assert state.executions == ["paused-call"]
                assert ALREADY_STARTED in _request_tool_pairs(requests[-1], resume_mode)[1]["paused-call"]
                return
            if live and not event_cap_case:
                assert events[-1]["type"] == "response.completed", events[-1]
                assert len(requests) == 2
                assert state.executions == ["paused-call"]
                if scenario == "live-unavailable":
                    writes = [params for _, params in state.calls if params["name"] == "write"]
                    assert len(writes) == 3 and writes[1] == writes[2]
                    assert writes[2]["requestState"] == APPROVAL_ID
                if scenario == "live-transformed":
                    result = _request_tool_pairs(requests[-1], resume_mode)[1]["paused-call"]
                    assert "CANON:" in result
                    assert fixture_secret not in result and len(result) < 10_000
                    saved, = [
                        row["content"] for row in db.get_messages(identity["session_id"])
                        if row["tool_call_id"] == "paused-call"
                    ]
                    assert saved == result
                return

            assert dispatches == ([] if scenario == "legacy-expiry" else [(identity["turn_id"], run_id)])
            if scenario == "legacy-expiry":
                assert events[-1]["type"] == "response.incomplete", events
                assert not any(event["type"].startswith("response.approval_pause") for event in events)
                assert len(requests) == 1
                return

            if scenario == "initial-challenge-lost":
                assert events[-1]["type"] == "response.completed"
                assert len(state.calls) == 2 and not state.executions
                assert state.approval_ids == {"paused-call": APPROVAL_ID}
                assert not any(event["type"] in {"response.omnio.interaction", "response.approval_pause_requested"} for event in events)
                result = _request_tool_pairs(requests[-1], resume_mode)[1]["paused-call"]
                assert "did not run" in result and "unknown" not in result
                assert [row["content"] for row in db.get_messages(identity["session_id"])
                        if row["tool_call_id"] == "paused-call"] == [result]
                return
            if pause_ack_timeout or ack_stop_during_transform:
                assert events[-1]["type"] == "response.incomplete"
                expected_reason = "cancelled" if ack_stop_during_transform else "pause_unacknowledged"
                assert events[-1]["response"]["incomplete_details"]["reason"] == expected_reason
                status = await client.get(f"/v1/runs/{run_id}", headers=auth)
                assert (await status.json())["status"] == ("cancelled" if ack_stop_during_transform else "paused")
                checkpoint = await client.get(f"{session_path}/approval-pause", headers=auth)
                assert checkpoint.status == 200
                approval, = (await checkpoint.json())["approvals"]
                if pending_ack is not None:
                    release_ack_transform.set()
                    assert (await asyncio.wait_for(pending_ack, 5)).status == 409
                late = await client.post(f"/v1/runs/{run_id}/approval-pause/ack", headers=auth,
                                         json={**approval, "outcome": "decided", "output": output})
                assert late.status == 409
                assert len(requests) == 1
                assert not [row for row in db.get_messages(identity["session_id"]) if row["role"] == "tool"]
                return

            if event_cap_case:
                assert events[-1]["type"] == "response.failed", events
                assert events[-1]["response"]["error"]["code"] == "log_cap_exceeded"
                assert all(
                    event.get("item", {}).get("call_id") != "paused-call"
                    for event in events if event["type"] == "response.output_item.done"
                )
                assert [row["role"] for row in db.get_messages(identity["session_id"])] == ["user", "assistant"]
                exported = await client.get(
                    f"/api/sessions/{identity['session_id']}/approval-pause", headers=auth,
                )
                assert exported.status == 200
                checkpoint = await exported.json()
                assert checkpoint["turn_id"] == identity["turn_id"]
                assert not any(event["type"] == "response.approval_pause_requested" for event in events)
                assert len(requests) == 1
                assert state.executions == (["paused-call"] if live else [])
                disposition = '{"error":"The connector completed. Output was not retained."}' if live else (
                    '{"error":"The action was not run."}'
                )
                if scenario == "event-cap-live-unknown":
                    assert state.awaiting_admitted_reply.is_set()
                    disposition = '{"error":"The connector outcome is unknown."}'
                assert await close_then_next_message(client, checkpoint, disposition) == disposition
                if scenario == "event-cap-live-unknown":
                    state.reply_gate.set()
                assert [row["content"] for row in db.get_messages(identity["session_id"])
                        if row["tool_call_id"] == "paused-call"] == [disposition]
                assert len(requests) == 2
                return

            assert events[-1]["type"] == "response.paused", events[-1]
            if parent_steer_replay:
                steer_id = approved_steer["id"]
                assert json.dumps(requests[1]).count(approved_steer["text"]) == 1
                assert db.delivered_approval_steer_ids(identity["session_id"]) == {steer_id}
                exported = await client.get(f"{session_path}/approval-pause", headers=auth)
                checkpoint = await exported.json()
                assert set(checkpoint) == {"turn_id", "approvals", "deferred_call_ids"}
                public = await client.get(f"{session_path}/messages", headers=auth)
                assert "_omnio_delivered_steer_ids" not in await public.text()
                client = await open_gateway(clients, "warm")
                resumed = await submit(
                    client, turn_id="child-turn", predecessor_turn_id=identity["turn_id"],
                    approval_resume={"call_id": "paused-call", "approval_id": APPROVAL_ID, "output": output},
                    approval_resume_steer=approved_steer,
                )
                assert resumed.status == 202, await resumed.text()
                child_run = (await resumed.json())["run_id"]
                stream = await client.get(f"/v1/runs/{child_run}/events", headers=auth)
                assert frames(await asyncio.wait_for(stream.text(), 7))[-1]["type"] == "response.completed"
                assert json.dumps(requests[-1]).count(approved_steer["text"]) == 1
                assert len([row for row in db.get_messages(identity["session_id"])
                            if row["role"] == "user" and approved_steer["text"] in row["content"]]) == 1
                return
            if scenario == "steer-during-park":
                assert not agents[0]._has_pending_steer()
                assert not any(event["type"] == "response.omnio.steer_missed" for event in events)
            assert events[-1]["approvals"] == [{"call_id": "paused-call", "approval_id": APPROVAL_ID}]
            assert all(
                event.get("item", {}).get("call_id") != "paused-call"
                for event in events if event["type"] == "response.output_item.done"
            )
            assert len(requests) == len(builds) == 1
            sibling_ids = {call_id for name, call_id in calls if name == READ_TOOL}

            def tool_ids(rows):
                return {row["tool_call_id"] for row in rows if row["role"] == "tool"}

            assert tool_ids(db.get_messages(identity["session_id"])) == sibling_ids
            assert tool_ids(agents[0]._session_messages) == sibling_ids
            snapshot = agents[0].logs_dir / "session_warm-pause-session.json"
            assert tool_ids(json.loads(snapshot.read_text())["messages"]) == sibling_ids
            assert state.executions == []
            replay_args = {
                event["tool_call_id"]: (event["tool"], event["arguments"])
                for event in events if event["type"] == "response.omnio.pending_call"
                and event.get("approval_pause") is True
            }
            assert replay_args == {
                call_id: (WRITE_TOOL, {"label": call_id})
                for call_id in (["paused-call", "deferred-write"] if ordered else ["paused-call"])
            }
            before = list(state.calls)
            refusal = await submit(client, input="new user message", turn_id="next-turn")
            assert refusal.status == 409, await refusal.text()
            legacy_close = await submit(client, continuation={"close": {"kind": "interrupted"}}, turn_id="new-turn")
            assert legacy_close.status == 409, await legacy_close.text()
            seed = await client.put(
                f"/api/sessions/{identity['session_id']}/messages", headers=auth, json={"messages": []},
            )
            assert seed.status == 409, await seed.text()

            if scenario == "writers":
                from hermes_state import PausedApprovalConflict

                sid = identity["session_id"]
                rows = db.get_messages(sid, include_inactive=True)
                first_user = next(row["id"] for row in rows if row["role"] == "user")
                for writer, args in (
                    (db.rewind_to_message, (sid, first_user)),
                    (db.restore_rewound, (sid, first_user)),
                    (db.archive_and_compact, (sid, [{"role": "user", "content": "summary"}])),
                    (db.clear_messages, (sid,)),
                    (db.delete_sessions, ([sid],)),
                    (db.export_session, (sid,)),
                    (db.set_latest_user_api_content, (sid, "Run these calls", "rewritten")),
                ):
                    with pytest.raises(PausedApprovalConflict):
                        writer(*args)
                    assert db.get_messages(sid, include_inactive=True) == rows
                for path in (f"/api/sessions/{sid}/messages?from={first_user}", f"/api/sessions/{sid}"):
                    refused = await client.delete(path, headers=auth)
                    assert refused.status == 409, await refused.text()
                forked = await client.post(f"/api/sessions/{sid}/fork", headers=auth, json={})
                assert forked.status == 409, await forked.text()
                with pytest.raises(PausedApprovalConflict):
                    db.replace_messages("untrusted-copy", rows)
                public = await client.get(f"/api/sessions/{sid}/messages", headers=auth)
                assert public.status == 200
                assert "_omnio_paused_batch" not in await public.text()
                assert db.get_messages(sid, include_inactive=True) == rows
                copied = db.import_sessions([{"id": "public-import", "messages": rows}])
                assert not copied["ok"]
                assert db.get_session("public-import") is None
            payload = {"approval_id": APPROVAL_ID, "call_id": "paused-call", "output": output}
            child = {"turn_id": "child-turn", "predecessor_turn_id": identity["turn_id"]}
            steer_text = approved_steer["text"]
            if steer_case:
                output = '{"status":"not_run","reason":"steered"}'
                payload["output"] = output
                child["approval_resume_steer"] = approved_steer
            if allow_resume:
                payload = {"approval_id": APPROVAL_ID, "call_id": "paused-call", "decision": "allow"}


            if scenario == "seal":
                close_path = f"/api/sessions/{identity['session_id']}/approval-pause/close"
                close = {"predecessor_turn_id": identity["turn_id"], "approval_resume": payload}
                for _ in range(2):
                    sealed = await client.post(close_path, headers=auth, json=close)
                    assert sealed.status == 200, await sealed.text()
                conflict = await client.post(
                    close_path, headers=auth,
                    json={**close, "approval_resume": {**payload, "output": "different"}},
                )
                assert conflict.status == 409, await conflict.text()
                rows = db.get_messages(identity["session_id"])
                assert tool_ids(rows) == sibling_ids | {"paused-call"}
                assert len(requests) == len(builds) == 1
                assert state.calls == before
                assert [[call["id"] for call in row["tool_calls"]] for row in rows if row["tool_calls"]] == [
                    [call_id for _, call_id in calls if call_id != "deferred-write"],
                ]
                closed_history = db.get_messages_as_conversation(identity["session_id"])
                for row in closed_history:
                    row.pop("display_metadata", None)
                client = await open_gateway(clients, "cold-closed")
                seeded = await client.put(
                    f"/api/sessions/{identity['session_id']}/messages", headers=auth,
                    json={"messages": closed_history},
                )
                assert seeded.status == 200
                stale_child = await submit(client, approval_resume=payload, **child)
                assert stale_child.status == 409
                expects_dispatch = False
                fresh = await submit(client, input="Next question", turn_id="next-turn")
                assert fresh.status == 202
                fresh_id = (await fresh.json())["run_id"]
                stream = await client.get(f"/v1/runs/{fresh_id}/events", headers=auth)
                assert frames(await asyncio.wait_for(stream.text(), 7))[-1]["type"] == "response.completed"
                assert _request_tool_pairs(requests[-1], resume_mode)[1]["paused-call"] == output
                assert dispatches == [(identity["turn_id"], run_id)]
                assert state.calls == before
                return

            if scenario.startswith("cold-"):
                history_path = f"/api/sessions/{identity['session_id']}/messages"
                checkpoint_path = f"/api/sessions/{identity['session_id']}/approval-pause"
                exported = await client.get(checkpoint_path, headers=auth)
                assert exported.status == 200, await exported.text()
                checkpoint = await exported.json()
                assert checkpoint["turn_id"] == identity["turn_id"]
                assert set(checkpoint) == {"turn_id", "approvals", "deferred_call_ids"}
                prefix = []
                if overflow:
                    prefix = [
                        {"role": role, "content": f"Earlier {index} " + ("history " * 512)}
                        for index in range(6) for role in ("user",)
                    ]
                if scenario == "cold-steer-delivered":
                    prefix.append({
                        "role": "assistant", "turnId": "earlier-turn", "turnStatus": "completed",
                        "events": [{"type": "omnio.steer", "steer_id": approved_steer["id"], "text": steer_text}],
                    })
                seed = cold_seed(checkpoint, events, prefix=prefix)
                assert tool_ids(seed["messages"]) == sibling_ids
                for row in seed["messages"]:
                    if row["role"] == "tool":
                        assert "output not retained" in row["content"]
                client = await open_gateway(clients, "cold")
                missing = await submit(client, approval_resume=payload, **child)
                assert missing.status == 409, await missing.text()
                import copy

                bad = copy.deepcopy(seed)
                marker = next(row["display_metadata"]["_omnio_approval_pause"] for row in bad["messages"]
                              if "_omnio_approval_pause" in row.get("display_metadata", {}))
                marker["approvals"][0]["call_id"] = "wrong-call"
                malformed = await client.put(history_path, headers=auth, json=bad)
                assert malformed.status == 400, await malformed.text()
                for _ in range(2):
                    installed = await client.put(history_path, headers=auth, json=seed)
                    assert installed.status == 200, await installed.text()
                persisted = db.get_messages_as_conversation(identity["session_id"])
                assert tool_ids(persisted) == sibling_ids
                from agent.agent_runtime_helpers import repair_message_sequence, sanitize_api_messages, sanitize_tool_call_arguments

                assert agents[0].context_compressor.compress(persisted, force=True) is persisted
                assert repair_message_sequence(None, persisted) == 0
                assert sanitize_tool_call_arguments(persisted) == 0
                with pytest.raises(ValueError, match="before provider repair"):
                    sanitize_api_messages(persisted)
                assert tool_ids(persisted) == sibling_ids
                blocked = await submit(client, input="new user message", turn_id="next-turn")
                assert blocked.status == 409, await blocked.text()

            if allow_resume:
                assert not state.executions
                state.decisions["paused-call"] = "once"
                if ordered:
                    state.decisions["deferred-write"] = "standing"
                    wrong_order = await submit(client, approval_resume=payload, **child, deferred_call_ids=[])
                    assert wrong_order.status == 409, await wrong_order.text()
                lost_replies = {"allow-already-started": 1, "allow-replies-exhausted": 2}.get(scenario, 0)
                state.drop_replies["retry"] = lost_replies
                submitted = await submit(client, approval_resume=payload, **child)
                assert submitted.status == 202, await submitted.text()
                child_run = (await submitted.json())["run_id"]
                stream = await client.get(f"/v1/runs/{child_run}/events", headers=auth)
                events = await finish_stream(client, stream, child_run)
                dispatched = [params for _, params in state.calls[len(before):]]
                resent = [params for params in dispatched if params["_meta"]["omnia/toolCallId"] == "paused-call"]
                assert len(resent) == min(lost_replies + 1, 2)
                original = next(params for _, params in before if params["name"] == "write")
                assert all(params["arguments"] == original["arguments"] for params in resent)
                assert all(params["requestState"] == APPROVAL_ID for params in resent)
                assert all(params["_meta"]["omnia/originTurnId"] == child["turn_id"] for params in resent)
                expected_executions = ["paused-call", "deferred-write"] if ordered else ["paused-call"]
                assert state.executions == expected_executions
                assert [params["_meta"]["omnia/toolCallId"] for params in dispatched] == [
                    *["paused-call"] * len(resent), *expected_executions[1:],
                ]
                rows = db.get_messages(identity["session_id"])
                results = [row["content"] for row in rows if row["tool_call_id"] == "paused-call"]
                if scenario == "allow-replies-exhausted":
                    assert events[-1]["type"] == "response.paused"
                    assert results == [] and len(requests) == 1
                    assert not any(event["type"] == "response.omnio.interaction" for event in events)
                    repeated = await submit(client, approval_resume=payload, **child)
                    assert (await repeated.json())["run_id"] == child_run
                    assert len(state.calls) == len(before) + 2
                    checkpoint = await client.get(f"{session_path}/approval-pause", headers=auth)
                    assert (await checkpoint.json())["turn_id"] == child["turn_id"]
                    resumed_again = await submit(
                        client, approval_resume=payload, turn_id="grandchild-turn",
                        predecessor_turn_id=child["turn_id"],
                    )
                    assert resumed_again.status == 202, await resumed_again.text()
                    again = (await resumed_again.json())["run_id"]
                    stream = await client.get(f"/v1/runs/{again}/events", headers=auth)
                    terminal = frames(await asyncio.wait_for(stream.text(), 7))[-1]
                    assert terminal["type"] == "response.completed"
                    assert len(state.calls) == len(before) + 3
                    assert state.executions == ["paused-call"]
                    assert ALREADY_STARTED in _request_tool_pairs(requests[-1], resume_mode)[1]["paused-call"]
                    return
                assert events[-1]["type"] == "response.completed"
                assert len(requests) == 2
                result, = results
                if scenario == "allow-already-started":
                    assert ALREADY_STARTED in result
                elif "transformed" in scenario:
                    assert result.encode() == b'CANON:stable:{"result": "ran"}'
                else:
                    assert json.loads(result) == {"result": "ran"}
                assert _request_tool_pairs(requests[-1], resume_mode)[1]["paused-call"].encode() == result.encode()
                if scenario.startswith("cold-"):
                    assert "output not retained" in _request_tool_pairs(requests[-1], resume_mode)[1]["read-1"]
                repeated = await submit(client, approval_resume=payload, **child)
                assert (await repeated.json())["run_id"] == child_run
                assert state.executions == expected_executions
                return

            if scenario in {"reservation-crash", "reservation-before-commit"}:
                reservation_io = adapter._run_reservation_io

                async def lose_process_after_reservation(profile, method, *args, **kwargs):
                    if method == "reserve" and scenario == "reservation-before-commit":
                        raise RuntimeError("Injected loss before reservation")
                    result = await reservation_io(profile, method, *args, **kwargs)
                    if method == "reserve":
                        raise RuntimeError("Injected loss after durable reservation")
                    return result

                monkeypatch.setattr(adapter, "_run_reservation_io", lose_process_after_reservation)
                lost = await submit(client, approval_resume=payload, **child)
                assert lost.status == 500, await lost.text()
                persisted = adapter._run_idempotency.get(child["turn_id"])
                if scenario == "reservation-crash":
                    assert persisted.status == "queued"
                else:
                    assert persisted is None
                assert len(requests) == len(builds) == 1
                assert not [row for row in db.get_messages(identity["session_id"])
                            if row["tool_call_id"] == "paused-call"]
                client = await open_gateway(clients, "warm")

            stale = await submit(client, approval_resume=payload, **{**child, "predecessor_turn_id": "wrong-parent"})
            assert stale.status == 409, await stale.text()
            no_auth = await client.post("/v1/runs", json={
                **identity, **child, "approval_resume": payload,
            })
            assert no_auth.status == 401, await no_auth.text()
            wrong_call = await submit(client, approval_resume={**payload, "call_id": "read-1"}, **child)
            assert wrong_call.status == 409, await wrong_call.text()
            if scenario == "stop-before-first-model":
                submitted = await submit(client, approval_resume=payload, **child)
                assert submitted.status == 202
                child_id = (await submitted.json())["run_id"]
                try:
                    await asyncio.wait_for(child_before_model.wait(), 5)
                    assert [row["content"] for row in db.get_messages(identity["session_id"])
                            if row["tool_call_id"] == "paused-call"] == [output]
                    stopped = await omnia.post(f"/test/turns/{child['turn_id']}/stop")
                    assert stopped.status == 204
                finally:
                    release_claim_reply.set()
                stream = await client.get(f"/v1/runs/{child_id}/events", headers=auth)
                terminal = frames(await asyncio.wait_for(stream.text(), 7))[-1]
                assert terminal["response"]["incomplete_details"]["reason"] == "cancelled"
                assert len(requests) == 1 and state.calls == before
                return

            if scenario in {"child-claim-reply-lost", "delayed-child-claim-after-stop", "post-claim-crash"}:
                class ProcessLost(BaseException):
                    pass

                if scenario == "post-claim-crash":
                    async def lose_process_after_remote_claim(*_args, **_kwargs):
                        assert child["turn_id"] in authorized_turns
                        raise ProcessLost()

                    monkeypatch.setattr(adapter, "_commit_approval_resume", lose_process_after_remote_claim)
                response = await submit(client, approval_resume=payload, **child)
                assert response.status == 202, await response.text()
                child_run = (await response.json())["run_id"]
                checkpoint_path = f"{session_path}/approval-pause"
                if scenario == "post-claim-crash":
                    worker = adapter._active_run_tasks[child_run]
                    with pytest.raises(ProcessLost):
                        await asyncio.wait_for(worker, 5)
                    client = await open_gateway(clients, "warm")
                    repeated = await submit(client, approval_resume=payload, **child)
                    assert await repeated.json() == {"run_id": child_run, "status": "failed", "idempotent": True}
                else:
                    await asyncio.wait_for(child_claim_received.wait(), 5)
                    assert child["turn_id"] in authorized_turns
                    assert not [row for row in db.get_messages(identity["session_id"])
                                if row["tool_call_id"] == "paused-call"]
                    if scenario == "delayed-child-claim-after-stop":
                        competing = await submit(client, approval_resume=payload, **{**child, "turn_id": "competing-child"})
                        assert competing.status == 409
                        assert (await competing.json())["error"]["code"] == "session_execution_active"
                        committed = await omnia.post(f"/test/turns/{child['turn_id']}/stop")
                        assert committed.status == 204
                        release_claim_reply.set()
                    stream = await client.get(f"/v1/runs/{child_run}/events", headers=auth)
                    terminal = frames(await asyncio.wait_for(stream.text(), 7))[-1]
                    if scenario == "delayed-child-claim-after-stop":
                        assert terminal["type"] == "response.incomplete"
                        status = await client.get(f"/v1/runs/{child_run}", headers=auth)
                        assert (await status.json())["status"] == "cancelled"
                        fenced = await client.post(f"/v1/turns/{child['turn_id']}/stop", headers=auth,
                                                   json={"session_id": identity["session_id"]})
                        assert fenced.status == 200 and (await fenced.json())["status"] == "fenced"
                    else:
                        assert terminal["response"]["error"]["code"] == "approval_dispatch_not_authorized"
                        release_claim_reply.set()
                        status = await client.get(f"/v1/runs/{child_run}", headers=auth)
                        assert (await status.json())["failure_reason"] == "approval_dispatch_not_authorized"
                assert len(agents) == len(requests) == 1 and state.calls == before
                assert dispatches == [(identity["turn_id"], run_id), (child["turn_id"], child_run)]
                exported = await client.get(checkpoint_path, headers=auth)
                assert exported.status == 200, await exported.text()
                assert not [row for row in db.get_messages(identity["session_id"])
                            if row["tool_call_id"] == "paused-call"]
                if scenario == "delayed-child-claim-after-stop":
                    retried_stop = await client.post(f"/v1/turns/{child['turn_id']}/stop", headers=auth,
                                                     json={"session_id": identity["session_id"]})
                    assert await retried_stop.json() == await fenced.json()
                    assert await close_then_next_message(client, await exported.json(), output) == output
                else:
                    replacement = await submit(client, approval_resume=payload, **{**child, "turn_id": "replacement-child"})
                    assert replacement.status == 202, await replacement.text()
                    replacement_id = (await replacement.json())["run_id"]
                    stream = await client.get(f"/v1/runs/{replacement_id}/events", headers=auth)
                    assert frames(await asyncio.wait_for(stream.text(), 7))[-1]["type"] == "response.completed"
                    assert _request_tool_pairs(requests[-1], resume_mode)[1]["paused-call"] == output
                return

            if scenario in {"omnia-stop-before-child-claim", "ambiguous-child-claim"}:
                worker_at_claim = asyncio.Event()
                release_worker = asyncio.Event()
                reservation_io = adapter._run_reservation_io

                async def hold_before_dispatch(profile, method, *args, **kwargs):
                    if method == "claim_queued_run":
                        worker_at_claim.set()
                        await release_worker.wait()
                    return await reservation_io(profile, method, *args, **kwargs)

                monkeypatch.setattr(adapter, "_run_reservation_io", hold_before_dispatch)
                response = await submit(client, approval_resume=payload, **child)
                assert response.status == 202, await response.text()
                child_id = (await response.json())["run_id"]
                try:
                    await asyncio.wait_for(worker_at_claim.wait(), 5)
                    open_batch = await client.get(f"{session_path}/approval-pause", headers=auth)
                    assert open_batch.status == 200
                    checkpoint = await open_batch.json()
                    assert not [row for row in db.get_messages(identity["session_id"])
                                if row["tool_call_id"] == "paused-call"]
                    if scenario == "omnia-stop-before-child-claim":
                        stopped = await omnia.post(f"/test/turns/{child['turn_id']}/stop")
                        assert stopped.status == 204
                finally:
                    release_worker.set()
                stream = await client.get(f"/v1/runs/{child_id}/events", headers=auth)
                failed = frames(await asyncio.wait_for(stream.text(), 7))[-1]
                assert failed["type"] == "response.failed"
                assert failed["response"]["error"]["code"] == "approval_dispatch_not_authorized"
                assert dispatches == [(identity["turn_id"], run_id), (child["turn_id"], child_id)]
                assert len(agents) == len(requests) == len(builds) == 1
                status = await client.get(f"/v1/runs/{child_id}", headers=auth)
                assert (await status.json())["failure_reason"] == "approval_dispatch_not_authorized"
                open_batch = await client.get(f"{session_path}/approval-pause", headers=auth)
                assert await open_batch.json() == checkpoint
                assert not [row for row in db.get_messages(identity["session_id"])
                            if row["tool_call_id"] == "paused-call"]
                if scenario == "omnia-stop-before-child-claim":
                    assert await close_then_next_message(client, checkpoint, output) == output
                else:
                    replacement = await submit(client, approval_resume=payload, **{**child, "turn_id": "replacement-child"})
                    assert replacement.status == 202, await replacement.text()
                    replacement_id = (await replacement.json())["run_id"]
                    replacement_stream = await client.get(f"/v1/runs/{replacement_id}/events", headers=auth)
                    assert frames(await asyncio.wait_for(replacement_stream.text(), 7))[-1]["type"] == "response.completed"
                assert state.calls == before
                return

            if scenario == "claimed-restart":
                reservation_io = adapter._run_reservation_io

                class ProcessLost(BaseException):
                    pass

                async def lose_process_after_claim(profile, method, *args, **kwargs):
                    result = await reservation_io(profile, method, *args, **kwargs)
                    if method == "claim_queued_run":
                        assert result
                        raise ProcessLost()
                    return result

                monkeypatch.setattr(adapter, "_run_reservation_io", lose_process_after_claim)
                response = await submit(client, approval_resume=payload, **child)
                assert response.status == 202, await response.text()
                child_id = (await response.json())["run_id"]
                worker = adapter._active_run_tasks[child_id]
                with pytest.raises(ProcessLost):
                    await worker
                client = await open_gateway(clients, "warm")
                retry = await submit(client, approval_resume=payload, **child)
                assert retry.status == 202
                assert await retry.json() == {"run_id": child_id, "status": "failed", "idempotent": True}
                assert len(requests) == 1
                assert state.calls == before
                assert [row["content"] for row in db.get_messages(identity["session_id"])
                        if row["tool_call_id"] == "paused-call"] == []
                return

            if stop_during_model or scenario in {"stop-before-child", "stop-after-child", "stop-claimed"}:
                stop_path = f"/v1/turns/{child['turn_id']}/stop"
                stop_body = {"session_id": identity["session_id"]}
                active_id = None
                if scenario != "stop-before-child":
                    claim_ready = asyncio.Event()
                    release_claim = asyncio.Event()
                    reservation_io = adapter._run_reservation_io

                    async def hold_claim(profile, method, *args, **kwargs):
                        if method != "claim_queued_run":
                            return await reservation_io(profile, method, *args, **kwargs)
                        if scenario == "stop-claimed":
                            claimed = await reservation_io(profile, method, *args, **kwargs)
                        claim_ready.set()
                        await release_claim.wait()
                        if scenario == "stop-claimed":
                            return claimed
                        return await reservation_io(profile, method, *args, **kwargs)

                    if not stop_during_model:
                        monkeypatch.setattr(adapter, "_run_reservation_io", hold_claim)
                    if scenario == "stop-after-deferred-result":
                        state.decisions["deferred-write"] = "once"
                    child_response = await submit(client, approval_resume=payload, **child)
                    assert child_response.status == 202, await child_response.text()
                    active_id = (await child_response.json())["run_id"]
                    if stop_during_model:
                        assert await asyncio.to_thread(provider_started.wait, 5)
                    else:
                        await asyncio.wait_for(claim_ready.wait(), 5)
                try:
                    stopped = await client.post(stop_path, headers=auth, json=stop_body)
                    assert stopped.status == 200, await stopped.text()
                    verdict = await stopped.json()
                    assert verdict == {**stop_body, "turn_id": child["turn_id"], "status": "fenced", "run_id": active_id}
                finally:
                    if active_id is not None:
                        release_claim.set()
                        release_provider.set()
                if active_id is not None:
                    stream = await client.get(f"/v1/runs/{active_id}/events", headers=auth)
                    assert frames(await asyncio.wait_for(stream.text(), 7))[-1]["type"] == "response.incomplete"
                    halted = await client.get(f"/v1/runs/{active_id}", headers=auth)
                    assert (await halted.json())["status"] == "cancelled"
                client = await open_gateway(clients, "warm")
                replay = await client.post(stop_path, headers=auth, json=stop_body)
                assert replay.status == 200 and await replay.json() == verdict
                conflict = await client.post(stop_path, headers=auth, json={"session_id": "wrong-session"})
                assert conflict.status == 409, await conflict.text()
                delayed = await submit(client, approval_resume=payload, **child)
                assert delayed.status == 409 and (await delayed.json())["error"]["code"] == "turn_stopped"
                assert len(requests) == len(builds) == (2 if stop_during_model else 1)
                if scenario == "stop-after-deferred-result":
                    assert state.executions == ["deferred-write"]
                    assert [params["_meta"]["omnia/toolCallId"] for _, params in state.calls[len(before):]] == [
                        "deferred-write", "deferred-write",
                    ]
                else:
                    assert state.calls == before
                target_rows = [row for row in db.get_messages(identity["session_id"]) if row["tool_call_id"] == "paused-call"]
                assert [row["content"] for row in target_rows] == ([output] if stop_during_model else [])
                open_batch = await client.get(f"{session_path}/approval-pause", headers=auth)
                assert open_batch.status == 200, await open_batch.text()
                assert await close_then_next_message(client, await open_batch.json(), output) == output
                assert [row["content"] for row in db.get_messages(identity["session_id"])
                        if row["tool_call_id"] == "paused-call"] == [output]
                return

            if overflow:
                note_gate = asyncio.Event()
                claim_ready = asyncio.Event()
                reservation_io = adapter._run_reservation_io

                async def hold_for_note(profile, method, *args, **kwargs):
                    if method == "claim_queued_run":
                        claim_ready.set()
                        await note_gate.wait()
                    return await reservation_io(profile, method, *args, **kwargs)

                monkeypatch.setattr(adapter, "_run_reservation_io", hold_for_note)
            response, duplicate = await asyncio.gather(*[
                submit(client, approval_resume=payload, **child) for _ in range(2)
            ])
            assert response.status == duplicate.status == 202
            resumed_id = (await response.json())["run_id"]
            assert (await duplicate.json())["run_id"] == resumed_id
            assert resumed_id != run_id
            if overflow:
                try:
                    await asyncio.wait_for(claim_ready.wait(), 5)
                    note = {"id": "resume-note", "text": "Records are in UTC"}
                    for _ in range(2):
                        posted = await client.post(
                            f"/v1/runs/{resumed_id}/steer", headers=auth, json={"notes": [note]},
                        )
                        assert posted.status == 200, await posted.text()
                finally:
                    note_gate.set()
            if scenario == "reservation-crash":
                assert resumed_id == persisted.run_id
            resumed = await client.get(f"/v1/runs/{resumed_id}/events", headers=auth)
            resume_events = await finish_stream(client, resumed, resumed_id)
            if ordered:
                assert resume_events[-1]["type"] == "response.paused", resume_events[-1]
                assert resume_events[-1]["approvals"] == [
                    {"call_id": "deferred-write", "approval_id": "approval-deferred-write"},
                ]
                assert len(requests) == len(builds) == 1
                assert [params["_meta"]["omnia/toolCallId"] for _, params in state.calls[len(before):]] == [
                    "deferred-write", "deferred-write",
                ]
                before = list(state.calls)
                resolved = await submit(
                    client, approval_resume={
                        "approval_id": "approval-deferred-write", "call_id": "deferred-write", "output": output,
                    }, turn_id="grandchild-turn", predecessor_turn_id=child["turn_id"], deferred_call_ids=[],
                )
                assert resolved.status == 202, await resolved.text()
                second_id = (await resolved.json())["run_id"]
                second = await client.get(f"/v1/runs/{second_id}/events", headers=auth)
                resume_events = frames(await asyncio.wait_for(second.text(), 7))
                assert dispatches == [
                    (identity["turn_id"], run_id), (child["turn_id"], resumed_id),
                    ("grandchild-turn", second_id),
                ]
                sibling_ids.add("deferred-write")
            assert resume_events[-1]["type"] == "response.completed", resume_events[-1]
            retry = await submit(client, approval_resume=payload, **child)
            assert retry.status == 202, await retry.text()
            assert (await retry.json())["run_id"] == resumed_id
            assert dispatches[:2] == [(identity["turn_id"], run_id), (child["turn_id"], resumed_id)]
            assert dispatches.count((child["turn_id"], resumed_id)) == 1
            conflict = await submit(client, approval_resume={**payload, "output": "wrong"}, **child)
            assert conflict.status == 409, await conflict.text()
            assert state.calls == before
            assert len(requests) == (3 if overflow or scenario == "transport-retry" else 2)
            durable = db.get_messages(identity["session_id"])
            users = [row["content"] for row in durable if row["role"] == "user"]
            assert users.count("Run these calls") == 1
            if scenario == "steer-during-park":
                assert steer_text not in json.dumps(requests[-1])
            if steer_case:
                assert sum(steer_text in text for text in users) == 1
                assert json.dumps(requests[-1]).count(steer_text) == 1
                provider_rows = builds[-1]
                result_index = next(i for i, row in enumerate(provider_rows) if row.get("tool_call_id") == "paused-call")
                steer_index = next(i for i, row in enumerate(provider_rows) if steer_text in str(row.get("content", "")))
                if scenario == "cold-steer-delivered":
                    assert steer_index < result_index
                else:
                    assert result_index < steer_index
                changed = await submit(client, approval_resume=payload, **{
                    **child, "approval_resume_steer": {"id": "browser-steer-id", "text": "changed"},
                })
                assert changed.status == 409, await changed.text()
            if overflow:
                assert [event["type"] for event in resume_events].count("response.omnio.context_notes") == 1
                assert json.dumps(requests[-1]).count("Records are in UTC") == 1
                assert len(json.dumps(requests[-1])) < len(json.dumps(requests[-2]))
                assert _request_tool_pairs(requests[-2], resume_mode) == _request_tool_pairs(requests[-1], resume_mode)
            result_rows = [row["content"] for row in durable if row["tool_call_id"] == "paused-call"]
            result, = result_rows
            assert result == payload["output"]
            if not overflow:
                assert [
                    row["content"] for row in json.loads(snapshot.read_text())["messages"]
                    if row.get("tool_call_id") == "paused-call"
                ] == [result]
            assert _request_tool_pairs(requests[-1], resume_mode) == (
                [call_id for _, call_id in calls],
                {row["tool_call_id"]: row["content"] for row in durable if row["role"] == "tool"},
            )
