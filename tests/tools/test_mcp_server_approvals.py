"""Exercise connector approvals over the real MCP HTTP client."""

import json
import queue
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


def _tool_result(text, *, error=False):
    return {
        "resultType": "complete",
        "content": [{"type": "text", "text": text}],
        "isError": error,
    }


def _challenge(call_id, scopes=("once", "always")):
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
                            "approvalId": APPROVAL_ID,
                            "toolCallId": call_id,
                            "scopes": list(scopes),
                        }
                    },
                },
            }
        },
        "requestState": APPROVAL_ID,
    }


@pytest.fixture
def connectors(monkeypatch):
    if not hasattr(mcp_tool.ClientSession, "discover"):
        pytest.skip("server-enforced approval requires the pinned MCP 2.x SDK")
    monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 10)
    server_state = SimpleNamespace(
        calls=[], decisions={}, scopes=("once", "always"), read_arrived=threading.Event(),
        response=None, reply_gate=None, legacy=False, rolled_back=False,
    )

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
                if server_state.rolled_back:
                    self.send_error(404)
                    return
                if server_state.legacy or params["name"] == "read":
                    result = _tool_result("ran")
                elif server_state.response is not None:
                    result = server_state.response
                else:
                    call_id = params["_meta"]["omnia/toolCallId"]
                    # Only the server's record decides. The relay and the
                    # advisory inputResponses never update this mapping.
                    decision = server_state.decisions.get(call_id)
                    if decision is None or "requestState" not in params:
                        result = _challenge(call_id, server_state.scopes)
                    elif decision == "superseded":
                        result = _tool_result("The user moved on.", error=True)
                    else:
                        if server_state.reply_gate is not None:
                            server_state.reply_gate.wait(timeout=8)
                        result = (
                            _tool_result("The user denied this action.", error=True)
                            if decision == "deny" else _tool_result("ran")
                        )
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
def test_one_reconcile_recovers_a_recorded_decision_when_relay_is_lost(
    connectors, monkeypatch, decision,
):
    state, start, events = connectors
    start()
    monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 1)
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        events.get(timeout=3)
        state.decisions["write-call"] = decision
        expected = (
            {"result": "ran"} if decision == "once"
            else {"error": "The user denied this action."}
        )
        assert call.result(timeout=3) == expected
    (_, first), (_, reconcile) = state.calls
    assert reconcile == {**first, "requestState": APPROVAL_ID}
    assert events.get(timeout=1)["interaction"] == {"timed_out": False}
    assert events.empty()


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
    ("trigger", "recorded", "expected", "timed_out"),
    [
        ("steer", "once", {"result": "ran"}, False),
        ("steer", "superseded", {"error": "The user moved on."}, False),
        ("steer", None, None, True),
        ("skip", "superseded", {"error": "The user moved on."}, False),
        ("surface_closed", "once", {"result": "ran"}, False),
    ],
)
def test_local_supersession_reconciles_once_with_omnia(
    connectors, batch_agent, trigger, recorded, expected, timed_out,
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
    if timed_out:
        assert result["status"] == "approval_no_response"
    else:
        assert result == expected

    (_, first), (_, reconcile) = state.calls
    assert reconcile == {**first, "requestState": APPROVAL_ID}
    assert events.get(timeout=1)["interaction"] == {"timed_out": timed_out}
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
        "timed_out": False, "disposition": "supersede",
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


def _invoke_batch(agent, calls):
    tool_calls = [
        SimpleNamespace(
            id=call_id, type="function",
            function=SimpleNamespace(name=tool, arguments=json.dumps(ARGS)),
        )
        for tool, call_id in calls
    ]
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
    with ThreadPoolExecutor(max_workers=1) as workers:
        batch = workers.submit(_invoke_batch, batch_agent, calls)
        try:
            events.get(timeout=3)
            with pytest.raises(TimeoutError):
                batch.result(timeout=2.1)
            assert _record_and_reply(state, "once")
            result = batch.result(timeout=3.5)
        finally:
            state.reply_gate.set()

    assert result["read-call"] == {"result": "ran"}
    write_result = str(result["write-call"])
    assert "timed out after 2.0s" in write_result or "MCP call interrupted" in write_result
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
