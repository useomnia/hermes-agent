"""Exercise connector approvals over the real MCP HTTP client."""

import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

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


def _challenge(call_id):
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
    server_state = SimpleNamespace(calls=[], repeats=0, response=None, legacy=False, rolled_back=False)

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
                elif "inputResponses" not in params or server_state.repeats:
                    if "inputResponses" in params:
                        server_state.repeats -= 1
                    result = _challenge(params["_meta"]["omnia/toolCallId"])
                else:
                    action = params["inputResponses"]["omnia_approval"]["action"]
                    result = (
                        _tool_result("ran") if action == "accept"
                        else _tool_result("The user denied this action.", error=True)
                    )
            else:
                raise AssertionError(f"Unexpected MCP method {method}")
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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


def _invoke(tool=WRITE_TOOL, call_id="write-call"):
    from model_tools import handle_function_call

    session = tool_approval.set_current_tool_approval_session_key(SESSION)
    surface = tool_approval.set_current_tool_approval_surface_key(SURFACE)
    origin = set_session_vars(origin_turn_id="turn", origin_conversation_id=SESSION)
    try:
        return json.loads(handle_function_call(tool, ARGS, tool_call_id=call_id))
    finally:
        clear_session_vars(origin)
        tool_approval.reset_current_tool_approval_surface_key(surface)
        tool_approval.reset_current_tool_approval_session_key(session)


def _reply(scope):
    return tool_approval.resolve_tool_approval(
        SESSION, WRITE_TOOL, scope, "write-call", surface_key=SURFACE,
    )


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
        assert _reply(scope)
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


@pytest.mark.parametrize("repeats", [1, 100])
def test_repeated_rounds_keep_one_card_and_stop_at_limit(connectors, repeats):
    state, start, events = connectors
    state.repeats = repeats
    start()
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        assert events.get(timeout=3)["interaction"]["approval"]["approval_id"] == APPROVAL_ID
        assert _reply("once")
        result = call.result(timeout=4)

    if repeats == 1:
        assert result == {"result": "ran"}
        assert len(state.calls) == 3
    else:
        assert result == {"error": "MCP tool exceeded the approval round limit"}
        assert len(state.calls) == 11
    for _, retry in state.calls[1:]:
        assert retry["inputResponses"] == {"omnia_approval": {"action": "accept"}}
        assert retry["requestState"] == APPROVAL_ID
        assert retry["_meta"]["omnia/toolCallId"] == "write-call"
    assert events.get(timeout=1)["completed"] is True
    assert events.empty()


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
            _reply("once")
        assert write.result(timeout=3) == {"result": "ran"}


def test_approval_outlives_rpc_timeout(connectors):
    _, start, events = connectors
    start(timeout=2)
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        events.get(timeout=3)
        try:
            with pytest.raises(TimeoutError):
                call.result(timeout=2.1)
        finally:
            _reply("once")
        assert call.result(timeout=3) == {"result": "ran"}


def test_expired_approval_keeps_the_call_open(connectors, monkeypatch):
    state, start, events = connectors
    start()
    monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 0)
    assert _invoke()["status"] == "approval_no_response"
    assert events.get(timeout=1)["status"] == "running"
    assert events.get(timeout=1)["interaction"] == {"timed_out": True}
    assert len(state.calls) == 1
    assert not _reply("once")


@pytest.mark.parametrize("trigger", ["steer", "stop", "skip"])
def test_supersession_has_no_answer_or_retry(connectors, trigger):
    state, start, events = connectors
    start()
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    agent = SimpleNamespace(_has_pending_steer=lambda: True, interrupt=lambda _message: None)
    adapter._active_run_agents[SURFACE] = agent
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        events.get(timeout=3)
        try:
            if trigger == "steer":
                assert adapter._supersede_steered_question(SURFACE, agent)
            elif trigger == "stop":
                assert adapter._interrupt_run(SURFACE, "Stop requested via API")
            else:
                assert _reply("skip")
            assert not _reply("once")
            assert call.result(timeout=3)["status"] == "approval_skipped"
        finally:
            _reply("skip")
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
