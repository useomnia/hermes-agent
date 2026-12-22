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
ALREADY_STARTED = "This action already started. Its outcome is unknown."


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
        calls=[], run_headers=[], decisions={}, scopes=("once", "always"), read_arrived=threading.Event(),
        response=None, reply_gate=None, legacy=False, rolled_back=False,
        approval_ids={}, drop_replies={}, call_status=None, pending_reply_gate=None,
        awaiting_pending_reply=threading.Event(), omit_outcome=False,
        executions=[], awaiting_admitted_reply=threading.Event(), hold_reconcile=False,
        reconcile_failures=0, answer_failures=0, hold_initial=False,
        already_started_error=ALREADY_STARTED, answer_payload=None,
    )
    admission_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = request["method"]
            server_state.run_headers.append((method, self.headers.get("X-Hermes-Run-Reference")))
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
                if server_state.call_status is not None:
                    self.send_error(server_state.call_status)
                    return
                if (
                    server_state.reconcile_failures
                    and "requestState" in params
                    and "inputResponses" not in params
                ):
                    server_state.reconcile_failures -= 1
                    self.send_error(502)
                    return
                if server_state.answer_failures and "inputResponses" in params:
                    server_state.answer_failures -= 1
                    self.send_error(502)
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
                        (server_state.hold_initial and "requestState" not in params)
                        or "inputResponses" in params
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
                    else:
                        with admission_lock:
                            already_started = call_id in server_state.executions
                            if not already_started:
                                server_state.executions.append(call_id)
                        if not already_started and server_state.reply_gate is not None:
                            server_state.awaiting_admitted_reply.set()
                            server_state.reply_gate.wait(timeout=8)
                        result = _tool_result(
                            server_state.already_started_error if already_started else "ran",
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
            content_type = "application/json"
            if server_state.answer_payload and "inputResponses" in params:
                content_type, body = server_state.answer_payload
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return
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

        def start(*, timeout=2, legacy=False, private=False, relay=False):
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
            if relay:
                config.update(tool_relay=1, server_ui=True)
            if private:
                config["private_run_context"] = True
                monkeypatch.setattr(mcp_tool, "_load_mcp_config", lambda: {"connectors": config})
                return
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
        event = events.get(timeout=3)
        approval = event["interaction"]["approval"]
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

    assert event["pending_call"] == {"tool": WRITE_TOOL, "arguments": ARGS}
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
        result = call.result(timeout=3)

    if decision == "deny":
        assert result == {"error": "The user denied this action."}
    elif drop_reconcile:
        assert result["outcome_uncertain"] is True
        assert "before re-invoking it" in result["error"]
    else:
        assert result == {"result": "ran"}
    _, first = state.calls[0]
    assert [params for _, params in state.calls[1:]] == [
        {**first, "requestState": APPROVAL_ID},
    ] * (2 if drop_reconcile else 1)
    assert events.get(timeout=1)["interaction"] == {"timed_out": False, "answered": decision}
    assert events.empty()
    assert state.executions == (["write-call"] if decision == "once" else [])


@pytest.mark.parametrize("decision", ["once", "deny", None])
def test_resumed_server_approval_sends_its_record_without_another_card(connectors, decision):
    state, start, events = connectors
    start()
    state.approval_ids["write-call"] = APPROVAL_ID
    if decision:
        state.decisions["write-call"] = decision
    token = tool_approval.set_continuation_server_approvals({"write-call": APPROVAL_ID})
    try:
        result = _invoke()
    finally:
        tool_approval.reset_continuation_server_approvals(token)

    expected = {
        "once": {"result": "ran"},
        "deny": {"error": "The user denied this action."},
        None: {"error": "The saved approval did not authorize this call."},
    }
    assert result == expected[decision]
    assert len(state.calls) == 1
    _, params = state.calls[0]
    assert params["requestState"] == APPROVAL_ID
    assert "inputResponses" not in params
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


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, "once", "deny"])
async def test_failed_resend_leaves_the_call_open(
    connectors, batch_agent, monkeypatch, answer,
):
    state, start, _ = connectors
    start()
    if answer is None:
        state.reconcile_failures = 2
        monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 0)
    else:
        # Omnia recorded the answer, but Hermes never delivered the resend.
        state.answer_failures = 2
        state.decisions["write-call"] = answer
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._active_run_agents[SURFACE] = batch_agent
    progress = []

    def record(_type, **event):
        progress.append(event)
        if answer is not None and event.get("status") == "running":
            assert _reply(answer)

    token = adapter._register_run_tool_approval_surface(
        SURFACE, SESSION, asyncio.get_running_loop(), record, ("write-call",), set(),
    )
    try:
        result = await asyncio.wait_for(asyncio.to_thread(_invoke), 4)
    finally:
        if token is not None:
            tool_approval.unregister_tool_approval_notify(SURFACE, token)

    (_, first), (_, resend), (_, retry) = state.calls
    assert retry == resend
    assert resend["requestState"] == APPROVAL_ID
    assert {k: v for k, v in resend.items() if k not in ("requestState", "inputResponses")} == first
    assert result["outcome_uncertain"] is True
    assert progress[-1]["interaction"] == {"timed_out": True}
    assert batch_agent._interrupt_requested
    assert batch_agent._omnio_skip_persist_tool_call_ids == {"write-call"}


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
            # Omnia ran the write but its reply never arrived, so the card stays unresolved.
            assert events.get(timeout=1)["interaction"] == {"timed_out": True}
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


@pytest.mark.parametrize(
    ("dropped_leg", "already_started_error"),
    [
        ("initial", ALREADY_STARTED),
        ("retry", ALREADY_STARTED),
        ("retry", "Duplicate call"),
        (None, ALREADY_STARTED),
    ],
)
def test_transport_resend_preserves_the_approval_and_emits_one_card(
    connectors, dropped_leg, already_started_error,
):
    state, start, events = connectors
    state.already_started_error = already_started_error
    if dropped_leg is not None:
        state.drop_replies[dropped_leg] = 1
    start()
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        interaction = events.get(timeout=3)["interaction"]
        assert interaction["approval"]["approval_id"] == state.approval_ids["write-call"]
        if dropped_leg is None:
            state.executions.append("write-call")
        assert _record_and_reply(state, "always")
        result = call.result(timeout=3)

    if dropped_leg == "initial":
        assert result == {"result": "ran"}
    else:
        assert result["outcome_uncertain"] is True
        assert "before re-invoking it" in result["error"]

    _, first = state.calls[0]
    _, retry = state.calls[-1]
    assert len(state.calls) == (2 if dropped_leg is None else 3)
    if dropped_leg == "initial":
        assert state.calls[0] == state.calls[1]
    elif dropped_leg == "retry":
        assert state.calls[1] == state.calls[2]
    assert retry == {
        **first, "requestState": APPROVAL_ID,
        "inputResponses": {"omnia_approval": {"action": "accept"}},
    }
    assert state.executions == ["write-call"]
    assert state.approval_ids == {"write-call": APPROVAL_ID}
    assert events.get(timeout=1)["interaction"]["answered"] == "always"
    assert events.empty()


@pytest.mark.parametrize("first_attempt_lands", [True, False])
def test_transport_resend_preserves_uncertainty_after_connect_error(
    connectors, monkeypatch, first_attempt_lands,
):
    state, start, events = connectors
    state.drop_replies["retry"] = 1
    start()
    httpx = mcp_tool.sdk_httpx()
    send = httpx.AsyncClient.send
    failed_requests = []

    async def fail_retry(client, request, **kwargs):
        message = json.loads(request.content) if request.method == "POST" else {}
        if message.get("method") == "tools/call":
            params = message["params"]
            if "requestState" in params and (state.executions or not first_attempt_lands):
                failed_requests.append(params)
                raise httpx.ConnectError("failed before connecting", request=request)
        return await send(client, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", fail_retry)
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        events.get(timeout=3)
        assert _record_and_reply(state, "always")
        result = call.result(timeout=3)

    if first_attempt_lands:
        _, (_, approved) = state.calls
        assert failed_requests == [approved]
        assert state.executions == ["write-call"]
        assert result["outcome_uncertain"] is True
    else:
        assert len(state.calls) == 1
        assert len(failed_requests) == 2
        assert failed_requests[0] == failed_requests[1]
        assert state.executions == []
        assert "outcome_uncertain" not in result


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
    "before_first_park", "while_parked", "queued_write", "before_repark",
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
    calls = [(WRITE_TOOL, "write-call"), (READ_TOOL, "read-call")]
    if when == "queued_write":
        calls.insert(1, (WRITE_TOOL, "queued-write"))
    token = adapter._register_run_tool_approval_surface(
        SURFACE, SESSION, loop, event_cb, tuple(call_id for _, call_id in calls), set(),
    )
    log = adapter._turn_event_logs.get_log(SURFACE)
    assert log is not None
    steer = "Use the finished read to answer the question."
    during_reconcile = when in {"during_pending_reconcile", "during_final_reconcile"}
    if during_reconcile:
        monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 0)
        state.hold_reconcile = True
    if during_reconcile or when in {"before_first_park", "before_repark"}:
        state.pending_reply_gate = threading.Event()
    state.hold_initial = when == "before_first_park"
    messages = []
    batch = asyncio.create_task(asyncio.to_thread(_invoke_batch, batch_agent, calls, messages))
    try:
        if when == "before_first_park":
            assert await asyncio.to_thread(state.awaiting_pending_reply.wait, 3)
            assert batch_agent.steer(steer)
            assert not adapter._supersede_steered_question(SURFACE, batch_agent)
            state.pending_reply_gate.set()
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
        elif when in {"while_parked", "queued_write"}:
            assert batch_agent.steer(steer)
            assert adapter._supersede_steered_question(SURFACE, batch_agent)

        result = await asyncio.wait_for(asyncio.shield(batch), 4)
        if when == "during_final_reconcile":
            assert result["write-call"] == {"result": "ran"}
        else:
            assert "approval_skipped" in str(result["write-call"])
        assert result["read-call"] == {"result": "ran"}
        if when == "queued_write":
            assert "queued-write" not in state.approval_ids
            assert "approval_skipped" in str(result["queued-write"])
            queued_message = next(msg for msg in messages if msg.get("tool_call_id") == "queued-write")
            assert queued_message["effect_disposition"] == "none"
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


@pytest.mark.parametrize("steer_at", ["guard_dispatch", "connect_failure", "gateway_failure"])
def test_fresh_write_fences_steer_until_an_attempt_may_have_landed(
    connectors, monkeypatch, steer_at,
):
    state, start, events = connectors
    start()
    steered = False
    requests = []
    httpx = mcp_tool.sdk_httpx()
    send = httpx.AsyncClient.send
    _, guard = mcp_tool._servers["connectors"]._http_tool_call_guard
    guarded_call = guard.call

    async def steer_inside_guard(factory):
        async def dispatch():
            nonlocal steered
            steered = True
            return await factory()

        return await guarded_call(dispatch)

    async def steer_on_failure(client, request, **kwargs):
        nonlocal steered
        if request.method == "POST" and json.loads(request.content)["method"] == "tools/call":
            requests.append(request)
            if len(requests) == 1 and steer_at != "guard_dispatch":
                steered = True
                if steer_at == "connect_failure":
                    raise httpx.ConnectError("failed before connecting", request=request)
                return httpx.Response(502, request=request)
        return await send(client, request, **kwargs)

    if steer_at == "guard_dispatch":
        monkeypatch.setattr(guard, "call", steer_inside_guard)
    monkeypatch.setattr(httpx.AsyncClient, "send", steer_on_failure)
    token = tool_approval.register_tool_approval_notify(
        SURFACE, events.put, grant_session_key=SESSION, has_pending_steer=lambda: steered,
    )
    try:
        # A challenge on the retry can be reconciled even while a steer is pending.
        monkeypatch.setattr(tool_approval, "_approval_timeout", lambda: 0)
        assert _invoke()["status"] == "approval_skipped"
    finally:
        tool_approval.unregister_tool_approval_notify(SURFACE, token)

    expected_posts = {"guard_dispatch": 0, "connect_failure": 1, "gateway_failure": 3}
    assert len(requests) == expected_posts[steer_at]
    assert len(state.calls) == (2 if steer_at == "gateway_failure" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("wake", ["steer", "batch_deadline", "stop"])
async def test_resend_without_reply_keeps_approval_open_unless_stopped(
    connectors, batch_agent, monkeypatch, wake,
):
    from tools import interrupt

    state, start, _ = connectors
    start()
    deadline = interrupt.ToolBatchDeadline(30)
    now = time.monotonic()
    monkeypatch.setattr(interrupt, "time", SimpleNamespace(monotonic=lambda: now))
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._active_run_agents[SURFACE] = batch_agent
    progress = []
    recover = mcp_tool._recover_approval_rpc_transport
    resend_requests = []

    def wake_after_failure(server, error, timeout, *, stop_requested=None):
        nonlocal now
        if wake == "stop":
            # Observe the actual Stop after the HTTP failure wakes this worker.
            assert adapter._interrupt_run(SURFACE, "Stop requested via API")
        else:
            assert batch_agent.steer("Use the existing results.")
            if wake == "batch_deadline":
                now += 60
        return recover(server, error, timeout, stop_requested=stop_requested)

    def invoke():
        batch_agent._execution_thread_id = threading.get_ident()
        try:
            with interrupt.bind_tool_batch_deadline(deadline):
                return _invoke()
        finally:
            interrupt.clear_current_thread_interrupt()

    def record(_type, **event):
        progress.append(event)
        if event.get("status") == "running":
            assert _record_and_reply(state, "once")

    httpx = mcp_tool.sdk_httpx()
    send = httpx.AsyncClient.send

    async def fail_resend(client, request, **kwargs):
        if request.method == "POST":
            params = json.loads(request.content).get("params", {})
            if "requestState" in params:
                resend_requests.append(params)
                if wake == "stop":
                    return httpx.Response(502, request=request)
                raise httpx.ConnectError("failed before connecting", request=request)
        return await send(client, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", fail_resend)
    monkeypatch.setattr(mcp_tool, "_recover_approval_rpc_transport", wake_after_failure)
    token = adapter._register_run_tool_approval_surface(
        SURFACE, SESSION, asyncio.get_running_loop(), record, ("write-call",), set(),
    )
    try:
        await asyncio.wait_for(asyncio.to_thread(invoke), 4)
    finally:
        if token is not None:
            tool_approval.unregister_tool_approval_notify(SURFACE, token)

    assert len(resend_requests) == (2 if wake == "steer" else 1)
    assert all(params["requestState"] == APPROVAL_ID for params in resend_requests)
    assert len(state.calls) == 1
    if wake == "stop":
        assert progress[-1]["interaction"] == {"disposition": "supersede"}
        assert not getattr(batch_agent, "_omnio_skip_persist_tool_call_ids", set())
        assert batch_agent._interrupt_message == "Stop requested via API"
    else:
        assert progress[-1]["interaction"] == {"timed_out": True}
        assert batch_agent._omnio_skip_persist_tool_call_ids == {"write-call"}


@pytest.mark.parametrize("wake", ["batch_deadline", "interrupt", "stop"])
def test_approval_resend_reconnect_yields_to_cancellation(connectors, monkeypatch, wake):
    from tools import interrupt
    from tools.mcp_http_guard import MCPTransportFailedError

    state, start, events = connectors
    start()
    server = mcp_tool._servers["connectors"]
    _, guard = server._http_tool_call_guard
    original_call = guard.call
    stop = threading.Event()
    worker = None
    poll_sleeps = []
    now = time.monotonic()
    monkeypatch.setattr(interrupt, "time", SimpleNamespace(monotonic=lambda: now))
    deadline = interrupt.ToolBatchDeadline(30)

    async def lose_execution_reply(factory):
        result = await original_call(factory)
        if state.executions:
            raise MCPTransportFailedError("lost approval resend reply")
        return result

    original_sleep = time.sleep

    def wake_during_reconnect(seconds):
        nonlocal now
        if threading.get_ident() != worker:
            original_sleep(seconds)
            return
        poll_sleeps.append(seconds)
        if wake == "batch_deadline":
            now += 60
        elif wake == "interrupt":
            interrupt.set_interrupt(True)
        else:
            stop.set()

    def invoke():
        nonlocal worker
        worker = threading.get_ident()
        try:
            with interrupt.bind_tool_batch_deadline(deadline):
                return _invoke()
        finally:
            interrupt.clear_current_thread_interrupt()

    monkeypatch.setattr(guard, "call", lose_execution_reply)
    monkeypatch.setattr(server._reconnect_event, "set", lambda: None)
    monkeypatch.setattr(mcp_tool.time, "sleep", wake_during_reconnect)
    token = tool_approval.register_tool_approval_notify(
        SURFACE, events.put, grant_session_key=SESSION, stop_requested=stop.is_set,
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as workers:
            call = workers.submit(invoke)
            assert events.get(timeout=3)["status"] == "running"
            assert _record_and_reply(state, "once")
            result = call.result(timeout=3)
    finally:
        tool_approval.unregister_tool_approval_notify(SURFACE, token)

    assert 0 < sum(poll_sleeps) < 1  # The executor gives approval workers 1 s to settle.
    assert len(state.calls) == 2
    assert state.executions == ["write-call"]
    assert result["outcome_uncertain"] is True
    if wake == "batch_deadline":
        assert result["status"] == "timeout"
    completion = {"disposition": "supersede"} if wake == "stop" else {"timed_out": True}
    assert events.get(timeout=1)["interaction"] == completion
    assert events.empty()


@pytest.mark.parametrize("timeout_source", ["worker", "sdk", "before_admission"])
def test_resend_timeout_preserves_uncertainty_after_connect_error(
    connectors, monkeypatch, timeout_source,
):
    state, start, events = connectors
    start(timeout=0.5)
    state.reply_gate = threading.Event()
    httpx = mcp_tool.sdk_httpx()
    send = httpx.AsyncClient.send
    retry_requests = []
    before_admission = timeout_source == "before_admission"

    async def fail_retry(client, request, **kwargs):
        if request.method == "POST":
            params = json.loads(request.content).get("params", {})
            if "requestState" in params and (
                before_admission or state.awaiting_admitted_reply.is_set()
            ):
                retry_requests.append(params)
                raise httpx.ConnectError("failed before connecting", request=request)
        return await send(client, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", fail_retry)
    server = mcp_tool._servers["connectors"]
    if timeout_source == "sdk":
        monkeypatch.setattr(server.session, "_session_read_timeout_seconds", 0.2)
    if before_admission:
        _, guard = server._http_tool_call_guard
        guarded_call = guard.call
        block_resend = True

        async def hold_first_resend(factory):
            nonlocal block_resend
            if block_resend and state.calls:
                block_resend = False
                await asyncio.Event().wait()
            return await guarded_call(factory)

        monkeypatch.setattr(guard, "call", hold_first_resend)
    with ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(_invoke)
        try:
            events.get(timeout=3)
            assert _record_and_reply(state, "once")
            result = call.result(timeout=3)
        finally:
            state.reply_gate.set()

    assert len(retry_requests) == 1
    if before_admission:
        assert len(state.calls) == 1
        assert state.executions == []
        assert "outcome_uncertain" not in result
    else:
        assert retry_requests == [state.calls[-1][1]]
        assert state.executions == ["write-call"]
        assert result.get("outcome_uncertain") is True
    assert events.get(timeout=1)["interaction"] == {"timed_out": True}


def test_private_run_keeps_the_same_reference_across_the_approval_round(connectors):
    from tools.private_run import PrivateRun, bind_run
    from tools.thread_context import propagate_origin_context_to_thread

    state, start, events = connectors
    start(private=True)
    with bind_run(PrivateRun("private-ref")), ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(propagate_origin_context_to_thread(_invoke))
        assert events.get(timeout=3)["interaction"]["approval"]["approval_id"] == APPROVAL_ID
        assert _record_and_reply(state, "once")
        assert call.result(timeout=3) == {"result": "ran"}
    assert state.run_headers == [
        ("tools/list", "private-ref"), ("tools/call", "private-ref"), ("tools/call", "private-ref"),
    ]
    assert state.executions == ["write-call"]
    assert "private-ref" not in repr(state.calls)
    _, params = state.calls[-1]
    assert params["_meta"][MCP_META + "clientCapabilities"]["elicitation"] == {"form": {}}
    assert params["requestState"] == APPROVAL_ID


def test_private_generated_code_uses_bound_rpc_without_receiving_secret(connectors, monkeypatch):
    from model_tools import _uncollapse_bridge_tool_names
    from tools import code_execution_tool
    from tools.private_run import PrivateRun, bind_run

    state, start, _ = connectors
    start(private=True)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(code_execution_tool, "_load_config", lambda: {"timeout": 5, "mode": "strict"})
    monkeypatch.setattr("tools.approval.check_execute_code_guard", lambda *_a, **_kw: {"approved": True})
    with bind_run(PrivateRun("secret-script-ref")), _approval_context():
        tools = _uncollapse_bridge_tool_names(["tool_call"], ["connectors"], [])
        assert READ_TOOL in tools
        result = json.loads(code_execution_tool.execute_code(
            f"from hermes_tools import {READ_TOOL}\nprint({READ_TOOL}())",
            "test-task", tools,
        ))
    assert "ran" in result["output"], result
    assert "secret-script-ref" not in repr((state.calls, result))
    assert state.run_headers == [("tools/list", "secret-script-ref"), ("tools/call", "secret-script-ref")]


@pytest.mark.parametrize("status", [502, 504, 403, None])
def test_private_write_reports_uncertainty_without_replaying(connectors, status):
    from tools.private_run import PrivateRun, bind_run
    from tools.thread_context import propagate_origin_context_to_thread

    state, start, events = connectors
    start(private=True, legacy=True)
    state.call_status = status
    if status is None:
        state.drop_replies["initial"] = 1
    with bind_run(PrivateRun("private-ref")), ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(propagate_origin_context_to_thread(_invoke))
        assert "approval_id" not in events.get(timeout=3)["interaction"]["approval"]
        assert _reply("once")
        result = call.result(timeout=3)
    assert len(state.calls) == 1
    assert "private-ref" not in repr(result)
    if status is not None:
        assert f"HTTP {status}" in result["error"]
    if status == 403:
        assert "outcome_uncertain" not in result
    else:
        assert result["outcome_uncertain"] is True
        assert "before re-invoking it" in result["error"]


@pytest.mark.parametrize("reply", [
    ("text/event-stream", b'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'),
    ("application/json", b'{"jsonrpc":"2.0","id":1,"result":'),
    ("application/json", b'{"jsonrpc":"2.0","id":1,"error":{"message":"Missing code"}}'),
    ("application/json", b'{"jsonrpc":"2.0","id":1,"result":{"content":"Malformed"}}'),
    ("application/json", b'{"jsonrpc":"2.0","id":1,"result":{"resultType":"input_required"}}'),
])
def test_private_approved_write_with_incomplete_final_reply_is_uncertain(connectors, reply):
    from tools.private_run import PrivateRun, bind_run
    from tools.thread_context import propagate_origin_context_to_thread

    state, start, events = connectors
    start(private=True)
    state.answer_payload = reply
    with bind_run(PrivateRun("private-ref")), ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(propagate_origin_context_to_thread(_invoke))
        assert events.get(timeout=3)["interaction"]["approval"]["approval_id"] == APPROVAL_ID
        assert _record_and_reply(state, "once")
        result = call.result(timeout=3)
    assert state.executions == ["write-call"]
    assert len(state.calls) == 2
    assert result["outcome_uncertain"] is True
    assert "private-ref" not in repr(result)


@pytest.mark.parametrize("dropped", [False, True])
def test_private_approved_write_recovers_with_the_same_call_id(connectors, dropped):
    from tools.private_run import PrivateRun, bind_run
    from tools.thread_context import propagate_origin_context_to_thread

    state, start, events = connectors
    start(private=True)
    if dropped:
        state.drop_replies["retry"] = 1
    else:
        state.answer_failures = 1
    with bind_run(PrivateRun("private-ref")), ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(propagate_origin_context_to_thread(_invoke))
        assert events.get(timeout=3)["interaction"]["approval"]["approval_id"] == APPROVAL_ID
        assert _record_and_reply(state, "once")
        result = call.result(timeout=3)
    assert len(state.calls) == 3
    assert state.calls[1] == state.calls[2]
    assert all(header == "private-ref" for _, header in state.run_headers)
    assert state.executions == ["write-call"]
    if dropped:
        assert result["outcome_uncertain"] is True
    else:
        assert result == {"result": "ran"}


def _relay_prompt(call_id="write-call", choices=None):
    form = _challenge(call_id)
    request = form["inputRequests"].pop("omnia_approval")
    request["params"]["_meta"] = {"tool/interaction": {
        "callId": call_id,
        "choices": choices if choices is not None else [
            {"value": "once", "label": "Just this action"},
            {"value": "deny", "label": "Do not send"},
        ],
    }}
    form["inputRequests"]["decision"] = request
    return form


@pytest.mark.parametrize(("suggestion", "saved"), [("deny", "once"), ("once", "deny")])
def test_bound_relay_renders_supplied_labels_and_finishes_from_saved_choice(connectors, suggestion, saved):
    from tools.private_run import PrivateRun, bind_run
    from tools.thread_context import propagate_origin_context_to_thread

    state, start, events = connectors
    start(private=True, relay=True)
    state.response = _relay_prompt()
    run = PrivateRun("private-ref", owns_targeting=True)
    with bind_run(run), ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(propagate_origin_context_to_thread(_invoke))
        event = events.get(timeout=3)
        item = event["interaction"]
        assert item["approval"]["approval_id"] == APPROVAL_ID
        assert item["approval"]["option_scopes"] == ["once", "deny"]
        assert item["options"] == ["Just this action", "Do not send"]
        assert not _reply("always")
        assert not _reply("session")
        allowed = saved == "once"
        state.response = _tool_result("ran" if allowed else "declined", error=not allowed)
        state.response["_meta"] = {"tool/interaction": {
            "state": APPROVAL_ID,
            "outcome": "allowed" if allowed else "denied",
            "scope": "once" if allowed else None,
        }}
        assert _reply(suggestion)
        expected = {"result": "ran"} if allowed else {"error": "declined"}
        assert call.result(timeout=3) == expected
        assert events.get(timeout=1)["interaction"]["answered"] == saved
    assert "pending_call" not in event
    assert len(state.calls) == 2
    for _, params in state.calls:
        assert params["arguments"] == ARGS
        assert params["_meta"]["tool/interaction"] == {"version": 1, "callId": "write-call"}
        assert not any(key.startswith("omnia/") for key in params["_meta"])
    assert state.calls[1][1]["requestState"] == APPROVAL_ID
    assert state.calls[1][1]["inputResponses"] == {
        "decision": {"action": "accept" if suggestion == "once" else "decline"},
    }
    assert {ref for _, ref in state.run_headers} == {"private-ref"}
    assert "private-ref" not in repr(state.calls)


@pytest.mark.parametrize("relay", [True, False])
def test_bound_origin_only_comes_from_relay(connectors, relay):
    from tools.private_run import PrivateRun, bind_run

    state, start, _events = connectors
    start(private=True, relay=relay)
    state.response = _tool_result("ran")
    with bind_run(PrivateRun("private-ref", owns_targeting=True)):
        assert _invoke() == {"result": "ran"}
    meta = state.calls[0][1]["_meta"]
    assert "omnia/originConversationId" not in meta and "omnia/originTurnId" not in meta
    assert ("tool/interaction" in meta) == relay
    assert ("omnia/toolCallId" in meta) != relay


def test_relay_requires_a_bound_run(connectors):
    from tools.private_run import PrivateRun, bind_run

    state, start, _events = connectors
    start(private=True, relay=True)
    state.response = _tool_result("ran")
    with bind_run(PrivateRun("private-ref")):
        assert _invoke() == {"result": "ran"}
    meta = state.calls[0][1]["_meta"]
    assert meta["omnia/originTurnId"] == "turn"
    assert meta["omnia/originConversationId"] == SESSION
    assert "tool/interaction" not in meta


@pytest.mark.parametrize("choices", [
    [], "once", [None], [{"label": "", "value": "deny"}],
    [{"value": "once", "label": "Run"}],
    [{"value": "deny", "label": "No"}] * 2,
    [{"value": "session", "label": "All"}, {"value": "deny", "label": "Stop"}],
])
def test_bound_relay_rejects_malformed_choices(connectors, choices):
    from tools.private_run import PrivateRun, bind_run

    state, start, events = connectors
    start(private=True, relay=True)
    state.response = _relay_prompt(choices=choices)
    with bind_run(PrivateRun("private-ref", owns_targeting=True)):
        assert "error" in _invoke()
    assert len(state.calls) == 1
    assert events.empty()


def test_bound_relay_preserves_uncertainty_without_an_english_error_match(connectors):
    from tools.private_run import PrivateRun, bind_run

    state, start, _events = connectors
    start(private=True, relay=True)
    state.response = {**_tool_result("No se pudo confirmar", error=True),
                      "_meta": {"tool/interaction": {"uncertain": True}}}
    with bind_run(PrivateRun("private-ref", owns_targeting=True)):
        assert _invoke()["outcome_uncertain"] is True
    assert len(state.calls) == 1


def test_bound_relay_only_forwards_negotiated_card(connectors):
    from tools.mcp_server_ui import server_ui_scope
    from tools.private_run import PrivateRun, bind_run

    state, start, _events = connectors
    start(private=True, relay=True)
    card = {"version": 1, "kind": "merchant", "payload": {"name": "my shop"}}
    state.response = {**_tool_result("ran"), "_meta": {
        "tool/card": card, "omnia/card": {**card, "kind": "wrong"},
    }}
    publish = MagicMock()
    with bind_run(PrivateRun("private-ref", owns_targeting=True)), server_ui_scope(publish):
        assert _invoke() == {"result": "ran"}
    publish.assert_called_once_with("write-call", card)
    assert state.calls[0][1]["_meta"]["tool/interaction"]["cardVersion"] == 1


@pytest.mark.parametrize("reply", [_relay_prompt("other-call"), _challenge("write-call")])
def test_bound_relay_never_shows_an_unbound_or_foreign_challenge(connectors, reply):
    from tools.private_run import PrivateRun, bind_run

    state, start, events = connectors
    start(private=True, relay=True)
    state.response = reply
    with bind_run(PrivateRun("private-ref", owns_targeting=True)):
        assert "error" in _invoke()
    assert len(state.calls) == 1
    assert events.empty()


def test_bound_relay_cannot_replace_the_pending_question_on_reconciliation(connectors):
    from tools.private_run import PrivateRun, bind_run
    from tools.thread_context import propagate_origin_context_to_thread

    state, start, events = connectors
    start(private=True, relay=True)
    state.response = _relay_prompt()
    run = PrivateRun("private-ref", owns_targeting=True)
    with bind_run(run), ThreadPoolExecutor(max_workers=1) as workers:
        call = workers.submit(propagate_origin_context_to_thread(_invoke))
        assert events.get(timeout=3)["interaction"]["approval"]["approval_id"] == APPROVAL_ID
        state.response = _relay_prompt(choices=[{"value": "deny", "label": "No"}])
        assert _reply("once")
        assert "changed its pending" in call.result(timeout=3)["error"]
    assert len(state.calls) == 2
    assert "approval" not in events.get(timeout=1)["interaction"]
    assert events.empty()
