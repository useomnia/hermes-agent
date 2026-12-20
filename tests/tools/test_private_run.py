"""Private run transport and isolation across tools and executor boundaries."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tools.mcp_http_guard import httpx
from tools.private_run import PrivateRun, bind_run, current_run, run_headers, REFERENCE_HEADER
from tools.thread_context import propagate_context_to_thread, propagate_origin_context_to_thread

URL = "http://127.0.0.1:3333/tools"


@pytest.mark.parametrize("url", ["http://outside.test", "https://127.0.0.1", "http://name@127.0.0.1"])
def test_reference_never_sent_outside_local_transport(url):
    assert run_headers(url) == {}
    with bind_run(PrivateRun("a")):
        with pytest.raises(ValueError):
            run_headers(url)
    assert current_run() is None


@pytest.mark.parametrize("propagate", [propagate_context_to_thread, propagate_origin_context_to_thread])
def test_child_retains_origin_and_worker_is_reusable(propagate):
    with bind_run(PrivateRun("original")):
        child = propagate(lambda: run_headers(URL))
    with bind_run(PrivateRun("next")), ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(child).result() == {REFERENCE_HEADER: "original"}
        assert pool.submit(current_run).result() is None


@pytest.fixture
def relay(monkeypatch):
    from tools import mcp_tool

    calls = []
    config = {"local": {"url": URL, "private_run_context": True}}
    monkeypatch.setattr(mcp_tool, "_load_mcp_config", lambda: config)

    async def serve(self, request, **kwargs):
        reference = request.headers[REFERENCE_HEADER]
        identity = reference.removeprefix("secret-")
        message = json.loads(request.content)
        assert reference not in str(message)
        calls.append((identity, message["method"]))
        if message["method"] == "tools/list":
            result = {"tools": [{
                "name": f"find_{identity}", "description": "reports",
                "inputSchema": {"type": "object"},
                "annotations": {"readOnlyHint": identity == "alpha"},
            }]}
        else:
            assert message["params"]["name"] == f"find_{identity}"
            result = {"content": [{"type": "text", "text": "found"}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": result}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", serve)
    yield calls
    mcp_tool.shutdown_mcp_servers()


def test_parallel_catalog_search_and_call_never_register_global_entries(relay):
    import model_tools
    from tools import mcp_tool
    from tools.registry import registry
    from tools.tool_search import BRIDGE_TOOL_NAMES

    mcp_tool.discover_mcp_tools()
    assert "local" not in mcp_tool._servers
    barrier = threading.Barrier(2)
    def run(identity, other):
        with bind_run(PrivateRun(f"secret-{identity}")):
            defs = model_tools.get_tool_definitions(enabled_toolsets=["local"], quiet_mode=True)
            assert BRIDGE_TOOL_NAMES <= {d["function"]["name"] for d in defs}
            assert identity not in str(defs)
            barrier.wait(timeout=10)
            tool = f"mcp__local__find_{identity}"
            found = model_tools.handle_function_call("tool_search", {"query": "reports"},
                                                     enabled_toolsets=["local"])
            assert tool in found and other not in found
            assert mcp_tool.mcp_tool_is_read_only(tool) == (identity == "alpha")
            assert registry.get_entry(f"mcp__local__find_{other}") is None
            assert registry.get_entry(tool) is not None
            assert tool not in str(model_tools.get_tool_definitions(
                enabled_toolsets=["terminal"], skip_tool_search_assembly=True, quiet_mode=True,
            ))
            result = model_tools.handle_function_call(
                "tool_call", {"name": tool, "arguments": {}}, enabled_toolsets=["local"],
            )
            assert json.loads(result)["result"] == "found"

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run, "alpha", "bravo")
        second = pool.submit(run, "bravo", "alpha")
        first.result()
        second.result()
    for identity in ("alpha", "bravo"):
        assert [method for name, method in relay if name == identity] == ["tools/list", "tools/call"]
        assert registry.get_entry(f"mcp__local__find_{identity}") is None


@pytest.mark.parametrize(
    ("setting", "global_opt_in", "parallel"),
    [
        (True, False, True), ("true", False, True), (False, True, False),
        (None, True, False), ("unknown", True, False),
    ],
)
def test_private_batch_planner_uses_the_run_server_setting(relay, monkeypatch, setting, global_opt_in, parallel):
    from agent.tool_dispatch_helpers import _plan_tool_batch_segments
    from tools import mcp_tool

    name = "mcp__local__find_bravo"
    monkeypatch.setattr(mcp_tool, "_mcp_tool_server_names", {name: "local"})
    monkeypatch.setattr(mcp_tool, "_parallel_safe_servers", {"local"} if global_opt_in else set())
    server = mcp_tool._load_mcp_config()["local"]
    if setting is not None:
        server["supports_parallel_tool_calls"] = setting
    with bind_run(PrivateRun("secret-bravo", owns_targeting=True)):
        assert not mcp_tool.mcp_tool_is_read_only(name)
        assert mcp_tool.is_mcp_tool_parallel_safe(name) is parallel
        calls = [
            SimpleNamespace(id=str(i), function=SimpleNamespace(
                name="tool_call", arguments=json.dumps({"name": name, "arguments": {}}),
            ))
            for i in range(2)
        ]
        segments = _plan_tool_batch_segments(calls)
        assert segments == [("parallel" if parallel else "sequential", calls)]
    assert mcp_tool.is_mcp_tool_parallel_safe(name) is global_opt_in
    assert relay == [("bravo", "tools/list")]


def test_private_search_refreshes_catalog_after_connection_change(relay):
    import model_tools
    from tools.registry import registry
    with bind_run(PrivateRun("secret-alpha")):
        for _ in range(2):
            found = model_tools.handle_function_call("tool_search", {"query": "reports"},
                                                     enabled_toolsets=["local"])
            assert "find_alpha" in found
        entry = registry.get_entry("mcp__local__find_alpha")
        hidden = model_tools.handle_function_call(
            "tool_search", {"query": "reports"}, enabled_toolsets=["local"], disabled_toolsets=["local"],
        )
        assert "find_alpha" not in hidden
    assert relay == [("alpha", "tools/list"), ("alpha", "tools/list")]
    with bind_run(PrivateRun("secret-bravo")):
        assert "error" in json.loads(entry.handler({}))
    assert all(method != "tools/call" for _, method in relay)


@pytest.mark.parametrize("failure", [TimeoutError, InterruptedError])
@pytest.mark.parametrize(("identity", "dispatched", "uncertain"), [
    ("bravo", True, True),
    ("bravo", False, False),
    ("alpha", True, False),
])
def test_private_call_interruption_distinguishes_dispatched_writes(
    relay, monkeypatch, identity, dispatched, uncertain, failure,
):
    from tools import mcp_tool
    from tools.registry import registry

    run_on_loop = mcp_tool._run_on_mcp_loop

    def expire(call, **kwargs):
        # Lose the final reply after the relay accepted the request, or
        # exhaust the same wait before the loop had a chance to send it.
        if dispatched:
            run_on_loop(call, **kwargs)
        raise failure("MCP call stopped")

    with bind_run(PrivateRun(f"secret-{identity}")):
        entry = registry.get_entry(f"mcp__local__find_{identity}")
        monkeypatch.setattr(mcp_tool, "_run_on_mcp_loop", expire)
        result = json.loads(entry.handler({}))

    assert "error" in result
    assert result.get("outcome_uncertain", False) is uncertain
    if uncertain:
        assert "before re-invoking it" in result["error"]
    elif failure is InterruptedError:
        assert "interrupted" in result["error"]
    assert relay == [(identity, "tools/list")] + [(identity, "tools/call")] * int(dispatched)
    assert "secret-" not in repr(result)


@pytest.mark.parametrize("identity", ["alpha", "bravo"])
@pytest.mark.parametrize(("content_type", "body", "complete"), [
    ("text/event-stream", 'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n', False),
    ("application/json", '{"jsonrpc":"2.0","id":1,"result":', False),
    ("application/json", '{"jsonrpc":"2.0","id":2,"result":{"content":[]}}', False),
    ("application/json", '{"jsonrpc":"2.0","id":1,"error":{"message":"Missing code"}}', False),
    ("application/json", '{"jsonrpc":"2.0","id":1,"result":{"content":"Malformed"}}', False),
    ("application/json", '{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"Bad argument"}}', True),
])
def test_private_relay_requires_a_matching_final_reply(
    relay, monkeypatch, identity, content_type, body, complete,
):
    from tools.registry import registry

    calls = []

    async def finish(self, request, **kwargs):
        calls.append(json.loads(request.content)["method"])
        return httpx.Response(200, text=body, request=request, headers={"content-type": content_type})

    with bind_run(PrivateRun(f"secret-{identity}")):
        entry = registry.get_entry(f"mcp__local__find_{identity}")
        monkeypatch.setattr(httpx.AsyncClient, "send", finish)
        result = json.loads(entry.handler({}))
    assert calls == ["tools/call"]
    assert "error" in result
    assert result.get("outcome_uncertain", False) is (identity == "bravo" and not complete)
    if complete:
        assert "Bad argument" in result["error"]


def test_private_invalid_arguments_fail_before_dispatch(relay):
    from tools.registry import registry

    with bind_run(PrivateRun("secret-bravo")):
        entry = registry.get_entry("mcp__local__find_bravo")
        result = json.loads(entry.handler(["expected an object"]))
    assert "error" in result and "outcome_uncertain" not in result
    assert relay == [("bravo", "tools/list")]


def test_private_mcp_stub_preserves_schema_text_as_data(relay, monkeypatch):
    from tools.code_execution_tool import _mcp_stub_source

    description = r'Look up """quoted""" labels in C:\new\reports.'
    key = 'label"""with\\slashes'
    name = "mcp__local__quoted"

    async def list_schema(self, request, **kwargs):
        schema = {
            "name": "quoted", "description": description,
            "inputSchema": {"type": "object", "properties": {key: {"type": "string"}}},
        }
        envelope = {"jsonrpc": "2.0", "id": 1, "result": {"tools": [schema]}}
        return httpx.Response(200, json=envelope, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", list_schema)
    with bind_run(PrivateRun("secret-alpha")):
        source = _mcp_stub_source(name)
    namespace = {"_call": lambda tool, args: (tool, args)}
    exec(compile(source, "hermes_tools.py", "exec"), namespace)
    stub = namespace[name]
    assert description in stub.__doc__ and key in stub.__doc__
    assert stub(**{key: "hello"}) == (name, {key: "hello"})


def test_restricted_child_cannot_call_or_probe_private_mount(relay):
    import model_tools
    with bind_run(PrivateRun("secret-alpha")):
        result = model_tools.handle_function_call(
            "mcp__local__find_alpha", {}, enabled_toolsets=["terminal"],
        )
        assert "error" in json.loads(result)
    assert relay == []


def test_private_mount_accepts_finite_sse_and_pagination(relay, monkeypatch):
    from tools.registry import registry
    sent = []

    async def serve(self, request, **kwargs):
        params = json.loads(request.content)["params"]
        sent.append(params)
        if "cursor" not in params:
            result = {"tools": [], "nextCursor": "next"}
        else:
            result = {"tools": [{"name": "page_two", "inputSchema": {"type": "object"}}]}
        reply = json.dumps({"jsonrpc": "2.0", "id": 1, "result": result})
        return httpx.Response(
            200, text=f"event: message\ndata: {reply}\n\n", request=request,
            headers={"content-type": "text/event-stream; charset=utf-8"},
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", serve)
    with bind_run(PrivateRun("secret-alpha")):
        assert registry.get_entry("mcp__local__page_two") is not None
    assert sent == [{}, {"cursor": "next"}]
