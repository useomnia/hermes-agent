"""Private run transport and isolation across tools and executor boundaries."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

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


@pytest.mark.parametrize(("identity", "dispatched", "uncertain"), [
    ("bravo", True, True),
    ("bravo", False, False),
    ("alpha", True, False),
])
def test_private_call_deadline_distinguishes_dispatched_writes(
    relay, monkeypatch, identity, dispatched, uncertain,
):
    from tools import mcp_tool
    from tools.registry import registry

    run_on_loop = mcp_tool._run_on_mcp_loop

    def expire(call, **kwargs):
        # Lose the final reply after the relay accepted the request, or
        # exhaust the same wait before the loop had a chance to send it.
        if dispatched:
            run_on_loop(call, **kwargs)
        raise TimeoutError("MCP call timed out")

    with bind_run(PrivateRun(f"secret-{identity}")):
        entry = registry.get_entry(f"mcp__local__find_{identity}")
        monkeypatch.setattr(mcp_tool, "_run_on_mcp_loop", expire)
        result = json.loads(entry.handler({}))

    assert "error" in result
    assert result.get("outcome_uncertain", False) is uncertain
    if uncertain:
        assert "before re-invoking it" in result["error"]
    assert relay == [(identity, "tools/list")] + [(identity, "tools/call")] * int(dispatched)
    assert "secret-" not in repr(result)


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
