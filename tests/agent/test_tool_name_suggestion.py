"""Unknown names reach the model as errors without dispatching a similar tool."""

import json
from types import SimpleNamespace

import pytest

from agent.conversation_loop import (
    _invalid_tool_name_error_content,
    _normalize_response_for_agent,
)
from agent.transports.anthropic import AnthropicTransport
from hermes_constants import get_hermes_home
from hermes_testkit.scripted_provider import (
    SCRIPT_SCHEMA_VERSION,
    ScriptedProviderServer,
)
from run_agent import AIAgent
from tools.registry import registry


@pytest.mark.parametrize(
    "offered, registered, emitted, suggestion",
    [
        ({"probe"}, {"probe"}, "probes", "probe"),
        ({"web_search", "search_files"}, {"web_search"}, "search_web", "web_search"),
        ({"probe_a", "probe_b"}, {"probe_a", "probe_b"}, "probe", None),
        ({"probe"}, {"probe"}, "unrelated", None),
        ({"kanban_link"}, {"kanban_link", "kanban_list"}, "kanban_list", None),
        ({"kanban_link"}, {"kanban_link", "kanban_list"}, "kanban_lis", None),
        (
            {"mcp__omnia__create_prompts", "mcp__omnia__get_prompt"},
            {"mcp__omnia__create_prompts", "mcp__omnia__get_prompt"},
            "mcp__omnia__remove_prompt",
            None,
        ),
        (
            {"mcp__omnia__create_prompts", "mcp__omnia__get_prompt"},
            {"mcp__omnia__create_prompts", "mcp__omnia__get_prompt"},
            "mcp__omnia__creat_prompts",
            "mcp__omnia__create_prompts",
        ),
        ({"browser_back", "browser_click"}, {"browser_back", "browser_click"}, "browser_bick", "browser_back"),
        ({"web_search", "web_extract"}, {"web_search", "web_extract"}, "wex_search", "web_search"),
        ({"vision_analyze"}, {"vision_analyze", "video_analyze"}, "viseon_analyze", "vision_analyze"),
        ({"web_search"}, {"web_search"}, "wbe_search", "web_search"),
        ({"probe_ab", "probe_ac"}, {"probe_ab", "probe_ac"}, "probe_ad", None),
        (
            {"mcp__demo__getreport", "mcp__demo__getReport"},
            {"mcp__demo__getreport", "mcp__demo__getReport"},
            "mcp__demo__getReporr",
            None,
        ),
    ],
)
def test_unknown_tool_error_suggests_only_a_unique_available_match(
    monkeypatch, offered, registered, emitted, suggestion
):
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: sorted(registered))

    error = _invalid_tool_name_error_content(emitted, offered)

    assert error.startswith(f"Tool '{emitted}' does not exist.")
    assert "Available tools:" in error
    expected_hint = f"Did you mean `{suggestion}`?" if suggestion else None
    if expected_hint:
        assert expected_hint in error
    else:
        assert "Did you mean" not in error


@pytest.fixture
def prompt_tools():
    executed = []
    names = (
        "mcp_omnia_create_prompts",
        "mcp_omnia_get_prompt",
        "mcp_omnia_list_prompts",
    )

    def register(name):
        def handler(args, **kwargs):
            executed.append(name)
            return json.dumps({"executed": name})

        registry.register(
            name=name,
            toolset="mcp-omnia",
            schema={
                "name": name,
                "description": "Test prompt tool",
                "parameters": {"type": "object", "properties": {}},
            },
            handler=handler,
        )

    for name in names:
        register(name)
    yield executed
    for name in names:
        registry.deregister(name)


def _run_calls(*batches, tool_search):
    config = get_hermes_home() / "config.yaml"
    config.write_text(
        "model:\n  context_length: 128000\n"
        f"tools:\n  tool_search: {'true' if tool_search else 'false'}\n",
        encoding="utf-8",
    )
    script = {
        "schema_version": SCRIPT_SCHEMA_VERSION,
        "steps": [
            {
                "response": {
                    "type": "tool_calls",
                    "tool_calls": [
                        {"id": call_id, "name": name, "arguments": args}
                        for call_id, name, args in batch
                    ],
                },
            }
            for batch in batches
        ]
        + [{"response": {"type": "text", "text": "Done."}}],
    }

    with ScriptedProviderServer(script) as server:
        agent = AIAgent(
            base_url=f"{server.url}/v1",
            api_key="test-key",
            provider="openai-compat",
            model="test-model",
            enabled_toolsets=["mcp-omnia"],
            max_iterations=10,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        started = []

        def start_tool(call_id, name, _args):
            if call_id not in agent.unexecuted_tool_call_ids:
                started.append(name)

        agent.tool_start_callback = start_tool
        try:
            result = agent.run_conversation(
                "Check the prompts.", conversation_history=[]
            )
        finally:
            agent.close()

        assert result["completed"], result.get("error")
        tool_results = {
            message["tool_call_id"]: message["content"]
            for message in server.requests[-1]["json"]["messages"]
            if message["role"] == "tool"
        }
    return tool_results, started


def test_mixed_batch_refuses_unknown_name_and_keeps_valid_tool_card_order(prompt_tools):
    results, started = _run_calls(
        [
            ("get", "mcp_omnia_get_prompt", {}),
            ("typo", "mcp_omnia_remove_prompt", {}),
            ("list", "mcp_omnia_list_prompts", {}),
        ],
        tool_search=False,
    )

    assert "Tool 'mcp_omnia_remove_prompt' does not exist." in results["typo"]
    assert (
        sorted(prompt_tools)
        == started
        == [
            "mcp_omnia_get_prompt",
            "mcp_omnia_list_prompts",
        ]
    )


def test_tool_search_refuses_misspelled_bridge_and_requires_exact_targets(
    monkeypatch, prompt_tools
):
    from hermes_cli import plugins
    from tools import approval

    target = "mcp_omnia_create_prompts"
    requested_approvals = []
    invoke_hook = plugins.invoke_hook

    def approval_policy(hook_name, **kwargs):
        if hook_name == "pre_tool_call" and kwargs.get("tool_name") == target:
            return [{"action": "approve", "message": "Create a prompt?"}]
        return invoke_hook(hook_name, **kwargs)

    def approve(tool_name, _reason, **_kwargs):
        requested_approvals.append(tool_name)
        return {"approved": True}

    monkeypatch.setattr(plugins, "invoke_hook", approval_policy)
    monkeypatch.setattr(approval, "request_tool_approval", approve)

    results, started = _run_calls(
        [("bridge-typo", "tool_cal", {"name": target})],
        [("bare-deferred", target, {})],
        [("target-typo", "tool_call", {"name": "mcp_omnia_remove_prompt"})],
        [("exact", "tool_call", {"name": target})],
        tool_search=True,
    )

    assert (
        "Tool 'tool_cal' does not exist. Did you mean `tool_call`?"
        in results["bridge-typo"]
    )
    assert f"Tool '{target}' does not exist." in results["bare-deferred"]
    assert "not a deferrable tool" in results["target-typo"]
    assert json.dumps({"executed": target}) in results["exact"]
    assert prompt_tools == requested_approvals == [target]
    assert started[-1] == target


def test_anthropic_oauth_restores_offered_tool_search_name(monkeypatch):
    monkeypatch.setattr(
        registry,
        "get_entry",
        lambda name: object() if name == "mcp_tool_call" else None,
    )
    response = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="tool_use", id="bridge", name="mcp__tool_call", input={}
            ),
            SimpleNamespace(type="tool_use", id="typo", name="mcp__tool_cal", input={}),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=10, output_tokens=10),
    )

    agent = SimpleNamespace(
        api_mode="anthropic_messages",
        _is_anthropic_oauth=True,
        valid_tool_names={"tool_call"},
        _get_transport=AnthropicTransport,
    )

    result = _normalize_response_for_agent(agent, response)

    assert [call.name for call in result.tool_calls] == ["tool_call", "mcp__tool_cal"]


def test_anthropic_oauth_restores_offered_name_with_changed_case(monkeypatch):
    monkeypatch.setattr(registry, "get_entry", lambda name: None)
    response = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="tool_use", id="cased", name="mcp__Read_File", input={}
            ),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=10, output_tokens=10),
    )
    agent = SimpleNamespace(
        api_mode="anthropic_messages",
        _is_anthropic_oauth=True,
        valid_tool_names={"read_file"},
        _get_transport=AnthropicTransport,
    )

    result = _normalize_response_for_agent(agent, response)

    assert [call.name for call in result.tool_calls] == ["read_file"]


def test_anthropic_oauth_keeps_wire_name_when_offered_names_differ_only_by_case(
    monkeypatch,
):
    monkeypatch.setattr(registry, "get_entry", lambda name: None)
    response = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="tool_use", id="cased", name="mcp__demo__GETREPORT", input={}
            ),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=10, output_tokens=10),
    )
    agent = SimpleNamespace(
        api_mode="anthropic_messages",
        _is_anthropic_oauth=True,
        valid_tool_names={"mcp__demo__getReport", "mcp__demo__GetReport"},
        _get_transport=AnthropicTransport,
    )

    result = _normalize_response_for_agent(agent, response)

    assert [call.name for call in result.tool_calls] == ["mcp__demo__GETREPORT"]


def test_anthropic_oauth_ignores_duplicate_offered_names():
    response = SimpleNamespace(
        content=[
            SimpleNamespace(type="tool_use", id="cased", name="mcp__Read_File", input={}),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=10, output_tokens=10),
    )

    result = AnthropicTransport().normalize_response(
        response, strip_tool_prefix=True, tool_names=["read_file", "read_file"]
    )

    assert [call.name for call in result.tool_calls] == ["read_file"]
