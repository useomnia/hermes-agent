"""Regression test for issue #65429.

An agent built with ``skip_memory=True`` AND ``enabled_toolsets=["memory"]``
used to get a memory tool wired to ``store=None`` (the built-in
``MemoryStore`` was skipped along with the external provider), so every
memory call failed silently and the main auto-capture path was dead.

The fix creates the built-in store whenever memory is enabled in config OR the
memory toolset is explicitly enabled, while the external-provider block stays
gated on ``skip_memory``.
"""

import pytest

from run_agent import AIAgent


class _FakeOpenAI:
    def __init__(self, **kw):
        self.api_key = kw.get("api_key", "test")
        self.base_url = kw.get("base_url", "http://test")

    def close(self):
        pass


def _make_agent(monkeypatch, enabled_toolsets=None, skip_memory=True, skip_context_files=True):
    monkeypatch.setattr("run_agent.get_tool_definitions", lambda **kw: [])
    monkeypatch.setattr("run_agent.check_toolset_requirements", lambda: {})
    monkeypatch.setattr("run_agent.OpenAI", _FakeOpenAI)
    return AIAgent(
        api_key="test-key",
        base_url="http://test",
        provider="openrouter",
        api_mode="chat_completions",
        max_iterations=1,
        quiet_mode=True,
        skip_context_files=skip_context_files,
        skip_memory=skip_memory,
        enabled_toolsets=enabled_toolsets,
    )


@pytest.mark.parametrize("skip_memory", [True, False])
def test_external_context_cannot_open_an_explicit_profile_store(monkeypatch, tmp_path, skip_memory):
    from tools.private_run import PrivateRun, bind_run

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    with bind_run(PrivateRun("local", owns_targeting=True)):
        agent = _make_agent(monkeypatch, ["memory"], skip_memory, skip_context_files=False)
    assert agent._memory_store is None
    assert agent._memory_manager is None
    assert not agent._memory_enabled
    assert not agent._user_profile_enabled
    assert agent.skip_context_files is True
    assert agent._run_bound is True

    with bind_run(PrivateRun("legacy")):
        unbound = _make_agent(monkeypatch, ["memory"], skip_memory, skip_context_files=False)
    assert unbound._memory_store is not None
    assert not unbound.skip_context_files


@pytest.mark.parametrize("bound", [True, False])
def test_workspace_hints_follow_the_agent_even_after_its_binding_exits(monkeypatch, tmp_path, bound):
    from tools.delegate_tool import _resolve_workspace_hint
    from tools.private_run import PrivateRun, bind_run

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    project = tmp_path / "work"
    nested = project / "nested"
    nested.mkdir(parents=True)
    (nested / "AGENTS.md").write_text("Local workspace instructions")
    monkeypatch.setenv("TERMINAL_CWD", str(project))
    with bind_run(PrivateRun("work", owns_targeting=bound)):
        agent = _make_agent(monkeypatch, skip_context_files=False)
    assert _resolve_workspace_hint(agent) == (None if bound else str(project))
    tracker = agent._subdirectory_hints
    hints = tracker and tracker.check_tool_call("read_file", {"path": "nested/document.txt"})
    if bound:
        assert hints is None
    else:
        assert "Local workspace instructions" in hints


def test_a_bound_agent_does_not_inspect_the_local_working_directory(monkeypatch, tmp_path):
    from tools.private_run import PrivateRun, bind_run

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    visited = []
    monkeypatch.setattr("agent.agent_init.SubdirectoryHintTracker", lambda **kw: visited.append(kw))
    with bind_run(PrivateRun("work", owns_targeting=True)):
        _make_agent(monkeypatch)
    assert not visited


def test_skip_memory_with_memory_toolset_creates_store(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    agent = _make_agent(monkeypatch, enabled_toolsets=["memory"], skip_memory=True)
    assert agent._memory_store is not None, (
        "memory toolset enabled despite skip_memory=True must still build "
        "the built-in store (#65429)"
    )


def test_skip_memory_without_memory_toolset_has_no_store(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    agent = _make_agent(monkeypatch, enabled_toolsets=None, skip_memory=True)
    assert agent._memory_store is None, (
        "flush/background agent with skip_memory and no memory toolset must "
        "have no built-in store"
    )


def test_memory_toolset_without_skip_memory_creates_store(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    agent = _make_agent(monkeypatch, enabled_toolsets=["memory"], skip_memory=False)
    assert agent._memory_store is not None


def test_skip_memory_memory_tool_handler_works_and_provider_skipped(
    monkeypatch, tmp_path
):
    """End-to-end behavioral check for #65429.

    The memory tool handler must actually WORK (not return the
    "Memory is not available" store=None error) on a skip_memory=True agent
    with the memory toolset enabled, while the external memory provider
    sync/prefetch stays skipped (no MemoryManager is created).
    """
    import json

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    agent = _make_agent(monkeypatch, enabled_toolsets=["memory"], skip_memory=True)

    # Provider sync/prefetch must remain skipped: skip_memory still gates the
    # external memory provider block.
    assert agent._memory_manager is None, (
        "skip_memory=True must still skip the external memory provider"
    )

    # Dispatch through the same entry point the tool executor uses
    # (agent/tool_executor.py wires store=agent._memory_store).
    from tools.memory_tool import memory_tool

    raw = memory_tool(
        action="add",
        target="memory",
        content="User prefers concise answers.",
        store=agent._memory_store,
    )
    result = json.loads(raw)
    assert result.get("success") is True, (
        f"memory tool handler must work with skip_memory=True + memory "
        f"toolset (#65429), got: {raw}"
    )
    assert "Memory is not available" not in raw

    # The write must actually persist to the profile-scoped memories dir.
    memory_md = tmp_path / "hm" / "memories" / "MEMORY.md"
    assert memory_md.exists()
    assert "User prefers concise answers." in memory_md.read_text()
