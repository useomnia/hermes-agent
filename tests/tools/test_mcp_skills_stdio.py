"""Wire-level Skills conformance through the real client, discovery, skills_list and skill_view."""

import json
from pathlib import Path
import sys
from unittest.mock import Mock

import tools.skills_tool  # noqa: F401 -- registers skills_list and skill_view
from tools import approval
from tools.approval import _approval_session_key, clear_session
from tools.mcp_tool import register_mcp_servers, shutdown_mcp_servers
from tools.registry import registry

FIXTURE = Path(__file__).parent / "fixtures" / "mcp_skills_server.py"


def _messages(log):
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def _skill_requests(log):
    return [m for m in _messages(log) if m["method"] in ("skills/list", "skills/get", "resources/read")]


def _list():
    return [s for s in json.loads(registry.dispatch("skills_list", {}))["skills"] if "server" in s]


def _view(**args):
    return json.loads(registry.dispatch("skill_view", {"name": "skill_peer:review", **args}))


def test_connect_lists_skills_and_skill_view_reads_verified_files_lazily(tmp_path, monkeypatch):
    log = tmp_path / "wire.jsonl"
    token = _approval_session_key.set("skills-stdio")
    consent = Mock(return_value="accept")
    monkeypatch.setattr(approval, "request_elicitation_consent", consent)
    try:
        names = register_mcp_servers({"skill_peer": {
            "command": sys.executable, "args": [str(FIXTURE), str(log)],
            "protocol": "stateless", "keepalive_interval": 0,
        }})
        assert not [n for n in names if n.endswith(("__list_skills", "__skill_view"))]
        assert [m["method"] for m in _skill_requests(log)] == ["skills/list"]  # discovery on connect, no files
        assert _list() == [{"name": "skill_peer:review", "description": "Review changes.", "category": None,
                            "server": "skill_peer"}]
        loaded = _view()
        assert loaded["success"] and loaded["server"] == "skill_peer"
        assert loaded["content"].startswith("---\nname: review\n")
        assert loaded["linked_files"] == ["references/check.md"]
        assert _view(file_path="references/check.md")["content"] == "Check correctness.\n"
        assert consent.call_count == 1
        # ttlMs 0: every skills_list and skill_view re-lists before it reads.
        assert [m["method"] for m in _skill_requests(log)] == [
            "skills/list", "skills/list", "skills/list", "resources/read", "skills/list", "resources/read"]
        for request in _skill_requests(log):
            meta = request["params"]["_meta"]
            assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
            assert meta["io.modelcontextprotocol/clientInfo"]["name"]
            assert "io.modelcontextprotocol/clientCapabilities" in meta
    finally:
        shutdown_mcp_servers()
        clear_session("skills-stdio")
        _approval_session_key.reset(token)


def test_server_approved_stateless_mount_loads_skills_with_generic_resource_tools_off(tmp_path, monkeypatch):
    """Omnia's connector mount: stateless, server approvals, generic resource and prompt utilities off."""
    log = tmp_path / "wire.jsonl"
    token = _approval_session_key.set("skills-stdio-server")
    consent = Mock(return_value="decline")
    monkeypatch.setattr(approval, "request_elicitation_consent", consent)
    try:
        names = register_mcp_servers({"skill_peer": {
            "command": sys.executable, "args": [str(FIXTURE), str(log)],
            "protocol": "stateless", "approvals": "server", "keepalive_interval": 0,
            "tools": {"resources": False, "prompts": False, "skills": True},
        }})
        assert "mcp__skill_peer__read_resource" not in names
        assert "mcp__skill_peer__list_resources" not in names
        assert [s["name"] for s in _list()] == ["skill_peer:review"]
        assert _view()["content"].startswith("---\nname: review\n")
        assert _view(file_path="references/check.md")["content"] == "Check correctness.\n"
        assert "error" in _view(file_path="references/other.md")
        consent.assert_not_called()
        assert _messages(log)[0]["method"] == "server/discover"
    finally:
        shutdown_mcp_servers()
        clear_session("skills-stdio-server")
        _approval_session_key.reset(token)


def test_reload_rediscovers_a_stateless_server_and_drops_removed_skills(tmp_path, monkeypatch):
    from tools import mcp_tool

    log, state = tmp_path / "wire.jsonl", tmp_path / "state.json"
    config = {"command": sys.executable, "args": [str(FIXTURE), str(log), str(state)],
              "protocol": "stateless", "approvals": "server", "keepalive_interval": 0}
    monkeypatch.setattr(mcp_tool, "_load_mcp_config", lambda: {"skill_peer": config})
    token = _approval_session_key.set("skills-stdio-reload")
    try:
        register_mcp_servers({"skill_peer": config})
        assert _view()["success"]

        state.write_text(json.dumps({"removed": True}))
        assert mcp_tool.reload_mcp_servers(["skill_peer"], live=True) == {"skill_peer": "refreshed"}
        assert [m["method"] for m in _messages(log)].count("server/discover") == 2
        assert _list() == []
        assert not _view()["success"]

        state.write_text(json.dumps({"removed": False, "extension": False}))
        assert mcp_tool.reload_mcp_servers(["skill_peer"], live=True) == {"skill_peer": "refreshed"}
        lists = [m["method"] for m in _messages(log)].count("skills/list")
        assert _list() == []
        assert [m["method"] for m in _messages(log)].count("skills/list") == lists
    finally:
        shutdown_mcp_servers()
        clear_session("skills-stdio-reload")
        _approval_session_key.reset(token)
