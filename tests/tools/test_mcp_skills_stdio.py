"""Wire-level Skills conformance through the real client, discovery and registry dispatch."""

import json
from pathlib import Path
import sys
from unittest.mock import Mock

from tools import approval
from tools.approval import _approval_session_key, clear_session
from tools.mcp_tool import register_mcp_servers, shutdown_mcp_servers
from tools.registry import registry


def test_remote_skill_load_uses_modern_metadata_and_lazy_verified_reads(tmp_path, monkeypatch):
    log = tmp_path / "wire.jsonl"
    fixture = Path(__file__).parent / "fixtures" / "mcp_skills_server.py"
    token = _approval_session_key.set("skills-stdio")
    consent = Mock(return_value="accept")
    monkeypatch.setattr(approval, "request_elicitation_consent", consent)
    try:
        names = register_mcp_servers({"skill_peer": {
            "command": sys.executable, "args": [str(fixture), str(log)],
            "protocol": "stateless", "keepalive_interval": 0,
        }})
        assert "mcp__skill_peer__skill_view" in names
        assert "mcp__skill_peer__list_skills" in names
        def messages():
            return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        assert not any(m["method"].startswith(("skills/", "resources/read")) for m in messages())
        listed = json.loads(registry.dispatch("mcp__skill_peer__list_skills", {}))
        uri = listed["skills"][0]["uri"]
        assert not any(m["method"] == "resources/read" for m in messages())
        loaded = json.loads(registry.dispatch("mcp__skill_peer__skill_view", {"uri": uri}))
        assert loaded["success"] and loaded["server"] == "skill_peer"
        assert loaded["content"].startswith("---\nname: review\n")
        reference = json.loads(registry.dispatch("mcp__skill_peer__skill_view", {
            "uri": uri, "revision": loaded["revision"], "file_path": "references/check.md"}))
        assert reference["content"] == "Check correctness.\n"
        assert consent.call_count == 1
        requests = [m for m in messages() if m["method"] in ("skills/list", "skills/get", "resources/read")]
        assert [m["method"] for m in requests] == ["skills/list", "skills/get", "resources/read", "resources/read"]
        for request in requests:
            meta = request["params"]["_meta"]
            assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
            assert meta["io.modelcontextprotocol/clientInfo"]["name"]
            assert "io.modelcontextprotocol/clientCapabilities" in meta
    finally:
        shutdown_mcp_servers()
        clear_session("skills-stdio")
        _approval_session_key.reset(token)


def _messages(log):
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_server_approved_stateless_mount_loads_skills_with_generic_resource_tools_off(tmp_path, monkeypatch):
    """Omnia's connector mount: stateless, server approvals, generic resource and prompt utilities off."""
    log = tmp_path / "wire.jsonl"
    fixture = Path(__file__).parent / "fixtures" / "mcp_skills_server.py"
    token = _approval_session_key.set("skills-stdio-server")
    consent = Mock(return_value="decline")
    monkeypatch.setattr(approval, "request_elicitation_consent", consent)
    try:
        names = register_mcp_servers({"skill_peer": {
            "command": sys.executable, "args": [str(fixture), str(log)],
            "protocol": "stateless", "approvals": "server", "keepalive_interval": 0,
            "tools": {"resources": False, "prompts": False, "skills": True},
        }})
        assert {"mcp__skill_peer__list_skills", "mcp__skill_peer__skill_view"} <= set(names)
        assert "mcp__skill_peer__read_resource" not in names
        assert "mcp__skill_peer__list_resources" not in names
        uri = json.loads(registry.dispatch("mcp__skill_peer__list_skills", {}))["skills"][0]["uri"]
        loaded = json.loads(registry.dispatch("mcp__skill_peer__skill_view", {"uri": uri}))
        assert loaded["success"] and loaded["content"].startswith("---\nname: review\n")
        reference = json.loads(registry.dispatch("mcp__skill_peer__skill_view", {
            "uri": uri, "revision": loaded["revision"], "file_path": "references/check.md"}))
        assert reference["content"] == "Check correctness.\n"
        unlisted = json.loads(registry.dispatch("mcp__skill_peer__skill_view", {
            "uri": uri, "revision": loaded["revision"], "file_path": "references/other.md"}))
        assert "error" in unlisted
        consent.assert_not_called()
        methods = [m["method"] for m in _messages(log)]
        assert methods[0] == "server/discover"
        assert [m for m in methods if m != "server/discover"] == [
            "skills/list", "skills/get", "resources/read", "resources/read"]
    finally:
        shutdown_mcp_servers()
        clear_session("skills-stdio-server")
        _approval_session_key.reset(token)


def test_reload_rediscovers_a_stateless_server_and_drops_removed_skills(tmp_path, monkeypatch):
    from tools import mcp_tool

    log, state = tmp_path / "wire.jsonl", tmp_path / "state.json"
    fixture = Path(__file__).parent / "fixtures" / "mcp_skills_server.py"
    config = {"command": sys.executable, "args": [str(fixture), str(log), str(state)],
              "protocol": "stateless", "approvals": "server", "keepalive_interval": 0}
    monkeypatch.setattr(mcp_tool, "_load_mcp_config", lambda: {"skill_peer": config})
    token = _approval_session_key.set("skills-stdio-reload")
    try:
        register_mcp_servers({"skill_peer": config})
        uri = json.loads(registry.dispatch("mcp__skill_peer__list_skills", {}))["skills"][0]["uri"]
        loaded = json.loads(registry.dispatch("mcp__skill_peer__skill_view", {"uri": uri}))
        assert loaded["success"]

        state.write_text(json.dumps({"removed": True}))
        assert mcp_tool.reload_mcp_servers(["skill_peer"], live=True) == {"skill_peer": "refreshed"}
        assert [m["method"] for m in _messages(log)].count("server/discover") == 2
        stale = json.loads(registry.dispatch("mcp__skill_peer__skill_view", {
            "uri": uri, "revision": loaded["revision"], "file_path": "references/check.md"}))
        assert "error" in stale and "content" not in stale
        assert json.loads(registry.dispatch("mcp__skill_peer__list_skills", {}))["skills"] == []
        assert "error" in json.loads(registry.dispatch("mcp__skill_peer__skill_view", {"uri": uri}))

        state.write_text(json.dumps({"removed": True, "extension": False}))
        assert mcp_tool.reload_mcp_servers(["skill_peer"], live=True) == {"skill_peer": "refreshed"}
        assert registry.get_entry("mcp__skill_peer__list_skills") is None
        assert registry.get_entry("mcp__skill_peer__skill_view") is None
    finally:
        shutdown_mcp_servers()
        clear_session("skills-stdio-reload")
        _approval_session_key.reset(token)
