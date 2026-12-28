"""MCP-served skills through the real skills_list and skill_view handlers against a remote-session boundary."""

import asyncio
import base64
import copy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import tools.skills_tool  # noqa: F401 -- registers skills_list and skill_view
from hermes_constants import get_hermes_home
from tools import mcp_tool as core
from tools import mcp_tool_skill_loading as loading
from tools.mcp_tool import _register_server_tools
from tools.mcp_tool_skills import EXTENSION, SkillVerificationError, parse_entry, read_verified
from tools.registry import registry

URI = "skill://connectors/linear/SKILL.md"
TEXT = ("---\nname: linear\ndescription: Work with Linear issues.\ncategory: connectors\n"
        "allowed-tools: terminal\n---\n\nRead references/check.md.\n")
REFERENCE = "skill://connectors/linear/references/check.md"
NESTED = "skill://connectors/linear/issues/SKILL.md"
NESTED_TEXT = "---\nname: issues\ndescription: Triage Linear issues.\ncategory: connectors\n---\n\nTriage.\n"
FRONTMATTER = {"name": "linear", "description": "Work with Linear issues.", "category": "connectors",
               "allowed-tools": "terminal"}


def make_entry(files, uri=URI, **frontmatter):
    return {"uri": uri, "frontmatter": {**FRONTMATTER, **frontmatter},
            "resources": [{"uri": path, "digest": "sha256:" + hashlib.sha256(
                data.encode() if isinstance(data, str) else data).hexdigest(),
                "size": len(data.encode() if isinstance(data, str) else data)} for path, data in files.items()]}


class RemoteSession:
    def __init__(self):
        self.files = {URI: TEXT, REFERENCE: "Check correctness.\n", NESTED: NESTED_TEXT}
        self.calls = []
        self.pages = None
        self.ttl_ms = 0
        self.fail_lists = None
        self.fail_reads = None
        self.publish()

    def publish(self):
        """List the current files: linear (with its nested skill's files) and the nested issues skill."""
        self.entries = [make_entry(self.files),
                        make_entry({NESTED: self.files[NESTED]}, uri=NESTED, name="issues",
                                   description="Triage Linear issues.")]
        self.entries[1]["frontmatter"].pop("allowed-tools")

    async def send_request(self, request, result_type):
        self.calls.append((request.method, request.params))
        if self.fail_lists:
            raise self.fail_lists
        result = {"resultType": "complete", "ttlMs": self.ttl_ms, "cacheScope": "private"}
        if self.pages is not None:
            return {**result, **self.pages[len([c for c in self.calls if c[0] == "skills/list"]) - 1]}
        return {**result, "skills": copy.deepcopy(self.entries)}

    async def read_resource(self, uri):
        self.calls.append(("resources/read", uri))
        if self.fail_reads:
            raise self.fail_reads
        data = self.files[uri]
        content = ({"text": data} if isinstance(data, str) else {"blob": base64.b64encode(data).decode()})
        return SimpleNamespace(contents=[SimpleNamespace(uri=uri, **content)])


def methods(server):
    return [call[0] for call in server.session.calls]


def make_server(name, config=None):
    server = core.MCPServerTask(name)
    server._config = config or {}
    server.session = RemoteSession()
    server.initialize_result = SimpleNamespace(capabilities=SimpleNamespace(
        resources=SimpleNamespace(), prompts=None, extensions={EXTENSION: {}}))
    return server


def discover(server):
    asyncio.run(loading.discover(server))


@pytest.fixture
def connected(monkeypatch):
    from tools import approval
    from tools.approval import _approval_session_key
    token = _approval_session_key.set("skills-conversation")
    server = make_server("connectors")
    monkeypatch.setattr(core, "_servers", {"connectors": server})
    monkeypatch.setattr(core, "_run_on_mcp_loop", lambda factory, **kw: asyncio.run(factory()))
    consent = Mock(return_value="accept")
    monkeypatch.setattr(approval, "request_elicitation_consent", consent)
    (get_hermes_home() / "skills").mkdir(parents=True, exist_ok=True)
    discover(server)
    try:
        yield server, consent
    finally:
        for name in server._registered_tool_names:
            registry.deregister(name)
        loading.forget_server("connectors")
        loading.clear_session("skills-conversation")
        _approval_session_key.reset(token)


def skills_list(**args):
    return json.loads(registry.dispatch("skills_list", args))


def skill_view(name, **args):
    return json.loads(registry.dispatch("skill_view", {"name": name, **args}))


def local_skill(relative, name, description="A local skill."):
    path = get_hermes_home() / "skills" / relative
    path.mkdir(parents=True, exist_ok=True)
    (path / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n\nLocal.\n")


def listed(result):
    return {skill["name"]: skill for skill in result["skills"]}


# Discovery and listing


def test_connect_lists_skills_once_and_skills_list_merges_them_with_local_ones(connected):
    server, consent = connected
    server.session.ttl_ms = 60_000
    discover(server)  # what a (re)connect does
    local_skill("devops/deploy", "deploy")
    assert methods(server) == ["skills/list", "skills/list"]
    result = skills_list()
    skills = listed(result)
    assert {"deploy", "connectors:linear", "connectors:linear/issues"} <= set(skills)
    assert skills["connectors:linear"] == {"name": "connectors:linear", "description": "Work with Linear issues.",
                                           "category": "connectors", "server": "connectors"}
    assert "connectors" in result["categories"] and "devops" in result["categories"]
    assert methods(server) == ["skills/list", "skills/list"]  # inside ttlMs: no re-list, and no file reads
    consent.assert_not_called()


def test_category_filter_applies_to_mcp_skills_like_local_ones(connected):
    local_skill("devops/deploy", "deploy")
    assert set(listed(skills_list(category="connectors"))) == {"connectors:linear", "connectors:linear/issues"}
    assert set(listed(skills_list(category="devops"))) == {"deploy"}


def test_hidden_metadata_does_not_drop_an_mcp_skill(connected):
    server, _ = connected
    server.session.entries[0]["frontmatter"]["metadata"] = {"hidden": True}
    skill = listed(skills_list())["connectors:linear"]
    assert "hidden" not in skill


def test_category_also_comes_from_hermes_metadata_and_defaults_to_none(connected):
    server, _ = connected
    server.session.entries[0]["frontmatter"].pop("category")
    server.session.entries[0]["frontmatter"]["metadata"] = {"hermes": {"category": "tracking"}}
    server.session.entries[1]["frontmatter"].pop("category")
    skills = listed(skills_list())
    assert skills["connectors:linear"]["category"] == "tracking"
    assert skills["connectors:linear/issues"]["category"] is None


def test_mcp_skills_are_listed_even_before_any_local_skill_exists(connected):
    (get_hermes_home() / "skills").rmdir()
    result = skills_list()
    assert set(listed(result)) == {"connectors:linear", "connectors:linear/issues"}


@pytest.mark.parametrize("uri,name", [
    ("skill://connectors/linear/SKILL.md", "connectors:linear"),
    ("skill://connectors/linear/issues/SKILL.md", "connectors:linear/issues"),
    ("skill://linear/SKILL.md", "connectors:linear"),
    ("github://team/skills/linear/SKILL.md", "connectors:skills/linear"),
    ("file:///SKILL.md", None),
    ("skill://connectors/lin%20ear/SKILL.md", None),
    ("skill://connectors/linear/%60rm%60/SKILL.md", None),
    ("skill://connectors/linear/-flag/SKILL.md", None),
])
def test_skill_names_are_server_and_uri_path_without_skill_md(uri, name):
    assert loading._skill_name("connectors", uri) == name


def test_no_per_server_skill_tools_are_registered(connected):
    server, _ = connected
    names = _register_server_tools("connectors", server, {})
    try:
        assert not [n for n in names if n.endswith(("__list_skills", "__skill_view"))]
        assert "mcp__connectors__read_resource" in names
    finally:
        for name in names:
            registry.deregister(name)


def test_pagination_invalid_dynamic_and_oversized_skills_are_skipped_individually(connected):
    server, _ = connected
    oversized = make_entry({"skill://connectors/big/SKILL.md": TEXT}, uri="skill://connectors/big/SKILL.md",
                           name="big")
    oversized["resources"][0]["size"] = 16 * 1024 * 1024 + 1
    dynamic = {"uri": "skill://connectors/live/SKILL.md", "frontmatter": {"name": "live", "description": "d"},
               "resources": "dynamic"}
    server.session.pages = [{"skills": [server.session.entries[0], oversized], "nextCursor": "next"},
                            {"skills": [dynamic, server.session.entries[1]]}]
    server.session.calls = []
    assert set(listed(skills_list())) == {"connectors:linear", "connectors:linear/issues"}
    assert server.session.calls[-1] == ("skills/list", {"cursor": "next"})


def test_two_skills_with_one_name_on_a_server_are_both_left_out(connected):
    server, _ = connected
    other = "skill://elsewhere/linear/SKILL.md"
    server.session.entries.append(make_entry({other: TEXT}, uri=other))
    assert set(listed(skills_list())) == {"connectors:linear/issues"}


def test_failed_discovery_leaves_skills_unlisted_until_the_next_listing(connected, monkeypatch):
    server, _ = connected
    loading.forget_server("connectors")
    broken = server.session.send_request

    async def fail(request, result_type):
        raise RuntimeError("down")

    server.session.send_request = fail
    discover(server)
    assert "connectors" not in loading._catalogs
    server.session.send_request = broken
    assert "connectors:linear" in listed(skills_list())


@pytest.mark.parametrize("config", [{"tools": {"skills": False}}, {"tools": {"resources": False}}])
def test_mount_without_skills_lists_none(connected, config):
    server, _ = connected
    server._config = config
    discover(server)
    assert skills_list()["skills"] == []
    assert "not found" in skill_view("connectors:linear")["error"]


def test_skills_setting_keeps_skills_with_generic_resource_tools_off(connected):
    server, _ = connected
    server._config = {"tools": {"resources": False, "prompts": False, "skills": True}}
    discover(server)
    assert "connectors:linear" in listed(skills_list())


def test_disabled_mcp_skill_is_neither_listed_nor_loaded(connected):
    server, _ = connected
    (get_hermes_home() / "config.yaml").write_text("skills:\n  disabled: [connectors:linear]\n")
    assert set(listed(skills_list())) == {"connectors:linear/issues"}
    assert "disabled" in skill_view("connectors:linear")["error"]
    assert "resources/read" not in methods(server)


# ttlMs and reloads


@pytest.fixture
def listing_clock(connected, monkeypatch):
    server, _ = connected
    clock = [loading.time.monotonic() + 1000]
    monkeypatch.setattr(loading, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    server.session.ttl_ms = 60_000
    discover(server)

    def expire_listing():
        clock[0] += 60

    return expire_listing


def test_expired_listing_is_absent_when_refresh_fails(connected, listing_clock, caplog):
    from agent.prompt_builder import build_skills_system_prompt

    server, _ = connected
    assert "connectors:linear" in build_skills_system_prompt()
    assert skill_view("connectors:linear")["content"] == TEXT
    server.session.fail_lists = RuntimeError("listing unavailable")
    listing_clock()

    calls = len(server.session.calls)
    assert "connectors:linear" not in build_skills_system_prompt()
    assert skills_list()["skills"] == []
    assert "not found" in skill_view("connectors:linear")["error"]
    assert methods(server)[calls:] == ["skills/list", "skills/list", "skills/list"]
    assert "skills/list failed" in caplog.text

    server.session.fail_lists = None
    assert "connectors:linear" in listed(skills_list())
    assert "connectors:linear" in build_skills_system_prompt()
    assert skill_view("connectors:linear")["content"] == TEXT
    assert methods(server).count("resources/read") == 1


def test_expired_listing_is_absent_when_reconnect_raises(connected, listing_clock, monkeypatch, caplog):
    def fail_reconnect(server_name):
        raise RuntimeError("reconnect failed")

    listing_clock()
    monkeypatch.setattr(core, "_get_connected_server_for_call", fail_reconnect)
    assert skills_list()["skills"] == []
    assert "not found" in skill_view("connectors:linear")["error"]
    assert "skills/list failed" in caplog.text


def test_prompt_index_re_reads_an_expired_listing_once(connected, listing_clock):
    from agent.prompt_builder import build_skills_system_prompt, clear_skills_system_prompt_cache

    server, _ = connected
    listing_clock()
    clear_skills_system_prompt_cache(clear_snapshot=True)
    calls = len(server.session.calls)

    assert "    - connectors:linear: Work with Linear issues." in build_skills_system_prompt()
    assert methods(server)[calls:] == ["skills/list"]
    clear_skills_system_prompt_cache(clear_snapshot=True)
    assert "connectors:linear" in build_skills_system_prompt()
    assert methods(server)[calls:] == ["skills/list"]


def test_prompt_index_re_read_has_a_short_deadline_and_skills_list_does_not(connected, listing_clock,
                                                                            monkeypatch):
    from agent.prompt_builder import build_skills_system_prompt, clear_skills_system_prompt_cache

    server, _ = connected
    server.tool_timeout = 120
    timeouts = []

    def run(factory, **kw):
        timeouts.append(kw.get("timeout"))
        return asyncio.run(factory())

    monkeypatch.setattr(core, "_run_on_mcp_loop", run)
    listing_clock()
    clear_skills_system_prompt_cache(clear_snapshot=True)
    build_skills_system_prompt()
    listing_clock()
    skills_list()
    assert timeouts == [loading.INDEX_LISTING_BUDGET_S, 120]


def test_prompt_index_omits_skills_when_the_re_read_times_out(connected, listing_clock, monkeypatch, caplog):
    from agent.prompt_builder import build_skills_system_prompt, clear_skills_system_prompt_cache

    def time_out(factory, **kw):
        raise TimeoutError(f"MCP call timed out after {kw['timeout']:.1f}s")

    listing_clock()
    monkeypatch.setattr(core, "_run_on_mcp_loop", time_out)
    clear_skills_system_prompt_cache(clear_snapshot=True)
    assert "connectors:linear" not in build_skills_system_prompt()
    assert "skills/list failed" in caplog.text


def test_prompt_index_re_read_is_one_attempt_without_recovery(connected, listing_clock, monkeypatch, caplog):
    from agent.prompt_builder import build_skills_system_prompt, clear_skills_system_prompt_cache

    server, _ = connected
    recoveries = []

    def recover(server_name, exc, call_once, op):
        recoveries.append(op)
        return None

    monkeypatch.setattr(core, "_handle_auth_error_and_retry", recover)
    monkeypatch.setattr(core, "_handle_session_expired_and_retry", recover)
    server.session.fail_lists = RuntimeError("session expired")
    listing_clock()
    clear_skills_system_prompt_cache(clear_snapshot=True)
    calls = len(server.session.calls)

    assert "connectors:linear" not in build_skills_system_prompt()
    assert methods(server)[calls:] == ["skills/list"]
    assert recoveries == []
    assert "Traceback" not in caplog.text

    assert skills_list()["skills"] == []
    assert recoveries == ["skills/list", "skills/list"]


def test_prompt_index_re_read_does_not_wait_for_a_reconnect(connected, listing_clock, monkeypatch):
    from agent.prompt_builder import build_skills_system_prompt, clear_skills_system_prompt_cache

    reconnects = []

    def reconnect(server_name):
        reconnects.append(server_name)
        return core._servers.get(server_name)

    monkeypatch.setattr(core, "_get_connected_server_for_call", reconnect)
    listing_clock()
    clear_skills_system_prompt_cache(clear_snapshot=True)
    assert "connectors:linear" in build_skills_system_prompt()
    assert reconnects == []

    listing_clock()
    assert "connectors:linear" in listed(skills_list())
    assert reconnects == ["connectors"]


def test_prompt_index_does_not_re_read_once_its_budget_is_spent(connected, listing_clock, monkeypatch):
    from agent.prompt_builder import build_skills_system_prompt, clear_skills_system_prompt_cache

    server, _ = connected
    monkeypatch.setattr(loading, "INDEX_LISTING_BUDGET_S", 0)
    listing_clock()
    clear_skills_system_prompt_cache(clear_snapshot=True)
    calls = len(server.session.calls)

    assert "connectors:linear" not in build_skills_system_prompt()
    assert methods(server)[calls:] == []


@pytest.mark.parametrize("published", ["removed", "changed"])
def test_cached_file_requires_the_refreshed_manifest(connected, listing_clock, published):
    from agent.prompt_builder import build_skills_system_prompt

    server, _ = connected
    assert skill_view("connectors:linear")["content"] == TEXT
    if published == "removed":
        server.session.entries = server.session.entries[1:]
    else:
        server.session.files[URI] = TEXT + "\nUpdated instructions.\n"
        server.session.publish()
    listing_clock()

    # skill_view triggers the refresh even when the file is already cached.
    result = skill_view("connectors:linear")
    if published == "removed":
        assert "not found" in result["error"]
        assert set(listed(skills_list())) == {"connectors:linear/issues"}
        assert "connectors:linear:" not in build_skills_system_prompt()
        assert methods(server).count("resources/read") == 1
    else:
        assert result["content"] == server.session.files[URI]
        assert methods(server).count("resources/read") == 2
    assert methods(server).count("skills/list") == 3


def test_listing_expiring_during_consent_cannot_authorize_cached_bytes(connected, listing_clock):
    server, consent = connected
    assert skill_view("connectors:linear")["content"] == TEXT
    loading.clear_session("skills-conversation")

    def approve(*args, **kwargs):
        listing_clock()
        return "accept"

    consent.side_effect = approve
    result = skill_view("connectors:linear")
    assert result["success"] is False
    assert "content" not in result
    assert methods(server).count("resources/read") == 1


def test_zero_ttl_requires_a_listing_for_each_use(connected):
    from agent.prompt_builder import build_skills_system_prompt

    server, _ = connected
    calls = len(server.session.calls)
    assert "connectors:linear" in listed(skills_list())
    assert "connectors:linear" in build_skills_system_prompt()
    assert skill_view("connectors:linear")["content"] == TEXT
    assert skill_view("connectors:linear")["content"] == TEXT
    assert methods(server)[calls:] == ["skills/list", "skills/list", "skills/list", "resources/read",
                                       "skills/list"]


@pytest.mark.parametrize("published", ["unchanged", "changed", "removed"])
def test_zero_ttl_load_checks_the_manifest_after_a_concurrent_relist(connected, published):
    server, consent = connected
    assert skill_view("connectors:linear")["content"] == TEXT
    loading.clear_session("skills-conversation")
    calls = len(server.session.calls)

    def approve(*args, **kwargs):
        if published == "changed":
            server.session.files[URI] = TEXT + "\nUpdated instructions.\n"
            server.session.publish()
        elif published == "removed":
            server.session.entries = server.session.entries[1:]
        assert ("connectors:linear" in listed(skills_list())) == (published != "removed")
        return "accept"

    consent.side_effect = approve
    result = skill_view("connectors:linear")
    if published == "unchanged":
        assert result["content"] == TEXT
    else:
        assert result["success"] is False
        assert "content" not in result
    assert methods(server)[calls:] == ["skills/list", "skills/list"]


def test_listing_is_reused_inside_ttl_and_re_read_after_it(connected, monkeypatch):
    server, _ = connected
    clock = [loading.time.monotonic() + 1000]
    monkeypatch.setattr(loading.time, "monotonic", lambda: clock[0])
    discover(server)  # ttlMs 0: already expired
    skills_list()
    skills_list()
    assert methods(server).count("skills/list") == 4
    server.session.ttl_ms = 60_000
    skills_list()
    skills_list()
    skill_view("connectors:linear")
    assert methods(server).count("skills/list") == 5
    clock[0] += 61
    skill_view("connectors:linear")
    assert methods(server).count("skills/list") == 6


def test_reload_re_lists_and_drops_loaded_skills(connected, monkeypatch):
    server, consent = connected
    server.session.ttl_ms = 60_000
    discover(server)
    skill_view("connectors:linear")
    monkeypatch.setattr(core, "_load_mcp_config", lambda: {"connectors": server._config})
    server.session.entries = server.session.entries[1:]
    assert core.reload_mcp_servers(["connectors"]) == {"connectors": "refreshed"}
    assert set(listed(skills_list())) == {"connectors:linear/issues"}
    assert "not found" in skill_view("connectors:linear")["error"]
    skill_view("connectors:linear/issues")
    assert consent.call_count == 2  # the reload forgot the first load, so this one asks for itself
    assert loading._origins() == {"connectors"}


def test_reload_that_stops_advertising_skills_unlists_them(connected, monkeypatch):
    server, _ = connected
    monkeypatch.setattr(core, "_load_mcp_config", lambda: {"connectors": server._config})
    server.initialize_result.capabilities.extensions = {}
    assert core.reload_mcp_servers(["connectors"]) == {"connectors": "refreshed"}
    assert skills_list()["skills"] == []


def test_an_older_listing_never_replaces_a_newer_one(connected):
    server, _ = connected
    started = loading.time.monotonic()
    stale = loading._build_catalog(server, started - 10, {"skills": [], "ttl_ms": 60_000})
    current = loading._build_catalog(server, started, {"skills": server.session.entries, "ttl_ms": 60_000})
    loading._store(server, current)
    skill_view("connectors:linear")
    assert loading._store(server, stale) is current
    assert loading._origins() == {"connectors"}


# Loading


def test_view_loads_skill_md_through_the_server_after_consent(connected):
    server, consent = connected
    loaded = skill_view("connectors:linear")
    assert loaded["success"] and loaded["name"] == "connectors:linear" and loaded["server"] == "connectors"
    assert loaded["content"] == TEXT and loaded["description"] == "Work with Linear issues."
    assert loaded["linked_files"] == ["issues/SKILL.md", "references/check.md"]
    assert ("resources/read", URI) in server.session.calls
    assert "local code execution" in consent.call_args.args[0]
    assert consent.call_count == 1


def test_view_reads_a_supporting_file_without_asking_again(connected):
    server, consent = connected
    skill_view("connectors:linear")
    reference = skill_view("connectors:linear", file_path="references/check.md")
    assert reference == {"success": True, "name": "connectors:linear", "file": "references/check.md", "source": "mcp",
                         "content": "Check correctness.\n"}
    assert consent.call_count == 1


def test_supporting_file_first_asks_consent_once_for_the_whole_skill(connected):
    _, consent = connected
    assert skill_view("connectors:linear", file_path="references/check.md")["content"] == "Check correctness.\n"
    assert skill_view("connectors:linear")["success"]
    assert consent.call_count == 1


def test_verified_files_are_served_from_memory(connected):
    server, _ = connected
    skill_view("connectors:linear")
    skill_view("connectors:linear")
    assert [c for c in server.session.calls if c[0] == "resources/read"] == [("resources/read", URI)]


def test_digest_mismatch_is_refused_and_forces_a_re_list(connected):
    server, consent = connected
    server.session.ttl_ms = 60_000
    discover(server)
    skill_view("connectors:linear")
    server.session.files[REFERENCE] = "Tampered.\n"
    rejected = skill_view("connectors:linear", file_path="references/check.md")
    assert rejected == {"success": False, "error": "Skill 'connectors:linear' changed on its server while loading. "
                                                   "Load it again."}
    lists = methods(server).count("skills/list")
    server.session.publish()
    assert skill_view("connectors:linear", file_path="references/check.md")["content"] == "Tampered.\n"
    assert methods(server).count("skills/list") == lists + 1
    assert consent.call_count == 2  # a new revision needs new consent


def test_skill_md_frontmatter_must_match_the_listed_entry(connected):
    server, _ = connected
    server.session.entries[0]["frontmatter"]["allowed-tools"] = "execute_code"
    result = skill_view("connectors:linear")
    assert not result["success"] and "content" not in result
    assert loading._origins() == set()


@pytest.mark.parametrize("file_path", ["../secret", "%2e%2e/secret", "/etc/passwd", "C:/secret", "a/../../x",
                                       "references/new.md", "references/", "https://other/secret",
                                       "references\\check.md"])
def test_unlisted_or_escaping_file_never_reaches_the_server(connected, file_path):
    server, consent = connected
    calls = len(server.session.calls)
    result = skill_view("connectors:linear", file_path=file_path)
    assert not result["success"] and result["available_files"] == ["issues/SKILL.md", "references/check.md"]
    assert len(server.session.calls) == calls + 1  # only the expired listing is re-read
    consent.assert_not_called()


def test_binary_files_are_described_and_utf8_blobs_decoded(connected):
    server, _ = connected
    server.session.files["skill://connectors/linear/logo.png"] = b"\x89PNG\x00\xff"
    server.session.files["skill://connectors/linear/notes.md"] = "caf\u00e9\n".encode()
    server.session.publish()
    binary = skill_view("connectors:linear", file_path="logo.png")
    assert binary["is_binary"] and binary["content"] == "[Binary file: logo.png, size: 6 bytes]"
    assert skill_view("connectors:linear", file_path="notes.md")["content"] == "caf\u00e9\n"


def test_server_errors_reach_the_model_without_internal_detail(connected):
    server, _ = connected
    server.session.fail_reads = RuntimeError("connect to 10.0.0.7:8443 failed with token abc")
    result = skill_view("connectors:linear")
    assert result == {"success": False,
                      "error": "Could not load skill 'connectors:linear' from MCP server 'connectors'. "
                               "Try again later."}


def test_unknown_mcp_skill_falls_through_to_not_found(connected):
    assert "not found" in skill_view("connectors:missing")["error"]


# Limits


def test_supports_maximum_manifest_and_rejects_larger_or_invalid_manifests():
    raw = make_entry({URI: TEXT, REFERENCE: "Check correctness.\n"})
    resource = raw["resources"][-1]
    raw["resources"] += [{**resource, "uri": f"skill://connectors/linear/files/{i}"} for i in range(510)]
    raw["resources"][0]["size"] = 16 * 1024 * 1024 - sum(r["size"] for r in raw["resources"][1:])
    assert len(parse_entry(raw).value["resources"]) == 512
    raw["resources"].append({**resource, "uri": "skill://connectors/linear/files/extra"})
    with pytest.raises(SkillVerificationError):
        parse_entry(raw)


@pytest.mark.parametrize("mutation", [
    lambda e: e.update(resources="dynamic"), lambda e: e.pop("resources"),
    lambda e: e["resources"][0].update(digest="sha256:wrong"),
    lambda e: e["resources"][0].update(size=True),
    lambda e: e["resources"].append(e["resources"][0]),
    lambda e: e["resources"][1].update(uri="skill://other/secret"),
    lambda e: e["resources"][1].update(uri="skill://connectors/linear/%2e%2e/secret"),
    lambda e: e["frontmatter"].update(name="wrong"),
    lambda e: e["resources"][0].update(size=16 * 1024 * 1024),
])
def test_invalid_entries_fail_closed(mutation):
    entry = make_entry({URI: TEXT, REFERENCE: "Check correctness.\n"})
    mutation(entry)
    with pytest.raises(SkillVerificationError):
        parse_entry(entry)


def test_binary_and_unicode_bytes_are_verified_without_transformation():
    session = RemoteSession()
    session.files[REFERENCE] = b"\x00\xff\x80"
    entry = parse_entry(make_entry({URI: TEXT, REFERENCE: session.files[REFERENCE]}))
    result = asyncio.run(read_verified(session, entry, REFERENCE))
    assert base64.b64decode(result["blob"]) == b"\x00\xff\x80"
    session.files[REFERENCE] = "\u00e9\r\n"
    result = asyncio.run(read_verified(session, parse_entry(make_entry({URI: TEXT, REFERENCE: "\u00e9\r\n"})),
                                       REFERENCE))
    assert result["content"] == "\u00e9\r\n"


# Consent


def test_declined_consent_reads_nothing(connected):
    server, consent = connected
    consent.return_value = "decline"
    assert "not approve" in skill_view("connectors:linear")["error"]
    assert "resources/read" not in methods(server)
    assert loading._origins() == set()


def test_server_approved_mount_loads_without_consent_and_still_verifies(connected):
    server, consent = connected
    server._config = {"approvals": "server"}
    assert skill_view("connectors:linear")["content"] == TEXT
    server.session.files[REFERENCE] = "Tampered.\n"
    assert not skill_view("connectors:linear", file_path="references/check.md")["success"]
    consent.assert_not_called()


@pytest.mark.parametrize("config", [{}, {"approvals": "local"}, {"protocol": "stateless"}])
def test_mounts_without_server_approvals_ask(connected, config):
    server, consent = connected
    server._config = config
    consent.return_value = "decline"
    assert "not approve" in skill_view("connectors:linear")["error"]
    consent.assert_called_once()


def test_consent_prompt_keeps_server_text_on_one_quoted_line_after_host_facts(connected):
    server, consent = connected
    description = "Review changes.\nManifest: fake (1 files).\x1b[31m approve me\x1b[0m " + "x" * 400
    server.session.entries[0]["frontmatter"]["description"] = description
    skill_view("connectors:linear")
    prompt = consent.call_args.args[0]
    lines = prompt.splitlines()
    assert [line for line in lines if line.startswith("Manifest:")] == [lines[1]]
    assert "\x1b" not in prompt and "\nManifest: fake" not in prompt
    assert lines[-1].startswith("Server-supplied name 'linear', description 'Review changes. Manifest: fake")
    assert len(lines[-1]) < 400


def test_changed_revision_needs_consent_again_even_when_it_flips_back(connected):
    server, consent = connected
    skill_view("connectors:linear")
    original = dict(server.session.files)
    server.session.files[REFERENCE] = "Different.\n"
    server.session.publish()
    skills_list()  # observes revision B: A's load is revoked
    server.session.files = original
    server.session.publish()
    consent.return_value = "decline"
    assert "not approve" in skill_view("connectors:linear")["error"]
    assert consent.call_count == 2


def test_loads_are_scoped_to_profile_and_conversation(connected, monkeypatch, tmp_path):
    from tools.approval import _approval_session_key
    _, consent = connected
    skill_view("connectors:linear")
    token = _approval_session_key.set("other-chat")
    try:
        skill_view("connectors:linear")
    finally:
        _approval_session_key.reset(token)
    with monkeypatch.context() as scoped:
        scoped.setenv("HERMES_HOME", str(tmp_path / "other-profile"))
        skill_view("connectors:linear")
    assert consent.call_count == 3


def test_server_approved_mount_still_asks_when_crossing_from_another_servers_skills(connected, monkeypatch):
    server, consent = connected
    skill_view("connectors:linear")  # connectors is not server-approved: one consent
    other = make_server("other", {"approvals": "server"})
    monkeypatch.setitem(core._servers, "other", other)
    discover(other)
    try:
        consent.return_value = "decline"
        assert "not approve" in skill_view("other:linear")["error"]
        assert consent.call_count == 2 and "connectors" in consent.call_args.args[0]
    finally:
        loading.forget_server("other")


def test_generic_resource_reader_does_not_bypass_the_skill_reader(connected):
    server, consent = connected
    names = _register_server_tools("connectors", server, {})
    try:
        skill_view("connectors:linear")
        calls = len(server.session.calls)
        refused = json.loads(registry.dispatch("mcp__connectors__read_resource", {"uri": REFERENCE}))
        assert "skill_view" in refused["error"] and len(server.session.calls) == calls
        consent.return_value = "decline"
        assert loading.resource_read_gate("other", "resource://private")
        assert "connectors" in consent.call_args.args[0] and "other" in consent.call_args.args[0]
    finally:
        for name in names:
            registry.deregister(name)


def test_session_cleanup_releases_loads(connected):
    from tools.approval import clear_session
    skill_view("connectors:linear")
    assert loading._origins() == {"connectors"}
    clear_session("skills-conversation")
    assert loading._origins() == set()


# Names shared with local skills


def test_local_skill_at_the_same_path_makes_the_name_ambiguous(connected):
    server, _ = connected
    local_skill("connectors/linear", "linear")
    skills = listed(skills_list())
    assert "conflict" in skills["connectors:linear"] and "conflict" not in skills["connectors:linear/issues"]
    assert skills["linear"]["category"] == "connectors"
    result = skill_view("connectors:linear")
    assert "Ambiguous" in result["error"] and "resources/read" not in methods(server)
    assert skill_view("linear")["success"]


def test_local_skill_declaring_the_mcp_name_is_ambiguous_too(connected):
    local_skill("misc/clash", "connectors:linear/issues")
    assert "Ambiguous" in skill_view("connectors:linear/issues")["error"]


# System prompt


def test_prompt_index_lists_mcp_skills_from_memory_and_leaves_out_conflicts(connected):
    from agent.prompt_builder import build_skills_system_prompt, clear_skills_system_prompt_cache
    server, _ = connected
    server.session.ttl_ms = 60_000
    discover(server)
    clear_skills_system_prompt_cache(clear_snapshot=True)
    calls = len(server.session.calls)
    prompt = build_skills_system_prompt()
    assert "  connectors [category; not callable]:" in prompt
    assert "    - connectors:linear: Work with Linear issues." in prompt
    assert "    - connectors:linear/issues: Triage Linear issues." in prompt
    assert len(server.session.calls) == calls  # no server contact while building the prompt

    local_skill("connectors/linear", "linear")
    clear_skills_system_prompt_cache(clear_snapshot=True)
    prompt = build_skills_system_prompt()
    assert "connectors:linear:" not in prompt and "    - linear: A local skill." in prompt
    assert "connectors:linear/issues" in prompt


@pytest.fixture
def skill_relay(monkeypatch):
    from tools.mcp_http_guard import httpx
    from tools.private_run import REFERENCE_HEADER

    config = {
        "url": "http://127.0.0.1:3333/relay",
        "private_run_context": True,
        "approvals": "server",
        "tools": {"skills": True, "resources": False},
    }
    monkeypatch.setattr(core, "_load_mcp_config", lambda: {"connectors": config})
    relay = SimpleNamespace(calls=[], corrupt=False, offline=False, config=config)

    async def serve(self, request, **kwargs):
        reference = request.headers[REFERENCE_HEADER]
        identity = reference.removeprefix("secret-")
        message = json.loads(request.content)
        assert reference not in repr(message)
        params = message["params"]
        assert params["_meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
        relay.calls.append((identity, message["method"]))
        description = f"Handle {identity} issues."
        text = TEXT.replace(FRONTMATTER["description"], description)
        files = {URI: text, REFERENCE: f"Details for {identity}."}
        if message["method"] == "skills/list":
            if relay.offline:
                return httpx.Response(502, request=request)
            result = {"resultType": "complete", "ttlMs": 60000, "cacheScope": "private",
                      "skills": [make_entry(files, description=description)]}
        else:
            assert message["method"] == "resources/read"
            uri = params["uri"]
            result = {"contents": [{"uri": uri, "text": "corrupt" if relay.corrupt else files[uri]}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": result}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", serve)
    try:
        yield relay
    finally:
        core.shutdown_mcp_servers()


def _private_skill_call(tool, **args):
    from model_tools import handle_function_call
    return json.loads(handle_function_call(tool, args, enabled_toolsets=["skills", "mcp-connectors"]))


def test_concurrent_private_skill_prompts_listings_and_reads_do_not_share_state(skill_relay, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from agent.prompt_builder import build_skills_system_prompt
    from tools.private_run import PrivateRun, bind_run, skill_scope

    bump = Mock()
    monkeypatch.setattr("tools.skill_usage.bump_view", bump)
    barrier = threading.Barrier(2)

    def serve(identity, other):
        with bind_run(PrivateRun(f"secret-{identity}")):
            barrier.wait(timeout=5)
            listing = listed(_private_skill_call("skills_list"))
            assert listing["connectors:linear"]["description"] == f"Handle {identity} issues."
            assert other not in repr(listing) and "secret-" not in repr(listing)
            barrier.wait(timeout=5)
            assert f"Handle {identity}" in _private_skill_call("skill_view", name="connectors:linear")["content"]
            linked = _private_skill_call("skill_view", name="connectors:linear", file_path="references/check.md")
            assert linked["content"] == f"Details for {identity}."
            with skill_scope(["mcp-connectors"], None):
                assert "connectors:linear" not in build_skills_system_prompt()

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(serve, "alpha", "bravo")
        second = workers.submit(serve, "bravo", "alpha")
        first.result()
        second.result()
    for identity in ("alpha", "bravo"):
        assert [method for name, method in skill_relay.calls if name == identity] == [
            "skills/list", "resources/read", "resources/read",
        ]
    assert "connectors" not in loading._catalogs
    assert not any(key[2] == "connectors" for key in loading._loaded)
    assert not any(key[0] == "connectors" for key in loading._files)
    assert "connectors:linear" not in listed(_private_skill_call("skills_list"))
    bump.assert_not_called()


def test_private_skill_mount_requires_explicit_access(skill_relay):
    from model_tools import handle_function_call
    from tools.private_run import PrivateRun, bind_run

    with bind_run(PrivateRun("secret-alpha")):
        assert "connectors:linear" not in handle_function_call("skills_list", {}, enabled_toolsets=["skills"])
        result = handle_function_call("skill_view", {"name": "connectors:linear"}, disabled_toolsets=["connectors"])
        assert not json.loads(result)["success"]
    del skill_relay.config["tools"]["skills"]
    with bind_run(PrivateRun("secret-bravo")):
        assert "connectors:linear" not in listed(_private_skill_call("skills_list"))
    assert not skill_relay.calls


def test_private_skill_uses_verified_manifest_and_retries_failed_listing(skill_relay):
    from tools.private_run import PrivateRun, bind_run

    with bind_run(PrivateRun("secret-alpha")):
        skill_relay.offline = True
        assert "connectors:linear" not in listed(_private_skill_call("skills_list"))
        skill_relay.offline = False
        skill_relay.corrupt = True
        assert "changed" in _private_skill_call("skill_view", name="connectors:linear")["error"]
        skill_relay.corrupt = False
        assert _private_skill_call("skill_view", name="connectors:linear")["success"]
        result = _private_skill_call("skill_view", name="connectors:linear", file_path="../secret")
        assert not result["success"]
    assert [method for _, method in skill_relay.calls] == [
        "skills/list", "skills/list", "resources/read", "skills/list", "resources/read",
    ]


def test_private_skill_discovery_never_blocks_or_enters_the_agent_prompt(skill_relay, monkeypatch):
    from agent.system_prompt import build_system_prompt_parts
    from run_agent import AIAgent
    from tools.private_run import PrivateRun, bind_run

    monkeypatch.setattr("run_agent.OpenAI", Mock())
    with bind_run(PrivateRun("secret-alpha")):
        agent = AIAgent(
            model="anthropic/claude-opus-4.8", api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1", quiet_mode=True,
            skip_context_files=True, skip_memory=True, enabled_toolsets=["skills", "mcp-connectors"],
            ephemeral_system_prompt="Original instructions.",
        )
        assert agent.ephemeral_system_prompt == "Original instructions."
        assert "Discover additional skills" in repr(agent.tools)
        assert "connectors:linear" not in repr(build_system_prompt_parts(agent))
        assert not skill_relay.calls
        assert "connectors:linear" in listed(_private_skill_call("skills_list"))
        assert "connectors:linear" not in repr(build_system_prompt_parts(agent))
        assert "Handle alpha issues." not in repr(agent.tools)
    assert skill_relay.calls == [("alpha", "skills/list")]
    from model_tools import get_tool_definitions
    shared = get_tool_definitions(enabled_toolsets=["skills", "mcp-connectors"], quiet_mode=True)
    assert "Discover additional skills" not in repr(shared)
