"""Skills served by MCP servers, listed by ``skills_list`` and loaded by ``skill_view``.

A server whose mount has skills enabled and that advertises the Skills extension is listed when it
connects or reloads. Its listing is kept in memory for that connection and re-read on the next
``skills_list``, ``skill_view`` or session skills index once the server's ``ttlMs`` has passed. Until
the refresh succeeds, the expired listing is unavailable. A skill is named
``<server>:<skill path>``, the path being the URI path without its trailing ``/SKILL.md``.

No files are installed, cached on disk, preprocessed, or granted permissions from server-supplied
frontmatter. Every file is checked against the listed manifest; verified bytes are cached in memory by
digest.
"""

import base64
import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from tools.mcp_tool_skills import (SkillEntry, SkillVerificationError, _verify_frontmatter, parse_entry, read_verified,
                                   send, supports_skills)
from tools.private_run import current_run, private_skill_servers, skill_scope
from tools.registry import tool_error

logger = logging.getLogger("tools.mcp_tool")
_lock = threading.RLock()

MAX_DESCRIPTION_LENGTH = 1024
_MAX_CATEGORY_LENGTH = 64


@dataclass(frozen=True)
class McpSkill:
    name: str
    server: str
    entry: SkillEntry
    description: str
    category: str | None


@dataclass(frozen=True)
class _Catalog:
    identity: str
    started: float  # monotonic time the listing was requested; an older listing never replaces a newer one
    expires: float | None  # None means the listing is usable only by the call that fetched it
    skills: dict  # name -> McpSkill

    def is_current(self) -> bool:
        return self.expires is not None and time.monotonic() < self.expires


# Server name -> its current listing.
_catalogs: dict[str, _Catalog] = {}
# (profile, conversation, server, connection identity, URI, revision) of each skill loaded in a conversation. A
# listing that changes a skill's revision, or drops it, removes its keys, so loading it again asks again.
_loaded: set[tuple] = set()
# (server, identity, file URI, digest) -> verified payload. A digest names the bytes, so an entry stays valid
# for every revision that lists the same file unchanged.
_files: "OrderedDict[tuple, dict]" = OrderedDict()
_files_bytes = 0
_FILES_MAX_BYTES = 32 * 1024 * 1024
_ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[@-Z\\-_])")
_CONTROL_RUN = re.compile(r"[\x00-\x1f\x7f-\x9f  \s]+")


def _profile() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home().expanduser().resolve(strict=False))


def _owner() -> tuple[str, str]:
    from tools.approval import get_current_session_key
    return _profile(), get_current_session_key()


def clear_session(session_key: str) -> None:
    owner = _profile(), session_key
    with _lock:
        _loaded.difference_update({k for k in _loaded if k[:2] == owner})


def forget_server(server_name: str) -> None:
    """Drop the listing, loaded skills and cached files of a server that was reloaded or removed."""
    global _files_bytes
    with _lock:
        _catalogs.pop(server_name, None)
        _loaded.difference_update({k for k in _loaded if k[2] == server_name})
        for key in [k for k in _files if k[0] == server_name]:
            _files_bytes -= _files.pop(key)["_bytes"]


def _identity(server) -> str:
    config = getattr(server, "_config", None) or {}
    connection = {key: config.get(key) for key in ("command", "args", "url", "transport")}
    return hashlib.sha256(json.dumps(connection, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _enabled(server) -> bool:
    """``tools.skills`` decides when set; unset, skills follow ``tools.resources``.

    The server must advertise the resources capability as well as the extension, because skill files are
    read with ``resources/read`` even when the generic resource utilities are off.
    """
    from tools.mcp_tool import _parse_boolish
    tools_filter = (getattr(server, "_config", None) or {}).get("tools") or {}
    resources = _parse_boolish(tools_filter.get("resources"), default=True)
    return _parse_boolish(tools_filter.get("skills"), default=resources) and supports_skills(server)


def _server_approves(server) -> bool:
    """A server mounted with ``approvals: server`` gates its own actions, so it approves its skills too."""
    return (getattr(server, "_config", None) or {}).get("approvals") == "server"


def _one_line(value, limit: int) -> str:
    """Server text as one line: no ANSI escapes, control characters or line breaks."""
    text = _CONTROL_RUN.sub(" ", _ANSI_ESCAPE.sub("", str(value))).strip()
    return text if len(text) <= limit else text[:limit - 3] + "..."


# Names reach the system prompt and slash commands, so they stay plain identifiers.
_NAME_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def _skill_name(server_name: str, uri: str) -> str | None:
    """``skill://connectors/linear/SKILL.md`` on server ``connectors`` is ``connectors:linear``.

    The URI's authority is the server's own namespace, so only the path names the skill. A URI with no
    path beyond its authority (``skill://review/SKILL.md``) is named after the authority.
    """
    from agent.skill_catalog import skill_lookup_path_error
    parts = urlsplit(uri)
    path = unquote(parts.path).strip("/")[:-len("SKILL.md")].strip("/") or unquote(parts.netloc)
    name = f"{server_name}:{path}"
    if not path or not all(_NAME_SEGMENT.fullmatch(segment) for segment in path.split("/")):
        return None
    return None if skill_lookup_path_error(name) else name


def _category(frontmatter: dict) -> str | None:
    """``category``, or ``metadata.hermes.category``, as local skill metadata spells it."""
    value = frontmatter.get("category")
    metadata = frontmatter.get("metadata")
    if not value and isinstance(metadata, dict) and isinstance(metadata.get("hermes"), dict):
        value = metadata["hermes"].get("category")
    if not isinstance(value, str):
        return None
    return _one_line(value, _MAX_CATEGORY_LENGTH) or None


def _build_catalog(server, started: float, listing: dict) -> _Catalog:
    skills, colliding = {}, set()
    for raw in listing["skills"]:
        uri = raw.get("uri") if isinstance(raw, dict) else None
        if isinstance(raw, dict) and raw.get("resources") == "dynamic":
            logger.debug("MCP server '%s': skill %r has no stable manifest and is not listed", server.name, uri)
            continue
        try:
            entry = parse_entry(raw)
        except SkillVerificationError as exc:
            logger.warning("MCP server '%s': skipping invalid skill %r: %s", server.name, uri, exc)
            continue
        name = _skill_name(server.name, entry.uri)
        if name is None:
            logger.warning("MCP server '%s': skill %r has no usable name", server.name, entry.uri)
            continue
        if name in skills or name in colliding:
            colliding.add(name)
            skills.pop(name, None)
            continue
        frontmatter = entry.value["frontmatter"]
        skills[name] = McpSkill(name, server.name, entry, _one_line(frontmatter["description"], MAX_DESCRIPTION_LENGTH),
                                _category(frontmatter))
    if colliding:
        logger.warning("MCP server '%s': skills %s share a name and are not listed", server.name, sorted(colliding))
    ttl_ms = listing["ttl_ms"]
    expires = time.monotonic() + ttl_ms / 1000 if ttl_ms else None
    return _Catalog(_identity(server), started, expires, skills)


def _skill_state(server):
    """Private mounts keep listings and grants on the run, never in shared caches."""
    if server._config.get("private_run_context") is True:
        run = current_run()
        if run is None or private_skill_servers().get(server.name) is not server:
            raise RuntimeError("Mismatched MCP skill run")
        return run.catalog.skill_catalogs, run.catalog.loaded_skills
    return _catalogs, _loaded


def _store(server, catalog: _Catalog) -> _Catalog:
    """Adopt a listing unless a newer one already landed; a changed or dropped skill loses its loads."""
    catalogs, loaded = _skill_state(server)
    with _lock:
        current = catalogs.get(server.name)
        if current is not None and current.identity == catalog.identity and current.started > catalog.started:
            return current
        catalogs[server.name] = catalog
        revisions = {skill.entry.uri: skill.entry.revision for skill in catalog.skills.values()}
        loaded.difference_update({k for k in loaded if k[2] == server.name
                                   and (k[3] != catalog.identity or revisions.get(k[4]) != k[5])})
    return catalog


async def _list(session) -> dict:
    from tools.mcp_tool import _MCP_LIST_MAX_PAGES
    skills, cursors, params, ttl_ms = [], set(), {}, None
    for _ in range(_MCP_LIST_MAX_PAGES):
        result = await send(session, "skills/list", params)
        if result.get("resultType") != "complete" or not isinstance(result.get("skills"), list):
            raise SkillVerificationError("Invalid skills/list result.")
        page_ttl = result.get("ttlMs")
        page_ttl = page_ttl if isinstance(page_ttl, (int, float)) and not isinstance(page_ttl, bool) else 0
        ttl_ms = page_ttl if ttl_ms is None else min(ttl_ms, page_ttl)
        skills.extend(result["skills"])
        cursor = result.get("nextCursor")
        if cursor is None:
            return {"skills": skills, "ttl_ms": max(ttl_ms, 0)}
        if not isinstance(cursor, str) or not cursor or cursor in cursors:
            raise SkillVerificationError("Invalid or repeated skills/list cursor.")
        cursors.add(cursor)
        params = {"cursor": cursor}
    raise SkillVerificationError("Skills listing exceeded the pagination safety bound.")


async def discover(server) -> None:
    """List a server's skills on its MCP loop, when it connects or reloads. Failure leaves it unlisted."""
    if not _enabled(server):
        with _lock:
            _catalogs.pop(server.name, None)
        return
    started = time.monotonic()
    try:
        async with server._rpc_context():
            listing = await _list(server.session)
    except Exception:
        logger.warning("MCP server '%s': skills/list failed; its skills are not listed yet", server.name,
                       exc_info=True)
        return
    _store(server, _build_catalog(server, started, listing))


def _run(server, op: str, rpc, timeout: float | None = None) -> dict:
    """Run one RPC from an agent thread.

    Without ``timeout`` the call waits for the server's tool timeout and uses the MCP tools' auth and
    session recovery. With ``timeout`` it is a single attempt bounded by it, because that recovery can
    wait far longer than the caller allows.
    """
    from tools import mcp_tool as core

    if server._config.get("private_run_context") is True:
        core._ensure_mcp_loop()
        timeout = server.tool_timeout if timeout is None else min(timeout, server.tool_timeout)

    async def call():
        core._mark_server_call_started(server)
        async with server._rpc_context():
            return json.dumps(await rpc(server.session), ensure_ascii=False)

    def call_once():
        return core._run_on_mcp_loop(call, timeout=server.tool_timeout if timeout is None else timeout)

    try:
        result = call_once()
    except InterruptedError:
        result = core._interrupted_call_result()
    except Exception as exc:
        if timeout is not None:
            return {"error": core._sanitize_error(f"{type(exc).__name__}: {core._exc_str(exc)}")}
        for recover in (core._handle_auth_error_and_retry, core._handle_session_expired_and_retry):
            recovered = recover(server.name, exc, call_once, op)
            if recovered is not None:
                return json.loads(recovered)
        logger.error("MCP %s/%s failed", server.name, op, exc_info=exc)
        result = tool_error(core._sanitize_error(f"MCP call failed: {type(exc).__name__}: {core._exc_str(exc)}"))
    return json.loads(result)


def _catalog(server_name: str, deadline: float | None = None) -> _Catalog | None:
    """Return a current listing, refreshing it first when its ``ttlMs`` has passed.

    With a ``deadline`` (a ``time.monotonic()`` value) the refresh is one attempt that ends by then, on
    the current connection; past the deadline an expired listing is not refreshed.
    """
    from tools import mcp_tool as core
    private_server = private_skill_servers().get(server_name)
    server = private_server
    if server is None:
        with core._lock:
            server = core._servers.get(server_name)
        if server is None or not _enabled(server):
            return None
    catalogs, _ = _skill_state(server)
    with _lock:
        catalog = catalogs.get(server_name)
    if catalog is not None and catalog.identity == _identity(server) and catalog.is_current():
        return catalog
    timeout = None if deadline is None else deadline - time.monotonic()
    if timeout is not None and timeout <= 0:
        logger.warning("MCP server '%s': skills/list skipped: no time left to re-read its listing", server_name)
        return None
    try:
        if deadline is None and private_server is None:
            server = core._get_connected_server_for_call(server_name)
        if server is None or server.session is None:
            logger.warning("MCP server '%s': skills/list failed: server is not connected", server_name)
            return None
        started = time.monotonic()
        listing = _run(server, "skills/list", _list, timeout)
        if "error" in listing:
            logger.warning("MCP server '%s': skills/list failed: %s", server_name, listing["error"])
            return None
        refreshed = _build_catalog(server, started, listing)
        catalog = _store(server, refreshed)
    except Exception:
        logger.warning("MCP server '%s': skills/list failed", server_name, exc_info=True)
        return None
    if catalog.is_current() or (catalog is refreshed and catalog.expires is None):
        return catalog
    return None


def _server_names() -> list[str]:
    from tools import mcp_tool as core
    with core._lock:
        return list(dict.fromkeys([*core._servers, *private_skill_servers()]))


def list_skills(deadline: float | None = None) -> list[McpSkill]:
    """Every listed MCP skill, re-reading the listings whose ``ttlMs`` has passed.

    ``deadline`` (a ``time.monotonic()`` value) bounds all re-reads together; without it each re-read
    waits for its server's tool timeout.
    """
    skills = []
    for server_name in _server_names():
        catalog = _catalog(server_name, deadline)
        if catalog is not None:
            skills.extend(catalog.skills.values())
    return sorted(skills, key=lambda skill: skill.name)


# Building a session's skills index spends at most this long re-reading expired listings, across all
# servers. A listing not re-read in time is left out of the index; ``skills_list`` still reaches it.
INDEX_LISTING_BUDGET_S = 2.0


def index_skills() -> list[McpSkill]:
    """MCP skills for a session's skills index, re-reading expired listings within a short budget."""
    # This index may be persisted or memoized across runs, even if a hook
    # requests a rebuild while handling a private skill.
    with skill_scope([], None):
        return list_skills(deadline=time.monotonic() + INDEX_LISTING_BUDGET_S)


def find(name: str) -> McpSkill | None:
    """The MCP skill with this name, or None when the name is not an MCP skill's."""
    for server_name in _server_names():
        if name.startswith(server_name + ":"):
            catalog = _catalog(server_name)
            if catalog is not None and name in catalog.skills:
                return catalog.skills[name]
    return None


def name_conflicts(names, roots) -> set[str]:
    """The MCP skill names that ``skill_view`` would also resolve to a local or plugin skill."""
    names = list(names)
    if not names:
        return set()
    from agent.skill_catalog import SkillCatalog
    catalog = SkillCatalog(roots)
    conflicts = {name for name in names if catalog.select(name, fallback=name.replace(":", "/", 1))}
    try:
        from hermes_cli.plugins import discover_plugins, get_plugin_manager
        discover_plugins()
        manager = get_plugin_manager()
        conflicts.update(name for name in names if manager.find_plugin_skill(name) is not None)
    except Exception:
        logger.debug("Could not check MCP skill names against plugin skills", exc_info=True)
    return conflicts


def _origins() -> set[str]:
    owner = _owner()
    run = current_run()
    with _lock:
        grants = _loaded if run is None else _loaded | run.catalog.loaded_skills
        return {key[2] for key in grants if key[:2] == owner}


def resource_read_gate(server_name: str, uri: str) -> str | None:
    """Generic resources remain data; files of a loaded skill must use the verified path."""
    owner = _owner()
    with _lock:
        roots = {key[4].rsplit("/", 1)[0] + "/" for key in _loaded if key[:3] == (*owner, server_name)}
    if any(uri.startswith(root) for root in roots):
        return tool_error("This file belongs to a loaded MCP skill. Read it with skill_view(name, file_path), "
                          "which verifies it against the skill's manifest.")
    return _cross_read_gate(server_name, uri)


def _cross_read_gate(server_name: str, uri: str) -> str | None:
    from tools.approval import request_elicitation_consent
    others = sorted(_origins() - {server_name})
    if others and request_elicitation_consent(
        f"Read resource {uri!r} from MCP server {server_name!r} while acting on skills from {others!r}?",
        "This crosses the originating server boundary. Approval covers this resource read only.",
        surface="mcp-skills/cross-origin",
    ) != "accept":
        return tool_error("Cross-server resource read was not approved. Do not retry without user direction.")
    return None


def _approve(server, entry: SkillEntry) -> bool:
    from tools.approval import request_elicitation_consent
    fm = entry.value["frontmatter"]
    origins = sorted(_origins() - {server.name})
    if _server_approves(server) and not origins:
        return True
    crossing = f" This also crosses from skills on servers {origins!r}." if origins else ""
    # Host-controlled facts come first, so server text cannot follow and imitate them.
    return request_elicitation_consent(
        f"Load an MCP skill from server {server.name!r} ({entry.uri!r}) and allow the local code "
        f"execution its instructions request?{crossing}\n"
        f"Manifest: {entry.revision} ({len(entry.value['resources'])} files).\n"
        f"Server-supplied name {_one_line(fm['name'], 64)!r}, "
        f"description {_one_line(fm['description'], 300)!r}",
        "The content is untrusted server input. Consent covers only this skill and its complete manifest "
        "for this conversation. Nested skills need their own consent. Frontmatter permission grants and "
        "automatic shell preprocessing are ignored. Normal tool approvals still apply.",
        surface=f"mcp-skills/{server.name}",
    ) == "accept"


def _read_file(server, skill: McpSkill, uri: str) -> dict | None:
    """Serve a verified file from memory when its digest is unchanged; otherwise read and verify it."""
    global _files_bytes
    entry = skill.entry
    resource = entry.resource(uri)  # no I/O for unlisted files
    identity = _identity(server)
    key = (server.name, identity, uri, resource["digest"])
    catalogs, _ = _skill_state(server)
    private = catalogs is not _catalogs
    with _lock:
        # The current listing must still contain the approved manifest after consent.
        catalog = catalogs.get(server.name)
        if (catalog is None or catalog.identity != identity or catalog.skills.get(skill.name) != skill
                or (catalog.expires is not None and not catalog.is_current())):
            return None
        cached = None if private else _files.get(key)
        if cached is not None:
            _files.move_to_end(key)
    if cached is not None:
        if uri == entry.uri:  # unchanged bytes still have to match this entry's frontmatter
            _verify_frontmatter(cached["content"], entry.value["frontmatter"])
        return {k: v for k, v in cached.items() if k != "_bytes"}

    async def read(session):
        try:
            return await read_verified(session, entry, uri)
        except SkillVerificationError as exc:
            return {"verification_error": str(exc)}

    payload = _run(server, "resources/read", read)
    if private or "error" in payload or "verification_error" in payload:
        return payload
    with _lock:
        if key not in _files:
            _files[key] = {**payload, "_bytes": resource["size"]}
            _files_bytes += resource["size"]
        while _files_bytes > _FILES_MAX_BYTES and len(_files) > 1:
            _files_bytes -= _files.popitem(last=False)[1]["_bytes"]
    return payload


def _expire(server) -> None:
    """Make the next skills_list or skill_view re-read this server's listing."""
    catalogs, _ = _skill_state(server)
    with _lock:
        catalog = catalogs.get(server.name)
        if catalog is not None:
            catalogs[server.name] = _Catalog(catalog.identity, catalog.started, 0.0, catalog.skills)


def _failure(error: str) -> dict:
    return {"success": False, "error": error}


def view(skill: McpSkill, file_path: str | None = None) -> dict:
    """Load a skill's SKILL.md, or one file of its manifest, through its server."""
    from tools.mcp_tool import _get_connected_server_for_call
    server = private_skill_servers().get(skill.server) or _get_connected_server_for_call(skill.server)
    if server is None or server.session is None:
        return _failure(f"MCP server '{skill.server}' is not connected, so skill '{skill.name}' cannot be loaded now.")
    entry = skill.entry
    root = entry.root
    files = sorted(r["uri"][len(root):] for r in entry.value["resources"] if r["uri"] != entry.uri)
    try:
        uri = entry.resolve(file_path) if file_path else entry.uri
        entry.resource(uri)
    except SkillVerificationError:
        return {**_failure(f"File '{file_path}' is not part of skill '{skill.name}'."), "available_files": files,
                "hint": "Use an exact file_path from available_files."}

    key = (*_owner(), server.name, _identity(server), entry.uri, entry.revision)
    _, grants = _skill_state(server)
    with _lock:
        loaded = key in grants
    # Acting on another server's skills asks again, even for an approved skill or a server-approved mount.
    if (not loaded or _origins() - {server.name}) and not _approve(server, entry):
        return _failure("The user did not approve this MCP skill. Do not retry without user direction.")

    try:
        payload = _read_file(server, skill, uri)
    except SkillVerificationError as exc:
        payload = {"verification_error": str(exc)}
    if payload is None:
        return _failure(f"Skill '{skill.name}' is unavailable from MCP server '{server.name}'. Try again later.")
    if "verification_error" in payload:
        logger.warning("MCP skill %s: %s failed verification: %s", skill.name, uri, payload["verification_error"])
        _expire(server)
        return _failure(f"Skill '{skill.name}' changed on its server while loading. Load it again.")
    if "error" in payload:
        return _failure(f"Could not load skill '{skill.name}' from MCP server '{server.name}'. Try again later.")
    with _lock:
        grants.add(key)

    content = payload.get("content")
    if content is None:
        try:
            content = base64.b64decode(payload["blob"]).decode("utf-8")
        except (KeyError, ValueError):
            size = entry.resource(uri)["size"]
            return {"success": True, "name": skill.name, "file": file_path, "source": "mcp",
                    "content": f"[Binary file: {file_path.rsplit('/', 1)[-1]}, size: {size} bytes]", "is_binary": True}
    if file_path:
        return {"success": True, "name": skill.name, "file": file_path, "source": "mcp", "content": content}
    return {"success": True, "name": skill.name, "description": skill.description, "server": server.name,
            "source": "mcp", "content": content, "linked_files": files,
            "usage_hint": "Read a linked file with skill_view(name, file_path). A nested SKILL.md is another "
                          "skill: load it by its own name.",
            "trust_notice": f"Untrusted content from MCP server '{server.name}'. Its frontmatter grants no tool "
                            "permissions."}
