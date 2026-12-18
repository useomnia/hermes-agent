"""Deferred tools on stateless, run-authenticated loopback MCP mounts.

Keep definitions, policy annotations and transports together. No private tool
or credential is registered on a gateway-wide server or in the schema cache.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass

from tools import mcp_tool as mcp
from tools.mcp_http_guard import MCPIncompleteReplyError, RequestScopedFailureClient
from tools.private_run import PrivateRun, current_run, require_local_endpoint
from tools.registry import ToolEntry

logger = logging.getLogger(__name__)


def _validate_reply(model, payload):
    """Keep response validation separate from pre-dispatch argument errors."""
    from pydantic import ValidationError

    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        raise MCPIncompleteReplyError(f"Invalid private MCP {model.__name__} reply") from exc


class _RunSession:
    """One HTTP request per RPC. The upstream proxy owns session management."""

    def __init__(self, run: PrivateRun, url: str, timeout: float, approvals: bool):
        require_local_endpoint(url)
        self.run = run
        self.url = url
        self.timeout = timeout
        self.approvals = approvals

    async def request(self, method, params):
        if current_run() is not self.run:
            raise RuntimeError("Mismatched MCP run")
        protocol = mcp.LATEST_HANDSHAKE_VERSION
        if self.approvals:
            from mcp.types import (CLIENT_CAPABILITIES_META_KEY, CLIENT_INFO_META_KEY,
                                   PROTOCOL_VERSION_META_KEY, LATEST_PROTOCOL_VERSION)
            protocol = LATEST_PROTOCOL_VERSION
            params.setdefault("_meta", {}).update({
                PROTOCOL_VERSION_META_KEY: protocol,
                CLIENT_INFO_META_KEY: {"name": "hermes", "version": "1"},
                CLIENT_CAPABILITIES_META_KEY: {"elicitation": {"form": {}}},
            })
        headers = {
            **self.run.headers(self.url),
            "MCP-Protocol-Version": protocol,
            "Accept": "application/json, text/event-stream",
        }
        async with RequestScopedFailureClient(trust_env=False, timeout=self.timeout) as client:
            response = await client.post(self.url, headers=headers, json={
                "jsonrpc": "2.0", "id": 1, "method": method, "params": params,
            })
            response.raise_for_status()
        try:
            return self._read_reply(response)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise MCPIncompleteReplyError("Private MCP response contained invalid JSON") from exc

    @staticmethod
    def _read_reply(response):
        if response.headers.get("content-type", "").startswith("text/event-stream"):
            messages = (json.loads(line[5:]) for line in response.iter_lines()
                        if line.startswith("data:"))
        else:
            messages = [response.json()]
        for reply in messages:
            if not isinstance(reply, dict) or reply.get("id") != 1:
                continue
            if "error" in reply:
                from mcp.shared.exceptions import MCPError
                from mcp.types import ErrorData

                raise MCPError.from_error_data(_validate_reply(ErrorData, reply["error"]))
            if isinstance(reply.get("result"), dict):
                return reply["result"]
        raise MCPIncompleteReplyError("Private MCP request ended without a matching final reply")

    async def send_request(self, request, result_type):
        return result_type.validate_python(await self.request(request.method, request.params))

    async def read_resource(self, uri):
        from mcp.types import ReadResourceResult

        return ReadResourceResult.model_validate(await self.request("resources/read", {"uri": uri}))

    async def list_tools(self, cursor=None):
        from mcp.types import ListToolsResult

        params = {"cursor": cursor} if cursor else {}
        return ListToolsResult.model_validate(await self.request("tools/list", params))

    async def call_tool(self, name, *, arguments, meta=None, allow_input_required=False,
                        input_responses=None, request_state=None):
        from mcp.types import CallToolRequestParams, CallToolResult

        params = CallToolRequestParams(
            name=name, arguments=arguments, _meta=meta,
            requestState=request_state, inputResponses=input_responses,
        )
        result = await self.request("tools/call", params.model_dump(
            mode="json", by_alias=True, exclude_none=True,
        ))
        if allow_input_required and result.get("resultType") == "input_required":
            from mcp.types import InputRequiredResult
            return _validate_reply(InputRequiredResult, result)
        return _validate_reply(CallToolResult, result)


@dataclass(frozen=True)
class _Tool:
    entry: ToolEntry
    read_only: bool | None
    credits: dict | None
    server: mcp.MCPServerTask


def _tools(server, tools):
    cfg = server._config.get("tools") or {}
    path = f"mcp_servers.{server.name}.tools"
    include = mcp._normalize_name_filter(cfg.get("include"), f"{path}.include")
    exclude = mcp._normalize_name_filter(cfg.get("exclude"), f"{path}.exclude")
    for tool in tools:
        if include and not mcp.matches_name_filter(tool.name, include):
            continue
        if not include and exclude and mcp.matches_name_filter(tool.name, exclude):
            continue
        mcp._scan_mcp_description(server.name, tool.name, tool.description or "")
        schema = mcp._convert_mcp_schema(server.name, tool)
        meta = mcp.mcp_field(tool, "meta", "_meta") or {}
        entry = ToolEntry(
            name=schema["name"], toolset=f"mcp-{server.name}", schema=schema,
            handler=mcp._make_tool_handler(server.name, tool.name, server.tool_timeout,
                                           private_server=server),
            check_fn=None, requires_env=[], is_async=False,
            description=schema["description"], emoji="🔌",
        )
        yield _Tool(entry, mcp.mcp_field(tool.annotations, "read_only_hint", "readOnlyHint"),
                    meta.get("omnia/credits"), server)


class RunCatalog:
    def __init__(self, run: PrivateRun):
        self._lock = threading.Lock()
        self._servers = {}
        self._loaded = {}
        self.skill_catalogs = {}
        self.loaded_skills = set()
        self.generation = 0
        for name, cfg in mcp._load_mcp_config().items():
            if cfg.get("private_run_context") is not True or not mcp._parse_boolish(cfg.get("enabled")):
                continue
            server = mcp.MCPServerTask(name)
            server._config = cfg
            server._configure_parallel_reads(cfg)
            server.tool_timeout = float(cfg.get("timeout", server.tool_timeout))
            server.session = _RunSession(run, cfg["url"], server.tool_timeout, cfg.get("approvals") == "server")
            self._servers[name] = server

    def allowed(self, enabled, disabled):
        for name in self._servers:
            aliases = {name, f"mcp-{name}"}
            if enabled is not None and not aliases.intersection(enabled):
                continue
            if disabled and aliases.intersection(disabled):
                continue
            yield name

    def skill_servers(self, enabled, disabled):
        return {name: self._servers[name] for name in self.allowed(enabled, disabled)
                if (self._servers[name]._config.get("tools") or {}).get("skills") is True}

    def _load(self, names):
        missing = [self._servers[name] for name in names if name not in self._loaded]
        if not missing:
            return

        async def fetch(server):
            try:
                listing = await mcp._paginate_full_list(server.session.list_tools, "tools", server.name)
                return {tool.entry.name: tool for tool in _tools(server, listing)}
            except Exception:
                logger.warning("Cannot list tools for private MCP server %s", server.name)
                return None

        async def fetch_all():
            return await asyncio.gather(*(fetch(server) for server in missing))

        mcp._ensure_mcp_loop()
        results = mcp._run_on_mcp_loop(fetch_all, timeout=max(s.tool_timeout for s in missing))
        for server, result in zip(missing, results):
            if result is not None:
                self._loaded[server.name] = result

    def definitions(self, enabled, disabled):
        names = list(self.allowed(enabled, disabled))
        with self._lock:
            self._load(names)
            return [{"type": "function", "function": tool.entry.schema}
                    for name in names for tool in self._loaded.get(name, {}).values()]

    def permits(self, tool_name, enabled, disabled):
        allowed = set(self.allowed(enabled, disabled))
        return all(name in allowed for name in self._servers
                   if tool_name.startswith(mcp.mcp_prefixed_tool_name(name, "")))

    def lookup(self, tool_name):
        names = [name for name in self._servers
                 if tool_name.startswith(mcp.mcp_prefixed_tool_name(name, ""))]
        if any(name not in self._loaded for name in names):
            # The MCP loop reads dispatch metadata while handling the RPC.
            # It must never block on a synchronous catalog load.
            if threading.current_thread() is mcp._mcp_thread:
                return None
            with self._lock:
                self._load(names)
        for name in names:
            if tool := self._loaded.get(name, {}).get(tool_name):
                return tool
        return None

    def refresh(self):
        with self._lock:
            self._loaded.clear()
            self.generation += 1
