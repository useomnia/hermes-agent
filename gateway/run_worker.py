"""One supervised model worker. Intake and scheduling belong to its caller."""

import asyncio
import ipaddress
import logging
from functools import partial
from typing import TYPE_CHECKING

from gateway.config import Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, _api_request_profile

if TYPE_CHECKING:
    from gateway.run import GatewayRunner

logger = logging.getLogger(__name__)

# Expanding the public server does not expand the worker's control surface.
_CONTROLS = frozenset({
    ("GET", "/health/detailed"),
    ("GET", "/v1/capabilities"),
    ("GET", "/v1/models"),
    ("GET", "/v1/skills"),
    ("POST", "/v1/skills/reload"),
    ("GET", "/api/sessions/{session_id}/messages"),
    ("PUT", "/api/sessions/{session_id}/messages"),
    ("GET", "/api/sessions/{session_id}/delegations"),
    ("POST", "/api/sessions/{session_id}/subagents/{subagent_id}/cancel"),
    ("POST", "/v1/runs"),
    ("GET", "/v1/runs"),
    ("GET", "/v1/runs/{run_id}"),
    ("GET", "/v1/runs/{run_id}/events"),
    ("POST", "/v1/runs/{run_id}/approval"),
    ("POST", "/v1/runs/{run_id}/stop"),
    ("POST", "/v1/runs/{run_id}/steer"),
    ("GET", "/v1/runs/{run_id}/steers/{steer_id}"),
    ("POST", "/v1/runs/{run_id}/user-input"),
    ("GET", "/v1/omnio/quiescence"),
    ("POST", "/v1/omnio/tool-approval"),
    ("POST", "/v1/omnio/user-input"),
})


class RunWorkerAdapter(APIServerAdapter):
    """Serve the authenticated run protocol on a local socket."""

    requires_run_binding = True

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        try:
            local = (
                self._host == "localhost"
                or ipaddress.ip_address(self._host).is_loopback
            )
        except ValueError:
            local = False
        if not local or self._cors_origins:
            logger.error("A run worker requires a loopback host and no browser origins")
            return False
        return await super().connect(is_reconnect=is_reconnect)

    async def _handle_capabilities(self, request):
        """Confirm the requested profile only after its session ledger is open."""
        profile = _api_request_profile.get()
        if not profile:
            return await super()._handle_capabilities(request)
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        from aiohttp import web
        from hermes_cli.profiles import get_profile_dir

        store = await self._ensure_session_db_async()
        if getattr(store, "db_path", None) != get_profile_dir(profile) / "state.db":
            return web.json_response({"error": "session_store_unavailable"}, status=503)
        doc = self._capabilities()
        doc["features"]["run_profile"].update(
            apiVersion=2, storeReady=True, scopedIdle=True,
        )
        return web.json_response(doc)

    def restore_profile_completions(self, queue) -> None:
        """Restore only existing ledgers, tagging each result at its source."""
        from hermes_cli.profiles import profiles_to_serve
        from tools.async_delegation import restore_undelivered_completions

        for name, home in profiles_to_serve(multiplex=True):
            if (home / "state.db").is_file():
                with self._profile_scope(name):
                    restore_undelivered_completions(queue)

    async def deliver_profile_completion(self, text: str, event: dict):
        """Claim, inspect the parent and save the receipt in the same profile."""
        from hermes_cli.profiles import profiles_to_serve
        from tools.async_delegation import CompletionEvent

        if not isinstance(event, CompletionEvent) or not event.get("delegation_id"):
            return None
        for name, home in profiles_to_serve(multiplex=True):
            if event.home != home:
                continue
            with self._profile_scope(name):
                store = await self._ensure_session_db_async()
                if getattr(store, "db_path", None) != home / "state.db":
                    return False
                return await self.gateway_runner._deliver_completion_notification(
                    text, event, profile_store=store,
                )
        return None

    def _quiescence_run_tasks(self):
        """Only published runs with a known different owner may be excluded."""
        profile = _api_request_profile.get()
        for run_id, task in self._active_run_tasks.items():
            owner = self._run_statuses.get(run_id, {}).get("owner_profile")
            if not profile or not isinstance(owner, str) or not owner.strip() or owner == profile:
                yield task

    def quiescence_delegation_count(self) -> int:
        """A whole-worker check includes undelivered results in dormant profiles."""
        from tools.async_delegation import quiescence_work_count

        count = quiescence_work_count()
        if _api_request_profile.get() or self._effective_request_profile() is None:
            return count
        from hermes_cli.profiles import profiles_to_serve

        for name, home in profiles_to_serve(multiplex=True):
            if name == "default":
                continue
            try:
                (home / "state.db").stat()
            except FileNotFoundError:
                continue
            with self._profile_scope(name):
                count += quiescence_work_count()
        return count

    def _gateway_is_draining(self) -> bool:
        runner = self.gateway_runner
        return (
            runner is None
            or not runner._running
            or runner._draining
            or runner._external_drain_active
        )

    def _start_omnio_approval_snapshot_refresh(self) -> None:
        """A bound run receives its tool access with the run."""

    def _http_route_table(self) -> list[tuple]:
        return [row for row in super()._http_route_table() if row[:2] in _CONTROLS]

    def _capabilities(self) -> dict:
        doc = super()._capabilities()
        doc["runtime"] = {"mode": "run_worker", "tool_execution": "server"}
        doc["endpoints"] = {
            key: row
            for key, row in doc["endpoints"].items()
            if (row["method"], row["path"].split("?")[0]) in _CONTROLS
        }
        features = doc["features"]
        for name in (
            "chat_completions",
            "chat_completions_streaming",
            "responses_api",
            "responses_streaming",
            "session_resources",
            "model_options",
            "session_chat",
            "session_chat_streaming",
            "session_fork",
            "session_model_lock",
            "mcp_reload",
            "mcp_named_reload",
            "private_run_context",
        ):
            features.pop(name, None)
        features["run_binding"]["required"] = True
        return doc


async def serve_run_worker(runner: "GatewayRunner") -> bool:
    """Reuse process ownership, shutdown and result delivery on one API listener."""
    platform = Platform.API_SERVER
    config = runner.config.platforms.get(platform)
    if not config or not config.enabled:
        logger.error("A supervised run worker requires the API server")
        return False

    runner._gateway_loop = asyncio.get_running_loop()
    try:
        runner._start_loop_liveness_guards(runner._gateway_loop)
        return await _serve_listener(runner, platform, config)
    finally:
        runner._stop_loop_liveness_guards()


async def _serve_listener(
    runner: "GatewayRunner", platform: Platform, config: PlatformConfig
) -> bool:
    runner._update_runtime_status("starting")
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    if await runner._abort_startup_if_shutdown_requested():
        return True

    from gateway.run import _start_agent_stack_warmup

    _start_agent_stack_warmup()
    adapter = RunWorkerAdapter(config)
    adapter.gateway_runner = runner
    adapter.set_session_store(runner.session_store)
    try:
        connected = await runner._connect_initial_adapter_with_timeout(
            adapter, platform
        )
    except BaseException:
        await runner._safe_adapter_disconnect(adapter, platform)
        raise
    if not connected:
        await runner._safe_adapter_disconnect(adapter, platform)
        return False
    if await runner._abort_startup_if_shutdown_requested(adapter, platform):
        return True

    # No await between the final drain check and publishing the listener.
    runner.adapters[platform] = adapter
    runner._running = True
    runner._spawn_supervised(
        runner._process_watcher_dispatcher, "process_watcher_dispatcher"
    )
    watcher = runner._async_delegation_watcher
    if runner.config.multiplex_profiles:
        watcher = partial(watcher, profiles=adapter)
    runner._spawn_supervised(watcher, "async_delegation_watcher")
    runner._update_runtime_status("running")

    await runner.wait_for_shutdown()
    if runner.exit_code is not None:
        raise SystemExit(runner.exit_code)
    return not runner.should_exit_with_failure
