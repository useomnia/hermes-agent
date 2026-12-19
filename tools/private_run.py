"""Private, in-memory transport scope for one authenticated API execution."""

from __future__ import annotations

import contextvars
import re
from contextlib import contextmanager
from functools import cached_property
from urllib.parse import urlsplit

REFERENCE_HEADER = "X-Hermes-Run-Reference"
_current = contextvars.ContextVar("private_run", default=None)


def require_local_endpoint(url: str) -> None:
    target = urlsplit(url)
    if (target.scheme != "http" or target.hostname not in {"127.0.0.1", "::1"}
            or target.username is not None or target.password is not None):
        raise ValueError("Private run transport requires an HTTP loopback endpoint")


class PrivateRun:
    """Never serialize this object or pass it to generated code.

    ``owns_targeting`` marks a run binding: the orchestrator resolves every
    target from the reference, so Hermes adds no process-configured identity
    to the run's outbound requests.
    """

    def __init__(self, reference: str, *, owns_targeting: bool = False):
        if not re.fullmatch(r"[A-Za-z0-9._~-]{1,2048}", reference):
            raise ValueError("Invalid run reference")
        self._reference = reference
        self.owns_targeting = owns_targeting

    def headers(self, url: str) -> dict[str, str]:
        require_local_endpoint(url)
        return {REFERENCE_HEADER: self._reference}

    @cached_property
    def catalog(self):
        from tools.private_run_mcp import RunCatalog
        return RunCatalog(self)


def current_run() -> PrivateRun | None:
    return _current.get()


def run_headers(url: str) -> dict[str, str]:
    run = current_run()
    return run.headers(url) if run is not None else {}


def bound_targeting() -> bool:
    """True while the current execution's targets come only from its binding."""
    run = current_run()
    return run is not None and run.owns_targeting


def target_headers(url: str, ambient: dict[str, str]) -> dict[str, str]:
    """Caller identity for a request to a trusted local endpoint.

    A run binding sends only its reference and requires a loopback endpoint.
    Otherwise the process-configured ``ambient`` headers are returned as-is.
    """
    run = current_run()
    if run is not None and run.owns_targeting:
        return run.headers(url)
    return dict(ambient)


@contextmanager
def bind_run(run: PrivateRun | None):
    token = _current.set(run)
    try:
        yield
    finally:
        _current.reset(token)


def private_tool(name: str):
    run = current_run()
    if run is not None and name.startswith("mcp__"):
        return run.catalog.lookup(name)
    return None


# Skill handlers do not receive the agent's toolsets. Only expose the mounts
# of the agent invoking skills_list / skill_view, including delegated agents.
_skill_servers = contextvars.ContextVar("private_skill_servers", default=None)


@contextmanager
def skill_scope(enabled, disabled):
    run = current_run()
    servers = run.catalog.skill_servers(enabled, disabled) if run is not None else {}
    token = _skill_servers.set(servers)
    try:
        yield
    finally:
        _skill_servers.reset(token)


def private_skill_servers():
    return _skill_servers.get() or {}
