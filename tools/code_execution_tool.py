#!/usr/bin/env python3
"""
Code Execution Tool -- Programmatic Tool Calling (PTC)

Lets the LLM write a Python script that calls Hermes tools via RPC,
collapsing multi-step tool chains into a single inference turn.

Architecture (two transports):

  **Local backend (UDS):**
  1. Parent generates a `hermes_tools.py` stub module with UDS RPC functions
  2. Parent opens a Unix domain socket and starts an RPC listener thread
  3. Parent spawns a child process that runs the LLM's script
  4. Tool calls travel over the UDS back to the parent for dispatch

  **Remote backends (file-based RPC):**
  1. Parent generates `hermes_tools.py` with file-based RPC stubs
  2. Parent ships both files to the remote environment
  3. Script runs inside the terminal backend (Docker/SSH/Modal/Daytona/etc.)
  4. Tool calls are written as request files; a polling thread on the parent
     reads them via env.execute(), dispatches, and writes response files
  5. The script polls for response files and continues

In both cases, only the script's stdout is returned to the LLM; intermediate
tool results never enter the context window.

Platform: Linux / macOS only (Unix domain sockets for local). Disabled on Windows.
Remote execution additionally requires Python 3 in the terminal backend.
"""

import base64
import functools
import json
import logging
import os
import platform
import secrets
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid

_IS_WINDOWS = platform.system() == "Windows"
from typing import Any, Dict, List, Optional, Tuple

from agent.thread_scoped_output import thread_scoped_silence
from tools.thread_context import propagate_context_to_thread

# Availability gate.  On Windows we fall back to loopback TCP for the
# sandbox RPC transport (AF_UNIX is unreliable on Windows Python) — see
# ``_use_tcp_rpc`` in ``_execute_local`` below.  That makes execute_code
# available on every platform Hermes itself runs on.
logger = logging.getLogger(__name__)

SANDBOX_AVAILABLE = True

# The 7 core tools allowed inside the sandbox. Each has a hand-written stub in
# ``_TOOL_STUBS`` below. The intersection of this list and the session's enabled
# tools determines which core stubs are generated.
#
# MCP-server tools are ALSO callable — see ``_resolve_sandbox_tools``. They are
# resolved per session rather than listed here because they are dynamic (a
# session's servers, and for a multi-tenant deployment its per-tenant tool
# allow-list, are only known at runtime), and their stubs are generated from
# their registered schemas instead of being written out by hand.
SANDBOX_ALLOWED_TOOLS = frozenset([
    "web_search",
    "web_extract",
    "read_file",
    "write_file",
    "search_files",
    "patch",
    "terminal",
])

# Toolset prefix under which MCP servers register their tools
# (``mcp-<server>``, see tools/mcp_tool.py).
_MCP_TOOLSET_PREFIX = "mcp-"

# Name of the generated stub module a script imports its tools from. Configurable
# (``code_execution.module_name``) because it is one of the few strings in this tool
# the agent both reads and writes: it appears in the tool description and in every
# script's import line. A deployment whose agent must not identify the harness it
# runs on needs to be able to name it something neutral.
DEFAULT_SANDBOX_MODULE = "hermes_tools"


def _sandbox_module_name() -> str:
    """The stub module's name, from config, falling back to the default.

    Rejects anything that is not a plain Python identifier: the value becomes a
    filename AND an import statement, so a bad one would produce a module the
    generated script cannot import — a confusing failure a long way from its cause.
    """
    import keyword

    configured = str(_load_config().get("module_name") or "").strip()
    if not configured:
        return DEFAULT_SANDBOX_MODULE
    if not configured.isidentifier() or keyword.iskeyword(configured):
        logger.warning(
            "code_execution.module_name %r is not a valid Python identifier; "
            "using %r instead",
            configured, DEFAULT_SANDBOX_MODULE,
        )
        return DEFAULT_SANDBOX_MODULE
    return configured

# Resource limit defaults (overridable via config.yaml → code_execution.*)
DEFAULT_TIMEOUT = 300        # 5 minutes
MAX_TIMEOUT = 1200           # 20 minutes
DEFAULT_MAX_TOOL_CALLS = 50
MAX_STDOUT_BYTES = 50_000    # 50 KB
MAX_STDERR_BYTES = 10_000    # 10 KB
MAX_SPILLED_STDOUT_BYTES = 5_000_000


def _assemble_stdout_result(
    head: bytes,
    tail: bytes = b"",
    *,
    total_bytes: Optional[int] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Build display stdout plus explicit truncation metadata.

    The agent receives execute_code results as JSON. A textual truncation
    marker can be missed or later re-truncated by a client layer, so keep the
    marker for humans and also expose byte counts for deterministic handling.
    """
    captured = head + tail
    total = len(captured) if total_bytes is None else max(total_bytes, len(captured))
    truncated = total > len(captured)
    omitted = max(0, total - len(captured))

    if truncated:
        stdout_text = (
            head.decode("utf-8", errors="replace")
            + f"\n\n... [OUTPUT TRUNCATED - {omitted:,} bytes omitted "
            f"out of {total:,} total] ...\n\n"
            + tail.decode("utf-8", errors="replace")
        )
    else:
        stdout_text = captured.decode("utf-8", errors="replace")

    metadata: Dict[str, Any] = {
        "stdout_truncated": truncated,
        "stdout_bytes_captured": len(captured),
        "stdout_bytes_total": total,
        "stdout_bytes_omitted": omitted,
    }
    if truncated:
        metadata["warning"] = (
            "execute_code stdout was truncated; the script did run, but only "
            "the captured head/tail output is included."
        )
    return stdout_text, metadata


def _sanitize_stdout(stdout_text: str) -> str:
    from agent.redact import redact_sensitive_text
    from tools.ansi_strip import strip_ansi

    return redact_sensitive_text(strip_ansi(stdout_text), code_file=True)


def _spill_full_stdout(stdout_text: str, *, env=None) -> str:
    """Save recovery output where this execution's file tools can read it.

    Adapted from upstream #97043. Local execution and Sprites use the host
    cache and its existing publisher. Other remote executions pass their
    environment so recovery does not rely on cache mounts or path translation.
    Callers sanitize and bound the text before any disk or transport write.
    """
    if env is not None:
        publish = getattr(env, "write_output_artifact", None)
        if callable(publish):
            return publish(stdout_text)
        path = f"{_env_temp_dir(env)}/stdout_{uuid.uuid4().hex}.txt"
        _ship_file_to_remote(env, path, stdout_text)
        return path

    from hermes_constants import get_hermes_dir, get_hermes_home

    spill_dir = get_hermes_dir("cache/exec", "exec_spill")
    # Refuse links in the cache path before mkdir can follow them. The profile
    # root itself remains the caller's configured location.
    home = get_hermes_home()
    for component in (spill_dir, *spill_dir.parents):
        if component == home:
            break
        if component.is_symlink():
            raise OSError("stdout cache contains a symlink")
    spill_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Exclusive, unpredictable names avoid overwriting a prior artifact or
    # following a pre-existing file symlink. mkstemp creates private files.
    fd, path = tempfile.mkstemp(prefix="stdout_", suffix=".txt", dir=spill_dir)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        output.write(stdout_text)
    from tools.credential_files import publish_cache_path

    return publish_cache_path(path)


def _add_stdout_spill(metadata: Dict[str, Any], captured: bytes, *,
                      total_bytes: int, env=None) -> None:
    """Attach best-effort recovery without changing the execution outcome."""
    if not metadata["stdout_truncated"]:
        return
    try:
        bounded = captured[:MAX_SPILLED_STDOUT_BYTES]
        partial = total_bytes > len(bounded)
        if partial:
            # A cut credential may no longer match the redactor. Keep complete
            # lines when capture stopped at the storage ceiling.
            bounded = bounded[:bounded.rfind(b"\n") + 1]
        sanitized = _sanitize_stdout(bounded.decode("utf-8", errors="replace"))
        data = sanitized.encode("utf-8")
        if len(data) > MAX_SPILLED_STDOUT_BYTES:
            partial = True
        marker = "\n[OUTPUT CAPTURE LIMIT: this artifact is partial.]\n" if partial else ""
        budget = MAX_SPILLED_STDOUT_BYTES - len(marker.encode("utf-8"))
        text = data[:budget].decode("utf-8", errors="ignore")
        if not text:
            raise OSError("No complete output fits in the recovery artifact")
        path = _spill_full_stdout(text + marker, env=env)
        if not isinstance(path, str) or not path:
            raise OSError("Backend did not return an output artifact path")
        metadata["stdout_spill_path"] = path
        metadata["stdout_spill_truncated"] = partial
        qualifier = "A partial copy of captured stdout" if partial else "Captured stdout"
        metadata["warning"] += (
            f" {qualifier} was saved to {path}. Inspect this artifact before "
            "requesting the same data again; do not repeat successful calls "
            "solely to recover omitted output."
        )
        if partial:
            metadata["warning"] += (
                " The artifact is incomplete: missing records remain unknown, "
                "and whole-document JSON parsing may fail. Inspect the captured "
                "content before choosing a targeted follow-up; never replay "
                "side-effecting actions to reconstruct output."
            )
        else:
            metadata["warning"] += (
                " For JSON, use Python to load the saved file and print only "
                "the keys or records you need; line paging cannot split a "
                "single-line JSON document. For text, search or read bounded ranges."
            )
    except Exception:
        logger.debug("Could not publish execute_code stdout recovery", exc_info=True)
        metadata["warning"] += (
            " The recovery artifact is unavailable. Do not repeat commands "
            "with side effects just to recover output."
        )


def _truncate_stdout_text(stdout_text: str, *, env=None) -> Tuple[str, Dict[str, Any]]:
    """Cap a complete stdout string by bytes using the same head/tail policy."""
    stdout_bytes = stdout_text.encode("utf-8", errors="replace")
    if len(stdout_bytes) <= MAX_STDOUT_BYTES:
        return _assemble_stdout_result(stdout_bytes)

    head_bytes = int(MAX_STDOUT_BYTES * 0.4)
    tail_bytes = MAX_STDOUT_BYTES - head_bytes
    text, metadata = _assemble_stdout_result(
        stdout_bytes[:head_bytes],
        stdout_bytes[-tail_bytes:],
        total_bytes=len(stdout_bytes),
    )
    _add_stdout_spill(metadata, stdout_bytes, total_bytes=len(stdout_bytes), env=env)
    return text, metadata

# Environment variable scrubbing rules (shared between the local + remote
# backends).  Secret-substring block is applied first; anything left must
# match a safe prefix, the operational HERMES_ allowlist, or (on Windows) an
# OS-essential name.  Delegate-task child context is also an exact-name
# operational marker: without it, a sandbox script that spawns/imports Hermes
# code can lose the DB-layer Kanban mutation guard while still inheriting
# HERMES_HOME.
#
# NB: the broad "HERMES_" prefix was deliberately removed (#27303) — it leaked
# HERMES_*-named config that lacks a secret substring (e.g. HERMES_BASE_URL,
# HERMES_KANBAN_DB, HERMES_*_WEBHOOK).  The child only needs the few
# location/profile vars in _HERMES_CHILD_ALLOWED below; HERMES_RPC_SOCKET /
# HERMES_RPC_DIR / TZ / HOME are injected explicitly after scrubbing.
_SAFE_ENV_PREFIXES = ("PATH", "HOME", "USER", "LANG", "LC_", "TERM",
                      "TMPDIR", "TMP", "TEMP", "SHELL", "LOGNAME",
                      "XDG_", "PYTHONPATH", "VIRTUAL_ENV", "CONDA")
_SECRET_SUBSTRINGS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL",
                      "PASSWD", "AUTH", "DSN", "WEBHOOK",
                      # Abbreviations that appear in real-world credential
                      # variable names but were previously undetected:
                      # CREDS (CREDENTIALS abbreviated), BEARER
                      # (Authorization: Bearer tokens), APIKEY (written
                      # without an underscore). "PASS" is intentionally NOT
                      # added — it false-positives on legitimate non-secret
                      # vars (BYPASS_CACHE, COMPASS_DIR, PASSENGER_HOST) while
                      # PASSWORD/PASSWD already cover the credential cases.
                      "CREDS", "BEARER", "APIKEY")

# Operational HERMES_* vars the child legitimately needs by exact name — these
# are non-secret runtime-location flags (the same set hermes_cli treats as the
# runtime location) that repo-root modules a sandbox script imports may read at
# import time.  None match _SECRET_SUBSTRINGS.
_HERMES_CHILD_ALLOWED = frozenset({
    "HERMES_HOME",
    "HERMES_PROFILE",
    "HERMES_CONFIG",
    "HERMES_ENV",
    "HERMES_DELEGATED_CHILD_CONTEXT",
})

# Windows-only: a handful of variables are required by the OS/CRT itself.
# Without them, even stdlib calls like ``socket.socket()`` fail with
# WinError 10106 (Winsock can't locate mswsock.dll) and ``subprocess``
# can't resolve cmd.exe.  These are well-known OS paths, not secrets, so
# we allow them through by exact name.  The _SECRET_SUBSTRINGS block
# still runs as a safety net (none of these names match those substrings).
_WINDOWS_ESSENTIAL_ENV_VARS = frozenset({
    "SYSTEMROOT",       # %SYSTEMROOT%\System32 — Winsock needs this
    "SYSTEMDRIVE",      # C: (or wherever Windows lives)
    "WINDIR",           # usually same as SYSTEMROOT
    "COMSPEC",          # cmd.exe path — subprocess shell=True needs it
    "PATHEXT",          # .COM;.EXE;.BAT;... — shell lookup
    "OS",               # "Windows_NT" — some tools gate on this
    "PROCESSOR_ARCHITECTURE",
    "NUMBER_OF_PROCESSORS",
    "PUBLIC",           # C:\Users\Public
    "ALLUSERSPROFILE",  # C:\ProgramData — some stdlib paths use it
    "PROGRAMDATA",      # C:\ProgramData
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "APPDATA",          # %USERPROFILE%\AppData\Roaming — Python uses it
    "LOCALAPPDATA",     # %USERPROFILE%\AppData\Local
    "USERPROFILE",      # C:\Users\<name> — Python's expanduser uses it
    "USERDOMAIN",
    "USERNAME",
    "HOMEDRIVE",        # C:
    "HOMEPATH",         # \Users\<name>
    "COMPUTERNAME",
})


def _scrub_child_env(source_env, is_passthrough=None, is_windows=None):
    """Produce the scrubbed child-process env for execute_code.

    Rules (order matters):
      1. Passthrough vars (skill- or config-declared) always pass.
      2. Secret-substring names (KEY/TOKEN/DSN/WEBHOOK/etc.) are blocked.
      3. Names matching a safe prefix pass.
      4. Operational HERMES_* vars (_HERMES_CHILD_ALLOWED) pass by exact name.
      5. On Windows, a small OS-essential allowlist passes by exact name
         — without these the child can't even create a socket or spawn a
         subprocess.

    Extracted into a helper so tests can exercise the logic without
    spawning a subprocess.
    """
    if is_passthrough is None:
        try:
            from tools.env_passthrough import is_env_passthrough as _ep
        except Exception:
            _ep = lambda _: False  # noqa: E731
        is_passthrough = _ep
    if is_windows is None:
        is_windows = _IS_WINDOWS

    scrubbed = {}
    # Non-secret HERMES_* vars dropped by the tightened allowlist (#27303). The
    # broad "HERMES_" prefix used to pass these through; now only the
    # operational set does. The drop is intentional (those vars can carry
    # config like HERMES_KANBAN_DB / HERMES_BASE_URL), but a sandbox script
    # that imports a repo module reading one at import time would otherwise see
    # it silently unset. Surface the drop once so the behavior change is
    # diagnosable and points at the env_passthrough opt-in escape hatch.
    _dropped_hermes = []
    for k, v in source_env.items():
        if is_passthrough(k):
            scrubbed[k] = v
            continue
        if any(s in k.upper() for s in _SECRET_SUBSTRINGS):
            continue
        if any(k.startswith(p) for p in _SAFE_ENV_PREFIXES):
            scrubbed[k] = v
            continue
        if k in _HERMES_CHILD_ALLOWED:
            scrubbed[k] = v
            continue
        if is_windows and k.upper() in _WINDOWS_ESSENTIAL_ENV_VARS:
            scrubbed[k] = v
            continue
        if k.startswith("HERMES_"):
            # Non-secret (secrets were already dropped above) and not in any
            # allowlist — a deliberately-dropped HERMES_* var.
            _dropped_hermes.append(k)
    if _dropped_hermes:
        logger.debug(
            "execute_code: dropped %d non-allowlisted HERMES_* var(s) from the "
            "sandbox child env (%s). This is intentional hardening (#27303); if "
            "a sandbox script legitimately needs one, declare it via "
            "env_passthrough in the skill/config so it passes by explicit opt-in.",
            len(_dropped_hermes),
            ", ".join(sorted(_dropped_hermes)),
        )

    # delegate_task children are marked with a ContextVar, not os.environ, while
    # the execute_code sandbox crosses a process boundary. Bridge that context
    # into the child env and strip dispatcher-owned Kanban variables after the
    # normal secret/passthrough scrub so an explicit passthrough cannot re-grant
    # a delegated child the parent's board mutation capability.
    try:
        from agent.delegation_context import (
            is_delegated_child_process_context,
            scrub_kanban_env,
        )

        if is_delegated_child_process_context():
            scrubbed = scrub_kanban_env(scrubbed)
    except Exception:
        pass
    return scrubbed


def check_sandbox_requirements() -> bool:
    """Code execution sandbox requires a POSIX OS for Unix domain sockets."""
    if not SANDBOX_AVAILABLE:
        return False
    return True


# ---------------------------------------------------------------------------
# hermes_tools.py code generator
# ---------------------------------------------------------------------------

# Per-tool stub templates: (function_name, signature, docstring, args_dict_expr)
# The args_dict_expr builds the JSON payload sent over the RPC socket.
_TOOL_STUBS = {
    "web_search": (
        "web_search",
        "query: str, limit: int = 5",
        '"""Search the web. Returns dict with data.web list of {url, title, description}."""',
        '{"query": query, "limit": limit}',
    ),
    "web_extract": (
        "web_extract",
        "urls: list, char_limit: int = None",
        '"""Extract content from URLs (no LLM summarization). Returns dict with results list of {url, title, content, error}. Pages over char_limit (default 15000) are head+tail truncated with the full text stored on disk; the content footer gives the path. content is markdown."""',
        '{"urls": urls, "char_limit": char_limit}',
    ),
    "read_file": (
        "read_file",
        "path: str, offset: int = 1, limit: int = 500",
        '"""Read a file (1-indexed lines). Returns dict with "content" and "total_lines"."""',
        '{"path": path, "offset": offset, "limit": limit}',
    ),
    "write_file": (
        "write_file",
        "path: str, content: str, cross_profile: bool = False",
        '"""Write content to a file (always overwrites). Returns dict with status. cross_profile=True opts out of the cross-profile soft guard."""',
        '{"path": path, "content": content, "cross_profile": cross_profile}',
    ),
    "search_files": (
        "search_files",
        'pattern: str, target: str = "content", path: str = ".", file_glob: str = None, limit: int = 50, offset: int = 0, output_mode: str = "content", context: int = 0',
        '"""Search file contents (target="content") or find files by name (target="files"). Returns dict with "matches"."""',
        '{"pattern": pattern, "target": target, "path": path, "file_glob": file_glob, "limit": limit, "offset": offset, "output_mode": output_mode, "context": context}',
    ),
    "patch": (
        "patch",
        'path: str = None, old_string: str = None, new_string: str = None, replace_all: bool = False, mode: str = "replace", patch: str = None, cross_profile: bool = False',
        '"""Targeted find-and-replace (mode="replace") or V4A multi-file patches (mode="patch"). Returns dict with status. cross_profile=True opts out of the cross-profile soft guard."""',
        '{"path": path, "old_string": old_string, "new_string": new_string, "replace_all": replace_all, "mode": mode, "patch": patch, "cross_profile": cross_profile}',
    ),
    "terminal": (
        "terminal",
        "command: str, timeout: int = None, workdir: str = None",
        '"""Run a shell command (foreground only). Returns dict with "output" and "exit_code"."""',
        '{"command": command, "timeout": timeout, "workdir": workdir}',
    ),
}


def _is_mcp_tool(tool_name: str) -> bool:
    """True when *tool_name* is registered by an MCP server."""
    try:
        from tools.registry import registry

        entry = registry.get_entry(tool_name)
    except Exception:
        return False
    return entry is not None and entry.toolset.startswith(_MCP_TOOLSET_PREFIX)


def _resolve_sandbox_tools(
    enabled_tools: Optional[List[str]],
    *,
    fallback_to_core: bool = True,
) -> frozenset:
    """The tools a script may call this session: core stubs + MCP-server tools.

    MCP tools are admitted by PREDICATE over the session's own tool list rather
    than by a static allow-list. That is what keeps the MCP surface equal to (never
    wider than) the session's: the list passed in is already the resolved surface,
    so a server or tool the session was not granted cannot appear here. The RPC
    loops enforce the same set server-side.

    ``fallback_to_core`` keeps the execution path's long-standing behaviour of
    treating a session list that yields nothing as "caller could not tell us",
    handing back the core tools so the sandbox still works. Callers whose list IS
    authoritative pass False, so a session with no sandbox-callable tools resolves
    to nothing rather than being handed the core seven.
    """
    session_tools = set(enabled_tools or ())
    resolved = (SANDBOX_ALLOWED_TOOLS & session_tools) | {
        name for name in session_tools if _is_mcp_tool(name)
    }
    if not resolved and fallback_to_core:
        return SANDBOX_ALLOWED_TOOLS
    return frozenset(resolved)


def _mcp_stub_source(tool_name: str) -> Optional[str]:
    """Generate a `**kwargs` stub for one MCP tool, from its registered schema.

    Passing arguments through as ``**kwargs`` rather than reconstructing a typed
    signature keeps this independent of how expressive the server's JSON Schema
    is; the parameter names go in the docstring so a script author can read them
    off the stub, and the tool itself still validates what it receives.

    Returns None when the tool has no usable schema or its registered name is not
    a Python identifier — a stub we cannot generate is simply absent from the
    module rather than emitting source that would fail to import.
    """
    if not tool_name.isidentifier():
        logger.debug("execute_code: skipping non-identifier MCP tool %r", tool_name)
        return None
    try:
        from tools.registry import registry

        schema = registry.get_schema(tool_name) or {}
    except Exception as exc:
        logger.debug("execute_code: no schema for MCP tool %s: %s", tool_name, exc)
        return None

    description = " ".join(str(schema.get("description") or "").split())
    if len(description) > 300:
        description = description[:297] + "..."
    params = (schema.get("parameters") or {}).get("properties") or {}
    required = [p for p in ((schema.get("parameters") or {}).get("required") or []) if p in params]
    optional = [p for p in params if p not in required]

    doc_lines = [description or f"MCP tool {tool_name}."]
    if required:
        doc_lines.append(f"Required: {', '.join(sorted(required))}")
    if optional:
        doc_lines.append(f"Optional: {', '.join(sorted(optional))}")
    if not params:
        doc_lines.append("Takes no arguments.")
    # State the envelope. The model cannot see _decode_result, so without this it
    # discovers the shape by running a probe script first — which is exactly the
    # round trip the decoder exists to remove.
    doc_lines.append('Returns {"result": payload}; a JSON payload is already decoded.')
    doc = "\n    ".join(doc_lines)

    return (
        f"def {tool_name}(**kwargs):\n"
        f'    """{doc}"""\n'
        f"    return _call({tool_name!r}, kwargs)\n"
    )


def generate_hermes_tools_module(enabled_tools: List[str],
                                 transport: str = "uds", timeout: float = DEFAULT_TIMEOUT) -> str:
    """
    Build the source code for the hermes_tools.py stub module.

    *enabled_tools* is the resolved sandbox tool set (see
    ``_resolve_sandbox_tools``), not the raw session list: core tools get their
    hand-written stub, MCP tools get one generated from their schema, and
    anything else is ignored.

    Args:
        enabled_tools: Tool names callable from the sandbox this session.
        transport: ``"uds"`` for Unix domain socket (local backend) or
                   ``"file"`` for file-based RPC (remote backends).
    """
    tools_to_generate = sorted(set(enabled_tools))

    stub_functions = []
    export_names = []
    for tool_name in tools_to_generate:
        if tool_name in _TOOL_STUBS:
            func_name, sig, doc, args_expr = _TOOL_STUBS[tool_name]
            stub_functions.append(
                f"def {func_name}({sig}):\n"
                f"    {doc}\n"
                f"    return _call({func_name!r}, {args_expr})\n"
            )
            export_names.append(func_name)
            continue
        if _is_mcp_tool(tool_name):
            source = _mcp_stub_source(tool_name)
            if source is not None:
                stub_functions.append(source)
                export_names.append(tool_name)

    if transport == "stream":
        from tools.code_execution_stream import STREAM_HEADER
        header = STREAM_HEADER + _COMMON_HELPERS + _RESULT_DECODER
    elif transport == "file":
        header = _FILE_TRANSPORT_HEADER
    else:
        header = _UDS_TRANSPORT_HEADER

    # Make the module introspectable. A script author who does not know a tool's
    # exact name — likely once MCP tools are in here, since their registered name
    # carries a server prefix — can list what this module actually exports instead
    # of guessing at prefixes and failing an import.
    footer = (
        "\n\n__all__ = " + repr(sorted(export_names)) + "\n\n"
        "def list_tools():\n"
        '    """Exact names of every tool this script can call."""\n'
        "    return list(__all__)\n"
    )

    return header + f"\n_RPC_TIMEOUT = {timeout!r}\n" + "\n".join(stub_functions) + footer


# ---- Shared helpers section (embedded in both transport headers) ----------

_COMMON_HELPERS = '''\

# ---------------------------------------------------------------------------
# Convenience helpers (avoid common scripting pitfalls)
# ---------------------------------------------------------------------------

def json_parse(text: str):
    """Parse JSON tolerant of control characters (strict=False).
    Use this instead of json.loads() when parsing output from terminal()
    or web_extract() that may contain raw tabs/newlines in strings."""
    return json.loads(text, strict=False)


def shell_quote(s: str) -> str:
    """Shell-escape a string for safe interpolation into commands.
    Use this when inserting dynamic content into terminal() commands:
        terminal(f"echo {shell_quote(user_input)}")
    """
    return shlex.quote(s)


def retry(fn, max_attempts=3, delay=2):
    """Retry a function up to max_attempts times with exponential backoff.
    Use for transient failures (network errors, API rate limits):
        result = retry(lambda: terminal("gh issue list ..."))
    """
    last_err = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if attempt < max_attempts - 1:
                time.sleep(delay * (2 ** attempt))
    raise last_err

'''

# ---- Result decoding (shared by both transports) --------------------------

# An MCP tool answers with {"result": <text>} — see mcp_tool.py, which renders
# the server's content blocks into that envelope and adds "structuredContent"
# when the server sends both. A server whose payload IS JSON therefore arrives
# double-encoded, and without this every script would need a second json.loads
# on every call. That is not a hypothetical papercut: in the first live run of
# MCP-in-execute_code, three of the eight scripts the model wrote were spent
# discovering the shape rather than doing the work.
_RESULT_DECODER = '''\

def _decode_result(result):
    """Parse the JSON an MCP server nests inside its text result, in place.

    Deliberately conservative — only the MCP envelope shape is touched, and only
    when the nested text parses to a dict or list. Prose text, or a bare scalar
    that merely looks like JSON, is handed back exactly as the server sent it, so
    this can never turn a string answer into a number.
    """
    if not isinstance(result, dict) or "result" not in result:
        return result
    # The envelope and nothing else: a tool of our own that happens to use a
    # "result" key alongside others is left alone.
    if not set(result) <= {"result", "structuredContent"}:
        return result
    nested = result["result"]
    if not isinstance(nested, str):
        return result
    try:
        parsed = json.loads(nested)
    except (ValueError, TypeError):
        return result
    if not isinstance(parsed, (dict, list)):
        return result
    decoded = dict(result)
    decoded["result"] = parsed
    return decoded

'''

# ---- UDS transport (local backend) ---------------------------------------

_UDS_TRANSPORT_HEADER = '''\
"""Auto-generated tool RPC stubs."""
import json, os, socket, shlex, threading, time

_sock = None
# The RPC server handles a single client connection serially and has no
# request-id in the protocol, so concurrent _call() invocations from multiple
# threads (e.g. ThreadPoolExecutor) would race on the shared socket and get
# each other's responses. Serialize the entire send+recv round-trip.
_call_lock = threading.Lock()
''' + _COMMON_HELPERS + _RESULT_DECODER + '''\

def _connect():
    """Connect to the parent's RPC server via the transport it picked.

    HERMES_RPC_SOCKET can be either:
      - a filesystem path (POSIX Unix domain socket — the default on
        Linux and macOS)
      - a string of the form ``tcp://127.0.0.1:<port>`` (Windows, where
        AF_UNIX is unreliable — the parent falls back to loopback TCP)
    """
    global _sock
    if _sock is None:
        endpoint = os.environ["HERMES_RPC_SOCKET"]
        if endpoint.startswith("tcp://"):
            # tcp://host:port  (host is always 127.0.0.1 in practice — we
            # only bind loopback server-side)
            _host_port = endpoint[len("tcp://"):]
            _host, _, _port = _host_port.rpartition(":")
            _sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            _sock.connect((_host or "127.0.0.1", int(_port)))
        else:
            _sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            _sock.connect(endpoint)
        _sock.settimeout(_RPC_TIMEOUT)
    return _sock

def _call(tool_name, args):
    """Send a tool call to the parent process and return the parsed result."""
    request = json.dumps({
        "tool": tool_name,
        "args": args,
        "token": os.environ.get("HERMES_RPC_TOKEN", ""),
    }) + "\\n"
    with _call_lock:
        conn = _connect()
        conn.sendall(request.encode())
        buf = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                raise RuntimeError("Agent process disconnected")
            buf += chunk
            if buf.endswith(b"\\n"):
                break
    raw = buf.decode().strip()
    result = json.loads(raw)
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            return result
    return _decode_result(result)

'''

# ---- File-based transport (remote backends) -------------------------------

_FILE_TRANSPORT_HEADER = '''\
"""Auto-generated tool RPC stubs (file-based transport)."""
import json, os, shlex, tempfile, threading, time

_RPC_DIR = os.environ.get("HERMES_RPC_DIR") or os.path.join(tempfile.gettempdir(), "hermes_rpc")
_seq = 0
# `_seq += 1` is not atomic (read-modify-write), so concurrent _call()
# invocations from multiple threads could allocate the same sequence number
# and clobber each other's request files. Guard seq allocation with a lock.
_seq_lock = threading.Lock()
''' + _COMMON_HELPERS + _RESULT_DECODER + '''\

def _call(tool_name, args):
    """Send a tool call request via file-based RPC and wait for response."""
    global _seq
    with _seq_lock:
        _seq += 1
        seq = _seq
    seq_str = f"{seq:06d}"
    req_file = os.path.join(_RPC_DIR, f"req_{seq_str}")
    res_file = os.path.join(_RPC_DIR, f"res_{seq_str}")

    # Write request atomically (write to .tmp, then rename).
    # encoding="utf-8" is critical: on Windows-hosted remote backends
    # (or any non-UTF-8 locale) the default open() mode would mangle
    # non-ASCII chars in tool args when encoding them as JSON.
    tmp = req_file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({
            "tool": tool_name,
            "args": args,
            "seq": seq,
            "token": os.environ.get("HERMES_RPC_TOKEN", ""),
        }, f)
    os.rename(tmp, req_file)

    # Wait for response with adaptive polling
    deadline = time.monotonic() + _RPC_TIMEOUT
    poll_interval = 0.05  # Start at 50ms
    while not os.path.exists(res_file):
        if time.monotonic() > deadline:
            raise RuntimeError(f"RPC timeout: no response for {tool_name} after {_RPC_TIMEOUT:g}s")
        time.sleep(poll_interval)
        poll_interval = min(poll_interval * 1.2, 0.25)  # Back off to 250ms

    with open(res_file, encoding="utf-8") as f:
        raw = f.read()

    # Clean up response file
    try:
        os.unlink(res_file)
    except OSError:
        pass

    result = json.loads(raw)
    if isinstance(result, dict) and result.get("_rpc_transport_error"):
        raise RuntimeError(result["_rpc_transport_error"])
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            return result
    return _decode_result(result)

'''


# ---------------------------------------------------------------------------
# RPC server (runs in a thread inside the parent process)
# ---------------------------------------------------------------------------

# Terminal parameters that must not be used from ephemeral sandbox scripts
_TERMINAL_BLOCKED_PARAMS = {"background", "pty", "notify_on_complete", "watch_patterns"}


class _NestedToolDispatcher:
    """One script's authenticated RPC dispatch, shared by both transports."""

    def __init__(self, task_id, log, counter, limit, allowed_tools, execution):
        self.task_id = task_id
        self.log = log
        self.counter = counter
        self.limit = limit
        self.allowed_tools = allowed_tools
        self.execution = execution
        self.namespace = uuid.uuid4().hex
        self._lock = threading.Lock()

    def dispatch(self, tool_name: str, tool_args: dict) -> str:
        from model_tools import handle_function_call
        from tools.interrupt import bind_execution_scope

        if tool_name not in self.allowed_tools:
            available = ", ".join(sorted(self.allowed_tools))
            return json.dumps({"error": (
                f"Tool '{tool_name}' is not available in execute_code. "
                f"Available: {available}"
            )})
        with self._lock:
            if self.counter[0] >= self.limit:
                return json.dumps({"error": (
                    f"Tool call limit reached ({self.limit}). "
                    "No more tool calls allowed in this execution."
                )})
            reason = self.execution.termination_reason()
            if reason is not None:
                return json.dumps({
                    "status": "timeout" if reason == "timeout" else "interrupted",
                    "termination_reason": reason,
                    "error": "Script execution ended.",
                })
            call_id = f"nested_{self.namespace}_{self.counter[0]}"
            self.counter[0] += 1
            # Cancellation may flush usage before a slow external operation
            # returns. Publish admission while holding the same budget lock;
            # queued and rejected calls never reach this entry.
            entry = {
                "tool": tool_name,
                "tool_call_id": call_id,
                "args_preview": str(tool_args)[:80],
                "duration": 0.0,
            }
            self.log.append(entry)
        if tool_name == "terminal" and isinstance(tool_args, dict):
            for param in _TERMINAL_BLOCKED_PARAMS:
                tool_args.pop(param, None)

        started = time.monotonic()
        try:
            with bind_execution_scope(self.execution), thread_scoped_silence():
                result = handle_function_call(
                    tool_name, tool_args, task_id=self.task_id, tool_call_id=call_id,
                )
        except Exception as exc:
            logger.error("Nested tool call failed (tool_call_id=%s)", call_id, exc_info=True)
            result = tool_error(str(exc))
        entry["duration"] = round(time.monotonic() - started, 2)
        return result


def _rpc_server_loop(
    server_sock: socket.socket,
    task_id: str,
    tool_call_log: list,
    tool_call_counter: list,   # mutable [int] so the thread can increment
    max_tool_calls: int,
    allowed_tools: frozenset,
    stop_event: threading.Event,
    rpc_token: str,
    execution=None,
):
    """
    Accept one client connection and dispatch tool-call requests until
    the client disconnects or the call limit is reached.
    """
    from tools.interrupt import ToolExecutionScope

    dispatcher = _NestedToolDispatcher(
        task_id, tool_call_log, tool_call_counter, max_tool_calls, allowed_tools,
        execution or ToolExecutionScope(stop_event),
    )

    conn = None
    try:
        server_sock.settimeout(0.05)
        while not stop_event.is_set():
            try:
                conn, _ = server_sock.accept()
                break
            except socket.timeout:
                continue
        if conn is None:
            return
        conn.settimeout(0.2)

        buf = b""
        while not stop_event.is_set():
            try:
                chunk = conn.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                break
            buf += chunk

            # Process all complete newline-delimited messages in the buffer
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue

                try:
                    request = json.loads(line.decode())
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    resp = tool_error(f"Invalid RPC request: {exc}")
                    conn.sendall((resp + "\n").encode())
                    continue

                if not rpc_token or not secrets.compare_digest(
                    # Compare as bytes: compare_digest raises TypeError on a
                    # str with non-ASCII characters, and the token comes from
                    # sandbox-script-supplied JSON.
                    str(request.get("token") or "").encode(), rpc_token.encode()
                ):
                    resp = json.dumps({"error": "Unauthorized RPC request"})
                    conn.sendall((resp + "\n").encode())
                    continue

                tool_name = request.get("tool", "")
                tool_args = request.get("args", {})

                result = dispatcher.dispatch(tool_name, tool_args)

                conn.sendall((result + "\n").encode())

    except socket.timeout:
        logger.debug("RPC listener socket timeout")
    except OSError as e:
        logger.debug("RPC listener socket error: %s", e, exc_info=True)
    finally:
        if conn:
            try:
                conn.close()
            except OSError as e:
                logger.debug("RPC conn close error: %s", e)


# ---------------------------------------------------------------------------
# Remote execution support (file-based RPC via terminal backend)
# ---------------------------------------------------------------------------

def _get_or_create_env(task_id: str):
    """Get or create the terminal environment for *task_id*.

    Reuses the same environment (container/sandbox/SSH session) that the
    terminal and file tools use, creating one if it doesn't exist yet.
    Returns ``(env, env_type)`` tuple.
    """
    from tools.terminal_tool import (
        _active_environments, _env_lock, _create_environment,
        _get_env_config, _last_activity, _start_cleanup_thread,
        _creation_locks, _creation_locks_lock, _task_env_overrides,
        _resolve_container_task_id,
    )

    effective_task_id = _resolve_container_task_id(task_id)

    # Fast path: environment already exists
    with _env_lock:
        if effective_task_id in _active_environments:
            _last_activity[effective_task_id] = time.time()
            return _active_environments[effective_task_id], _get_env_config()["env_type"]

    # Slow path: create environment (same pattern as file_tools._get_file_ops)
    with _creation_locks_lock:
        if effective_task_id not in _creation_locks:
            _creation_locks[effective_task_id] = threading.Lock()
        task_lock = _creation_locks[effective_task_id]

    with task_lock:
        with _env_lock:
            if effective_task_id in _active_environments:
                _last_activity[effective_task_id] = time.time()
                return _active_environments[effective_task_id], _get_env_config()["env_type"]

        config = _get_env_config()
        env_type = config["env_type"]
        overrides = _task_env_overrides.get(effective_task_id, {})

        if env_type == "docker":
            image = overrides.get("docker_image") or config["docker_image"]
        elif env_type == "singularity":
            image = overrides.get("singularity_image") or config["singularity_image"]
        elif env_type == "modal":
            image = overrides.get("modal_image") or config["modal_image"]
        elif env_type == "daytona":
            image = overrides.get("daytona_image") or config["daytona_image"]
        else:
            image = ""

        cwd = overrides.get("cwd") or config["cwd"]

        container_config = None
        if env_type in {"docker", "singularity", "modal", "daytona", "sprites"}:
            container_config = {
                "container_cpu": config.get("container_cpu", 1),
                "container_memory": config.get("container_memory", 5120),
                "container_disk": config.get("container_disk", 51200),
                "container_persistent": config.get("container_persistent", True),
                "docker_volumes": config.get("docker_volumes", []),
                "docker_run_as_host_user": config.get("docker_run_as_host_user", False),
                "docker_network": config.get("docker_network", True),
                "sprites_url": config.get("sprites_url", ""),
                "sprites_bearer": config.get("sprites_bearer", ""),
                "sprites_brand": config.get("sprites_brand", "default"),
            }

        ssh_config = None
        if env_type == "ssh":
            ssh_config = {
                "host": config.get("ssh_host", ""),
                "user": config.get("ssh_user", ""),
                "port": config.get("ssh_port", 22),
                "key": config.get("ssh_key", ""),
                "persistent": config.get("ssh_persistent", False),
            }

        local_config = None
        if env_type == "local":
            local_config = {
                "persistent": config.get("local_persistent", False),
            }

        logger.info("Creating new %s environment for execute_code task %s...",
                     env_type, effective_task_id[:8])
        env = _create_environment(
            env_type=env_type,
            image=image,
            cwd=cwd,
            timeout=config["timeout"],
            ssh_config=ssh_config,
            container_config=container_config,
            local_config=local_config,
            task_id=effective_task_id,
            host_cwd=config.get("host_cwd"),
        )

        with _env_lock:
            _active_environments[effective_task_id] = env
            _last_activity[effective_task_id] = time.time()

        _start_cleanup_thread()
        logger.info("%s environment ready for execute_code task %s",
                     env_type, effective_task_id[:8])
        return env, env_type


# Base64 characters per shipping command when falling back to the shell. Backends
# cap how long a single command may be, and the generated tools module is as big as
# the session's tool surface — one stub per MCP tool — so a whole file will not
# reliably fit in one command.
_SHIP_CHUNK_CHARS = 24_000


def _checked_remote_execute(env, command: str, *, timeout: int = 30) -> dict:
    """A nonzero shell exit must never count as successful response delivery."""
    result = env.execute(command, cwd="/", timeout=timeout)
    if result.get("returncode", 1) != 0:
        raise RuntimeError("Remote file operation failed")
    return result


def _ship_file_to_remote(env, remote_path: str, content: str) -> None:
    """Write *content* to *remote_path* on the remote environment.

    Prefers the backend's own file write when it has one: the shell fallback puts
    the file's bytes INSIDE a command string, and a command has a length limit that
    a file does not.

    The fallback uses ``base64 -d`` rather than stdin piping because some backends
    (Modal) don't reliably deliver stdin_data to chained commands. Base64 output is
    shell-safe ([A-Za-z0-9+/=]) so single quotes are fine, and it is appended in
    chunks so file size never becomes command length.
    """
    writer = getattr(env, "write_file_content", None)
    if callable(writer):
        try:
            if writer(remote_path, content):
                return
        except Exception as exc:
            logger.debug(
                "First-class write of %s failed (%s); falling back to the shell",
                remote_path, exc,
            )

    encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
    quoted_remote_path = shlex.quote(remote_path)
    quoted_b64_path = shlex.quote(f"{remote_path}.b64")
    # Truncate staging even for an empty response and on every delivery retry.
    _checked_remote_execute(env, f": > {quoted_b64_path}")
    for index in range(0, len(encoded), _SHIP_CHUNK_CHARS):
        chunk = encoded[index:index + _SHIP_CHUNK_CHARS]
        _checked_remote_execute(env, f"printf %s '{chunk}' >> {quoted_b64_path}")
    _checked_remote_execute(
        env,
        f"base64 -d < {quoted_b64_path} > {quoted_remote_path} && rm -f {quoted_b64_path}",
    )


def _env_temp_dir(env: Any) -> str:
    """Return a writable temp dir for env-backed execute_code sandboxes."""
    get_temp_dir = getattr(env, "get_temp_dir", None)
    if callable(get_temp_dir):
        try:
            temp_dir = get_temp_dir()
            if isinstance(temp_dir, str) and temp_dir.startswith("/"):
                return temp_dir.rstrip("/") or "/"
        except Exception as exc:
            logger.debug("Could not resolve execute_code env temp dir: %s", exc)
    candidate = tempfile.gettempdir()
    if isinstance(candidate, str) and candidate.startswith("/"):
        return candidate.rstrip("/") or "/"
    return "/tmp"


def _inner_tool_counts(tool_call_log: list) -> Dict[str, int]:
    """Count executed calls per tool name from the RPC log.

    ``tool_call_log`` is appended to only AFTER a call clears the allow-list,
    cancellation fence and call-count limit. It is recorded before invoking the
    handler, so cancellation cannot lose an already-admitted in-flight call.
    A call that executed and then failed still counts — it consumed
    whatever the provider charges for, which is the same trade-off the message-
    row counting downstream already makes.
    """
    counts: Dict[str, int] = {}
    for entry in tool_call_log:
        name = str((entry or {}).get("tool") or "").strip()
        if name:
            counts[name] = counts.get(name, 0) + 1
    return counts


def _flush_inner_tool_usage(tool_call_log: list) -> None:
    """Persist this script's tool executions to ``session_tool_usage``.

    A sandbox RPC call dispatches through the normal tool handler but leaves NO
    ``role='tool'`` message behind — that's the whole point of programmatic tool
    calling, and it means anything counting tool usage from the transcript sees
    a script's calls as a single ``execute_code``. Recording them here is what
    keeps usage accounting (and, for the Omnio deployment, external-tool
    metering of paid tools like web_search or a connector) whole.

    Called from the ``finally`` of both execution paths so a timed-out,
    interrupted, or crashed script still accounts for the calls it already made.

    Best-effort: never raises into the tool result. But it logs at WARNING
    rather than DEBUG on failure, because a dropped write here is a tool call
    that executed and will never be counted anywhere.
    """
    counts = _inner_tool_counts(tool_call_log)
    if not counts:
        return
    try:
        from gateway.session_context import get_session_env
        from hermes_state import SessionDB

        session_id = str(get_session_env("HERMES_SESSION_ID") or "").strip()
        if not session_id:
            # No session identity (bare CLI one-shot, some test harnesses) —
            # there is nothing to attribute the calls to. Not an error.
            logger.debug(
                "execute_code: no session id in context; skipping tool-usage accounting"
            )
            return
        # SessionDB() resolves the process's active state.db the same way every
        # other caller does (HERMES_HOME → profile dir), which is also the file
        # external readers watch. Do not substitute a hand-built path.
        SessionDB().record_tool_usage(session_id, counts, source="execute_code")
    except Exception as exc:
        logger.warning(
            "execute_code: failed to record inner tool usage (%s calls across "
            "%s tools will go uncounted): %s",
            sum(counts.values()), len(counts), exc,
            exc_info=True,
        )


def _resolve_remote_script_cwd(
    mode: str,
    staging_dir: str,
    task_id: str = "",
) -> Optional[str]:
    """Working directory for a script running on a REMOTE terminal backend.

    - ``strict``: the staging dir, as on the local path.
    - ``project``: the session's own working directory, so a script's relative
      paths land where ``terminal``'s do and a file it writes is still there
      afterwards. ``None`` means "don't cd at all" — the backend then applies its
      own default working directory, which is the same one a bare ``terminal``
      command gets, and is the right answer whenever the session has not moved.

    Deliberately does NOT stat the candidates the way the local resolver does:
    these paths exist on the remote machine, so an ``isdir`` check here would ask
    the wrong filesystem and reject every valid answer.
    """
    if mode != "project":
        return staging_dir
    if task_id:
        try:
            from tools.terminal_tool import get_session_cwd

            recorded = get_session_cwd(task_id)
            if recorded:
                return str(recorded)
        except Exception as exc:
            logger.debug("execute_code: no session cwd record for %s: %s", task_id, exc)
        try:
            from tools.file_tools import _registered_task_cwd_override

            override = _registered_task_cwd_override(task_id)
            if override:
                return str(override)
        except Exception as exc:
            logger.debug("execute_code: no registered cwd override for %s: %s", task_id, exc)
    return None


def _rpc_poll_loop(
    env,
    rpc_dir: str,
    task_id: str,
    tool_call_log: list,
    tool_call_counter: list,
    max_tool_calls: int,
    allowed_tools: frozenset,
    stop_event: threading.Event,
    rpc_token: str,
    delivery_errors: Optional[list] = None,
    execution=None,
):
    """Poll the remote filesystem for tool call requests and dispatch them.

    Runs in a background thread.  Each ``env.execute()`` spawns an
    independent process, so these calls run safely concurrent with the
    script-execution thread.
    """
    from tools.interrupt import ToolExecutionScope

    dispatcher = _NestedToolDispatcher(
        task_id, tool_call_log, tool_call_counter, max_tool_calls, allowed_tools,
        execution or ToolExecutionScope(stop_event),
    )

    poll_interval = 0.1  # 100 ms

    quoted_rpc_dir = shlex.quote(rpc_dir)
    # A request is executed once for this RPC lifetime. Keep its result even
    # after publication: a failed unlink or a stale listing cannot replay it.
    completed = {}
    delivery_attempts = {}
    while not stop_event.is_set():
        try:
            # List pending request files (skip .tmp partials)
            ls_result = env.execute(
                f"ls -1 {quoted_rpc_dir}/req_* 2>/dev/null || true",
                cwd="/",
                timeout=10,
            )
            output = ls_result.get("output", "").strip()
            if not output:
                stop_event.wait(poll_interval)
                continue

            req_files = sorted([
                f.strip() for f in output.split("\n")
                if f.strip()
                and not f.strip().endswith(".tmp")
                and "/req_" in f.strip()
            ])

            for req_file in req_files:
                if stop_event.is_set():
                    break

                quoted_req_file = shlex.quote(req_file)
                # Read request
                read_result = env.execute(
                    f"cat {quoted_req_file}",
                    cwd="/",
                    timeout=10,
                )
                if read_result.get("returncode", 0) != 0:
                    # A timed-out or failed read says nothing about the
                    # request. Keep it for the next poll: deleting it would
                    # leave the script waiting for a response that never comes.
                    logger.debug("Could not read RPC request %s", req_file)
                    continue
                try:
                    request = json.loads(read_result.get("output", ""))
                except (json.JSONDecodeError, ValueError):
                    logger.debug("Malformed RPC request in %s", req_file)
                    # Remove bad request to avoid infinite retry
                    env.execute(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
                    continue

                if not rpc_token or not secrets.compare_digest(
                    # Compare as bytes: compare_digest raises TypeError on a
                    # str with non-ASCII characters, and the token comes from
                    # sandbox-script-supplied JSON.
                    str(request.get("token") or "").encode(), rpc_token.encode()
                ):
                    logger.debug("Unauthorized RPC request in %s", req_file)
                    env.execute(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
                    continue

                tool_name = request.get("tool", "")
                tool_args = request.get("args", {})
                seq = request.get("seq", 0)
                seq_str = f"{seq:06d}"
                res_file = f"{rpc_dir}/res_{seq_str}"
                quoted_res_file = shlex.quote(res_file)

                if req_file in completed:
                    tool_result = completed[req_file]
                else:
                    tool_result = dispatcher.dispatch(tool_name, tool_args)

                    completed[req_file] = tool_result

                try:
                    _ship_file_to_remote(env, res_file + ".tmp", tool_result)
                    _checked_remote_execute(
                        env, f"mv {quoted_res_file}.tmp {quoted_res_file}"
                    )
                except Exception:
                    attempts = delivery_attempts.get(req_file, 0) + 1
                    delivery_attempts[req_file] = attempts
                    if attempts < 3:
                        continue
                    message = "RPC result delivery failed; the tool already ran and was not repeated."
                    if delivery_errors is not None:
                        delivery_errors.append(message)
                    logger.warning("Remote RPC response delivery failed after %d attempts", attempts)
                    # A small receipt can still cross a size-limited transport.
                    # The generated client raises instead of mistaking it for data.
                    completed[req_file] = json.dumps({"_rpc_transport_error": message})
                    try:
                        _ship_file_to_remote(env, res_file + ".tmp", completed[req_file])
                        _checked_remote_execute(env, f"mv {quoted_res_file}.tmp {quoted_res_file}")
                    except Exception:
                        # The transport is unavailable even for an error receipt.
                        # End polling; the bounded script execution reports the
                        # recorded infrastructure failure, without another dispatch.
                        return

                _checked_remote_execute(env, f"rm -f {quoted_req_file}", timeout=5)

        except Exception as e:
            if not stop_event.is_set():
                logger.debug("RPC poll error: %s", e, exc_info=True)

        if not stop_event.is_set():
            stop_event.wait(poll_interval)


def _open_remote_code_rpc(env, token, transport):
    """Select transport before staging a script; never retry executed work."""
    if transport not in {"file", "stream", "auto"}:
        raise ValueError("rpc_transport must be file, stream or auto")
    if transport == "file":
        return "file", None, None
    opener = getattr(env, "open_code_rpc", None)
    if transport == "stream":
        if not callable(opener):
            raise ValueError("Stream RPC requires a compatible Toolbox environment")
        connection, path = opener(token)
        return "stream", connection, path
    if callable(opener):
        try:
            opened = opener(token)
            if opened is not None:
                return "stream", *opened
        except Exception as exc:
            logger.info("execute_code stream unavailable before execution: %s", type(exc).__name__)
    return "file", None, None


def _execution_timeout_limits(config: dict) -> tuple[int, int]:
    """Retain a legacy configured ceiling until a host opts into larger allowances."""
    configured = config.get("timeout", DEFAULT_TIMEOUT)
    default = min(configured, MAX_TIMEOUT) if type(configured) is int and configured > 0 else DEFAULT_TIMEOUT
    ceiling = config.get("max_timeout", config.get("timeout", MAX_TIMEOUT))
    maximum = min(ceiling, MAX_TIMEOUT) if type(ceiling) is int and ceiling > 0 else default
    return min(default, maximum), maximum


def _execution_timeout(requested: Optional[int], config: dict) -> int:
    """Resolve one finite script allowance before allocating execution resources."""
    default, maximum = _execution_timeout_limits(config)
    if requested is None:
        return default
    if type(requested) not in (int, float) or not 1 <= requested <= maximum or requested != int(requested):
        raise ValueError(f"timeout must be an integer from 1 to {maximum} seconds.")
    return int(requested)


def _script_timeout_message(timeout: float) -> str:
    return (
        f"Script execution timed out (script limit: {timeout:g}s). "
        "Printed output and files saved outside the temporary script directory are retained. "
        "Continue from saved progress; do not repeat completed calls."
    )


def _execute_remote(
    code: str,
    task_id: Optional[str],
    enabled_tools: Optional[List[str]],
    timeout: Optional[int] = None,
) -> str:
    """Run a script remotely with transport selected before execution.

    Tool calls cross an authenticated stream when supported, or use
    request/response files when file transport is selected.
    """

    _cfg = _load_config()
    try:
        timeout = _execution_timeout(timeout, _cfg)
    except ValueError as exc:
        return tool_error(str(exc))
    max_tool_calls = _cfg.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS)

    sandbox_tools = _resolve_sandbox_tools(enabled_tools)

    effective_task_id = task_id or "default"
    env, env_type = _get_or_create_env(effective_task_id)

    sandbox_id = uuid.uuid4().hex[:12]
    temp_dir = _env_temp_dir(env)
    sandbox_dir = f"{temp_dir}/hermes_exec_{sandbox_id}"
    quoted_sandbox_dir = shlex.quote(sandbox_dir)
    quoted_rpc_dir = shlex.quote(f"{sandbox_dir}/rpc")

    delivery_errors: list = []
    tool_call_log: list = []
    tool_call_counter = [0]
    exec_start = time.monotonic()
    stop_event = threading.Event()
    from tools.interrupt import ToolExecutionScope

    execution = ToolExecutionScope(stop_event)
    rpc_thread = None
    stream = None
    connection = None

    try:
        # Verify Python is available on the remote
        py_check = env.execute(
            "command -v python3 >/dev/null 2>&1 && echo OK",
            cwd="/", timeout=15,
        )
        py_check_output = str(py_check.get("output", ""))
        if "OK" not in py_check_output and py_check.get("returncode") == 1:
            return json.dumps({
                "status": "error",
                "error": (
                    f"Python 3 is not available in the {env_type} terminal "
                    "environment. Install Python to use execute_code with "
                    "remote backends."
                ),
                "tool_calls_made": 0,
                "duration_seconds": 0,
            })
        if "OK" not in py_check_output:
            raise RuntimeError(
                "Python 3 availability probe failed without proving Python "
                "is absent "
                f"(exit code {py_check.get('returncode', 'unknown')})"
            )

        # Create sandbox directory on remote
        env.execute(
            f"mkdir -p {quoted_rpc_dir}", cwd="/", timeout=10,
        )

        rpc_token = secrets.token_urlsafe(32)
        transport, connection, socket_path = _open_remote_code_rpc(
            env, rpc_token, _cfg.get("rpc_transport", "file"),
        )

        # Generate and ship files
        tools_src = generate_hermes_tools_module(
            list(sandbox_tools), transport=transport, timeout=timeout,
        )
        _ship_file_to_remote(env, f"{sandbox_dir}/{_sandbox_module_name()}.py", tools_src)
        _ship_file_to_remote(env, f"{sandbox_dir}/script.py", code)

        # Wrapped so the thread inherits the turn's approval context + callbacks
        # (see tools.thread_context) — else sandbox RPC tool calls lose approval
        # routing (#33057).
        if transport == "stream":
            from tools.code_execution_stream import StreamDispatcher
            from agent.tool_dispatch_helpers import is_code_execution_read_safe
            dispatcher = _NestedToolDispatcher(
                effective_task_id, tool_call_log, tool_call_counter,
                max_tool_calls, sandbox_tools, execution,
            )
            stream = StreamDispatcher(
                connection, dispatcher.dispatch, execution,
                concurrency=_cfg.get("rpc_concurrency", 8),
                read_safe=is_code_execution_read_safe,
            )
            stream.start()
        else:
            rpc_thread = threading.Thread(
                target=propagate_context_to_thread(_rpc_poll_loop),
                args=(
                    env, f"{sandbox_dir}/rpc", effective_task_id,
                    tool_call_log, tool_call_counter, max_tool_calls,
                    sandbox_tools, stop_event, rpc_token, delivery_errors, execution,
                ),
                daemon=True,
            )
            rpc_thread.start()

        # Build environment variable prefix for the script. PYTHONPATH carries the
        # staging dir so `from hermes_tools import ...` resolves even when the
        # script runs from somewhere else — the same guard the local path uses for
        # project mode.
        env_prefix = (
            f"HERMES_RPC_DIR={shlex.quote(f'{sandbox_dir}/rpc')} "
            f"HERMES_RPC_TOKEN={shlex.quote(rpc_token)} "
            f"PYTHONPATH={quoted_sandbox_dir} "
            f"PYTHONDONTWRITEBYTECODE=1"
        )
        if transport == "stream":
            env_prefix += f" HERMES_RPC_SOCKET={shlex.quote(socket_path)}"
        tz = os.getenv("HERMES_TIMEZONE", "").strip()
        if tz:
            env_prefix += f" TZ={shlex.quote(tz)}"

        # Run from the session's working directory, not the staging dir, so a
        # script's relative paths mean what they mean everywhere else in the
        # session. The staging dir is deleted in the `finally` below, so a file
        # written relative to it would vanish with it — the one place a script can
        # silently lose its own output.
        script_cwd = _resolve_remote_script_cwd(
            _get_execution_mode(), sandbox_dir, effective_task_id
        )
        cd_prefix = f"cd {shlex.quote(script_cwd)} && " if script_cwd else ""
        quoted_script_path = shlex.quote(f"{sandbox_dir}/script.py")

        # Execute the script on the remote backend
        logger.info("Executing code on %s backend (task %s)...",
                     env_type, effective_task_id[:8])
        execution.start(timeout)
        from tools.interrupt import bind_execution_scope
        with bind_execution_scope(execution):
            script_result = env.execute(
                f"{cd_prefix}{env_prefix} python3 -u {quoted_script_path}",
                timeout=timeout,
            )

        stdout_text = script_result.get("output", "") or ""
        exit_code = script_result.get("returncode", -1)
        status = "success"

        # Check for timeout/interrupt from the backend
        termination_reason = script_result.get("termination_reason") or execution.termination_reason()
        if termination_reason is None and exit_code in {124, 130}:
            termination_reason = "timeout" if exit_code == 124 else "interrupted"
        if termination_reason is not None:
            status = "timeout" if termination_reason == "timeout" else "interrupted"

    except Exception as exc:
        duration = round(time.monotonic() - exec_start, 2)
        logger.error(
            "execute_code remote failed after %ss with %d tool calls: %s: %s",
            duration, tool_call_counter[0], type(exc).__name__, exc,
            exc_info=True,
        )
        return json.dumps({
            "status": "error",
            "error": str(exc),
            "tool_calls_made": tool_call_counter[0],
            "duration_seconds": duration,
        }, ensure_ascii=False)

    finally:
        # Stop the polling thread
        execution.cancel()
        if stream is not None:
            stream.close()
            delivery_errors.extend(stream.errors)
        elif connection is not None:
            connection.close()
        if rpc_thread is not None:
            rpc_thread.join(timeout=5)

        # Account the calls the script made before anything else can fail.
        # Joined the poll thread first so the log is complete.
        _flush_inner_tool_usage(tool_call_log)

        # Clean up remote sandbox dir
        try:
            env.execute(
                f"rm -rf {quoted_sandbox_dir}", cwd="/", timeout=15,
            )
        except Exception:
            logger.debug("Failed to clean up remote sandbox %s", sandbox_dir)

    duration = round(time.monotonic() - exec_start, 2)

    # --- Post-process output (same as local path) ---

    # Sprites publishes via the shared cache projection. Keep #114's direct
    # transfer for all other remote backends, including already-warm containers
    # that may have been created before the stdout cache directory existed.
    stdout_text, stdout_metadata = _truncate_stdout_text(
        stdout_text, env=None if env_type == "sprites" else env,
    )

    # Strip ANSI escape sequences
    from tools.ansi_strip import strip_ansi
    stdout_text = strip_ansi(stdout_text)

    # Redact secrets. code_file=True: execute_code output is code-execution
    # output that often echoes source/config — skip false-positive ENV/JSON/
    # f-string-template redaction while still masking real credentials.
    from agent.redact import redact_sensitive_text
    stdout_text = redact_sensitive_text(stdout_text, code_file=True)

    # Build response
    result: Dict[str, Any] = {
        "status": status,
        "output": stdout_text,
        "exit_code": exit_code,
        "tool_calls_made": tool_call_counter[0],
        "duration_seconds": duration,
    }
    _inner_counts = _inner_tool_counts(tool_call_log)
    if _inner_counts:
        # Per-tool breakdown of what the script called. Informational — for the
        # model, the activity feed, and debugging. NOT the accounting record:
        # that is `session_tool_usage` (see _flush_inner_tool_usage), because a
        # large result can be offloaded to a file and replaced with a preview
        # (tools/tool_result_storage.py), which would silently drop this field.
        result["inner_tool_calls"] = _inner_counts
    result.update(stdout_metadata)
    if termination_reason is not None:
        result["termination_reason"] = termination_reason

    if status == "timeout":
        timeout_msg = _script_timeout_message(timeout)
        result["error"] = timeout_msg
        # Include timeout message in output so the LLM always surfaces it
        # to the user (see local path comment — same reasoning, #10807).
        if stdout_text:
            result["output"] = stdout_text + f"\n\n⏰ {timeout_msg}"
        else:
            result["output"] = f"⏰ {timeout_msg}"
        logger.warning(
            "execute_code (remote) timed out after %ss (limit %ss) with %d tool calls",
            duration, timeout, tool_call_counter[0],
        )
    elif status == "interrupted":
        result["output"] = (
            stdout_text + "\n[execution interrupted]"
        )
    elif exit_code != 0:
        result["status"] = "error"
        result["error"] = f"Script exited with code {exit_code}"

    if delivery_errors:
        result["status"] = "error"
        result["error"] = delivery_errors[-1]
    return json.dumps(result, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def execute_code(
    code: str,
    task_id: Optional[str] = None,
    enabled_tools: Optional[List[str]] = None,
    timeout: Optional[int] = None,
) -> str:
    """
    Run a Python script in a sandboxed child process with RPC access
    to a subset of Hermes tools.

    Dispatches to the local (UDS) or remote (file-based RPC) path
    depending on the configured terminal backend.

    Args:
        code:          Python source code to execute.
        task_id:       Session task ID for tool isolation (terminal env, etc.).
        enabled_tools: Tool names enabled in the current session. The sandbox
                       gets the intersection with SANDBOX_ALLOWED_TOOLS.
        timeout:       Optional positive script allowance in seconds, up to MAX_TIMEOUT.

    Returns:
        JSON string with execution results.
    """
    if not SANDBOX_AVAILABLE:
        return json.dumps({
            "error": "execute_code sandbox is unavailable in this environment. "
                     "Use normal tool calls (terminal, read_file, write_file, ...) instead."
        })

    if not code or not code.strip():
        return tool_error("No code provided.")

    _cfg = _load_config()
    try:
        timeout = _execution_timeout(timeout, _cfg)
    except ValueError as exc:
        return tool_error(str(exc))

    # Dispatch: remote backends use file-based RPC, local uses UDS
    from tools.terminal_tool import _get_env_config, _docker_has_host_access
    _env_config = _get_env_config()
    env_type = _env_config["env_type"]

    # execute_code runs arbitrary Python (subprocess/os.system/...) that never
    # passes through terminal()/DANGEROUS_PATTERNS, so guard the whole script
    # here before either dispatch path spawns it. Runs synchronously in the
    # caller (tool-executor) thread, which holds the session context (#30882).
    # A Docker sandbox with host bind mounts is no longer isolated, so its
    # script does not get the container fast-path.
    from tools.approval import check_execute_code_guard
    _guard = check_execute_code_guard(
        code, env_type,
        has_host_access=_docker_has_host_access(_env_config),
    )
    if not _guard.get("approved", False):
        return json.dumps({
            "status": "error",
            "error": _guard.get("message") or "execute_code blocked by approval guard.",
            "tool_calls_made": 0,
            "duration_seconds": 0,
        }, ensure_ascii=False)

    # Clean interrupt slate for a user-approved script before EITHER dispatch
    # path spawns it: drop a stale bit that landed on this thread during the
    # blocking approval-wait so it can't kill the just-approved run on the first
    # poll (local _wait_for_process loop, or remote/ssh env.execute which routes
    # through the same poll loop).  A genuine post-clear interrupt re-sets the
    # bit and is still caught downstream.
    if _guard.get("user_approved"):
        from tools.interrupt import clear_current_thread_interrupt
        clear_current_thread_interrupt()

    if env_type != "local":
        return _execute_remote(code, task_id, enabled_tools, timeout=timeout)

    # --- Local execution path (UDS) ---

    # Resolve config
    max_tool_calls = _cfg.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS)

    # Determine which tools the sandbox can call
    sandbox_tools = _resolve_sandbox_tools(enabled_tools)

    # --- Set up temp directory with hermes_tools.py and script.py ---
    tmpdir = tempfile.mkdtemp(prefix="hermes_sandbox_")
    # Use /tmp on macOS to avoid the long /var/folders/... path that pushes
    # Unix domain socket paths past the 104-byte macOS AF_UNIX limit.
    # On Linux, tempfile.gettempdir() already returns /tmp.
    #
    # Windows: Python 3.9+ added partial AF_UNIX support but the file-backed
    # variant is flaky across Windows builds (requires Windows 10 1803+,
    # still fails under some configurations, and the socket file can't live
    # on the same temp drive as the script).  Fall back to loopback TCP —
    # same ephemeral port, same 1-connection listen queue, same serialized
    # request/response framing.  The generated client reads the transport
    # selector from HERMES_RPC_SOCKET (path vs. ``tcp://host:port``).
    _sock_tmpdir = "/tmp" if sys.platform == "darwin" else tempfile.gettempdir()
    _use_tcp_rpc = _IS_WINDOWS
    if _use_tcp_rpc:
        sock_path = None  # not used on Windows; TCP endpoint stored below
        rpc_endpoint = None  # set after bind()
    else:
        sock_path = os.path.join(_sock_tmpdir, f"hermes_rpc_{uuid.uuid4().hex}.sock")
        rpc_endpoint = sock_path

    tool_call_log: list = []
    tool_call_counter = [0]  # mutable so the RPC thread can increment
    exec_start = time.monotonic()
    server_sock = None
    stop_event = threading.Event()
    from tools.interrupt import ToolExecutionScope

    execution = ToolExecutionScope(stop_event)
    rpc_thread = None

    try:
        # Write the auto-generated hermes_tools module.
        # encoding="utf-8" is required on Windows — the stub and user code
        # both contain non-ASCII characters (em-dashes in docstrings, plus
        # whatever the user script carries).  Python's default open() uses
        # the system locale on Windows (cp1252 typically), which corrupts
        # those bytes; the child then fails to import with a SyntaxError
        # ("'utf-8' codec can't decode byte 0x97 in position ...") because
        # Python source files are decoded as UTF-8 by default (PEP 3120).
        # sandbox_tools is already the correct set (intersection with session
        # tools, or SANDBOX_ALLOWED_TOOLS as fallback — see lines above).
        tools_src = generate_hermes_tools_module(list(sandbox_tools), timeout=timeout)
        with open(os.path.join(tmpdir, f"{_sandbox_module_name()}.py"), "w", encoding="utf-8") as f:
            f.write(tools_src)

        # Write the user's script
        with open(os.path.join(tmpdir, "script.py"), "w", encoding="utf-8") as f:
            f.write(code)

        # --- Start RPC server ---
        rpc_token = secrets.token_urlsafe(32)
        # Two transports:
        #   POSIX: AF_UNIX stream socket on sock_path, chmod 0600 for
        #   owner-only access.  Filesystem permissions gate the socket.
        #   Windows: AF_INET stream socket on 127.0.0.1 with an ephemeral
        #   port.  No filesystem permission story, but loopback-only bind
        #   means only the current user's processes (not remote) can
        #   connect.  HERMES_RPC_SOCKET is set to ``tcp://127.0.0.1:<port>``
        #   which the generated client parses to pick AF_INET.
        if _use_tcp_rpc:
            server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server_sock.bind(("127.0.0.1", 0))  # ephemeral port
            _host, _port = server_sock.getsockname()[:2]
            rpc_endpoint = f"tcp://{_host}:{_port}"
        else:
            server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server_sock.bind(sock_path)
            os.chmod(sock_path, 0o600)
        server_sock.listen(1)

        # Wrapped so the thread inherits the turn's approval context + callbacks
        # (see tools.thread_context) — else gateway sandbox tool calls silently
        # auto-approve dangerous commands (#33057, #30882).
        rpc_thread = threading.Thread(
            target=propagate_context_to_thread(_rpc_server_loop),
            args=(
                server_sock, task_id, tool_call_log,
                tool_call_counter, max_tool_calls, sandbox_tools, stop_event, rpc_token, execution,
            ),
            daemon=True,
        )
        rpc_thread.start()

        # --- Spawn child process ---
        # Build a minimal environment for the child. We intentionally exclude
        # API keys and tokens to prevent credential exfiltration from LLM-
        # generated scripts. The child accesses tools via RPC, not direct API.
        # Exception: env vars declared by loaded skills (via env_passthrough
        # registry) or explicitly allowed by the user in config.yaml
        # (terminal.env_passthrough) are passed through.  On Windows, a small
        # OS-essential allowlist (SYSTEMROOT, WINDIR, COMSPEC, ...) is also
        # passed through — without those, the child can't create a socket
        # or spawn a subprocess.  See ``_scrub_child_env`` for the rules.
        child_env = _scrub_child_env(os.environ)
        child_env["HERMES_RPC_SOCKET"] = rpc_endpoint
        child_env["HERMES_RPC_TOKEN"] = rpc_token
        child_env["PYTHONDONTWRITEBYTECODE"] = "1"
        # Force UTF-8 for the child's stdio and default file encoding.
        #
        # Without this, on Windows sys.stdout is bound to the console code
        # page (cp1252 on US-locale installs), and any script that does
        # ``print("café")`` or ``print("→")`` crashes with:
        #
        #   UnicodeEncodeError: 'charmap' codec can't encode character
        #   '\u2192' in position N: character maps to <undefined>
        #
        # PYTHONIOENCODING fixes sys.stdin/stdout/stderr.
        # PYTHONUTF8=1 enables "UTF-8 mode" (PEP 540) which additionally
        # makes ``open()``'s default encoding UTF-8, so user scripts that
        # write files without specifying encoding= also work correctly.
        #
        # On POSIX both values usually match the locale default already,
        # so setting them is harmless belt-and-suspenders for environments
        # with a C/POSIX locale (containers, minimal base images).
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["PYTHONUTF8"] = "1"
        # Ensure the hermes-agent root is importable in the sandbox so
        # repo-root modules are available to child scripts.  We also prepend
        # the staging tmpdir so ``from hermes_tools import ...`` resolves even
        # when the subprocess CWD is not tmpdir (project mode).
        _hermes_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        _existing_pp = child_env.get("PYTHONPATH", "")
        _pp_parts = [tmpdir, _hermes_root]
        if _existing_pp:
            _pp_parts.append(_existing_pp)
        child_env["PYTHONPATH"] = os.pathsep.join(_pp_parts)
        # Inject user's configured timezone so datetime.now() in sandboxed
        # code reflects the correct wall-clock time.  Only TZ is set —
        # HERMES_TIMEZONE is an internal Hermes setting and must not leak
        # into child processes.
        _tz_name = os.getenv("HERMES_TIMEZONE", "").strip()
        if _tz_name:
            child_env["TZ"] = _tz_name
        child_env.pop("HERMES_TIMEZONE", None)

        from hermes_constants import apply_subprocess_home_env
        apply_subprocess_home_env(child_env)

        # Resolve interpreter + CWD based on execute_code mode.
        #   - strict : today's behavior (sys.executable + tmpdir CWD).
        #   - project: user's venv python + session's working directory, so
        #              project deps like pandas and user files resolve.
        # Env scrubbing and tool whitelist apply identically in both modes.
        _mode = _get_execution_mode()
        _child_python = _resolve_child_python(_mode)
        _child_cwd = _resolve_child_cwd(_mode, tmpdir, task_id=task_id or "")
        _script_path = os.path.join(tmpdir, "script.py")

        execution.start(timeout)
        proc = subprocess.Popen(
            [_child_python, "-u", _script_path],
            cwd=_child_cwd,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            creationflags=subprocess.CREATE_NO_WINDOW if _IS_WINDOWS else 0,
        )

        # --- Poll loop: watch for exit, timeout, and interrupt ---
        deadline = time.monotonic() + timeout
        stderr_chunks: list = []

        # Background readers to avoid pipe buffer deadlocks.
        # For stdout we use a head+tail strategy: keep the first HEAD_BYTES
        # and a rolling window of the last TAIL_BYTES so the final print()
        # output is never lost.  Stderr keeps head-only (errors appear early).
        _STDOUT_HEAD_BYTES = int(MAX_STDOUT_BYTES * 0.4)   # 40% head
        _STDOUT_TAIL_BYTES = MAX_STDOUT_BYTES - _STDOUT_HEAD_BYTES  # 60% tail

        def _drain(pipe, chunks, max_bytes):
            """Simple head-only drain (used for stderr)."""
            total = 0
            try:
                while True:
                    data = pipe.read(4096)
                    if not data:
                        break
                    if total < max_bytes:
                        keep = max_bytes - total
                        chunks.append(data[:keep])
                    total += len(data)
            except (ValueError, OSError) as e:
                logger.debug("Error reading process output: %s", e, exc_info=True)

        stdout_total_bytes = [0]  # mutable ref for total bytes seen
        stdout_recovery = bytearray()

        def _drain_head_tail(pipe, head_chunks, tail_chunks, head_bytes, tail_bytes, total_ref):
            """Drain stdout keeping both head and tail data."""
            head_collected = 0
            from collections import deque
            tail_buf = deque()
            tail_collected = 0
            try:
                while True:
                    data = pipe.read(4096)
                    if not data:
                        break
                    total_ref[0] += len(data)
                    # Retain the middle before the head/tail display discards
                    # it. Memory stays bounded even for an infinite writer.
                    remaining = MAX_SPILLED_STDOUT_BYTES - len(stdout_recovery)
                    if remaining > 0:
                        stdout_recovery.extend(data[:remaining])
                    # Fill head buffer first
                    if head_collected < head_bytes:
                        keep = min(len(data), head_bytes - head_collected)
                        head_chunks.append(data[:keep])
                        head_collected += keep
                        data = data[keep:]  # remaining goes to tail
                        if not data:
                            continue
                    # Everything past head goes into rolling tail buffer
                    tail_buf.append(data)
                    tail_collected += len(data)
                    # Evict old tail data to stay within tail_bytes budget
                    while tail_collected > tail_bytes and tail_buf:
                        oldest = tail_buf.popleft()
                        tail_collected -= len(oldest)
            except (ValueError, OSError):
                pass
            # Transfer final tail to output list
            tail_chunks.extend(tail_buf)

        stdout_head_chunks: list = []
        stdout_tail_chunks: list = []

        stdout_reader = threading.Thread(
            target=_drain_head_tail,
            args=(proc.stdout, stdout_head_chunks, stdout_tail_chunks,
                  _STDOUT_HEAD_BYTES, _STDOUT_TAIL_BYTES, stdout_total_bytes),
            daemon=True
        )
        stderr_reader = threading.Thread(
            target=_drain, args=(proc.stderr, stderr_chunks, MAX_STDERR_BYTES), daemon=True
        )
        stdout_reader.start()
        stderr_reader.start()

        status = "success"
        termination_reason = None
        _activity_state = {
            "last_touch": time.monotonic(),
            "start": exec_start,
        }
        try:
            from tools.environments.base import touch_activity_if_due
        except Exception:
            touch_activity_if_due = None
        poll_interval = 0.005
        while proc.poll() is None:
            reason = execution.termination_reason()
            if reason is not None:
                _kill_process_group(proc, escalate=reason == "timeout")
                termination_reason = reason
                status = "timeout" if reason == "timeout" else "interrupted"
                break
            now = time.monotonic()
            if now > deadline:
                _kill_process_group(proc, escalate=True)
                termination_reason = "timeout"
                status = "timeout"
                break
            # Periodic activity touch so the gateway's inactivity timeout
            # doesn't kill the agent during long code execution (#10807).
            if touch_activity_if_due is not None:
                try:
                    touch_activity_if_due(_activity_state, "execute_code running")
                except Exception:
                    pass
            try:
                proc.wait(timeout=min(poll_interval, max(0.0, deadline - now)))
            except subprocess.TimeoutExpired:
                pass
            poll_interval = min(0.2, poll_interval * 1.5)

        # Wait for readers to finish draining
        termination_reason = termination_reason or execution.termination_reason()
        if termination_reason is not None:
            status = "timeout" if termination_reason == "timeout" else "interrupted"
        stdout_reader.join(timeout=3)
        stderr_reader.join(timeout=3)

        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")

        stdout_text, stdout_metadata = _assemble_stdout_result(
            b"".join(stdout_head_chunks),
            b"".join(stdout_tail_chunks),
            total_bytes=stdout_total_bytes[0],
        )
        _add_stdout_spill(
            stdout_metadata, bytes(stdout_recovery),
            total_bytes=stdout_total_bytes[0],
        )

        exit_code = proc.returncode if proc.returncode is not None else -1
        duration = round(time.monotonic() - exec_start, 2)

        # Wait for RPC thread to finish
        execution.cancel()
        server_sock.close()  # break accept() so thread exits promptly
        server_sock = None  # prevent double close in finally
        rpc_thread.join(timeout=3)

        # Strip ANSI escape sequences so the model never sees terminal
        # formatting — prevents it from copying escapes into file writes.
        from tools.ansi_strip import strip_ansi
        stdout_text = strip_ansi(stdout_text)
        stderr_text = strip_ansi(stderr_text)

        # Redact secrets (API keys, tokens, etc.) from sandbox output.
        # The sandbox env-var filter (lines 434-454) blocks os.environ access,
        # but scripts can still read secrets from disk (e.g. open('~/.hermes/.env')).
        # This ensures leaked secrets never enter the model context.
        # code_file=True: this is code-execution output — skip false-positive
        # ENV/JSON/f-string-template redaction; real credentials still masked.
        from agent.redact import redact_sensitive_text
        stdout_text = redact_sensitive_text(stdout_text, code_file=True)
        stderr_text = redact_sensitive_text(stderr_text, code_file=True)

        # Build response
        result: Dict[str, Any] = {
            "status": status,
            "output": stdout_text,
            "exit_code": exit_code,
            "tool_calls_made": tool_call_counter[0],
            "duration_seconds": duration,
        }
        _inner_counts = _inner_tool_counts(tool_call_log)
        if _inner_counts:
            # Informational breakdown; see the remote path for why this is not
            # the accounting record.
            result["inner_tool_calls"] = _inner_counts
        result.update(stdout_metadata)
        if termination_reason is not None:
            result["termination_reason"] = termination_reason

        if status == "timeout":
            timeout_msg = _script_timeout_message(timeout)
            result["error"] = timeout_msg
            # Include timeout message in output so the LLM always surfaces it
            # to the user.  When output is empty, models often treat the result
            # as "nothing happened" and produce an empty response, which the
            # gateway stream consumer silently drops (#10807).
            if stdout_text:
                result["output"] = stdout_text + f"\n\n⏰ {timeout_msg}"
            else:
                result["output"] = f"⏰ {timeout_msg}"
            logger.warning(
                "execute_code timed out after %ss (limit %ss) with %d tool calls",
                duration, timeout, tool_call_counter[0],
            )
        elif status == "interrupted":
            result["output"] = stdout_text + "\n[execution interrupted]"
        elif exit_code != 0:
            result["status"] = "error"
            result["error"] = stderr_text or f"Script exited with code {exit_code}"
            # Include stderr in output so the LLM sees the traceback
            if stderr_text:
                result["output"] = stdout_text + "\n--- stderr ---\n" + stderr_text

        return json.dumps(result, ensure_ascii=False)

    except Exception as exc:
        duration = round(time.monotonic() - exec_start, 2)
        logger.error(
            "execute_code failed after %ss with %d tool calls: %s: %s",
            duration,
            tool_call_counter[0],
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        return json.dumps({
            "status": "error",
            "error": str(exc),
            "tool_calls_made": tool_call_counter[0],
            "duration_seconds": duration,
        }, ensure_ascii=False)

    finally:
        execution.cancel()
        if rpc_thread is not None:
            rpc_thread.join(timeout=3)
        # Account the calls the script made, on every exit path (success,
        # timeout, interrupt, crash) — see _flush_inner_tool_usage.
        _flush_inner_tool_usage(tool_call_log)

        # Cleanup temp dir and socket
        if server_sock is not None:
            try:
                server_sock.close()
            except OSError as e:
                logger.debug("Server socket close error: %s", e)
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
        try:
            # Only UDS has a filesystem socket to unlink; TCP sockets are
            # freed by server_sock.close() above.
            if sock_path:
                os.unlink(sock_path)
        except OSError:
            pass  # already cleaned up or never created


def _kill_process_group(proc, escalate: bool = False):
    """Kill the child and its entire process tree (cross-platform via psutil)."""
    import psutil
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        try:
            parent.terminate()
        except psutil.NoSuchProcess:
            pass
    except psutil.NoSuchProcess:
        pass
    except (PermissionError, OSError) as e:
        logger.debug("Could not terminate process tree: %s", e, exc_info=True)
        try:
            proc.kill()
        except Exception as e2:
            logger.debug("Could not kill process: %s", e2, exc_info=True)

    if escalate:
        # Give the process 5s to exit after SIGTERM, then SIGKILL
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                parent = psutil.Process(proc.pid)
                for child in parent.children(recursive=True):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                try:
                    parent.kill()
                except psutil.NoSuchProcess:
                    pass
            except psutil.NoSuchProcess:
                pass
            except (PermissionError, OSError) as e:
                logger.debug("Could not kill process tree: %s", e, exc_info=True)
                try:
                    proc.kill()
                except Exception as e2:
                    logger.debug("Could not kill process: %s", e2, exc_info=True)


def _load_config() -> dict:
    """Load code_execution config without importing the interactive CLI.

    This helper is called while building the module-level execute_code schema
    during tool discovery.  Importing ``cli`` here pulls prompt_toolkit/Rich and
    a large chunk of the classic REPL onto every agent startup path, including
    ``hermes --tui`` where it is never used.  Read the lightweight raw config
    instead; the config layer already caches by (mtime, size), and an absent
    key cleanly falls back to DEFAULT_EXECUTION_MODE.
    """
    try:
        from hermes_cli.config import read_raw_config

        cfg = read_raw_config().get("code_execution", {})
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Execution mode resolution (strict vs project)
# ---------------------------------------------------------------------------

# Valid values for code_execution.mode. Kept as a module constant so tests
# and the config layer can reference the canonical set.
EXECUTION_MODES = ("project", "strict")
DEFAULT_EXECUTION_MODE = "project"


def _get_execution_mode() -> str:
    """Return the active execute_code mode — 'project' or 'strict'.

    Reads ``code_execution.mode`` from config.yaml; invalid values fall back
    to ``DEFAULT_EXECUTION_MODE`` ('project') with a log warning.

    Mode semantics:
      - ``project`` (default): scripts run in the session's working directory
        with the active virtual environment's python, so project dependencies
        (pandas, torch, project packages) and files resolve naturally.
      - ``strict``: scripts run in an isolated temp directory with
        ``sys.executable`` (hermes-agent's python). Reproducible and the
        interpreter is guaranteed to work, but project deps and relative paths
        won't resolve.

    Env scrubbing and tool whitelist apply identically in both modes.
    """
    cfg_value = str(_load_config().get("mode", DEFAULT_EXECUTION_MODE)).strip().lower()
    if cfg_value in EXECUTION_MODES:
        return cfg_value
    logger.warning(
        "Ignoring code_execution.mode=%r (expected one of %s), falling back to %r",
        cfg_value, EXECUTION_MODES, DEFAULT_EXECUTION_MODE,
    )
    return DEFAULT_EXECUTION_MODE


@functools.lru_cache(maxsize=32)
def _is_usable_python(python_path: str) -> bool:
    """Check whether a candidate Python interpreter is usable for execute_code.

    Requires Python 3.8+ (f-strings and stdlib modules the RPC stubs need).
    Cached so we don't fork a subprocess on every execute_code call.
    """
    try:
        from agent.delegation_context import delegated_child_subprocess_env

        result = subprocess.run(
            [python_path, "-c",
             "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)"],
            timeout=5,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if _IS_WINDOWS else 0,
            stdin=subprocess.DEVNULL,
            env=delegated_child_subprocess_env(),
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired, subprocess.SubprocessError):
        return False


def _resolve_child_python(mode: str) -> str:
    """Pick the Python interpreter for the execute_code subprocess.

    In ``strict`` mode, always ``sys.executable`` — guaranteed to work and
    keeps behavior fully reproducible across sessions.

    In ``project`` mode, prefer the user's active virtualenv/conda env's
    python so ``import pandas`` etc. work. Falls back to ``sys.executable``
    if no venv is detected, the candidate binary is missing/not executable,
    or it fails a Python 3.8+ version check.
    """
    if mode != "project":
        return sys.executable

    if _IS_WINDOWS:
        exe_names = ("python.exe", "python3.exe")
        subdirs = ("Scripts",)
    else:
        exe_names = ("python", "python3")
        subdirs = ("bin",)

    for var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        root = os.environ.get(var, "").strip()
        if not root:
            continue
        for subdir in subdirs:
            for exe in exe_names:
                candidate = os.path.join(root, subdir, exe)
                if not (os.path.isfile(candidate) and os.access(candidate, os.X_OK)):
                    continue
                if _is_usable_python(candidate):
                    return candidate
                # Found the interpreter but it failed the version check —
                # log once and fall through to sys.executable.
                logger.info(
                    "execute_code: skipping %s=%s (Python version < 3.8 or broken). "
                    "Using sys.executable instead.", var, candidate,
                )
                return sys.executable

    return sys.executable


def _resolve_child_cwd(mode: str, staging_dir: str, task_id: str = "") -> str:
    """Resolve the working directory for the execute_code subprocess.

    - ``strict``: the staging tmpdir (today's behavior).
    - ``project``: the session's own cwd — its per-session cwd record
      (written after every completed terminal command), then the raw
      per-session cwd override registered via ``session.cwd.set`` /
      ``register_task_env_overrides``, then the session's TERMINAL_CWD
      (same as the terminal tool), or ``os.getcwd()`` if none points at a
      real dir. Falls back to the staging tmpdir as a last resort so we
      never invoke Popen with a nonexistent cwd.

    This mirrors the resolution ladder file tools and the terminal use
    (record → registered override → TERMINAL_CWD), so all file-writing
    paths within a session agree on the working directory. (#56047)
    """
    if mode != "project":
        return staging_dir
    if task_id:
        # 1. The session's cwd record — IS the session's `cd` state.
        try:
            from tools.terminal_tool import get_session_cwd

            recorded = get_session_cwd(task_id)
        except Exception:
            recorded = None
        if recorded and os.path.isdir(recorded):
            return recorded
        # 2. Registered workspace override (session.cwd.set → gateway/TUI/ACP).
        try:
            from tools.file_tools import _registered_task_cwd_override

            session_cwd = _registered_task_cwd_override(task_id)
        except Exception:
            session_cwd = None
        if session_cwd and os.path.isdir(session_cwd):
            return session_cwd
    raw = os.environ.get("TERMINAL_CWD", "").strip()
    if raw:
        expanded = os.path.expanduser(raw)
        if os.path.isdir(expanded):
            return expanded
    here = os.getcwd()
    if os.path.isdir(here):
        return here
    return staging_dir


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Schema
# ---------------------------------------------------------------------------

# Per-tool documentation lines for the execute_code description.
# Ordered to match the canonical display order.
_TOOL_DOC_LINES = [
    ("web_search",
     "  web_search(query: str, limit: int = 5) -> dict\n"
     "    Returns {\"data\": {\"web\": [{\"url\", \"title\", \"description\"}, ...]}}"),
    ("web_extract",
     "  web_extract(urls: list[str], char_limit: int = None) -> dict\n"
     "    Returns {\"results\": [{\"url\", \"title\", \"content\", \"error\"}, ...]} where content is markdown.\n"
     "    No LLM summarization. Pages over char_limit (default 15000) are head+tail truncated; full text stored on disk (path in the content footer)."),
    ("read_file",
     "  read_file(path: str, offset: int = 1, limit: int = 500) -> dict\n"
     "    Lines are 1-indexed. Returns {\"content\": \"...\", \"total_lines\": N}"),
    ("write_file",
     "  write_file(path: str, content: str) -> dict\n"
     "    Always overwrites the entire file."),
    ("search_files",
     "  search_files(pattern: str, target=\"content\", path=\".\", file_glob=None, limit=50) -> dict\n"
     "    target: \"content\" (search inside files) or \"files\" (find files by name). Returns {\"matches\": [...]}"),
    ("patch",
     "  patch(path: str, old_string: str, new_string: str, replace_all: bool = False) -> dict\n"
     "    Replaces old_string with new_string in the file."),
    ("terminal",
     "  terminal(command: str, timeout=None, workdir=None) -> dict\n"
     "    Foreground only (no background/pty). Returns {\"output\": \"...\", \"exit_code\": N}"),
]


def build_execute_code_schema(enabled_sandbox_tools: set = None,
                              mode: str = None) -> dict:
    """Build the execute_code schema with description listing only enabled tools.

    When tools are disabled via ``hermes tools`` (e.g. web is turned off),
    the schema description should NOT mention web_search / web_extract —
    otherwise the model thinks they are available and keeps trying to use them.

    ``mode`` controls the working-directory sentence in the description:
      - ``'strict'``: scripts run in a temp dir (not the session's CWD)
      - ``'project'`` (default): scripts run in the session's CWD with the
        active venv's python
    If ``mode`` is None, the current ``code_execution.mode`` config is read.
    """
    if enabled_sandbox_tools is None:
        enabled_sandbox_tools = SANDBOX_ALLOWED_TOOLS
    if mode is None:
        mode = _get_execution_mode()
    module = _sandbox_module_name()

    # Build tool documentation lines for only the enabled tools
    tool_lines = "\n".join(
        doc for name, doc in _TOOL_DOC_LINES if name in enabled_sandbox_tools
    )

    # MCP tools get ONE line, never a listing. A session can carry hundreds of
    # them; spelling them out here would cost more context every turn than the
    # deferred schemas the tool-search bridge exists to avoid. The model already
    # knows their names (from the tools array or the bridge catalog) and can read
    # their parameters off the generated stub or via tool_describe.
    mcp_tools = sorted(name for name in enabled_sandbox_tools if _is_mcp_tool(name))
    parallel_read_guidance = ""
    if mcp_tools:
        count = (
            "the MCP tool" if len(mcp_tools) == 1 else f"all {len(mcp_tools)} MCP tools"
        )
        tool_lines += (
            f"\n\nAlso importable: {count} available to you this "
            "session, under their exact registered names — e.g. "
            f"`from {module} import {mcp_tools[0]}`. If you are unsure of a name, "
            f"`{module}.list_tools()` returns every name this script can call; use it "
            "rather than guessing at a prefix. Each takes keyword arguments "
            "matching its schema and returns its result as a dict. This is the cheap way "
            "to run one tool over many inputs: the per-call results stay in the script "
            "instead of filling your context, so you can fetch across a whole list and "
            "print only what you concluded."
        )
    parallel_reads = ["independent read-only MCP calls"] if mcp_tools else []
    native_reads = sorted({"web_search", "web_extract"}.intersection(enabled_sandbox_tools))
    if native_reads:
        parallel_reads.append("independent Firecrawl-backed " + ", ".join(native_reads) + " calls")
    if parallel_reads:
        parallel_read_guidance = (
            " For a small set of independent reads whose full results you need, "
            "emit normal tool calls together. For a batch you will process inside "
            "a script, use concurrent.futures.ThreadPoolExecutor(max_workers=8) "
            f"for {' and '.join(parallel_reads)}. "
            "A plain loop is sequential. "
            "The runtime enforces eligibility and concurrency limits; unsupported "
            "tools or backends may serialize calls. Keep dependent reads in order "
            "and keep writes, approval-gated actions, and tools with unknown side "
            "effects out of the pool. Reduce concurrency if throttled and respect "
            "the service's retry guidance."
            " Print completed progress and save checkpoints outside the temporary "
            "script directory during long batches. If a deadline ends the script, "
            "inspect that progress and continue only the unfinished work."
        )

    # Build example import list from enabled tools
    import_examples = [n for n in ("web_search", "terminal") if n in enabled_sandbox_tools]
    if not import_examples:
        import_examples = sorted(name for name in enabled_sandbox_tools if name in _TOOL_STUBS)[:2]
    if not import_examples:
        import_examples = sorted(enabled_sandbox_tools)[:2]
    if import_examples:
        import_str = ", ".join(import_examples) + ", ..."
    else:
        import_str = "..."

    # Read the caps from config rather than restating the defaults: a deployment
    # that raises max_tool_calls for fan-out work would otherwise still be
    # telling the model the default, and the model would plan around the wrong
    # ceiling (splitting one script into several, or overrunning mid-loop).
    _limits_cfg = _load_config()
    _timeout_s, _timeout_max = _execution_timeout_limits(_limits_cfg)
    _max_calls = int(
        _limits_cfg.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS) or DEFAULT_MAX_TOOL_CALLS
    )
    _timeout_note = (
        f"{_timeout_s / 60:g}-minute" if _timeout_s % 60 == 0 else f"{_timeout_s:g}s"
    )
    limits_note = (
        f"{_timeout_note} timeout by default; set timeout in seconds for a shorter or longer "
        f"script, up to {_timeout_max}s. An earlier enclosing "
        "deadline still applies; progress does not extend the deadline. "
        f"{MAX_STDOUT_BYTES // 1000}KB inline stdout head/tail "
        f"(larger captured output is saved to a recovery artifact, up to "
        f"{MAX_SPILLED_STDOUT_BYTES // 1_000_000}MB; inspect the returned path "
        f"instead of repeating successful calls. Parse saved JSON to select "
        f"needed fields, or search/page text; check stdout_spill_truncated "
        f"before claiming complete coverage), "
        f"max {_max_calls} tool calls per script"
    )

    # CWD + interpreter guidance. Both depend on the terminal backend, not just
    # the mode: a remote backend runs the script on the same machine as terminal(),
    # with THAT machine's python3, and never with a local virtualenv. Describing
    # the local arrangement to a remote session is worse than saying nothing —
    # it promises project deps and a working directory that aren't there.
    try:
        from tools.terminal_tool import _get_env_config

        _backend = str(_get_env_config().get("env_type") or "local").lower()
    except Exception:
        _backend = "local"
    _remote_backend = _backend != "local"

    if mode == "strict":
        where = "on the terminal's machine" if _remote_backend else ""
        cwd_note = (
            f"Scripts run in their own temp dir{' ' + where if where else ''}, not the "
            "session's working directory, and that dir is deleted afterwards — write files "
            "to an absolute path, and read user files with absolute paths or "
            "terminal()/read_file()."
        )
    elif _remote_backend:
        cwd_note = (
            "Scripts run on the same machine as terminal(), in the same working directory, "
            "so relative paths mean what they mean in terminal() and a file you write stays "
            "put. They run with that machine's python3 — the standard library is always "
            "there; any other library has to be installed for that interpreter."
        )
    else:
        cwd_note = (
            "Scripts run in the session's working directory with the active venv's python, "
            "so project deps (pandas, etc.) and relative paths work like in terminal()."
        )

    description = (
        "Run a Python script that can call your tools programmatically. "
        "Use this for programmatic processing, control flow, or context reduction "
        "across tool calls."
        f"{parallel_read_guidance} "
        "Use this when you need 3+ tool calls with processing logic between them, "
        "need to filter/reduce large tool outputs before they enter your context, "
        "need conditional branching (if X then Y else Z), or need to loop "
        "(fetch N pages, process N files, retry on failure).\n\n"
        "Use normal tool calls instead when: single tool call with no processing, "
        "you need to see the full result and apply complex reasoning, "
        "or the task requires interactive user input.\n\n"
        f"Available via `from {module} import ...`:\n\n"
        f"{tool_lines}\n\n"
        f"Limits: {limits_note}. "
        "terminal() is foreground-only (no background or pty).\n\n"
        f"{cwd_note}\n\n"
        "Print your final result to stdout. Use Python stdlib (json, re, math, csv, "
        "datetime, collections, etc.) for processing between tool calls.\n\n"
        f"Also available (no import needed — built into {module}):\n"
        "  json_parse(text: str) — json.loads with strict=False; use for terminal() output with control chars\n"
        "  shell_quote(s: str) — shlex.quote(); use when interpolating dynamic strings into shell commands\n"
        "  retry(fn, max_attempts=3, delay=2) — retry with exponential backoff for transient failures"
    )

    return {
        "name": "execute_code",
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "Python code to execute. Import tools with "
                        f"`from {module} import {import_str}` "
                        "and print your final result to stdout."
                    ),
                },
                "timeout": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": _timeout_max,
                    "description": (
                        "Optional wall-clock allowance for this script in seconds. "
                        f"Omit to use the {_timeout_s:g}s default; request up to {_timeout_max}s "
                        "when the expected work needs more time. Progress does not renew it."
                    ),
                },
            },
            "required": ["code"],
        },
    }


# Default schema used at registration time (all sandbox tools listed,
# current configured mode).  model_tools.py rebuilds per-session anyway.
EXECUTE_CODE_SCHEMA = build_execute_code_schema()


# --- Registry ---
from tools.registry import registry, tool_error

registry.register(
    name="execute_code",
    toolset="code_execution",
    schema=EXECUTE_CODE_SCHEMA,
    handler=lambda args, **kw: execute_code(
        code=args.get("code", ""),
        timeout=args.get("timeout"),
        task_id=kw.get("task_id"),
        enabled_tools=kw.get("enabled_tools")),
    check_fn=check_sandbox_requirements,
    emoji="🐍",
    max_result_size_chars=100_000,
)
