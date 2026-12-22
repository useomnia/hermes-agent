"""Hermes' Browser Use CLI 3.0 browser surface.

The CLI is a managed subprocess boundary and the selected browser surface;
when the exact Hermes-managed installation is missing, ``browser_exec``
returns an actionable setup error rather than downgrading. There is no
user-facing backend switch or floating ``uvx`` fallback. Omnio executes Python in the paired Toolbox holder and never on the
Hermes host. Standalone Hermes keeps a hashed logical identity for every
conversation/session and uses it as ``BU_NAME``.
"""

import atexit
import contextlib
import hashlib
import json
import logging
import os
import posixpath
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from tools.private_run import bound_targeting
from tools.toolbox_identity import toolbox_identity_headers
from utils import is_truthy_value

logger = logging.getLogger(__name__)

_DIRECT_PROVIDER_KEY = "browser-use"
BROWSER_USE_PACKAGE = "browser-use==0.13.8"
BROWSER_USE_CLI_VERSION = "0.1.9"

# Shared-browser daemon names become the BU_NAME env var. Omnio's templated
# CDP path uses a private hashed runtime for every logical session and keeps
# ``default`` only for the unnamed live Toolbox tab.
_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

_DEFAULT_TIMEOUT_S = 300
_MIN_TIMEOUT_S = 5
_MAX_TIMEOUT_S = 1800
_STDERR_CAP_CHARS = 4000

# Omnio's paired Toolbox owns the Browser Use process. The HTTP request must
# outlive the runner's own timeout by a small amount so the client can receive
# the final result, but never gets an unbounded transport timeout. A timed-out
# request is *not* replayed: the runner may already have executed model code.
_REMOTE_TRANSPORT_HEADROOM_S = 5.0
_REMOTE_CANCEL_TIMEOUT_S = 5.0

# A screenshot is an image artifact, not an arbitrary Toolbox file. Keep the
# temporary vision copy bounded even if a hostile/buggy Toolbox lies about its
# Content-Length. This is intentionally lower than the general file broker
# artifact cap because native vision only needs a resized rendering.
_REMOTE_SCREENSHOT_MAX_BYTES = 16 * 1024 * 1024
_REMOTE_SCREENSHOT_READ_CHUNK_BYTES = 64 * 1024
_REMOTE_SCREENSHOT_FETCH_TIMEOUT_S = 30.0
_REMOTE_SCREENSHOT_ROOTS = ("/tmp/screenshots",)

# Screenshot paths printed by capture_screenshot() in the exec output.
# Two alternatives: POSIX absolute (/tmp/shot.png) and Windows drive-letter
# absolute (C:\Users\...\shot.png or C:/Users/.../shot.png). Browser Use on
# Windows prints native paths — the POSIX-only pattern silently dropped them
# and screenshot_path / the multimodal attach never fired (#83884).
_IMAGE_PATH_RE = re.compile(
    r"((?:[A-Za-z]:[\\/]|/)[^\s\"']+?\.(?:png|jpe?g|webp))", re.IGNORECASE
)

# http(s) URL literals in exec code checked against browser_navigate's policy
_URL_RE = re.compile(r"https?://[^\s'\"\\)]+", re.IGNORECASE)

# Browser Harness already owns the daemon lifecycle.  Hermes tracks only the
# exact named endpoint it started so timeout/turn cleanup can ask the managed
# CLI to stop that daemon without ever killing Toolbox Chrome or another
# conversation's process.
_HARNESS_LOCK = threading.RLock()
_ACTIVE_HARNESSES: Dict[str, Dict[str, Any]] = {}
_HARNESS_CLEANUP_STOP = threading.Event()
_HARNESS_CLEANUP_THREAD: Optional[threading.Thread] = None


def _blocked_url_in_code(code: str) -> Optional[str]:
    """Return an error if a URL literal fails the built-in navigation checks."""
    from tools.browser_tool import evaluate_url_safety

    for url in _URL_RE.findall(code or ""):
        err = evaluate_url_safety(url)
        if err:
            return err.get("error", "Blocked: unsafe URL")
    return None


def _base_subprocess_env() -> dict:
    from tools.browser_tool import _build_browser_env

    env = _build_browser_env()
    # The browser-use CLI runs under its own Python (uv tool / uvx), which
    # may differ from Hermes's venv Python. PYTHONPATH/PYTHONHOME inherited
    # from the agent process point at Hermes's venv site-packages, and a
    # child interpreter honors them ahead of its own site-packages — so the
    # CLI imports compiled C-extensions (e.g. pydantic_core) built for the
    # wrong interpreter and crashes on ABI mismatch (#83427, #84841, #86006,
    # #86104). Strip both — the CLI manages its own environment and never
    # needs Hermes's import path.
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    # These values belong to Hermes' gateway/session context or to another
    # harness instance. Resolve the task-aware CDP URL below and then export
    # only the concrete BU_* endpoint plus the hashed instance directories.
    for key in (
        "HERMES_SESSION_ID",
        "HERMES_SESSION_KEY",
        "BU_NAME",
        "BH_RUNTIME_DIR",
        "BH_RUNTIME_DIR_SHARED",
        "BH_TMP_DIR",
        "BH_TMP_DIR_SHARED",
        "BH_AGENT_WORKSPACE",
        "BU_AUTOSPAWN",
        "BROWSER_CDP_URL_TEMPLATE",
        "BROWSER_CDP_URL",
        "BU_CDP_WS",
        "BU_CDP_URL",
    ):
        env.pop(key, None)
    # Same class of hazard, PATH flavor: profile-spawned workers (kanban
    # bots, cron jobs) can hand down a PATH of only version-manager dirs,
    # which kills the uv trampoline before the CLI's Python starts. Floor
    # the PATH so coreutils are always reachable (see below).
    env["PATH"] = _floor_subprocess_path(env.get("PATH", ""))
    # Browser Use and Browser Harness both honor this switch.  Force it even
    # when the parent gateway inherited a truthy value: a managed child must
    # not emit third-party usage telemetry on behalf of Hermes.
    env["ANONYMIZED_TELEMETRY"] = "false"
    env["BROWSER_USE_TELEMETRY"] = "0"
    env["BROWSER_HARNESS_TELEMETRY"] = "0"
    env["DO_NOT_TRACK"] = "1"
    return env


def _floor_subprocess_path(path: str) -> str:
    """Guarantee core system dirs survive onto the CLI subprocess PATH.

    Profile workers can inherit a PATH holding only version-manager dirs
    (observed: the nvm node dir repeated 7x, nothing else). That is fatal
    for the uv-installed browser-use binary: its POSIX sh trampoline
    resolves ``dirname``/``realpath`` through PATH, so without /usr/bin it
    dies with ``realpath: not found … exec: /python: not found`` (exit
    127) before its own Python ever starts. Reuses browser_tool's
    ``_merge_browser_path`` floor — same hazard, same sane-dir list — and
    falls back to appending FHS bin dirs if that import is unavailable.
    Windows .cmd shims don't trampoline through PATH, so no-op there.
    """
    if os.name == "nt":
        return path
    try:
        from tools.browser_tool import _merge_browser_path

        return _merge_browser_path(path or "")
    except Exception:
        pass
    parts = [p for p in (path or "").split(os.pathsep) if p]
    existing = set(parts)
    for directory in (
        "/usr/local/sbin",
        "/usr/local/bin",
        "/usr/sbin",
        "/usr/bin",
        "/sbin",
        "/bin",
    ):
        if directory not in existing and os.path.isdir(directory):
            parts.append(directory)
    return os.pathsep.join(parts)


def _read_browser_cfg() -> dict:
    """Return the ``browser:`` config section, or {} on any failure."""
    try:
        from hermes_cli.config import cfg_get, read_raw_config

        cfg = cfg_get(read_raw_config(), "browser", default={})
        return cfg if isinstance(cfg, dict) else {}
    except Exception as e:
        logger.debug("Could not read browser config section: %s", e)
        return {}


def is_browser_use_cli_mode() -> bool:
    """Return whether the clean Browser Use surface owns browser tools.

    Surface selection is deliberately independent of installation state.  A
    failed provisioning step must produce an actionable ``browser_exec``
    install error, not silently restore the legacy browser_* tools with a
    different isolation and CDP contract.  The only exception is Camofox,
    whose HTTP/Firefox backend cannot be driven by Browser Harness.
    """
    try:
        from tools.browser_camofox import is_camofox_mode

        if is_camofox_mode():
            return False
    except Exception as e:  # pragma: no cover - optional plugin
        logger.debug("Camofox activity check failed: %s", e)
    return True


def _managed_bin_dir() -> Optional[str]:
    """Hermes' install-scoped bin dir, shared by every profile.

    Profile gateways replace ``HERMES_HOME`` with
    ``<root>/profiles/<name>``.  Browser Use is installed once by Hermes (and
    by Omnio provisioning) under ``<root>/bin``; profile cloning deliberately
    does not duplicate managed executables.  Resolve the root explicitly so a
    brand gateway sees the same pinned CLI as the default profile.
    """
    try:
        from hermes_constants import get_default_hermes_root

        return str(get_default_hermes_root() / "bin")
    except Exception as e:  # pragma: no cover — defensive
        logger.debug("Could not resolve managed bin dir: %s", e)
        return None


def _cli_version_probe_env() -> dict:
    """Minimal, scrubbed environment for ``browser-use --version``."""
    # Reuse the same credential-scrubbed boundary as a real exec. Version
    # probing is still an untrusted subprocess invocation; it must not receive
    # the gateway's full environment merely because it only asks for a version.
    try:
        env = _base_subprocess_env()
    except Exception:
        # Keep discovery usable in a minimal bootstrap/test interpreter while
        # still passing only the process essentials needed by a CLI shim.
        env = {
            key: os.environ[key]
            for key in ("HOME", "USER", "SystemRoot", "WINDIR")
            if os.environ.get(key)
        }
        env["PATH"] = _floor_subprocess_path(os.environ.get("PATH", ""))
        env["ANONYMIZED_TELEMETRY"] = "false"
        env["BROWSER_USE_TELEMETRY"] = "0"
        env["BROWSER_HARNESS_TELEMETRY"] = "0"
        env["DO_NOT_TRACK"] = "1"
    for key in (
        "BROWSERBASE_API_KEY",
        "BROWSERBASE_PROJECT_ID",
        "BROWSER_USE_API_KEY",
        "FIRECRAWL_API_KEY",
        "FIRECRAWL_API_URL",
        "FIRECRAWL_BROWSER_TTL",
    ):
        env.pop(key, None)
    return env


def _managed_cli_is_current(path: str) -> bool:
    """Verify the managed executable is the pinned CLI 0.1.9."""
    try:
        result = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            env=_cli_version_probe_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    output = f"{result.stdout or ''}\n{result.stderr or ''}"
    return bool(
        result.returncode == 0
        and re.search(
            rf"(?<![0-9]){re.escape(BROWSER_USE_CLI_VERSION)}(?![0-9])",
            output,
        )
    )


def _find_cli() -> Optional[List[str]]:
    """Locate only the exact Hermes-managed Browser Use executable.

    A PATH or ``uvx`` hit is deliberately ignored.  Those paths are mutable
    user state and can silently drift away from the harness version that the
    Omnio runtime was provisioned with.
    """
    bin_dir = _managed_bin_dir()
    if not bin_dir:
        return None
    for name in ("browser-use", "browser-use.exe", "browser-use.cmd"):
        candidate = Path(bin_dir) / name
        if candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
            path = str(candidate)
            if _managed_cli_is_current(path):
                return [path]
    direct = shutil.which("browser-use", path=bin_dir)
    return [direct] if direct and _managed_cli_is_current(direct) else None


def install_cli(timeout_s: int = 600) -> Tuple[bool, str]:
    """Install the browser-use CLI persistently via ``uv tool install``.

    Resolution order for uv: Hermes' managed uv (bootstrapped on demand via
    ``hermes_cli.managed_uv.ensure_uv``) → uv on PATH. The binary is linked
    into the installation root's ``bin`` directory (``UV_TOOL_BIN_DIR``) so
    ``_find_cli()`` resolves it for every profile without touching the user's
    PATH.

    Returns ``(ok, message)`` — never raises.
    """
    # MANAGED-FIRST: only the managed copy short-circuits the install. A
    # browser-use found on PATH is a user-level side install — it must NOT
    # prevent provisioning the canonical Hermes-managed copy, or resolution
    # stays pinned to a binary we don't control (version drift, no updates
    # through hermes tools).
    bin_dir = _managed_bin_dir()
    if bin_dir:
        managed = _find_cli()
        if managed:
            return (
                True,
                f"browser-use CLI {BROWSER_USE_CLI_VERSION} already installed ({managed[0]})",
            )

    uv_bin: Optional[str] = None
    try:
        from hermes_cli.managed_uv import ensure_uv

        uv_bin = str(ensure_uv() or "") or None
    except Exception as e:
        logger.debug("Managed uv bootstrap unavailable: %s", e)
    if not uv_bin:
        uv_bin = shutil.which("uv")
    if not uv_bin:
        return False, (
            "uv is not available and could not be bootstrapped. Install uv "
            "(https://docs.astral.sh/uv/) and run `uv tool install "
            f"{BROWSER_USE_PACKAGE}`."
        )

    env = dict(os.environ)
    env["UV_NO_CONFIG"] = "1"
    if bin_dir:
        try:
            Path(bin_dir).mkdir(parents=True, exist_ok=True)
            env["UV_TOOL_BIN_DIR"] = bin_dir
        except OSError as e:
            logger.debug("Could not prepare %s: %s", bin_dir, e)

    try:
        result = subprocess.run(
            [uv_bin, "tool", "install", "--force", BROWSER_USE_PACKAGE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return (
            False,
            f"`uv tool install {BROWSER_USE_PACKAGE}` timed out after {timeout_s}s",
        )
    except Exception as e:
        return False, f"Failed to run `uv tool install {BROWSER_USE_PACKAGE}`: {e}"

    if result.returncode != 0:
        tail = "\n".join(
            (result.stderr or result.stdout or "").strip().splitlines()[-3:]
        )
        return False, f"`uv tool install {BROWSER_USE_PACKAGE}` failed:\n{tail}"

    found = _find_cli()
    if not found or len(found) != 1:
        return False, (
            "install reported success but the browser-use binary is still "
            f"not resolvable — run `uv tool install {BROWSER_USE_PACKAGE}` manually"
        )
    return True, f"browser-use CLI installed ({found[0]})"


def _canonical_conversation_id(task_id: Optional[str]) -> str:
    """Return the stable conversation identity used for harness naming.

    Omnio binds ``HERMES_SESSION_ID`` in the gateway context.  A delegated
    child task may have a different task id, but it must still share the
    parent conversation's browser.  The task id is therefore only a fallback
    for non-gateway callers.  The final process/thread fallback is unique to
    this process and intentionally never the literal ``default``.
    """
    candidates: list[str] = []
    try:
        from gateway.session_context import get_session_env

        for key in ("HERMES_SESSION_ID", "HERMES_SESSION_KEY"):
            value = str(get_session_env(key) or "").strip()
            if value:
                candidates.append(value)
    except Exception:
        pass
    for key in ("HERMES_SESSION_ID", "HERMES_SESSION_KEY"):
        value = os.environ.get(key, "").strip()
        if value:
            candidates.append(value)
    task = str(task_id or "").strip()
    if task:
        candidates.append(f"task:{task}")
    if candidates:
        return candidates[0]
    return f"process:{os.getpid()}:thread:{threading.get_ident()}"


def _derive_bu_name(task_id: Optional[str], session_name: str = "") -> str:
    """Hash conversation + optional name into a valid, non-sensitive BU_NAME."""
    conversation = _canonical_conversation_id(task_id)
    optional = str(session_name or "").strip()
    digest = hashlib.sha256(
        f"hermes-browser-use-v1\0{conversation}\0{optional}".encode("utf-8")
    ).hexdigest()
    # ``bu-`` keeps the value valid for browser_harness' [A-Za-z0-9_-] name
    # grammar while making it obvious in diagnostics that this is a managed
    # Hermes endpoint, never an operator-provided raw session name.
    return f"bu-{digest[:48]}"


def _omnio_template_cdp_configured() -> bool:
    """Whether Omnio's conversation-scoped CDP relay is configured."""
    return bool(os.environ.get("BROWSER_CDP_URL_TEMPLATE", "").strip())


def _browser_use_cloud_autospawn_enabled() -> bool:
    """Whether the existing Browser Use cloud credentials opt into spawning.

    This is provider configuration, not a Browser Use-vs-legacy feature flag:
    the only browser surface remains ``browser_exec``.  Keep the old opt-in
    semantics so a direct Browser Use API key does not unexpectedly create a
    billable remote browser when a paired CDP endpoint is absent.
    """
    cfg = _read_browser_cfg()
    if not isinstance(cfg, dict) or is_truthy_value(
        cfg.get("use_gateway"), default=False
    ):
        return False
    provider = str(cfg.get("cloud_provider") or "").strip().lower()
    if provider not in {"", _DIRECT_PROVIDER_KEY}:
        return False
    try:
        from tools.browser_camofox import is_camofox_mode

        if is_camofox_mode():
            return False
    except Exception:
        pass
    return bool(os.getenv("BROWSER_USE_API_KEY"))


def _workspace_dir(task_id: Optional[str], session_name: str = "") -> Optional[str]:
    """Stable conversation/session scratch dir across delegated browser calls.

    A delegated child task id is an execution detail, not the browser
    conversation identity.  Keep workspace files alongside the daemon's
    canonical conversation/name key so a child call can see helpers and
    accumulated results created by its parent (and vice versa).
    """
    expected_name = _derive_bu_name(task_id, session_name)
    existing = os.environ.get("BH_AGENT_WORKSPACE")
    # Preserve an explicitly provisioned workspace only when it is already
    # keyed by Hermes' digest. Never inherit a generic/raw path that would
    # make delegated tasks in one conversation appear to lose their helpers.
    if existing:
        try:
            if Path(existing).name == expected_name:
                return existing
        except (TypeError, ValueError):
            pass
    try:
        from hermes_constants import get_hermes_home

        # Include the optional session label only through the same digest used
        # for BU_NAME.  The human label and canonical session id must never be
        # written into a path, and delegated task ids must not split one
        # conversation's durable browser workspace into several directories.
        safe = expected_name[:80]
        path = Path(get_hermes_home()) / "cache" / "browser-use" / "workspace" / safe
        path.mkdir(parents=True, exist_ok=True)
        return str(path)
    except Exception as e:
        logger.debug("browser_exec workspace unavailable: %s", e)
        return None


def _find_screenshot(stdout: str, since: float) -> Optional[str]:
    """Return the last screenshot path printed during this exec, or None.

    Only accepts files that exist and were written after the exec started
    """
    for path in reversed(_IMAGE_PATH_RE.findall(stdout or "")):
        try:
            if os.path.isfile(path) and os.path.getmtime(path) >= since - 1:
                return path
        except OSError:
            continue
    return None


def _native_screenshot_result(
    result: Dict[str, Any],
    path: str,
    *,
    display_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build a multimodal result while retaining a remote virtual path.

    ``path`` is the local file used for image decoding. ``display_path`` is
    optionally the Toolbox virtual path that must remain in tool metadata and
    text so Omnia's ``omnio_paths`` wrapper can compose with this result.
    """
    try:
        from pathlib import Path

        from tools.vision_tools import (
            _EMBED_MAX_DIMENSION,
            _EMBED_TARGET_BYTES,
            _resize_image_for_vision,
            _should_use_native_vision_fast_path,
        )

        if not _should_use_native_vision_fast_path():
            return None
        # History-reuse cap (#92699): this data URL bakes into the tool
        # result and is re-sent on every later turn — same policy as the
        # vision_analyze / browser_vision native embeds (256 KB / 1568 px,
        # JPEG quality ladder instead of PNG dimension-halving).
        data_url = _resize_image_for_vision(
            Path(path),
            mime_type="image/png",
            max_base64_bytes=_EMBED_TARGET_BYTES,
            max_dimension=_EMBED_MAX_DIMENSION,
            force_jpeg=True,
        )
        visible_path = display_path or path
        if display_path is not None:
            visible_result = dict(result)
            visible_result["screenshot_path"] = visible_path
            visible_meta = visible_result.get("meta")
            visible_meta = dict(visible_meta) if isinstance(visible_meta, dict) else {}
            visible_meta["screenshot_path"] = visible_path
            visible_meta["native_vision"] = True
            visible_result["meta"] = visible_meta
        else:
            # Keep standalone/legacy Browser Use result text byte-compatible.
            visible_result = result
        text = json.dumps(visible_result, ensure_ascii=False)
        return {
            "_multimodal": True,
            "content": [
                {
                    "type": "text",
                    "text": (
                        text + "\n\nThe screenshot from this call is attached — "
                        "inspect it with your native vision."
                    ),
                },
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
            "text_summary": text,
            "meta": {"screenshot_path": visible_path, "native_vision": True},
        }
    except Exception as e:
        logger.debug("Native screenshot attach failed (falling back to text): %s", e)
        return None


def _native_vision_enabled() -> bool:
    """Return whether this model can consume native image attachments."""
    try:
        from tools.vision_tools import _should_use_native_vision_fast_path

        return bool(_should_use_native_vision_fast_path())
    except Exception:
        return False


_UNBINDABLE_TOOLBOX_ERROR = (
    "Omnio's paired Toolbox browser runner is not reachable through a local "
    "endpoint for this run. Browser Python cannot run on the Hermes host."
)


def _omnio_browser_exec_url() -> str:
    """Return the separately provisioned Toolbox execution endpoint."""
    return os.environ.get("OMNIO_BROWSER_EXEC_URL", "").strip().rstrip("/")


def _canonical_browser_session_id(task_id: Optional[str]) -> str:
    """Resolve the infrastructure-owned session id used by Toolbox headers."""
    try:
        from tools.browser_tool import _browser_session_id

        return str(_browser_session_id(task_id) or "").strip()
    except Exception as exc:  # pragma: no cover - defensive partial imports
        logger.debug("Could not resolve the Omnio browser session id: %s", exc)
        return ""


def _omnio_remote_binding(
    task_id: Optional[str],
) -> Tuple[Optional[str], Optional[Dict[str, str]], Optional[str]]:
    """Build the authenticated remote execution binding.

    Returns ``(url, headers, error)``. Once the explicit execution capability
    is present, missing pair credentials are an error and never permit a local
    CLI fallback.
    """
    exec_url = _omnio_browser_exec_url()
    if not exec_url:
        return None, None, None

    base_url = os.environ.get("OMNIO_TOOLBOX_URL", "").strip().rstrip("/")
    bearer = os.environ.get("OMNIO_TOOLBOX_BEARER", "").strip()
    if not base_url:
        # A few bootstrap callers inject only the full capability URL. Derive
        # the file API origin when it has the canonical suffix, while still
        # requiring the pair bearer below.
        suffix = "/browser/exec"
        if exec_url.endswith(suffix):
            base_url = exec_url[: -len(suffix)].rstrip("/")
    if not bearer:
        return (
            None,
            None,
            "Omnio's paired Toolbox browser runner is configured but its "
            "pair credentials are unavailable. Reprovision this Omnio "
            "sandbox, then retry.",
        )

    try:
        identity = toolbox_identity_headers(exec_url)
    except ValueError:
        return None, None, _UNBINDABLE_TOOLBOX_ERROR
    session_id = _canonical_browser_session_id(task_id)
    headers = {
        "Authorization": f"Bearer {bearer}",
        "Content-Type": "application/json",
        # The paired proxy may buffer/decode the response before forwarding
        # it. Request identity explicitly so it cannot retain a stale
        # Content-Encoding header after that transformation.
        "Accept-Encoding": "identity",
        **identity,
    }
    if session_id:
        headers["X-Hermes-Session-Id"] = session_id
    return exec_url, headers, None


def _bounded_timeout(timeout_s: Any) -> int:
    """Normalize browser execution timeouts to the public 5..1800 contract."""
    try:
        return max(_MIN_TIMEOUT_S, min(int(timeout_s), _MAX_TIMEOUT_S))
    except (TypeError, ValueError):
        return _DEFAULT_TIMEOUT_S


def _remote_screenshot_path_error(path: str) -> Optional[str]:
    """Reject screenshot paths outside the Toolbox's virtual roots."""
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        return "Toolbox returned an unsafe screenshot path; refusing to fetch it."
    # Keep this lexical and strict. ``/tmp/../home`` is not accepted even
    # though it starts with an allowed prefix, and ``//tmp`` is not an alias
    # for the Toolbox's virtual /tmp root.
    normalized = posixpath.normpath(path)
    if normalized != path:
        return "Toolbox returned an unsafe screenshot path; refusing to fetch it."
    if not any(
        path == root or path.startswith(root + "/") for root in _REMOTE_SCREENSHOT_ROOTS
    ):
        return "Toolbox returned an unsafe screenshot path; refusing to fetch it."
    return None


def _fetch_remote_screenshot(
    path: str,
    *,
    task_id: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Fetch one authenticated Toolbox screenshot to a bounded temp file.

    The returned local path is for native image decoding only and must be
    deleted by the caller. No redirects are followed, preventing pair bearer
    forwarding to an untrusted origin.
    """
    path_error = _remote_screenshot_path_error(path)
    if path_error:
        return None, path_error

    base_url = os.environ.get("OMNIO_TOOLBOX_URL", "").strip().rstrip("/")
    if not base_url:
        exec_url = _omnio_browser_exec_url()
        suffix = "/browser/exec"
        if exec_url.endswith(suffix):
            base_url = exec_url[: -len(suffix)].rstrip("/")
    bearer = os.environ.get("OMNIO_TOOLBOX_BEARER", "").strip()
    if not base_url or not bearer:
        return (
            None,
            "Toolbox returned a screenshot but its pair file transport is "
            "unavailable. Reprovision this Omnio sandbox, then retry.",
        )
    try:
        identity = toolbox_identity_headers(base_url)
    except ValueError:
        return None, _UNBINDABLE_TOOLBOX_ERROR
    headers = {
        "Authorization": f"Bearer {bearer}",
        **identity,
    }
    session_id = _canonical_browser_session_id(task_id)
    if session_id:
        headers["X-Hermes-Session-Id"] = session_id

    suffix = Path(path).suffix[:16]
    temp_path: Optional[str] = None
    keep_temp = False
    response = None
    try:
        response = requests.get(
            f"{base_url}/files",
            params={"path": path},
            headers=headers,
            timeout=_REMOTE_SCREENSHOT_FETCH_TIMEOUT_S,
            stream=True,
            allow_redirects=False,
        )
        status_code = int(getattr(response, "status_code", 0) or 0)
        if status_code != 200:
            return (
                None,
                "Toolbox screenshot download failed; retry the browser step "
                f"(HTTP {status_code}).",
            )
        response_headers = getattr(response, "headers", {}) or {}
        content_length = response_headers.get("Content-Length") or response_headers.get(
            "content-length"
        )
        if content_length:
            try:
                declared_size = int(content_length)
                if declared_size < 0:
                    return None, "Toolbox returned an invalid screenshot size."
                if declared_size > _REMOTE_SCREENSHOT_MAX_BYTES:
                    return None, "Toolbox screenshot exceeds the maximum allowed size."
            except (TypeError, ValueError):
                return None, "Toolbox returned an invalid screenshot size."

        handle = tempfile.NamedTemporaryFile(
            prefix="hermes-toolbox-screenshot-",
            suffix=suffix,
            delete=False,
        )
        temp_path = handle.name
        total_bytes = 0
        try:
            with handle:
                iterator = getattr(response, "iter_content", None)
                if callable(iterator):
                    chunks = iterator(chunk_size=_REMOTE_SCREENSHOT_READ_CHUNK_BYTES)
                else:
                    chunks = [getattr(response, "content", b"")]
                for chunk in chunks:
                    if not chunk:
                        continue
                    if not isinstance(chunk, (bytes, bytearray)):
                        return None, "Toolbox returned an invalid screenshot body."
                    total_bytes += len(chunk)
                    if total_bytes > _REMOTE_SCREENSHOT_MAX_BYTES:
                        return (
                            None,
                            "Toolbox screenshot exceeds the maximum allowed size.",
                        )
                    handle.write(chunk)
            if total_bytes <= 0:
                return None, "Toolbox returned an empty screenshot."
        except Exception:
            return None, "Toolbox screenshot download failed; retry the browser step."
        keep_temp = True
        return temp_path, None
    except requests.RequestException:
        return (
            None,
            "Toolbox screenshot download timed out or was unreachable; "
            "retry the browser step.",
        )
    except (OSError, ValueError, TypeError):
        return None, "Toolbox screenshot download failed; retry the browser step."
    finally:
        try:
            if response is not None:
                response.close()
        except Exception:
            pass
        if temp_path is not None and not keep_temp:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def _cancel_remote_execution(
    exec_url: str,
    headers: Dict[str, str],
    execution_id: str,
) -> bool:
    """Best-effort cancellation of one timed-out remote execution."""
    response = None
    try:
        response = requests.post(
            f"{exec_url}/cancel",
            headers=headers,
            json={"executionId": execution_id},
            timeout=_REMOTE_CANCEL_TIMEOUT_S,
            allow_redirects=False,
        )
        return 200 <= int(getattr(response, "status_code", 0) or 0) < 300
    except (requests.RequestException, OSError, ValueError, TypeError):
        return False
    finally:
        try:
            if response is not None:
                response.close()
        except Exception:
            pass


def _remote_browser_result(
    payload: Any,
    *,
    requested_session: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate and map the Toolbox response to Hermes result fields."""
    from agent.redact import redact_sensitive_text

    if not isinstance(payload, dict):
        return None, "Toolbox returned an invalid browser execution response."
    output = payload.get("output")
    returncode = payload.get("returncode")
    workspace = payload.get("workspace")
    if (
        not isinstance(output, str)
        or isinstance(returncode, bool)
        or not isinstance(returncode, int)
        or not isinstance(workspace, str)
    ):
        return None, "Toolbox returned an invalid browser execution response."
    downloads = payload.get("downloads", [])
    if not isinstance(downloads, list) or any(
        not isinstance(item, str) or not item.startswith("/tmp/downloads/")
        for item in downloads
    ):
        return None, "Toolbox returned an invalid browser execution response."

    result: Dict[str, Any] = {
        "success": returncode == 0,
        "exit_code": returncode,
        "output": redact_sensitive_text(output, force=True),
        "workspace": workspace,
        # The Omnia paths wrapper uses presence of this field to identify the
        # remote runner and skips its legacy post-call drain. Keep [] too.
        "downloads": downloads,
    }
    response_session = payload.get("session")
    if response_session is not None:
        if not isinstance(response_session, str):
            return None, "Toolbox returned an invalid browser execution response."
        if response_session or requested_session:
            result["session"] = response_session or requested_session
    elif requested_session:
        result["session"] = requested_session

    stderr = payload.get("stderr")
    if stderr is not None:
        if not isinstance(stderr, str):
            return None, "Toolbox returned an invalid browser execution response."
        stderr = redact_sensitive_text(stderr.strip(), force=True)
        if stderr:
            if len(stderr) > _STDERR_CAP_CHARS:
                stderr = stderr[:_STDERR_CAP_CHARS] + "\n… (stderr truncated)"
            result["stderr"] = stderr

    screenshot_path = payload.get("screenshotPath")
    if screenshot_path is not None:
        if not isinstance(screenshot_path, str):
            return None, "Toolbox returned an invalid browser screenshot path."
        if screenshot_path:
            path_error = _remote_screenshot_path_error(screenshot_path)
            if path_error:
                return None, path_error
            result["screenshot_path"] = screenshot_path
    return result, None


def _browser_exec_remote(
    code: str,
    *,
    session: str,
    timeout_s: Any,
    task_id: Optional[str],
):
    """Execute model-supplied Browser Use code in the paired Toolbox."""
    from tools.registry import tool_error, tool_result

    if session and not _SESSION_RE.match(session):
        return tool_error(
            f"Invalid session name {session!r}: use 1-64 letters, digits, "
            "dashes, or underscores (e.g. 'r7k2')."
        )
    timeout = _bounded_timeout(timeout_s)
    exec_url, headers, binding_error = _omnio_remote_binding(task_id)
    if binding_error:
        return tool_error(binding_error)
    if not exec_url or headers is None:
        # This helper is only called after the capability check, so reaching
        # here means the binding changed during the call. Fail closed.
        return tool_error(
            "Omnio's paired Toolbox browser runner is unavailable. "
            "Reprovision this Omnio sandbox, then retry."
        )

    execution_id = uuid.uuid4().hex
    payload = {
        "code": code,
        "session": session,
        "timeoutSeconds": timeout,
        # Infrastructure-generated, never model-selected. It lets a client
        # timeout cancel exactly this request without replaying model code.
        "executionId": execution_id,
    }
    try:
        response = requests.post(
            exec_url,
            headers=headers,
            json=payload,
            timeout=timeout + _REMOTE_TRANSPORT_HEADROOM_S,
            allow_redirects=False,
        )
    except requests.Timeout:
        cancelled = _cancel_remote_execution(exec_url, headers, execution_id)
        cancel_note = (
            "Cancellation requested"
            if cancelled
            else "Cancellation could not be confirmed"
        )
        return tool_error(
            f"Omnio Toolbox browser exec timed out after {timeout}s. "
            f"{cancel_note}; do not replay this call automatically. Retry "
            f"with a larger timeout_s (max {_MAX_TIMEOUT_S}) or split the work."
        )
    except requests.exceptions.ContentDecodingError:
        return tool_error(
            "Omnio Toolbox browser exec received an invalid remote response "
            "encoding. The request may already have executed; do not replay "
            "this call automatically. Inspect the sandbox state before retrying."
        )
    except (requests.RequestException, OSError, ValueError, TypeError):
        return tool_error(
            "Omnio Toolbox browser exec was unreachable or timed out before "
            "a result was received. The request was not replayed; verify the "
            "sandbox is ready and retry."
        )

    try:
        try:
            status_code = int(getattr(response, "status_code", 0) or 0)
        except (TypeError, ValueError):
            return tool_error(
                "Omnio Toolbox returned an invalid browser execution status."
            )
        if status_code in {404, 405, 422, 501}:
            return tool_error(
                "This Omnio sandbox's Toolbox does not support Browser Use "
                "execution yet. Reprovision this Omnio sandbox, then retry."
            )
        if status_code >= 500:
            return tool_error(
                f"Omnio Toolbox browser exec failed with HTTP {status_code}. "
                "Retry after the sandbox is ready or reprovision the Omnio "
                "sandbox; the request was not replayed."
            )
        if status_code < 200 or status_code >= 300:
            return tool_error(
                f"Omnio Toolbox rejected browser exec (HTTP {status_code}). "
                "Check the paired sandbox and retry; the request was not replayed."
            )
        try:
            response_payload = response.json()
        except (AttributeError, ValueError, TypeError):
            return tool_error(
                "Omnio Toolbox returned an invalid browser execution response."
            )
    finally:
        try:
            response.close()
        except Exception:
            pass

    result, result_error = _remote_browser_result(
        response_payload,
        requested_session=session,
    )
    if result_error:
        return tool_error(result_error)
    assert result is not None

    screenshot_path = result.get("screenshot_path")
    if screenshot_path and _native_vision_enabled():
        local_path, fetch_error = _fetch_remote_screenshot(
            screenshot_path,
            task_id=task_id,
        )
        if fetch_error:
            # Execution already succeeded. Do not turn an optional native
            # attachment failure into an error that invites the model to run
            # the browser code twice; retain the Toolbox path for an explicit
            # later image read instead.
            logger.debug("Remote native screenshot attach skipped: %s", fetch_error)
            return tool_result(result)
        assert local_path is not None
        try:
            native = _native_screenshot_result(
                result,
                local_path,
                display_path=screenshot_path,
            )
        finally:
            try:
                os.unlink(local_path)
            except OSError:
                pass
        if native is not None:
            return native
    return tool_result(result)


def _resolve_backend_cdp(
    env: dict,
    task_id: Optional[str],
    session_name: str = "",
    bu_name: Optional[str] = None,
) -> Optional[str]:
    """Point the harness at the configured browser backend's CDP endpoint.

    Resolution order (first hit wins):

    1. When Omnio's ``BROWSER_CDP_URL_TEMPLATE`` is present, the task-aware
       ``_get_task_cdp_override(task_id)`` path. The template is mandatory;
       an unresolved value is an error, never permission to attach elsewhere.
       Process-level ``BU_CDP_*`` values cannot outrank this isolation path.
    2. Outside Omnio, ``BU_CDP_WS`` / ``BU_CDP_URL`` already in the
       environment — explicit user/operator overrides passed through intact.
    3. A configured cloud browser provider (Browserbase, Firecrawl, Nous
       gateway/Browser Use cloud, …): reuse the legacy stack's
       ``_get_session_info()`` so browser_exec shares the SAME provider
       session machinery — per-task session cache, expiry replacement,
       inactivity reaper, and atexit cleanup — instead of duplicating it.
    4. Nothing configured: return None; the harness attaches to local
       Chrome (or Browser Use cloud via BU_AUTOSPAWN for legacy configs).

    ``session_name`` (the tool's ``session`` argument / BU_NAME) keys the
    provider session cache when set, so every distinct name gets its OWN
    cloud browser and the same name reuses one — that is what makes named
    sessions actually concurrent-safe on provider backends instead of all
    names sharing a single per-task browser.

    Returns an error string on provider failure, None on success.
    """
    template = os.environ.get("BROWSER_CDP_URL_TEMPLATE", "").strip()
    if not template:
        # Explicit CDP values are copied from the parent only after the
        # credential-scrubbed environment is built. They remain a supported
        # generic-Hermes override, but never supersede Omnio's conversation
        # template above.
        for key in ("BU_CDP_WS", "BU_CDP_URL"):
            value = str(env.get(key) or os.environ.get(key) or "").strip()
            if value:
                env[key] = value
                return None

    try:
        from tools.browser_tool import (
            _get_task_cdp_override,
            _get_cloud_provider,
            _get_session_info,
        )
    except Exception as e:  # pragma: no cover — stubbed browser_tool in tests
        logger.debug("browser_tool backend resolution unavailable: %s", e)
        if os.environ.get("BROWSER_CDP_URL_TEMPLATE", "").strip():
            return (
                "Omnio browser CDP is configured but its task-aware resolver "
                "is unavailable; refusing to attach to local Chrome."
            )
        return None

    try:
        # This call must stay task-aware: the Omnio relay path includes the
        # canonical conversation id, and a child task id must not accidentally
        # resolve a different conversation's endpoint.
        override = _get_task_cdp_override(str(task_id or ""))
    except Exception as exc:
        logger.warning("Omnio CDP resolution failed: %s", exc)
        override = ""
    if template and not override:
        return (
            "Omnio browser CDP is configured but unresolved for this "
            "conversation; refusing to attach to local Chrome. Verify the "
            "canonical Hermes session id and Toolbox browser relay."
        )
    if override:
        env[
            "BU_CDP_URL"
            if override.startswith(("http://", "https://"))
            else "BU_CDP_WS"
        ] = override
        return None

    try:
        provider = _get_cloud_provider()
    except Exception as e:
        logger.debug("Cloud provider lookup failed: %s", e)
        provider = None
    if provider is None:
        return None

    # Browser Use direct-API configs: the CLI talks to Browser Use cloud
    # natively (BU_AUTOSPAWN / auth login) — routing through the legacy
    # provider here would just create a second, redundant session. The
    # Nous-gateway variant (use_gateway: true) DOES resolve through the
    # provider: the gateway provisions the cloud browser server-side and
    # returns its CDP URL, giving subscribers CLI mode with no raw key.
    provider_key = str(getattr(provider, "name", "") or "").strip().lower()
    if provider_key == _DIRECT_PROVIDER_KEY and not is_truthy_value(
        _read_browser_cfg().get("use_gateway"), default=False
    ):
        return None

    try:
        # Named sessions get their OWN provider browser, keyed by name so the
        # same name reuses one browser across calls and tasks, and different
        # names never collide. Unnamed calls keep the per-task key.
        cache_key = f"bu-named-{bu_name or _derive_bu_name(task_id, session_name)}"
        session_info = _get_session_info(cache_key)
    except Exception as e:
        return (
            f"Cloud browser provider {type(provider).__name__} failed to "
            f"provide a session: {e}. Fix the provider configuration or "
            "switch backends via `hermes tools` → Browser Automation."
        )
    cdp = str((session_info or {}).get("cdp_url") or "")
    if not cdp:
        return (
            f"Cloud browser provider {type(provider).__name__} returned no "
            "CDP endpoint, so Browser Use mode cannot drive it. Switch to "
            "a provider configuration that exposes CDP, then retry."
        )
    env["BU_CDP_URL" if cdp.startswith(("http://", "https://")) else "BU_CDP_WS"] = cdp
    return None


def _stop_harness_daemon(
    bu_name: str,
    env: Optional[dict] = None,
    cmd: Optional[List[str]] = None,
    timeout_s: float = 15.0,
) -> bool:
    """Stop exactly one Browser Harness daemon through its managed CLI.

    ``browser-use --reload`` delegates to Browser Harness' identity-checked
    IPC shutdown.  It scopes the operation by ``BU_NAME`` and never sends a
    signal to Toolbox Chrome or its browser context.  In particular, do not
    replace this with ``pkill``, a raw pid-file read, or CDP ``Browser.close``:
    those can terminate a sibling conversation or the Toolbox-owned browser.
    """
    stop_name = str((env or {}).get("BU_NAME") or bu_name or "")
    if not stop_name or not _SESSION_RE.match(stop_name):
        return False
    command = list(cmd or _find_cli() or [])
    if not command:
        return False
    stop_env = dict(env or _base_subprocess_env())
    stop_env["BU_NAME"] = stop_name
    stop_extra: dict = {}
    if os.name == "nt":
        try:
            from hermes_cli._subprocess_compat import windows_hide_flags

            stop_extra["creationflags"] = windows_hide_flags()
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            stop_extra["startupinfo"] = startup
        except Exception as exc:
            logger.debug("Windows cleanup hide-flags unavailable: %s", exc)
    try:
        result = subprocess.run(
            [command[0], "--reload"],
            input="",
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=stop_env,
            **stop_extra,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Browser Harness cleanup failed for %s: %s", bu_name, exc)
        return False


def _harness_inactivity_timeout() -> int:
    """Use the existing browser inactivity policy, with a safe floor."""
    try:
        from tools.browser_tool import _get_session_inactivity_timeout

        return max(30, int(_get_session_inactivity_timeout()))
    except Exception:
        return 120


def _cleanup_inactive_harnesses() -> None:
    now = time.time()
    inactivity_timeout = _harness_inactivity_timeout()
    with _HARNESS_LOCK:
        stale = [
            (name, info, float(info.get("last_activity", now)))
            for name, info in _ACTIVE_HARNESSES.items()
            # A lease is held for the whole browser_exec subprocess.  A long
            # extraction may legitimately exceed the inactivity TTL; never
            # reload its daemon underneath it.
            if not int(info.get("in_flight", 0) or 0)
            and now - float(info.get("last_activity", now)) > inactivity_timeout
        ]
    for name, info, observed_activity in stale:
        # Re-check identity, lease, and activity while holding the same lock
        # used by browser_exec registration/release.  Holding it through the
        # exact-name --reload prevents a new call from becoming active after
        # selection but before the stop.  The stop is scoped by BU_NAME and
        # therefore cannot touch Toolbox Chrome or another daemon.
        with _HARNESS_LOCK:
            current = _ACTIVE_HARNESSES.get(name)
            if (
                current is not info
                or int(current.get("in_flight", 0) or 0)
                or float(current.get("last_activity", now)) != observed_activity
            ):
                continue
            logger.info("Cleaning inactive Browser Harness daemon %s", name)
            _stop_harness_daemon(name, current.get("env"), current.get("cmd"))
            # Do not remove a replacement entry if a future refactor ever
            # releases this lock around the subprocess.  The identity and
            # activity check also makes cleanup idempotent.
            if (
                _ACTIVE_HARNESSES.get(name) is current
                and not int(current.get("in_flight", 0) or 0)
                and float(current.get("last_activity", now)) == observed_activity
            ):
                _ACTIVE_HARNESSES.pop(name, None)


def _harness_cleanup_worker() -> None:
    while not _HARNESS_CLEANUP_STOP.wait(30.0):
        try:
            _cleanup_inactive_harnesses()
        except Exception as exc:  # pragma: no cover - defensive thread guard
            logger.debug("Browser Harness inactivity cleanup failed: %s", exc)


def _touch_harness(bu_name: str, info: Optional[dict] = None) -> None:
    """Record activity and lazily start the bounded inactivity reaper."""
    global _HARNESS_CLEANUP_THREAD
    with _HARNESS_LOCK:
        if info is not None:
            info["last_activity"] = time.time()
        else:
            existing = _ACTIVE_HARNESSES.get(bu_name)
            if existing is not None:
                existing["last_activity"] = time.time()
        if (
            _HARNESS_CLEANUP_THREAD is None
            or not _HARNESS_CLEANUP_THREAD.is_alive()
            or _HARNESS_CLEANUP_STOP.is_set()
        ):
            _HARNESS_CLEANUP_STOP.clear()
            _HARNESS_CLEANUP_THREAD = threading.Thread(
                target=_harness_cleanup_worker,
                name="browser-use-cleanup",
                daemon=True,
            )
            _HARNESS_CLEANUP_THREAD.start()


def _release_harness_lease(bu_name: str) -> bool:
    """Release one browser_exec lease and report whether it was the last.

    ``browser_exec`` calls this from a ``finally`` block, including timeout
    and launch-error paths.  The final activity touch keeps a successfully
    used daemon alive for the normal inactivity window, while the in-flight
    count prevents the reaper from stopping a daemon during a long call.
    """
    with _HARNESS_LOCK:
        info = _ACTIVE_HARNESSES.get(bu_name)
        if info is None:
            return True
        info["in_flight"] = max(0, int(info.get("in_flight", 0) or 0) - 1)
        info["last_activity"] = time.time()
        return info["in_flight"] == 0


def _stop_harness_if_idle(
    bu_name: str,
    entry: dict,
    env: dict,
    cmd: List[str],
) -> bool:
    """Reload and remove *entry* only while it is still the idle endpoint.

    This is used after a timeout.  A sibling call can acquire a lease between
    the timed-out subprocess's ``finally`` block and this helper, so identity
    and lease state are checked under the registry lock before the exact-name
    Browser Harness reload.  The lock stays held through the reload to make
    that check atomic with new registration.
    """
    with _HARNESS_LOCK:
        current = _ACTIVE_HARNESSES.get(bu_name)
        if current is not entry or int(current.get("in_flight", 0) or 0):
            return False
        stopped = _stop_harness_daemon(
            bu_name,
            current.get("env") or env,
            current.get("cmd") or cmd,
        )
        if _ACTIVE_HARNESSES.get(bu_name) is current and not int(
            current.get("in_flight", 0) or 0
        ):
            _ACTIVE_HARNESSES.pop(bu_name, None)
        return stopped


def _drop_harness_if_idle(bu_name: str, entry: dict) -> None:
    """Remove a failed launch's bookkeeping without stopping a sibling."""
    with _HARNESS_LOCK:
        current = _ACTIVE_HARNESSES.get(bu_name)
        if current is entry and not int(current.get("in_flight", 0) or 0):
            _ACTIVE_HARNESSES.pop(bu_name, None)


def cleanup_browser_use(task_id: Optional[str] = None) -> None:
    """Stop Browser Use daemons owned by *task_id*, or all when omitted."""
    with _HARNESS_LOCK:
        entries = list(_ACTIVE_HARNESSES.items())
    if task_id is None:
        selected = entries
    else:
        task = str(task_id)
        conversation = _canonical_conversation_id(task_id)
        selected = [
            (name, info)
            for name, info in entries
            if info.get("task_id") == task
            or info.get("conversation_id") == conversation
        ]
    for name, info in selected:
        _stop_harness_daemon(name, info.get("env"), info.get("cmd"))
        with _HARNESS_LOCK:
            _ACTIVE_HARNESSES.pop(name, None)


def cleanup_all_browser_use() -> None:
    """Stop every exact named Browser Harness daemon tracked by Hermes."""
    _HARNESS_CLEANUP_STOP.set()
    cleanup_browser_use()


atexit.register(cleanup_all_browser_use)


def _run_cli_killing_process_group(cmd, code, env, timeout, **popen_extra):
    """Bound timeout cleanup even when CLI descendants inherit output pipes.

    Adapted from upstream 60debff28d56ab126816cf009f63143af5936488.
    """
    if os.name == "nt":
        return subprocess.run(
            cmd, input=code, capture_output=True, text=True,
            env=env, timeout=timeout, **popen_extra,
        )
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env, start_new_session=True, **popen_extra,
    )
    try:
        stdout, stderr = proc.communicate(input=code, timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)  # windows-footgun: ok — Windows returned above
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            # An independently detached child may still own a pipe. Do not
            # let its EOF keep this tool invocation alive indefinitely.
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def browser_exec(
    code: str,
    session: str = "",
    timeout_s: int = _DEFAULT_TIMEOUT_S,
    task_id: Optional[str] = None,
):
    """Run Python code through the browser-use CLI, and return its output"""
    from agent.redact import redact_sensitive_text
    from tools.registry import tool_error, tool_result

    if not code or not code.strip():
        return tool_error(
            'No code provided. Pass Python that uses the pre-imported helpers, e.g. new_tab("https://example.com") then print(page_info()).'
        )

    blocked = _blocked_url_in_code(code)
    if blocked:
        return tool_error(blocked)

    # Paired runtimes must never execute model Python on the Hermes host,
    # including during mixed-version rollout when the endpoint is absent.
    if _omnio_browser_exec_url():
        return _browser_exec_remote(code, session=session, timeout_s=timeout_s, task_id=task_id)
    if bound_targeting() or _omnio_template_cdp_configured() or any(
        os.environ.get(key, "").strip()
        for key in ("OMNIO_TOOLBOX_URL", "OMNIO_TOOLBOX_BRAND", "OMNIO_BRAND_ID")
    ):
        return tool_error(
            "Omnio's paired Toolbox browser runner is unavailable. "
            "Reprovision this Omnio sandbox, then retry. "
            "Browser Python cannot run on the Hermes host."
        )

    cmd = _find_cli()
    if not cmd:
        return tool_error(
            "The Hermes-managed Browser Use CLI is not installed. Install the "
            f"pinned package `{BROWSER_USE_PACKAGE}` with `hermes tools`, then "
            "retry. A PATH or floating uvx installation is not used."
        )

    env = _base_subprocess_env()
    if session:
        if not _SESSION_RE.match(session):
            return tool_error(
                f"Invalid session name {session!r}: use 1-64 letters, digits, "
                "dashes, or underscores (e.g. 'r7k2')."
            )
    # Use a digest so names and state never collide across conversations.
    bu_name = _derive_bu_name(task_id, session)
    env["BU_NAME"] = bu_name
    # Route through the configured browser backend (Browserbase, Firecrawl,
    # Nous gateway, CDP override, local Chrome, …). Named sessions compose
    # with the backend: BU_NAME namespaces the harness daemon (its IPC
    # socket, log, and pid), and on provider backends the name additionally
    # keys its own cloud browser — so concurrent sessions stop clobbering
    # each other's daemon (#86894). Browser Use direct-API cloud configs
    # are the one exception: the CLI manages named cloud browsers natively,
    # and _resolve_backend_cdp skips provider resolution for them.
    backend_err = _resolve_backend_cdp(
        env, task_id, session_name=session, bu_name=bu_name
    )
    if backend_err:
        return tool_error(backend_err)

    workspace = _workspace_dir(task_id, session)
    if workspace:
        env["BH_AGENT_WORKSPACE"] = workspace

    # BU_AUTOSPAWN makes the CLI start a Browser Use cloud browser when no
    # local Chrome/CDP endpoint is reachable (their API key authenticates it)
    if (
        "BU_CDP_WS" not in env
        and "BU_CDP_URL" not in env
        and "BU_AUTOSPAWN" not in env
        and _browser_use_cloud_autospawn_enabled()
    ):
        env["BU_AUTOSPAWN"] = "1"

    try:
        timeout = max(_MIN_TIMEOUT_S, min(int(timeout_s), _MAX_TIMEOUT_S))
    except (TypeError, ValueError):
        timeout = _DEFAULT_TIMEOUT_S

    # Windows: hide the console the .cmd shim would flash (as browser_tool does)
    popen_extra: dict = {}
    if os.name == "nt":
        try:
            from hermes_cli._subprocess_compat import windows_hide_flags

            popen_extra["creationflags"] = windows_hide_flags()
            _si = subprocess.STARTUPINFO()
            _si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            popen_extra["startupinfo"] = _si
        except Exception as e:
            logger.debug("Windows hide-flags unavailable: %s", e)

    with _HARNESS_LOCK:
        entry = _ACTIVE_HARNESSES.get(bu_name)
        if entry is None:
            entry = {
                "task_id": str(task_id or ""),
                "conversation_id": _canonical_conversation_id(task_id),
                "cmd": list(cmd),
                "env": dict(env),
                "last_activity": time.time(),
                "in_flight": 0,
            }
            _ACTIVE_HARNESSES[bu_name] = entry
        else:
            # Same conversation/name may issue concurrent calls; keep one
            # daemon record while leasing it once per subprocess.
            entry.update({
                "task_id": str(task_id or ""),
                "conversation_id": _canonical_conversation_id(task_id),
                "cmd": list(cmd),
                "env": dict(env),
            })
        entry["in_flight"] = int(entry.get("in_flight", 0) or 0) + 1
        _touch_harness(bu_name, entry)

    started = time.time()
    proc = None
    timeout_error: Optional[subprocess.TimeoutExpired] = None
    launch_error: Optional[OSError] = None
    try:
        proc = _run_cli_killing_process_group(cmd, code, env, timeout, **popen_extra)
    except subprocess.TimeoutExpired as exc:
        timeout_error = exc
    except OSError as exc:
        launch_error = exc
    finally:
        # Always release the lease after subprocess completion.  The activity
        # touch here protects a successful long call from the reaper, while
        # the in-flight count prevents reload during that call.
        last_lease = _release_harness_lease(bu_name)

    if timeout_error is not None:
        stopped = (
            _stop_harness_if_idle(bu_name, entry, env, cmd) if last_lease else False
        )
        return tool_error(
            f"browser-use exec timed out after {timeout}s. The daemon may "
            f"have been stopped ({'yes' if stopped else 'no'}); retry with a larger timeout_s (max "
            f"{_MAX_TIMEOUT_S}), or split the work into several calls that "
            "append to workspace files — anything already written to the "
            "workspace is preserved."
        )
    if launch_error is not None:
        _drop_harness_if_idle(bu_name, entry)
        return tool_error(f"Failed to launch browser-use CLI: {launch_error}")

    if proc is None:
        _drop_harness_if_idle(bu_name, entry)
        return tool_error("browser-use CLI returned no process result")

    result = {
        "success": proc.returncode == 0,
        "exit_code": proc.returncode,
        "output": redact_sensitive_text(proc.stdout, force=True),
    }
    if workspace:
        result["workspace"] = workspace
    if session:
        result["session"] = session
    stderr = redact_sensitive_text((proc.stderr or "").strip(), force=True)
    if stderr:
        if len(stderr) > _STDERR_CAP_CHARS:
            stderr = stderr[:_STDERR_CAP_CHARS] + "\n… (stderr truncated)"
        result["stderr"] = stderr

    screenshot = _find_screenshot(proc.stdout, started)
    if screenshot:
        result["screenshot_path"] = screenshot
        native = _native_screenshot_result(result, screenshot)
        if native is not None:
            return native
    return tool_result(result)


# The tool description is intentionally static.  Reading a third-party skill
# file at runtime would make the model prompt version-dependent and would
# import uncontrolled text into every conversation.
_HEADER_BASE = (
    "Drive a real web browser via the Browser Use CLI. The `code` argument "
    "is piped verbatim to the `browser-use` CLI on stdin and executed as "
    "full Python (standard library available) with the CLI's pre-imported "
    "browser helpers; stdout comes back in the result. Start `code` with a "
    "one-line comment describing the step for the user in plain, "
    "non-technical language, max 60 chars (e.g. `# Searching Amazon for "
    "paper towels`) — the UI displays it as the step label.\n\n"
    "STATE: the browser session and the workspace persist across calls; "
    "Python variables do NOT (each call is a fresh interpreter). The "
    "workspace is a stable directory — path in $BH_AGENT_WORKSPACE and "
    "returned as `workspace` in every result. For multi-item tasks "
    "('collect all N products / every entry / the full table'), append each "
    "batch to a JSON/CSV file in the workspace as you go, then read it back "
    "to assemble the final answer; define reusable functions in "
    "agent_helpers.py there — the harness auto-imports it into every call. "
    "Do aggregation in code, not in your head: dedupe, count, sort, and "
    "format with Python inside the exec. Before giving a final answer on a "
    "multi-item task, verify the collected count against what was asked "
    "and go back for anything missing.\n\n"
    "Batch each sub-procedure (navigate, wait, extract, act) into one call "
    "— do not spend a call per action — but for long extractions prefer "
    "several medium calls that append to workspace files over one giant "
    "call, so progress survives timeouts. For an isolated concurrent "
    "browser session (parallel tasks that must not share tabs), pass "
    "session=<name> (never BU_NAME env syntax) and reuse the same name on "
    "every related call."
)

_HEADER_VISION = (
    " Screenshots are attached to your context automatically: when the exec "
    "output contains a capture_screenshot() path, the image arrives with "
    "this tool's result and you inspect it directly with your own vision — "
    "never send browser screenshots to a separate vision tool."
)

_HEADER_TEXT_ONLY = (
    " Your model cannot view images, so work text-first: page_info() for "
    "state, js() for reading/extracting DOM text, fill_input(selector, "
    "text) for inputs, and js(\"document.querySelector('…').click()\") for "
    "clicks — skip the screenshot-driven workflow described below."
)

_DESCRIPTION_HEADER = _HEADER_BASE  # back-compat alias for external imports

# NOTE: browser_exec is additionally gated at tool-definition time — sessions
# whose resolved toolsets do not include ``terminal`` never see it (see
# model_tools._compute_tool_definitions). The check_fn registered below only
# answers "is Browser Use mode configured"; surface policy lives with the
# session, not in the process-wide TTL-cached check_fn.


def _description_header() -> str:
    """Header tailored to whether the active model can see images natively"""
    try:
        from tools.vision_tools import _should_use_native_vision_fast_path

        if _should_use_native_vision_fast_path():
            return _HEADER_BASE + _HEADER_VISION
    except Exception:
        pass
    return _HEADER_BASE + _HEADER_TEXT_ONLY


_skill_text_cache: Optional[str] = None
_skill_text_fetched = False

# Pinned quick-reference for the CLI's pre-imported helpers. Replaces the
# live ``browser-use skill`` fetch: embedding whatever text the installed CLI
# version prints would ship uncontrolled third-party content into every
# session's system-side schema (version drift across machines, supply-chain
# exposure, and a byte-unstable prompt). A/B benchmarked Aug 2026 (108 runs,
# opus-4.8 + kimi-k3, 6 multi-step tasks x 3 reps): header-only schema went
# 36/36 vs 36/36 for the full skill dump at ~equal tokens (-60% vs the
# legacy browser_* toolset either way). The pinned digest below keeps the
# first-call reliability of the helper names without the 7.7KB dump.
_HELPERS_DIGEST = (
    "\n\nHELPERS (pre-imported): new_tab(url) opens/navigates (use for the "
    "FIRST navigation), goto_url(url) navigates the current tab, "
    "wait_for_load() after navigation, page_info() summarizes the current "
    "page state, js(expr) evaluates a JS expression and returns its value "
    "(js('document.title'); wrap function bodies as js('(() => {...})()') — "
    "a bare '() => {...}' returns the function itself, uncalled), "
    "fill_input(selector, text) types into inputs, click_at_xy(x, y) clicks "
    "viewport coordinates, capture_screenshot() saves and prints a "
    "screenshot path, cdp('Domain.method', **kwargs) is raw CDP — "
    "cdp('Accessibility.getFullAXTree')['nodes'] lists every element's "
    "role/name/backendDOMNodeId (filter in Python before printing; it is "
    "thousands of nodes), then cdp('DOM.getBoxModel', backendNodeId=n) gives "
    "click coordinates. ensure_real_tab() recovers from a stale/internal "
    "tab. Login walls: stop and ask the user; never guess credentials."
)


def _cli_skill_text() -> str:
    """Deprecated: always returns "" — the schema uses the pinned header.

    Kept so tests and any external callers keep importing a stable symbol;
    see _HELPERS_DIGEST for the rationale (benchmark-backed removal of the
    live ``browser-use skill`` fetch).
    """
    return _skill_text_cache or ""


def _dynamic_schema_overrides() -> dict:
    return {"description": _description_header() + _HELPERS_DIGEST}


BROWSER_EXEC_SCHEMA = {
    "name": "browser_exec",
    # Static fallback, used only when the managed CLI is unavailable.
    "description": (
        _HEADER_BASE
        + _HELPERS_DIGEST
        + "\n\n(The browser-use CLI is not installed yet. Install it with "
        f"`uv tool install {BROWSER_USE_PACKAGE}`.)"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to execute using the pre-imported browser helpers. Use print(...) for any data you need back.",
            },
            "session": {
                "type": "string",
                "description": "Optional human-readable session label. Hermes hashes the canonical conversation id plus this label into the Browser Harness identity and private state paths, so the same label in two conversations stays isolated. Reuse the same label across calls in one conversation.",
            },
            "timeout_s": {
                "type": "integer",
                "description": f"Max seconds to wait for the code to finish (default {_DEFAULT_TIMEOUT_S}, max {_MAX_TIMEOUT_S}).",
                "default": _DEFAULT_TIMEOUT_S,
            },
        },
        "required": ["code"],
    },
}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
from tools.registry import registry

registry.register(
    name="browser_exec",
    toolset="browser-use",
    schema=BROWSER_EXEC_SCHEMA,
    handler=lambda args, **kw: browser_exec(
        code=args.get("code", ""),
        session=args.get("session", "") or "",
        timeout_s=args.get("timeout_s", _DEFAULT_TIMEOUT_S),
        task_id=kw.get("task_id"),
    ),
    check_fn=is_browser_use_cli_mode,
    dynamic_schema_overrides=_dynamic_schema_overrides,
    emoji="🌐",
)
