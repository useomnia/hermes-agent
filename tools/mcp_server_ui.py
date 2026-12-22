"""Opt-in MCP tool result cards for a client with a Turn event stream."""

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)

CARD_META_KEY = "omnia/card"
CARD_VERSION = 1
MAX_CARD_BYTES = 32 * 1024
MAX_CARD_NUMBER = 2**53

_publish_card: ContextVar[Callable[[str, dict[str, Any]], None] | None] = ContextVar(
    "mcp_server_ui_publish_card", default=None
)


@contextmanager
def server_ui_scope(publish: Callable[[str, dict[str, Any]], None]) -> Iterator[None]:
    token = _publish_card.set(publish)
    try:
        yield
    finally:
        _publish_card.reset(token)


def server_ui_publisher(config: dict) -> Callable[[str, dict[str, Any]], None] | None:
    from tools.interrupt import current_execution_scope

    if config.get("server_ui") is True and current_execution_scope() is None:
        return _publish_card.get()
    return None


def _is_supported_json(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool)):
        return True
    if isinstance(value, (int, float)):
        return -MAX_CARD_NUMBER <= value <= MAX_CARD_NUMBER
    if isinstance(value, list):
        return all(_is_supported_json(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_supported_json(item)
            for key, item in value.items()
        )
    return False


def forward_server_ui(
    meta: object, call_id: str, publish: Callable, *, key: str = CARD_META_KEY,
) -> None:
    if meta is None or (isinstance(meta, dict) and key not in meta):
        return
    card = meta.get(key) if isinstance(meta, dict) else None
    if (
        not isinstance(card, dict)
        or set(card) != {"version", "kind", "payload"}
        or type(card["version"]) is not int
        or card["version"] != CARD_VERSION
        or not isinstance(card["kind"], str)
        or not card["kind"].strip()
        or not isinstance(card["payload"], dict)
    ):
        logger.warning("Dropped malformed MCP server UI card")
        return
    try:
        if not _is_supported_json(card):
            logger.warning("Dropped malformed MCP server UI card")
            return
        encoded = json.dumps(
            card, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        logger.warning("Dropped malformed MCP server UI card")
        return
    # Remove escaped backslash pairs so literal text such as "\u0000"
    # cannot be mistaken for the JSON escape PostgreSQL rejects.
    if b"\\u0000" in encoded.replace(b"\\\\", b""):
        logger.warning("Dropped MCP server UI card containing a null character")
        return
    if len(encoded) > MAX_CARD_BYTES:
        logger.warning("Dropped oversized MCP server UI card")
        return
    try:
        publish(call_id, card)
    except Exception:
        logger.warning("Could not publish MCP server UI card")
