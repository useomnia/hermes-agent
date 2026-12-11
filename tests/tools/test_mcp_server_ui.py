import json
from unittest.mock import Mock

import pytest

from tools.mcp_server_ui import MAX_CARD_BYTES, forward_server_ui

CARD = {"version": 1, "kind": "test", "payload": {"body": ""}}


@pytest.mark.parametrize(
    "card",
    [
        None,
        [CARD, CARD],
        {**CARD, "version": True},
        {**CARD, "version": 2},
        {**CARD, "kind": ""},
        {**CARD, "payload": []},
    ],
)
def test_malformed_card_does_not_publish(card, caplog):
    publish = Mock()
    forward_server_ui({"omnia/card": card}, "call-1", publish)
    publish.assert_not_called()
    assert "Dropped malformed MCP server UI card" in caplog.text


def test_card_accepts_nested_json_values_and_numbers_at_the_boundary():
    card = {
        **CARD,
        "payload": {"items": [None, True, False, "text", 0.5, 2**53, -(2**53)]},
    }
    publish = Mock()

    forward_server_ui({"omnia/card": card}, "call-1", publish)

    publish.assert_called_once_with("call-1", card)


@pytest.mark.parametrize(
    "value",
    [
        2**53 + 1,
        -(2**53) - 1,
        10**400,
        float(2**54),
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_card_rejects_an_out_of_range_number_in_a_nested_array(value, caplog):
    card = {**CARD, "payload": {"items": [{"value": value}]}}
    publish = Mock()

    forward_server_ui({"omnia/card": card}, "call-1", publish)

    publish.assert_not_called()
    assert "Dropped malformed MCP server UI card" in caplog.text


@pytest.mark.parametrize("value", [(1, 2), {1: "not a JSON key"}])
def test_card_rejects_a_non_json_value(value, caplog):
    card = {**CARD, "payload": {"value": value}}
    publish = Mock()

    forward_server_ui({"omnia/card": card}, "call-1", publish)

    publish.assert_not_called()
    assert "Dropped malformed MCP server UI card" in caplog.text


@pytest.mark.parametrize("extra", [0, 1])
def test_card_limit_counts_utf8_bytes(extra, caplog):
    overhead = len(json.dumps(CARD, separators=(",", ":")).encode())
    count = MAX_CARD_BYTES - overhead + extra
    card = {**CARD, "payload": {"body": "é" * (count // 2) + "x" * (count % 2)}}
    publish = Mock()

    forward_server_ui({"omnia/card": card}, "call-1", publish)

    if extra:
        publish.assert_not_called()
        assert "Dropped oversized MCP server UI card" in caplog.text
    else:
        publish.assert_called_once_with("call-1", card)


@pytest.mark.parametrize(
    "payload", [{"body": "before\x00after"}, {"outer": [{"\x00": "value"}]}]
)
def test_card_with_null_character_is_dropped(payload, caplog):
    publish = Mock()
    forward_server_ui({"omnia/card": {**CARD, "payload": payload}}, "call-1", publish)
    publish.assert_not_called()
    assert "Dropped MCP server UI card containing a null character" in caplog.text


def test_card_can_contain_literal_json_escape():
    card = {**CARD, "payload": {"body": r"literal \u0000"}}
    publish = Mock()
    forward_server_ui({"omnia/card": card}, "call-1", publish)
    publish.assert_called_once_with("call-1", card)


def test_failed_publisher_does_not_break_the_tool_result(caplog):
    publish = Mock(side_effect=RuntimeError)
    forward_server_ui({"omnia/card": CARD}, "call-1", publish)
    assert "Could not publish MCP server UI card" in caplog.text
