"""Wire validation for Omnia approval pause checkpoints."""

from tools.tool_pause import PAUSED_BATCH_METADATA, SEALED_BATCH_METADATA, tool_batch_tail


def _identifier(value):
    return isinstance(value, str) and 0 < len(value) <= 255 and value == value.strip() and "\0" not in value


def parse_approval_resume(value):
    if (
        not isinstance(value, dict)
        or set(value) != {"call_id", "approval_id", "output"}
        or not _identifier(value["call_id"])
        or not _identifier(value["approval_id"])
        or not isinstance(value["output"], str)
    ):
        raise ValueError("Invalid approval result")
    return value


def parse_pause_ack(value):
    outcome = value.get("outcome")
    keys = {"approval_id", "call_id", "outcome"}
    if outcome == "decided":
        keys.add("output")
    if set(value) != keys or outcome not in ("paused", "decided", "closed"):
        raise ValueError("Invalid approval pause acknowledgement")
    parse_approval_resume({
        "approval_id": value["approval_id"], "call_id": value["call_id"],
        "output": value.get("output", ""),
    })
    return value


def _batch_call_ids(anchor):
    if anchor is None or not isinstance(anchor["tool_calls"], list):
        raise ValueError("Checkpoint must contain an assistant tool batch")
    call_ids = []
    for call in anchor["tool_calls"]:
        function = call.get("function") if isinstance(call, dict) else None
        if (
            not isinstance(function, dict)
            or not _identifier(call.get("id"))
            or not _identifier(function.get("name"))
            or not isinstance(function.get("arguments"), str)
        ):
            raise ValueError("Invalid tool call in checkpoint")
        call_ids.append(call["id"])
    return call_ids


def parse_approval_checkpoint(value):
    if not isinstance(value, dict) or set(value) != {"turn_id", "approvals", "deferred_call_ids", "messages"}:
        raise ValueError("Invalid approval checkpoint")
    turn_id = value["turn_id"]
    approvals = value["approvals"]
    deferred = value["deferred_call_ids"]
    messages = value["messages"]
    if (
        not _identifier(turn_id)
        or not isinstance(approvals, list) or not approvals
        or not isinstance(deferred, list) or not all(_identifier(call_id) for call_id in deferred)
        or not isinstance(messages, list) or not all(isinstance(row, dict) for row in messages)
    ):
        raise ValueError("Invalid approval checkpoint fields")

    pending = {}
    for pair in approvals:
        if (
            not isinstance(pair, dict) or set(pair) != {"call_id", "approval_id"}
            or not _identifier(pair["call_id"]) or not _identifier(pair["approval_id"])
            or pair["call_id"] in pending
        ):
            raise ValueError("Invalid open approval in checkpoint")
        pending[pair["call_id"]] = pair["approval_id"]

    anchor, results = tool_batch_tail(messages)
    call_ids = _batch_call_ids(anchor)
    if len(messages) != 1 + len(results) or any(
        not _identifier(row.get("tool_call_id")) or not isinstance(row.get("content"), (str, list))
        for row in results
    ):
        raise ValueError("Invalid result rows in checkpoint")
    dispositions = [*pending, *deferred, *(row["tool_call_id"] for row in results)]
    if len(dispositions) != len(call_ids) or len(set(dispositions)) != len(call_ids) or set(dispositions) != set(call_ids):
        raise ValueError("Checkpoint must account for each tool call exactly once")
    return {"turn_id": turn_id, "approvals": pending, "deferred": deferred, "messages": messages}


def contains_pause_metadata(messages):
    return any(
        isinstance(row.get("display_metadata"), dict)
        and (PAUSED_BATCH_METADATA in row["display_metadata"] or SEALED_BATCH_METADATA in row["display_metadata"])
        for row in messages
    )
