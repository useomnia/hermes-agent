"""Wire validation and result handling for Omnia approval pauses."""

import json

from tools.tool_pause import (
    PAUSED_BATCH_METADATA, RESUME_STEERS_METADATA, SEALED_BATCH_METADATA,
    tool_batch_tail,
)

OPEN_APPROVAL_METADATA = "_omnio_approval_pause"


def _identifier(value):
    return isinstance(value, str) and 0 < len(value) <= 255 and value == value.strip() and "\0" not in value


def parse_approval_resume(value, *, allow_dispatch=False):
    if not isinstance(value, dict) or not all(_identifier(value.get(key)) for key in ("call_id", "approval_id")):
        raise ValueError("Invalid approval identity")
    fields = set(value)
    if allow_dispatch and fields == {"call_id", "approval_id", "decision"} and value["decision"] == "allow":
        return value
    if fields == {"call_id", "approval_id", "output"} and isinstance(value["output"], str):
        return value
    raise ValueError("Invalid approval disposition")


def parse_approval_resume_steer(value):
    if (
        not isinstance(value, dict) or set(value) != {"id", "text"}
        or not _identifier(value["id"])
        or not isinstance(value["text"], str) or not value["text"].strip()
        or len(value["text"]) > 32_000
    ):
        raise ValueError("Invalid accepted approval steer")
    return value


def parse_pause_ack(value):
    outcome = value.get("outcome")
    keys = {"approval_id", "call_id", "outcome"}
    disposition = {key: item for key, item in value.items() if key != "outcome"}
    if outcome == "decided":
        parse_approval_resume(disposition, allow_dispatch=True)
    elif outcome not in ("paused", "closed") or set(value) != keys:
        raise ValueError("Invalid approval pause acknowledgement")
    else:
        parse_approval_resume({**disposition, "output": ""})
    return value


def parse_deferred_call_ids(value):
    if (
        not isinstance(value, list) or not all(_identifier(call_id) for call_id in value)
        or len(value) != len(set(value))
    ):
        raise ValueError("Invalid deferred call IDs")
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


def parse_open_approval(messages):
    """Extract the private pause marker from the exact reconstructed tail."""
    marked = [row for row in messages if OPEN_APPROVAL_METADATA in _pause_display_metadata(row)]
    if not marked:
        return None
    anchor, results = tool_batch_tail(messages)
    if len(marked) != 1 or marked[0] is not anchor:
        raise ValueError("Open approval marker must be on the assistant batch at the tail")
    display = _pause_display_metadata(anchor)
    value = display[OPEN_APPROVAL_METADATA]
    if not isinstance(value, dict) or set(value) != {"turn_id", "approvals", "deferred_call_ids"}:
        raise ValueError("Invalid open approval identity")
    approvals = value["approvals"]
    if not _identifier(value["turn_id"]) or not isinstance(approvals, list) or len(approvals) != 1:
        raise ValueError("Invalid open approval identity")
    approval, = approvals
    if (
        not isinstance(approval, dict) or set(approval) != {"approval_id", "call_id"}
        or not all(_identifier(approval[key]) for key in approval)
    ):
        raise ValueError("Invalid open approval identity")
    deferred = parse_deferred_call_ids(value["deferred_call_ids"])
    call_ids = _batch_call_ids(anchor)
    answered = [row.get("tool_call_id") for row in results]
    if any(not _identifier(call_id) for call_id in answered):
        raise ValueError("Invalid sibling call ID")
    accounted = [approval["call_id"], *deferred, *answered]
    if (
        len(accounted) != len(call_ids) or len(set(accounted)) != len(call_ids)
        or set(accounted) != set(call_ids)
        or deferred != [call_id for call_id in call_ids if call_id in deferred]
    ):
        raise ValueError("Seed must preserve the open and deferred calls at the tail")
    for call in anchor["tool_calls"]:
        if call["id"] in answered:
            continue
        if not isinstance(json.loads(call["function"]["arguments"]), dict):
            raise ValueError("Open calls require exact arguments")
    anchor["display_metadata"] = {key: item for key, item in display.items() if key != OPEN_APPROVAL_METADATA}
    return {"turn_id": value["turn_id"], **approval, "deferred_call_ids": deferred}


def _pause_display_metadata(row):
    metadata = row.get("display_metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return {}
    return metadata if isinstance(metadata, dict) else {}


def contains_pause_metadata(messages):
    keys = {PAUSED_BATCH_METADATA, SEALED_BATCH_METADATA, RESUME_STEERS_METADATA}
    return any(keys.intersection(_pause_display_metadata(row)) for row in messages)


def transform_approval_output(db, session_id, predecessor_turn_id, resume):
    """Apply plugins outside the SQLite write lock to a verified open call."""
    from hermes_cli.plugins import has_hook

    if "output" not in resume or not has_hook("transform_tool_result"):
        return None
    from hermes_state import PausedApprovalConflict

    try:
        call = db.get_approval_pause_call(session_id, predecessor_turn_id, resume)
    except PausedApprovalConflict:
        # The append transaction reports this as an exact-batch conflict.
        return None
    if call is None:
        return None
    return _transform_saved_output(call["function"], resume["output"], resume["call_id"])


def _transform_saved_output(function, output, call_id):
    """Keep the hook inputs stable when the same call moves to a new run."""
    from model_tools import transform_tool_result

    try:
        args = json.loads(function["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return None
    return transform_tool_result(
        function["name"], args, output, tool_call_id=call_id,
    )


def canonical_approval_output(output, tool_name, call_id):
    from agent.redact import redact_sensitive_text
    from tools.tool_result_storage import maybe_persist_tool_result

    return maybe_persist_tool_result(redact_sensitive_text(output), tool_name, call_id)
