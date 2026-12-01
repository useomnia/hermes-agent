"""Wire validation and result handling for Omnia approval pauses."""

import json

from tools.tool_pause import (
    DELIVERED_STEER_IDS_METADATA, PAUSED_BATCH_METADATA, RESUME_STEERS_METADATA, SEALED_BATCH_METADATA,
    tool_batch_tail,
)

APPROVAL_OUTPUT_METADATA = "_omnio_approval_output"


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
    metadata = _pause_display_metadata(anchor)
    if DELIVERED_STEER_IDS_METADATA in metadata:
        delivered = metadata[DELIVERED_STEER_IDS_METADATA]
        if not isinstance(delivered, list) or not all(_identifier(steer_id) for steer_id in delivered):
            raise ValueError("Invalid delivered steer IDs in checkpoint")
    if RESUME_STEERS_METADATA in metadata:
        steers = metadata[RESUME_STEERS_METADATA]
        if not isinstance(steers, dict):
            raise ValueError("Invalid pending steers in checkpoint")
        for steer_id, text in steers.items():
            parse_approval_resume_steer({"id": steer_id, "text": text})
    if len(messages) != 1 + len(results) or any(
        not _identifier(row.get("tool_call_id")) or not isinstance(row.get("content"), (str, list))
        or {RESUME_STEERS_METADATA, DELIVERED_STEER_IDS_METADATA}.intersection(_pause_display_metadata(row))
        for row in results
    ):
        raise ValueError("Invalid result rows in checkpoint")
    dispositions = [*pending, *deferred, *(row["tool_call_id"] for row in results)]
    if len(dispositions) != len(call_ids) or len(set(dispositions)) != len(call_ids) or set(dispositions) != set(call_ids):
        raise ValueError("Checkpoint must account for each tool call exactly once")
    return {"turn_id": turn_id, "approvals": pending, "deferred": deferred, "messages": messages}


def _pause_display_metadata(row):
    metadata = row.get("display_metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return {}
    return metadata if isinstance(metadata, dict) else {}


def contains_pause_metadata(messages, *, allow_pending_steers=False):
    keys = {PAUSED_BATCH_METADATA, SEALED_BATCH_METADATA}
    if not allow_pending_steers:
        keys.add(RESUME_STEERS_METADATA)
    return any(keys.intersection(_pause_display_metadata(row)) for row in messages)


def transform_approval_output(db, session_id, predecessor_turn_id, resume):
    """Apply plugins outside the SQLite write lock to a verified open call."""
    from hermes_cli.plugins import has_hook

    if not has_hook("transform_tool_result"):
        return None
    from hermes_state import PausedApprovalConflict

    try:
        checkpoint = db.get_approval_pause_checkpoint(session_id)
    except PausedApprovalConflict:
        # The append transaction reports this as an exact-batch conflict.
        return None
    if checkpoint is None or checkpoint["turn_id"] != predecessor_turn_id:
        return None
    if not any(
        item["call_id"] == resume["call_id"] and item["approval_id"] == resume["approval_id"]
        for item in checkpoint["approvals"]
    ):
        return None
    call = next(
        item for item in checkpoint["messages"][0]["tool_calls"] if item["id"] == resume["call_id"]
    )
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


def transform_seeded_approval_outputs(messages):
    """Apply the approval result pipeline to raw outputs from Omnia's projection."""
    from hermes_cli.plugins import has_hook

    transform = has_hook("transform_tool_result")
    calls = {}
    prepared = []
    for message in messages:
        for call in message.get("tool_calls") or ():
            if isinstance(call, dict) and isinstance(call.get("function"), dict):
                call_id = call.get("id")
                if isinstance(call_id, str):
                    calls[call_id] = call["function"]
        metadata = _pause_display_metadata(message)
        if message.get("role") == "tool" and metadata.get(APPROVAL_OUTPUT_METADATA) is True:
            call_id = message.get("tool_call_id")
            function = calls.get(call_id) if isinstance(call_id, str) else None
            output = message.get("content")
            if not isinstance(output, str) or not function or not _identifier(function.get("name")):
                raise ValueError("Seeded approval output must match an assistant tool call")
            if transform:
                transformed = _transform_saved_output(function, output, call_id)
                if transformed is not None:
                    output = transformed
            metadata = {key: value for key, value in metadata.items() if key != APPROVAL_OUTPUT_METADATA}
            message = {
                **message,
                "content": canonical_approval_output(output, function["name"], call_id),
                "display_metadata": metadata,
            }
        prepared.append(message)
    return prepared


def canonical_approval_output(output, tool_name, call_id):
    from agent.redact import redact_sensitive_text
    from tools.tool_result_storage import maybe_persist_tool_result

    return maybe_persist_tool_result(redact_sensitive_text(output), tool_name, call_id)
