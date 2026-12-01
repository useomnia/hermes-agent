"""Approval pauses are control flow, never model-visible tool results."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolApprovalPause:
    approval_id: str
    call_id: str


@dataclass(frozen=True)
class ApprovalPauseRun:
    turn_id: str
    predecessor_turn_id: str | None = None

    @property
    def resumed(self) -> bool:
        return self.predecessor_turn_id is not None


approval_pause_run: ContextVar[ApprovalPauseRun | None] = ContextVar(
    "approval_pause_run", default=None,
)

batch_known_approvals: ContextVar[dict[str, ToolApprovalPause] | None] = ContextVar(
    "batch_known_approvals", default=None,
)


@contextmanager
def track_batch_known_approvals(known):
    token = batch_known_approvals.set(known)
    try:
        yield
    finally:
        batch_known_approvals.reset(token)


PAUSED_BATCH_METADATA = "_omnio_paused_batch"
SEALED_BATCH_METADATA = "_omnio_sealed_approval_batch"
RESUME_STEERS_METADATA = "_omnio_approval_resume_steers"
DELIVERED_STEER_ID_METADATA = "_omnio_approval_resume_steer_id"
DELIVERED_STEER_IDS_METADATA = "_omnio_delivered_steer_ids"


def delivered_steer_ids(metadata):
    if not isinstance(metadata, dict):
        return set()
    recorded = metadata.get(DELIVERED_STEER_IDS_METADATA)
    ids = {value for value in recorded if isinstance(value, str)} if isinstance(recorded, list) else set()
    single_id = metadata.get(DELIVERED_STEER_ID_METADATA)
    if isinstance(single_id, str):
        ids.add(single_id)
    return ids


def tool_batch_tail(messages):
    """Return the last assistant call batch and its contiguous tool results."""
    index = len(messages) - 1
    while index >= 0 and isinstance(messages[index], dict) and messages[index].get("role") == "tool":
        index -= 1
    if index < 0:
        return None, []
    anchor = messages[index]
    if not isinstance(anchor, dict) or anchor.get("role") != "assistant" or not anchor.get("tool_calls"):
        return None, []
    return anchor, messages[index + 1:]


def without_checkpoint_tool_pairs(messages, checkpoint_messages):
    """Keep the authoritative checkpoint's calls and discard projected duplicates."""
    protected = {call["id"] for call in checkpoint_messages[0]["tool_calls"]}
    prefix = []
    for row in messages:
        result_id = row.get("tool_call_id")
        if row.get("role") == "tool" and isinstance(result_id, str) and result_id in protected:
            continue
        calls = row.get("tool_calls")
        if row.get("role") == "assistant" and isinstance(calls, list):
            kept = [
                call for call in calls
                if not isinstance(call, dict) or not isinstance(call.get("id"), str) or call["id"] not in protected
            ]
            if len(kept) != len(calls):
                if not kept:
                    continue
                row = {**row, "tool_calls": kept}
        prefix.append(row)
    return prefix


@contextmanager
def bind_approval_pause_run(run):
    token = approval_pause_run.set(run)
    try:
        yield
    finally:
        approval_pause_run.reset(token)


def paused_batch_checkpoint(messages):
    anchor, _ = tool_batch_tail(messages)
    metadata = (anchor or {}).get("display_metadata")
    return metadata.get(PAUSED_BATCH_METADATA) if isinstance(metadata, dict) else None
