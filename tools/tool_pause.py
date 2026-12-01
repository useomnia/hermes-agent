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
    generation: int
    resumed: bool = False


approval_pause_run: ContextVar[ApprovalPauseRun | None] = ContextVar(
    "approval_pause_run", default=None,
)

PAUSED_BATCH_METADATA = "_omnio_paused_batch"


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


@contextmanager
def bind_approval_pause_run(run):
    token = approval_pause_run.set(run)
    try:
        yield
    finally:
        approval_pause_run.reset(token)


def paused_batch_checkpoint(messages):
    anchor, _ = tool_batch_tail(messages)
    return ((anchor or {}).get("display_metadata") or {}).get(PAUSED_BATCH_METADATA)


def approval_execution_key(turn_id, generation):
    return turn_id if generation is None else f"\0approval-pause:{generation}:{turn_id}"
