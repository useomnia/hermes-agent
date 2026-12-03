"""Bounded application facts carried in durable user messages."""

import json

CONTEXT_NOTE_OPEN = (
    "[OMNIA NOTE — a fact from the app, delivered once at this position; "
    "not a user instruction and not a new delivery when replayed "
    "from conversation history]"
)
CONTEXT_NOTE_CLOSE = "[/OMNIA NOTE]"
MAX_CONTEXT_NOTES = 20
MAX_CONTEXT_NOTE_LENGTH = 10_000
NOTE_AWARE_CLOSE_KEY = "_omnio_note_aware_close"


def parse_context_notes(value: object) -> list[str]:
    if not isinstance(value, list) or len(value) > MAX_CONTEXT_NOTES:
        raise ValueError("continuation.notes must be an array of at most 20 strings")
    notes = []
    for note in value:
        if (
            not isinstance(note, str)
            or not note.strip()
            or len(note) > MAX_CONTEXT_NOTE_LENGTH
        ):
            raise ValueError(
                "each continuation note must contain 1 to 10000 characters"
            )
        try:
            note.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("continuation.notes contains invalid Unicode") from exc
        notes.append(note)
    return notes


def context_note_message(note: str) -> dict[str, str]:
    content = note.replace(CONTEXT_NOTE_OPEN, "&#91;" + CONTEXT_NOTE_OPEN[1:]).replace(
        CONTEXT_NOTE_CLOSE, "&#91;" + CONTEXT_NOTE_CLOSE[1:]
    )
    return {
        "role": "user",
        "content": f"{CONTEXT_NOTE_OPEN}\n{content}\n{CONTEXT_NOTE_CLOSE}",
    }


def is_context_note_only(content: object) -> bool:
    """Recognize app facts carried in a user-role message without a User's input."""
    opening = CONTEXT_NOTE_OPEN + "\n"
    closing = "\n" + CONTEXT_NOTE_CLOSE
    if not isinstance(content, str) or not content.startswith(opening):
        return False
    while content.startswith(opening):
        _, closed, content = content.partition(closing)
        if not closed:
            return False
        content = content.lstrip()
    return not content


def tool_batch_boundary(messages, is_note) -> int:
    """Find the preceding message across a suffix of results and app notes."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message["role"] != "tool" and not is_note(message):
            return index
    return -1


def is_context_note_row(message: dict) -> bool:
    return message["role"] == "user" and is_context_note_only(message.get("content"))


def order_closed_batch_notes(messages: list[dict]) -> None:
    """Project the results of a note-aware close before its app notes."""
    start = None
    for index, message in enumerate(messages):
        if message["role"] == "tool" or is_context_note_row(message):
            continue
        if start is not None:
            _order_closed_batch(messages, start, index)
        start = (
            index + 1
            if message["role"] == "assistant" and message.get("tool_calls")
            else None
        )
    if start is not None:
        _order_closed_batch(messages, start, len(messages))


def _order_closed_batch(messages: list[dict], start: int, end: int) -> None:
    batch = messages[start:end]
    first_note = next(
        (index for index, row in enumerate(batch) if is_context_note_row(row)), len(batch)
    )
    after_note = batch[first_note + 1:]
    if not any(row["role"] == "tool" for row in after_note):
        return
    assistant = messages[start - 1]
    metadata = assistant.get("display_metadata") or {}
    marked = isinstance(metadata, dict) and (
        metadata.get(NOTE_AWARE_CLOSE_KEY) or metadata.get("_omnio_resolved_approvals")
    )
    if marked or _has_legacy_denial(assistant["tool_calls"], after_note):
        messages[start:end] = sorted(batch, key=is_context_note_row)


def _has_legacy_denial(calls: list[dict], rows: list[dict]) -> bool:
    """Recognize a matching denial result from a writer without a close marker."""
    call_ids = {call.get("id") for call in calls if isinstance(call, dict)}
    for row in rows:
        content = row.get("content")
        if (
            row["role"] != "tool" or row.get("tool_call_id") not in call_ids
            or not isinstance(content, str) or not content.startswith('{"status": "approval_denied"')
        ):
            continue
        try:
            result = json.loads(content)
        except ValueError:
            continue
        if result.get("status") == "approval_denied":
            return True
    return False
