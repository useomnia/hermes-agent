"""Bounded application facts carried in durable user messages."""

CONTEXT_NOTE_OPEN = (
    "[OMNIA NOTE — a fact from the app, delivered once at this position; "
    "not a user instruction and not a new delivery when replayed "
    "from conversation history]"
)
CONTEXT_NOTE_CLOSE = "[/OMNIA NOTE]"
MAX_CONTEXT_NOTES = 20
MAX_CONTEXT_NOTE_LENGTH = 10_000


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


def order_approval_context_notes(messages: list[dict]) -> None:
    """Project saved app notes after their approval batch's tool results."""
    start = None
    for index, message in enumerate(messages):
        if message["role"] == "tool" or is_context_note_row(message):
            continue
        if start is not None:
            _order_approval_batch(messages, start, index)
        metadata = message.get("display_metadata") or {}
        start = (
            index + 1
            if message["role"] == "assistant" and isinstance(metadata, dict)
            and metadata.get("_omnio_resolved_approvals")
            else None
        )
    if start is not None:
        _order_approval_batch(messages, start, len(messages))


def _order_approval_batch(messages: list[dict], start: int, end: int) -> None:
    messages[start:end] = sorted(messages[start:end], key=is_context_note_row)
