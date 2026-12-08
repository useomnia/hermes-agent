"""A streaming worker that stale kills cannot unwind must not stall the turn forever.

The stale monitor kills a connection and resets its timer. When the worker is parked
somewhere the socket shutdown cannot reach (connect, TLS, DNS), the same attempt used
to be re-killed every stale window forever and only a user Stop ended the Turn. Now the
call abandons the worker after ``HERMES_STREAM_STALE_ABANDON_KILLS`` kills of the same
dispatched attempt (default 3) and raises a retryable ``TimeoutError``, the way the Stop
path already leaves a daemon worker behind.
"""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

_ABANDONED = "request abandoned"


def _anthropic_agent():
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key",
        base_url="https://example.com/v1",
        model="claude-opus-4-7",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.api_mode = "anthropic_messages"
    agent._anthropic_client = MagicMock()
    agent._anthropic_api_key = "test-anthropic-key"
    agent._create_request_anthropic_client = lambda *a, **k: agent._anthropic_client
    return agent


def _stream_of(events_factory):
    def _open(*_args, **_kwargs):
        cm, raw = MagicMock(), MagicMock()
        raw.response = None
        raw.__iter__ = MagicMock(return_value=events_factory())
        msg = MagicMock()
        msg.content = []
        msg.stop_reason = "end_turn"
        msg.usage = SimpleNamespace(input_tokens=10, output_tokens=5)
        raw.get_final_message = MagicMock(return_value=msg)
        cm.__enter__ = MagicMock(return_value=raw)
        cm.__exit__ = MagicMock(return_value=False)
        return cm

    return _open


def _call_in_thread(agent):
    outcome: dict = {}

    def _run():
        try:
            # No model in api_kwargs: no reasoning stale floor lifts the test timeout.
            outcome["value"] = agent._interruptible_streaming_api_call({})
        except BaseException as exc:  # recorded for the assertions
            outcome["error"] = exc

    caller = threading.Thread(target=_run, name="stale-abandon-caller", daemon=True)
    caller.start()
    return caller, outcome


def _log_count(caplog, needle):
    return sum(needle in r.getMessage() for r in caplog.records)


@pytest.fixture()
def wedged(monkeypatch):
    """An Anthropic stream whose worker blocks on an Event that neither the client abort
    nor the socket shutdown can set: a worker parked outside the socket read."""
    monkeypatch.setenv("HERMES_STREAM_STALE_TIMEOUT", "0.3")
    monkeypatch.setenv("HERMES_STREAM_STALE_GIVEUP", "5")
    agent = _anthropic_agent()
    agent._abort_request_anthropic_client = lambda client, reason=None: None
    release = threading.Event()

    def _events():
        release.wait(timeout=30.0)
        yield SimpleNamespace(type="message_stop")

    agent._anthropic_client.messages.stream.side_effect = _stream_of(_events)
    yield agent
    release.set()  # let the abandoned daemon worker finish


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_wedged_worker_is_abandoned_with_a_retryable_timeout(wedged, caplog):
    with caplog.at_level("WARNING"):
        caller, outcome = _call_in_thread(wedged)
        caller.join(timeout=10.0)

    assert not caller.is_alive(), "the call never ended: the same wedged attempt was re-killed forever"
    assert isinstance(outcome.get("error"), TimeoutError), outcome
    assert _ABANDONED in str(outcome["error"])
    assert _log_count(caplog, "Stream stale for") == 3  # HERMES_STREAM_STALE_ABANDON_KILLS default
    assert _log_count(caplog, "abandoning the request") == 1


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_abandon_threshold_is_configurable(wedged, monkeypatch, caplog):
    monkeypatch.setenv("HERMES_STREAM_STALE_ABANDON_KILLS", "2")
    with caplog.at_level("WARNING"):
        caller, outcome = _call_in_thread(wedged)
        caller.join(timeout=10.0)

    assert not caller.is_alive()
    assert _ABANDONED in str(outcome.get("error"))
    assert _log_count(caplog, "Stream stale for") == 2


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_worker_that_unwinds_after_a_kill_still_retries(monkeypatch, caplog):
    """The common path: the kill unblocks the read, the worker retries with a fresh
    attempt, and no attempt is killed twice, so nothing is abandoned."""
    monkeypatch.setenv("HERMES_STREAM_STALE_TIMEOUT", "0.3")
    monkeypatch.setenv("HERMES_STREAM_STALE_GIVEUP", "5")
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "2")
    agent = _anthropic_agent()
    unblock = threading.Event()
    agent._abort_request_anthropic_client = lambda client, reason=None: unblock.set()
    opened = []

    def _events():
        opened.append(1)
        unblock.wait(timeout=10.0)
        unblock.clear()
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
        yield  # pragma: no cover - generator marker

    agent._anthropic_client.messages.stream.side_effect = _stream_of(_events)
    with caplog.at_level("WARNING"):
        caller, outcome = _call_in_thread(agent)
        caller.join(timeout=15.0)
    unblock.set()

    assert not caller.is_alive(), "the recoverable call never ended"
    assert _ABANDONED not in str(outcome.get("error")), outcome
    assert len(opened) == 3, f"each kill should lead to a fresh attempt (1 + 2 retries), saw {len(opened)}"
    assert _log_count(caplog, "abandoning the request") == 0


def test_slow_stream_that_keeps_producing_chunks_is_not_abandoned(monkeypatch, caplog):
    """A stream slower than the abandon window in total, but with chunks inside every stale
    window, is never killed, so never abandoned."""
    monkeypatch.setenv("HERMES_STREAM_STALE_TIMEOUT", "0.5")
    monkeypatch.setenv("HERMES_STREAM_STALE_GIVEUP", "5")
    agent = _anthropic_agent()
    agent._abort_request_anthropic_client = lambda client, reason=None: None
    done = threading.Event()

    def _events():
        for _ in range(12):  # ~2.4s in total: several stale windows, a chunk every 0.2s
            done.wait(timeout=0.2)
            yield SimpleNamespace(type="ping")

    agent._anthropic_client.messages.stream.side_effect = _stream_of(_events)
    with caplog.at_level("WARNING"):
        caller, outcome = _call_in_thread(agent)
        caller.join(timeout=15.0)

    assert not caller.is_alive()
    assert _ABANDONED not in str(outcome.get("error")), outcome
    assert _log_count(caplog, "Stream stale for") == 0
    assert _log_count(caplog, "abandoning the request") == 0
