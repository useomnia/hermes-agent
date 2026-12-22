"""MCP approval formats. The caller owns waiting and dispatching each leg."""

from dataclasses import dataclass
from typing import NamedTuple

from tools.mcp_server_ui import CARD_META_KEY, CARD_VERSION

_INTERACTION = "tool/interaction"


def origin_call_metadata() -> dict[str, object]:
    """Snapshot direct-server origin ids before crossing onto the MCP event loop."""
    from tools.private_run import bound_targeting

    if bound_targeting():
        return {}
    from gateway.session_context import get_session_env

    fields = {
        "omnia/originTurnId": "HERMES_ORIGIN_TURN_ID",
        "omnia/originConversationId": "HERMES_ORIGIN_CONVERSATION_ID",
    }
    return {
        key: value
        for key, variable in fields.items()
        if (value := get_session_env(variable, "") or "")
    }


class InvalidChallenge(ValueError):
    pass


class Challenge(NamedTuple):
    state: str
    question: str
    choices: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Receipt:
    state: str | None
    outcome: str | None
    scope: str | None
    uncertain: bool

    def decision(self, state: str | None) -> tuple[str, str | None] | None:
        if state != self.state:
            return None
        if self.outcome == "allowed" and self.scope in ("once", "always"):
            return self.outcome, self.scope
        if self.outcome in ("denied", "superseded", "stopped", "not_required"):
            return self.outcome, None
        return None


def _form(result, name):
    from mcp.types import ElicitRequest

    requests = result.input_requests or {}
    request = requests.get(name)
    if (
        len(requests) != 1
        or not isinstance(request, ElicitRequest)
        or request.params.mode != "form"
    ):
        raise InvalidChallenge("MCP tool returned an unsupported approval request")
    if not result.request_state:
        raise InvalidChallenge("MCP tool returned a mismatched approval request")
    return request.params


class ToolRelay:
    """A local relay supplies the displayed choices and verifies the remote receipt."""

    input_name = "decision"
    card_key = "tool/card"

    @staticmethod
    def metadata(call_id, cards):
        interaction = {"version": 1, "callId": call_id}
        if cards:
            interaction["cardVersion"] = CARD_VERSION
        return {_INTERACTION: interaction}

    @classmethod
    def challenge(cls, result, call_id):
        form = _form(result, cls.input_name)
        data = (form.meta or {}).get(_INTERACTION)
        if not isinstance(data, dict) or data.get("callId") != call_id:
            raise InvalidChallenge("MCP tool returned a mismatched approval request")
        choices = data.get("choices")
        if not isinstance(choices, list):
            raise InvalidChallenge("MCP tool returned invalid approval choices")
        offered = {}
        for choice in choices:
            if (
                not isinstance(choice, dict)
                or choice.get("value") not in ("once", "always", "deny")
                or choice["value"] in offered
                or not isinstance(choice.get("label"), str)
                or not choice["label"].strip()
            ):
                raise InvalidChallenge("MCP tool returned invalid approval choices")
            offered[choice["value"]] = choice["label"]
        if "deny" not in offered:
            raise InvalidChallenge("MCP tool omitted the denial option")
        return Challenge(result.request_state, form.message, tuple(offered.items()))

    @staticmethod
    def receipt(meta, error):
        data = (meta or {}).get(_INTERACTION)
        if not isinstance(data, dict):
            data = {}
        return Receipt(data.get("state"), data.get("outcome"), data.get("scope"),
                       data.get("uncertain") is True)


class DirectServer:
    """The direct server advertises scopes instead of supplying choice labels."""

    input_name = "omnia_approval"
    card_key = CARD_META_KEY

    @staticmethod
    def metadata(call_id, cards):
        data = {"omnia/toolCallId": call_id}
        if cards:
            data[CARD_META_KEY] = CARD_VERSION
        return data

    @classmethod
    def challenge(cls, result, call_id):
        form = _form(result, cls.input_name)
        approval = (form.meta or {}).get("omnia/approval")
        if (
            not isinstance(approval, dict)
            or approval.get("toolCallId") != call_id
            or approval.get("approvalId") != result.request_state
        ):
            raise InvalidChallenge("MCP tool returned a mismatched approval request")
        scopes = approval.get("scopes")
        if (
            not isinstance(scopes, list)
            or any(scope not in ("once", "always") for scope in scopes)
            or len(scopes) != len(set(scopes))
        ):
            raise InvalidChallenge("MCP tool returned invalid approval scopes")
        labels = {"once": "Allow once", "always": "Always allow", "deny": "Deny"}
        choices = tuple((scope, labels[scope]) for scope in (*scopes, "deny"))
        return Challenge(result.request_state, form.message, choices)

    @staticmethod
    def receipt(meta, error):
        data = (meta or {}).get("omnia/approval")
        if not isinstance(data, dict):
            data = {}
        return Receipt(
            data.get("approvalId"), data.get("outcome"), data.get("scope"),
            error == "This action already started. Its outcome is unknown.",
        )
