"""Publish a connector approval result to the owning Omnia transcript."""

import os

import aiohttp
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt

from tools.tool_approval import ApprovalOutputNotPersisted


_APPROVAL_OUTPUT_TIMEOUT_SECONDS = 5
_APPROVAL_OUTPUT_ATTEMPTS = 2
APPROVAL_OUTPUT_WAIT_SECONDS = _APPROVAL_OUTPUT_TIMEOUT_SECONDS * _APPROVAL_OUTPUT_ATTEMPTS + 2


async def persist_approval_output(
    conversation_id: str | None,
    turn_id: str | None,
    approval_id: str,
    call_id: str,
    output: str,
) -> dict:
    url = os.environ.get("OMNIO_CONNECTOR_APPROVAL_OUTPUT_HOOK")
    token = os.environ.get("OMNIO_INTERNAL_TOKEN")
    error = "Omnia did not acknowledge the connector approval result."
    if not url or not token or not conversation_id or not turn_id:
        raise ApprovalOutputNotPersisted(error)

    item = {
        "id": f"fco_{approval_id}",
        "type": "function_call_output",
        "status": "completed",
        "call_id": call_id,
        "output": [{"type": "input_text", "text": output}],
    }
    payload = {
        "conversation_id": conversation_id,
        "turn_id": turn_id,
        "approval_id": approval_id,
        "item": item,
    }
    retryable = (aiohttp.ClientError, TimeoutError, ValueError, ApprovalOutputNotPersisted)
    timeout = aiohttp.ClientTimeout(total=_APPROVAL_OUTPUT_TIMEOUT_SECONDS)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(_APPROVAL_OUTPUT_ATTEMPTS),
                retry=retry_if_exception_type(retryable),
                reraise=True,
            ):
                with attempt:
                    async with session.post(
                        url,
                        json=payload,
                        headers={"X-Omnio-Service-Token": token},
                        allow_redirects=False,
                    ) as response:
                        if response.status == 200:
                            body = await response.json()
                            if isinstance(body, dict) and body.get("persisted") is True:
                                return item
                        raise ApprovalOutputNotPersisted(error)
    except retryable:
        raise ApprovalOutputNotPersisted(error) from None
    raise ApprovalOutputNotPersisted(error)
