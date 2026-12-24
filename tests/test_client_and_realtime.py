from __future__ import annotations

import pytest

from livekit.plugins.icosia import (
    IcosiaAPIClient,
    IcosiaAPIError,
    IcosiaCommandError,
    IcosiaRealtimeController,
)
from tests.mock_icosia_server import MockIcosiaServer


async def test_client_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ICOSIA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Missing ICOSIA_API_KEY"):
        IcosiaAPIClient()


async def test_client_retries_429_with_same_idempotency_key() -> None:
    server = MockIcosiaServer(fail_next_create_429=True)
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url, max_retries=2)
    try:
        sess = await client.create_session(quality="720p")
        assert sess.id == "sess_1"
        posts = [r for r in server.requests if r.method == "POST" and r.path == "/v1/sessions"]
        assert len(posts) == 2
        assert posts[0].headers.get("Idempotency-Key")
        assert posts[0].headers["Idempotency-Key"] == posts[1].headers["Idempotency-Key"]
    finally:
        await client.aclose()
        await server.stop()


async def test_client_polls_queued_session_and_handles_errors() -> None:
    server = MockIcosiaServer(queue_first_poll=True)
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    try:
        sess = await client.create_session()
        assert sess.state == "queued"
        ready = await client.wait_for_session_slot(sess.id, timeout_s=5.0, poll_interval_s=0.01)
        assert ready.state == "ready"

        with pytest.raises(IcosiaAPIError) as exc_info:
            await client.get_avatar("av_missing")
        assert exc_info.value.status == 404
        assert exc_info.value.code == "not_found"
    finally:
        await client.aclose()
        await server.stop()


async def test_realtime_controller_start_busy_retry_and_rejection() -> None:
    server = MockIcosiaServer(fail_first_command_busy=True)
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    ctrl = IcosiaRealtimeController(client, "sess_1")
    try:
        sess = await client.create_session()
        assert sess.id == "sess_1"
        ready = await ctrl.start_avatar(avatar_id="av_livekit_01")
        assert ready.avatar == "av_livekit_01"
        assert ready.fps == 25

        receipt = await ctrl.send_command(
            {"event": "drive.speech.text", "text": "Hello ICO-1"},
            wait_for="done",
        )
        assert receipt.done is not None
        assert receipt.done["event"] == "command.done"

        with pytest.raises(IcosiaCommandError) as exc_info:
            await ctrl.send_command({"event": "drive.speech.text", "text": "__REJECT__"})
        assert exc_info.value.code == "bad_request"
    finally:
        await ctrl.aclose()
        await client.aclose()
        await server.stop()
