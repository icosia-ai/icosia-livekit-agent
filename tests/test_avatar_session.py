from __future__ import annotations

import asyncio
from array import array
from types import SimpleNamespace
from typing import Any

import pytest

from livekit import api as lk_api
from livekit import rtc
from livekit.plugins.icosia import AvatarSession, IcosiaCommandError, IcosiaError
from tests.mock_icosia_server import MockIcosiaServer


def _pcm_frame(sample_rate: int = 24_000, num_channels: int = 1, ms: int = 20) -> rtc.AudioFrame:
    samples = int(sample_rate * ms / 1000)
    data = array("h", [500] * (samples * num_channels)).tobytes()
    return rtc.AudioFrame(
        data=data,
        sample_rate=sample_rate,
        num_channels=num_channels,
        samples_per_channel=samples,
    )


async def test_avatar_session_full_livekit_lifecycle() -> None:
    server = MockIcosiaServer()
    base_url = await server.start()

    fake_agent_session = SimpleNamespace(output=SimpleNamespace(audio=None))
    fake_room = SimpleNamespace(name="room-live-commerce-42")
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        quality="720p",
        profile="interactive_stream",
        idle_mode="silent_listen",
        keepalive_interval_s=0,
    )

    try:
        ready = await avatar.start(
            fake_agent_session,
            fake_room,
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert ready.avatar == "av_livekit_01"
        assert ready.resolution == (544, 960)
        assert ready.output == (720, 1280)
        assert ready.fps == 25
        assert avatar.session_id == "sess_1"
        assert fake_agent_session.output.audio is avatar.audio_output

        # Verify session.start attached native BYO LiveKit output with valid publisher JWT
        start_ev = next(e for e in server.ws_json_events if e.get("event") == "session.start")
        outputs = start_ev["outputs"]
        assert len(outputs) == 1
        lk_out = outputs[0]
        assert lk_out["type"] == "livekit"
        assert lk_out["url"] == "wss://example.livekit.cloud"
        assert lk_out["identity"] == "ico-avatar"
        assert lk_out["data_channel"] is True

        verifier = lk_api.TokenVerifier(lk_key, lk_secret)
        claims = verifier.verify(lk_out["token"])
        assert claims.identity == "ico-avatar"
        assert claims.video is not None
        assert claims.video.room == "room-live-commerce-42"
        assert claims.video.can_publish is True
        assert claims.video.can_publish_data is True

        # Turn 1: Stream 48kHz stereo TTS frames -> resampled to 24kHz mono -> flush -> playout done
        audio_out = avatar.audio_output
        assert audio_out is not None
        await audio_out.capture_frame(_pcm_frame(sample_rate=48_000, num_channels=2, ms=20))
        await audio_out.capture_frame(_pcm_frame(sample_rate=48_000, num_channels=2, ms=20))
        audio_out.flush()

        ev1 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev1.interrupted is False
        assert ev1.playback_position > 0.0
        assert len(server.ws_audio_by_clip) == 1
        clip_bytes = next(iter(server.ws_audio_by_clip.values()))
        assert len(clip_bytes) > 0
        assert len(clip_bytes) % 2 == 0

        # Turn 2: Barge-in (clear_buffer) sends intervene.interrupt and marks playout interrupted
        await audio_out.capture_frame(_pcm_frame(sample_rate=24_000, num_channels=1, ms=20))
        audio_out.clear_buffer()
        ev2 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev2.interrupted is True

        # Wait briefly for background interrupt task to flush to mock server
        await asyncio.sleep(0.05)
        assert any(e.get("event") == "intervene.interrupt" for e in server.ws_json_events)

        # High-level avatar control helpers
        await avatar.perform(presets=["wave", "nod"])
        await avatar.showcase_product("pr_serum_01", text="Hold serum bottle up", hold_windows=2)
        await avatar.set_state("listening")
        await avatar.set_pose(keyframe="kf_stand_01")
        await avatar.reset_anchor()

        sent_kinds = {e.get("event") for e in server.ws_json_events}
        assert {
            "session.start",
            "drive.speech.audio.start",
            "drive.speech.audio.end",
            "intervene.interrupt",
            "intervene.perform",
            "intervene.state",
            "anchor.set",
            "anchor.reset",
        }.issubset(sent_kinds)
    finally:
        await avatar.aclose()
        await server.stop()

    # Verify aclose() sent DELETE /v1/sessions/sess_1
    assert any(r.method == "DELETE" and r.path == "/v1/sessions/sess_1" for r in server.requests)


async def test_post_flush_barge_in_reports_interrupted_once() -> None:
    server = MockIcosiaServer(hold_speech_done=True)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_agent_session = SimpleNamespace(output=SimpleNamespace(audio=None))
    fake_room = SimpleNamespace(name="room-live-commerce-42")

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    try:
        await avatar.start(
            fake_agent_session,
            fake_room,
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        audio_out = avatar.audio_output
        assert audio_out is not None
        finished_events: list[Any] = []
        audio_out.on("playback_finished", finished_events.append)

        for _ in range(25):
            await audio_out.capture_frame(_pcm_frame(sample_rate=24_000, num_channels=1, ms=20))
        audio_out.flush()
        await asyncio.sleep(0.05)

        audio_out.clear_buffer()
        ev = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev.interrupted is True
        assert 0.0 <= ev.playback_position < 0.5
        await asyncio.sleep(0.05)
        assert len(finished_events) == 1
    finally:
        await avatar.aclose()
        await server.stop()


async def test_startup_failure_rolls_back_queued_and_ws_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = SimpleNamespace(name="room-live-commerce-42")

    server_queue = MockIcosiaServer(stay_queued=True)
    base_url_queue = await server_queue.start()
    avatar_queue = AvatarSession(
        api_key=server_queue.expected_api_key,
        base_url=base_url_queue,
        keepalive_interval_s=0,
    )
    orig_wait = avatar_queue._client.wait_for_session_slot

    async def _fast_timeout_wait(session_id: str) -> Any:
        return await orig_wait(session_id, timeout_s=0.05, poll_interval_s=0.01)

    monkeypatch.setattr(avatar_queue._client, "wait_for_session_slot", _fast_timeout_wait)
    try:
        with pytest.raises(IcosiaError, match="remained queued"):
            await avatar_queue.start(
                SimpleNamespace(output=SimpleNamespace(audio=None)),
                fake_room,
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
        assert server_queue.active_sessions == {}
        assert any(
            r.method == "DELETE" and r.path == "/v1/sessions/sess_1" for r in server_queue.requests
        )
    finally:
        await avatar_queue.aclose()
        await server_queue.stop()

    server_ws = MockIcosiaServer(fail_session_start=True)
    base_url_ws = await server_ws.start()
    avatar_ws = AvatarSession(
        api_key=server_ws.expected_api_key,
        base_url=base_url_ws,
        keepalive_interval_s=0,
    )
    try:
        with pytest.raises(IcosiaCommandError):
            await avatar_ws.start(
                SimpleNamespace(output=SimpleNamespace(audio=None)),
                fake_room,
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
        assert server_ws.active_sessions == {}
        assert any(
            r.method == "DELETE" and r.path == "/v1/sessions/sess_1" for r in server_ws.requests
        )
    finally:
        await avatar_ws.aclose()
        await server_ws.stop()


async def test_closed_audio_output_settles_subsequent_capture_and_flush() -> None:
    server = MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_agent_session = SimpleNamespace(output=SimpleNamespace(audio=None))
    fake_room = SimpleNamespace(name="room-live-commerce-42")

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    try:
        await avatar.start(
            fake_agent_session,
            fake_room,
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        retained = avatar.audio_output
        assert retained is not None
        await avatar.aclose()
        assert fake_agent_session.output.audio is None

        await retained.capture_frame(_pcm_frame())
        retained.flush()
        ev = await asyncio.wait_for(retained.wait_for_playout(), timeout=2.0)
        assert ev.interrupted is True
        assert ev.playback_position == 0.0
    finally:
        await avatar.aclose()
        await server.stop()
