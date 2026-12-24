from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from typing import Any

from livekit.agents.voice import io as voice_io

from livekit import api as lk_api
from livekit import rtc

from .audio import ICOSIA_SAMPLE_RATE, ICOSIA_SAMPLE_WIDTH_BYTES, Pcm24kMonoResampler
from .client import IcosiaAPIClient
from .errors import IcosiaError
from .realtime import IcosiaRealtimeController
from .types import (
    AspectRatio,
    CameraMode,
    CommandReceipt,
    ConversationalState,
    IdleMode,
    InterruptMode,
    SessionProfile,
    SessionQuality,
    SessionReadyInfo,
)

logger = logging.getLogger("livekit.plugins.icosia")


class IcosiaAudioOutput(voice_io.AudioOutput):
    """LiveKit AgentSession AudioOutput that streams TTS audio to ICOSIA ICO-1."""

    def __init__(
        self,
        controller: IcosiaRealtimeController,
        *,
        interrupt_fade_ms: int = 120,
        chunk_bytes: int = 4_800,
    ) -> None:
        super().__init__(
            label="icosia_avatar",
            capabilities=voice_io.AudioOutputCapabilities(pause=False),
            sample_rate=ICOSIA_SAMPLE_RATE,
        )
        self._controller = controller
        self._interrupt_fade_ms = interrupt_fade_ms
        self._chunk_bytes = max(2, chunk_bytes - (chunk_bytes % 2))
        self._resampler = Pcm24kMonoResampler(target_rate=ICOSIA_SAMPLE_RATE)

        self._capturing = False
        self._clip_id: str | None = None
        self._clip_done_future: asyncio.Future[CommandReceipt] | None = None
        self._clip_bytes_sent = 0
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _clip_duration_s(self, byte_count: int) -> float:
        return byte_count / float(ICOSIA_SAMPLE_RATE * ICOSIA_SAMPLE_WIDTH_BYTES)

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if not self._capturing:
            self._capturing = True
            self._clip_bytes_sent = 0
            self._resampler.reset()
            clip_id, done_fut = await self._controller.open_audio_clip(
                when="now", wait_for_done=True
            )
            self._clip_id = clip_id
            self._clip_done_future = done_fut
            self.on_playback_started(created_at=time.time())

        pcm = self._resampler.push(frame)
        if pcm:
            await self._send_chunked(pcm)

    async def _send_chunked(self, pcm: bytes) -> None:
        for offset in range(0, len(pcm), self._chunk_bytes):
            chunk = pcm[offset : offset + self._chunk_bytes]
            await self._controller.send_audio_bytes(chunk)
            self._clip_bytes_sent += len(chunk)

    def flush(self) -> None:
        if not self._capturing:
            return
        super().flush()
        self._capturing = False

        clip_id = self._clip_id
        done_fut = self._clip_done_future
        tail = self._resampler.flush()
        bytes_before_tail = self._clip_bytes_sent
        self._clip_id = None
        self._clip_done_future = None
        self._clip_bytes_sent = 0

        if clip_id is not None:
            self._spawn(self._finish_clip(clip_id, done_fut, tail, bytes_before_tail))

    async def _finish_clip(
        self,
        clip_id: str,
        done_fut: asyncio.Future[CommandReceipt] | None,
        tail: bytes,
        bytes_before_tail: int,
    ) -> None:
        total_bytes = bytes_before_tail
        try:
            if tail:
                await self._controller.send_audio_bytes(tail)
                total_bytes += len(tail)
            await self._controller.close_audio_clip(clip_id)
            if done_fut is not None and not done_fut.done():
                await asyncio.wait_for(asyncio.shield(done_fut), timeout=30.0)
        except Exception as exc:
            logger.debug("ICOSIA audio clip %s completion notice: %s", clip_id, exc)
        finally:
            self.on_playback_finished(
                playback_position=self._clip_duration_s(total_bytes),
                interrupted=False,
            )

    def clear_buffer(self) -> None:
        was_capturing = self._capturing
        clip_id = self._clip_id
        bytes_sent = self._clip_bytes_sent

        if was_capturing:
            super().flush()
            self._capturing = False

        self._clip_id = None
        self._clip_done_future = None
        self._clip_bytes_sent = 0
        self._resampler.reset()

        self._spawn(self._send_interrupt(clip_id))

        if was_capturing:
            self.on_playback_finished(
                playback_position=self._clip_duration_s(bytes_sent),
                interrupted=True,
            )

    async def _send_interrupt(self, clip_id: str | None) -> None:
        try:
            if clip_id is not None:
                await self._controller.close_audio_clip(clip_id)
            await self._controller.send_command(
                {
                    "event": "intervene.interrupt",
                    "mode": "hard",
                    "fade_ms": self._interrupt_fade_ms,
                },
                wait_for="accepted",
            )
        except Exception as exc:
            logger.debug("ICOSIA interrupt command error: %s", exc)

    async def aclose(self) -> None:
        for task in list(self._bg_tasks):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._bg_tasks.clear()


class AvatarSession:
    """Native LiveKit Agents 1.x avatar session backed by ICOSIA ICO-1 BYO LiveKit output."""

    def __init__(
        self,
        *,
        avatar_id: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        quality: SessionQuality = "720p",
        profile: SessionProfile = "interactive_stream",
        idle_mode: IdleMode = "silent_listen",
        aspect_ratio: AspectRatio | None = None,
        scene_prompt: str | None = None,
        avatar_participant_identity: str = "ico-avatar",
        avatar_participant_name: str = "ICOSIA Avatar",
        data_channel: bool = True,
        keepalive_interval_s: float = 20.0,
        idle_timeout_s: int | None = None,
        max_duration_s: int | None = None,
    ) -> None:
        self._avatar_id = avatar_id
        self._quality: SessionQuality = quality
        self._profile: SessionProfile = profile
        self._idle_mode: IdleMode = idle_mode
        self._aspect_ratio = aspect_ratio
        self._scene_prompt = scene_prompt
        self._avatar_participant_identity = avatar_participant_identity
        self._avatar_participant_name = avatar_participant_name
        self._data_channel = data_channel
        self._keepalive_interval_s = keepalive_interval_s
        self._idle_timeout_s = idle_timeout_s
        self._max_duration_s = max_duration_s

        self._client = IcosiaAPIClient(api_key=api_key, base_url=base_url)
        self._session_id: str | None = None
        self._controller: IcosiaRealtimeController | None = None
        self._audio_output: IcosiaAudioOutput | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._ready_info: SessionReadyInfo | None = None

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def ready_info(self) -> SessionReadyInfo | None:
        return self._ready_info

    @property
    def audio_output(self) -> IcosiaAudioOutput | None:
        return self._audio_output

    def _build_livekit_publisher_token(
        self,
        *,
        room_name: str,
        livekit_api_key: str,
        livekit_api_secret: str,
    ) -> str:
        token = (
            lk_api.AccessToken(livekit_api_key, livekit_api_secret)
            .with_identity(self._avatar_participant_identity)
            .with_name(self._avatar_participant_name)
            .with_grants(
                lk_api.VideoGrants(
                    room_join=True,
                    room=room_name,
                    can_publish=True,
                    can_publish_data=True,
                    can_subscribe=False,
                )
            )
        )
        return str(token.to_jwt())

    async def start(
        self,
        agent_session: Any,
        room: Any,
        *,
        livekit_url: str | None = None,
        livekit_api_key: str | None = None,
        livekit_api_secret: str | None = None,
    ) -> SessionReadyInfo:
        """Start the ICOSIA avatar, join the LiveKit room via native BYO output, and bind audio."""
        lk_url = (livekit_url or os.getenv("LIVEKIT_URL") or "").strip()
        lk_key = (livekit_api_key or os.getenv("LIVEKIT_API_KEY") or "").strip()
        lk_secret = (livekit_api_secret or os.getenv("LIVEKIT_API_SECRET") or "").strip()
        if not lk_url or not lk_key or not lk_secret:
            raise ValueError(
                "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET are required to publish "
                "the ICOSIA avatar directly into your LiveKit room."
            )

        avatar_id = self._avatar_id
        if not avatar_id:
            avatars = await self._client.list_avatars()
            ready_avatar = next((a for a in avatars if a.get("status") == "ready"), None)
            if not ready_avatar:
                raise IcosiaError("No ready avatars found on this ICOSIA account.")
            avatar_id = str(ready_avatar["id"])

        session = await self._client.create_session(
            quality=self._quality,
            wait_s=2,
            idle_timeout_s=self._idle_timeout_s,
            max_duration_s=self._max_duration_s,
        )
        if session.state == "queued":
            session = await self._client.wait_for_session_slot(session.id)
        self._session_id = session.id

        lk_token = self._build_livekit_publisher_token(
            room_name=str(room.name),
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )

        controller = IcosiaRealtimeController(self._client, session.id)
        ready = await controller.start_avatar(
            avatar_id=avatar_id,
            profile=self._profile,
            idle_mode=self._idle_mode,
            aspect_ratio=self._aspect_ratio,
            scene_prompt=self._scene_prompt,
            outputs=[
                {
                    "type": "livekit",
                    "id": "lk-room",
                    "url": lk_url,
                    "token": lk_token,
                    "identity": self._avatar_participant_identity,
                    "data_channel": self._data_channel,
                }
            ],
        )

        self._controller = controller
        self._ready_info = ready
        self._audio_output = IcosiaAudioOutput(controller)
        agent_session.output.audio = self._audio_output

        if self._keepalive_interval_s > 0:
            self._keepalive_task = asyncio.create_task(self._keepalive_loop())

        return ready

    async def _keepalive_loop(self) -> None:
        while self._session_id is not None:
            await asyncio.sleep(self._keepalive_interval_s)
            try:
                await self._client.keepalive_session(self._session_id)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("ICOSIA keepalive failed: %s", exc)

    def _require_controller(self) -> IcosiaRealtimeController:
        if self._controller is None:
            raise IcosiaError("AvatarSession is not started. Call await avatar.start(...) first.")
        return self._controller

    async def perform(
        self,
        *,
        presets: list[str] | None = None,
        text: str | None = None,
        item: str | None = None,
        hold_windows: int | None = None,
        end_keyframe: str | None = None,
        when: str | None = None,
        camera: CameraMode | None = None,
    ) -> CommandReceipt:
        """Trigger a gesture preset, natural-language action, or product showcase."""
        ctrl = self._require_controller()
        ev: dict[str, Any] = {"event": "intervene.perform"}
        if presets:
            ev["presets"] = presets
        if text:
            ev["text"] = text
        if item:
            ev["item"] = item
        if hold_windows is not None:
            ev["hold_windows"] = hold_windows
        if end_keyframe:
            ev["pin"] = {"end": {"keyframe": end_keyframe}}
        if when:
            ev["when"] = when
        if camera:
            ev["camera"] = camera
        return await ctrl.send_command(ev, wait_for="accepted")

    async def showcase_product(
        self,
        item: str,
        *,
        text: str | None = None,
        hold_windows: int = 2,
    ) -> CommandReceipt:
        """Have the avatar hold up and showcase a registered product (`pr_...`)."""
        return await self.perform(item=item, text=text, hold_windows=hold_windows)

    async def set_state(
        self,
        state: ConversationalState,
        *,
        intensity: str | None = None,
        camera: CameraMode | None = None,
    ) -> CommandReceipt:
        """Update the avatar's conversational listening/reaction state."""
        ctrl = self._require_controller()
        ev: dict[str, Any] = {"event": "intervene.state", "state": state}
        if intensity:
            ev["intensity"] = intensity
        if camera:
            ev["camera"] = camera
        return await ctrl.send_command(ev, wait_for="accepted")

    async def set_pose(
        self,
        *,
        keyframe: str | None = None,
        item: str | None = None,
        camera: CameraMode | None = None,
    ) -> CommandReceipt:
        """Change the idle anchor pose (`kf_...`) or held item (`pr_...`)."""
        ctrl = self._require_controller()
        state: dict[str, Any] = {}
        if keyframe:
            state["keyframe"] = keyframe
        if item:
            state["item"] = item
        ev: dict[str, Any] = {"event": "anchor.set", "state": state}
        if camera:
            ev["camera"] = camera
        return await ctrl.send_command(ev, wait_for="accepted")

    async def reset_anchor(self) -> CommandReceipt:
        """Reset the avatar back to its default idle anchor."""
        ctrl = self._require_controller()
        return await ctrl.send_command({"event": "anchor.reset"}, wait_for="accepted")

    async def interrupt(
        self, *, mode: InterruptMode = "hard", fade_ms: int = 120
    ) -> CommandReceipt:
        """Interrupt active avatar speech immediately."""
        ctrl = self._require_controller()
        return await ctrl.send_command(
            {"event": "intervene.interrupt", "mode": mode, "fade_ms": fade_ms},
            wait_for="accepted",
        )

    async def aclose(self) -> None:
        """Close the control WebSocket, stop keepalive, and end the ICOSIA session."""
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._keepalive_task
            self._keepalive_task = None

        if self._audio_output is not None:
            await self._audio_output.aclose()
            self._audio_output = None

        if self._controller is not None:
            await self._controller.aclose()
            self._controller = None

        if self._session_id is not None:
            sid = self._session_id
            self._session_id = None
            with contextlib.suppress(Exception):
                await self._client.end_session(sid)

        await self._client.aclose()
