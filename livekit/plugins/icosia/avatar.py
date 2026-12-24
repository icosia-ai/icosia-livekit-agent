from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from dataclasses import dataclass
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
    Intensity,
    InterruptMode,
    SessionProfile,
    SessionQuality,
    SessionReadyInfo,
)

logger = logging.getLogger("livekit.plugins.icosia")


def _audio_tail(output: voice_io.AudioOutput | None) -> voice_io.AudioOutput | None:
    while output is not None and output.next_in_chain is not None:
        output = output.next_in_chain
    return output


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        with contextlib.suppress(BaseException):
            task.exception()


@dataclass
class _ActiveClip:
    clip_id: str
    started_at: float
    done_future: asyncio.Future[CommandReceipt] | None
    bytes_sent: int = 0
    flushed: bool = False
    finished: bool = False
    finish_task: asyncio.Task[None] | None = None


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

        self._active_clip: _ActiveClip | None = None
        self._closed = False
        self._closed_segment_active = False
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _clip_duration_s(self, byte_count: int) -> float:
        return byte_count / float(ICOSIA_SAMPLE_RATE * ICOSIA_SAMPLE_WIDTH_BYTES)

    def _estimated_played_s(self, clip: _ActiveClip) -> float:
        submitted = self._clip_duration_s(clip.bytes_sent)
        elapsed = max(0.0, time.time() - clip.started_at)
        return min(submitted, elapsed)

    def _complete_clip(
        self, clip: _ActiveClip, *, playback_position: float, interrupted: bool
    ) -> None:
        if clip.finished:
            return
        clip.finished = True
        if self._active_clip is clip:
            self._active_clip = None
        self.on_playback_finished(
            playback_position=playback_position,
            interrupted=interrupted,
        )

    def _finish_closed_segments(self) -> None:
        while self._pending_playback_count > 0:
            self.on_playback_finished(playback_position=0.0, interrupted=True)

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if self._closed:
            await super().capture_frame(frame)
            self._closed_segment_active = True
            return
        if (
            self._active_clip is not None
            and self._active_clip.flushed
            and not self._active_clip.finished
        ):
            finish_task = self._active_clip.finish_task
            if finish_task is not None and not finish_task.done():
                await asyncio.shield(finish_task)

        await super().capture_frame(frame)
        if self._active_clip is None:
            self._resampler.reset()
            clip_id, done_fut = await self._controller.open_audio_clip(
                when="now", wait_for_done=True
            )
            now = time.time()
            self._active_clip = _ActiveClip(clip_id=clip_id, started_at=now, done_future=done_fut)
            self.on_playback_started(created_at=now)

        pcm = self._resampler.push(frame)
        if pcm:
            await self._send_chunked(self._active_clip, pcm)

    async def _send_chunked(self, clip: _ActiveClip, pcm: bytes) -> None:
        for offset in range(0, len(pcm), self._chunk_bytes):
            chunk = pcm[offset : offset + self._chunk_bytes]
            await self._controller.send_audio_bytes(chunk)
            clip.bytes_sent += len(chunk)

    def flush(self) -> None:
        if self._closed_segment_active or (self._closed and self._pending_playback_count > 0):
            super().flush()
            self._closed_segment_active = False
            asyncio.get_running_loop().call_soon(self._finish_closed_segments)
            return
        clip = self._active_clip
        if clip is None or clip.flushed:
            return
        super().flush()
        clip.flushed = True
        tail = self._resampler.flush()
        clip.finish_task = self._spawn(self._finish_clip(clip, tail))

    async def _finish_clip(self, clip: _ActiveClip, tail: bytes) -> None:
        try:
            if tail and not clip.finished:
                await self._controller.send_audio_bytes(tail)
                clip.bytes_sent += len(tail)
            if not clip.finished:
                await self._controller.close_audio_clip(clip.clip_id)
            if not clip.finished and clip.done_future is not None and not clip.done_future.done():
                await asyncio.wait_for(clip.done_future, timeout=30.0)
        except asyncio.CancelledError:
            self._complete_clip(
                clip,
                playback_position=self._estimated_played_s(clip),
                interrupted=True,
            )
            raise
        except Exception as exc:
            logger.debug("ICOSIA audio clip %s completion notice", clip.clip_id, exc_info=exc)
            self._complete_clip(
                clip,
                playback_position=self._estimated_played_s(clip),
                interrupted=True,
            )
            return
        self._complete_clip(
            clip,
            playback_position=self._clip_duration_s(clip.bytes_sent),
            interrupted=False,
        )

    def clear_buffer(self) -> None:
        if self._closed_segment_active or (
            self._active_clip is None and self._pending_playback_count > 0
        ):
            super().flush()
            self._closed_segment_active = False
            self._finish_closed_segments()
            return

        clip = self._active_clip
        if clip is not None and not clip.flushed:
            super().flush()
            clip.flushed = True

        self._resampler.reset()

        if clip is not None and not clip.finished:
            played = self._estimated_played_s(clip)
            if clip.done_future is not None and not clip.done_future.done():
                clip.done_future.cancel()
            if clip.finish_task is not None and not clip.finish_task.done():
                clip.finish_task.cancel()
            self._complete_clip(clip, playback_position=played, interrupted=True)

        if not self._closed:
            self._spawn(self._send_interrupt())

    async def _send_interrupt(self) -> None:
        try:
            await self._controller.send_command(
                {
                    "event": "intervene.interrupt",
                    "mode": "hard",
                    "fade_ms": self._interrupt_fade_ms,
                },
                wait_for="accepted",
            )
        except Exception as exc:
            logger.debug("ICOSIA interrupt command error", exc_info=exc)

    async def aclose(self) -> None:
        self._closed = True
        clip = self._active_clip
        if clip is not None and not clip.finished:
            if not clip.flushed:
                super().flush()
                clip.flushed = True
            played = self._estimated_played_s(clip)
            if clip.done_future is not None and not clip.done_future.done():
                clip.done_future.cancel()
            if clip.finish_task is not None and not clip.finish_task.done():
                clip.finish_task.cancel()
            self._complete_clip(clip, playback_position=played, interrupted=True)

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
        self._previous_audio_output: voice_io.AudioOutput | None = None
        self._session_ref: Any = None
        self._close_handler: Any = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._provisioning_task: asyncio.Task[SessionReadyInfo] | None = None
        self._close_lock = asyncio.Lock()
        self._close_requested = False
        self._closed = False
        self._reap_tasks: set[asyncio.Task[None]] = set()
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

    def _attach_audio_output(self, agent_session: Any, sink: IcosiaAudioOutput) -> None:
        output = agent_session.output
        if hasattr(output, "replace_audio_tail"):
            self._previous_audio_output = _audio_tail(output.audio)
            output.replace_audio_tail(sink)
        else:
            self._previous_audio_output = output.audio
            output.audio = sink

    def _restore_audio_output(self) -> None:
        if self._session_ref is None or self._audio_output is None:
            return
        output = self._session_ref.output
        prev = self._previous_audio_output
        self._previous_audio_output = None
        if _audio_tail(output.audio) is not self._audio_output:
            return
        if prev is None:
            output.audio = None
            return
        if output.audio is self._audio_output or not hasattr(output, "replace_audio_tail"):
            output.audio = prev
        else:
            output.replace_audio_tail(prev)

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
        if self._close_requested or self._closed:
            raise IcosiaError("AvatarSession is already closed")

        lk_url = (livekit_url or os.getenv("LIVEKIT_URL") or "").strip()
        lk_key = (livekit_api_key or os.getenv("LIVEKIT_API_KEY") or "").strip()
        lk_secret = (livekit_api_secret or os.getenv("LIVEKIT_API_SECRET") or "").strip()
        if not lk_url or not lk_key or not lk_secret:
            raise ValueError(
                "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET are required to publish "
                "the ICOSIA avatar directly into your LiveKit room."
            )

        lk_token = self._build_livekit_publisher_token(
            room_name=str(room.name),
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        self._session_ref = agent_session
        if hasattr(agent_session, "on"):

            def _on_close(_ev: Any) -> None:
                self._close_requested = True
                if self._provisioning_task is not None and not self._provisioning_task.done():
                    self._provisioning_task.cancel()
                elif not self._closed and self._close_task is None:
                    self._close_task = asyncio.create_task(self.aclose())

            self._close_handler = _on_close
            agent_session.on("close", _on_close)

        async def _provision() -> SessionReadyInfo:
            avatar_id = self._avatar_id
            if not avatar_id:
                avatars = await self._client.list_avatars()
                ready_avatar = next((a for a in avatars if a.get("status") == "ready"), None)
                if not ready_avatar:
                    raise IcosiaError("No ready avatars found on this ICOSIA account.")
                avatar_id = str(ready_avatar["id"])

            create_task = asyncio.create_task(
                self._client.create_session(
                    quality=self._quality,
                    wait_s=2,
                    idle_timeout_s=self._idle_timeout_s,
                    max_duration_s=self._max_duration_s,
                )
            )
            create_task.add_done_callback(_consume_task_exception)
            try:
                session = await asyncio.shield(create_task)
            except BaseException:

                async def _reap_created(task: asyncio.Task[Any]) -> None:
                    with contextlib.suppress(BaseException):
                        created = await task
                        await self._client.end_session(created.id)

                reap_task = asyncio.create_task(_reap_created(create_task))
                self._reap_tasks.add(reap_task)
                reap_task.add_done_callback(self._reap_tasks.discard)
                raise

            self._session_id = session.id
            if session.state == "queued":
                session = await self._client.wait_for_session_slot(session.id)

            controller = IcosiaRealtimeController(self._client, session.id)
            self._controller = controller
            return await controller.start_avatar(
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

        prov_task = asyncio.create_task(_provision())
        prov_task.add_done_callback(_consume_task_exception)
        self._provisioning_task = prov_task
        if self._close_requested or self._closed:
            prov_task.cancel()

        try:
            try:
                await asyncio.wait({prov_task})
            except asyncio.CancelledError:
                if not prov_task.done():
                    prov_task.cancel()
                    await asyncio.gather(prov_task, return_exceptions=True)
                raise

            if prov_task.cancelled() or self._close_requested or self._closed:
                raise IcosiaError("AvatarSession closed while starting")
            ready = prov_task.result()

            assert self._controller is not None
            self._ready_info = ready
            self._audio_output = IcosiaAudioOutput(self._controller)
            self._attach_audio_output(agent_session, self._audio_output)

            if self._keepalive_interval_s > 0:
                self._keepalive_task = asyncio.create_task(self._keepalive_loop())

            return ready
        except BaseException:
            cleanup_task = asyncio.create_task(self.aclose())
            with contextlib.suppress(BaseException):
                await asyncio.shield(cleanup_task)
            raise
        finally:
            self._provisioning_task = None

    async def _keepalive_loop(self) -> None:
        while self._session_id is not None:
            await asyncio.sleep(self._keepalive_interval_s)
            try:
                await self._client.keepalive_session(self._session_id)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("ICOSIA keepalive failed", exc_info=exc)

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
        intensity: Intensity | None = None,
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
        """Close the control WebSocket, restore audio output, and end the ICOSIA session."""
        self._close_requested = True
        if self._provisioning_task is not None and not self._provisioning_task.done():
            self._provisioning_task.cancel()
        async with self._close_lock:
            if (
                self._closed
                and self._session_id is None
                and self._controller is None
                and self._audio_output is None
                and not self._reap_tasks
            ):
                return
            self._closed = True

            if self._close_handler is not None and self._session_ref is not None:
                if hasattr(self._session_ref, "off"):
                    with contextlib.suppress(Exception):
                        self._session_ref.off("close", self._close_handler)
                self._close_handler = None

            if self._keepalive_task is not None:
                self._keepalive_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._keepalive_task
                self._keepalive_task = None

            self._restore_audio_output()
            self._session_ref = None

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

            if self._reap_tasks:
                with contextlib.suppress(Exception):
                    await asyncio.gather(*list(self._reap_tasks), return_exceptions=True)
                self._reap_tasks.clear()

            await self._client.aclose()
