from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from aiohttp import WSMsgType, web


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: dict[str, Any]


@dataclass
class MockIcosiaServer:
    expected_api_key: str = "ik_test_livekit_mock"
    fail_next_create_429: bool = False
    queue_first_poll: bool = False
    stay_queued: bool = False
    fail_first_command_busy: bool = False
    fail_session_start: bool = False
    hold_speech_done: bool = False

    requests: list[RecordedRequest] = field(default_factory=list)
    ws_json_events: list[dict[str, Any]] = field(default_factory=list)
    ws_audio_by_clip: dict[str, bytearray] = field(default_factory=dict)
    active_sessions: dict[str, dict[str, Any]] = field(default_factory=dict)
    _poll_counts: dict[str, int] = field(default_factory=dict)
    _seq: int = 0
    _runner: web.AppRunner | None = None
    _ws_connections: list[web.WebSocketResponse] = field(default_factory=list)
    base_url: str = ""

    async def start(self) -> str:
        app = web.Application()
        app.router.add_get("/v1/avatars", self._handle_list_avatars)
        app.router.add_get("/v1/avatars/{avatar_id}", self._handle_get_avatar)
        app.router.add_post("/v1/sessions", self._handle_create_session)
        app.router.add_get("/v1/sessions/{session_id}", self._handle_get_session)
        app.router.add_delete("/v1/sessions/{session_id}", self._handle_delete_session)
        app.router.add_post("/v1/sessions/{session_id}/keepalive", self._handle_keepalive)
        app.router.add_get("/v1/sessions/{session_id}/control", self._handle_ws)

        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        sockets = getattr(site._server, "sockets", None)
        assert sockets
        port = sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self.base_url

    async def stop(self) -> None:
        for ws in list(self._ws_connections):
            if not ws.closed:
                await ws.close()
        self._ws_connections.clear()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    def _check_auth(self, request: web.Request) -> web.Response | None:
        if request.headers.get("Authorization") != f"Bearer {self.expected_api_key}":
            return web.json_response(
                {"error": {"code": "unauthorized", "message": "Invalid API key"}},
                status=401,
                headers={"x-request-id": "req_401"},
            )
        return None

    async def _record(self, request: web.Request) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if request.can_read_body:
            raw = await request.text()
            if raw:
                body = json.loads(raw)
        self.requests.append(
            RecordedRequest(
                method=request.method,
                path=request.path,
                headers=dict(request.headers),
                body=body,
            )
        )
        return body

    async def _handle_list_avatars(self, request: web.Request) -> web.Response:
        await self._record(request)
        if err := self._check_auth(request):
            return err
        return web.json_response(
            {
                "avatars": [
                    {
                        "id": "av_livekit_01",
                        "name": "Studio Host",
                        "status": "ready",
                        "lang": "en",
                    }
                ]
            }
        )

    async def _handle_get_avatar(self, request: web.Request) -> web.Response:
        await self._record(request)
        if err := self._check_auth(request):
            return err
        avatar_id = request.match_info["avatar_id"]
        if avatar_id == "av_missing":
            return web.json_response(
                {"error": {"code": "not_found", "message": "Avatar not found"}},
                status=404,
            )
        return web.json_response({"id": avatar_id, "name": "Studio Host", "status": "ready"})

    async def _handle_create_session(self, request: web.Request) -> web.Response:
        await self._record(request)
        if err := self._check_auth(request):
            return err
        if self.fail_next_create_429:
            self.fail_next_create_429 = False
            return web.json_response(
                {"error": {"code": "rate_limited", "message": "Too many requests"}},
                status=429,
                headers={"Retry-After": "0"},
            )
        self._seq += 1
        sid = f"sess_{self._seq}"
        state = "queued" if (self.queue_first_poll or self.stay_queued) else "ready"
        self.active_sessions[sid] = {"id": sid, "state": state, "quality": "720p"}
        return web.json_response(
            {"id": sid, "state": state, "quality": "720p", "stream_token": f"tok_{sid}"},
            status=201,
        )

    async def _handle_get_session(self, request: web.Request) -> web.Response:
        await self._record(request)
        if err := self._check_auth(request):
            return err
        sid = request.match_info["session_id"]
        sess = self.active_sessions.get(sid)
        if not sess:
            return web.json_response(
                {"error": {"code": "not_found", "message": "Session not found"}},
                status=404,
            )
        if sess["state"] == "queued" and not self.stay_queued:
            self._poll_counts[sid] = self._poll_counts.get(sid, 0) + 1
            if self._poll_counts[sid] >= 2:
                sess["state"] = "ready"
        return web.json_response(sess)

    async def _handle_delete_session(self, request: web.Request) -> web.Response:
        await self._record(request)
        if err := self._check_auth(request):
            return err
        sid = request.match_info["session_id"]
        self.active_sessions.pop(sid, None)
        return web.json_response({"id": sid, "state": "ended"})

    async def _handle_keepalive(self, request: web.Request) -> web.Response:
        await self._record(request)
        if err := self._check_auth(request):
            return err
        sid = request.match_info["session_id"]
        return web.json_response({"id": sid, "keepalive": True})

    async def _handle_ws(self, request: web.Request) -> web.StreamResponse:
        if request.headers.get("Authorization") != f"Bearer {self.expected_api_key}":
            return web.Response(status=401, text="Unauthorized")
        protocols = request.headers.get("Sec-WebSocket-Protocol", "")
        if "icosia.v1" not in protocols:
            return web.Response(status=400, text="Missing icosia.v1 subprotocol")

        ws = web.WebSocketResponse(protocols=("icosia.v1",))
        await ws.prepare(request)
        self._ws_connections.append(ws)
        sid = request.match_info["session_id"]
        current_clip_id: str | None = None

        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                if current_clip_id is not None:
                    self.ws_audio_by_clip.setdefault(current_clip_id, bytearray()).extend(msg.data)
                continue
            if msg.type != WSMsgType.TEXT:
                continue

            ev = json.loads(msg.data)
            self.ws_json_events.append(ev)
            kind = ev.get("event")
            cmd_id = str(ev.get("id", ""))

            if kind == "session.start":
                if self.fail_session_start:
                    await ws.send_json(
                        {
                            "event": "error",
                            "id": cmd_id,
                            "code": "init_failed",
                            "message": "Simulated avatar startup failure",
                        }
                    )
                    continue
                refs = ev.get("references") or []
                avatar_id = refs[0].get("asset") if refs else "av_livekit_01"
                if sid in self.active_sessions:
                    self.active_sessions[sid]["state"] = "live"
                    self.active_sessions[sid]["avatar"] = avatar_id
                await ws.send_json(
                    {
                        "event": "session.ready",
                        "avatar": avatar_id,
                        "resolution": "544x960",
                        "output": "720x1280",
                        "fps": 25,
                        "cut_insert": True,
                    }
                )
            elif kind == "session.end":
                await ws.close(code=1000, message=b"ended")
                break
            elif kind == "drive.speech.audio.start":
                current_clip_id = cmd_id
                self.ws_audio_by_clip[cmd_id] = bytearray()
                await ws.send_json({"event": "command.accepted", "id": cmd_id})
            elif kind == "drive.speech.audio.end":
                cid = cmd_id or current_clip_id or ""
                current_clip_id = None
                await ws.send_json({"event": "command.on_air", "id": cid})
                if not self.hold_speech_done:
                    await ws.send_json({"event": "command.done", "id": cid})
            elif kind == "intervene.interrupt":
                current_clip_id = None
                await ws.send_json({"event": "command.accepted", "id": cmd_id})
                await ws.send_json({"event": "command.done", "id": cmd_id})
            else:
                if self.fail_first_command_busy:
                    self.fail_first_command_busy = False
                    await ws.send_json(
                        {
                            "event": "command.rejected",
                            "id": cmd_id,
                            "code": "busy",
                            "message": "Renderer busy",
                        }
                    )
                    continue
                if ev.get("text") == "__REJECT__":
                    await ws.send_json(
                        {
                            "event": "command.rejected",
                            "id": cmd_id,
                            "code": "bad_request",
                            "message": "Bad text",
                        }
                    )
                    continue
                await ws.send_json({"event": "command.accepted", "id": cmd_id})
                await asyncio.sleep(0.005)
                await ws.send_json({"event": "command.on_air", "id": cmd_id})
                await ws.send_json({"event": "command.done", "id": cmd_id})

        return ws
