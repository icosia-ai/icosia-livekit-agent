from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

SessionQuality = Literal["720p", "1080p"]
SessionProfile = Literal["interactive_stream", "buffered_timeline"]
IdleMode = Literal["silent_listen", "script_loop"]
AspectRatio = Literal["9:16", "16:9", "1:1", "3:4", "4:3"]
ConversationalState = Literal[
    "listening",
    "thinking",
    "warm",
    "empathetic",
    "excited",
    "calm",
    "idle",
]
InterruptMode = Literal["hard", "soft"]
CameraMode = Literal["locked", "free"]


@dataclass(slots=True)
class SessionInfo:
    id: str
    state: str
    quality: str = "720p"
    avatar: str | None = None
    stream_token: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionInfo:
        return cls(
            id=str(data.get("id", "")),
            state=str(data.get("state", "")),
            quality=str(data.get("quality", "720p")),
            avatar=data.get("avatar"),
            stream_token=data.get("stream_token"),
            raw=data,
        )


@dataclass(slots=True)
class SessionReadyInfo:
    avatar: str
    resolution: tuple[int, int]
    output: tuple[int, int]
    fps: int
    cut_insert: bool = True
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionReadyInfo:
        res = data.get("resolution") or [720, 1280]
        out = data.get("output") or res
        return cls(
            avatar=str(data.get("avatar", "")),
            resolution=(int(res[0]), int(res[1])),
            output=(int(out[0]), int(out[1])),
            fps=int(data.get("fps", 25)),
            cut_insert=bool(data.get("cut_insert", True)),
            raw=data,
        )


@dataclass(slots=True)
class CommandReceipt:
    id: str
    accepted: dict[str, Any]
    on_air: dict[str, Any] | None = None
    done: dict[str, Any] | None = None
