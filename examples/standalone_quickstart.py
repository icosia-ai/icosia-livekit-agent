"""Standalone 25-line Python quickstart for the ICOSIA ICO-1 API (no LiveKit required).

Usage:
    ICOSIA_API_KEY=ik_test_your_key python examples/standalone_quickstart.py
"""

from __future__ import annotations

import asyncio

from livekit.plugins.icosia import IcosiaAPIClient, IcosiaRealtimeController


async def main() -> None:
    client = IcosiaAPIClient()
    session = await client.create_session(quality="720p")
    ctrl = IcosiaRealtimeController(client, session.id)
    try:
        avatars = await client.list_avatars()
        avatar_id = next(a["id"] for a in avatars if a.get("status") == "ready")
        ready = await ctrl.start_avatar(avatar_id=avatar_id, profile="interactive_stream")
        print(f"Live on air: session={session.id} avatar={ready.avatar} fps={ready.fps}")
        await ctrl.send_command(
            {"event": "drive.speech.text", "text": "Hello from ICOSIA ICO-1!", "when": "now"},
            wait_for="done",
        )
    finally:
        await ctrl.aclose()
        await client.end_session(session.id)
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
