"""LiveKit Agents 1.x Voice Assistant with an ICOSIA (ICO-1) Real-Time AI Avatar.

Prerequisites:
    pip install livekit-plugins-icosia livekit-plugins-openai livekit-plugins-silero

Required environment variables:
    LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET
    OPENAI_API_KEY
    ICOSIA_API_KEY
    ICOSIA_AVATAR_ID (optional; defaults to the first ready avatar)
"""

from __future__ import annotations

import os

from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli, function_tool

from livekit.plugins import icosia, openai, silero


class LiveCommerceHost(Agent):
    def __init__(self, avatar: icosia.AvatarSession) -> None:
        super().__init__(
            instructions=(
                "You are a warm, energetic live-commerce host powered by ICOSIA ICO-1. "
                "Keep answers concise and natural. Use your gesture and product tools when helpful."
            )
        )
        self._avatar = avatar

    @function_tool()
    async def wave_hello(self) -> str:
        """Wave warmly to viewers."""
        await self._avatar.perform(presets=["wave", "warm_smile"])
        return "Waved to viewers."

    @function_tool()
    async def showcase_product(self, product_id: str, description: str = "") -> str:
        """Hold up and demonstrate a registered product (pr_...) on camera."""
        await self._avatar.showcase_product(product_id, text=description or None, hold_windows=2)
        return f"Showcasing product {product_id}."


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    avatar = icosia.AvatarSession(
        avatar_id=os.getenv("ICOSIA_AVATAR_ID"),
        quality="720p",
        profile="interactive_stream",
        idle_mode="silent_listen",
    )

    session = AgentSession(
        vad=silero.VAD.load(),
        stt=openai.STT(),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=openai.TTS(),
    )

    try:
        await avatar.start(session, room=ctx.room)
        await session.start(agent=LiveCommerceHost(avatar), room=ctx.room)
        await session.generate_reply(
            instructions="Greet the viewer warmly and invite them to ask about today's products."
        )
    finally:
        await avatar.aclose()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
