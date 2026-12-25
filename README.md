# ICOSIA Plugin for LiveKit Agents (`livekit-plugins-icosia`)

[![CI](https://github.com/icosia-ai/icosia-livekit-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/icosia-ai/icosia-livekit-agent/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/icosia-livekit-agent.svg)](https://pypi.org/project/icosia-livekit-agent/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official [LiveKit Agents 1.x](https://docs.livekit.io/agents/) plugin for **[ICOSIA (ICO-1)](https://icosia.ai)** — real-time interactive AI avatars with full-body motion, 1:1 product demonstrations, and native WebRTC publishing.

- **Website**: [https://icosia.ai](https://icosia.ai)
- **Developer Docs**: [https://developers.icosia.ai](https://developers.icosia.ai)
- **API Keys Console**: [https://console.icosia.ai/platform/keys](https://console.icosia.ai/platform/keys)

---

## Architecture

`icosia.AvatarSession` attaches to your LiveKit `AgentSession` as a custom `AudioOutput` sink and connects ICO-1 directly into your LiveKit room via ICOSIA's native **BYO LiveKit** output:

```mermaid
flowchart LR
  User["Viewer / User (LiveKit Room)"] <-->|"WebRTC Audio/Video"| LK["Your LiveKit Room"]
  LK -->|"User Audio"| Agent["LiveKit AgentSession (VAD + STT + LLM + TTS)"]
  Agent -->|"TTS AudioFrames"| Plugin["livekit-plugins-icosia (24kHz PCM16 + Barge-in)"]
  Plugin -->|"icosia.v1 WebSocket"| ICO["ICOSIA ICO-1 Real-Time Renderer"]
  ICO -->|"Native BYO LiveKit Publisher: Video, Audio, ico.subtitle"| LK
```

### Key Capabilities

- **Drop-in `AvatarSession`**: Connects your LiveKit Agents 1.x voice pipeline (OpenAI, Deepgram, Cartesia, ElevenLabs, Gemini, etc.) directly to an ICOSIA ICO-1 avatar.
- **Automatic Audio Resampling**: Converts any TTS sample rate & channel layout (16 kHz / 24 kHz / 48 kHz, mono or stereo) into ICOSIA's exact **24 kHz, 16-bit signed little-endian mono PCM** format.
- **Instant Barge-In**: Maps LiveKit's `clear_buffer()` directly to `intervene.interrupt` (`mode: "hard"`) so the avatar stops speaking cleanly when the user interrupts.
- **Live Commerce & Gesture Control**: Trigger gesture presets (`wave`, `nod`), 1:1 product showcases (`pr_...`), pose keyframes (`kf_...`), and conversational states (`listening`, `thinking`, `excited`) straight from `@function_tool` calls.
- **Automatic Keepalive & Teardown**: Sends periodic session keepalives and cleanly closes the WebSocket + calls `DELETE /v1/sessions/{id}` on `aclose()`.

---

## Installation

Install from PyPI:

```bash
pip install icosia-livekit-agent
```

Or install directly from GitHub:

```bash
pip install "git+https://github.com/icosia-ai/icosia-livekit-agent.git"
```

Or clone and install in editable mode for development:

```bash
git clone https://github.com/icosia-ai/icosia-livekit-agent.git
cd icosia-livekit-agent
pip install -e .
```

For the voice assistant example, also install your preferred STT/LLM/TTS/VAD plugins:

```bash
pip install livekit-plugins-openai livekit-plugins-silero
```

---

## Quick Start (LiveKit Agents 1.x)

Set your environment variables:

```bash
export LIVEKIT_URL="wss://your-project.livekit.cloud"
export LIVEKIT_API_KEY="your_livekit_api_key"
export LIVEKIT_API_SECRET="your_livekit_api_secret"
export OPENAI_API_KEY="your_openai_api_key"
export ICOSIA_API_KEY="ik_test_your_icosia_key"
```

Attach `icosia.AvatarSession` to your `AgentSession`:

```python
from livekit.agents import Agent, AgentSession, JobContext
from livekit.plugins import icosia, openai, silero


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    avatar = icosia.AvatarSession(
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
        await session.start(agent=Agent(instructions="You are a helpful AI host."), room=ctx.room)
        await avatar.start(session, room=ctx.room)
    finally:
        await avatar.aclose()
```

See the full runnable example with `@function_tool` gestures and product showcases in [examples/voice_assistant.py](examples/voice_assistant.py), or try the standalone 25-line Python quickstart (no LiveKit required) in [examples/standalone_quickstart.py](examples/standalone_quickstart.py).

---

## Development & Testing

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
mypy livekit tests
pytest -v
```

All tests run locally against a deterministic in-process mock ICOSIA HTTP + `icosia.v1` WebSocket server (no external credentials required).

## Related

- **[icosia-mcp](https://github.com/icosia-ai/icosia-mcp)** — Official Model Context Protocol (MCP) server and TypeScript SDK for Claude Desktop, Cursor, Windsurf, and Node 20+ agents.

---

## License

MIT © [ICOSIA](https://icosia.ai)
