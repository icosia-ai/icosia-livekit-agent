from __future__ import annotations

from array import array

from livekit import rtc
from livekit.plugins.icosia.audio import (
    ICOSIA_SAMPLE_RATE,
    Pcm24kMonoResampler,
    downmix_int16_to_mono,
)


def _make_frame(
    sample_rate: int, num_channels: int, samples_per_channel: int, value: int = 1000
) -> rtc.AudioFrame:
    arr = array("h", [value] * (samples_per_channel * num_channels))
    return rtc.AudioFrame(
        data=arr.tobytes(),
        sample_rate=sample_rate,
        num_channels=num_channels,
        samples_per_channel=samples_per_channel,
    )


def test_downmix_stereo_to_mono() -> None:
    # Interleaved stereo: (1000, 3000) -> 2000, (-400, 400) -> 0
    stereo = array("h", [1000, 3000, -400, 400]).tobytes()
    mono_bytes = downmix_int16_to_mono(stereo, num_channels=2)
    mono = array("h")
    mono.frombytes(mono_bytes)
    assert list(mono) == [2000, 0]


def test_resampler_passthrough_at_24khz_mono() -> None:
    resampler = Pcm24kMonoResampler()
    frame = _make_frame(ICOSIA_SAMPLE_RATE, 1, 480, value=1234)
    out = resampler.push(frame)
    assert len(out) == 480 * 2
    assert resampler.flush() == b""


def test_resampler_converts_48khz_stereo_to_24khz_mono() -> None:
    resampler = Pcm24kMonoResampler()
    frame = _make_frame(48_000, 2, 960, value=2000)  # 20ms stereo @ 48kHz
    out = resampler.push(frame) + resampler.flush()
    assert len(out) > 0
    assert len(out) % 2 == 0
    # 20ms @ 24kHz mono int16le is ~960 bytes (480 samples)
    assert 700 <= len(out) <= 1200


def test_resampler_converts_16khz_mono_to_24khz_mono() -> None:
    resampler = Pcm24kMonoResampler()
    frame = _make_frame(16_000, 1, 320, value=1500)  # 20ms mono @ 16kHz
    out = resampler.push(frame) + resampler.flush()
    assert len(out) > 0
    assert len(out) % 2 == 0
    assert 700 <= len(out) <= 1200
