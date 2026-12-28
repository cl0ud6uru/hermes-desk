"""Short, nonverbal audio cues. Drain output before admitting any input."""

from functools import lru_cache

import numpy as np

from .contracts import FRAME_BYTES, RATE, SAMPLES, Audio


@lru_cache(maxsize=2)
def chirp_pcm(*, down: bool = False) -> bytes:
    """The same unscaled tone for the speaker-only preview and the live cue."""
    t = np.arange(SAMPLES * 7) / RATE
    f = 840 - 1400 * t if down else 590 + 1700 * t
    wave = np.sin(2 * np.pi * t * f) * np.sin(np.pi * t / t[-1]) ** 2
    return (wave * 8400).astype("<i2").tobytes()


async def cue(audio: Audio, *, down: bool = False) -> None:
    data = chirp_pcm(down=down)
    for i in range(0, len(data), FRAME_BYTES):
        await audio.write(data[i : i + FRAME_BYTES], chirp=True)
    await audio.drain()
    await audio.discard_input()
