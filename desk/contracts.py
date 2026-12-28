"""Desk's audio seam: 20 ms per frame, 48 kHz mono signed 16-bit little endian."""

from collections.abc import Callable
from typing import Protocol

RATE = 48_000
SAMPLES = 960
FRAME_BYTES = 2 * SAMPLES
SILENCE = bytes(FRAME_BYTES)


class DeskError(Exception):
    """Only fixed, user-safe diagnostics; no provider bodies, URLs, secrets or text."""


class Audio(Protocol):
    async def read(self) -> bytes:
        """One realtime input frame. Fail closed on device loss."""
        ...

    async def write(self, frame: bytes, *, chirp: bool = False) -> None:
        """Enqueue one frame, selecting the cue channel only for local status tones."""
        ...

    async def drain(self) -> None:
        """Wait for queued audio to play out."""
        ...

    async def flush(self) -> None:
        """Immediately drop queued output."""
        ...

    async def discard_input(self) -> None:
        """No pending mic frames from the previous state may be read."""
        ...


class Ask(Protocol):
    async def __call__(self, text: str, *, voice_context: str = "") -> str: ...


Emit = Callable[[str], None]  # Lifecycle labels only, never text or audio.
