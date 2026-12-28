"""Direct, nonblocking MH3021P PCM. Never route room audio through a default device."""

import asyncio
import ctypes as ct
import errno
import math
import os
import stat
from pathlib import Path
from typing import Self

import numpy as np

from .contracts import FRAME_BYTES, RATE, SAMPLES, DeskError

_SYS = Path("/sys/class/sound")
_DEV = Path("/dev/snd")
_TIMEOUT = 0.5
_FAILED = "Dell audio unavailable."


def _matches():
    for card in _SYS.glob("card[0-9]*"):
        device = (card / "device").resolve(strict=True)
        for usb in (device, *device.parents):
            if usb == Path("/sys"):
                break
            try:
                vendor = (usb / "idVendor").read_text().strip()
            except FileNotFoundError:
                continue
            if vendor == "413c" and (usb / "idProduct").read_text().strip() == "81e3":
                yield card, usb
            break  # Only the nearest USB device counts, not a parent hub.


def _probe(*, speaker=False):
    number = None
    try:
        matches = list(_matches())
        if len(matches) != 1:
            return None, None, "ambiguous" if matches else "missing"
        card, usb = matches[0]
        if (card / "id").read_text().strip() != "MH3021P":
            return None, None, "identity mismatch"
        number = int(card.name[4:])
        identity = (usb, usb.stat().st_ino, card.stat().st_ino)
        directions = (("p", os.W_OK),) if speaker else (("c", os.R_OK), ("p", os.W_OK))
        for direction, access in directions:
            name = f"pcmC{number}D0{direction}"
            node = _DEV / name
            info = node.stat(follow_symlinks=False)
            dev = f"{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}"
            if not stat.S_ISCHR(info.st_mode) or dev != (_SYS / name / "dev").read_text().strip():
                return number, None, "PCM mismatch"
            if not os.access(node, access):
                return number, None, "permission denied"
        return number, identity, "ready"
    except (OSError, RuntimeError, ValueError):
        return number, None, "metadata unavailable"


def inspect_device() -> dict:
    """Check identity and node permissions only. Does not even load libasound."""
    card, identity, reason = _probe()
    return {
        "present": card is not None,
        "accessible": identity is not None,
        "card": card,
        "reason": reason,
    }


def _target(*, speaker=False):
    card, identity, reason = _probe(speaker=speaker)
    if identity is None:
        raise DeskError(f"Dell audio: {reason}.")
    return f"hw:{card},0".encode("ascii"), identity


def _alsa():
    pcm, int_t, uint = ct.c_void_p, ct.c_int, ct.c_uint
    try:
        lib = ct.CDLL("libasound.so.2")
        lib.snd_pcm_open.argtypes = [ct.POINTER(pcm), ct.c_char_p, int_t, int_t]
        lib.snd_pcm_set_params.argtypes = [pcm, int_t, int_t, uint, uint, int_t, uint]
        for fn in (
            lib.snd_pcm_drop,
            lib.snd_pcm_prepare,
            lib.snd_pcm_drain,
            lib.snd_pcm_close,
            lib.snd_pcm_state,
            lib.snd_pcm_start,
        ):
            fn.argtypes = [pcm]
        for fn in (lib.snd_pcm_readi, lib.snd_pcm_writei):
            fn.argtypes = [pcm, ct.c_void_p, ct.c_ulong]
            fn.restype = ct.c_long
        return lib
    except (OSError, AttributeError):
        raise DeskError("ALSA unavailable.") from None


def _check(result):
    if result < 0:
        raise DeskError(_FAILED)


class _Stream:
    def __init__(self, lib, name: bytes, *, capture: bool):
        self.lib = lib
        self.capture = capture
        self.needs_start = capture
        self.io = lib.snd_pcm_readi if capture else lib.snd_pcm_writei
        self.lock = asyncio.Lock()
        self.epoch = 0
        self.handle = ct.c_void_p()
        # ALSA playback=0, capture=1, NONBLOCK=1. Both USB endpoints are stereo.
        _check(lib.snd_pcm_open(ct.byref(self.handle), name, int(capture), 1))
        try:
            # S16_LE, RW_INTERLEAVED, 2 channels, no resampling, 60 ms target buffer.
            _check(lib.snd_pcm_set_params(self.handle, 2, 3, 2, RATE, 0, 60_000))
        except BaseException:
            lib.snd_pcm_close(self.handle)
            raise

    def close(self):
        handle, self.handle = self.handle, None
        if handle:
            self.lib.snd_pcm_drop(handle)
            self.lib.snd_pcm_close(handle)

    def reset(self):
        # Invalidate even an in-flight short transfer, without waiting behind a drain.
        self.epoch += 1
        _check(self.lib.snd_pcm_drop(self.handle))
        _check(self.lib.snd_pcm_prepare(self.handle))
        self.needs_start = self.capture

    async def transfer(self, data: np.ndarray | None):
        """Transfer one stereo frame, or drain playback when data is None."""
        epoch, offset = self.epoch, 0
        async with asyncio.timeout(_TIMEOUT), self.lock:
            while offset < SAMPLES:
                if not self.handle:
                    raise DeskError(_FAILED)
                if epoch != self.epoch:
                    if not self.capture:
                        return
                    epoch, offset = self.epoch, 0
                # The USB driver uses a 2880-frame start threshold, higher than one
                # 960-frame read. Start only when the first capture buffer is requested.
                if self.needs_start:
                    _check(self.lib.snd_pcm_start(self.handle))
                    self.needs_start = False
                if data is None:
                    result = self.lib.snd_pcm_drain(self.handle)
                    # Nonblocking hw: drain can still return EAGAIN *after* the
                    # kernel finishes and enters SND_PCM_STATE_SETUP (1).
                    if result == -errno.EAGAIN and self.lib.snd_pcm_state(self.handle) == 1:
                        result = 0
                else:
                    result = self.io(self.handle, data.ctypes.data + 4 * offset, SAMPLES - offset)
                    if 0 < result <= SAMPLES - offset:
                        offset += result
                        continue
                if result in (-errno.EPIPE, -errno.ESTRPIPE) or (data is None and result == 0):
                    # Avoid snd_pcm_recover's potentially blocking suspend/resume loop.
                    _check(self.lib.snd_pcm_prepare(self.handle))
                    if data is None:
                        return
                    if self.capture:
                        self.needs_start = True
                        offset = 0
                elif result not in (0, -errno.EAGAIN, -errno.EINTR):
                    raise DeskError(_FAILED)
                try:
                    await asyncio.sleep(0.002)
                except asyncio.CancelledError:
                    # A cancelled drain can otherwise leave playback stuck in DRAINING.
                    if not self.capture and self.handle and epoch == self.epoch:
                        self.reset()
                    raise


class DellAudio:
    """Async, full-duplex mono audio with bounded backpressure and half-scale output ceiling."""

    def __init__(self, gain: float = 0.03, *, chirp_gain: float | None = None, standby: bool = False):
        self._standby = standby
        self._input = self._output = None
        self._set_gains(gain, chirp_gain)

    def _set_gains(self, gain, chirp_gain):
        if chirp_gain is None:
            chirp_gain = gain
        for level in (gain, chirp_gain):
            if type(level) not in (int, float) or not math.isfinite(level) or level < 0:
                raise DeskError("Invalid Dell audio gain.")
        self._gain = min(gain, 0.5)
        self._chirp_gain = min(chirp_gain, 0.5)

    async def __aenter__(self) -> Self:
        if self._input is not None:
            raise DeskError("Dell audio already open.")
        target = _target()
        lib = _alsa()
        try:
            self._input = _Stream(lib, target[0], capture=True)
            if _target() != target:
                raise DeskError(_FAILED)
            self._identity = target
            if not self._standby:
                self._open_output(lib)
        except BaseException:
            self._close()
            raise
        return self

    def _open_output(self, lib):
        self._output = _Stream(lib, self._identity[0], capture=False)
        if _target() != self._identity:
            self._close()
            raise DeskError(_FAILED)

    def begin_call(self, settings):
        """Only claim playback after local wake, at the latest saved panel levels."""
        if (
            not self._standby
            or self._input is None
            or self._output is not None
            or _target() != self._identity
        ):
            raise DeskError(_FAILED)
        if not settings.volume or not settings.chirp_volume:
            raise DeskError("Desk output is muted. Unmute both voice and chirps before listening.")
        self._set_gains(settings.gain, settings.chirp_gain)
        self._open_output(_alsa())

    def end_call(self):
        if self._standby and self._output is not None:
            self._output.close()
            self._output = None

    def _close(self):
        for stream in (self._input, self._output):
            if stream is not None:
                stream.close()
        self._input = self._output = None

    async def __aexit__(self, *exc) -> None:
        self._close()

    async def _run(self, stream, data=None, *, reset=False):
        if stream is None:
            raise DeskError("Dell audio not open.")
        try:
            if reset:
                stream.reset()
            else:
                await stream.transfer(data)
        except (DeskError, TimeoutError):
            if stream in (self._input, self._output):
                self._close()
            raise DeskError(_FAILED) from None

    async def read(self) -> bytes:
        stereo = np.zeros((SAMPLES, 2), dtype="<i2")
        await self._run(self._input, stereo)
        return (stereo.sum(axis=1, dtype=np.int32) // 2).astype("<i2").tobytes()

    async def write(self, frame: bytes, *, chirp: bool = False) -> None:
        if not isinstance(frame, bytes) or len(frame) != FRAME_BYTES:
            raise DeskError("Invalid Dell audio frame.")
        gain = self._chirp_gain if chirp else self._gain
        mono = np.frombuffer(frame, dtype="<i2")
        await self._run(self._output, (mono * gain).astype("<i2").repeat(2))

    async def drain(self) -> None:
        await self._run(self._output)

    async def flush(self) -> None:
        if not self._standby or self._output is not None:
            await self._run(self._output, reset=True)

    async def discard_input(self) -> None:
        await self._run(self._input, reset=True)


class DellSpeaker(DellAudio):
    """Playback-only path. Never create a capture handle, even during device checks."""

    async def __aenter__(self) -> Self:
        if self._output is not None:
            raise DeskError("Dell speaker already open.")
        target = _target(speaker=True)
        try:
            self._output = _Stream(_alsa(), target[0], capture=False)
            if _target(speaker=True) != target:
                raise DeskError(_FAILED)
        except BaseException:
            self._close()
            raise
        return self
