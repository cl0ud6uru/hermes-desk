"""No room audio: synthetic sysfs, scripted PCM calls, and ALSA's software null only."""

import asyncio
import ctypes as ct
import errno
import os
import stat
from collections import deque
from pathlib import PurePosixPath
from types import SimpleNamespace

import numpy as np
import pytest

from desk import dell
from desk.contracts import FRAME_BYTES, RATE, SAMPLES, SILENCE, DeskError


class Calls:
    def __init__(self):
        self.opens, self.params, self.dropped, self.prepared, self.closed = [], [], [], [], []
        self.reads, self.writes, self.drains = deque(), deque(), deque()
        self.output = bytearray()
        self.input = np.array([[32767, 32767], [-32768, -32768], [120, -40]], "<i2")
        self.stall = False

    def snd_pcm_open(self, ptr, name, stream, mode):
        self.opens.append((name, stream, mode))
        ct.cast(ptr, ct.POINTER(ct.c_void_p))[0] = stream + 1
        return 0

    def snd_pcm_set_params(self, handle, *params):
        self.params.append(params)
        return 0

    def snd_pcm_close(self, handle):
        self.closed.append(handle.value)
        return 0

    def snd_pcm_prepare(self, handle):
        self.prepared.append(handle.value)
        return 0

    def snd_pcm_drop(self, handle):
        self.dropped.append(handle.value)
        return 0

    def _next(self, queue, default):
        return queue.popleft() if queue else (-errno.EAGAIN if self.stall else default)

    def snd_pcm_start(self, handle):
        return 0

    def snd_pcm_state(self, handle):
        return 5

    def snd_pcm_drain(self, handle):
        return self._next(self.drains, 0)

    def snd_pcm_readi(self, handle, addr, count):
        n = self._next(self.reads, count)
        if n > 0:
            raw = np.resize(self.input, (n, 2)).tobytes()
            ct.memmove(addr, raw, len(raw))
        return n

    def snd_pcm_writei(self, handle, addr, count):
        n = self._next(self.writes, count)
        if n > 0:
            self.output.extend(ct.string_at(addr, 4 * n))
        return n


@pytest.fixture
def hw(monkeypatch):
    files, cards = {}, []

    class Path(PurePosixPath):
        def glob(self, pattern):
            return (c for c in cards if c.match(pattern))

        def resolve(self, strict=True):
            return files[self]

        def read_text(self, **kwargs):
            if self not in files:
                raise FileNotFoundError("private path")
            return files[self] + "\n"

        def stat(self, **kwargs):
            return SimpleNamespace(
                st_ino=files.get(self, 42),
                st_mode=stat.S_IFCHR,
                st_rdev=os.makedev(116, 1 if self.name.endswith("c") else 2),
            )

    root = Path("/sys/class/sound")

    def add(index=7, vendor="413c", product="81e3", card_id="MH3021P"):
        card = root / f"card{index}"
        cards.append(card)
        usb = Path("/sys/devices/usb1") / str(index)
        files[card / "device"] = usb / "interface"
        files[usb / "idVendor"], files[usb / "idProduct"] = vendor, product
        files[card / "id"] = card_id
        for i, direction in enumerate("cp", 1):
            files[root / f"pcmC{index}D0{direction}" / "dev"] = f"116:{i}"
        return usb

    calls = Calls()
    monkeypatch.setattr(dell, "_SYS", root)
    monkeypatch.setattr(dell, "_DEV", Path("/dev/snd"))
    monkeypatch.setattr(dell, "_alsa", lambda: calls)
    monkeypatch.setattr(os, "access", lambda path, mode: True)
    return SimpleNamespace(calls=calls, add=add, files=files, root=root)


@pytest.mark.parametrize("case", ["absent", "vendor", "product", "card", "duplicate", "hub", "swapped"])
async def test_no_fallback_or_probe_open(hw, case):
    if case == "vendor":
        hw.add(vendor="0000")
    elif case == "product":
        hw.add(product="0000")
    elif case == "card":
        hw.add(card_id="different")
    elif case == "duplicate":
        hw.add()
        hw.add(9)
    elif case == "hub":
        parent = hw.add(vendor="0000").parent
        hw.files[parent / "idVendor"], hw.files[parent / "idProduct"] = "413c", "81e3"
    elif case == "swapped":
        hw.add()
        hw.files[hw.root / "pcmC7D0p/dev"] = "116:1"
    result = dell.inspect_device()
    assert result["accessible"] is False and result["reason"]
    with pytest.raises(DeskError):
        async with dell.DellAudio():
            pytest.fail("untrusted device accepted")
    assert not hw.calls.opens


async def test_speaker_only_cannot_capture_and_needs_no_capture_permission(hw, monkeypatch):
    hw.add()
    monkeypatch.setattr(os, "access", lambda path, mode: path.name.endswith("p"))
    async with dell.DellSpeaker() as audio:
        assert hw.calls.opens == [(b"hw:7,0", 0, 1)]
        with pytest.raises(DeskError):
            await audio.read()
        await audio.write(b"\xff\x7f" * SAMPLES)
        await audio.drain()
        assert np.max(np.frombuffer(hw.calls.output, "<i2")) == int(32767 * 0.03)
    assert hw.calls.closed == [1]


async def test_speaker_only_checks_identity_after_open(hw, monkeypatch):
    usb = hw.add()
    original = hw.calls.snd_pcm_open

    def swap(*args):
        result = original(*args)
        hw.files[usb] = 700
        return result

    monkeypatch.setattr(hw.calls, "snd_pcm_open", swap)
    with pytest.raises(DeskError):
        async with dell.DellSpeaker():
            pytest.fail("swapped")
    assert hw.calls.closed == [1]


async def test_metadata_only_and_permissions(hw, monkeypatch):
    hw.add(0, vendor="0000")
    hw.add()
    assert dell.inspect_device() == {"present": True, "accessible": True, "card": 7, "reason": "ready"}
    monkeypatch.setattr(os, "access", lambda path, mode: not path.name.endswith("c"))
    status = dell.inspect_device()
    assert status["present"] and not status["accessible"] and status["card"] == 7
    with pytest.raises(DeskError):
        async with dell.DellAudio():
            pytest.fail("inaccessible device accepted")
    assert not hw.calls.opens


@pytest.mark.parametrize("when", [1, 2])
async def test_rechecks_identity_between_opens_and_after_both(hw, monkeypatch, when):
    usb = hw.add()
    original = hw.calls.snd_pcm_open

    def swap(*args):
        if len(hw.calls.opens) + 1 == when:
            hw.files[usb] = hw.files.get(usb, 42) + 1
        return original(*args)

    monkeypatch.setattr(hw.calls, "snd_pcm_open", swap)
    with pytest.raises(DeskError):
        async with dell.DellAudio():
            pytest.fail("changed identity")
    assert len(hw.calls.opens) == len(hw.calls.closed) == when


async def test_missing_pcm_metadata_is_sanitized(hw):
    hw.add()
    del hw.files[hw.root / "pcmC7D0p/dev"]
    assert dell.inspect_device()["reason"] == "metadata unavailable"
    with pytest.raises(DeskError, match=r"^Dell audio: metadata unavailable\.$"):
        async with dell.DellAudio():
            pytest.fail("missing PCM endpoint")
    assert not hw.calls.opens


async def test_busy_playback_closes_only_the_acquired_handle(hw, monkeypatch):
    hw.add()
    original = hw.calls.snd_pcm_open

    def busy(ptr, name, stream, mode):
        return original(ptr, name, stream, mode) if stream else -errno.EBUSY

    monkeypatch.setattr(hw.calls, "snd_pcm_open", busy)
    with pytest.raises(DeskError):
        async with dell.DellAudio():
            pytest.fail("playback busy")
    assert hw.calls.closed == [2]


async def test_partial_open_failure_closes_both(hw, monkeypatch):
    hw.add()
    codes = iter([0, -errno.EINVAL])
    monkeypatch.setattr(hw.calls, "snd_pcm_set_params", lambda *a: next(codes))
    with pytest.raises(DeskError):
        async with dell.DellAudio():
            pytest.fail("invalid hardware format")
    assert sorted(hw.calls.closed) == [1, 2]


async def test_exact_stereo_conversion_partial_io_recovery_and_lifecycle(hw):
    hw.add()
    c = hw.calls
    c.reads.extend([0, -errno.EAGAIN, 1, -errno.EPIPE, 3])
    c.writes.extend([1, -errno.EINTR, -errno.ESTRPIPE, 4, 0])
    c.drains.extend([-errno.EAGAIN, 0])
    async with dell.DellAudio() as audio:
        assert sorted(c.opens) == [(b"hw:7,0", 0, 1), (b"hw:7,0", 1, 1)]
        assert len(c.params) == 2 and all(p[:5] == (2, 3, 2, RATE, 0) for p in c.params)
        frame = await audio.read()
        assert frame == np.resize(np.array([32767, -32768, 40], "<i2"), SAMPLES).tobytes()
        await audio.write(frame)
        expected = np.resize(np.array([983, -983, 1], "<i2"), SAMPLES).repeat(2)
        assert c.output == expected.tobytes()
        await audio.drain()
        await audio.flush()
        await audio.discard_input()
        assert not c.drains and sorted(c.dropped) == [1, 2]
        assert c.prepared.count(1) >= 3 and c.prepared.count(2) >= 2
    assert sorted(c.closed) == [1, 2]
    with pytest.raises(DeskError):
        await audio.read()


async def test_nonblocking_drain_can_complete_in_setup_despite_eagain(hw, monkeypatch):
    hw.add()
    monkeypatch.setattr(dell, "_TIMEOUT", 0.05)
    calls = hw.calls
    calls.stall = True
    states = iter([5, 5, 1])
    monkeypatch.setattr(calls, "snd_pcm_state", lambda h: next(states, 1))
    async with dell.DellAudio() as audio:
        await audio.drain()
        assert calls.prepared == [1]


async def test_stereo_capture_starts_on_first_read_and_after_overrun_or_reset(hw, monkeypatch):
    hw.add()
    c = hw.calls
    started = []

    def begin(handle):
        started.append(handle.value)
        return 0

    monkeypatch.setattr(c, "snd_pcm_start", begin, raising=False)
    c.reads.append(-errno.EPIPE)
    async with dell.DellAudio() as audio:
        assert not started
        await audio.read()
        await audio.read()
        await audio.discard_input()
        assert started == [2, 2]
        await audio.read()
        assert started == [2, 2, 2]


async def test_gain_cap_and_frame_validation(hw):
    hw.add()
    for gain in (float("nan"), float("inf"), -0.1):
        with pytest.raises(DeskError):
            dell.DellAudio(gain)
    async with dell.DellAudio(10.0) as audio:
        for bad in (b"", SILENCE[:-1], SILENCE + b"\0"):
            with pytest.raises(DeskError):
                await audio.write(bad)
        await audio.write(b"\x00\x40" * SAMPLES)
        assert hw.calls.output == b"\x00\x20" * (SAMPLES * 2)


@pytest.mark.parametrize("voice,chirp", [(0.04, 0.01), (0.01, 0.12), (0.5, 0.04), (0.04, 0.5)])
async def test_chirps_and_speech_have_independent_pcm_gains(hw, voice, chirp):
    from desk.sound import chirp_pcm, cue

    hw.add()
    frame = np.full(SAMPLES, 12000, dtype="<i2").tobytes()

    def stereo(pcm, level):
        return (np.frombuffer(pcm, dtype="<i2") * level).astype("<i2").repeat(2).tobytes()

    async with dell.DellAudio(gain=voice, chirp_gain=chirp) as audio:
        await audio.write(frame)
        await cue(audio)
        await audio.write(frame)
        await cue(audio, down=True)
        await audio.write(frame)
    speech = stereo(frame, voice)
    up, down = (stereo(chirp_pcm(down=d), chirp) for d in (False, True))
    assert up != down and any(up) and any(down)
    assert hw.calls.output == speech + up + speech + down + speech


async def test_chirp_gain_validation_and_legacy_default(hw):
    hw.add()
    for bad in (float("nan"), float("inf"), -0.1):
        with pytest.raises(DeskError):
            dell.DellAudio(chirp_gain=bad)
    for kwargs in ({"gain": 0.25}, {"gain": 0.01, "chirp_gain": 20}):
        async with dell.DellAudio(**kwargs) as audio:
            await audio.write(b"\x00\x40" * SAMPLES, chirp=True)
    assert hw.calls.output == (b"\x00\x10" * (SAMPLES * 2)) + b"\x00\x20" * (SAMPLES * 2)


@pytest.mark.parametrize("method", ["read", "write", "drain"])
async def test_bounded_stall_fails_closed(hw, method, monkeypatch):
    hw.add()
    hw.calls.stall = True
    monkeypatch.setattr(dell, "_TIMEOUT", 0.025)
    async with asyncio.timeout(1), dell.DellAudio() as audio:
        with pytest.raises(DeskError):
            await getattr(audio, method)(*([SILENCE] if method == "write" else []))
        assert sorted(hw.calls.closed) == [1, 2]
    assert len(hw.calls.closed) == 2


async def test_disconnect_and_failed_recovery(hw, monkeypatch):
    hw.add()
    monkeypatch.setattr(hw.calls, "snd_pcm_prepare", lambda handle: -errno.ENODEV)
    for code in (-errno.ENODEV, -errno.EPIPE):
        hw.calls.reads.append(code)
        async with dell.DellAudio() as audio:
            with pytest.raises(DeskError):
                await audio.read()
            with pytest.raises(DeskError):
                await audio.write(SILENCE)
    assert len(hw.calls.closed) == 4 and not hw.calls.output


async def test_reset_during_pending_io_cannot_leak_old_audio(hw):
    hw.add()
    c = hw.calls
    c.reads.extend([1, -errno.EAGAIN])
    c.writes.extend([1, -errno.EAGAIN])
    async with dell.DellAudio() as audio:
        reading = asyncio.create_task(audio.read())
        writing = asyncio.create_task(audio.write(b"\xff\x7f" * SAMPLES))
        await asyncio.sleep(0)
        assert not c.reads and not c.writes
        await audio.flush()
        await audio.discard_input()
        c.input.fill(0)
        assert await reading == SILENCE
        await writing
        assert len(c.output) == 4


async def test_cancel_and_close_with_pending_io(hw):
    hw.add()
    hw.calls.stall = True
    async with dell.DellAudio() as audio:
        reading = asyncio.create_task(audio.read())
        draining = asyncio.create_task(audio.drain())
        await asyncio.sleep(0)
        draining.cancel()
        with pytest.raises(asyncio.CancelledError):
            await draining
        assert hw.calls.dropped == [1] and hw.calls.prepared == [1]
        hw.calls.stall = False
        await audio.write(SILENCE)
    with pytest.raises(DeskError):
        await reading
    assert sorted(hw.calls.closed) == [1, 2]


async def test_real_alsa_software_null_only(monkeypatch):
    lib = dell._alsa()
    open_pcm = lib.snd_pcm_open

    def null_only(ptr, name, stream, mode):
        assert name == b"null"
        return open_pcm(ptr, name, stream, mode)

    monkeypatch.setattr(lib, "snd_pcm_open", null_only)
    monkeypatch.setattr(dell, "_alsa", lambda: lib)
    monkeypatch.setattr(dell, "_target", lambda: (b"null", 0))
    async with asyncio.timeout(2), dell.DellAudio() as audio:
        assert len(await audio.read()) == FRAME_BYTES
        await audio.write(SILENCE)
        await audio.drain()
        await audio.write(SILENCE)
        await audio.flush()
        await audio.discard_input()
        assert len(await audio.read()) == FRAME_BYTES


@pytest.mark.asyncio
async def test_standby_reserves_only_mic_and_reloads_levels(hw):
    from desk.preferences import Settings

    hw.add()
    async with dell.DellAudio(standby=True) as audio:
        assert [o[1] for o in hw.calls.opens] == [1]
        for level in (10, 6):
            audio.begin_call(Settings(volume=level, chirp_volume=4))
            assert audio._gain == level / 100 and audio._chirp_gain == 0.04
            audio.end_call()
            assert audio._input is not None and audio._output is None
        with pytest.raises(DeskError):
            audio.begin_call(Settings(chirp_volume=0))
    assert hw.calls.closed == [1, 1, 2]
