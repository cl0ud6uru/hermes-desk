"""Render a fixed Piper sample or rising tone. No network, mic or model API code."""

import asyncio
import io
import os
import subprocess
import sys
import threading
import wave
from pathlib import Path

from .contracts import FRAME_BYTES, RATE, DeskError
from .dell import DellSpeaker, _probe
from .preferences import ROOT, Settings, load_voice

CHIRP = "chirp"
SAMPLES = {
    "hello": "Hello. This is how I sound on your Dell speaker.",
    "count": "One, two, three. Is this a comfortable volume?",
    "long": "The sun is out, the coffee is ready, and the first songbirds are singing in the garden.",
}


def hardware():
    """Read kernel metadata, never open the microphone or even its device node."""
    card, identity, _ = _probe(speaker=True)
    if identity is None:
        return False, "unknown"
    base = Path(f"/proc/asound/card{card}")
    try:
        mic = (base / "pcm0c/sub0/status").read_text().strip()
        speaker = (base / "pcm0p/sub0/status").read_text().strip()
        return speaker == "closed", "closed" if mic == "closed" else "active"
    except OSError:
        return False, "unknown"


def render(settings, sample):
    from .chained import _decode

    voice = load_voice(settings)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        voice.synthesize_wav(SAMPLES[sample], wav)
    pcm = _decode(bytearray(buf.getvalue()), "wav")
    if not FRAME_BYTES < len(pcm) <= 2 * RATE * 12:
        raise DeskError("Invalid sample length.")
    return pcm


async def output(settings, sample):
    chirp = sample == CHIRP
    gain = settings.chirp_gain if chirp else settings.gain
    if not gain or (not chirp and sample not in SAMPLES):
        raise ValueError
    if chirp:
        from .sound import chirp_pcm

        pcm = chirp_pcm()
    else:
        pcm = render(settings, sample)
    if hardware() != (True, "closed"):
        raise DeskError("Audio busy.")
    async with asyncio.timeout(14), DellSpeaker(gain=gain) as speaker:
        for i in range(0, len(pcm), FRAME_BYTES):
            await speaker.write(pcm[i : i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0"))
            if i == FRAME_BYTES * 3:
                print("playing", flush=True)
        await speaker.drain()


def play(settings, sample, cancel, playing):
    """One fixed executable, no shell, no inherited credentials or free text. Bound even native hangs."""
    args = [
        sys.executable,
        "-B",
        "-m",
        "desk.audition",
        str(settings.volume),
        settings.voice,
        str(settings.speed),
        str(settings.chirp_volume),
        sample,
    ]
    if cancel.is_set():
        return False
    with subprocess.Popen(
        args,
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "HOME": str(ROOT / ".local/panel"),
            "OMP_NUM_THREADS": "2",
        },
    ) as proc:

        def guard():
            for _ in range(360):
                if proc.poll() is not None:
                    return
                if cancel.wait(0.05):
                    break
            if proc.poll() is None:
                proc.kill()

        watchdog = threading.Thread(target=guard, daemon=True)
        watchdog.start()
        try:
            first = proc.stdout.readline(24)
            if first == b"playing\n":
                playing()
            return proc.wait() == 0 and first == b"playing\n"
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            watchdog.join(0.3)


def main():
    if os.geteuid() == 0:
        return 2
    try:
        vol, voice, speed, chirp, sample = sys.argv[1:]
        asyncio.run(output(Settings(int(vol), voice, int(speed), int(chirp)), sample))
    except Exception:  # noqa: BLE001 - no provider or device errors on stdout
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
