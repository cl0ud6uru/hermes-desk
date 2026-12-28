"""Post-wake, half-duplex speech. Only Hermes' answer goes to the selected TTS provider."""

import asyncio
import io
import math
import os
import re
from collections import deque
from contextlib import suppress
from functools import lru_cache
from ipaddress import ip_address, ip_network
from itertools import chain
from pathlib import Path

import av
import httpx
import numpy as np
import soxr

from .contracts import FRAME_BYTES, RATE, SAMPLES, Ask, Audio, DeskError, Emit
from .signoff import natural_signoff, normal

_FPS = RATE // SAMPLES
_MAX_UTTERANCE = 20
_MAX_PLAYBACK = 90
_MAX_BYTES = 8 * 1024 * 1024
_MAX_TEXT = 2000
_STOP = {"go to sleep", "stop", "goodbye"}
_WHISPER_MODELS = ("tiny", "tiny.en", "base", "base.en", "small", "small.en")
_PRIVATE = tuple(
    map(
        ip_network,
        ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "::1/128", "fc00::/7"),
    )
)
_ELEVEN_MODELS = (
    "eleven_flash_v2_5",
    "eleven_flash_v2",
    "eleven_turbo_v2_5",
    "eleven_turbo_v2",
    "eleven_multilingual_v2",
    "eleven_v3",
)


def _private_url(url: object) -> bool:
    # Match the entire spelling, not just a parsed hostname. Reject userinfo, zone
    # IDs, escapes, controls, alternate paths and even empty queries/fragments.
    if not isinstance(url, str) or len(url) > 128:
        return False
    match = re.fullmatch(
        r"https?://(localhost|[0-9.]+|\[[0-9a-fA-F:]+\])(?::([0-9]{1,5}))?/v1/audio/speech", url
    )
    if not match:
        return False
    host, port = match.groups()
    if port and not 1 <= int(port) <= 65535:
        return False
    if host == "localhost":
        return True
    try:
        addr = ip_address(host.strip("[]"))
    except ValueError:
        return False
    return any(addr in network for network in _PRIVATE)


def validate_chained(cfg: dict) -> None:
    """Validate the selected provider, without reading credentials or opening a connection."""
    if not isinstance(cfg, dict) or cfg.get("provider") not in ("local", "elevenlabs"):
        raise DeskError("Select a speech synthesis provider.")
    idle = cfg.get("idle_seconds", 30)
    if type(idle) not in (int, float) or not 0 < idle <= 600:
        raise DeskError("Invalid speech idle timeout.")
    if cfg.get("whisper_model", "base") not in _WHISPER_MODELS:
        raise DeskError("Choose a supported offline Whisper model.")
    phrases = cfg.get("stop_phrases", [])
    if (
        not isinstance(phrases, list)
        or len(phrases) > 32
        or not all(isinstance(p, str) and len(p) <= 100 and normal(p) for p in phrases)
    ):
        raise DeskError("Invalid speech stop phrases.")
    if cfg["provider"] == "local":
        if not _private_url(cfg.get("local_url")):
            raise DeskError("Local speech needs a private /v1/audio/speech URL.")
        for key in ("local_voice", "local_model"):
            value = cfg.get(key)
            if not isinstance(value, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value
            ):
                raise DeskError("Invalid local speech voice or model.")
    else:
        voice = cfg.get("elevenlabs_voice_id")
        if not isinstance(voice, str) or not re.fullmatch(r"[A-Za-z0-9]{20}", voice):
            raise DeskError("Invalid ElevenLabs voice ID.")
        if cfg.get("elevenlabs_model") not in _ELEVEN_MODELS:
            raise DeskError("Invalid ElevenLabs speech model.")


def _voiced(frame: bytes) -> bool:
    if not isinstance(frame, bytes) or len(frame) != FRAME_BYTES:
        raise ValueError
    samples = np.frombuffer(frame, dtype="<i2").astype(np.float32)
    return samples @ samples >= SAMPLES * 200**2


async def _listen(audio: Audio, deadline: float) -> bytes | None:
    """Energy gate with 240 ms pre-roll; Silero checks speech before recognition."""
    loop = asyncio.get_running_loop()
    recent = deque(maxlen=12)
    voiced = quiet = 0
    timer = asyncio.timeout_at(deadline)
    try:
        async with timer:
            # Frame budgets also bound fast/buffered audio sources.
            for _ in range(math.ceil((deadline - loop.time()) * _FPS)):
                frame = await audio.read()
                recent.append(frame)
                voiced = voiced + 1 if _voiced(frame) else 0
                if voiced >= 3:
                    break
            else:
                return None
            timer.reschedule(loop.time() + _MAX_UTTERANCE + 1)
            clip = bytearray(b"".join(recent))
            for _ in range(_MAX_UTTERANCE * _FPS - len(recent)):
                frame = await audio.read()
                quiet = 0 if _voiced(frame) else quiet + 1
                clip.extend(frame)
                if quiet >= 35:  # 700 ms end-of-turn pause
                    break
            return bytes(clip)
    except TimeoutError:
        if timer.expired() and voiced < 3:
            return None
        raise


@lru_cache(maxsize=1)
def _load_whisper(model: str):
    from faster_whisper import WhisperModel, download_model

    path = download_model(model, local_files_only=True, use_auth_token=False)
    # faster-whisper 1.2.1 otherwise calls Tokenizer.from_pretrained even in local-only mode.
    if not (Path(path) / "tokenizer.json").is_file():
        raise ValueError
    return WhisperModel(
        path,
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        local_files_only=True,
        use_auth_token=False,
    )


def _transcribe(clip: bytes, model: str) -> str:
    samples = np.frombuffer(clip, dtype="<i2").astype(np.float32) / 32768
    segments, _ = _load_whisper(model).transcribe(
        soxr.resample(samples, RATE, 16000),
        language="en",
        beam_size=1,
        temperature=0.0,
        condition_on_previous_text=False,
        max_new_tokens=160,
        vad_filter=True,
        hotwords="Go to sleep. Stop. Goodbye.",  # Bias short commands, never match substrings.
        vad_parameters={"min_speech_duration_ms": 100},
    )
    # The model is lazy; consume its iterator in the worker, not on the event loop.
    return "".join(segment.text for segment in segments).strip()


def _decode(data: bytearray, fmt: str) -> bytes:
    # Force an audio demuxer. Never autodetect playlists or resolve nested URLs.
    codecs = (
        ("mp3", "mp3float") if fmt == "mp3" else ("pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le")
    )
    options = {
        "protocol_whitelist": "none",
        "codec_whitelist": ",".join(codecs),
        "max_streams": "1",
        "err_detect": "explode",
    }
    pcm = bytearray()
    with av.open(io.BytesIO(data), format=fmt, options=options) as container:
        stream = container.streams.audio[0]
        codec = stream.codec_context
        if codec.name not in codecs:
            raise ValueError
        if not 8000 <= codec.rate <= 96000 or len(codec.layout.channels) not in (1, 2):
            raise ValueError
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        for frame in chain(container.decode(stream), (None,)):
            for output in resampler.resample(frame):
                pcm.extend(output.to_ndarray().astype("<i2", copy=False).tobytes())
                if len(pcm) > _MAX_PLAYBACK * RATE * 2:
                    raise ValueError
    if not pcm:
        raise ValueError
    return bytes(pcm)


async def _synthesize(text: str, cfg: dict, key: str) -> bytes:
    headers = {"Accept-Encoding": "identity"}
    if cfg["provider"] == "local":
        fmt, url = "wav", cfg["local_url"].replace("://localhost", "://127.0.0.1", 1)
        payload = {
            "input": text,
            "voice": cfg["local_voice"],
            "model": cfg["local_model"],
            "response_format": fmt,
        }
    else:
        fmt = "mp3"
        url = (
            "https://api.elevenlabs.io/v1/text-to-speech/"
            f"{cfg['elevenlabs_voice_id']}?output_format=mp3_44100_128"
        )
        headers["xi-api-key"] = key
        payload = {"text": text, "model_id": cfg["elevenlabs_model"]}

    data = bytearray()
    timeout = httpx.Timeout(15, connect=4)
    async with (
        httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=timeout) as client,
        client.stream("POST", url, headers=headers, json=payload) as response,
    ):
        if (
            response.status_code != 200
            or response.headers.get("content-encoding", "identity") != "identity"
        ):
            raise ValueError
        if not 0 <= int(response.headers.get("content-length", 0)) <= _MAX_BYTES:
            raise ValueError
        async for block in response.aiter_bytes():
            if len(data) + len(block) > _MAX_BYTES:
                raise ValueError
            data.extend(block)
    return await asyncio.to_thread(_decode, data, fmt)


async def _play(audio: Audio, pcm: bytes) -> None:
    try:
        async with asyncio.timeout(_MAX_PLAYBACK + 5):
            for offset in range(0, len(pcm), FRAME_BYTES):
                await audio.write(pcm[offset : offset + FRAME_BYTES].ljust(FRAME_BYTES, b"\0"))
            await audio.drain()
    except BaseException:
        with suppress(Exception):
            async with asyncio.timeout(1):
                await audio.flush()
        raise


async def run_chained(audio: Audio, ask: Ask, cfg: dict, emit: Emit) -> str:
    """Listen after wake, never during TTS. The caller owns the chime and overall deadline."""
    validate_chained(cfg)
    cfg = cfg.copy()  # Keep the validated endpoint and provider fixed across awaits.
    key = ""
    if cfg["provider"] == "elevenlabs":
        key = os.environ.get("ELEVENLABS_API_KEY", "")
        if not re.fullmatch(r"[!-~]{1,256}", key):
            raise DeskError("ElevenLabs requires ELEVENLABS_API_KEY.")
    stop = _STOP.union(normal(p) for p in cfg.get("stop_phrases", []))
    loop = asyncio.get_running_loop()
    # Raise *outside* the exception handler so a provider's original exception
    # (which can contain headers or text) is not retained as DeskError.__context__.
    # Cancellation is a BaseException and always propagates.
    with suppress(Exception):
        while True:
            failure = "Speech input failed."
            await audio.discard_input()
            emit("ready")
            deadline = loop.time() + cfg.get("idle_seconds", 30)
            while True:
                failure = "Speech input failed."
                clip = await _listen(audio, deadline)
                if clip is None:
                    return "idle"
                failure = "Local recognition failed. Check the offline Whisper cache."
                async with asyncio.timeout(30):
                    text = await asyncio.to_thread(_transcribe, clip, cfg.get("whisper_model", "base"))
                if len(text) > _MAX_TEXT:
                    raise ValueError
                normalized = normal(text)
                if normalized:
                    break
            if normalized in stop or await asyncio.to_thread(natural_signoff, text):
                return "stopped"
            failure = "Hermes could not provide a spoken answer."
            emit("thinking")
            async with asyncio.timeout(60):
                answer = await ask(text)
            if not isinstance(answer, str) or len(answer) > _MAX_TEXT or not answer.strip():
                raise ValueError
            failure = "Speech synthesis failed."
            async with asyncio.timeout(30):
                pcm = await _synthesize(answer, cfg, key)
            failure = "Speech playback failed."
            emit("speaking")
            await _play(audio, pcm)
    raise DeskError(failure)
