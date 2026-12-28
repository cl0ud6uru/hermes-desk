"""Offline, synthetic tests. No sound card, provider, model download, or Hermes calls."""

import asyncio
import io
import json
import threading
import wave
from itertools import chain
from types import SimpleNamespace
from unittest.mock import AsyncMock

import av
import httpx
import numpy as np
import pytest

from desk import chained
from desk.contracts import FRAME_BYTES, RATE, SAMPLES, SILENCE, DeskError

LOCAL = {
    "provider": "local",
    "local_url": "http://192.168.1.2:8880/v1/audio/speech",
    "local_voice": "af_heart",
    "local_model": "kokoro",
}
ELEVEN = {
    "provider": "elevenlabs",
    "elevenlabs_voice_id": "abcdef0123456789ABCD",
    "elevenlabs_model": "eleven_flash_v2_5",
}
LOUD = np.full(SAMPLES, 1500, dtype="<i2").tobytes()


def wav(samples=500, rate=24000):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((2, 2, rate, 0, "NONE", ""))
        f.writeframes(np.tile(np.array([1000, 3000], dtype="<i2"), samples).tobytes())
    return out.getvalue()


def mp3():
    out = io.BytesIO()
    with av.open(out, "w", format="mp3") as container:
        stream = container.add_stream("mp3", rate=44100)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(
            np.full((1, 4410), 1200, np.int16), format="s16", layout="mono"
        )
        frame.sample_rate = 44100
        for packet in (*stream.encode(frame), *stream.encode(None)):
            container.mux(packet)
    return out.getvalue()


class Audio:
    def __init__(self, turns=1):
        self.source = chain.from_iterable([LOUD] * 15 + [SILENCE] * 50 for _ in range(turns))
        self.played = []
        self.events = []
        self.reads = 0

    async def read(self):
        self.reads += 1
        return next(self.source, SILENCE)

    async def write(self, frame, *, chirp=False):
        assert len(frame) == FRAME_BYTES
        self.played.append(frame)
        self.events.append("write")

    async def drain(self):
        self.events.append("drain")

    async def discard_input(self):
        self.events.append("discard")

    async def flush(self):
        self.events.append("flush")


@pytest.fixture(autouse=True)
def http(monkeypatch):
    """Replace the transport, retaining actual httpx request building and streaming."""
    client = httpx.AsyncClient
    state = SimpleNamespace(requests=[], response=None)

    def handler(request):
        state.requests.append(request)
        if state.response is None:
            pytest.fail("unexpected synthesis request")
        return state.response()

    def mocked_client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        assert kwargs["timeout"] is not None
        return client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mocked_client)
    return state


@pytest.fixture
def hear(monkeypatch):
    def setup(*words):
        transcripts = iter(words)

        def transcribe(samples, **options):
            assert threading.current_thread() is not threading.main_thread()
            assert samples.ndim == 1 and samples.dtype == np.float32
            assert 0 < len(samples) <= 16000 * 30 and np.max(samples) < 1
            assert options["vad_filter"] is True
            assert "Goodbye" in options["hotwords"]
            return iter([SimpleNamespace(text=next(transcripts))]), None

        monkeypatch.setattr(
            chained, "_load_whisper", lambda model: SimpleNamespace(transcribe=transcribe)
        )

    return setup


@pytest.mark.parametrize(
    "host", ["localhost", "127.0.0.1:5000", "10.0.0.1", "172.31.0.1", "[::1]", "[fd00::1]"]
)
def test_config_accepts_only_explicit_private_targets(host):
    chained.validate_chained({**LOCAL, "local_url": f"https://{host}/v1/audio/speech"})


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/v1/audio/speech",
        "http://localhost.example/v1/audio/speech",
        "http://u:password@localhost/v1/audio/speech",
        "http://***@127.0.0.1/v1/audio/speech",
        "http://localhost:0/v1/audio/speech",
        "http://127.0.0.1:65536/v1/audio/speech",
        "http://2130706433/v1/audio/speech",
        "http://0.0.0.0/v1/audio/speech",
        "http://169.254.169.254/v1/audio/speech",
        "http://172.32.0.1/v1/audio/speech",
        "http://192.0.2.1/v1/audio/speech",
        "http://[::ffff:8.8.8.8]/v1/audio/speech",
        "http://[fe80::1%25eth0]/v1/audio/speech",
        "http://[::]/v1/audio/speech",
        "file://localhost/v1/audio/speech",
        "http://***@example.com/v1/audio/speech",
        "http://localhost\n/v1/audio/speech",
        "http://localhost/not-speech",
        LOCAL["local_url"] + "?auth=private",
        LOCAL["local_url"] + "#private",
    ],
)
def test_forbidden_endpoint_is_never_echoed(url):
    with pytest.raises(DeskError) as exc:
        chained.validate_chained({**LOCAL, "local_url": url})
    assert url not in str(exc.value) and "password" not in str(exc.value)


@pytest.mark.parametrize(
    "config",
    [
        {},
        {**LOCAL, "provider": "live"},
        {**LOCAL, "whisper_model": "../private"},
        {**LOCAL, "local_voice": ""},
        {**LOCAL, "local_model": "a\nb"},
        {**LOCAL, "idle_seconds": True},
        {**LOCAL, "idle_seconds": float("nan")},
        {**LOCAL, "stop_phrases": "stop"},
        {**LOCAL, "stop_phrases": [None]},
        {**ELEVEN, "elevenlabs_model": "not-a-model"},
        {**ELEVEN, "elevenlabs_voice_id": "../voice?private"},
        {**ELEVEN, "elevenlabs_voice_id": ""},
    ],
)
def test_bad_configuration(config):
    with pytest.raises(DeskError):
        chained.validate_chained(config)


async def test_no_credentials_needed_for_validation_but_config_cannot_supply_key(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    config = {**ELEVEN, "elevenlabs_api_key": "not-from-environment"}
    chained.validate_chained(config)
    audio = Audio()
    with pytest.raises(DeskError) as exc:
        await chained.run_chained(audio, AsyncMock(), config, audio.events.append)
    assert "not-from-environment" not in str(exc.value)
    assert audio.reads == 0 and not audio.events


async def test_localhost_is_pinned_before_network(http):
    cfg = {**LOCAL, "local_url": "http://localhost:9999/v1/audio/speech"}
    http.response = lambda: httpx.Response(200, content=wav())
    await chained._synthesize("test", cfg, "")
    assert str(http.requests[0].url) == "http://127.0.0.1:9999/v1/audio/speech"


async def test_local_followups_are_half_duplex_and_only_synthesize_answers(http, hear, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "never-send-this")
    hear("Don't stop.", "More details?", " GO  to Sleep! ")
    audio = Audio(turns=3)
    events = []
    ask = AsyncMock(side_effect=["An answer.", "Another answer."])
    http.response = lambda: httpx.Response(200, content=wav(), headers={"Content-Type": "audio/wav"})
    result = await chained.run_chained(audio, ask, LOCAL, events.append)
    assert result == "stopped"
    assert [call.args[0] for call in ask.await_args_list] == ["Don't stop.", "More details?"]
    assert events == ["ready", "thinking", "speaking", "ready", "thinking", "speaking", "ready"]
    assert audio.events == ["discard"] + ["write", "write", "drain", "discard"] * 2
    assert len(http.requests) == 2
    for request, text in zip(http.requests, ["An answer.", "Another answer."], strict=True):
        assert request.method == "POST" and str(request.url) == LOCAL["local_url"]
        assert "authorization" not in request.headers and "xi-api-key" not in request.headers
        assert "never-send-this" not in str(request.headers)
        assert json.loads(request.content) == {
            "input": text,
            "model": "kokoro",
            "voice": "af_heart",
            "response_format": "wav",
        }
    pcm = np.frombuffer(b"".join(audio.played[:2]), dtype="<i2")
    assert pcm[100] == pytest.approx(2000, abs=2)
    assert pcm[999] != 0 and not pcm[1000:].any()  # final partial frame padded, never dropped


async def test_elevenlabs_fixed_url_and_environment_only(http, hear, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "synthetic-only")
    http.response = lambda: httpx.Response(200, content=mp3(), headers={"Content-Type": "audio/mpeg"})
    hear("Question", "Goodbye.")
    audio = Audio(2)
    config = {**ELEVEN, "local_url": "http://untrusted.invalid", "elevenlabs_api_key": "ignored"}
    result = await chained.run_chained(
        audio, AsyncMock(return_value="Reply"), config, audio.events.append
    )
    assert result == "stopped" and len(http.requests) == 1
    request = http.requests[0]
    assert request.method == "POST"
    assert str(request.url) == (
        "https://api.elevenlabs.io/v1/text-to-speech/abcdef0123456789ABCD?output_format=mp3_44100_128"
    )
    assert request.headers["xi-api-key"] == "synthetic-only"
    assert json.loads(request.content) == {"text": "Reply", "model_id": "eleven_flash_v2_5"}
    assert len(audio.played) * SAMPLES == RATE // 10
    assert np.frombuffer(audio.played[1], dtype="<i2").max() > 500


@pytest.mark.parametrize(
    "command",
    ["STOP!", "Goodbye", "go to sleep.", "End call?", "I’m done.", "Okay, that’s all I needed. Thanks!"],
)
async def test_spoken_termination_never_calls_ask_or_tts(hear, command):
    hear(command)
    ask = AsyncMock()
    events = []
    config = {**LOCAL, "stop_phrases": ["end call"]}
    assert await chained.run_chained(Audio(), ask, config, events.append) == "stopped"
    assert events == ["ready"]
    ask.assert_not_awaited()


async def test_idle_and_silence_do_not_create_turns(hear):
    hear("   ")
    ask = AsyncMock()
    audio = Audio()
    config = {**LOCAL, "idle_seconds": 2}
    assert await chained.run_chained(audio, ask, config, audio.events.append) == "idle"
    assert not audio.played
    ask.assert_not_awaited()


async def test_idle_deadline_covers_stalled_microphone():
    audio = Audio()
    audio.read = asyncio.Event().wait
    async with asyncio.timeout(1):
        result = await chained.run_chained(
            audio, AsyncMock(), {**LOCAL, "idle_seconds": 0.02}, lambda _: None
        )
    assert result == "idle"


async def test_noise_is_bounded_and_malformed_frames_fail_closed(hear):
    audio = Audio()
    audio.source = iter(lambda: LOUD, None)
    clip = await chained._listen(audio, asyncio.get_running_loop().time() + 5)
    assert len(clip) == 20 * RATE * 2
    audio.source = iter([b"bad frame"])
    hear("ignored")
    with pytest.raises(DeskError, match="Speech input failed"):
        await chained.run_chained(audio, AsyncMock(), LOCAL, audio.events.append)


async def test_only_validated_provider_can_be_used_after_await(http, hear):
    config = LOCAL.copy()

    async def ask(_):
        config.update(ELEVEN)
        config["local_url"] = "https://untrusted.invalid/v1/audio/speech"
        return "answer"

    http.response = lambda: httpx.Response(200, content=wav())
    hear("question")
    audio = Audio()
    assert await chained.run_chained(audio, ask, config, audio.events.append) == "idle"
    assert len(http.requests) == 1 and str(http.requests[0].url) == LOCAL["local_url"]


async def test_synthesis_error_does_not_carry_untrusted_exception(http, hear):
    def error():
        raise httpx.ConnectError("private upstream diagnostic")

    http.response = error
    hear("question")
    with pytest.raises(DeskError) as exc:
        await chained.run_chained(Audio(), AsyncMock(return_value="reply"), LOCAL, lambda _: None)
    assert str(exc.value) == "Speech synthesis failed."
    assert exc.value.__context__ is None and exc.value.__cause__ is None


async def test_decoded_duration_bound_is_independent_of_byte_limit(http, hear, monkeypatch):
    monkeypatch.setattr(chained, "_MAX_PLAYBACK", 1)
    http.response = lambda: httpx.Response(200, content=wav(samples=8100, rate=8000))
    hear("question")
    audio = Audio()
    with pytest.raises(DeskError, match="Speech synthesis failed"):
        await chained.run_chained(audio, AsyncMock(return_value="reply"), LOCAL, audio.events.append)
    assert not audio.played


@pytest.mark.parametrize(
    "response",
    [
        lambda: httpx.Response(302, headers={"Location": "https://example.com/secret"}),
        lambda: httpx.Response(401, text="secret"),
        lambda: httpx.Response(200, content=b"not a WAV: secret"),
        lambda: httpx.Response(200, content=wav(rate=100)),
        lambda: httpx.Response(200, content=wav(), headers={"Content-Length": "900000000"}),
    ],
)
async def test_bad_synthesis_never_redirects_falls_back_or_emits_upstream_text(http, hear, response):
    hear("secret prompt")
    http.response = response
    audio = Audio()
    events = []
    with pytest.raises(DeskError) as exc:
        await chained.run_chained(audio, AsyncMock(return_value="secret reply"), LOCAL, events.append)
    assert "secret" not in str(exc.value) and exc.value.__cause__ is None
    assert events == ["ready", "thinking"]
    assert not audio.played and len(http.requests) == 1


async def test_oversize_stream_is_closed_early_without_playback(http, hear):
    class Stream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            for _ in range(16):
                yield bytes(1024 * 1024)
            pytest.fail("stream consumed without a byte limit")

        async def aclose(self):
            self.closed = True

    stream = Stream()
    http.response = lambda: httpx.Response(200, stream=stream)
    hear("Question")
    audio = Audio()
    with pytest.raises(DeskError):
        await chained.run_chained(audio, AsyncMock(return_value="Answer"), LOCAL, audio.events.append)
    assert stream.closed and not audio.played


@pytest.mark.parametrize("answer", ["private" * 1000, "", RuntimeError("private")])
async def test_bad_ask_results_stay_local(hear, answer):
    hear("Question")
    ask = AsyncMock(side_effect=[answer])
    with pytest.raises(DeskError) as exc:
        await chained.run_chained(Audio(), ask, LOCAL, lambda _: None)
    assert "private" not in str(exc.value)


async def test_cancellation_flushes_queued_playback_and_propagates(http, hear):
    hear("Question")
    http.response = lambda: httpx.Response(200, content=wav())
    audio = Audio()
    audio.drain = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await chained.run_chained(audio, AsyncMock(return_value="Answer"), LOCAL, audio.events.append)
    assert audio.played and audio.events[-1] == "flush"


async def test_cache_miss_fails_closed_without_tokenizer_fallback(monkeypatch):
    import faster_whisper

    lookups = []

    def cache(name, **kw):
        lookups.append((name, kw))
        return "/missing-private-local-snapshot"

    monkeypatch.setattr(faster_whisper, "download_model", cache)
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda *a, **kw: pytest.fail("incomplete cache"))
    chained._load_whisper.cache_clear()
    with pytest.raises(DeskError) as exc:
        await chained.run_chained(Audio(), AsyncMock(), LOCAL, lambda _: None)
    assert "private" not in str(exc.value)
    assert lookups == [("base", {"local_files_only": True, "use_auth_token": False})]
