import io
import threading
import wave
from contextlib import contextmanager

import httpx
import pytest

from tools.piper_server import SpeechServer


class Voice:
    def synthesize_wav(self, text, wav):
        assert text == "Hello!"
        wav.setnchannels(1)
        wav.setframerate(22050)
        wav.setsampwidth(2)
        wav.writeframes(bytes(1024))


@contextmanager
def serving():
    with SpeechServer(Voice(), 0) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            assert server.server_address[0] == "127.0.0.1"
            yield f"http://127.0.0.1:{server.server_port}/v1/audio/speech"
        finally:
            server.shutdown()
            thread.join(timeout=2)
            assert not thread.is_alive()


GOOD = {"input": "Hello!", "model": "piper", "voice": "default", "response_format": "wav"}


def test_local_wave():
    with serving() as url:
        r = httpx.post(url, json=GOOD, trust_env=False)
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
        with wave.open(io.BytesIO(r.content)) as wav:
            assert wav.getframerate() == 22050 and wav.getnframes() == 512


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        ({"input": "x" * 10001}, {}),
        (GOOD, {"Origin": "https://example.com"}),
        (GOOD, {"Host": "other.invalid"}),
        ({**GOOD, "response_format": "mp3"}, {}),
        ({**GOOD, "voice": "wrong"}, {}),
        ({**GOOD, "model": "bad"}, {}),
        ({"input": "private-canary"}, {}),
        ({**GOOD, "input": ""}, {}),
    ],
)
def test_refuse_nonlocal_and_unsupported(body, headers, capsys):
    with serving() as url:
        r = httpx.post(url, json=body, headers=headers, trust_env=False)
    assert 400 <= r.status_code < 500 and "private" not in r.text
    assert capsys.readouterr().err == ""
