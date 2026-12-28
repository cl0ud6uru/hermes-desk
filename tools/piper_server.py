"""Optional loopback-only reference voice. Foreground, no request logging or user-supplied model paths."""

import argparse
import io
import json
import os
import resource
import threading
import wave
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer


class SpeechServer(HTTPServer):
    def __init__(self, voice, port):
        self.voice = voice
        super().__init__(("127.0.0.1", port), SpeechHandler)

    def handle_error(self, request, client_address):
        # Never log bodies, request paths, headers, peer data or native voice errors.
        pass


class SpeechHandler(BaseHTTPRequestHandler):
    timeout = 4.0

    def log_message(self, *args):
        pass

    def reply(self, status, data=b""):
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav" if status == 200 else "text/plain")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if (
            self.path != "/v1/audio/speech"
            or "Origin" in self.headers
            or self.headers.get_all("Host") != [f"127.0.0.1:{self.server.server_port}"]
            or self.headers.get_content_type() != "application/json"
            or "Transfer-Encoding" in self.headers
            or len(self.headers.get_all("Content-Length", [])) != 1
        ):
            return self.reply(403)
        try:
            size = int(self.headers["Content-Length"])
            if not 1 <= size <= 10000:
                return self.reply(413)
            req = json.loads(self.rfile.read(size))
            if (
                not isinstance(req, dict)
                or req.get("model") != "piper"
                or req.get("voice") != "default"
                or req.get("response_format") != "wav"
                or not isinstance(req.get("input"), str)
                or not 1 <= len(req["input"].strip()) <= 1500
            ):
                return self.reply(400)
        except (ValueError, RecursionError, TimeoutError):
            return self.reply(400)
        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav:
                self.server.voice.synthesize_wav(req["input"], wav)
        except Exception:  # noqa: BLE001 - no native errors containing text
            return self.reply(500)
        self.reply(200, buf.getvalue())


@contextmanager
def loopback(voice):
    with SpeechServer(voice, 0) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/audio/speech"
        finally:
            server.shutdown()
            thread.join(timeout=2)


def main():
    from piper_tts import PiperVoice

    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Trusted local Piper ONNX file with adjacent ONNX JSON")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with SpeechServer(PiperVoice.load(args.model), args.port) as server:
        print(f"Piper ready on 127.0.0.1:{server.server_port}; Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
