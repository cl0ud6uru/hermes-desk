"""Private speaker controls. Loopback HTTP or the explicitly paired TLS companion only."""

import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import audition, preferences
from .contracts import DeskError
from .preferences import Settings

PAGE = Path(__file__).with_name("panel.html")
PORT = 18763


class Busy(Exception):
    pass


class Controller:
    def __init__(
        self, file=preferences.PREFS, voices=None, player=audition.play, hardware=audition.hardware
    ):
        self.file = file
        self.current = preferences.load(file)
        self.voices = preferences.installed() if voices is None else voices
        self.player, self.hardware = player, hardware
        self.lock = threading.RLock()
        self.revision = secrets.token_hex(8)
        self.playback = "idle"
        self.preview = None
        self.finished = threading.Event()
        self.finished.set()
        self.cancel = threading.Event()

    def snapshot(self):
        with self.lock:
            ready, mic = self.hardware()
            return {
                "settings": self.current.json(),
                "revision": self.revision,
                "voices": [
                    {"id": key, "name": v.name, "accent": v.accent} for key, v in self.voices.items()
                ],
                "samples": audition.SAMPLES,
                "ready": ready,
                "mic": mic,
                "playback": self.playback,
                "preview": self.preview,
            }

    def apply(self, data, test):
        required = {"settings", "revision"}
        if test:
            required.add("sample")
        allowed = required | {"confirmVolume", "confirmChirpVolume"}
        if type(data) is not dict or not required <= data.keys() <= allowed:
            raise ValueError
        settings = Settings.parse(data["settings"])
        sample = data.get("sample")
        chirp = sample == audition.CHIRP
        if test and (type(sample) is not str or (not chirp and sample not in audition.SAMPLES)):
            raise ValueError
        if not chirp and settings.voice not in self.voices:
            raise ValueError
        # A preview can play only one channel. Saving commits both levels.
        for key, level, selected in (
            ("confirmVolume", settings.volume, not chirp),
            ("confirmChirpVolume", settings.chirp_volume, chirp),
        ):
            if test and not selected:
                continue
            if test and level == 0:
                raise ValueError
            if level > 10 and (type(data.get(key)) is not int or data[key] != level):
                raise ValueError
        with self.lock:
            if data["revision"] != self.revision or not self.finished.is_set():
                raise Busy
            if not test:
                preferences.save(settings, self.file)
                self.current = settings
                self.revision = secrets.token_hex(8)
                self.playback = "idle"
                self.preview = None
                return
            if self.hardware() != (True, "closed"):
                raise Busy
            self.cancel = threading.Event()
            self.finished.clear()
            self.preview = "chirp" if chirp else "voice"
            self.playback = "preparing"
            try:
                threading.Thread(target=self._preview, args=(settings, sample), daemon=True).start()
            except RuntimeError:
                self.playback = "failed"
                self.finished.set()
                raise

    def _preview(self, settings, sample):
        def playing():
            with self.lock:
                if not self.cancel.is_set():
                    self.playback = "playing"

        ok = False
        try:
            ok = self.player(settings, sample, self.cancel, playing)
        except Exception:  # noqa: BLE001 - sanitize all native failures at the worker boundary
            ok = False
        finally:
            with self.lock:
                self.playback = "stopped" if self.cancel.is_set() else "complete" if ok else "failed"
                self.finished.set()

    def stop(self):
        with self.lock:
            if not self.finished.is_set():
                self.cancel.set()
                self.playback = "stopping"


class Endpoint:
    """Handler state shared across connections; creating it never opens a socket."""

    def __init__(self, port, controller, *, page=PAGE):
        self.server_port = port  # expected Host port in the browser, including on the paired Mac
        self.controller = controller
        self.secret = secrets.token_urlsafe(32)
        self.page = page.read_bytes()


class Server(ThreadingHTTPServer):
    """Linux loopback transport, for standalone use only."""

    daemon_threads = True

    def __init__(self, port, controller, *, page=PAGE):
        self.endpoint = Endpoint(port, controller, page=page)
        self.slots = threading.BoundedSemaphore(10)
        super().__init__(("127.0.0.1", port), Handler)
        self.endpoint.server_port = self.server_port  # standalone tests use an ephemeral port

    def finish_request(self, request, client_address):
        self.RequestHandlerClass(request, client_address, self.endpoint)

    def handle_error(self, *args):
        pass

    def process_request(self, request, address):
        if not self.slots.acquire(False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


def unique(items):
    result = dict(items)
    if len(items) != len(result):
        raise ValueError
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = "HermesDesk"
    sys_version = ""
    timeout = 4
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def send_error(self, code, *args, **kwargs):
        self.reply(code)

    def reply(self, code, result=None, *, page=False, token=False):
        self.close_connection = True
        nonce = secrets.token_urlsafe(18)
        if page:
            body = self.server.page.replace(b"__NONCE__", nonce.encode("ascii"))
        else:
            body = json.dumps(
                result if result is not None else {"error": "Request rejected"}, separators=(",", ":")
            ).encode("utf-8")
        self.send_response(code)
        self.send_header(
            "Content-Type", ("text/html" if page else "application/json") + "; charset=utf-8"
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Permissions-Policy", "microphone=(), camera=(), geolocation=()")
        self.send_header(
            "Content-Security-Policy",
            f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        )
        if token:
            self.send_header("X-Desk-Token", self.server.secret)
        self.end_headers()
        self.wfile.write(body)

    def allowed(self, write):
        h = self.headers
        host = f"127.0.0.1:{self.server.server_port}"
        origin = ["http://" + host]
        if (
            h.get_all("Host") != [host]
            or h.get_all("Origin", []) not in ([origin] if write else [origin, []])
            or h.get_all("Sec-Fetch-Site", []) not in ([], ["same-origin"], ["none"])
            or "Transfer-Encoding" in h
            or "Content-Encoding" in h
            or "Expect" in h
            or any(k.lower() == "forwarded" or k.lower().startswith("x-forwarded-") for k in h)
        ):
            return False
        if not write:
            return "Content-Length" not in h
        tokens = h.get_all("X-Desk-Token", [])
        return (
            len(tokens) == 1
            and tokens[0].isascii()
            and secrets.compare_digest(self.server.secret, tokens[0])
            and h.get_all("Content-Type") == ["application/json"]
            and len(h.get_all("Content-Length", [])) == 1
        )

    def do_GET(self):
        if not self.allowed(False):
            return self.reply(403)
        if self.path == "/":
            return self.reply(200, page=True)
        if self.path == "/api/state":
            return self.reply(200, self.server.controller.snapshot(), token=True)
        self.reply(404)

    def do_POST(self):
        if not self.allowed(True):
            return self.reply(403)
        if self.path not in ("/api/save", "/api/test", "/api/stop"):
            return self.reply(404)
        try:
            n = self.headers["Content-Length"]
            if not n.isascii() or not n.isdigit() or len(n) > 4 or not 1 <= int(n) <= 1024:
                return self.reply(413)
            raw = self.rfile.read(int(n))
            if len(raw) != int(n):
                raise ValueError
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
            ctl = self.server.controller
            if self.path == "/api/stop":
                if data != {}:
                    raise ValueError
                ctl.stop()
            else:
                ctl.apply(data, self.path == "/api/test")
        except (ValueError, TypeError, RecursionError):
            return self.reply(400)
        except Busy:
            return self.reply(409)
        except (OSError, DeskError, RuntimeError):
            return self.reply(503)
        self.reply(202 if self.path == "/api/test" else 200, ctl.snapshot())
