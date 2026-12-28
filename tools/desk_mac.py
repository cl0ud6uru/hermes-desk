#!/usr/bin/python3
"""Open Hermes Desk on a paired Mac. stdlib Python 3.9+, no account or login service."""

import asyncio
import os
import ssl
import sys
import time
import webbrowser
from collections import deque
from pathlib import Path

ROOT = Path.home() / "Library/Application Support/Hermes Desk"
BROWSER = ("127.0.0.1", 18763)
URL = "http://127.0.0.1:18763/"
ROUTES = {b"GET /", b"GET /api/state", b"POST /api/test", b"POST /api/stop", b"POST /api/save"}


class DeskWindow:
    """Each verified Desk socket handles one request. No routing to arbitrary destinations."""

    def __init__(self, peer):
        self.peer = peer
        self.slots = deque()
        self.ready = asyncio.Event()
        self.active = 0

    def prune(self):
        for slot in list(self.slots):
            reader, writer, created = slot
            if reader.at_eof() or writer.is_closing() or time.monotonic() - created > 25:
                self.slots.remove(slot)
                writer.close()

    async def connect(self, reader, writer):
        self.prune()
        if writer.get_extra_info("peername")[0] != self.peer or len(self.slots) >= 3:
            writer.close()
            return
        self.slots.append((reader, writer, time.monotonic()))
        self.ready.set()

    async def get_slot(self):
        while True:
            self.prune()
            if self.slots:
                return self.slots.popleft()[:2]
            self.ready.clear()
            await self.ready.wait()

    async def read_browser(self, reader):
        header = await reader.readuntil(b"\r\n\r\n")
        lines = header.split(b"\r\n")
        route, _, version = lines[0].rpartition(b" ")
        if route not in ROUTES or version not in (b"HTTP/1.1", b"HTTP/1.0"):
            raise ValueError
        keep = [lines[0]]
        size = None
        for line in lines[1:-2]:
            name, sep, value = line.partition(b":")
            key = name.lower()
            if (
                not sep
                or not key
                or not key.replace(b"-", b"").isalnum()
                or b"\n" in value
                or b"\r" in value
            ):
                raise ValueError
            if key in {
                b"transfer-encoding",
                b"content-encoding",
                b"forwarded",
                b"expect",
            } or key.startswith(b"x-forwarded-"):
                raise ValueError
            if key == b"content-length":
                value = value.strip()
                if size is not None or not value.isdigit() or len(value) > 4 or int(value) > 1024:
                    raise ValueError
                size = int(value)
            if key in {
                b"host",
                b"origin",
                b"sec-fetch-site",
                b"content-type",
                b"content-length",
                b"x-desk-token",
            }:
                keep.append(line)
        # Browser cookies, authorization and unrelated headers never leave this Mac.
        return b"\r\n".join([*keep, b"", b""]) + await reader.readexactly(size or 0)

    async def browser(self, reader, writer):
        if self.active >= 12:
            writer.close()
            return
        self.active += 1
        device = None
        try:
            req = await asyncio.wait_for(self.read_browser(reader), 3)
            incoming, device = await asyncio.wait_for(self.get_slot(), 4)
            device.write(req)
            await asyncio.wait_for(device.drain(), 1)
            # Buffer one bounded, Connection: close response. Never retry a write.
            reply = bytearray()
            while len(reply) <= 131072:
                chunk = await asyncio.wait_for(incoming.read(16384), 5)
                if not chunk:
                    break
                reply.extend(chunk)
            if not reply.startswith(b"HTTP/1.0 ") or len(reply) > 131072:
                raise OSError
            writer.write(reply)
            await asyncio.wait_for(writer.drain(), 1)
        except (ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            writer.write(b"HTTP/1.0 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        except (OSError, asyncio.TimeoutError):  # noqa: UP041 - macOS Python 3.9
            writer.write(
                b"HTTP/1.0 503 Unavailable\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\nConnection: close\r\n\r\nHermes Desk is offline. Check Tailscale and the Dell, then reload."
            )
        finally:
            if device is not None:
                device.close()
            writer.close()
            self.active -= 1


def context():
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(ROOT / "panel.pem", ROOT / "panel.key")
    tls.load_verify_locations(cafile=ROOT / "dell.pem")
    tls.verify_mode = ssl.CERT_REQUIRED
    return tls


def tail_ip(raw):
    import ipaddress

    addr = ipaddress.ip_address(raw)
    if addr not in ipaddress.ip_network("100.64.0.0/10"):
        raise ValueError
    return str(addr)


async def main():
    os.umask(0o077)
    local, peer = (tail_ip(x) for x in (ROOT / "hosts").read_text().split())
    window = DeskWindow(peer)
    async with await asyncio.start_server(window.browser, *BROWSER, limit=16384) as web:  # noqa: SIM117 - macOS Python 3.9
        async with await asyncio.start_server(
            window.connect, local, 18764, ssl=context(), ssl_handshake_timeout=4, limit=131072
        ):
            print(
                "Hermes Desk •",
                URL,
                "• Control-C closes the panel. The panel cannot start the microphone.",
                flush=True,
            )
            if "--no-open" not in sys.argv:
                try:
                    await asyncio.wait_for(window.ready.wait(), 6)
                except asyncio.TimeoutError:  # noqa: UP041 - macOS Python 3.9
                    print("Waiting for your Dell. Check Tailscale, then reload the page.", flush=True)
                webbrowser.open(URL)
            await web.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except OSError as err:
        import errno

        if err.errno == errno.EADDRINUSE:
            print("Port in use. If Hermes Desk is already running, open", URL)
        else:
            print("Could not start. Check the local pairing files and Tailscale.")
        sys.exit(1)
