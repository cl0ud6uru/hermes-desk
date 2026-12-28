"""Only local fixtures: no hardware, subprocesses, keys, or remote peers."""

import asyncio
import socket
import threading

import pytest

from desk import peer, preferences
from tools import desk_mac, panel

HOST = "100.100.0.1"
PEER = "100.100.0.2"


@pytest.mark.parametrize(
    "addr", ["0.0.0.0", "localhost", "127.0.0.1", "::1", "192.0.2.10", "100.128.0.1"]
)
def test_remote_requires_overlay_v4(addr):
    for validate in (peer.tail_ip, desk_mac.tail_ip):
        assert validate(HOST) == HOST
        with pytest.raises(ValueError):
            validate(addr)


def test_transient_panel_has_only_speaker_access(monkeypatch):
    monkeypatch.setattr(panel.os, "getuid", lambda: 1001)
    cmd = panel.command(5, (HOST, PEER))
    assert "--uid=1001" in cmd and "DevicePolicy=closed" in cmd
    assert {i for i in cmd if i.startswith("DeviceAllow=")} == {
        "DeviceAllow=/dev/snd/controlC5 rw",
        "DeviceAllow=/dev/snd/pcmC5D0p rw",
    }
    assert "ProtectHome=tmpfs" in cmd and "NoNewPrivileges=yes" in cmd
    assert "IPAddressDeny=any" in cmd and f"IPAddressAllow={PEER}/32" in cmd
    assert "Restart=no" in cmd and "--serve" in cmd
    assert not any("D0c" in i or ".hermes" in i for i in cmd)
    assert "--pair" not in panel.command(2, None)
    for card, pair in (
        (True, None),
        (-1, None),
        ("2", None),
        (2, ("127.0.0.1", PEER)),
        (2, (PEER, PEER)),
    ):
        with pytest.raises(ValueError):
            panel.command(card, pair)
    monkeypatch.setattr(panel.os, "getuid", lambda: 0)
    with pytest.raises(ValueError):
        panel.command(1, None)


def test_paired_mode_makes_no_local_listener(monkeypatch, tmp_path):
    # Even if another process owns the Mac browser port locally we must not bind to it.
    ctl = panel.Controller(
        tmp_path / "settings.json", preferences.VOICES, hardware=lambda: (True, "closed")
    )
    monkeypatch.setattr(panel, "Controller", lambda: ctl)
    stop = threading.Event()
    stop.set()
    calls = []

    def start(endpoint, local, remote):
        calls.append((local, remote))
        assert endpoint.controller is ctl and endpoint.server_port == panel.PORT
        assert endpoint.page and endpoint.secret
        # Exercise the actual paired HTTP handler over a private socket pair, no live keys.
        client, device = socket.socketpair()
        with client, device:
            client.settimeout(1)
            client.sendall(f"GET /api/state HTTP/1.0\r\nHost: 127.0.0.1:{panel.PORT}\r\n\r\n".encode())
            peer.Companion(device, (remote, 18764), endpoint)
            device.shutdown(socket.SHUT_WR)
            with client.makefile("rb") as response:
                result = response.read()
            assert result.startswith(b"HTTP/1.0 200 ")
            assert b'"mic":"closed"' in result
        return stop

    monkeypatch.setattr(peer, "start", start)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        monkeypatch.setattr(panel, "PORT", taken.getsockname()[1])
        panel.serve((HOST, PEER))
    assert calls == [(HOST, PEER)]


def test_paired_network_allowlist_excludes_loopback(monkeypatch):
    monkeypatch.setattr(panel.os, "getuid", lambda: 1001)
    assert "IPAddressAllow=localhost" not in panel.command(2, (HOST, PEER))
    assert "IPAddressAllow=localhost" in panel.command(2, None)


async def request(raw):
    reader = asyncio.StreamReader()
    reader.feed_data(raw)
    reader.feed_eof()
    return await desk_mac.DeskWindow(PEER).read_browser(reader)


async def test_mac_sends_only_required_browser_headers():
    wire = b"POST /api/stop HTTP/1.1\r\nHost: 127.0.0.1:18763\r\nContent-Length: 2\r\nX-Desk-Token: sample\r\nOrigin: http://127.0.0.1:18763\r\nContent-Type: application/json\r\n"
    assert (
        await request(wire + b"Cookie: other\r\nAuthorization: private\r\nReferer: local\r\n\r\n{}")
        == wire + b"\r\n{}"
    )


@pytest.mark.parametrize(
    "bad",
    [
        b"GET http://example.com HTTP/1.0",
        b"POST /api/mic HTTP/1.1",
        b"GET /api/state HTTP/1.1\r\nTransfer-Encoding: chunked",
        b"POST /api/test HTTP/1.1\r\nContent-Length: 1025",
        b"POST /api/test HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 0",
        b"POST /api/save HTTP/1.1\r\nForwarded: test",
        b"POST /api/stop HTTP/1.1\r\n X: bad",
        b"GET /?cmd=x HTTP/1.0",
    ],
)
async def test_mac_no_other_routes_or_ambiguous_headers(bad):
    with pytest.raises(ValueError):
        await request(bad + b"\r\n\r\n")
