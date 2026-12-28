"""Optional, outbound-only Desk companion. Never open a listener off loopback."""

import ipaddress
import socket
import ssl
import threading
from contextlib import suppress

from .panel import Handler
from .preferences import ROOT

PAIRING = ROOT / ".local/link"


def tail_ip(raw):
    addr = ipaddress.ip_address(raw)
    if addr not in ipaddress.ip_network("100.64.0.0/10"):
        raise ValueError("Requires a Tailscale IPv4 peer.")
    return str(addr)


def context(folder=PAIRING):
    # No public CA store; this client trusts only its provisioned peer.
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(folder / "dell.pem", folder / "dell.key")
    tls.load_verify_locations(cafile=folder / "panel.pem")
    return tls


class Companion(Handler):
    timeout = 35

    def parse_request(self):
        self.connection.settimeout(4)
        return super().parse_request()


def channel(server, local, peer, tls, stop):
    while not stop.is_set():
        try:
            with (
                socket.create_connection((peer, 18764), timeout=4, source_address=(local, 0)) as tcp,
                tls.wrap_socket(tcp, server_hostname="hermes-desk-mac") as session,
            ):
                if stop.is_set():
                    break
                Companion(session, (peer, 18764), server)
                with suppress(OSError):
                    session.settimeout(1)
                    session.unwrap().close()
        except OSError:
            stop.wait(2)


def start(server, local, peer):
    stop = threading.Event()
    args = (server, tail_ip(local), tail_ip(peer), context(), stop)
    for _ in range(2):
        threading.Thread(target=channel, args=args, daemon=True).start()
    return stop
