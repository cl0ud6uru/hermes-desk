"""Launch a non-root, playback-only Hermes Desk panel. No boot or login changes."""

import argparse
import os
import sys
from pathlib import Path

from desk import peer
from desk.contracts import DeskError
from desk.dell import inspect_device
from desk.panel import PORT, Controller, Endpoint, Server
from desk.preferences import MODELS, PREFS, ROOT


def command(card, pair=None):
    if os.getuid() == 0 or type(card) is not int or not 0 <= card <= 255:
        raise ValueError("Use an unprivileged account with a single Dell speaker.")
    readonly = [ROOT / "desk", ROOT / "tools", ROOT / ".venv", MODELS]
    python_root = Path(sys.base_prefix).resolve()
    if python_root.is_relative_to(Path.home()):
        # uv venv links include a minor-version alias beside the resolved interpreter.
        uv_root = Path.home() / ".local/share/uv/python"
        readonly.append(uv_root if python_root.parent == uv_root else python_root)
    props = [
        "SupplementaryGroups=audio",
        "DevicePolicy=closed",
        f"DeviceAllow=/dev/snd/controlC{card} rw",
        f"DeviceAllow=/dev/snd/pcmC{card}D0p rw",
        "NoNewPrivileges=yes",
        "RestrictSUIDSGID=yes",
        "CapabilityBoundingSet=",
        "ProtectSystem=strict",
        "ProtectHome=tmpfs",
        "PrivateTmp=yes",
        "ProtectKernelTunables=yes",
        "ProtectControlGroups=yes",
        "ProtectKernelModules=yes",
        "ProtectKernelLogs=yes",
        "ProtectProc=invisible",
        "InaccessiblePaths=/run",
        "RestrictAddressFamilies=AF_INET AF_UNIX",
        "IPAddressDeny=any",
        "UMask=0077",
        "LimitCORE=0",
        "KillMode=control-group",
        "TimeoutStopSec=4",
        "Restart=no",
        "MemoryMax=900M",
        "TasksMax=128",
        f"BindPaths={PREFS.parent}",
        f"ReadWritePaths={PREFS.parent}",
    ]
    extra = []
    if pair is not None:
        local, remote = map(peer.tail_ip, pair)
        if local == remote:
            raise ValueError("Choose distinct paired hosts.")
        readonly.append(peer.PAIRING)
        props.append(f"IPAddressAllow={remote}/32")
        extra = ["--pair", local, remote]
    else:
        props.append("IPAddressAllow=localhost")
    props.extend(f"BindReadOnlyPaths={p}" for p in readonly)
    args = [
        "/usr/bin/sudo",
        "-n",
        "/usr/bin/systemd-run",
        "--quiet",
        "--collect",
        "--unit=hermes-desk-panel",
        f"--uid={os.getuid()}",
        f"--gid={os.getgid()}",
        f"--working-directory={ROOT}",
        "--expand-environment=no",
    ]
    for prop in props:
        args.extend(["-p", prop])
    return [*args, str(ROOT / ".venv/bin/python"), "-B", "-m", "tools.panel", "--serve", *extra]


def serve(pair):
    ctl = Controller()
    try:
        if pair is not None:
            # No Dell HTTP listener or fallback if the paired companion disconnects.
            stop = peer.start(Endpoint(PORT, ctl), *pair)
            try:
                stop.wait()
            finally:
                stop.set()
        else:
            with Server(PORT, ctl) as server:
                server.serve_forever()
    finally:
        ctl.stop()
        ctl.finished.wait(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=2,
        type=peer.tail_ip,
        metavar=("DELL", "MAC"),
        help="Explicit Tailscale IPv4 addresses for a pre-paired Mac",
    )
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.geteuid() == 0:
        parser.error("Launch as your ordinary user.")
    if args.serve:
        serve(args.pair)
        return
    device = inspect_device()
    if not device["present"] or device["reason"] not in ("ready", "permission denied"):
        parser.error("Connect one Dell MH3021P first.")
    PREFS.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    cmd = command(device["card"], args.pair)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, DeskError):
        sys.exit("Panel unavailable. Check pairing, device access and settings.")
