"""Opt-in trial or on-demand standby on a headless Linux host. No persistent permission changes.

Only launch as your ordinary user when ready to use the room microphone.
"""

import os
import sys
from pathlib import Path

from desk.__main__ import parse
from desk.config import assert_default_profile
from desk.contracts import DeskError

ROOT = Path(__file__).resolve().parents[1]


def command(card, action, seconds, repeat, config, key_file=None):
    if type(card) is not int or not 0 <= card <= 255 or action not in ("run", "wake-test", "standby"):
        raise DeskError("Invalid trial device or mode.")
    standby = action == "standby"
    if os.getuid() == 0:
        raise DeskError("Launch as an ordinary user.")
    if standby:
        if seconds is not None or repeat or config or key_file:
            raise DeskError("Standby requires the default Live settings.")
    elif type(seconds) is not int or not 1 <= seconds <= 86400:
        raise DeskError("Run a bounded trial as an ordinary user.")
    names = [f"controlC{card}", f"pcmC{card}D0c", f"pcmC{card}D0p"]
    props = [
        "SupplementaryGroups=audio",
        "DevicePolicy=closed",
        "NoNewPrivileges=yes",
        "RestrictSUIDSGID=yes",
        "ProtectSystem=full",
        "ProtectKernelTunables=yes",
        "ProtectControlGroups=yes",
        "ProtectKernelModules=yes",
        "ProtectKernelLogs=yes",
        "PrivateTmp=yes",
        "UMask=0077",
        "LimitCORE=0",
        "KillMode=control-group",
        "TimeoutStopSec=4",
        "CapabilityBoundingSet=",
        "Restart=no",
        *([] if standby else [f"RuntimeMaxSec={seconds + 20}"]),
        *[f"DeviceAllow=/dev/snd/{n} rw" for n in names],
    ]
    if action == "wake-test":
        props += ["PrivateNetwork=yes", "RestrictAddressFamilies=AF_UNIX AF_NETLINK"]
    args = [
        "/usr/bin/sudo",
        "-n",
        "/usr/bin/systemd-run",
        "--quiet",
        "--collect",
        *(
            ["--unit=hermes-desk-standby.service", "--service-type=exec", "-p", "StandardError=null"]
            if standby
            else ["--wait", "--pipe"]
        ),
        f"--uid={os.getuid()}",
        f"--gid={os.getgid()}",
        f"--working-directory={ROOT}",
        "--expand-environment=no",
    ]
    for prop in props:
        args += ["-p", prop]
    args += [str(ROOT / ".venv/bin/python"), "-B", "-m", "desk", action]
    if not standby:
        args += ["--seconds", str(seconds)]
    if repeat:
        args.append("--repeat")
    if config:
        args += ["--config", str(config.resolve())]
    if key_file:
        if action != "run":
            raise DeskError("Key file unsupported for local wake tests.")
        args += ["--elevenlabs-key-file", str(key_file.absolute())]
    return args


def main():
    from desk.dell import inspect_device

    args = parse()
    if args.action == "doctor":
        print("Use python -m desk doctor.")
        return 2
    device = inspect_device()
    if not device["present"]:
        print("A single Dell MH3021P is required.")
        return 2
    try:
        if args.action in ("run", "standby"):
            assert_default_profile()
        cmd = command(
            device["card"], args.action, args.seconds, args.repeat, args.config, args.elevenlabs_key_file
        )
        if args.piper:
            cmd.append("--piper")
        if args.full:
            cmd.append("--full")
        os.execv(cmd[0], cmd)
    except (OSError, DeskError):
        print("Could not start the scoped Desk process. No permissions were changed.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
