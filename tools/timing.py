"""Read Desk journal JSON on stdin, print timings only. No audio, network, files or elevated access."""

import json
import sys

from desk.__main__ import LABELS

MARKERS = {text: event for event, text in LABELS.items()}
MARKERS["READY • Speak now."] = "ready"  # Older releases cued only after connection.


def summary(times):
    def elapsed(end, start="wake"):
        if start not in times or end not in times:
            return "—"
        return f"{(times[end] - times[start]) / 1000:.0f} ms"

    return (
        f"wake→listen {elapsed('listening')} | wake→ready {elapsed('ready')} | "
        f"first handoff {elapsed('answered', 'thinking')}"
    )


def timings(lines):
    activation = None
    times = {}
    for line in lines:
        try:
            data = json.loads(line)
            key = MARKERS[data["MESSAGE"]]
            pid = data["_PID"]
            boot = data["_BOOT_ID"]
            raw = data["__MONOTONIC_TIMESTAMP"]
            if not all(isinstance(value, str) and value for value in (pid, boot, raw)):
                continue
            if not raw.isdecimal() or len(raw) > 20:
                continue
            now = int(raw)
        except (KeyError, TypeError, ValueError, RecursionError):
            continue
        if key == "wake":
            if times:
                yield summary(times)
            activation = (boot, pid)
            times = {key: now}
        elif times and (boot, pid) == activation and now >= max(times.values()):
            if key in ("armed", "off", "limit", "call-limit", "closed", "stop", "stopped", "idle"):
                yield summary(times)
                times = {}
            elif key in ("listening", "ready", "thinking") or (
                key == "answered" and "thinking" in times
            ):
                times.setdefault(key, now)
    if times:
        yield summary(times)


if __name__ == "__main__":
    for row in timings(sys.stdin):
        print(row)
