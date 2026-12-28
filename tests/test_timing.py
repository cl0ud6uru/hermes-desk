"""Measure only fixed Desk markers, never journal contents or cross-call gaps."""

import json

from desk.__main__ import LABELS
from tools.timing import timings


def event(key, ms, pid="1", boot="one"):
    return json.dumps(
        {
            "_BOOT_ID": boot,
            "_PID": pid,
            "__MONOTONIC_TIMESTAMP": str(ms * 1000),
            "MESSAGE": LABELS.get(key, key),
        }
    )


def test_splits_end_of_cue_from_transport_and_suppresses_unrelated_lines():
    lines = [
        event("wake", 100),
        event("LISTEN • private text", 110),
        event("listening", 245),
        "invalid",
        "null",
        "[]",
        event("ready", 2503),
        event("thinking", 4800),
        event("speaking", 4805),
        event("answered", 5150),
        event("thinking", 5200),
        event("answered", 7100),
        event("stop", 7200),
    ]
    assert list(timings(lines)) == ["wake→listen 145 ms | wake→ready 2403 ms | first handoff 350 ms"]


def test_no_mix_across_pid_boot_or_rearm_and_legacy_logs_do_not_assume_listen_time():
    lines = [
        event("wake", 0),
        event("listening", 100),
        event("ready", 300, "2"),
        event("ready", 400, boot="two"),
        event("armed", 500),
        event("ready", 800),
        event("wake", 1000),
        event("READY • Speak now.", 3800),
        event("off", 4010),
        event("answered", 6000),
    ]
    assert list(timings(lines)) == [
        "wake→listen 100 ms | wake→ready — | first handoff —",
        "wake→listen — | wake→ready 2800 ms | first handoff —",
    ]


def test_report_partial_trace_and_ignore_backwards_or_malformed_markers():
    assert list(
        timings(
            [
                event("wake", 500),
                event("ready", 492),
                event("listening", 632),
                event("answered", 900),
                "{}",
                event("ready", 0),
            ]
        )
    ) == ["wake→listen 132 ms | wake→ready — | first handoff —"]
