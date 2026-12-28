"""Generated speech only: selected live ChatGPT subscription, real Hermes and an optional local voice.

No room devices. Optional WAV is the synthetic test reply only. Requires --live
because even the local-speech check uses a real Hermes subscription text turn.
"""

import argparse
import asyncio
import logging
import os
import time
import wave
from collections import deque
from contextlib import nullcontext

import numpy as np
import soxr

from desk.__main__ import conversation, prepare
from desk.chained import _load_whisper
from desk.config import default_model, load_config
from desk.contracts import RATE, SILENCE, DeskError
from desk.live import run_live, scrub_offer
from desk.runtime import supervise
from desk.subscription import subscription
from desk.wake import Detector

from .generated import Generator


class SimulatedDesk:
    def __init__(self, maker, follow_up, local, natural=False, *, full=False):
        self.full = full
        self.early_voice = False
        self.chirp_at = None
        self.wake_at = None
        self.natural = natural
        prompt = (
            "What color do you get when you mix blue and yellow paint, and why?"
            if natural or local
            else "Please ask Hermes, what color do you get when you mix blue and yellow paint?"
        )
        follow = (
            "Now repeat just the name of that color, please."
            if natural or local
            else "Please ask Hermes to repeat just the name of that color."
        )
        self.wake = deque([SILENCE] * 20 + maker.frames("Hey Hermes!", repeatable=True) + [SILENCE] * 60)
        gap = 2 if full else 40
        self.questions = [deque([SILENCE] * gap + maker.frames(prompt, repeatable=True))]
        if follow_up:
            self.questions.append(deque(maker.frames(follow, repeatable=True)))
        stop = "That's all I needed." if full else "Go to sleep."
        self.stop = deque(maker.frames(stop, repeatable=True))
        self.delegations = [0 for _ in self.questions]
        self.local = local
        self.started = time.monotonic()
        self.events = []
        self.outputs = [[] for _ in self.questions]
        self.armed = False
        self.ready = False
        self.last_audio = None
        self.got_answer = False
        self.turn = 0
        self.sent = False

    def emit(self, event):
        print(f"{time.monotonic() - self.started:05.2f} {event}", flush=True)
        self.events.append(event)
        if event == "armed":
            self.armed = True
        elif event == "wake":
            self.armed = False
            self.wake_at = time.monotonic()
        elif event in ("listening", "ready"):
            self.ready = True
            if self.local and self.got_answer:
                self.advance()
        elif event == "thinking":
            if self.turn < len(self.outputs):
                self.delegations[self.turn] += 1
                self.outputs[self.turn].clear()
                self.last_audio = None
        elif event == "answered" or (event == "speaking" and self.local):
            self.got_answer = True
        elif event in ("closed", "idle", "stop", "stopped", "limit", "call-limit", "off"):
            self.ready = False

    def advance(self):
        self.turn += 1
        self.got_answer = False
        self.last_audio = None

    async def read(self):
        if self.armed:
            if not self.wake:
                raise DeskError("Generated wake phrase missed.")
            return self.wake.popleft()
        if not self.ready:
            raise DeskError("Tried to read between stages.")
        if not self.local and self.last_audio and time.monotonic() - self.last_audio > 1.8:
            self.advance()
        if self.turn < len(self.questions):
            q = self.questions[self.turn]
            frame = q.popleft() if q else SILENCE
            if (
                self.full
                and "ready" not in self.events
                and np.abs(np.frombuffer(frame, dtype="<i2")).max() > 500
            ):
                self.early_voice = True
            return frame
        if self.stop:
            self.sent = True
            return self.stop.popleft()
        return SILENCE

    async def write(self, frame, *, chirp=False):
        if chirp and self.full:
            if self.chirp_at is None:
                self.chirp_at = time.monotonic()
            # Simulate actual playback time; no physical output.
            await asyncio.sleep(len(frame) / (2 * RATE))
            return
        if chirp or not self.ready or self.turn >= len(self.outputs):
            return
        direct = self.natural and not self.delegations[self.turn] and not self.questions[self.turn]
        if self.got_answer or direct:
            self.outputs[self.turn].append(frame)
            if np.abs(np.frombuffer(frame, dtype="<i2").astype(np.int32)).mean() > 60:
                self.last_audio = time.monotonic()

    async def flush(self):
        pass

    async def drain(self):
        pass

    async def discard_input(self):
        pass

    def check(self, reason, filename):
        if self.full:
            if not self.early_voice or self.chirp_at is None or self.wake_at is None:
                raise DeskError("Generated test did not exercise post-chirp speech during connection.")
            print(
                f"Synthetic wake to first cue frame: {(self.chirp_at - self.wake_at) * 1000:.1f} ms; early speech: yes"
            )
        handoffs = self.events.count("thinking")
        print("Delegations:", handoffs, "; spoken end:", self.sent and reason in ("stop", "stopped"))
        print("Per-question handoffs:", self.delegations)
        if not self.natural and (
            handoffs != len(self.questions) or any(n != 1 for n in self.delegations)
        ):
            raise DeskError("Did not observe exactly one Hermes handoff per test question.")
        stt = _load_whisper("base")
        for turn, out in enumerate(self.outputs):
            raw = b"".join(out)
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            voiced = np.flatnonzero(np.abs(pcm) > 0.015)
            if not len(voiced):
                raise DeskError("No voiced frames.")
            begin = max(0, voiced[0] - RATE // 5)
            end = min(len(pcm), voiced[-1] + RATE // 4)
            test = soxr.resample(pcm[begin:end], RATE, 16000)
            parts, _ = stt.transcribe(test, language="en", beam_size=3, condition_on_previous_text=False)
            words = " ".join(p.text for p in parts).casefold()
            heard = "green" in words
            print(
                f"Turn {turn + 1}: audible_seconds={(end - begin) / RATE:.2f}; local_Whisper_heard_green={heard}"
            )
            if not heard:
                raise DeskError("Spoken answer failed the independent word check.")
            if filename and turn == 0:
                with open(filename, "xb") as dest, wave.open(dest, "wb") as f:
                    f.setnchannels(1)
                    f.setsampwidth(2)
                    f.setframerate(RATE)
                    f.writeframes(raw[2 * begin : 2 * end])
        if not self.sent or reason not in ("stop", "stopped"):
            raise DeskError("Spoken hangup not confirmed.")


def local_server(maker):
    from .piper_server import loopback

    return loopback(maker.voice)


async def check(args):
    cfg = dict(load_config(), idle_seconds=10, call_seconds=75)
    if cfg["provider"] != "gpt-live":
        raise DeskError("This proof expects default gpt-live settings.")
    if args.full:
        cfg["full"] = True
    maker = Generator(args.model)
    with local_server(maker) if args.local_speech else nullcontext() as url:
        if url:
            cfg.update(provider="local", local_model="piper", local_voice="default", local_url=url)
        python = await prepare("run", cfg)
        desk = SimulatedDesk(maker, args.follow_up, args.local_speech, args.natural, full=args.full)

        async def call():
            if "wake" not in desk.events:
                raise DeskError("Voice link attempted before wake.")
            if not args.transport_only:
                return await conversation(desk, cfg, python, desk.emit)

            async def exchange(offer):
                return await subscription(python, scrub_offer(offer))

            async def fixture(question):
                return "The voice transport test color is emerald green."

            return await run_live(desk, fixture, cfg, desk.emit, exchange=exchange)

        reason = await supervise(
            desk,
            cfg,
            desk.emit,
            gate=lambda: Detector(default_model(), cfg["threshold"], cfg["confirmations"]),
            call=call,
            seconds=80,
            once=True,
        )
    desk.check(reason, args.save_test_reply)


def main():
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help="Local Piper model for the synthetic caller")
    p.add_argument("--live", action="store_true", required=True, help="Use your ChatGPT subscription")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--full",
        action="store_true",
        help="Test early speech and natural hangup with a real Desk gateway chat",
    )
    group.add_argument(
        "--natural",
        action="store_true",
        help="Direct conversation test: do not request or require delegation. Still counts handoffs.",
    )
    group.add_argument(
        "--transport-only", action="store_true", help="Use a fixed test response, not an agent"
    )
    group.add_argument(
        "--local-speech", action="store_true", help="Use offline Whisper + temporary local Piper"
    )
    p.add_argument(
        "--follow-up", action="store_true", help="Ask for the same color again, without naming it"
    )
    p.add_argument(
        "--save-test-reply", help="Create a new WAV of only the first generated test response"
    )
    args = p.parse_args()
    print(
        ("Offline speech" if args.local_speech else "Subscription WebRTC")
        + " / "
        + (
            "fixed fixture (no agent)"
            if args.transport_only
            else "natural conversation; direct voice answers allowed"
            if args.natural
            else "real Hermes handoff required"
        )
    )
    try:
        asyncio.run(check(args))
    except DeskError as e:
        print(str(e))
        return 1
    except Exception:  # noqa: BLE001 - sanitized failure at the external library boundary
        print("Voice proof could not finish. Check local test dependencies and output path.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
