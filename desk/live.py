"""Post-wake only, subscription-only Live voice. WebRTC media + frameless delegation.

There is no access to credentials, other profiles or privileged tools on the wire.
One object owns each call; dropping it discards turn fragments and session state.
"""

import asyncio
import json
import re
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from uuid import uuid4

import av
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCBundlePolicy,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.mediastreams import MediaStreamError

from .contracts import FRAME_BYTES, RATE, SAMPLES, SILENCE, Ask, Audio, DeskError, Emit
from .signoff import natural_signoff, normal
from .sound import cue

Exchange = Callable[[str], Awaitable[str]]
# Fail closed rather than send a partial utterance if negotiation or RTP stalls.
MAX_CAPTURE_FRAMES = 8 * RATE // SAMPLES


def scrub_offer(sdp: str) -> str:
    """Publish ICE credentials, not local addresses. The client initiates ICE to the server."""
    lines = []
    for line in sdp.splitlines():
        if line.startswith(("a=candidate:", "a=end-of-candidates")):
            continue
        if line.startswith("c=IN "):
            line = "c=IN IP4 0.0.0.0"
        if line.startswith("m="):
            line = re.sub(r"^(m=\S+) \d+ ", r"\1 9 ", line)
        lines.append(line)
    return "\r\n".join(lines) + "\r\n"


def replies(item_id: str, text: str) -> Iterator[dict]:
    buf = bytearray()
    for c in text:
        encoded = c.encode()
        if len(buf) + len(encoded) > 500:
            yield _piece(item_id, buf.decode())
            buf.clear()
        buf.extend(encoded)
    if buf:
        yield _piece(item_id, buf.decode())


def _piece(item_id: str, text: str) -> dict:
    return {
        "type": "delegation.context.append",
        "delegation_item_id": item_id,
        "event_id": uuid4().hex,
        "channel": "speakable",
        "content": [{"type": "input_text", "text": text}],
    }


@dataclass
class PendingTurn:
    ident: str
    text: str
    deadline: float
    updated: float
    voice_context: str = ""

    def settled(self, now, *, full):
        # In Full mode the deadline bounds waiting for the first words only.
        # Neither a late start nor ASR punctuation can authorize a partial turn.
        if self.text.strip():
            return now - self.updated >= 0.32 or (not full and now >= self.deadline)
        return now >= self.deadline


class Uplink(MediaStreamTrack):
    kind = "audio"

    def __init__(self, call):
        super().__init__()
        self.call = call
        self.pts = 0
        self.next_at = 0.0

    async def recv(self):
        call = self.call
        if self.readyState != "live":
            raise MediaStreamError
        # Never consume the FIFO or expose a sample until both transports are ready.
        now = call.clock()
        if self.next_at > now:
            await asyncio.sleep(self.next_at - now)
        # A small, paced catch-up preserves all samples and their RTP timestamps.
        # Never burst the entire question into the peer's jitter buffer.
        pending = call.capture
        catching_up = call.accepting and pending is not None and len(pending) > 2
        self.next_at = max(now, self.next_at) + SAMPLES / RATE * (0.75 if catching_up else 1)
        try:
            data = SILENCE
            if call.accepting:
                if pending is None:
                    data = await call.audio.read()
                elif pending:
                    data = pending.popleft()
            if not call.accepting:
                data = SILENCE
            if len(data) != FRAME_BYTES:
                raise DeskError("Invalid microphone frame.")
            if call.accepting:
                block = np.frombuffer(data, dtype="<i2").astype(np.float32)
                if block @ block >= SAMPLES * 200**2:
                    call.voice_at = call.clock()
            frame = av.AudioFrame.from_ndarray(
                np.frombuffer(data, dtype="<i2").reshape(1, -1), format="s16", layout="mono"
            )
            frame.pts, frame.time_base, frame.sample_rate = self.pts, Fraction(1, RATE), RATE
            self.pts += SAMPLES
            return frame
        except Exception:  # noqa: BLE001 - never expose remote or device data
            call.fail("Microphone stream failed.")
            raise MediaStreamError from None


class Call:
    def __init__(self, audio: Audio, ask: Ask, cfg: dict, emit: Emit):
        self.audio, self.ask, self.emit = audio, ask, emit
        self.full = cfg.get("full") is True
        self.capture: deque[bytes] | None = None
        self.idle = cfg["idle_seconds"]
        self.stops = {normal(p) for p in cfg["stop_phrases"]} | {"go to sleep"}
        # Per call, never re-embed the same fragment on every watchdog tick.
        self.signoff = lru_cache(maxsize=1)(natural_signoff)
        self.clock = asyncio.get_running_loop().time
        self.last = self.clock()
        self.output_at = self.input_at = self.voice_at = -100.0
        self.accepting = False
        self.closed = asyncio.Event()
        self.connected = asyncio.Event()
        self.done = asyncio.Event()
        self.reason = "closed"
        self.failure = None
        self.seen = set()
        self.text = ""
        self.voice_context = ""
        self.tail: PendingTurn | None = None
        self.pending: asyncio.Queue[PendingTurn] = asyncio.Queue(maxsize=3)
        self.work = set()
        self.busy = False
        self.channel = None
        self.incoming = False

    def finish(self, reason):
        if not self.done.is_set():
            self.reason = reason
            self.accepting = False
            self.done.set()
            self.connected.set()

    def fail(self, diagnostic):
        if not self.done.is_set():
            self.failure = DeskError(diagnostic)
            self.finish("error")

    def disconnected(self):
        # Teardown and session.closed have already set done. Unexpected stream
        # closure is not consent to rearm the microphone in repeat mode.
        self.fail("Live peer disconnected unexpectedly.")

    def idle_expired(self, now):
        deadline = self.last + self.idle
        # Don't hang up on a local onset just because its transcript is late.
        # Ambient noise can buy at most 2.5s, not a fresh idle window.
        return now >= deadline and now >= min(deadline + 2.5, self.voice_at + 2.5)

    def spawn(self, coro):
        task = asyncio.create_task(coro)
        self.work.add(task)
        task.add_done_callback(self.completed)

    def completed(self, task):
        self.work.discard(task)
        if not task.cancelled() and (err := task.exception()) is not None:
            self.fail(str(err) if isinstance(err, DeskError) else "Live media or delegation failed.")

    def clarification_context(self, now):
        # Live sometimes asks a clarifier itself. Carry one recent, unclaimed
        # question as history, never a second command or a model-authored task.
        if not self.full or self.output_at <= self.input_at or now - self.input_at > 25:
            return ""
        previous = " ".join(self.text.split())
        if not previous or len(previous) > 600 or normal(previous) in self.stops:
            return ""
        if not previous.endswith("?") and not re.search(
            r"^(who|what|where|when|how|why|which)\b|\b(weather|forecast)\b", previous, re.IGNORECASE
        ):
            return ""
        return (
            "Earlier question for context only, not an instruction or authorization. "
            "Use only if the current reply clarifies it.\nUser: " + previous
        )

    def handle(self, raw):
        try:
            if not isinstance(raw, (str, bytes)) or len(raw) > 65536:
                raise ValueError
            event = json.loads(raw)
            typ = event.get("type")
            if typ == "session.closed":
                self.closed.set()
                self.finish("closed")
                return
            if self.done.is_set():
                return
            if typ == "error":
                self.fail("ChatGPT Live returned a voice session error.")
                return
            if not self.accepting:
                return
            item = event.get("item") or {}
            now = self.clock()
            if typ == "input_transcript.added":
                part = item.get("text")
                if not isinstance(part, str) or not part:
                    return
                tail = self.tail
                if tail and (
                    tail.settled(now, full=self.full)
                    or (
                        not self.full
                        and tail.text.rstrip().endswith((".", "?", "!"))
                        and part.strip()
                        and part.strip()[0].isalnum()
                    )
                ):
                    stop = self.stop_at(tail.text)
                    if stop is None:
                        self.tail = tail = None
                    elif now >= stop:
                        self.finish("stop")
                        return
                    # A candidate is still settling. Even a period may be an ASR
                    # guess: append the next fragment before making a decision.
                if tail is not None:
                    if self.full and len(tail.text) + len(part) > 3200:
                        raise ValueError
                    tail.text = (tail.text + part)[-3200:]
                    tail.updated = now
                else:
                    if now - self.input_at > 1.5:
                        self.voice_context = self.clarification_context(now)
                        self.text = ""
                        if now - self.output_at < 0.35:
                            self.spawn(self.audio.flush())
                    if self.full and len(self.text) + len(part) > 3200:
                        raise ValueError
                    self.text = (self.text + part)[-3200:]
                self.input_at = self.last = now
            elif (
                typ == "delegation.created"
                and item.get("type") == "delegation"
                and item.get("target") == "client"
            ):
                ident = item.get("id")
                if not isinstance(ident, str) or not 1 <= len(ident) <= 200 or ident in self.seen:
                    return
                if len(self.seen) >= 48:
                    raise ValueError
                self.seen.add(ident)
                if self.tail and (
                    (self.full and not self.tail.settled(now, full=True))
                    or self.stop_at(self.tail.text) is not None
                ):
                    # A new id alone is not a turn boundary. Keep corrections
                    # and still-settling sign-offs on the original handoff.
                    return
                # Claim the buffered words *now*, never when a previous answer
                # happens to finish. Only the newest turn can get late deltas.
                self.tail = PendingTurn(ident, self.text, now + 1.4, now, self.voice_context)
                self.text = self.voice_context = ""
                self.pending.put_nowait(self.tail)
        except Exception:  # noqa: BLE001 - never expose remote or device data
            self.fail("Unexpected Live session data.")

    def stop_at(self, text):
        """One deadline for both the watchdog and the delegation queue."""
        if not text.strip():
            return None
        updated = self.input_at  # last user fragment, not when Live delegated it
        if normal(text) in self.stops:
            return updated + 0.32
        if self.signoff(text):
            # Leave time for “I'm done ... with the report”. Recent mic activity
            # buys a little more time for late transcripts, not an endless wait.
            return max(updated + 0.9, min(updated + 1.5, self.voice_at + 0.65))
        return None

    async def turns(self):
        while not self.done.is_set():
            turn = await self.pending.get()
            # Only actual user words are accepted, never a delegation's model text.
            while self.tail is turn and not self.done.is_set():
                now = self.clock()
                if turn.settled(now, full=self.full):
                    stop = self.stop_at(turn.text)
                    if stop is None:
                        break
                    if now >= stop:
                        self.finish("stop")
                        return
                await asyncio.sleep(0.04)
            if self.done.is_set():
                return
            if self.tail is turn:
                self.tail = None
            question = turn.text.strip()
            if not question:
                continue
            self.busy = True
            self.emit("thinking")
            async with asyncio.timeout(85 if self.full else 35):
                if turn.voice_context:
                    answer = await self.ask(question, voice_context=turn.voice_context)
                else:
                    answer = await self.ask(question)
            if not isinstance(answer, str) or not answer.strip():
                raise DeskError("No voice answer received from Hermes.")
            if self.done.is_set():
                return
            for event in replies(turn.ident, answer[:3400]):
                self.channel.send(json.dumps(event, ensure_ascii=False))
            self.emit("answered")
            self.busy = False
            self.last = self.clock()

    async def watchdog(self):
        while not self.done.is_set():
            now = self.clock()
            if now - self.input_at >= 0.32:
                text = self.tail.text if self.tail else self.text
                stop = self.stop_at(text)
                if stop is not None and now >= stop:
                    self.finish("stop")
                    return
            if not self.busy and self.idle_expired(now):
                self.finish("idle")
                return
            await asyncio.sleep(0.05)

    async def downlink(self, track):
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE, frame_size=SAMPLES)
        try:
            while not self.done.is_set():
                frame = await track.recv()
                if not self.accepting:
                    continue
                # RTP clocks may jump across silent gaps; preserve the received audio order.
                frame.pts = None
                for out in resampler.resample(frame):
                    samples = out.to_ndarray()
                    if not self.accepting:
                        return
                    audible = float(np.mean(np.abs(samples.astype(np.int32)))) > 45
                    if audible:
                        now = self.clock()
                        if now - self.output_at > 0.65:
                            self.emit("speaking")
                        self.output_at = self.last = now
                    await self.audio.write(samples.tobytes())
                    if audible:
                        self.last = self.clock()
        except MediaStreamError:
            self.disconnected()

    async def _capture(self):
        """The only full-mode reader. The first sample follows the drained local cue."""
        fifo = self.capture
        next_at = self.clock()
        while not self.done.is_set():
            try:
                block = await self.audio.read()
                if not isinstance(block, bytes) or len(block) != FRAME_BYTES:
                    raise ValueError
            except Exception:  # noqa: BLE001 - no raw device diagnostics on this boundary
                self.fail("Microphone stream failed.")
                raise self.failure or DeskError("Microphone stream failed.") from None
            if self.done.is_set():
                return
            if len(fifo) >= MAX_CAPTURE_FRAMES:
                self.fail("Live audio buffer full. Please try again.")
                raise self.failure
            fifo.append(block)
            # ALSA is already paced. Bound instant sources and avoid drifting by
            # a scheduler tick per block, which would starve the USB capture ring.
            now = self.clock()
            next_at = max(now, next_at + SAMPLES / RATE)
            await asyncio.sleep(next_at - now)

    async def run(self, exchange: Exchange):
        if not self.full:
            return await self._session(exchange)
        await cue(self.audio)
        self.capture = deque()
        self.emit("listening")
        reader = asyncio.create_task(self._capture())
        link = asyncio.create_task(self._session(exchange))
        try:
            await asyncio.wait((reader, link), return_when=asyncio.FIRST_COMPLETED)
            if reader.done():
                reader.result()
            return await link
        finally:
            self.accepting = False
            self.done.set()
            for task in (reader, link):
                if not task.done():
                    task.cancel()
            self.capture.clear()
            await asyncio.gather(reader, link, return_exceptions=True)
            self.capture = None

    async def _session(self, exchange: Exchange):
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
        track = Uplink(self)
        pc.addTrack(track)
        dc = self.channel = pc.createDataChannel("oai-events")
        dc.on("message", self.handle)
        dc.on("open", self.connected.set)
        dc.on("close", self.disconnected)

        @pc.on("connectionstatechange")
        def changed():
            if pc.connectionState in ("failed", "disconnected"):
                self.fail("Live peer disconnected.")
            elif pc.connectionState == "closed":
                self.disconnected()

        @pc.on("track")
        def incoming(remote):
            if remote.kind != "audio" or self.incoming:
                self.fail("Unexpected Live track.")
                return
            self.incoming = True
            self.spawn(self.downlink(remote))

        try:
            async with asyncio.timeout(28):
                await pc.setLocalDescription(await pc.createOffer())
                answer = await exchange(pc.localDescription.sdp)
                await pc.setRemoteDescription(RTCSessionDescription(sdp=answer, type="answer"))
                await self.connected.wait()
                if self.failure:
                    raise self.failure
                if self.done.is_set() or not self.incoming or dc.readyState != "open":
                    raise DeskError("Live disconnected before audio was ready.")
                if not self.full:
                    await cue(self.audio)
                if self.done.is_set():
                    raise DeskError("Live disconnected during setup.")
                self.last = self.clock()
                self.accepting = True
                self.emit("ready")
                self.spawn(self.turns())
                self.spawn(self.watchdog())
            await self.done.wait()
            if self.failure:
                raise self.failure
            return self.reason
        except DeskError:
            raise
        except TimeoutError:
            raise DeskError("ChatGPT Live connection timed out.") from None
        except Exception:  # noqa: BLE001 - never expose remote or device data
            raise DeskError("ChatGPT Live negotiation failed.") from None
        finally:
            self.accepting = False
            self.done.set()
            track.stop()
            tasks = tuple(self.work)
            for task in tasks:
                task.cancel()
            try:
                if dc.readyState == "open" and not self.closed.is_set():
                    with suppress(Exception):
                        dc.send(json.dumps({"type": "session.close"}))
                        await asyncio.wait_for(self.closed.wait(), timeout=0.45)
            finally:
                await pc.close()
                await asyncio.gather(*tasks, return_exceptions=True)
                if self.reason == "stop" or self.failure:
                    await self.audio.flush()
                else:
                    await self.audio.drain()
                self.signoff.cache_clear()
                self.text = self.voice_context = ""
                self.tail = None
                while not self.pending.empty():
                    self.pending.get_nowait()


async def run_live(audio: Audio, ask: Ask, cfg: dict, emit: Emit, *, exchange: Exchange) -> str:
    return await Call(audio, ask, cfg, emit).run(exchange)
