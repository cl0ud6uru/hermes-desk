"""One private Hermes interpreter per voice call. The Desk process never loads Hermes auth."""

import asyncio
import json
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Self

from .brain_worker import MAX_FRAME, MAX_INPUT, MAX_REPLY, valid_text
from .contracts import DeskError

_WORKER = Path(__file__).with_name("brain_worker.py").resolve()
_START_TIMEOUT = 20
_TURN_TIMEOUT = 35
_ERROR = "Hermes is unavailable."


class Brain:
    """A single call. Cancellation or any worker error ends the call, never retries it."""

    def __init__(self, hermes_python: str, *, full=False, report=None, destination=None, admitted=None):
        if destination is not None:
            if full is not True or destination not in ("chat", "phone") or not callable(admitted):
                raise DeskError(_ERROR)
        elif admitted is not None:
            raise DeskError(_ERROR)
        self._destination = destination
        self._admitted = admitted
        self._submitted = False
        self._full = full
        self._report = report
        self._python = hermes_python
        self._proc: asyncio.subprocess.Process | None = None
        self._home: tempfile.TemporaryDirectory | None = None
        self._io = asyncio.Lock()
        self._closing: asyncio.Task | None = None
        self._started = False

    async def __aenter__(self) -> Self:
        if self._started:
            raise DeskError(_ERROR)
        self._started = True
        try:
            # AIAgent unconditionally creates a sessions directory. Give it a fresh,
            # empty Linux tmpfs home, owned by the parent so SIGKILL can't strand it.
            self._home = tempfile.TemporaryDirectory(dir="/dev/shm", prefix="hermes-desk-")
            env = {"HOME": str(Path.home())}
            worker = _WORKER
            if self._full:
                worker = _WORKER.with_name("gateway_worker.py")
                env.update(PATH="/usr/bin:/bin", LANG="C.UTF-8")
            else:
                env.update(
                    HERMES_SAFE_MODE="1", HERMES_IGNORE_USER_CONFIG="1", HERMES_DISABLE_LAZY_INSTALLS="1"
                )
            async with self._io, asyncio.timeout(_START_TIMEOUT):
                self._proc = await asyncio.create_subprocess_exec(
                    self._python,
                    "-IBu",
                    str(worker),
                    *(["--investigate", self._destination] if self._destination else []),
                    cwd=self._home.name,
                    env=env,
                    limit=MAX_FRAME,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                if await self._receive(self._proc, "ready") is not True:
                    raise ValueError
                return self
        except asyncio.CancelledError:
            await self._close()
            raise
        except Exception:  # noqa: BLE001 - do not expose paths or child protocol errors
            await self._close()
        raise DeskError(_ERROR)

    async def __aexit__(self, *_):
        await self._close()

    async def _receive(self, proc, key):
        while True:
            line = await proc.stdout.readline()
            if not line.endswith(b"\n") or len(line) > MAX_FRAME:
                raise ValueError
            frame = json.loads(line)
            if type(frame) is not dict:
                raise ValueError
            if frame.keys() == {key}:
                return frame[key]
            if not (self._full and key == "answer" and frame.keys() == {"event"}):
                raise ValueError
            if frame["event"] == "admitted" and self._submitted and self._admitted is not None:
                callback, self._admitted = self._admitted, None
                callback()
                continue
            if frame["event"] not in {
                "tool",
                "tool-web",
                "tool-home",
                "tool-terminal",
                "tool-error",
                "control",
            }:
                raise ValueError
            if self._report:
                self._report(frame["event"])

    async def ask(self, text: str, *, voice_context: str = "") -> str:
        proc = self._proc
        if proc is None or self._io.locked() or not valid_text(text, MAX_INPUT):
            raise DeskError(_ERROR)
        timeout = 80 if self._full else _TURN_TIMEOUT
        if self._destination:
            if self._submitted or voice_context != "":
                raise DeskError(_ERROR)
            self._submitted = True
            timeout = 240
        request = {"text": text}
        if voice_context != "":
            if not self._full or not valid_text(voice_context, 800):
                raise DeskError(_ERROR)
            request["voice_context"] = voice_context
        try:
            async with self._io, asyncio.timeout(timeout):
                frame = json.dumps(request, ensure_ascii=False).encode() + b"\n"
                proc.stdin.write(frame)
                await proc.stdin.drain()
                answer = await self._receive(proc, "answer")
                if not valid_text(answer, MAX_REPLY):
                    raise ValueError
                if self._destination and (
                    self._admitted is not None or answer not in ("reported", "incomplete", "unconfirmed")
                ):
                    raise ValueError
                return answer
        except asyncio.CancelledError:
            await self._close()
            raise
        except Exception:  # noqa: BLE001 - never attach JSON errors, which may contain speech
            await self._close()
        raise DeskError(_ERROR)

    async def _close(self):
        if self._closing is None:
            proc, self._proc = self._proc, None
            if proc is not None:
                with suppress(ProcessLookupError):
                    if self._full:
                        proc.terminate()
                    else:
                        proc.kill()
            self._closing = asyncio.create_task(self._reap(proc))
        # Even repeated cancellations must wait for the one shared reaper.
        cancelled = False
        while not self._closing.done():
            try:
                await asyncio.shield(self._closing)
            except asyncio.CancelledError:
                cancelled = True
            except Exception:  # noqa: BLE001 - inspect only success/failure, never disclose details
                break
        if self._closing.cancelled():
            raise asyncio.CancelledError
        failed = self._closing.exception() is not None
        if cancelled:
            raise asyncio.CancelledError
        if failed:
            raise DeskError(_ERROR)

    async def _reap(self, proc):
        try:
            if proc is not None:
                # Let a pending ask see EOF first. Drain paused, over-limit stdout
                # too: wait() alone can hang when the pipe is full.
                async with self._io:
                    try:
                        async with asyncio.timeout(3 if self._full else None):
                            await proc.communicate()
                    except TimeoutError:
                        with suppress(ProcessLookupError):
                            proc.kill()
                        await proc.communicate()
                    finally:
                        await proc.wait()
        finally:
            if self._home is not None:
                self._home.cleanup()
