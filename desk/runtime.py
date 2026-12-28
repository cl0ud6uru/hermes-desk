"""Own user-started listening and bounded calls. No retries after failures or account changes."""

import asyncio
from contextlib import AsyncExitStack, suppress

from .contracts import Audio, DeskError, Emit
from .sound import cue


async def paired(brain, session):
    """Only after wake: open the peer and start Hermes in parallel, never warm the cloud in standby.

    Fail closed if setup fails on either side; a hangup during initialization must
    reap the starting worker too. No text turn runs until the worker is ready.
    """
    async with AsyncExitStack() as stack:
        ready = asyncio.create_task(stack.enter_async_context(brain))

        async def ask(text, *, voice_context=""):
            worker = await asyncio.shield(ready)
            if voice_context:
                return await worker.ask(text, voice_context=voice_context)
            return await worker.ask(text)

        voice = asyncio.create_task(session(ask))
        try:
            await asyncio.wait({ready, voice}, return_when=asyncio.FIRST_COMPLETED)
            if ready.done():
                ready.result()
            return await voice
        finally:
            for task in (ready, voice):
                if not task.done():
                    task.cancel()
            await asyncio.gather(ready, voice, return_exceptions=True)


async def supervise(
    audio: Audio,
    cfg: dict,
    emit: Emit,
    *,
    gate,
    call,
    seconds: float | None,
    once: bool,
    after_call=None,
) -> str:
    """The only caller of `call` is the post-wake branch. None means local test."""
    in_call = False
    overall = asyncio.timeout(seconds)
    try:
        async with overall:
            while True:
                with gate() as detector:
                    await audio.discard_input()
                    emit("armed")
                    while not detector.feed(await audio.read()):
                        pass
                emit("wake")
                await audio.discard_input()
                if call is None:
                    await cue(audio)
                    reason = "wake"
                else:
                    in_call = True
                    emit("connecting")
                    active = asyncio.timeout(cfg["call_seconds"])
                    try:
                        async with active:
                            reason = await call()
                    except TimeoutError:
                        if not active.expired():
                            raise DeskError("Voice transport timed out.") from None
                        await audio.flush()
                        reason = "call-limit"
                    await audio.discard_input()
                    await cue(audio, down=True)
                    if after_call is not None:
                        after_call()
                    in_call = False
                    emit(reason)
                if once:
                    return reason
                # Ignore room echo. The next listener gets a new detector and a clean capture ring.
                await asyncio.sleep(0.65)
    except TimeoutError:
        if not overall.expired():
            raise DeskError("Voice transport timed out.") from None
        if in_call:
            with suppress(Exception):
                async with asyncio.timeout(1):
                    await audio.flush()
                    await cue(audio, down=True)
        emit("limit")
        return "limit"
    finally:
        with suppress(Exception):
            async with asyncio.timeout(1):
                await audio.flush()
        emit("off")
