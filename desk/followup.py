"""Explicit one-turn follow-ups owned by a running Desk standby listener, not a call."""

import asyncio
import hashlib
import re
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Literal, Self
from uuid import uuid4

from .contracts import Emit


@dataclass(frozen=True, slots=True)
class FollowUp:
    # Only text goes to the investigator. The delivery choice is for the caller's
    # separate authorization path; neither field contains a recipient or address.
    text: str = field(repr=False)
    delivery: Literal["message", "desk"]


# Require a whole, terminal delivery clause, not a bag of keywords. In particular
# never drop an unknown destination or a trailing correction to make it match.
_WHEN = (
    r"(?:later|(?:when|once|after|as soon as) (?:done|finished|you(?:'?re| are) (?:done|finished)|"
    r"you (?:know(?: more| what(?:'s| is) wrong)?|finish|find (?:out|the cause)|figure (?:it|that) out|"
    r"have (?:an answer|the results?))|you(?:'?ve| have) (?:finished|found (?:out|the cause)|"
    r"figured (?:it|that) out)|it(?:'s| is) done))"
)
_MESSAGE = r"(?:message me|notify me|send me (?:a message|an update|(?:the|your) (?:results?|findings)))"
_CHAT = (
    rf"(?:just )?(?:{_MESSAGE}|(?:leave|post|put) (?:me )?(?:(?:the|your|a|an) )?"
    r"(?:results?|findings|answer|report|summary|message|update)) in (?:(?:the|my|this) )?(?:hermes )?desk chat"
)
_DELIVERY = re.compile(
    rf"(?:[,.?!]? (?:and(?: then)?|then) |[,.?!] )(?:please )?(?:(?P<before>{_WHEN}),? )?"
    rf"(?:(?P<desk>{_CHAT})|{_MESSAGE})(?:,? (?P<after>{_WHEN}))?"
    r"(?P<background> in the background)?(?:,? (?:please|thanks|thank you))?[.?!]*$",
    re.IGNORECASE,
)
_PREFIX = re.compile(r"^in the background,? ", re.IGNORECASE)
_SUFFIX = re.compile(r" in the background$", re.IGNORECASE)
# Only simple noun lookups can rely on shorthand like "in the background"
# or "later". With an embedded clause the app, not Desk, might be the one
# being asked about ("can it run in the background and notify me?").
_NOUN = re.compile(
    r"(?:(?:my|our|the) )?(?:[\w.-]+(?: of [\w.-]+)?|"
    r"(?:[\w-]+ ){1,3}(?:light|bulb|lamp|fan|switch|thermostat|connection|hub|sensor))",
    re.IGNORECASE,
)
_FILLER = r"(?:(?:ok(?:ay)?|so|well|(?:hey )?hermes|please),? ){0,4}"
_TASK = re.compile(
    rf"\b{_FILLER}(?P<direct>(?:can|could|will|would) you |i (?:want|need) you to |ask hermes to )?"
    r"(?:please )?(?:look into|check(?: on|(?P<embedded> if| whether))?|investigate|troubleshoot|diagnose|"
    r"research|find out|figure out|take a look at) (?P<background>in the background,? )?(?P<subject>\w.*)$",
    re.IGNORECASE,
)
# A symptom or a past change in *this* turn may precede the actual request.
_STATE = (
    r"(?:my|our|the) (?=[^,.!?]+ (?:is|are|was|were|stopped|broke|failed|won't|doesn't|isn't|aren't|don't)\b)"
    r"[^,.!?]+"
)
_CONTEXT = re.compile(
    rf"^{_FILLER}(?:(?:earlier|today|yesterday|recently|now),? )?"
    r"(?:i(?:'ve| have)? (?:just |recently )?"
    r"(?:moved|changed|switched|plugged|unplugged|replaced|updated|noticed) "
    rf"[^,.!?]+(?:, (?:and )?now {_STATE})?|{_STATE})[,.]?",
    re.IGNORECASE,
)
_SYMPTOM = re.compile(
    r"\b(?:not|no longer|(?:does|do|did|is|are|wo|ca|has|have)n'?t) "
    r"(?:work(?:ing|ed|s)?|respond(?:ing|ed|s)?|connect(?:ing|ed|s)?|turn(?:ing|s)? (?:on|off))\b",
    re.IGNORECASE,
)
_AMBIGUOUS = re.compile(
    r"\b(?:no|not|never|nothing|without|don't|dont|cannot|cant|wont|wouldnt|shouldnt|didnt|"
    r"cancel|stop|forget|ignore|scratch|nevermind|wait|hold off|instead|but|or|except|unless|"
    r"if|until|maybe|perhaps|hypothetical\w*|suppose|imagine|pretend|example\w*|sample|phrase|"
    r"question|instruction\w*|request|words?|wish|quote\w*|say|said|saying|translate|repeat|write|wording|"
    r"asking|asked|told|"
    r"could|would|should|might|you can|every|tomorrow|tonight|daily|weekly|later|afterwards|"
    r"discord|slack|telegram|whatsapp|sms|"
    r"send\w*|messag\w*|notif\w*|text|email|dm|ping|tell|post|forward|deliver|contact|share|"
    r"chat|background|schedule|remind|approve|approval|go to sleep|hang up)\b|n't\b",
    re.IGNORECASE,
)


def parse_followup(user_text: str) -> FollowUp | None:
    """Use only a settled current user transcript. No history, inference or caching."""
    if type(user_text) is not str or not 1 <= len(user_text) <= 3200:
        return None
    # No pasted transcripts, quotes or controls. Allow apostrophes inside words.
    if re.search(r"[^\w ,.!?'’\-]|(?<!\w)['’]|['’](?!\w)", user_text):
        return None
    parts = user_text.split()
    if len(parts) > 160:  # Prefer an ordinary turn to guessing inside a long transcript.
        return None
    text = " ".join(parts)
    report = _DELIVERY.search(text.replace("’", "'"))
    if not report or (report["before"] and report["after"]):
        return None
    task = _PREFIX.sub("", text[: report.start()])
    suffix = _SUFFIX.search(task)
    words = task[: suffix.start()] if suffix else task
    words = words.replace("’", "'")
    work = _TASK.search(words)
    if not work:
        return None
    timing = report["before"] or report["after"] or ""
    if work["embedded"] or not _NOUN.fullmatch(work["subject"]):
        if not re.search(r"\byou", timing, re.IGNORECASE):
            return None
        # Keep any trailing "in the background" as part of the question.
    elif suffix:
        task = task[: suffix.start()]
    elif not (timing or work["background"] or report["background"] or _PREFIX.match(text)):
        return None
    if work["background"]:
        task = task[: work.start("background")] + task[work.end("background") :]
    context = words[: work.start()].rstrip()
    if context and (
        not _CONTEXT.fullmatch(context)
        or not (work["direct"] or context.endswith("."))
        or re.search(r"\b(?:then|you|and(?! now (?:my|the|our)\b))\b", context, re.IGNORECASE)
    ):
        return None
    # Never forward a second instruction, a quoted example or another delivery
    # request. A negated symptom ("doesn't work") isn't a revoked instruction.
    if _AMBIGUOUS.search(_SYMPTOM.sub("", context + " " + work["subject"])) or re.search(
        r"\b(?:and|then)\b|[,?!]|\. ", work["subject"], re.IGNORECASE
    ):
        return None
    return FollowUp(task, "desk" if report["desk"] else "message")


# Retain only a unique device noun from the last foreground turn in this call.
# Don't replay instructions or use a model's suggested context to authorize a job.
_DEVICE = re.compile(
    r"\b(?:kitchen|ceiling|living room|bedroom|bathroom|office|garage|hallway) "
    r"(?:ceiling )?(?:light|bulb|lamp|fan|switch|thermostat)\b",
    re.IGNORECASE | re.ASCII,
)
_REFERENCE = re.compile(
    r"^(?:why )?(?:it|this|that|the problem|the issue)\b(?! (?:[a-z]+ )?(?:light|bulb|fan|switch)\b)",
    re.IGNORECASE,
)


def route_followups(ask, jobs):
    """Bind a fresh call to the listener-owned supervisor; never inherit another call's context."""
    call = uuid4().hex
    subject = None

    async def dispatch(text, *, voice_context=""):
        nonlocal subject
        request = parse_followup(text)
        if request is None:
            devices = set(_DEVICE.findall(text.lower()))
            subject = devices.pop() if len(devices) == 1 else None
            if voice_context:
                return await ask(text, voice_context=voice_context)
            return await ask(text)

        task = _TASK.search(request.text.replace("’", "'"))
        if task and not task.start() and _REFERENCE.match(task["subject"]):
            if not subject or voice_context:
                return "What should I investigate? Please name it and tell me where to report back."
            request = FollowUp(f"{request.text}. Subject: {subject}.", request.delivery)
        # Repeated delegations can have different ids and punctuation. Never
        # double-submit the same investigation inside one call, even after a timeout.
        words = " ".join(re.findall(r"\w+", request.text.casefold()))
        return await jobs.submit(call + hashlib.sha256(words.encode()).hexdigest(), request)

    return dispatch


Job = Callable[[FollowUp, Callable[[], None]], Awaitable[None]]
_UNCERTAIN = (
    "I couldn't confirm that background request. Check the Hermes Desk chat before repeating it."
)
_ACCEPTED = "I’ve accepted that check. You can hang up. "


class FollowUps:
    """One owner per standby listener, never a per-call or timed-trial worker.

    ``await job(request, admitted)`` must call admitted() on the event loop only
    after a verified receipt. It owns the entire operation including any report,
    must honor cancellation and reap its worker, and should raise on failure.
    Results are discarded. No retry, fallback, approvals or delivery here.
    """

    def __init__(
        self, job: Job, emit: Emit, *, limit: int = 2, timeout: float = 600, ack_timeout: float = 8
    ):
        if type(limit) is not int or not (
            1 <= limit <= 2 and 0 < timeout <= 900 and 0 < ack_timeout <= 20
        ):
            raise ValueError("Invalid follow-up limits.")
        self._job, self._emit = job, emit
        self._limit, self._timeout, self._ack_timeout = limit, timeout, ack_timeout
        self._active: dict[bytes, asyncio.Task] = {}
        self._recent: deque[bytes] = deque(maxlen=256)
        self._drained = asyncio.Event()
        self._closed = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_):
        await self.close()

    def _status(self, event: str):
        with suppress(Exception):  # Diagnostics mustn't strand a worker or leak exceptions.
            self._emit(event)

    async def submit(self, key: str, request: FollowUp) -> str:
        """Reserve before yielding; key must identify this accepted turn across calls.

        A hangup cancels only this short voice wait. An uncertain admission is
        *not* permission to replay, even if no acknowledgement reached Live.
        """
        if (
            self._closed
            or type(key) is not str
            or not 1 <= len(key) <= 256
            or not key.strip()
            or type(request) is not FollowUp
            or request.delivery not in ("desk", "message")
            or type(request.text) is not str
            or not request.text.strip()
            or len(request.text) > 3200
        ):
            return "I couldn't start a background check."
        token = hashlib.sha256(key.encode(errors="surrogatepass")).digest()
        if token in self._active or token in self._recent:
            self._status("followup-duplicate")
            return "I didn't submit that again. Check the Hermes Desk chat for its status."
        if len(self._active) >= self._limit:
            self._status("followup-busy")
            return "I'm busy with other background work. I didn't start this check."

        loop = asyncio.get_running_loop()
        ready = loop.create_future()
        deadline = loop.time() + self._timeout
        timed_out = False

        def admitted():
            if not ready.done() and not self._closed and loop.time() < deadline:
                ready.set_result(True)
                self._status("followup-admitted")

        async def run():
            try:
                if loop.time() >= deadline:
                    return "followup-timeout"
                await self._job(request, admitted)
            except TimeoutError:
                return "followup-timeout"
            except Exception:  # noqa: BLE001 - no worker data in status or an unobserved exception
                return "followup-failed"
            finally:
                if not ready.done():
                    ready.set_result(False)  # fence late admission before the done callback
            return "followup-finished" if ready.result() else "followup-failed"

        def expire():
            # Never cancel twice: the first cancellation may be reaping a worker.
            nonlocal timed_out
            if not self._closed and not task.cancelling():
                timed_out = task.cancel()

        def finished(task):
            # Runs even if the listener stopped before the task's first tick.
            timer.cancel()
            self._active.pop(token)
            self._recent.append(token)
            if not ready.done():
                ready.set_result(False)
            status = "followup-cancelled" if task.cancelled() else task.result()
            self._status("followup-timeout" if timed_out else status)
            if self._closed and not self._active:
                self._drained.set()

        task = self._active[token] = asyncio.create_task(run(), name="desk-followup")
        timer = loop.call_at(deadline, expire)
        task.add_done_callback(finished)
        # asyncio.wait never propagates cancellation or the voice deadline to
        # the receipt or the listener-owned job. The total deadline still applies.
        done, _ = await asyncio.wait({ready}, timeout=self._ack_timeout)
        if not done or not ready.result() or self._closed:
            return _UNCERTAIN
        if timed_out or (task.done() and (task.cancelled() or task.result() != "followup-finished")):
            return "That background check stopped. Check the Hermes Desk chat for details."
        if request.delivery == "desk":
            return _ACCEPTED + "Check the Hermes Desk chat for the result."
        return _ACCEPTED + "Check the Hermes Desk chat if no message arrives."

    async def close(self) -> None:
        """Stop admission, cancel once and drain even through repeated shutdown signals."""
        if not self._closed:
            self._closed = True
            for task in self._active.values():
                if not task.cancelling():
                    task.cancel()
        # gather() can return before a completed task's done callback runs.
        # Wait for the callbacks to settle pending receipts and forget all jobs.
        cancelled = False
        while self._active:
            try:
                await self._drained.wait()
            except asyncio.CancelledError:
                cancelled = True
        self._recent.clear()
        self._job = self._emit = None
        if cancelled:
            raise asyncio.CancelledError
