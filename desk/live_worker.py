"""One negotiation in Hermes' own interpreter. No API session or fallback route.

The only information returned to Desk is readiness or a single WebRTC answer.
No tokens, provider messages, profile text, room audio or transcripts on stdout.
"""

import contextlib
import json
import logging
import os
import sys
from urllib.error import HTTPError

ORIGIN = "https://chatgpt.com/backend-api/codex"
_INTRO = """You are Hermes, a calm and friendly voice assistant speaking through a desk speakerphone.
Speak naturally and directly. Wait until the user finishes; no interjections or backchannels.
Stop speaking immediately when interrupted. A pause to think is not the end of the question.

One-voice policy: The user is talking to just one assistant. Speak in the first person.
Do not refer to Hermes as another person, an agent, a tool, a client or a helper. Never narrate a handoff.
Do not repeat the wake phrase."""
_LIMITS = """The desk assistant has only this call and a clock. No tools, private data,
other conversations, web, device controls or external actions. Never claim to take actions or remember them."""
_TOOLS = """The regular Hermes assistant has tools and memory. Always delegate weather, web searches,
current information, device and account requests, memories and actions via client delegation.
Delegate the original question even when a detail such as location is missing. Let Hermes ask
for the missing detail. Delegate the reply too, even if it is only a place or a date.
Wait for the returned answer. Never guess a result, claim an unverified action or approve anything."""
_DELEGATE = """

Delegation policy: You are ONLY the voice of Hermes. Hand EVERY question and request to Hermes using
client delegation exactly once. This includes common knowledge, simple facts, explanations, opinions,
advice, arithmetic and follow-ups about what was already said, even a request to repeat a previous answer.
Never answer these yourself, even when you know the answer. Only Hermes supplies the answer.
Handle ONLY greetings, thanks, farewells and 'are you there?' directly, without delegation.
On a clear sign-off (e.g. “I’m done”, “that’s all I needed”) or a request to end the call or go
to sleep, stay silent. The local client handles hangup. Do not delegate a hangup. Thanks alone,
a quote, finishing a task or continuing with another question is not a sign-off.

While waiting, acknowledge a handoff in a few words at most, never give a result or a guess.
When the speakable result arrives, say it as written, once. No attribution or lead-in like 'Hermes says'.
Do not add a sign-off, invitation or another question."""


PERSONA = _INTRO + " " + _LIMITS + _DELEGATE
FULL_PERSONA = _INTRO + " " + _TOOLS + _DELEGATE


def negotiate(live, offer, *, full=False):
    state = live.gpt_live_status(live.voice_section())
    if state.get("auth") != "subscription" or not state.get("available"):
        return {"error": "subscription"}
    cred = live._chatgpt_sign_in(read_only=offer is None)
    if not cred or cred.kind != "subscription" or cred.base_url.rstrip("/") != ORIGIN:
        return {"error": "subscription"}
    if offer is None:
        return {"ready": True}
    if not isinstance(offer, str) or not offer.startswith("v=0") or len(offer) > 65536:
        return {"error": "protocol"}
    # Local to the one-shot worker. Replace privileged assistant instructions; send no history.
    live.live_instructions = lambda *args, **kwargs: FULL_PERSONA if full else PERSONA
    call = live._chatgpt_call(cred, offer, None, timeout_s=12)
    transport = call.get("transport", {})
    answer = transport.get("sdp")
    if (
        call.get("protocol") != "frameless_bidi"
        or call.get("auth_fallback")
        or call.get("release_id")
        or transport.get("type") != "webrtc"
        or not isinstance(answer, str)
        or not answer.startswith("v=0")
        or len(answer) > 65536
    ):
        return {"error": "protocol"}
    return {"answer": answer}


def main():
    logging.disable(logging.CRITICAL)
    raw = sys.stdin.buffer.read(131073)
    with (
        open(os.devnull, "w") as sink,
        contextlib.redirect_stdout(sink),
        contextlib.redirect_stderr(sink),
    ):
        try:
            from speech.voice import live

            req = json.loads(raw)
            result = negotiate(live, req["offer"], full=req.get("full") is True)
        except HTTPError as error:
            result = {
                "error": {401: "subscription", 403: "denied", 429: "limited"}.get(error.code, "rejected")
            }
        except Exception:  # noqa: BLE001 - sanitized failure at the external library boundary
            result = {"error": "unavailable"}
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    main()
