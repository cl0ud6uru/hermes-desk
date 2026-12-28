"""Hermes Desk. Default command is a read-only check. Nothing runs at boot."""

import argparse
import asyncio
import logging
import os
import re
import resource
import signal
import stat
from functools import partial
from pathlib import Path

from .config import assert_default_profile, default_model, hermes_python, load_config
from .contracts import DeskError
from .followup import FollowUps, route_followups
from .preferences import PREFS, load, load_voice
from .runtime import paired, supervise
from .signoff import local_model
from .sound import cue
from .subscription import subscription
from .wake import Detector

LABELS = {
    "armed": "LOCAL • Say “Hey Hermes” and wait for the rising tone.",
    "wake": "WAKE • Hey Hermes detected locally.",
    "connecting": "LINK • Opening one voice session. Wait for the tone.",
    "listening": "LISTEN • Speak now. Connecting to Live.",
    "ready": "READY • Connected. Speak now.",
    "thinking": "HERMES • Thinking.",
    "tool": "HERMES • Tool finished.",
    "tool-web": "HERMES • Web tool finished.",
    "tool-home": "HERMES • Home Assistant tool finished.",
    "followup-admitted": "FOLLOWUP • Accepted.",
    "followup-finished": "FOLLOWUP • Report ready.",
    "followup-failed": "FOLLOWUP • Investigation or delivery unconfirmed.",
    "followup-timeout": "FOLLOWUP • Deadline reached.",
    "followup-cancelled": "FOLLOWUP • Cancelled.",
    "followup-busy": "FOLLOWUP • Capacity reached.",
    "followup-duplicate": "FOLLOWUP • Not resubmitted.",
    "tool-terminal": "HERMES • Terminal tool finished.",
    "tool-error": "HERMES • Tool reported an error.",
    "control": "HERMES • Input needed on screen; no voice approval.",
    "answered": "HERMES • Answer sent to the voice.",
    "speaking": "VOICE • Speaking.",
    "idle": "CLOSED • Idle timeout.",
    "closed": "CLOSED • Remote hangup.",
    "stop": "CLOSED • Spoken hangup.",
    "stopped": "CLOSED • Spoken hangup.",
    "limit": "CLOSED • Trial time is up.",
    "call-limit": "CLOSED • Call time limit.",
    "off": "OFF • Listener stopped.",
}


def emit(event):
    if event in LABELS:
        print(LABELS[event], flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "action", nargs="?", choices=["doctor", "wake-test", "run", "standby"], default="doctor"
    )
    p.add_argument("--seconds", type=int, help="Wall-clock cap, including standby and playback")
    p.add_argument("--repeat", action="store_true", help="Re-arm until the overall time limit")
    p.add_argument("--config", type=Path, help="Optional TOML overrides")
    p.add_argument(
        "--elevenlabs-key-file", type=Path, help="Explicit private key file; ElevenLabs run only"
    )
    p.add_argument(
        "--piper",
        action="store_true",
        help="One Piper trial with saved voice, speed and gain (3%% initially)",
    )
    p.add_argument("--full", action="store_true", help="Use normal Hermes tools and history for Live")
    args = p.parse_args(argv)
    if args.action == "standby":
        if (
            not args.full
            or args.seconds is not None
            or args.repeat
            or args.config
            or args.piper
            or args.elevenlabs_key_file
        ):
            p.error("Use standby --full alone; stop manually to end local listening")
        return args
    if args.piper and (args.action != "run" or args.repeat or args.config or args.elevenlabs_key_file):
        p.error("--piper requires one run without provider overrides")
    if args.seconds is None:
        args.seconds = 30 if args.action == "wake-test" else 90
    if args.full and (
        args.action != "run"
        or args.piper
        or args.repeat
        or args.config
        or args.elevenlabs_key_file
        or args.seconds > 180
    ):
        p.error("--full requires one default Live run of at most 180 seconds")
    if not 1 <= args.seconds <= 86400:
        p.error("seconds must be from 1 to 86400")
    return args


def private_key(path: Path) -> str:
    """Only invoked for a selected ElevenLabs run; never a privileged/root file read."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as file:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise ValueError
            raw = file.read(260)
            if len(raw) > 258:
                raise ValueError
            value = raw.decode("ascii").rstrip("\r\n")
            if not re.fullmatch(r"[!-~]{1,256}", value):
                raise ValueError
            return value
    except (OSError, ValueError):
        raise DeskError("Use a private owner-only ElevenLabs key file, mode 600.") from None


def preload_live():
    """Load local codecs, worker classes and cue data, not a cloud session."""
    from . import brain, live
    from .sound import chirp_pcm

    chirp_pcm(down=False)
    chirp_pcm(down=True)
    return brain.Brain, live.run_live, live.scrub_offer


async def prepare(action, cfg):
    if action == "wake-test":
        return None
    assert_default_profile()
    python = hermes_python()
    if cfg["provider"] == "gpt-live":
        await subscription(python)
        if cfg.get("full") is True and action != "doctor":
            preload_live()
    else:
        from .chained import validate_chained

        validate_chained(cfg)
        if action == "run":
            if cfg["provider"] == "elevenlabs" and not re.fullmatch(
                r"[!-~]{1,256}", os.getenv("ELEVENLABS_API_KEY", "")
            ):
                raise DeskError("ElevenLabs requires ELEVENLABS_API_KEY or a private key file.")
            from .chained import _load_whisper

            try:
                await asyncio.to_thread(_load_whisper, cfg["whisper_model"])
            except Exception:  # noqa: BLE001 - sanitize model paths
                raise DeskError("Check the offline Whisper cache before listening.") from None
    return python


def listener_followups(python, report=emit):
    """Only full standby owns work that can outlive a call. No audio in these workers."""
    from .brain import Brain

    async def job(request, admitted):
        destination = {"message": "phone", "desk": "chat"}[request.delivery]
        async with Brain(python, full=True, destination=destination, admitted=admitted) as worker:
            if await worker.ask(request.text) != "reported":
                raise DeskError("Follow-up not confirmed.")

    return FollowUps(job, report, timeout=255)


async def conversation(audio, cfg, python, report=emit, *, followups=None):
    if cfg["provider"] == "gpt-live":
        Brain, run_live, scrub_offer = preload_live()

        full = cfg.get("full") is True

        async def offer(sdp):
            if full:
                return await subscription(python, scrub_offer(sdp), full=True)
            return await subscription(python, scrub_offer(sdp))

        async def session(ask):
            if full and followups is not None:
                ask = route_followups(ask, followups)
            return await run_live(audio, ask, cfg, report, exchange=offer)

        brain = Brain(python, full=True, report=report) if full else Brain(python)
        return await paired(brain, session)
    if cfg["provider"] in ("elevenlabs", "local"):
        from .brain import Brain
        from .chained import run_chained

        async def session(ask):
            await cue(audio)
            return await run_chained(audio, ask, cfg, report)

        return await paired(Brain(python), session)
    raise DeskError("Unsupported voice provider.")


async def start(args, piper_url=None, settings=None):
    from .dell import DellAudio, inspect_device

    cfg = load_config(args.config)
    if args.full:
        if cfg["provider"] != "gpt-live":
            raise DeskError("Full tools require ChatGPT Live.")
        cfg["full"] = True
        print(
            "FULL • Anyone in earshot can use normal Hermes tools. Requests are saved in a separate chat.",
            flush=True,
        )
    if settings is not None:
        if not settings.volume or not settings.chirp_volume:
            raise DeskError("Desk output is muted. Unmute both voice and chirps before listening.")
        cfg["gain"] = settings.gain
    chirp_gain = settings.chirp_gain if settings is not None else cfg["gain"]
    if args.piper:
        if not piper_url:
            raise DeskError("Local Piper is unavailable.")
        cfg.update(provider="local", local_url=piper_url, local_voice="default", local_model="piper")
    if args.elevenlabs_key_file:
        if args.action != "run" or cfg["provider"] != "elevenlabs":
            raise DeskError("A key file may only be used for an explicit ElevenLabs run.")
        os.environ["ELEVENLABS_API_KEY"] = private_key(args.elevenlabs_key_file)
    make_gate = partial(Detector, default_model(), cfg["threshold"], cfg["confirmations"])
    if args.piper:

        class TrialGate(Detector):
            def __exit__(self, *exc):
                super().__exit__(*exc)
                print(f"Local wake peak: {self.peak:.2f}", flush=True)

        make_gate = partial(TrialGate, default_model(), cfg["threshold"], cfg["confirmations"])
    device = inspect_device()
    if args.action == "doctor":
        print("Hermes Desk • no audio devices opened; no Live call")
        print("Dell MH3021P:", "present" if device["present"] else "missing or ambiguous")
        print("Direct access:", "yes" if device["accessible"] else "no; use a scoped trial")
        with make_gate():
            print("Local detector: Hey Hermes loaded")
        print(
            f"Provider: {cfg['provider']} • idle {cfg['idle_seconds']} s • call cap {cfg['call_seconds']} s"
        )
        await prepare(args.action, cfg)
        if cfg["provider"] == "gpt-live":
            print("ChatGPT subscription: selected • automatic paid fallback: disabled")
        else:
            print("Alternative speech settings valid; provider not contacted.")
        return 0 if device["present"] else 2
    if not device["present"] or not device["accessible"]:
        raise DeskError("Dell missing or not accessible. Check doctor or use the scoped trial.")
    python = await prepare(args.action, cfg)
    if python:
        mode = "local meaning + commands" if await asyncio.to_thread(local_model) else "basic + commands"
        print(f"Hangup: {mode}", flush=True)
    print(
        "Local wake test only."
        if not python
        else "After the tone: "
        + cfg["provider"]
        + " • All nearby speech may be heard. Say “I’m done” or “go to sleep” to hang up.",
        flush=True,
    )
    print(f"Dell voice gain: {cfg['gain']:.1%} • chirp gain: {chirp_gain:.1%}", flush=True)
    if args.piper:
        from .chained import _play, _synthesize

        async with asyncio.timeout(8):
            greeting = await _synthesize("Hello. Piper is ready.", cfg, "")
    if args.action == "standby":
        async with (
            listener_followups(python) as jobs,
            DellAudio(gain=cfg["gain"], chirp_gain=chirp_gain, standby=True) as audio,
        ):

            async def live_call():
                audio.begin_call(load(PREFS))
                return await conversation(audio, cfg, python, followups=jobs)

            await supervise(
                audio,
                cfg,
                emit,
                gate=make_gate,
                call=live_call,
                seconds=None,
                once=False,
                after_call=audio.end_call,
            )
        return 0
    async with DellAudio(gain=cfg["gain"], chirp_gain=chirp_gain) as audio:
        if args.piper:
            await _play(audio, greeting)
            print("Piper greeting playback complete.", flush=True)
        call = partial(conversation, audio, cfg, python) if python else None
        reason = await supervise(
            audio, cfg, emit, gate=make_gate, call=call, seconds=args.seconds, once=not args.repeat
        )
    return 3 if reason == "limit" and not args.repeat else 0


async def foreground(args):
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    # asyncio.run already turns Ctrl+C into task cancellation.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, task.cancel)
    settings = None
    if args.action != "doctor" and args.config is None and (args.piper or PREFS.exists()):
        settings = load(PREFS)
    if args.piper:
        from tools.piper_server import loopback

        with loopback(load_voice(settings)) as url:
            return await start(args, url, settings)
    return await start(args, settings=settings)


def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    logging.disable(logging.CRITICAL)
    args = parse()
    if os.geteuid() == 0:
        print("Do not run the Desk client as root.")
        return 2
    try:
        return asyncio.run(foreground(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("Stopped.")
        return 130
    except DeskError as exc:
        print("Desk:", exc)
        return 2
    except Exception:  # noqa: BLE001 - never print provider exceptions or audio content
        print("Desk: audio or provider failed. Stopped with no fallback.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
