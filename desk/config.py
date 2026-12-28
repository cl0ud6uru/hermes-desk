"""Config is data only. No automatic alternate providers, URLs or executables."""

import os
import tomllib
from pathlib import Path

from .contracts import DeskError

BASE = Path(__file__).resolve().parent.parent / "desk.toml"
STRINGS = {
    "provider",
    "local_url",
    "local_model",
    "local_voice",
    "whisper_model",
    "elevenlabs_voice_id",
    "elevenlabs_model",
}
BOUNDS = {
    "idle_seconds": (5, 60),
    "call_seconds": (10, 300),
    "gain": (0.02, 0.5),
    "threshold": (0.3, 0.99),
    "confirmations": (2, 8),
}


def load_config(path: Path | None = None) -> dict:
    try:
        cfg = tomllib.loads(BASE.read_text())
        if path is not None:
            cfg.update(tomllib.loads(path.read_text()))
        if set(cfg) != STRINGS | set(BOUNDS) | {"stop_phrases"}:
            raise ValueError
        for k in STRINGS:
            if not isinstance(cfg[k], str) or len(cfg[k]) > 500:
                raise ValueError
        if cfg["provider"] not in ("gpt-live", "elevenlabs", "local"):
            raise ValueError
        for key, (lo, hi) in BOUNDS.items():
            val = cfg[key]
            if type(val) not in (int, float) or not lo <= val <= hi:
                raise ValueError
            if key not in ("threshold", "gain") and type(val) is not int:
                raise ValueError
        phrases = cfg["stop_phrases"]
        if (
            cfg["idle_seconds"] >= cfg["call_seconds"]
            or not isinstance(phrases, list)
            or not 1 <= len(phrases) <= 16
            or any(
                not isinstance(p, str) or not p.strip() or len(p) > 64 or not any(c.isalpha() for c in p)
                for p in phrases
            )
        ):
            raise ValueError
        return cfg
    except (KeyError, ValueError, OSError, TypeError):
        raise DeskError("Invalid Desk settings. Check the example and provider name.") from None


def assert_default_profile() -> None:
    """Never combine the default subscription with a different profile's worker."""
    home = Path.home() / ".hermes"
    configured = Path(os.getenv("HERMES_HOME") or home)
    if configured.resolve() != home.resolve() or os.getenv("HERMES_PROFILE", "default") not in (
        "",
        "default",
    ):
        raise DeskError("Hermes Desk needs the default profile. No profile was switched.")


def hermes_python() -> str:
    # Do NOT resolve the symlink: Python needs to see its original venv.
    override = os.environ.get("HERMES_DESK_PYTHON")
    choices = (
        [Path(override)]
        if override
        else list((Path.home() / ".hermes/installs").glob("*/environments/*/venv/bin/python3"))
    )
    if (
        len(choices) != 1
        or not choices[0].is_absolute()
        or not choices[0].is_file()
        or not os.access(choices[0], os.X_OK)
    ):
        raise DeskError("Select the installed Hermes interpreter with HERMES_DESK_PYTHON.")
    return str(choices[0])


def default_model() -> Path:
    model = "speech/wake_word/wakewords/hey_hermes.tflite"
    try:
        packaged = Path(hermes_python()).parents[2] / "workspace" / model
        if packaged.is_file():
            return packaged
    except (DeskError, IndexError):
        pass
    return Path.home() / ".hermes/hermes-agent" / model
