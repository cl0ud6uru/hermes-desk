"""Small, locked-down audio preferences shared by the panel and foreground Desk trials."""

import hashlib
import json
import os
import stat
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from .contracts import DeskError

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / ".local/voices"
PREFS = ROOT / ".local/panel/audio.json"
REVISION = "6992629d6fdfcf57cbf19cae34e747a532a390f6"


@dataclass(frozen=True)
class Voice:
    name: str
    accent: str
    file: str
    sha256: str
    config_sha256: str


VOICES = {
    "lj": Voice(
        "LJ",
        "American",
        "en_US-ljspeech-medium.onnx",
        "6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22",
        "141d612cc0a95ed7efc1ca936b845c2364967f2e9217c5dbfcf69fc4d6c65860",
    ),
    "ryan": Voice(
        "Ryan",
        "American",
        "en_US-ryan-medium.onnx",
        "33b53106e049f68a51f014e4fa10bf5a04e0f7d6668692dc05228cc4554c1d71",
        "d29061675e660113d51f81650e922134d94cab750271f9ce2bcb05121f925a60",
    ),
    "alba": Voice(
        "Alba",
        "British",
        "en_GB-alba-medium.onnx",
        "1f9da809b6da1ef4190bb5dd6cce4f4af803274539e9cf9e0693085150bac3d7",
        "ed4b1f015a8aae5eb26d4bdeed7b712c660f5698a0dd954aa6df9c8be60b900b",
    ),
}


@dataclass(frozen=True)
class Settings:
    volume: int = 3
    voice: str = "lj"
    speed: int = 100
    chirp_volume: int = 3

    def __post_init__(self):
        if (
            type(self.volume) is not int
            or not 0 <= self.volume <= 50
            or type(self.chirp_volume) is not int
            or not 0 <= self.chirp_volume <= 50
            or type(self.speed) is not int
            or not 75 <= self.speed <= 125
            or type(self.voice) is not str
            or self.voice not in VOICES
        ):
            raise ValueError("Invalid audio settings")

    @classmethod
    def parse(cls, data):
        if type(data) is not dict or set(data) != {"volume", "voice", "speed", "chirp_volume"}:
            raise ValueError("Invalid audio settings")
        return cls(**data)

    @property
    def gain(self):
        return self.volume / 100

    @property
    def chirp_gain(self):
        return self.chirp_volume / 100

    def json(self):
        return asdict(self)


def load(path=PREFS):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(f.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
                or info.st_size > 256
            ):
                raise ValueError
            data = json.loads(f.read(257))
            # Old files had one shared level. Upgrade only on disk read, never on a web write.
            if type(data) is dict and set(data) == {"volume", "voice", "speed"}:
                data["chirp_volume"] = data["volume"]
            return Settings.parse(data)
    except FileNotFoundError:
        return Settings()
    except (OSError, ValueError, RecursionError):
        raise DeskError("Invalid saved audio settings. Check the panel settings file.") from None


def save(settings: Settings, path=PREFS):
    if type(settings) is not Settings:
        raise ValueError
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete_on_close=False) as f:
        json.dump(settings.json(), f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
        os.replace(f.name, path)
    if load(path) != settings:
        raise DeskError("Audio preferences could not be verified.")


def _valid(model: Voice, folder):
    try:
        for suffix, expected in (("", model.sha256), (".json", model.config_sha256)):
            p = folder / (model.file + suffix)
            if p.is_symlink() or not p.is_file():
                return False
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    return False
        return True
    except OSError:
        return False


def installed(folder=MODELS):
    return {k: v for k, v in VOICES.items() if _valid(v, folder)}


def load_voice(settings: Settings, folder=MODELS):
    model = VOICES[settings.voice]
    if not _valid(model, folder):
        raise DeskError("Install and verify the selected Piper voice first.")
    from functools import partial
    from types import SimpleNamespace

    from piper_tts import PiperVoice, SynthesisConfig

    engine = PiperVoice.load(folder / model.file)
    config = SynthesisConfig(length_scale=100 / settings.speed)
    return SimpleNamespace(synthesize_wav=partial(engine.synthesize_wav, syn_config=config))
