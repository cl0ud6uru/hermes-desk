"""No network, transcription, recording, or history on the idle path."""

from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyopen_wakeword import OpenWakeWord, OpenWakeWordFeatures
from soxr import ResampleStream

from .contracts import FRAME_BYTES, RATE, DeskError

WINDOW_BYTES = 2560  # 80 ms at 16 kHz, int16


@dataclass
class Streak:
    threshold: float
    confirmations: int
    count: int = 0

    def score(self, confidence: float) -> bool:
        self.count = self.count + 1 if confidence >= self.threshold else 0
        if self.count < self.confirmations:
            return False
        self.count = 0
        return True


class Detector:
    def __init__(self, path: Path, threshold: float = 0.6, confirmations: int = 3):
        self.streak = Streak(threshold, confirmations)
        self.peak = 0.0
        self.samples = bytearray()
        self.resampler = ResampleStream(RATE, 16000, 1, dtype="int16", quality="MQ")
        self.features = self.model = None
        try:
            if not path.is_file():
                raise ValueError
            self.features = OpenWakeWordFeatures.from_builtin()
            self.model = OpenWakeWord.from_model(path)
            # Prime feature windows with silence, not the previous room session.
            for _ in range(120):
                self.feed(bytes(FRAME_BYTES))
        except Exception:  # noqa: BLE001 - sanitized failure at the external library boundary
            self.close()
            raise DeskError("Cannot load the local Hey Hermes model.") from None

    def feed(self, frame: bytes) -> bool:
        if not self.model or len(frame) != FRAME_BYTES:
            raise DeskError("Invalid wake input or closed detector.")
        block = self.resampler.resample_chunk(np.frombuffer(frame, dtype="<i2"))
        self.samples.extend(block.tobytes())
        while len(self.samples) >= WINDOW_BYTES:
            chunk = bytes(self.samples[:WINDOW_BYTES])
            del self.samples[:WINDOW_BYTES]
            for embedding in self.features.process_streaming(chunk):
                for score in self.model.process_streaming(embedding):
                    self.peak = max(self.peak, score)
                    if self.streak.score(score):
                        return True
        return False

    def close(self):
        for unit in (self.features, self.model):
            if unit is not None:
                with suppress(Exception):
                    unit.close()
        self.features = self.model = None
        self.samples.clear()
        self.resampler.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
