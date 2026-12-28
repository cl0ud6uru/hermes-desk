"""Local, freshly synthesized test inputs. No microphones, recorded people or saved audio."""

from pathlib import Path

import numpy as np
import soxr
from piper_tts import PiperVoice, SynthesisConfig

from desk.config import default_model, load_config
from desk.contracts import FRAME_BYTES, RATE, SILENCE
from desk.wake import Detector


class Generator:
    def __init__(self, model: str):
        self.voice = PiperVoice.load(str(Path(model)))

    def frames(self, text: str, speed: float = 1.0, *, repeatable: bool = False) -> list[bytes]:
        # Fix randomness for transport regressions only. The wake-validation command
        # deliberately retains pronunciation and pacing variation.
        cfg = SynthesisConfig(
            noise_scale=0.0 if repeatable else 0.20,
            noise_w_scale=0.0 if repeatable else 0.25,
            length_scale=speed,
        )
        output = bytearray()
        for chunk in self.voice.synthesize(text, cfg):
            data = np.frombuffer(chunk.audio_int16_bytes, dtype="<i2")
            output.extend(soxr.resample(data, chunk.sample_rate, RATE).tobytes())
        if not output:
            raise RuntimeError("Empty synthesized test input")
        output.extend(bytes(-len(output) % FRAME_BYTES))
        return [bytes(output[i : i + FRAME_BYTES]) for i in range(0, len(output), FRAME_BYTES)]


def trial(frames, cfg):
    with Detector(default_model(), cfg["threshold"], cfg["confirmations"]) as gate:
        hit = any(gate.feed(frame) for frame in [SILENCE] * 25 + frames + [SILENCE] * 75)
        return hit, round(gate.peak, 4)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    maker, cfg = Generator(args.model), load_config()
    positives, negatives = [], []
    for label, text, speeds in (
        (True, "Hey Hermes!", [0.9, 1, 1.1]),
        (True, "Hey, Hermes.", [1]),
        (False, "Hey, how are you?", [1]),
        (False, "Turn up the volume.", [1]),
        (False, "Computer, what time is it?", [1]),
        (False, "I heard the news today.", [1]),
        (False, "Can you hear me?", [1]),
        (False, "Hey Harry!", [1]),
    ):
        for speed in speeds:
            hit, peak = trial(maker.frames(text, speed), cfg)
            (positives if label else negatives).append(hit)
            print(f"{text} ({speed}) -> wake={hit}; peak={peak:.4f}")
    print(
        f"Generated only: {sum(positives)}/{len(positives)} wakes; "
        f"{sum(negatives)}/{len(negatives)} false wakes."
    )
    return int(not any(positives) or any(negatives))


if __name__ == "__main__":
    raise SystemExit(main())
