from pathlib import Path

import pytest

from desk.config import default_model
from desk.contracts import SILENCE, DeskError
from desk.wake import Detector, Streak


def test_only_consecutive_scores_count():
    hits = Streak(0.6, 3)
    assert [hits.score(v) for v in (0.8, 0.7, 0.1, 0.99, 0.7, 0.85, 0.99)] == [
        False,
        False,
        False,
        False,
        False,
        True,
        False,
    ]


def test_bad_model_is_not_substituted_or_disclosed():
    with pytest.raises(DeskError) as info:
        Detector(Path("/missing/private-model.tflite"))
    assert "private-model" not in str(info.value)


def test_bundled_model_negative():
    path = default_model()
    if not path.is_file():
        pytest.skip("Hermes installation required")
    with Detector(path) as gate:
        assert not any(gate.feed(SILENCE) for _ in range(175))
        assert 0 < gate.peak < 0.6
        with pytest.raises(DeskError):
            gate.feed(b"")
    with pytest.raises(DeskError):
        gate.feed(SILENCE)
