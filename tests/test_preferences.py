import json
import os

import pytest

from desk import preferences as prefs
from desk.contracts import DeskError


def test_first_run_quiet_and_does_not_write(tmp_path):
    path = tmp_path / "settings.json"
    s = prefs.load(path)
    assert (s.volume, s.speed, s.voice, s.gain) == (3, 100, "lj", 0.03)
    assert (s.chirp_volume, s.chirp_gain) == (3, 0.03)
    assert not path.exists()


@pytest.mark.parametrize("volume", [0, 4, 20, 50])
def test_old_files_keep_their_exact_gain_until_explicit_save(tmp_path, volume):
    path = tmp_path / "audio.json"
    legacy = {"volume": volume, "speed": 100, "voice": "alba"}
    path.write_text(json.dumps(legacy))
    path.chmod(0o600)
    old = prefs.load(path)
    assert old.volume == old.chirp_volume == volume
    assert json.loads(path.read_text()) == legacy
    with pytest.raises(ValueError):  # stale clients cannot overwrite the new channel
        prefs.Settings.parse(legacy)
    changed = prefs.Settings.parse(legacy | {"chirp_volume": 7})
    prefs.save(changed, path)
    assert prefs.load(path) == changed
    assert changed.gain == volume / 100 and changed.chirp_gain == 0.07
    assert json.loads(path.read_text()) == legacy | {"chirp_volume": 7}


@pytest.mark.parametrize(
    "key,bad",
    [
        ("volume", -1),
        ("volume", 51),
        ("volume", True),
        ("volume", 3.1),
        ("volume", "5"),
        ("chirp_volume", None),
        ("chirp_volume", -1),
        ("chirp_volume", 51),
        ("chirp_volume", False),
        ("chirp_volume", "6"),
        ("chirp_volume", 5.5),
        ("speed", 74),
        ("speed", 126),
        ("speed", False),
        ("speed", float("nan")),
        ("voice", "../file"),
        ("voice", ""),
        ("voice", None),
        ("voice", []),
        ("url", "http://foo"),
    ],
)
def test_strict_only(key, bad):
    data = prefs.Settings().json()
    data[key] = bad
    with pytest.raises(ValueError):
        prefs.Settings.parse(data)


def test_atomic_save_and_muted(tmp_path):
    file = tmp_path / "settings.json"
    for value in [prefs.Settings(0, "ryan", 80), prefs.Settings(50, "alba", 125)]:
        prefs.save(value, file)
        assert file.stat().st_mode & 0o777 == 0o600
        assert prefs.load(file) == value and value.gain == value.volume / 100
        assert json.loads(file.read_text()) == value.json()
    assert list(tmp_path.iterdir()) == [file]


def test_untrusted_file_fails_closed(tmp_path):
    f = tmp_path / "settings.json"
    f.write_text("secret-value")
    for value in (f, tmp_path / "link"):
        if value != f:
            os.symlink(f, value)
        with pytest.raises(DeskError) as exc:
            prefs.load(value)
        assert "secret" not in str(exc.value)


def test_untrusted_model_and_config_rejected(tmp_path):
    model = tmp_path / prefs.VOICES["lj"].file
    model.write_bytes(b"not a model")
    (tmp_path / (model.name + ".json")).write_text("{}")
    assert not prefs.installed(tmp_path)
    with pytest.raises(DeskError):
        prefs.load_voice(prefs.Settings(), tmp_path)
