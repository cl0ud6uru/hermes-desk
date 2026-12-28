"""No hardware or network providers. Real local HTTP around a fake short audio job."""

import json
import shutil
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from desk import panel
from desk import preferences as prefs


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for the panel event-loop check")
def test_refresh_during_playback():
    subprocess.run(["node", str(Path(__file__).with_name("panel_refresh.cjs"))], check=True, timeout=10)


class Player:
    def __init__(self):
        self.played = []
        self.started = threading.Event()
        self.done = threading.Event()
        self.finish = threading.Event()

    def __call__(self, settings, sample, cancel, playing):
        self.played.append((settings, sample))
        playing()
        self.started.set()
        while not self.finish.wait(0.01) and not cancel.is_set():
            pass
        self.done.set()
        return True


@contextmanager
def serving(file, player, hardware=lambda: (True, "closed")):
    control = panel.Controller(file, prefs.VOICES, player, hardware)
    with panel.Server(0, control) as srv:
        t = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        t.start()
        try:
            assert srv.server_address[0] == "127.0.0.1"
            url = f"http://127.0.0.1:{srv.server_port}"
            with httpx.Client(base_url=url, trust_env=False, timeout=3) as cli:
                r = cli.get("/api/state")
                assert r.status_code == 200
                cli.headers.update({"X-Desk-Token": r.headers["X-Desk-Token"], "Origin": url})
                yield cli, control
        finally:
            control.stop()
            srv.shutdown()
            t.join(timeout=1)


@pytest.fixture
def ui(tmp_path):
    player = Player()
    with serving(tmp_path / "settings.json", player) as (client, ctrl):
        yield client, player, ctrl


def call(client, path="/api/test", **updates):
    data = {"settings": prefs.Settings().json(), "revision": client.get("/api/state").json()["revision"]}
    if path == "/api/test":
        data["sample"] = "hello"
    return client.post(path, json=data | updates)


def test_no_autoplay_and_no_mic(ui):
    c, p, _ctrl = ui
    r = c.get("/")
    assert r.status_code == 200 and "Hermes Desk" in r.text
    assert r.headers["Referrer-Policy"] == "same-origin"
    assert "microphone=()" in r.headers["Permissions-Policy"]
    assert "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]
    assert "unsafe-inline" not in r.headers["Content-Security-Policy"]
    assert "getUserMedia" not in r.text and not p.played
    data = c.get("/api/state").json()
    assert data["settings"] == prefs.Settings().json()
    assert data["mic"] == "closed" and data["ready"] and data["playback"] == "idle"
    assert "token" not in data
    assert len(data["voices"]) == 3
    for path in ("/api/test", "/api/stop", "/api/save", "/api/mic", "/.local", "/../.env"):
        assert c.get(path).status_code == 404
    assert c.post("/api/mic", json={}).status_code == 404
    assert not p.played


@pytest.mark.parametrize(
    "bad",
    [
        {"Origin": "https://other.test"},
        {"Origin": "null"},
        {"Host": "evil.test"},
        {"X-Desk-Token": "unknown"},
        {"Content-Type": "text/plain"},
        {"Sec-Fetch-Site": "cross-site"},
        {"X-Forwarded-For": "10.0.0.1"},
    ],
)
def test_browser_boundary(ui, bad):
    c, p, _ = ui
    assert c.post("/api/test", json={}, headers=bad).status_code == 403
    assert not p.played


def test_no_host_alias_or_cors(ui):
    c, p, _ = ui
    for h in [
        {"Host": "evil.test"},
        {"Origin": "https://attacker.invalid"},
        {"Sec-Fetch-Site": "cross-site"},
    ]:
        r = c.get("/api/state", headers=h)
        assert r.status_code == 403 and "X-Desk-Token" not in r.headers
        assert "access-control-allow-origin" not in r.headers
    assert c.options("/api/test").status_code >= 400
    assert (
        c.post("/api/save", content="x" * 1200, headers={"Content-Type": "application/json"}).status_code
        == 413
    )
    assert (
        c.post("/api/stop", content=b"{", headers={"Content-Type": "application/json"}).status_code
        == 400
    )
    assert not p.played


def test_only_bounded_settings_and_fixed_phrases(ui):
    c, p, _ = ui
    for kw in [
        {"text": "other"},
        {"sample": "not-a-phrase"},
        {"sample": []},
        {"settings": {}},
        {"settings": prefs.Settings().json() | {"volume": 90}},
        {"settings": prefs.Settings(0).json()},
    ]:
        assert call(c, **kw).status_code == 400
    assert call(c, settings=prefs.Settings(11).json()).status_code == 400
    assert call(c, "/api/save", settings=prefs.Settings(11).json()).status_code == 400
    assert not p.played


def test_draft_test_plays_once_without_saving_and_stop(ui):
    c, player, ctrl = ui
    setting = prefs.Settings(2, "alba", 110)
    assert call(c, settings=setting.json(), sample="count").status_code == 202
    assert player.started.wait(1)
    assert player.played == [(setting, "count")]
    state = c.get("/api/state").json()
    assert state["playback"] == "playing" and state["settings"]["volume"] == 3
    assert call(c).status_code == 409
    assert c.post("/api/stop", json={}).status_code == 200
    assert player.done.wait(1)
    assert ctrl.finished.wait(1)
    assert c.get("/api/state").json()["playback"] == "stopped"


def test_chirp_test_and_save_are_independent(ui):
    c, player, ctrl = ui
    saved = prefs.Settings(4, "alba", 100, chirp_volume=4)
    assert call(c, "/api/save", settings=saved.json()).status_code == 200
    next_settings = saved.json() | {"chirp_volume": 6}
    assert call(c, sample="chirp", settings=next_settings).status_code == 202
    assert player.started.wait(1)
    assert player.played == [(prefs.Settings.parse(next_settings), "chirp")]
    state = c.get("/api/state").json()
    assert state["preview"] == "chirp" and state["settings"] == saved.json()
    assert call(c).status_code == 409
    assert c.post("/api/stop", json={}).status_code == 200
    assert ctrl.finished.wait(1)
    assert call(c, "/api/save", settings=next_settings).status_code == 200
    assert prefs.load(ctrl.file).json() == next_settings
    assert call(c, "/api/save", settings=next_settings | {"volume": 5}).status_code == 200
    assert prefs.load(ctrl.file).chirp_volume == 6
    assert len(player.played) == 1


def test_loud_channels_need_their_own_exact_confirmations(ui):
    c, player, ctrl = ui
    settings = prefs.Settings(25, chirp_volume=12).json()
    for confirm in (
        {},
        {"confirmVolume": 25},
        {"confirmChirpVolume": 12},
        {"confirmVolume": 25, "confirmChirpVolume": 12.0},
        {"confirmVolume": 12, "confirmChirpVolume": 25},
    ):
        assert call(c, "/api/save", settings=settings, **confirm).status_code == 400
    for confirm in ({}, {"confirmVolume": 12}, {"confirmChirpVolume": 11}):
        assert call(c, sample="chirp", settings=settings, **confirm).status_code == 400
    assert not player.played
    both = {"confirmVolume": 25, "confirmChirpVolume": 12}
    assert call(c, "/api/save", settings=settings, **both).status_code == 200
    player.finish.set()
    assert call(c, sample="chirp", settings=settings, confirmChirpVolume=12).status_code == 202
    assert ctrl.finished.wait(1)
    assert call(c, settings=settings, confirmVolume=25).status_code == 202
    assert ctrl.finished.wait(1)
    assert [sample for _, sample in player.played] == ["chirp", "hello"]


@pytest.mark.parametrize("voice,chirp,sample", [(0, 5, "chirp"), (5, 0, "hello")])
def test_only_the_auditioned_channel_must_be_unmuted(ui, voice, chirp, sample):
    c, player, ctrl = ui
    settings = prefs.Settings(voice, chirp_volume=chirp).json()
    muted = "hello" if sample == "chirp" else "chirp"
    assert call(c, sample=muted, settings=settings).status_code == 400
    player.finish.set()
    assert call(c, sample=sample, settings=settings).status_code == 202
    assert ctrl.finished.wait(1) and len(player.played) == 1


def test_complete_only_after_drain(ui):
    c, p, ctrl = ui
    assert call(c).status_code == 202
    assert p.started.wait(1) and c.get("/api/state").json()["playback"] == "playing"
    p.finish.set()
    assert ctrl.finished.wait(1)
    assert c.get("/api/state").json()["playback"] == "complete"


def test_save_is_persistent_and_rejects_stale_edits(tmp_path):
    f = tmp_path / "audio.json"
    player = Player()
    with serving(f, player) as (c, _ctrl):
        rev = c.get("/api/state").json()["revision"]
        choice = prefs.Settings(2, "ryan", 93)
        r = call(c, "/api/save", settings=choice.json())
        assert r.status_code == 200 and r.json()["settings"] == choice.json()
        assert call(c, "/api/save", revision=rev).status_code == 409
        assert call(c, revision=rev).status_code == 409
        assert not player.played
    with serving(f, player) as (c, _ctrl):
        assert c.get("/api/state").json()["settings"] == choice.json()
        assert call(c, "/api/save", settings=prefs.Settings(0).json()).status_code == 200
        assert not player.played


@pytest.mark.parametrize("state", [(False, "unknown"), (True, "active"), (True, "unknown")])
def test_block_if_unavailable_or_capturing(tmp_path, state):
    player = Player()
    with serving(tmp_path / "prefs.json", player, lambda: state) as (c, _ctrl):
        assert call(c).status_code == 409
        assert call(c, sample="chirp").status_code == 409
        assert not player.played


def test_private_failure_sanitized(tmp_path, capsys):
    def fail(*args):
        raise RuntimeError("PRIVATE-TEST-PATH")

    with serving(tmp_path / "prefs.json", fail) as (c, ctrl):
        assert call(c).status_code == 202 and ctrl.finished.wait(1)
        data = c.get("/api/state").json()
        assert data["playback"] == "failed"
        assert "PRIVATE" not in json.dumps(data)
    assert "PRIVATE" not in str(capsys.readouterr())
