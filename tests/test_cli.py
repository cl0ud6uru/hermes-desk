from pathlib import Path

import pytest

from desk import __main__ as cli
from desk.config import load_config
from desk.contracts import DeskError
from tools import trial


def test_help_shows_default_gain(capsys):
    with pytest.raises(SystemExit) as caught:
        cli.parse(["--help"])
    assert caught.value.code == 0
    assert "3% initially" in " ".join(capsys.readouterr().out.split())


def test_default_no_device_open():
    assert cli.parse([]).action == "doctor"
    for n in ("0", "-1", "86401"):
        with pytest.raises(SystemExit):
            cli.parse(["run", "--seconds", n])
    assert cli.parse(["run"]).seconds == 90
    assert cli.parse(["wake-test"]).seconds == 30
    assert not cli.parse(["run"]).repeat


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--repeat"],
        ["run", "--config", "other.toml"],
        ["run", "--elevenlabs-key-file", "key"],
        ["wake-test"],
        ["doctor"],
    ],
)
def test_single_piper_trial_only(argv):
    with pytest.raises(SystemExit):
        cli.parse([*argv, "--piper"])
    assert cli.parse(["run", "--piper"]).piper


def test_explicit_local_config(tmp_path):
    path = tmp_path / "local.toml"
    path.write_text('provider="local"')
    cfg = load_config(path)
    assert cfg["provider"] == "local" and cfg["idle_seconds"] == 30


def test_trial_command_does_not_change_groups_persistently():
    cmd = trial.command(3, "wake-test", 30, False, None)
    assert "DevicePolicy=closed" in cmd
    assert "PrivateNetwork=yes" in cmd
    assert "NoNewPrivileges=yes" in cmd and "SupplementaryGroups=audio" in cmd
    assert "--collect" in cmd and "--wait" in cmd and "--pipe" in cmd
    assert any(a.startswith("RuntimeMaxSec=") for a in cmd)
    assert {s for s in cmd if s.startswith("DeviceAllow=")} == {
        "DeviceAllow=/dev/snd/controlC3 rw",
        "DeviceAllow=/dev/snd/pcmC3D0c rw",
        "DeviceAllow=/dev/snd/pcmC3D0p rw",
    }
    assert not any("token" in s.lower() or "key" in s.lower() for s in cmd)
    assert "PrivateNetwork=yes" not in trial.command(1, "run", 90, False, Path("/tmp/example"))
    for invalid in (True, -1, "1", None):
        with pytest.raises(DeskError):
            trial.command(invalid, "run", 90, False, None)


async def test_wake_test_avoids_credentials(monkeypatch):
    def forbidden():
        raise AssertionError("credentials touched")

    monkeypatch.setattr(cli, "hermes_python", forbidden)
    assert await cli.prepare("wake-test", load_config()) is None


def test_sanitized_events(capsys):
    cli.emit("private-test-hint")
    cli.emit("ready")
    out = capsys.readouterr().out
    assert "private-test" not in out and "ready" in out.lower()


def test_standby_is_explicit_and_detached():
    args = cli.parse(["standby", "--full"])
    assert args.full and args.seconds is None
    for options in ([], ["--full", "--repeat"], ["--full", "--seconds", "90"], ["--full", "--piper"]):
        with pytest.raises(SystemExit):
            cli.parse(["standby", *options])
    cmd = trial.command(1, args.action, args.seconds, args.repeat, args.config)
    assert "--unit=hermes-desk-standby.service" in cmd
    assert {"--collect", "DevicePolicy=closed", "Restart=no", "NoNewPrivileges=yes"} <= set(cmd)
    assert not {"--wait", "--pipe", "--seconds"}.intersection(cmd)
    assert not any(a.startswith("RuntimeMaxSec=") for a in cmd)
