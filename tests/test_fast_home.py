"""No installed agent, gateway or home is used. Native dispatch is the write boundary."""

import asyncio
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from desk import fast_home as home

SID = "desk-test-session"
OFF = "Can you turn off the ceiling light"
SEARCH = "mcp__ha_mcp__ha_search"
READ = "mcp__ha_mcp__ha_call_read_tool"
WRITE = "mcp__ha_mcp__ha_call_write_tool"


def result(body):
    return json.dumps({"result": json.dumps(body)})


def light(state="on", **overrides):
    return {
        "entity_id": "light.example_ceiling",
        "state": state,
        "friendly_name": "Ceiling Light",
        "domain": "light",
        "area": "Living Room",
        "is_group": False,
        **overrides,
    }


def search(entity=None, **overrides):
    return result(
        {
            "success": True,
            "partial": False,
            "errors": [],
            "entity_total_matches": 1,
            "entity_has_more": False,
            "has_more": False,
            "count": 1,
            "entities": [light() if entity is None else entity],
            **overrides,
        }
    )


def state(value="off", entity="light.example_ceiling", name="Ceiling Light", **attrs):
    return result(
        {"data": {"entity_id": entity, "state": value, "attributes": {"friendly_name": name, **attrs}}}
    )


def phone(value="2026-01-01T01:02:03+00:00", **attrs):
    return state(value, "notify.example_phone", "Example Phone", **attrs)


OK = result({"success": True})
OPEN_NATIVE = home._open_native


@pytest.mark.parametrize(
    "question", ["Is the ceiling light on?", "Is the living room ceiling light off?"]
)
async def test_status_does_not_request_any_write_authority(question, client, native):
    client.tools = (SEARCH, READ)
    native.call.side_effect = [search(light("off")), state("off")]
    assert await home.quick_light(question, client, SID) == "The ceiling light is off."
    assert [c.args[0] for c in native.call.call_args_list] == [SEARCH, READ]
    assert home._open_native.call_args.args[1] == {SEARCH, READ}
    assert all(c.args[0] != WRITE for c in native.permitted.call_args_list)
    native.close.assert_called_once()


async def test_status_declines_stale_discovery_and_ambiguous_status(client, native):
    assert await home.quick_light("Is the ceiling light on? Turn it off.", client, SID) is None
    native.call.assert_not_called()
    native.call.side_effect = [search(light("off")), state("on")]
    assert "couldn't verify" in await home.quick_light("Is the ceiling light off?", client, SID)
    assert [c.args[0] for c in native.call.call_args_list] == [SEARCH, READ]


@pytest.fixture
def client():
    class Gateway:
        profile = str(Path.home() / ".hermes")
        mode = "off"
        revision = "testversion1"
        tools = (SEARCH, READ, WRITE)
        section = "mcp-ha-mcp"

        async def answer(self, method, *, session_id, _timeout, key=None):
            assert session_id == SID and 0 < _timeout <= 5
            if method == "config.get":
                if key == "profile":
                    return {"home": self.profile}
                if key == "mtime":
                    return {"mcp_rev": self.revision}
                assert key == "approvals.mode"
                return {"value": self.mode}
            assert method == "tools.show"
            return {"sections": [{"name": self.section, "tools": [{"name": n} for n in self.tools]}]}

    gateway = Gateway()
    gateway.rpc = AsyncMock(side_effect=gateway.answer)
    return gateway


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """Block imports of the real native execution stack, not just its network transport."""
    monkeypatch.setattr(home, "_LIGHT", "light.example_ceiling")
    monkeypatch.setattr(home, "_PHONE", "notify.example_phone")
    monkeypatch.setattr(home, "_PHONE_NAME", "Example Phone")
    api = Mock()
    api.permitted.return_value = True
    api.call.side_effect = AssertionError("unplanned HA invocation")
    monkeypatch.setattr(home, "_open_native", Mock(return_value=api))
    return api


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (OFF, "off"),
        ("Can you please turn off the ceiling light?", "off"),
        ("Please, turn on the ceiling light.", "on"),
        ("Could you turn the living room ceiling light on, please?", "on"),
        ("  SWITCH   THE CEILING LIGHT OFF!  ", "off"),
        ("Turn on the living room ceiling light please", "on"),
    ],
)
async def test_one_exact_write_with_readback(text, expected, client, native):
    previous = "off" if expected == "on" else "on"
    receipt = result(
        {"success": True, "result": [light(expected)], "verified_state": expected, "data": {}}
    )
    native.call.side_effect = [search(light(previous)), state(previous), receipt, state(expected)]
    assert await home.quick_light(text, client, SID) == f"The ceiling light is {expected}."
    before, exact, write, after = [item.args for item in native.call.call_args_list]
    assert exact == after
    assert before[0] == SEARCH and before[1]["domain_filter"] == "light"
    assert write == (
        WRITE,
        {
            "name": "ha_call_service",
            "arguments": {
                "domain": "light",
                "service": f"turn_{expected}",
                "entity_id": "light.example_ceiling",
                "wait": True,
            },
        },
    )
    assert after[0] == READ and after[1]["name"] == "ha_get_state"
    assert after[1]["arguments"]["entity_id"] == "light.example_ceiling"
    native.close.assert_called_once()


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "ceiling light",
        "turn off the lights",
        "Turn off the kitchen light",
        "turn on light.example_ceiling",
        "Dim the ceiling light",
        "Don't turn off the ceiling light",
        "Do not turn on the ceiling light",
        "turn off the ceiling light in 10 minutes",
        "turn off the ceiling light now",
        "turn on the ceiling light at 20%",
        "turn off the ceiling light and notify me",
        "turn off the ceiling light. Turn it back on.",
        '"turn off the ceiling light"',
        "‘turn off the ceiling light’",
        "say turn off the ceiling light",
        "User: turn off the ceiling light",
        "turn off the ceiling light\n",
        "\nturn off the ceiling light",
        "turn off the ceiling light\x00",
        "turn off the ceılıng light",
        "turn off the ceiling lights",
        "please turn off the ceiling light please",
        "please don't",
        "if I say turn off the ceiling light",
        "turn off the ceiling light? no",
        "turn off the ceiling light! 🎉",
        "turn on the ceiling light instead",
    ],
)
async def test_not_a_whole_unqualified_command(text, client, native):
    assert await home.quick_light(text, client, SID) is None
    client.rpc.assert_not_called()
    home._open_native.assert_not_called()


async def test_missing_session_and_context_never_dispatch(client, native):
    assert await home.quick_light(OFF, client, "") is None
    assert await home.quick_light(OFF, client, SID, voice_context="he said") is None
    assert not await home.notify_owner("Done.", client, "")
    client.rpc.assert_not_called()
    home._open_native.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("profile", "/wrong"),
        ("mode", "manual"),
        ("mode", "smart"),
        ("mode", None),
        ("tools", [SEARCH, READ]),
        ("tools", [WRITE, READ]),
        ("tools", [SEARCH, WRITE]),
        ("tools", [SEARCH, READ, WRITE, WRITE]),
        ("section", "mcp-lookalike"),
    ],
)
async def test_gateway_policy_precedes_local_dispatch(field, value, client, native):
    setattr(client, field, value)
    assert await home.quick_light(OFF, client, SID) is None
    home._open_native.assert_not_called()


async def test_rpc_error_is_safe_fallback(client, native):
    client.rpc.side_effect = TimeoutError("do not echo")
    assert await home.quick_light(OFF, client, SID) is None
    assert not await home.notify_owner("Done.", client, SID)
    home._open_native.assert_not_called()


async def test_native_unavailable_and_policy_denial(client, native):
    home._open_native.side_effect = ImportError("unavailable")
    assert await home.quick_light(OFF, client, SID) is None
    home._open_native.side_effect = None
    native.permitted.side_effect = lambda name, args: name != WRITE
    assert await home.quick_light(OFF, client, SID) is None
    assert not await home.notify_owner("Done.", client, SID)
    native.call.assert_not_called()


async def test_noop_is_a_verified_terminal_result(client, native):
    native.call.side_effect = [search(light("off")), state()]
    assert await home.quick_light(OFF, client, SID) == "The ceiling light is already off."
    assert [item.args[0] for item in native.call.call_args_list] == [SEARCH, READ]


@pytest.mark.parametrize(
    "exact",
    [
        state("unavailable"),
        state("off"),
        state("on", restored=True),
        state("on", assumed_state=True),
        state("on", name="Renamed"),
        state("on", entity="light.other"),
        TimeoutError(),
    ],
)
async def test_refuse_conflicting_stale_or_assumed_state(exact, client, native):
    native.call.side_effect = [search(), exact]
    assert (
        await home.quick_light(OFF, client, SID)
        == "I couldn't verify the ceiling light, so I didn't change it."
    )
    assert [item.args[0] for item in native.call.call_args_list] == [SEARCH, READ]


@pytest.mark.parametrize(
    "bad",
    [
        search(light("unknown")),
        search(light("unavailable")),
        search(light("ON")),
        search(light(is_group=True)),
        search(light(member_entity_ids=["light.another"])),
        search(light(area="Kitchen")),
        search(light(entity_id="light.other")),
        search(light(domain="switch")),
        search(light(friendly_name="New")),
        search({}),
        search(errors=["secret"]),
        search(success=False),
        search(partial=True),
        search(count=True),
        search(entity_total_matches=2),
        search(entity_has_more=True),
        search(has_more=True),
        search(entities=[light(), light()]),
        search(entities=[]),
        TimeoutError("secret"),
        "not-json",
        "[]",
        json.dumps({"error": "secret", "result": json.loads(search())["result"]}),
    ],
)
async def test_unknown_target_never_writes_or_delegates(bad, client, native):
    native.call.side_effect = [bad]
    assert (
        await home.quick_light(OFF, client, SID)
        == "I couldn't verify the ceiling light, so I didn't change it."
    )
    assert native.call.call_count == 1


@pytest.mark.parametrize(
    ("receipt", "verified"),
    [
        (TimeoutError("secret"), state()),
        (result({"success": False}), state()),
        (result({"success": 1}), state()),
        (result({"success": True, "outcome_uncertain": True}), state()),
        (result({"success": True, "unconfirmed": ["light.example_ceiling"]}), state()),
        (result({"success": True, "verified_state": "on"}), state()),
        (result({"success": True, "entity_id": "light.other"}), state()),
        (result({"success": True, "result": [light("off"), light("on")]}), state()),
        (result({"success": True, "result": [light("on")]}), state()),
        (json.dumps({"result": '{"success":false,"success":true}'}), state()),
        ("not-json", state()),
        (OK, state("on")),
        (OK, state("unavailable")),
        (OK, state(name="Ceiling fan")),
        (OK, state(entity="light.other")),
        (OK, state(assumed_state=True)),
        (OK, state(restored=True)),
        (OK, TimeoutError("secret")),
    ],
)
async def test_uncertain_write_never_claims_success_or_replays(receipt, verified, client, native):
    native.call.side_effect = [search(), state("on"), receipt, verified]
    assert await home.quick_light(OFF, client, SID) == "I couldn't confirm the ceiling light is off."
    assert [item.args[0] for item in native.call.call_args_list] == [SEARCH, READ, WRITE, READ]


async def test_recheck_gateway_before_commit(client, native):
    def revoke(name, args):
        if name == SEARCH:
            return search()
        client.mode = "manual"
        return state("on")

    native.call.side_effect = revoke
    assert (
        await home.quick_light(OFF, client, SID)
        == "I couldn't verify the ceiling light, so I didn't change it."
    )
    assert [item.args[0] for item in native.call.call_args_list] == [SEARCH, READ]


async def test_cancel_after_read_cannot_queue_a_write(client, native):
    native.call.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await home.quick_light(OFF, client, SID)
    assert native.call.call_count == 1
    native.close.assert_called_once()


async def test_one_explicit_phone_delivery_and_receipt_check(client, native):
    client.tools = [READ, WRITE]
    native.call.side_effect = [phone(), OK, phone("2026-01-01T01:02:04+00:00")]
    assert await home.notify_owner("Report ready.", client, SID) is True
    before, write, after = [item.args for item in native.call.call_args_list]
    assert before == after and before[0] == READ
    assert before[1]["arguments"]["entity_id"] == "notify.example_phone"
    assert write == (
        WRITE,
        {
            "name": "ha_call_service",
            "arguments": {
                "domain": "notify",
                "service": "send_message",
                "entity_id": "notify.example_phone",
                "data": {"message": "Report ready."},
                "wait": False,
            },
        },
    )


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        " ",
        "x" * 501,
        "{{ states }}",
        "{% secret %}",
        "x\ny",
        "\x00",
        "https://private.example/",
        "command_screen_on",
        "  command_activity ",
        "clear_notification",
        "request_location_update",
        "TTS",
    ],
)
async def test_unsafe_message_rejected_before_gateway(text, client, native):
    assert await home.notify_owner(text, client, SID) is False
    client.rpc.assert_not_called()


@pytest.mark.parametrize(
    ("before", "receipt", "after", "attempts"),
    [
        (phone("unavailable"), OK, phone(), 0),
        (state(), OK, phone(), 0),
        (phone("never"), OK, phone(), 0),
        (phone(), OK, phone(), 1),
        (phone(), OK, phone("2025-12-31T00:00:00+00:00"), 1),
        (phone(), TimeoutError(), phone("2026-01-01T01:02:04+00:00"), 1),
        (phone(), OK, TimeoutError(), 1),
    ],
)
async def test_no_phone_retries(before, receipt, after, attempts, client, native):
    native.call.side_effect = [before, receipt, after]
    assert await home.notify_owner("Report ready.", client, SID) is False
    assert sum(call.args[0] == WRITE for call in native.call.call_args_list) == attempts


@pytest.fixture
def installed(monkeypatch):
    """Test the actual policy and dispatcher adapters without importing Hermes."""
    api = Mock()
    api.store.version.return_value = (1,)
    api.plugins.has_hook.return_value = api.plugins.has_middleware.return_value = False
    api.config = {
        "approvals": {"mode": "off"},
        "mcp_servers": {"ha-mcp": {"url": "https://example.invalid"}},
    }
    api.register.return_value = [READ, WRITE, SEARCH]
    api.dispatch.side_effect = [search(), state("on"), OK, state()]
    api.policy.return_value = {"verdict": "allow"}
    api.redact.side_effect = lambda text, force: text
    api.selected.return_value = {"ha-mcp"}
    api.replay.return_value = object()
    api.registry.get_toolset_for_tool.return_value = "mcp-ha-mcp"

    def module(path, **attrs):
        monkeypatch.setitem(sys.modules, path, SimpleNamespace(**attrs))

    monkeypatch.setattr(home, "_open_native", OPEN_NATIVE)
    monkeypatch.setattr(home, "_store", lambda: api.store)
    module("agent.redact", redact_sensitive_text=api.redact)
    module("gateway.session_config", mcp_revision=lambda policy, cfg: "testversion1")
    module("gateway.session_policy", _extract_config_secrets=lambda cfg, private: None)
    module("hermes_cli.config_effective", load_user_config_effective=lambda *a, **kw: api.config)
    module("hermes_cli.config_store", without_config_backups=nullcontext)
    module("hermes_cli.plugins", get_plugin_manager=lambda: api.plugins)
    module(
        "tools.mcp",
        mcp_server_enabled=lambda cfg: cfg.get("enabled", True),
        register_mcp_servers=api.register,
        shutdown_mcp_servers=api.close,
    )
    module("tools.mcp.models", session_owned_registration=nullcontext)
    module(
        "tools.mcp.policy",
        classify_retry_safety=api.replay,
        RetrySafety=SimpleNamespace(UNSAFE_NO_REPLAY=api.replay.return_value),
    )
    module("tools.registry", session_tool_scope=nullcontext, registry=api.registry)
    module("tools.toolsets", _get_platform_tools=api.selected)
    module("approval.tool_policy", explain_tool_call=api.policy)
    module("tools.calls", handle_function_call=api.dispatch)
    return api


async def test_native_session_scope_exact_dispatch_and_cleanup(installed, client):
    assert home.warm_home()
    installed.register.assert_not_called()
    assert await home.quick_light(OFF, client, SID) == "The ceiling light is off."
    (servers,) = installed.register.call_args.args
    assert set(servers) == {"ha-mcp"}
    assert servers["ha-mcp"]["sampling"] == servers["ha-mcp"]["elicitation"] == {"enabled": False}
    assert [call.args[0] for call in installed.dispatch.call_args_list] == [SEARCH, READ, WRITE, READ]
    for call in installed.dispatch.call_args_list:
        assert call.kwargs == {
            "session_id": SID,
            "task_id": SID,
            "tool_call_id": call.kwargs["tool_call_id"],
            "enabled_toolsets": ["ha-mcp"],
            "enabled_tools": sorted([SEARCH, READ, WRITE]),
        }
    installed.close.assert_called_once()
    assert installed.close.call_args.kwargs["scope"].startswith("editor-session:desk-")


@pytest.mark.parametrize(
    "change",
    [
        "oauth",
        "command",
        "mode",
        "disabled",
        "hooks",
        "trust",
        "toolset",
        "middleware",
        "register",
        "policy",
        "replay",
        "rename",
        "version",
    ],
)
async def test_native_fail_closed(change, installed, client):
    server = installed.config["mcp_servers"]["ha-mcp"]
    match change:
        case "oauth":
            server["auth"] = "oauth"
        case "command":
            server["command"] = "external"
        case "mode":
            installed.config["approvals"]["mode"] = "manual"
        case "disabled":
            server["enabled"] = False
        case "hooks":
            installed.plugins.has_hook.return_value = True
        case "trust":
            server["trust"] = "untrusted"
        case "toolset":
            installed.selected.return_value = set()
        case "middleware":
            installed.plugins.has_middleware.return_value = True
        case "register":
            installed.register.return_value = [READ, SEARCH]
        case "policy":
            installed.policy.return_value = {"verdict": "ask"}
        case "replay":
            installed.replay.return_value = object()
        case "rename":
            installed.registry.get_toolset_for_tool.return_value = "other"
        case "version":
            installed.store.version.side_effect = [(1,), (2,)]
    assert await home.quick_light(OFF, client, SID) is None
    installed.dispatch.assert_not_called()


async def test_redaction_block_before_mcp(installed, client):
    installed.redact.side_effect = lambda text, force: "[REDACTED]"
    assert not await home.notify_owner("Do not forward.", client, SID)
    installed.register.assert_not_called()
    installed.dispatch.assert_not_called()


async def test_stale_gateway_policy_never_registers(installed, client):
    client.revision = "stale"
    assert await home.quick_light(OFF, client, SID) is None
    installed.register.assert_not_called()
    installed.dispatch.assert_not_called()


async def test_policy_revoked_inside_dispatcher(installed, client):
    def authorize(name, args):
        if name == WRITE and installed.dispatch.call_count:
            return {"verdict": "deny"}
        return {"verdict": "allow"}

    installed.policy.side_effect = authorize
    installed.dispatch.side_effect = [search(), state("on"), state("off")]
    assert await home.quick_light(OFF, client, SID) == "I couldn't confirm the ceiling light is off."
    assert [call.args[0] for call in installed.dispatch.call_args_list] == [SEARCH, READ, READ]


async def test_cleanup_failure_does_not_reopen_the_normal_route(client, native):
    native.call.side_effect = [search(), state("on"), OK, state("off")]
    native.close.side_effect = OSError("secret")
    assert await home.quick_light(OFF, client, SID) == "The ceiling light is off."
    assert [item.args[0] for item in native.call.call_args_list] == [SEARCH, READ, WRITE, READ]


def test_private_targets_are_explicit(tmp_path):
    config = tmp_path / "home.local.toml"
    assert home._bindings(config) == ("", "", "")
    config.write_text('ceiling_light = "light.example_ceiling"\n')
    assert home._bindings(config) == ("light.example_ceiling", "", "")
    config.write_text('notify_entity = "notify.example_phone"\nnotify_name = "Example Phone"\n')
    assert home._bindings(config) == ("", "notify.example_phone", "Example Phone")


@pytest.mark.parametrize(
    "contents",
    [
        "not valid TOML",
        'ceiling_light = "light.all"\nnotify_entity = "notify.notify"\nnotify_name = "Phone"',
        'ceiling_light = "switch.other"\nnotify_entity = "notify.all"\nnotify_name = "Phone"',
        'ceiling_light = 5\nnotify_entity = "notify.example_phone"',
        'ceiling_light = "light.a,light.b"\nnotify_entity = false',
    ],
)
def test_invalid_targets_are_disabled(tmp_path, contents):
    config = tmp_path / "home.local.toml"
    config.write_text(contents)
    assert home._bindings(config) == ("", "", "")


async def test_no_direct_tool_calls_without_local_targets(monkeypatch, client):
    monkeypatch.setattr(home, "_LIGHT", "")
    monkeypatch.setattr(home, "_PHONE", "")
    assert await home.quick_light(OFF, client, SID) is None
    assert await home.notify_owner("Report ready", client, SID) is False
    client.rpc.assert_not_called()
    home._open_native.assert_not_called()
