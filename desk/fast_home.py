"""Two bounded operations for the isolated Full worker, never for a model-generated tool call.

The gateway has a session catalog but no tool-execution RPC. Use the installed native
Hermes dispatcher only for a default-profile CLI session created by this worker, and
only when both its catalog and local policy permit every step. No raw HA transport.
"""

import asyncio
import json
import re
import tomllib
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from uuid import uuid4

_SERVER = "ha-mcp"
_SEARCH = "mcp__ha_mcp__ha_search"
_READ = "mcp__ha_mcp__ha_call_read_tool"
_WRITE = "mcp__ha_mcp__ha_call_write_tool"
_OBJECT = r"the (?:living room )?ceiling light"
_STATUS = re.compile(rf"is {_OBJECT} (?:on|off)[.?!]?", re.ASCII | re.IGNORECASE)
_COMMAND = re.compile(
    r"(?:(?:can|could|would) you )?(?:(please),? )?(?:turn|switch) "
    rf"(?:(on|off) {_OBJECT}|{_OBJECT} (on|off))(?:,? (please))?[.?!]?",
    re.ASCII | re.IGNORECASE,
)
_UNVERIFIED = "I couldn't verify the ceiling light, so I didn't change it."


def _bindings(path: Path) -> tuple[str, str, str]:
    """Use only explicit local targets. Never infer a device from a spoken name."""
    try:
        values = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "", "", ""
    light = values.get("ceiling_light", "")
    phone = values.get("notify_entity", "")
    name = values.get("notify_name", "")
    if not isinstance(light, str) or not re.fullmatch(r"light\.[a-z0-9_]+", light) or light == "light.all":
        light = ""
    if (
        not isinstance(phone, str)
        or not re.fullmatch(r"notify\.[a-z0-9_]+", phone)
        or phone in {"notify.all", "notify.notify"}
        or not isinstance(name, str)
        or not name.strip()
        or not name.isprintable()
    ):
        phone = name = ""
    return light, phone, name


_LIGHT, _PHONE, _PHONE_NAME = _bindings(Path(__file__).resolve().parents[1] / "home.local.toml")


def _parse(text):
    if not isinstance(text, str) or len(text) > 128:
        return None
    cleaned = re.sub(" +", " ", text.strip(" "))
    if _STATUS.fullmatch(cleaned):
        return "status"
    match = _COMMAND.fullmatch(cleaned)
    if not match or (match[1] and match[4]):
        return None
    return (match[2] or match[3]).lower()


async def _gateway(client, sid, tools):
    """Check this session, not a process-wide tool list or a cached authorization."""

    async def get(key):
        return await client.rpc("config.get", session_id=sid, key=key, _timeout=2)

    if (await get("profile"))["home"] != str(Path.home() / ".hermes"):
        raise PermissionError
    if (await get("approvals.mode"))["value"] != "off":
        raise PermissionError
    rev = (await get("mtime"))["mcp_rev"]
    catalog = await client.rpc("tools.show", session_id=sid, _timeout=3)
    owners = {name: [] for name in tools}
    for section in catalog["sections"]:
        for item in section["tools"]:
            if item["name"] in owners:
                owners[item["name"]].append(section["name"])
    if not rev or any(groups != ["mcp-ha-mcp"] for groups in owners.values()):
        raise PermissionError
    return rev


def _store():
    from hermes_constants import get_hermes_home

    home = Path.home() / ".hermes"
    if get_hermes_home() != home:
        raise PermissionError
    from hermes_cli.config_store import ConfigStore

    return ConfigStore.for_home(home)


def warm_home() -> bool:
    """Optional background import via to_thread after Full is ready; no MCP session or action."""
    try:
        _store()
        from hermes_cli.config_store import without_config_backups

        with without_config_backups():
            from tools.calls import handle_function_call
            from tools.mcp import register_mcp_servers

            return callable(handle_function_call) and callable(register_mcp_servers)
    except Exception:  # noqa: BLE001 - optional warmup, do not leak a plugin exception
        return False


class _Native:
    """An ephemeral native tool scope, like gateway.session_local_mcp, for one command."""

    def __init__(self, sid, tools, store, version):
        self.sid, self.tools = sid, tools
        self.store, self.version = store, version
        self.scope = "editor-session:desk-" + uuid4().hex

    def permitted(self, name, args):
        from approval.tool_policy import explain_tool_call
        from tools.registry import registry, session_tool_scope

        with session_tool_scope(self.scope):
            return (
                name in self.tools
                and self.store.version() == self.version
                and registry.get_toolset_for_tool(name) == "mcp-ha-mcp"
                and explain_tool_call(name, args)["verdict"] == "allow"
            )

    def call(self, name, args):
        from hermes_cli.config_store import without_config_backups
        from tools.calls import handle_function_call
        from tools.registry import session_tool_scope

        with without_config_backups(), session_tool_scope(self.scope):
            if not self.permitted(name, args):
                raise PermissionError
            return handle_function_call(
                name,
                args,
                enabled_toolsets=[_SERVER],
                enabled_tools=sorted(self.tools),
                session_id=self.sid,
                task_id=self.sid,
                tool_call_id=uuid4().hex,
            )

    def close(self):
        from tools.mcp import shutdown_mcp_servers

        shutdown_mcp_servers(scope=self.scope, names={_SERVER}, timeout=2)


def _open_native(sid, tools, rev, message):
    store = _store()
    from agent.redact import redact_sensitive_text
    from gateway.session_config import mcp_revision
    from gateway.session_policy import _extract_config_secrets
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.config_store import without_config_backups

    if message and redact_sensitive_text(message, force=True) != message:
        raise PermissionError
    version = store.version()
    config = load_user_config_effective(store.config_path, fail_closed=True, backup=False)
    server = config["mcp_servers"][_SERVER]
    # Only the known HTTP setup. In particular, no child process, OAuth recovery/replay,
    # custom auth, paid tools, reduced trust, or session-specific request rewriting.
    if (
        config["approvals"]["mode"] != "off"
        or any(config.get(key) for key in ("hooks", "guardrails", "middleware", "relay"))
        or server.keys() - {"url", "enabled", "timeout", "connect_timeout", "trust", "tools"}
        or not server["url"].startswith(("http://", "https://"))
        or server.get("trust", "full") != "full"
    ):
        raise PermissionError
    # Match config.get mtime's frozen, secret-stripped session projection. Never connect
    # using a new server definition while a session still authorizes the old one.
    projection = {key: config.get(key) for key in ("mcp", "mcp_servers", "tools")}
    _extract_config_secrets(projection, {})
    if mcp_revision(None, projection) != rev or not warm_home():
        raise PermissionError
    from hermes_cli.plugins import get_plugin_manager
    from tools.mcp import mcp_server_enabled, register_mcp_servers
    from tools.mcp.models import session_owned_registration
    from tools.mcp.policy import RetrySafety, classify_retry_safety
    from tools.registry import session_tool_scope
    from tools.toolsets import _get_platform_tools

    plugins = get_plugin_manager()
    if (
        not mcp_server_enabled(server)
        or _SERVER not in _get_platform_tools(config, "cli")
        or plugins.has_hook("pre_tool_call")
        or plugins.has_middleware("tool_request")
        or plugins.has_middleware("tool_execution")
    ):
        raise PermissionError
    native = _Native(sid, tools, store, version)
    try:
        with without_config_backups(), session_tool_scope(native.scope), session_owned_registration():
            registered = register_mcp_servers(
                {_SERVER: {**server, "sampling": {"enabled": False}, "elicitation": {"enabled": False}}}
            )
            if not tools.issubset(registered) or (
                classify_retry_safety(_SERVER, "ha_call_write_tool") is not RetrySafety.UNSAFE_NO_REPLAY
            ):
                raise PermissionError
        return native
    except Exception:
        native.close()
        raise


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _decode(raw):
    # The installed Hermes dispatcher wraps HA-MCP's JSON in a JSON string result.
    outer = json.loads(raw, object_pairs_hook=_unique)
    value = json.loads(outer["result"], object_pairs_hook=_unique)
    # ha_get_state wraps its answer in data/metadata. Service receipts can instead
    # contain a top-level success flag with the service's input under data.
    body = value if "success" in value else value["data"]
    for layer in (outer, value, body):
        if (
            not isinstance(layer, dict)
            or layer.get("success", True) is not True
            or any(
                layer.get(key)
                for key in (
                    "error",
                    "errors",
                    "partial",
                    "isError",
                    "is_error",
                    "outcome_uncertain",
                    "unconfirmed",
                )
            )
        ):
            raise ValueError
    return body


def _accepted(receipt, entity, target):
    if receipt.get("success") is not True or receipt.get("entity_id", entity) != entity:
        return False
    if target and receipt.get("verified_state", target) != target:
        return False
    if receipt.get("result"):
        (row,) = receipt["result"]
        if row["entity_id"] != entity or (target and row["state"] != target):
            return False
    return True


def _discover():
    return _SEARCH, {
        "query": "ceiling light",
        "domain_filter": "light",
        "limit": 3,
        "fields": ["success", "entities", "entity_total_matches"],
        "result_fields": [
            "entity_id",
            "state",
            "friendly_name",
            "domain",
            "area",
            "is_group",
            "member_entity_ids",
        ],
    }


def _ceiling(result):
    if (
        result["success"] is not True
        or result["partial"] is not False
        or result["errors"] != []
        or result["entity_has_more"] is not False
        or result["has_more"] is not False
        or any(
            type(result[key]) is not int or result[key] != 1 for key in ("count", "entity_total_matches")
        )
    ):
        raise ValueError
    (row,) = result["entities"]
    if (
        row["entity_id"] != _LIGHT
        or row["friendly_name"] != "Ceiling Light"
        or row["domain"] != "light"
        or row["area"] != "Living Room"
        or row["is_group"] is not False
        or row.get("member_entity_ids")
        or row["state"] not in ("on", "off")
    ):
        raise ValueError
    return row["state"]


def _read(entity):
    return _READ, {
        "name": "ha_get_state",
        "arguments": {
            "entity_id": entity,
            "fields": ["entity_id", "state", "attributes"],
            "attribute_keys": ["friendly_name", "restored", "assumed_state", "entity_id"],
        },
    }


def _state(result, entity):
    attrs = result["attributes"]
    name = "Ceiling Light" if entity == _LIGHT else _PHONE_NAME
    if (
        result["entity_id"] != entity
        or attrs["friendly_name"] != name
        or attrs.get("restored")
        or attrs.get("assumed_state")
        or attrs.get("entity_id")
    ):
        raise ValueError
    if entity == _PHONE:
        stamp = datetime.fromisoformat(result["state"])
        if stamp.tzinfo is None:
            raise ValueError
        return stamp
    return result["state"]


async def _operate(client, sid, *, target=None, message=None):
    phone = message is not None
    fallback = False if phone else None
    if not isinstance(sid, str) or not sid.strip():
        return fallback
    if phone:
        entity = _PHONE
        action = {"domain": "notify", "service": "send_message", "data": {"message": message}}
    elif target in ("on", "off"):
        entity = _LIGHT
        action = {"domain": "light", "service": "turn_" + target}
    elif target == "status":
        entity = _LIGHT
        action = None
    else:
        return None
    if not entity:
        return fallback
    before = _read(entity) if phone else _discover()
    read = _read(entity)
    steps = (before, read)
    if action is not None:
        write = (
            _WRITE,
            {"name": "ha_call_service", "arguments": {**action, "entity_id": entity, "wait": not phone}},
        )
        steps = (before, write, read)
    tools = frozenset(name for name, _ in steps)
    native = None
    try:
        rev = await _gateway(client, sid, tools)
        native = await asyncio.to_thread(_open_native, sid, tools, rev, message)
        if not await asyncio.to_thread(lambda: all(native.permitted(*step) for step in steps)):
            return fallback
        # From the first tool attempt on, never hand this turn to the model. Separate
        # awaits ensure a cancelled read cannot continue on to a write in its thread.
        fallback = False if phone else _UNVERIFIED
        current = _decode(await asyncio.to_thread(native.call, *before))
        previous = _state(current, entity) if phone else _ceiling(current)
        if not phone:
            # Search supplies the room and uniqueness, a direct state read detects
            # stale search results, restored devices, or an assumed state.
            exact = _state(_decode(await asyncio.to_thread(native.call, *read)), entity)
            if previous != exact:
                return fallback
            if action is None:
                return f"The ceiling light is {exact}."
            if previous == target:
                return f"The ceiling light is already {target}."
        if await _gateway(client, sid, tools) != rev:
            return fallback
        fallback = False if phone else f"I couldn't confirm the ceiling light is {target}."
        accepted = False
        with suppress(Exception):
            receipt = _decode(await asyncio.to_thread(native.call, *write))
            accepted = _accepted(receipt, entity, target)
        observed = _state(_decode(await asyncio.to_thread(native.call, *read)), entity)
        if phone:
            return accepted and observed > previous
        return f"The ceiling light is {target}." if accepted and observed == target else fallback
    except Exception:  # noqa: BLE001 - fixed speech only, never replay a possibly attempted call
        return fallback
    finally:
        if native is not None:
            with suppress(Exception):
                await asyncio.to_thread(native.close)


async def quick_light(text, client, sid, *, voice_context="") -> str | None:
    """Pass only the raw user utterance. Only None allows an ordinary gateway turn."""
    target = _parse(text)
    if target is None or voice_context != "":
        return None
    return await _operate(client, sid, target=target)


async def notify_owner(text, client, sid) -> bool:
    """Explicit one-shot only. False includes unknown outcomes: never retry or delegate.

    True means HA acknowledged the service and its timestamp advanced, not phone delivery.
    """
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > 500
        or not text.isprintable()
        or re.search(r"[{}]|://|MEDIA:|/home/|/Users/|```", text, re.IGNORECASE)
        # The companion app treats certain message strings as device commands.
        or text.strip().casefold().startswith("command_")
        or text.strip().casefold()
        in {"clear_notification", "request_location_update", "remove_channel", "tts"}
    ):
        return False
    return await _operate(client, sid, message=text)
