"""Disposable, text-only Hermes worker. Keep imports stdlib-only until inside the child."""

import json
import logging
import os
import re
import sys
import tempfile
from collections import deque
from datetime import datetime
from pathlib import Path
from threading import Event
from zoneinfo import ZoneInfo

MAX_FRAME = 32768
MAX_INPUT = 4096
MAX_REPLY = 2048
_PROVIDER = "openai-codex"
_MODE = "codex_responses"
_BASE = "https://chatgpt.com/backend-api/codex"
_BODY_FIELDS = {
    "model",
    "input",
    "instructions",
    "reasoning",
    "include",
    "store",
    "text",
    "prompt_cache_key",
}
_sending = Event()
_PERSONA = (
    "You are Hermes, a warm, direct voice assistant. Answer aloud in one or two short, natural "
    "sentences, in the speaker's language. No markdown, links, or stage directions. You have only "
    "this call and the clock below. You cannot use tools, take actions, access devices, look things "
    "up or remember other calls. Be honest about those limits; never claim an action was done."
)


def valid_text(value, limit):
    if type(value) is not str or len(value) > limit or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return True


def selected_model(model):
    name = model.get("default")
    if (
        model.get("provider") != _PROVIDER
        or not isinstance(name, str)
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", name)
        or model.get("api_mode") not in (None, "", _MODE)
        or model.get("base_url") not in (None, "", _BASE, _BASE + "/")
        or model.get("openai_runtime") == "codex_app_server"
        or model.get("api_key")
    ):
        raise ValueError
    return name


def account_token(credentials, account_headers):
    token = credentials.get("api_key")
    if (
        credentials.get("provider") != _PROVIDER
        or credentials.get("auth_mode") != "chatgpt"
        or credentials.get("source") not in ("hermes-auth-store", "credential_pool")
        or credentials.get("base_url") != _BASE
        or not isinstance(token, str)
        or not token.strip()
        or not account_headers(token).get("ChatGPT-Account-ID")
    ):
        raise ValueError
    return token


def clock(zone):
    now = datetime.now(zone) if zone else datetime.now().astimezone()
    return now.strftime("%A %Y-%m-%d %H:%M %Z (UTC%z)")


class Call:
    """Use AIAgent's native request/response path, never its tool-dispatching conversation loop."""

    def __init__(self, agent_type, model, token, zone):
        self.history = deque(maxlen=6)
        self.zone = zone
        self.model = model
        self.agent = agent_type(
            provider=_PROVIDER,
            api_mode=_MODE,
            base_url=_BASE,
            api_key=token,
            model=model,
            enabled_toolsets=[],
            max_iterations=1,
            quiet_mode=True,
            verbose_logging=False,
            save_trajectories=False,
            skip_context_files=True,
            load_soul_identity=False,
            skip_memory=True,
            skip_background_review=True,
            checkpoints_enabled=False,
            session_db=None,
            persistence=None,
            credential_pool=None,
            fallback_model={},
            reasoning_config={"effort": "low"},
        )
        self.agent._persist_disabled = True
        self.agent._skip_mcp_refresh = True
        self.agent.compression_enabled = False
        self._check_agent()

    def _check_agent(self):
        a = self.agent
        if (
            a.provider != _PROVIDER
            or a.api_mode != _MODE
            or a.model != self.model
            or a.base_url != _BASE
            or str(a.client.base_url).rstrip("/") != _BASE
            or a.tools != []
            or a.valid_tool_names != set()
            or a._fallback_chain
            or a._credential_pool is not None
            or a._memory_enabled
            or a._user_profile_enabled
            or not a._skip_mcp_refresh
            or not a._persist_disabled
            or a._memory_manager is not None
            or a._memory_store is not None
            or a._session_db is not None
            or a.persistence is not None
        ):
            raise ValueError

    def request(self, text):
        self._check_agent()
        messages = [{"role": "system", "content": _PERSONA + "\nCurrent clock: " + clock(self.zone)}]
        for question, reply in self.history:
            messages.extend(
                [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
            )
        messages.append({"role": "user", "content": text})
        payload = self.agent._build_api_kwargs(messages, tools_for_api=[])
        payload = self.agent._get_transport().preflight_kwargs(
            payload, drop_replay_item_ids=True, sanitize_harmony_tokens=True
        )
        self._check_payload(payload, {"extra_headers", "timeout"})
        return payload

    def _check_payload(self, payload, extra):
        # Reject wire-only tools (including provider-hosted ones), overrides and
        # remote conversation state even if a future SDK changes its defaults.
        if (
            payload.keys() - (_BODY_FIELDS | extra)
            or payload.get("model") != self.model
            or payload.get("store") is not False
            or not payload.get("input")
        ):
            raise ValueError
        for message in payload["input"]:
            if message.get("type", "message") != "message" or message.get("role") not in {
                "developer",
                "system",
                "user",
                "assistant",
            }:
                raise ValueError
            content = message.get("content")
            if isinstance(content, str):
                continue
            if (
                not isinstance(content, list)
                or not content
                or any(
                    part.get("type") not in {"input_text", "output_text"}
                    or not isinstance(part.get("text"), str)
                    for part in content
                )
            ):
                raise ValueError

    def check_wire(self, request):
        # HTTPX calls this after SDK serialization but before a byte leaves the child.
        self._check_agent()
        if (
            request.method != "POST"
            or str(request.url) != _BASE + "/responses"
            or not request.headers.get("ChatGPT-Account-ID")
            or request.headers.get("Authorization") != "Bearer " + self.agent.api_key
        ):
            raise ValueError
        self._check_payload(json.loads(request.content), {"stream"})

    def ask(self, text):
        if not valid_text(text, MAX_INPUT):
            raise ValueError
        payload = self.request(text)
        self._check_agent()
        _sending.set()
        try:
            raw = self.agent._run_codex_stream(payload, client=self.agent.client)
        finally:
            _sending.clear()
        # Hermes may mark truncated text as completed. Only a terminal frame
        # supplies the response ID. No function, hosted tool or other action items.
        if (
            not raw.id
            or raw.status != "completed"
            or getattr(raw, "error", None) is not None
            or any(
                item.type not in {"message", "reasoning", "reasoning_deadline", "current_time_reminder"}
                for item in raw.output
            )
        ):
            raise ValueError
        reply = self.agent._get_transport().normalize_response(raw)
        if reply.tool_calls or reply.finish_reason != "stop" or not valid_text(reply.content, MAX_REPLY):
            raise ValueError
        answer = reply.content.strip()
        if self.agent.api_key in answer:
            raise ValueError
        self.history.append((text, answer))
        return answer


def _restrictions(event, args):
    # Defense in depth for SDK startup side effects. No files, dotenv hydration,
    # session database, shell, local MCP process or auto-installs in this child.
    if event == "open":
        path, _, flags = args
        if str(path).endswith(".env"):
            raise FileNotFoundError
        if (
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            and path != os.devnull
        ):
            raise PermissionError
    elif event == "socket.getaddrinfo":
        if not _sending.is_set() or args[0] not in ("chatgpt.com", b"chatgpt.com"):
            raise PermissionError
    elif event == "socket.connect":
        if not _sending.is_set() or not isinstance(args[1], tuple) or args[1][1] != 443:
            raise PermissionError
    elif event == "os.mkdir":
        if args[2] != -1 or not Path(args[0]).resolve().is_relative_to(Path.cwd()):
            raise PermissionError
    elif event in {
        "socket.gethostbyname",
        "socket.sendto",
        "os.chdir",
        "sqlite3.connect",
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.fork",
        "os.rename",
        "os.remove",
        "os.rmdir",
        "os.chmod",
        "os.link",
        "os.symlink",
    }:
        raise PermissionError


def _load_call():
    cwd = Path.cwd()
    flags = ("HERMES_SAFE_MODE", "HERMES_IGNORE_USER_CONFIG", "HERMES_DISABLE_LAZY_INSTALLS")
    if (
        cwd.parent != Path("/dev/shm")
        or not cwd.name.startswith("hermes-desk-")
        or any(os.environ.get(key) != "1" for key in flags)
    ):
        raise ValueError
    # Prevent tempfile.gettempdir()'s probe writes and Hermes' scratch-dir bootstrap.
    os.environ["TMPDIR"] = tempfile.tempdir = os.getcwd()
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    profile = get_hermes_home()
    os.environ["HOME"] = os.environ["HERMES_HOME"] = str(Path.cwd())
    from agent.codex_headers import codex_account_headers
    from hermes_cli.auth import resolve_codex_runtime_credentials
    from hermes_cli.config_backend import FileBackend

    # Uncached local configuration read: keep only the selection and IANA zone.
    config = FileBackend().read_user_doc(profile)
    model = selected_model(config["model"])
    zone = ZoneInfo(config["timezone"]) if config.get("timezone") else None
    del config
    scope = set_hermes_home_override(profile)
    try:
        token = account_token(resolve_codex_runtime_credentials(read_only=True), codex_account_headers)
    finally:
        reset_hermes_home_override(scope)

    import hermes_logging
    import httpx
    from agent.model_metadata_http import offline
    from run_agent import AIAgent

    # quiet_mode alone still installs rotating file handlers.
    hermes_logging.setup_logging = lambda **_: None
    with offline({}):
        call = Call(AIAgent, model, token, zone)
        client = httpx.Client(
            trust_env=False,
            follow_redirects=False,
            timeout=25,
            event_hooks={"request": [call.check_wire]},
        )
        call.agent.client = call.agent.client.with_options(http_client=client, max_retries=0)
        call.request("Ready?")  # Build/validate the actual wire shape; never send a warm-up.
        return call


def _serve():
    # Reserve a private descriptor before importing Hermes. Even C-level stdout
    # writes, third-party prints and tracebacks must not become protocol frames.
    output = os.fdopen(os.dup(1), "wb")
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    logging.disable(sys.maxsize)
    sys.addaudithook(_restrictions)
    call = _load_call()
    output.write(b'{"ready":true}\n')
    output.flush()
    while line := sys.stdin.buffer.readline(MAX_FRAME + 1):
        if len(line) > MAX_FRAME or not line.endswith(b"\n"):
            raise ValueError
        request = json.loads(line)
        if type(request) is not dict or request.keys() != {"text"}:
            raise ValueError
        reply = call.ask(request["text"])
        output.write(json.dumps({"answer": reply}, ensure_ascii=False).encode() + b"\n")
        output.flush()


if __name__ == "__main__":
    try:
        _serve()
    except BaseException:  # noqa: BLE001 - protocol-only process boundary
        # EOF is the sole error signal. No exception strings ever cross the pipe.
        sys.exit(1)
