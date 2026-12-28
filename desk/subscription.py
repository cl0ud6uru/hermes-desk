"""Strict, isolated IPC boundary to the existing Hermes Live connection."""

import asyncio
import json
from pathlib import Path

from .contracts import DeskError

_ERRORS = {
    "subscription": "ChatGPT subscription unavailable or not selected. No paid fallback.",
    "protocol": "Unsupported ChatGPT Live protocol.",
    "denied": "ChatGPT denied Live access for this account.",
    "limited": "ChatGPT Live limit reached. No paid fallback.",
    "rejected": "ChatGPT rejected the WebRTC offer.",
}
_DEFAULT = "Cannot reach the installed Hermes Live helper."


async def subscription(python: str, offer: str | None = None, *, full: bool = False) -> str:
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            python,
            "-I",
            "-B",
            str(Path(__file__).with_name("live_worker.py")),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd="/",
            env={"HOME": str(Path.home()), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
        )
        async with asyncio.timeout(18):
            raw, _ = await proc.communicate(json.dumps({"offer": offer, "full": full}).encode())
        if proc.returncode != 0 or len(raw) > 131072:
            raise DeskError(_DEFAULT)
        data = json.loads(raw)
        if offer is None and data == {"ready": True}:
            return "ready"
        answer = data.get("answer")
        if offer and isinstance(answer, str) and answer.startswith("v=0") and len(answer) <= 65536:
            return answer
        raise DeskError(_ERRORS.get(data.get("error"), _DEFAULT))
    except DeskError:
        raise
    except Exception:  # noqa: BLE001 - sanitized failure at the external library boundary
        raise DeskError(_DEFAULT) from None
    finally:
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
