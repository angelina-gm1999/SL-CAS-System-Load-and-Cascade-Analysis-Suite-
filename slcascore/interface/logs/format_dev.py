from __future__ import annotations
from .models import LogEvent

def format_dev(event: LogEvent) -> str:
    ts = event.timestamp.isoformat()
    lvl = event.level.value.upper()
    ch = event.channel.value.upper()

    dev_msg = event.dev_message or "(no dev message)"

    details = ""
    if event.details:
        details = f" | details={event.details}"

    return f"[{ts}] [{ch}] [{lvl}] {dev_msg}{details}"
