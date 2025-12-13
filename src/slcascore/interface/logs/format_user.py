from __future__ import annotations
from .models import LogEvent

def format_user(event: LogEvent) -> str:
    ts = event.timestamp.strftime("%H:%M:%S")
    msg = event.user_message or "(no user message)"
    return f"[{ts}] {event.level.value.upper()}: {msg}"
