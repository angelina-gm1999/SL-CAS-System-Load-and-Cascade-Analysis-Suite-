from __future__ import annotations
import sys
import json
from pathlib import Path
from .models import LogEvent
from slcascore.interface.logs.format_user import format_user
from slcascore.interface.logs.format_dev import format_dev



class BaseSink:
    def write(self, event: LogEvent):
        raise NotImplementedError


class ConsoleUserSink(BaseSink):
    def write(self, event: LogEvent):
        msg = format_user(event)
        print(msg, file=sys.stdout)


class ConsoleDevSink(BaseSink):
    def write(self, event: LogEvent):
        msg = format_dev(event)
        print(msg, file=sys.stderr)


class FileDevSink(BaseSink):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: LogEvent):
        obj = {
            "timestamp": event.timestamp.isoformat(),
            "audience": event.audience.value,
            "level": event.level.value,
            "channel": event.channel.value,
            "user_message": event.user_message,
            "dev_message": event.dev_message,
            "details": event.details,
            "run_id": event.run_id,
            "request_id": event.request_id,
        }
        with self.path.open("a", encoding="utf8") as f:
            f.write(json.dumps(obj) + "\n")
