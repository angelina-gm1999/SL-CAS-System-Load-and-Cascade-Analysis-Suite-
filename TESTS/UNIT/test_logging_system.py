import os
from datetime import datetime
from slcascore.interface.logs import (
    LogEvent, LogAudience, LogLevel, LogChannel,
    LogRouter,
)
from slcascore.interface.logs.sinks import (FileDevSink)
class DummySink:
    def __init__(self):
        self.events = []

    def write(self, event):
        self.events.append(event)


def test_user_event_routes_to_user_sink_only(tmp_path):
    user = DummySink()
    dev = DummySink()

    router = LogRouter([user], [dev])

    ev = LogEvent(
        timestamp=datetime.utcnow(),
        audience=LogAudience.USER,
        level=LogLevel.INFO,
        channel=LogChannel.INTERFACE,
        user_message="hello world",
    )

    router.emit(ev)

    assert len(user.events) == 1
    assert len(dev.events) == 0


def test_dev_event_routes_to_dev_sink_only(tmp_path):
    user = DummySink()
    dev = DummySink()

    router = LogRouter([user], [dev])

    ev = LogEvent(
        timestamp=datetime.utcnow(),
        audience=LogAudience.DEV,
        level=LogLevel.ERROR,
        channel=LogChannel.FILTERING,
        dev_message="stacktrace",
    )

    router.emit(ev)

    assert len(user.events) == 0
    assert len(dev.events) == 1


def test_file_sink_writes_json(tmp_path):
    log_path = tmp_path / "dev.log"
    sink = FileDevSink(log_path)

    ev = LogEvent(
        timestamp=datetime.utcnow(),
        audience=LogAudience.DEV,
        level=LogLevel.INFO,
        channel=LogChannel.INGESTION,
        dev_message="test",
    )

    sink.write(ev)

    assert log_path.exists()
    content = log_path.read_text().strip()
    assert "test" in content
