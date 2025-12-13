from __future__ import annotations
from typing import List
from slcascore.interface.logs.models import LogEvent, LogAudience
from slcascore.interface.logs.sinks import BaseSink



class LogRouter:
    def __init__(self,
                 user_sinks: List[BaseSink],
                 dev_sinks: List[BaseSink]):
        self.user_sinks = user_sinks
        self.dev_sinks = dev_sinks

    def emit(self, event: LogEvent):
        if event.audience in (LogAudience.USER, LogAudience.BOTH):
            for s in self.user_sinks:
                s.write(event)

        if event.audience in (LogAudience.DEV, LogAudience.BOTH):
            for s in self.dev_sinks:
                s.write(event)
