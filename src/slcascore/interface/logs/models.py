from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any


class LogAudience(enum.Enum):
    USER = "user"
    DEV = "dev"
    BOTH = "both"


class LogLevel(enum.Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class LogChannel(enum.Enum):
    INGESTION = "ingestion"
    FILTERING = "filtering"
    SIMULATION = "simulation"
    DETECTION = "detection"
    REPORTING = "reporting"
    INTERFACE = "interface"


@dataclass
class LogEvent:
    timestamp: datetime
    audience: LogAudience
    level: LogLevel
    channel: LogChannel
    user_message: Optional[str] = None
    dev_message: Optional[str] = None
    details: Optional[Dict[str, Any]] = field(default_factory=dict)
    run_id: Optional[str] = None
    request_id: Optional[str] = None
