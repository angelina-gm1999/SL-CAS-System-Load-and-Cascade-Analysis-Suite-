from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class RunResult:
    run_id: str
    states: List[Any]
    observations: List[Any]
    events: List[Dict[str, Any]]
    detections: Dict[str, Any]
    forecast: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
