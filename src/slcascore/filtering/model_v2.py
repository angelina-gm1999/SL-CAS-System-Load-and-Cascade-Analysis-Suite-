from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Callable


@dataclass
class MeasurementChannelV2:
    bucket: str          # example: "base_0"
    noise_var: float     # scalar R
    transform: Callable[[float], float] | None = None


@dataclass
class NodeMeasurementModelV2:
    """
    KPI name → MeasurementChannelV2
    """
    channels: Dict[str, MeasurementChannelV2]

    def apply(self, kpi: str, value: float) -> float:
        ch = self.channels[kpi]
        if ch.transform:
            return float(ch.transform(value))
        return float(value)
