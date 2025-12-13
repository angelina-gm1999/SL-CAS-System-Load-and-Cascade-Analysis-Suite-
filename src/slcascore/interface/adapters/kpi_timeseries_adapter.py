from __future__ import annotations
from typing import Dict, Any, List


def prepare_kpi_timeseries(kpi_data: Dict[str, List[float]]) -> Dict[str, Any]:
    """
    Convert KPI timeseries into UI-ready structure.

    Input:
      {
        "throughput": [1,2,3],
        "stress": [0.2,0.3],
      }

    Output:
      {
        "series": [
           {"name": "throughput", "values": [...]},
           {"name": "stress", "values": [...]}
        ]
      }
    """

    if not isinstance(kpi_data, dict):
        raise TypeError("kpi_data must be dict")

    series = []
    for name, vals in kpi_data.items():
        if not isinstance(vals, list):
            raise TypeError(f"KPI {name} must be a list of values")

        series.append({
            "name": name,
            "values": [float(x) for x in vals],
        })

    return {"series": series}
