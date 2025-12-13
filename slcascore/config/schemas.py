from __future__ import annotations

from typing import List, Optional
from pathlib import Path

from pydantic import BaseModel, Field, ConfigDict


class DataSource(BaseModel):
    """
    One input data source (e.g. a CSV or Excel file).
    You can extend this later when your configs get fancier.
    """
    path: Path = Field(..., description="Path to the input file (CSV/Excel/etc)")
    kind: str = Field(
        "csv",
        description="Type of file: 'csv', 'excel', 'json', etc.",
    )


class RunConfig(BaseModel):
    """
    High-level configuration for a single SL-CAS run.
    This is intentionally minimal for now.
    """
    name: str = Field(..., description="Human-readable name for this run")
    description: Optional[str] = Field(
        None,
        description="Optional description of what this run is about",
    )

    data_sources: List[DataSource] = Field(
        default_factory=list,
        description="List of input data sources feeding this run",
    )

    dt: float = Field(
        1.0,
        description="Time step size in whatever units your data uses (e.g. days)",
    )
    horizon_steps: int = Field(
        100,
        description="How many steps forward to simulate / filter",
    )

    random_seed: Optional[int] = Field(
        None,
        description="Optional random seed for reproducible simulations",
    )

    model_config = ConfigDict(
        arbitrary_types_allowed=True
    )
