from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from slcascore.api_core.assemble import build_engine
from slcascore.config.schemas import RunConfig


# ---------------------------------------------------------------------
# Resolve paths robustly (relative to THIS file, not cwd)
# ---------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "gradual_stress.csv"


def main():
    # ------------------------------------------------------------
    # Load scenario data
    # ------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)

    # ------------------------------------------------------------
    # Minimal 2-node system:
    # Source -> Processor
    # ------------------------------------------------------------
    nodes = {
        "Source": {"node_class": "supply"},
        "Processor": {"node_class": "supply"},
    }

    edges = [
        {
            "from": "Source",
            "to": "Processor",
            "weight": 1.0,
            "propagation_mode": "PM1",
            "params": {},
        },
    ]

    bundle = SimpleNamespace(
        nodes=nodes,
        edges=edges,
        derived_order={k: {} for k in nodes},
        stress_order={k: {} for k in nodes},
        history_windows={k: 3 for k in nodes},
    )

    # ------------------------------------------------------------
    # Run configuration
    # ------------------------------------------------------------
    run_config = RunConfig(
        name="gradual-stress",
        description="Gradual stress accumulation scenario",
        data_sources=[],
        dt=1.0,
        horizon_steps=len(df),
        random_seed=123,
    )

    # ------------------------------------------------------------
    # Build engine
    # ------------------------------------------------------------
    rng = np.random.default_rng(123)
    engine = build_engine(
        bundle=bundle,
        run_config=run_config,
        rng=rng,
    )

    # ------------------------------------------------------------
    # Run scenario step-by-step
    # ------------------------------------------------------------
    trajectory = []

    for _, row in df.iterrows():
        # Inject gradual load into Source base state
        engine.nodes["Source"].base[:] = row["source_load"]

        # Advance one step
        snap = engine.run_once(steps=1)[0]
        trajectory.append(snap)

    # ------------------------------------------------------------
    # Output summary
    # ------------------------------------------------------------
    print("\nGradual stress scenario:")
    for i, snap in enumerate(trajectory):
        print(
            f"t={i:02d} | "
            f"Source SI={snap['Source'].SI:.3f} "
            f"({snap['Source'].node_status}) | "
            f"Processor SI={snap['Processor'].SI:.3f} "
            f"({snap['Processor'].node_status})"
        )


if __name__ == "__main__":
    main()
