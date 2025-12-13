from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from slcascore.api_core.assemble import build_engine
from slcascore.config.schemas import RunConfig


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "port_la_teu.csv"


def main():
    # ------------------------------------------------------------
    # Load public data
    # ------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)

    # Normalize TEU into [0, 1] stress proxy
    x = df["teu"].to_numpy(dtype=float)
    x = (x - x.min()) / (x.max() - x.min())

    # ------------------------------------------------------------
    # System definition
    # ------------------------------------------------------------
    nodes = {
        "Port": {"node_class": "supply"},
        "Logistics": {"node_class": "supply"},
        "Retail": {"node_class": "supply"},
    }

    edges = [
        {"from": "Port", "to": "Logistics", "weight": 1.2, "propagation_mode": "PM1"},
        {"from": "Logistics", "to": "Retail", "weight": 0.9, "propagation_mode": "PM1"},
    ]

    bundle = SimpleNamespace(
        nodes=nodes,
        edges=edges,
        derived_order={k: {} for k in nodes},
        stress_order={k: {} for k in nodes},
        history_windows={k: 4 for k in nodes},
    )

    run_config = RunConfig(
        name="port-la-teu-proxy",
        description="Public Port of LA TEU data as logistics stress proxy",
        data_sources=[],
        dt=1.0,
        horizon_steps=len(x),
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
    # Run scenario
    # ------------------------------------------------------------
    print("\nPort of LA TEU stress scenario:\n")

    for t, val in enumerate(x):
        # Exaggerate load slightly to trigger dynamics
        engine.nodes["Port"].base[:] = val * 2.0

        snap = engine.run_once(steps=1)[0]

        print(
            f"t={t:02d} | "
            f"Port SI={snap['Port'].SI:.3f} ({snap['Port'].node_status}) | "
            f"Logistics SI={snap['Logistics'].SI:.3f} ({snap['Logistics'].node_status}) | "
            f"Retail SI={snap['Retail'].SI:.3f} ({snap['Retail'].node_status})"
        )


if __name__ == "__main__":
    main()
