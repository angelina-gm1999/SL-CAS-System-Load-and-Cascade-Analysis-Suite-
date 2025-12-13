"""
Minimal end-to-end SL-CAS scenario.
Demonstrates engine assembly, propagation, and stress classification.
"""


from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from slcascore.api_core.assemble import build_engine
from slcascore.config.schemas import RunConfig


def main():
    # ------------------------------------------------------------
    # RNG (deterministic run)
    # ------------------------------------------------------------
    rng = np.random.default_rng(123)

    # ------------------------------------------------------------
    # Minimal 3-node system:
    # Source -> Processor -> Sink
    # ------------------------------------------------------------
    nodes = {
        "Source": {"node_class": "supply"},
        "Processor": {"node_class": "supply"},
        "Sink": {"node_class": "supply"},
    }

    edges = [
        {
            "from": "Source",
            "to": "Processor",
            "weight": 1.0,
            "propagation_mode": "PM1",
            "params": {},
        },
        {
            "from": "Processor",
            "to": "Sink",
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
        history_windows={k: 5 for k in nodes},
    )

    # ------------------------------------------------------------
    # Run configuration
    # ------------------------------------------------------------
    run_config = RunConfig(
        name="minimal-example",
        description="Stable 3-node system under nominal load",
        data_sources=[],
        dt=1.0,
        horizon_steps=12,
        random_seed=123,
    )

    # ------------------------------------------------------------
    # Build engine
    # ------------------------------------------------------------
    engine = build_engine(
        bundle=bundle,
        run_config=run_config,
        rng=rng,
    )

    # ------------------------------------------------------------
    # Run simulation
    # ------------------------------------------------------------
    trajectory = engine.run_once(steps=run_config.horizon_steps)

    # ------------------------------------------------------------
    # Simple output summary
    # ------------------------------------------------------------
    print("\nFinal node states:")
    final_snapshot = trajectory[-1]

    for node_id, node_state in final_snapshot.items():
        print(
            f"{node_id:>10} | "
            f"SI={node_state.SI:.3f} | "
            f"status={node_state.node_status}"
        )


if __name__ == "__main__":
    main()
