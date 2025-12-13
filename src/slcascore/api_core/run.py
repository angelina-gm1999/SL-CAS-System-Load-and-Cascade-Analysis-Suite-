from __future__ import annotations
import uuid
import numpy as np

from slcascore.api_core.results import RunResult
from slcascore.state.lagged import AugmentedState
from slcascore.state.vector import StateVector


def run_once(engine, ingest_data):
    """
    Full v0 EKF loop + event integration + final detection + forecast.
    """

    run_id = str(uuid.uuid4())

    # --------------------------------------------------------
    # Determine state dimension
    # --------------------------------------------------------
    n = engine.backbone.index_map.total_state_dim()

    # --------------------------------------------------------
    # Initial state
    # --------------------------------------------------------
    init_vec = np.zeros(n, dtype=float)
    init_sv = StateVector(init_vec, engine.backbone.index_map)

    init_aug = AugmentedState.from_current(init_sv, L=engine.backbone.lag_order)

    # --------------------------------------------------------
    # Initial covariance + process noise Q
    # --------------------------------------------------------
    Q = np.eye(n, dtype=float) * 1e-3

    # --------------------------------------------------------
    # EKF setup
    # --------------------------------------------------------
    filt = engine.filter_cls(
        backbone=engine.backbone,
        jacobian_fn=engine.backbone.jacobian,
        obs_model=engine.obs_model,
        Q=Q,
    )

    fstate = type(
        "InitFState",
        (),
        {"mean": init_aug, "cov": Q.copy(), "regime": "normal",
         "lambda_pred": None, "lambda_post": None},
    )()

    # --------------------------------------------------------
    # Storage
    # --------------------------------------------------------
    state_history = []
    obs_history = []
    event_log = []

    # --------------------------------------------------------
    # Main loop
    # --------------------------------------------------------
    for obs_dict in ingest_data["obs"]:
        # Predict
        pred_state = filt.predict(
            fstate=fstate,
            rng=engine.rng,
            dt=engine.dt
        )

        # Inject event dynamics BEFORE update
        jumps, ev_info = engine.event_process.step(
            state=pred_state.mean.current(),
            dt=engine.dt,
            rng=engine.rng
        )

        # Add jump to predicted state
        pred_state.mean.current().values += jumps

        # Log events
        event_log.append(ev_info)

        # Update
        updated_state = filt.update(pred_state, obs_dict)
        fstate = updated_state

        # Save history
        state_history.append(updated_state.mean.current().values.copy())
        obs_history.append(obs_dict)

    # --------------------------------------------------------
    # Detection (final snapshot)
    # --------------------------------------------------------
    last_state = fstate.mean.current()

    detections = {
        "pressure": engine.backbone.compute_pressure(last_state.values),
        "stability": engine.backbone.jacobian_summary(last_state.values),
    }

    # --------------------------------------------------------
    # Simple forecast: one forward Euler step through integrator
    # --------------------------------------------------------
    forecast = engine.integrator.step_forward(
        state=fstate.mean.current(),
        rng=engine.rng
    )

    # --------------------------------------------------------
    # Build result
    # --------------------------------------------------------
    return RunResult(
        run_id=run_id,
        states=state_history,
        observations=obs_history,
        events=event_log,
        detections=detections,
        forecast=forecast.values.copy(),
        metadata={"dt": engine.dt},
    )
