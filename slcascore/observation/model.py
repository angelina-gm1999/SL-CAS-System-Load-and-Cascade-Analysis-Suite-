from __future__ import annotations

import numpy as np
from typing import List, Dict, Literal, Optional

from slcascore.state.vector import StateVector
from slcascore.transforms.registry import TransformRegistry
from slcascore.observation.noise import observation_noise


class ObservationModel:
    """
    Observation model h(s) with:
        - transform-aware noise
        - optional sensor nonlinearities
        - simple linear mapping from state → KPI-space
    """

    def __init__(
        self,
        index_map,
        kpi_specs: List,
        transforms: TransformRegistry,
        noise_rules: Optional[Dict[str, str]] = None,
        sensor_config: Optional[Dict[str, dict]] = None,
    ):
        """
        Parameters
        ----------
        index_map : IndexMap
            Maps (node, var) → index in state vector.
        kpi_specs : list[KpiSpec]
            Each defines:
                - id
                - source (node,var)
                - formula (optional)
                - transform_type (log, logit, identity…)
        transforms : TransformRegistry
            Gives forward/inverse + metadata for each KPI transform.
        noise_rules : dict[str, str], optional
            Override: kpi_id → noise rule ("log", "logit", etc.)
            If omitted, rule inferred from transform.
        sensor_config : dict[str, dict], optional
            kpi_id → { "nonlinearity": "saturation"/"softplus", ... }
        """
        self.index_map = index_map
        self.kpi_specs = kpi_specs
        self.transforms = transforms

        self.noise_rules = noise_rules or {}
        self.sensor_config = sensor_config or {}

        # Precompute state indices
        self._indices = []
        for k in kpi_specs:
            node = k.source_node
            var = k.source_var
            idx = index_map.index_of(node, var)
            self._indices.append(idx)

    # ----------------------------------------------------------------------
    # PREDICT h(s)
    # ----------------------------------------------------------------------

    def predict(self, state: StateVector) -> np.ndarray:
        """
        Compute predicted KPI observations in transformed space.
        Sensor nonlinearities (if configured) act AFTER the transform.

        Steps:F
            1. Extract raw state components
            2. Apply inverse transform to get KPI natural-space
            3. Apply KPI formula (if present)
            4. Apply forward transform to get measurement-space
            5. Apply sensor nonlinearity distortion
        """
        y = []

        for kpi in self.kpi_specs:
            idx = self.index_map.index_of(kpi.source_node, kpi.source_var)
            raw = state[idx]

            # 1) inverse transform → natural domain
            T = self.transforms.get(kpi.transform_type)
            x_nat = T.inverse(raw)

            # 2) apply KPI formula if defined
            if kpi.formula is not None:
                x_nat = kpi.formula(x_nat)

            # 3) forward transform back
            y_k = T.forward(x_nat)

            # 4) sensor nonlinearity
            if kpi.id in self.sensor_config:
                cfg = self.sensor_config[kpi.id]
                nl = cfg.get("nonlinearity")

                if nl == "saturation":
                    lower = cfg.get("lower", 0.0)
                    upper = cfg.get("upper", 1.0)
                    # clamp effect (simulate measurement saturation)
                    y_k = np.clip(y_k, lower, upper)

                elif nl == "softplus":
                    # softplus smoothing on output
                    y_k = np.log1p(np.exp(y_k))

            y.append(float(y_k))

        return np.asarray(y, dtype=float)

    def jacobian(self, state) -> np.ndarray:
        """
        Jacobian of h(s). Supports both StateVector and numpy array inputs.
        """

        # Normalize state input
        if hasattr(state, "values"):
            x = state.values
        else:
            x = np.asarray(state, dtype=float)

        m = len(self.kpi_specs)
        n = x.shape[0]
        H = np.zeros((m, n), dtype=float)

        for i, kpi in enumerate(self.kpi_specs):
            idx = self.index_map.index_of(kpi.source_node, kpi.source_var)

            T = self.transforms.get(kpi.transform_type)

            raw = x[idx]
            x_nat = T.inverse(raw)

            # KPI formula derivative-
            if kpi.formula is not None and hasattr(kpi.formula, "derivative"):
                fx = kpi.formula.derivative(x_nat)
            else:
                fx = 1.0

            # Transform derivative
            if hasattr(T, "jac_forward"):
                jac_T = T.jac_forward(x_nat)
            else:
                # Identity or anything without jac_forward → derivative = 1
                jac_T = 1.0


            base = fx * jac_T

            # Sensor nonlinearities
            if kpi.id in self.sensor_config:
                cfg = self.sensor_config[kpi.id]
                nl = cfg.get("nonlinearity")

                if nl == "saturation":
                    lower = cfg.get("lower", 0.0)
                    upper = cfg.get("upper", 1.0)
                    if x_nat <= lower or x_nat >= upper:
                        base = 0.0

                elif nl == "softplus":
                    sig = 1.0 / (1.0 + np.exp(-base))
                    base = base * sig

            H[i, idx] = base

        return H



    # ----------------------------------------------------------------------
    # NOISE R_t
    # ----------------------------------------------------------------------

    def noise(self, y_pred: np.ndarray) -> np.ndarray:
        """
        Build heteroskedastic noise matrix R_t based on:
            - metric transform
            - per-KPI override
            - sensor nonlinearities inflating noise
        """
        rules = []
        params = []

        # Build rule list per component
        for kpi in self.kpi_specs:
            if kpi.id in self.noise_rules:
                rule = self.noise_rules[kpi.id]
            else:
                # infer from transform
                tr = kpi.transform_type
                if tr == "log":
                    rule = "log"
                elif tr == "logit":
                    rule = "logit"
                else:
                    rule = "identity"

            rules.append(rule)
            params.append({})

        # Apply rule for each entry
        R_parts = []
        for i, rule in enumerate(rules):
            yi = np.array([y_pred[i]])
            Ri = observation_noise(yi, rule=rule, **params[i])
            R_parts.append(Ri[0, 0])

        return np.diag(R_parts)
