from __future__ import annotations
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple


# ============================================================
# TransformContext
# ============================================================

@dataclass(frozen=True)
class TransformContext:
    """
    Optional context for transforms that need extra parameters,
    such as bounds [a, b] for scaled logit transforms.
    """
    bounds: Optional[Tuple[float, float]] = None



# ============================================================
# TransformSpec — abstract base class
# ============================================================

class TransformSpec(ABC):
    """
    Base class for monotone transforms T: raw -> state.

    Required APIs:
        - forward(x)
        - inverse(y)
        - d_forward_dx(x)
        - d_inverse_dy(y)

    All must accept optional TransformContext.
    """

    name: str
    support: str

    def __init__(self, name: str, support: str, eps: float = 1e-8):
        self.name = name
        self.support = support
        self.eps = float(eps)

    @abstractmethod
    def forward(self, x: np.ndarray, ctx: Optional[TransformContext] = None) -> np.ndarray:
        ...

    @abstractmethod
    def inverse(self, y: np.ndarray, ctx: Optional[TransformContext] = None) -> np.ndarray:
        ...

    @abstractmethod
    def d_forward_dx(self, x: np.ndarray, ctx: Optional[TransformContext] = None) -> np.ndarray:
        ...

    @abstractmethod
    def d_inverse_dy(self, y: np.ndarray, ctx: Optional[TransformContext] = None) -> np.ndarray:
        ...



# ============================================================
# IDENTITY
# ============================================================

class IdentityTransform(TransformSpec):
    def __init__(self, eps: float = 1e-8):
        super().__init__("identity", "R", eps)

    def forward(self, x, ctx=None):
        return np.asarray(x, float)

    def inverse(self, y, ctx=None):
        return np.asarray(y, float)

    def d_forward_dx(self, x, ctx=None):
        return np.ones_like(x, float)

    def d_inverse_dy(self, y, ctx=None):
        return np.ones_like(y, float)



# ============================================================
# POSITIVE LOG (x>0)
# ============================================================

class PositiveLogTransform(TransformSpec):
    def __init__(self, eps_log: float = 1e-8):
        super().__init__("log", "(0,∞)", eps_log)

    def _clamp_x(self, x):
        return np.maximum(np.asarray(x, float), self.eps)

    def forward(self, x, ctx=None):
        xc = self._clamp_x(x)
        return np.log(xc)

    def inverse(self, y, ctx=None):
        return np.exp(np.asarray(y, float))

    def d_forward_dx(self, x, ctx=None):
        xc = self._clamp_x(x)
        return 1.0 / xc

    def d_inverse_dy(self, y, ctx=None):
        return np.exp(np.asarray(y, float))



# ============================================================
# UNIT INTERVAL LOGIT (0<p<1)
# ============================================================

class UnitIntervalLogitTransform(TransformSpec):
    def __init__(self, eps_logit: float = 1e-8):
        super().__init__("logit", "(0,1)", eps_logit)

    def _clamp(self, p):
        p = np.asarray(p, float)
        return np.clip(p, self.eps, 1 - self.eps)

    @staticmethod
    def _sigma(y):
        y = np.asarray(y, float)
        return 1.0 / (1.0 + np.exp(-y))

    def forward(self, x, ctx=None):
        p = self._clamp(x)
        return np.log(p / (1 - p))

    def inverse(self, y, ctx=None):
        return self._sigma(y)

    def d_forward_dx(self, x, ctx=None):
        p = self._clamp(x)
        return 1.0 / (p * (1 - p))

    def d_inverse_dy(self, y, ctx=None):
        sigma = self._sigma(y)
        return sigma * (1 - sigma)



# ============================================================
# BOUNDED LOGIT [a,b]
# ============================================================

class BoundedLogitTransform(TransformSpec):
    def __init__(self, eps_bounds: float = 1e-8):
        super().__init__("bounded_logit", "[a,b]", eps_bounds)

    def _extract_bounds(self, ctx):
        if ctx is None or ctx.bounds is None:
            raise ValueError("Bounds must be provided to BoundedLogitTransform.")
        a, b = ctx.bounds
        if b <= a:
            raise ValueError(f"Invalid bounds [{a}, {b}]")
        return float(a), float(b)

    def _clamp_x(self, x, a, b):
        x = np.asarray(x, float)
        return np.clip(x, a + self.eps, b - self.eps)

    def forward(self, x, ctx=None):
        a, b = self._extract_bounds(ctx)
        xc = self._clamp_x(x, a, b)
        p = (xc - a) / (b - a)
        return np.log(p / (1 - p))

    def inverse(self, y, ctx=None):
        a, b = self._extract_bounds(ctx)
        sigma = 1.0 / (1.0 + np.exp(-np.asarray(y, float)))
        return a + (b - a) * sigma

    def d_forward_dx(self, x, ctx=None):
        a, b = self._extract_bounds(ctx)
        xc = self._clamp_x(x, a, b)
        p = (xc - a) / (b - a)
        return 1.0 / ((b - a) * p * (1 - p))

    def d_inverse_dy(self, y, ctx=None):
        a, b = self._extract_bounds(ctx)
        sigma = 1.0 / (1.0 + np.exp(-np.asarray(y, float)))
        return (b - a) * sigma * (1 - sigma)



# ============================================================
# LOG1P (x>=0)
# ============================================================

class Log1pTransform(TransformSpec):
    def __init__(self, eps: float = 1e-8):
        super().__init__("log1p", "[0,∞)", eps)

    def _clamp_x(self, x):
        return np.maximum(np.asarray(x, float), 0.0)

    def forward(self, x, ctx=None):
        return np.log1p(self._clamp_x(x))

    def inverse(self, y, ctx=None):
        return np.exp(np.asarray(y, float)) - 1.0

    def d_forward_dx(self, x, ctx=None):
        xc = self._clamp_x(x)
        out = 1.0 / (1.0 + xc)
        out[xc == 0.0] = 0.5
        return out

    def d_inverse_dy(self, y, ctx=None):
        return np.exp(np.asarray(y, float))
