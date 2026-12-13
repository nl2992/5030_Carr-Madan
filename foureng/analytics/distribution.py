"""Density, distribution function, quantiles and moments from a characteristic function.

The variable throughout is the log return ``X = log(S_T / F_0)``, the same one
every ``foureng`` characteristic function describes. Results for the terminal
spot follow by change of variables: ``S_T = F_0 * exp(X)``, so the spot
quantile at level ``q`` is ``F_0 * exp(x_q)`` and the spot density is
``f_X(log(s / F_0)) / s``.

Density and distribution function use the cosine expansion of Fang and
Oosterlee (2008, section 2.2) on the truncation interval ``[a, b]`` sized from
the cumulants:

    f(x) ~ sum'_{k=0}^{N-1} A_k cos(k pi (x - a) / (b - a)),
    A_k  = 2 / (b - a) * Re[ phi(k pi / (b - a)) exp(-i k pi a / (b - a)) ],

where the prime halves the ``k = 0`` term. Integrating term by term gives the
distribution function in closed form,

    F(x) ~ (x - a) / (b - a) + sum_{k>=1} A_k (b - a) / (k pi) sin(k pi (x - a) / (b - a)),

which converges exponentially for smooth densities, like the COS price.
Quantiles invert ``F`` by Brent's method on ``[a, b]``. Moments come from the
cumulants, read off the characteristic function by the Cauchy integral in
:func:`foureng.utils.cumulants.cumulants_from_cf`.

Reference: Fang, F. & Oosterlee, C.W. (2008), *A Novel Pricing Method for
European Options Based on Fourier-Cosine Series Expansions.* SIAM Journal on
Scientific Computing, 31(2), 826-848.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ..models.base import CharFunc, ForwardSpec
from ..models.registry import MODEL_REGISTRY
from ..utils.cumulants import Cumulants, cos_truncation_interval, cumulants_from_cf

__all__ = [
    "ReturnMoments",
    "cf_cdf",
    "cf_density",
    "cf_moments",
    "cf_quantile",
    "return_cdf",
    "return_density",
    "return_moments",
    "return_quantile",
]


@dataclass(frozen=True)
class ReturnMoments:
    """Moments of the log return ``X = log(S_T / F_0)``.

    ``skewness`` is ``c3 / c2^1.5`` and ``excess_kurtosis`` is ``c4 / c2^2``,
    with ``c_n`` the cumulants.
    """

    mean: float
    variance: float
    skewness: float
    excess_kurtosis: float
    cumulants: tuple[float, float, float, float]

    @property
    def std(self) -> float:
        return float(np.sqrt(self.variance))


def _cos_coefficients(phi: CharFunc, a: float, b: float, N: int) -> np.ndarray:
    if not (np.isfinite(a) and np.isfinite(b) and b > a):
        raise ValueError(f"need a finite interval with b > a, got [{a}, {b}]")
    if N < 2:
        raise ValueError(f"N must be >= 2, got {N}")
    k = np.arange(N)
    w = k * np.pi / (b - a)
    vals = np.asarray(phi(w.astype(np.complex128)), dtype=np.complex128)
    A = 2.0 / (b - a) * np.real(vals * np.exp(-1j * w * a))
    return A


def _series(trig, theta: np.ndarray, k: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """``sum_k coef_k * trig(theta * k)`` for each ``theta``, in blocks to bound memory."""
    flat = theta.ravel()
    out = np.empty(flat.size, dtype=np.float64)
    block = max(1, 4_000_000 // k.size)
    for s in range(0, flat.size, block):
        out[s : s + block] = trig(np.multiply.outer(flat[s : s + block], k)) @ coef
    return out.reshape(theta.shape)


def cf_density(phi: CharFunc, x, a: float, b: float, *, N: int = 4096) -> np.ndarray:
    """Density of ``X`` at points ``x`` from its characteristic function ``phi``.

    ``[a, b]`` must hold almost all of the mass (see
    :func:`foureng.utils.cumulants.cos_truncation_interval`). The density is
    zero outside ``[a, b]``. Convergence in ``N`` is exponential when the CF
    decays exponentially (BSM, NIG, Heston, Bates) and algebraic when it does
    not (VG, where ``|phi(u)| ~ |u|^(-2T/nu)``): the default ``N = 4096``
    gives about 1e-12 for the former and 5e-7 for VG at ``T = 0.5, nu = 0.3``.
    The cosine series can dip slightly below zero in
    the far tails; values are returned as computed, not clipped, so callers
    can see the truncation error.
    """
    x = np.asarray(x, dtype=np.float64)
    A = _cos_coefficients(phi, a, b, N)
    A[0] *= 0.5
    k = np.arange(N)
    xx = np.clip(x, a, b)
    out = _series(np.cos, (xx - a) * np.pi / (b - a), k, A)
    return np.where((x >= a) & (x <= b), out, 0.0)


def cf_cdf(phi: CharFunc, x, a: float, b: float, *, N: int = 4096) -> np.ndarray:
    """Distribution function ``P(X <= x)`` from the characteristic function.

    Clipped to ``[0, 1]``; 0 below ``a`` and 1 above ``b``.
    """
    x = np.asarray(x, dtype=np.float64)
    A = _cos_coefficients(phi, a, b, N)
    k = np.arange(1, N)
    xx = np.clip(x, a, b)
    series = _series(np.sin, (xx - a) * np.pi / (b - a), k, A[1:] * (b - a) / (k * np.pi))
    return np.clip((xx - a) / (b - a) + series, 0.0, 1.0)


def cf_quantile(phi: CharFunc, q, a: float, b: float, *, N: int = 4096) -> np.ndarray:
    """Quantiles ``x_q`` with ``P(X <= x_q) = q`` for levels ``q`` in ``(0, 1)``.

    Each level is solved by Brent's method on ``[a, b]`` against
    :func:`cf_cdf`, to an absolute tolerance of ``1e-12`` in ``x``.
    """
    q = np.asarray(q, dtype=np.float64)
    if np.any((q <= 0.0) | (q >= 1.0)) or not np.all(np.isfinite(q)):
        raise ValueError("quantile levels must lie strictly between 0 and 1")
    A = _cos_coefficients(phi, a, b, N)
    k = np.arange(1, N)
    sin_w = A[1:] * (b - a) / (k * np.pi)
    scale = np.pi / (b - a)

    def F(x: float) -> float:
        return float((x - a) / (b - a) + np.sin((x - a) * scale * k) @ sin_w)

    out = np.empty(q.size, dtype=np.float64)
    for i, level in enumerate(q.ravel()):
        out[i] = brentq(lambda x, lv=level: F(x) - lv, a, b, xtol=1e-12, rtol=1e-14)
    return out.reshape(q.shape)


def cf_moments(phi: CharFunc, *, radius: float = 0.25, M: int = 64) -> ReturnMoments:
    """Mean, variance, skewness and excess kurtosis from the characteristic function.

    ``radius`` must sit inside the strip where ``phi`` is analytic around 0
    (the exponential-moment strip); the default suits every registry model
    at ordinary parameters.
    """
    c1, c2, c3, c4 = (float(c) for c in cumulants_from_cf(phi, order=4, radius=radius, M=M))
    if c2 <= 0.0:
        raise FloatingPointError(f"non-positive variance {c2} recovered from the CF")
    return ReturnMoments(
        mean=c1,
        variance=c2,
        skewness=c3 / c2**1.5,
        excess_kurtosis=c4 / c2**2,
        cumulants=(c1, c2, c3, c4),
    )


def _model_cf_and_interval(model: str, fwd: ForwardSpec, params, L: float):
    if model not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {model!r}")
    entry = MODEL_REGISTRY[model]
    c1, c2, c4 = entry.cumulants(fwd, params)
    a, b = cos_truncation_interval(Cumulants(c1=c1, c2=c2, c4=c4), L=L)

    def phi(u):
        return entry.cf(u, fwd, params)

    return phi, float(a), float(b)


def return_density(
    model: str, x, fwd: ForwardSpec, params, *, N: int = 4096, L: float = 12.0
) -> np.ndarray:
    """Density of ``log(S_T / F_0)`` at ``x`` for a registry model."""
    phi, a, b = _model_cf_and_interval(model, fwd, params, L)
    return cf_density(phi, x, a, b, N=N)


def return_cdf(
    model: str, x, fwd: ForwardSpec, params, *, N: int = 4096, L: float = 12.0
) -> np.ndarray:
    """``P(log(S_T / F_0) <= x)`` for a registry model."""
    phi, a, b = _model_cf_and_interval(model, fwd, params, L)
    return cf_cdf(phi, x, a, b, N=N)


def return_quantile(
    model: str, q, fwd: ForwardSpec, params, *, N: int = 4096, L: float = 12.0
) -> np.ndarray:
    """Quantiles of ``log(S_T / F_0)`` at levels ``q`` for a registry model.

    The spot quantile is ``fwd.F0 * np.exp(return_quantile(...))``.
    """
    phi, a, b = _model_cf_and_interval(model, fwd, params, L)
    return cf_quantile(phi, q, a, b, N=N)


def return_moments(model: str, fwd: ForwardSpec, params) -> ReturnMoments:
    """Moments of ``log(S_T / F_0)`` for a registry model, from its characteristic function."""
    if model not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {model!r}")
    entry = MODEL_REGISTRY[model]
    return cf_moments(lambda u: entry.cf(u, fwd, params))
