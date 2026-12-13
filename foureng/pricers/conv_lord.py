"""The true CONV method (Lord, Fang, Bervoets & Oosterlee 2008).

Reference: Lord, R., Fang, F., Bervoets, F. & Oosterlee, C.W. (2008), *A Fast
and Accurate FFT-Based Method for Pricing Early-Exercise Options Under Levy
Processes.* SIAM Journal on Scientific Computing, 30(4), 1678-1704.

This is a genuine implementation of the CONV recursion, distinct from the
Gil-Pelaez probability inversion that used to sit behind ``method="conv"``
(now :mod:`foureng.pricers.gil_pelaez`, ``method="gil_pelaez"``).

Convolution recursion
----------------------
With the state variable ``x = log(S_t / F_t)`` (as elsewhere in ``foureng``),
a Levy driver's increments over disjoint intervals are i.i.d., so the value
function at an exercise date ``t_m`` is the discounted convolution of the
value at ``t_{m+1}`` with the transition density of the increment
``Z = X_{t_{m+1}} - X_{t_m}``:

    V(x, t_m) = exp(-r*dt) * E[V(x + Z, t_{m+1})]

A damping exponent ``alpha`` (paper section 3, in the spirit of Carr-Madan
1999) makes the value function Fourier-integrable: write
``w(x) = exp(-alpha*x) * V(x)``. Taking the Fourier transform of the
recursion and applying the convolution theorem gives a one-step operator
that is entirely FFT/IFFT:

    V(x_j, t_m) = exp(alpha*x_j) * exp(-r*dt) *
                  Re{ IFFT[ FFT[w(x_j, t_{m+1})] * phi_Z(u_k - i*alpha) ] }_j

on the uniform, periodic grid ``x_j = a + j*dx`` (``j = 0, ..., N-1``) with
conjugate frequency grid ``u_k`` from the Nyquist relation ``dx*du = 2*pi/N``
(``u = 2*pi*fftfreq(N, dx)``; see :class:`~foureng.utils.grids.ConvLordGrid`).
Both the forward and inverse transforms are trapezoid-rule (rectangle, since
the grid is periodic) approximations of the continuous Fourier integral, and
the ``x_min`` offset phase cancels exactly between the two steps, so no
explicit phase correction is needed -- the whole step is the two-line FFT
product above.

``alpha > 0`` damps a call payoff's ``e^x`` growth for ``x -> +inf``;
``alpha < 0`` damps a put payoff's constant left tail for ``x -> -inf``.
:func:`conv_lord_price_at_strikes` and :func:`conv_lord_price` pick the sign
from ``cp`` automatically; :class:`~foureng.utils.grids.ConvLordGrid.alpha`
is a magnitude.

Supported products
-------------------
* European strips for **any** registry model, since a single step with the
  model's characteristic function over the full maturity ``T`` needs no
  i.i.d.-increment assumption.
* Bermudan call/put on an arbitrary sequence of exercise dates (uniform
  spacing is the common case, but the recursion below simply uses ``dt_m =
  t_{m+1} - t_m`` at each step, so non-uniform schedules work too), for the
  1-D Levy family in :data:`foureng.pricers.cos_bermudan._SUPPORTED_MODELS`
  (increments must be i.i.d. for the per-step transition CF to be reused).
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import numpy as np

from ..models.base import CharFunc, ForwardSpec
from ..models.registry import MODEL_REGISTRY
from ..products.bermudan import BermudanOption
from ..utils.cumulants import Cumulants, cos_truncation_interval
from ..utils.grids import ConvLordGrid
from .cos_bermudan import _SUPPORTED_MODELS, _model_cf_dt

__all__ = [
    "conv_lord_auto_grid",
    "conv_lord_price_at_strikes",
    "conv_lord_price",
]


def conv_lord_auto_grid(
    cumulants: tuple[float, float, float],
    *,
    N: int = 16384,
    L: float = 12.0,
    alpha: float = 1.5,
) -> ConvLordGrid:
    """Build a :class:`ConvLordGrid` from model cumulants at the horizon of interest.

    Uses the same Fang-Oosterlee cumulant heuristic as :func:`~foureng.pricers.cos.cos_auto_grid`
    to size the domain, with a wider default ``L`` since FFT circular
    wrap-around aliasing is less forgiving than COS truncation.

    The default ``N = 16384`` reaches about 1e-6 relative accuracy or better
    against the optimal-contour reference for European bsm/vg/kou/heston at
    T=1 (see tests/methods/test_conv_lord.py), and about 1e-6 against
    ``cos_bermudan_price`` for Bermudan puts on the 1-D Levy family, in a few
    milliseconds per price.
    """
    c1, c2, c4 = cumulants
    a, b = cos_truncation_interval(Cumulants(c1=c1, c2=c2, c4=c4), L=L)
    return ConvLordGrid(N=N, a=a, b=b, alpha=alpha)


def _call_cf_dt(
    cf_dt: Callable[[np.ndarray, float], np.ndarray], u: np.ndarray, *, dt: float
) -> np.ndarray:
    return cf_dt(u, dt)


def _payoff(x: np.ndarray, F_t: float, K: float, cp: int) -> np.ndarray:
    return np.maximum(cp * (F_t * np.exp(x) - K), 0.0)


def _fft_step(
    v: np.ndarray,
    x: np.ndarray,
    u: np.ndarray,
    alpha: float,
    phi_step: Callable[[np.ndarray], np.ndarray],
    disc: float,
) -> np.ndarray:
    """One backward CONV step over the full value grid ``v``."""
    damped = v * np.exp(-alpha * x)
    fft_vals = np.fft.fft(damped)
    cf_vals = np.asarray(phi_step(u - 1j * alpha), dtype=np.complex128)
    return disc * np.real(np.fft.ifft(fft_vals * cf_vals)) * np.exp(alpha * x)


def _fft_step_at_zero(
    v: np.ndarray,
    x: np.ndarray,
    u: np.ndarray,
    alpha: float,
    phi_step: Callable[[np.ndarray], np.ndarray],
    disc: float,
) -> float:
    """Discounted continuation value at ``x = 0`` exactly (no grid alignment needed).

    ``x = 0`` is ``S_t = F_t`` (spot growing at the risk-free/dividend-adjusted
    rate), which is always the state at ``t = 0``. The discretized inverse
    transform at an arbitrary target ``x_target`` is

        c(x_target) = (1/N) * sum_k FFT[damped](k) * phi(u_k - i*alpha)
                      * exp(i*u_k*(x_target - a))

    where ``a = x[0]`` is the grid origin (the ``e^{i u_k a}`` phase that
    would otherwise appear from ``h_hat_cont`` and the one from
    ``e^{i u_k x_target}`` only cancel completely when ``x_target`` sits on
    the grid, i.e. inside :func:`_fft_step`). At ``x_target = 0`` this is
    ``exp(-i*u_k*a)``; evaluating it directly avoids requiring ``0`` to be a
    grid node and avoids any interpolation error.
    """
    damped = v * np.exp(-alpha * x)
    fft_vals = np.fft.fft(damped)
    cf_vals = np.asarray(phi_step(u - 1j * alpha), dtype=np.complex128)
    phase = np.exp(-1j * u * x[0])
    return float(disc * np.real(np.mean(fft_vals * cf_vals * phase)))


def conv_lord_price_at_strikes(
    phi: CharFunc,
    fwd: ForwardSpec,
    grid: ConvLordGrid,
    strikes,
    *,
    cp: int = 1,
) -> np.ndarray:
    """European calls or puts by the true CONV method, single step over ``T``.

    Parameters
    ----------
    phi
        Characteristic function of ``X_T = log(S_T / F_0)`` (any registry
        model; no i.i.d.-increment assumption is needed for a single step).
    fwd
        Market inputs.
    grid
        :class:`ConvLordGrid`; sized from cumulants by
        :func:`conv_lord_auto_grid` when unspecified in the pipeline.
    strikes
        Strike array.
    cp
        ``+1`` for calls, ``-1`` for puts.
    """
    if cp not in (1, -1):
        raise ValueError(f"conv_lord_price_at_strikes: cp must be +1 or -1, got {cp}")

    K = np.ascontiguousarray(np.asarray(strikes, dtype=np.float64))
    if K.size == 0:
        raise ValueError("strikes must be non-empty")
    if np.any(K <= 0.0) or not np.all(np.isfinite(K)):
        raise ValueError("strikes must be finite and > 0")

    x = grid.x()
    u = grid.u()
    alpha = cp * grid.alpha
    disc = fwd.disc

    prices = np.empty(K.size, dtype=np.float64)
    for i, k in enumerate(K):
        payoff = _payoff(x, fwd.F0, float(k), cp)
        prices[i] = _fft_step_at_zero(payoff, x, u, alpha, phi, disc)
    return np.maximum(prices, 0.0)


def conv_lord_price(
    model: str,
    fwd: ForwardSpec,
    params,
    product: BermudanOption,
    *,
    grid: ConvLordGrid | None = None,
) -> float:
    """Bermudan call/put by the true CONV method (Lord et al. 2008 section 4).

    Backward induction on a uniform value grid: at each exercise date the
    continuation value is the discounted FFT convolution of the next step's
    value grid with the transition density of the increment, and the new
    value is the pointwise max against the exercise payoff. The final
    (t=0 -> first exercise date) step is evaluated directly at ``x = 0``.

    Parameters
    ----------
    model :
        One of the 1-D Levy models in
        :data:`foureng.pricers.cos_bermudan._SUPPORTED_MODELS` (increments
        must be i.i.d. for the per-step transition CF to be reused across
        exercise dates).
    fwd, params :
        Market inputs and model parameter dataclass.
    product :
        Bermudan spec (strike, maturity, cp, exercise_times).
    grid :
        Optional pre-built :class:`ConvLordGrid`; sized from cumulants at
        maturity ``T`` when omitted.
    """
    if model not in MODEL_REGISTRY:
        raise ValueError(f"conv_lord_price: unknown model {model!r}")
    if model not in _SUPPORTED_MODELS:
        raise NotImplementedError(
            f"conv_lord_price: model {model!r} is not supported for 1-D CONV Bermudan. "
            "For heston, bates and regime_switching use method='cos_ctmc' "
            "(foureng.pricers.cos_ctmc)."
        )

    cp = product.cp
    T = float(product.maturity)
    K = float(product.strike)
    ex = np.sort(np.asarray(product.exercise_times, dtype=float))
    if not np.isclose(ex[-1], T, rtol=1e-8):
        ex = np.sort(np.append(ex, T))

    entry = MODEL_REGISTRY[model]
    if grid is None:
        fwd_T = ForwardSpec(S0=fwd.S0, r=fwd.r, q=fwd.q, T=T)
        grid = conv_lord_auto_grid(entry.cumulants(fwd_T, params))

    x = grid.x()
    u = grid.u()
    alpha = cp * grid.alpha
    cf_dt = _model_cf_dt(entry, params, fwd.S0, fwd.r, fwd.q)

    def fwd_t(t: float) -> float:
        return fwd.S0 * np.exp((fwd.r - fwd.q) * t)

    t_last = float(ex[-1])
    V = _payoff(x, fwd_t(t_last), K, cp)

    for m in range(len(ex) - 2, -1, -1):
        t_curr = float(ex[m])
        dt = float(ex[m + 1]) - t_curr
        if dt < 1e-12:
            continue
        disc = float(np.exp(-fwd.r * dt))
        cont = _fft_step(V, x, u, alpha, functools.partial(_call_cf_dt, cf_dt, dt=dt), disc)
        exercise = _payoff(x, fwd_t(t_curr), K, cp)
        V = np.maximum(cont, exercise)

    t_first = float(ex[0])
    disc0 = float(np.exp(-fwd.r * t_first))
    price = _fft_step_at_zero(V, x, u, alpha, lambda w: cf_dt(w, t_first), disc0)
    return max(price, 0.0)
