"""Saddlepoint approximations for far-wing option prices and tail probabilities.

With ``K(s) = log E[exp(s X)]`` the cumulant generating function of the log
return ``X = log(S_T / F_0)`` (``K(s) = log phi(-i s)``), each quantity below
is a Laplace inversion along a vertical line ``Re z = c``:

    q(x) = (1 / 2 pi i) * int exp(G(z)) dz

* out-of-the-money call, ``c > 0``:  ``G(z) = K(z + 1) - log(z (z + 1)) - z k``
* out-of-the-money put, ``c < -1``: the same ``G``, since
  ``int e^{zk} (e^k - e^X)^+ dk = e^{(z+1) X} / (z (z + 1))`` there too
* upper tail ``P(X > x)``, ``c > 0``: ``G(z) = K(z) - log z - z x``
* lower tail ``P(X < x)``, ``c < 0``: ``G(z) = K(z) - log(-z) - z x``

where ``k = log(K / F_0)`` and prices are in units of ``F_0`` before
discounting. ``G`` is convex on each real interval, so it has one real
saddlepoint ``s`` with ``G'(s) = 0``. Steepest descent through ``s`` gives

    q(x) ~ exp(G(s)) / sqrt(2 pi G''(s)) * (1 + G4 / (8 G2^2) - 5 G3^2 / (24 G2^3)),

with ``Gn`` the n-th derivative at ``s`` (the bracket is the second-order
correction, on by default). This is the Carr and Madan (2009) approach: the
saddlepoint is applied to the price itself, not to the two exercise
probabilities as in Rogers and Zane (1999), so a far-wing price does not come
from the difference of two nearly equal terms. Its relative error falls as the
strike moves into the wing, which is where Fourier engines lose relative
accuracy to cancellation.

Derivatives of ``K`` come from the Cauchy integral on a small circle around
``s`` whose radius stays inside the moment strip, so only the CF is needed.

References: Carr, P. & Madan, D. (2009), *Saddlepoint methods for option
pricing.* Journal of Computational Finance, 13(1), 49-61. Rogers, L.C.G. &
Zane, O. (1999), *Saddle-point approximations to option prices.* Annals of
Applied Probability, 9(2), 493-503.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from ..models.base import CharFunc, ForwardSpec
from ..models.registry import MODEL_REGISTRY

__all__ = [
    "cf_saddlepoint_price_at_strikes",
    "cf_saddlepoint_tail_probability",
    "saddlepoint_price_at_strikes",
    "saddlepoint_tail_probability",
]

_M = 32  # points on the Cauchy circle
_S_CAP = 200.0  # moment-strip search stops here (treated as unbounded)


class _CGF:
    """``K(s) = log phi(-i s)`` with its moment strip and derivatives."""

    def __init__(self, phi: CharFunc):
        self.phi = phi
        self.lo = self._edge(-1.0)
        self.hi = self._edge(1.0)

    def _K_real(self, s: np.ndarray) -> np.ndarray:
        """``K`` on real points; ``nan`` where ``phi(-i s)`` is not finite and positive."""
        with np.errstate(all="ignore"):
            v = np.asarray(self.phi(-1j * s.astype(np.complex128)), dtype=np.complex128)
            ok = np.isfinite(v) & (v.real > 0.0) & (np.abs(v.imag) <= 1e-8 * np.abs(v.real))
            return np.where(ok, np.log(np.where(ok, v.real, 1.0)), np.nan)

    def _first_bad(self, s: np.ndarray, s0: float, K0: float) -> int:
        """Index of the first point of ``s`` (marching away from ``s0``) outside the strip.

        Moving out from ``[0, 1]`` a CGF is finite and convex, and since
        ``K(0) = K(1) = 0`` it rises with every step. A point where ``K`` is
        not finite, falls, or bends the wrong way is past the edge. This also
        catches analytic continuations past a pole (Kou's ``s = eta1``),
        which are finite and positive but come back from ``-inf``.
        Returns ``len(s)`` when every point is inside.
        """
        K = np.concatenate(([K0], self._K_real(s)))
        pos = np.abs(np.concatenate(([s0], s)) - s0)
        slope = np.diff(K) / np.diff(pos)
        tol = 1e-9 * (1.0 + np.abs(slope))
        bad = ~np.isfinite(K[1:]) | ~(slope >= -tol)
        bad[1:] |= ~(np.diff(slope) >= -tol[1:])
        idx = np.flatnonzero(bad)
        return int(idx[0]) if idx.size else len(s)

    def _edge(self, sign: float) -> float:
        """Edge of the moment strip on one side (``+-inf`` past ``_S_CAP``).

        Next to a pole ``phi(-i s)`` overflows before the pole itself, so the
        edge returned can sit slightly inside it (about 1e-3 for Kou).
        """
        start = 1.0 if sign > 0 else 0.0
        steps = _S_CAP * np.linspace(0.0, 1.0, 4097)[1:] ** 2
        grid = start + sign * steps
        i = self._first_bad(grid, start, 0.0)
        if i == len(grid):
            return sign * math.inf
        # Refine between the last good point and the first bad one.
        good = start if i == 0 else float(grid[i - 1])
        bad = float(grid[i])
        for _ in range(8):
            K0 = 0.0 if good == start else float(self._K_real(np.array([good]))[0])
            fine = np.linspace(good, bad, 65)[1:]
            j = self._first_bad(fine, good, K0)
            if j == len(fine):
                good = float(fine[-1])
                break
            good, bad = (good if j == 0 else float(fine[j - 1])), float(fine[j])
            if abs(bad - good) <= 1e-12 * max(1.0, abs(good)):
                break
        return good

    def derivs(self, s: float, n: int) -> np.ndarray:
        """``K(s), K'(s), ..., K^(n)(s)`` by the Cauchy integral on a circle around ``s``."""
        room = min(s - self.lo, self.hi - s)
        if not room > 0.0:
            raise ValueError(f"saddlepoint: s={s} is outside the moment strip")
        r = min(0.25, 0.5 * room)
        theta = 2.0 * np.pi * np.arange(_M) / _M
        z = s + r * np.exp(1j * theta)
        with np.errstate(all="ignore"):
            Kz = np.log(np.asarray(self.phi(-1j * z), dtype=np.complex128))
        coef = np.fft.fft(Kz) / _M
        ns = np.arange(n + 1)
        return np.real(coef[: n + 1]) / r**ns * np.array([math.factorial(int(m)) for m in ns])


def _approx(
    cgf: _CGF,
    shift: float,
    poles: tuple[float, ...],
    x: float,
    lo: float,
    hi: float,
    correction: bool,
) -> float:
    """Saddlepoint value of ``(1/2 pi i) int exp(G)`` with
    ``G(z) = K(z + shift) - sum_j log|z - p_j| - z x`` on ``(lo, hi)``.

    Every interval used lies on one side of all the poles, so the product of
    the ``z - p_j`` is positive there and ``log|.|`` is the right branch."""

    def log_terms(s: float, n: int) -> np.ndarray:
        out = np.zeros(n + 1)
        for p in poles:
            d = s - p
            out[0] += math.log(abs(d))
            for m in range(1, n + 1):
                out[m] += (-1.0) ** (m - 1) * math.factorial(m - 1) / d**m
        return out

    def G(s: float, n: int) -> np.ndarray:
        g = cgf.derivs(s + shift, n) - log_terms(s, n)
        g[0] -= s * x
        if n >= 1:
            g[1] -= x
        return g

    def dG(s: float) -> float:
        return float(G(s, 1)[1])

    # G' runs from -inf (next to a pole, or as K blows up at the strip edge)
    # to +inf, so step in from each end until the sign changes.
    a = lo + 1e-9 * max(1.0, abs(lo)) if math.isfinite(lo) else hi - 1.0
    b = hi - 1e-9 * max(1.0, abs(hi)) if math.isfinite(hi) else lo + 1.0
    for _ in range(80):
        if dG(a) < 0.0:
            break
        a = lo + 0.5 * (a - lo) if math.isfinite(lo) else hi - 2.0 * (hi - a)
    for _ in range(80):
        if dG(b) > 0.0:
            break
        b = hi - 0.5 * (hi - b) if math.isfinite(hi) else lo + 2.0 * (b - lo)
    if not (dG(a) < 0.0 < dG(b)):
        raise ValueError(
            f"saddlepoint: no saddlepoint in ({lo}, {hi}) for x={x}; "
            "the point is outside the range the moment strip can reach"
        )
    s_hat = brentq(dG, a, b, xtol=1e-14, rtol=1e-13)
    g = G(s_hat, 4)
    g2 = g[2]
    value = math.exp(g[0]) / math.sqrt(2.0 * math.pi * g2)
    if correction:
        value *= 1.0 + g[4] / (8.0 * g2**2) - 5.0 * g[3] ** 2 / (24.0 * g2**3)
    return value


def cf_saddlepoint_price_at_strikes(
    phi: CharFunc, fwd: ForwardSpec, strikes, *, cp: int = 1, correction: bool = True
) -> np.ndarray:
    """European calls (``cp=1``) or puts (``cp=-1``) by the saddlepoint approximation.

    Relative error, measured against the contour engine at ``T = 0.5``: under
    1e-4 for BSM and about 1e-3 for VG, NIG and Heston in the far wings
    (prices down to 1e-18), and 1e-3 to a few 1e-2 near the money, where a
    Fourier engine is the better tool. Models whose MGF has a pole, such as
    Kou's exponential jumps, converge more slowly (about 5% at ``K = 4 F``).
    """
    if cp not in (1, -1):
        raise ValueError(f"cp must be +1 or -1, got {cp}")
    K = np.asarray(strikes, dtype=np.float64)
    if K.size == 0 or np.any(K <= 0.0) or not np.all(np.isfinite(K)):
        raise ValueError("strikes must be non-empty, finite and > 0")
    cgf = _CGF(phi)
    # z + 1 must stay in the strip: z in (lo - 1, hi - 1).
    lo, hi = (0.0, cgf.hi - 1.0) if cp == 1 else (cgf.lo - 1.0, -1.0)
    if not hi > lo:
        raise ValueError("saddlepoint: the moment strip is too narrow for this side")
    out = np.empty(K.size)
    for i, k_abs in enumerate(K.ravel()):
        k = math.log(k_abs / fwd.F0)
        out[i] = _approx(cgf, 1.0, (0.0, -1.0), k, lo, hi, correction)
    return (fwd.disc * fwd.F0 * out).reshape(K.shape)


def cf_saddlepoint_tail_probability(
    phi: CharFunc, x, *, upper: bool = True, correction: bool = True
) -> np.ndarray:
    """``P(X > x)`` (``upper=True``) or ``P(X < x)`` by the saddlepoint approximation.

    Most accurate in the tail on the requested side.
    """
    xs = np.asarray(x, dtype=np.float64)
    cgf = _CGF(phi)
    lo, hi = (0.0, cgf.hi) if upper else (cgf.lo, 0.0)
    out = np.empty(xs.size)
    for i, xi in enumerate(xs.ravel()):
        out[i] = _approx(cgf, 0.0, (0.0,), float(xi), lo, hi, correction)
    return out.reshape(xs.shape)


def _model_phi(model: str, fwd: ForwardSpec, params) -> CharFunc:
    if model not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {model!r}")
    entry = MODEL_REGISTRY[model]
    return lambda u: entry.cf(u, fwd, params)


def saddlepoint_price_at_strikes(
    model: str, strikes, fwd: ForwardSpec, params, *, cp: int = 1, correction: bool = True
) -> np.ndarray:
    """Far-wing European prices for a registry model by the saddlepoint approximation."""
    return cf_saddlepoint_price_at_strikes(
        _model_phi(model, fwd, params), fwd, strikes, cp=cp, correction=correction
    )


def saddlepoint_tail_probability(
    model: str, x, fwd: ForwardSpec, params, *, upper: bool = True, correction: bool = True
) -> np.ndarray:
    """Tail probability of ``log(S_T / F_0)`` for a registry model by the saddlepoint approximation."""
    return cf_saddlepoint_tail_probability(
        _model_phi(model, fwd, params), x, upper=upper, correction=correction
    )
