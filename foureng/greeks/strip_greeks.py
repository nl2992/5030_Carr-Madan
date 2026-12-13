"""Greeks for a strike strip of any registry model: delta, gamma and parameter sensitivities.

:func:`greeks_strip` is the Greeks counterpart of ``price_strip``. It works
on one COS grid sized from the model's cumulants:

* delta and gamma come from the analytic spot derivatives of the COS payoff
  coefficients (:func:`foureng.greeks.cos_greeks.cos_price_and_greeks`);
* the sensitivity to each model parameter ``theta_j`` is the same COS sum
  with ``phi`` replaced by ``d phi / d theta_j`` from
  :func:`foureng.models.cf_gradients.cf_and_gradient`: analytic for
  ``bsm, merton_jd, kou, vg, nig, cgmy, heston, bates`` and central
  differences of the CF at fixed frequencies for the rest.

Both sums use the put payoff coefficients and put-call parity, as
``cos_prices`` does, so long maturities do not suffer the ``e^b``
cancellation. The parity term ``D (F_0 - K)`` does not depend on the model
parameters, so calls and puts share their parameter sensitivities.

Sensitivities are derivatives of the COS price on a fixed grid, which is the
true derivative up to the grid's truncation error; the grid does not follow
the parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..models.base import ForwardSpec
from ..models.cf_gradients import ANALYTIC_GRADIENT_MODELS, cf_and_gradient, param_names
from ..models.registry import MODEL_REGISTRY
from ..pricers.cos import cos_auto_grid
from ..utils.grids import COSGrid
from .cos_greeks import _chi_psi_put, cos_price_and_greeks

__all__ = ["StripGreeks", "greeks_strip"]


@dataclass(frozen=True)
class StripGreeks:
    """Prices and Greeks for a strike strip.

    ``delta`` and ``gamma`` are with respect to the spot ``S0``.
    ``sensitivities[name]`` is ``d price / d name`` for each float field of the
    model's parameter dataclass (``sensitivities["sigma"]`` is vega under BSM,
    ``sensitivities["v0"]`` the initial-variance sensitivity under Heston).
    ``analytic`` says whether those came from the analytic CF gradient.
    """

    strikes: np.ndarray
    cp: int
    price: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    sensitivities: dict[str, np.ndarray]
    analytic: bool


def greeks_strip(
    model: str,
    strikes,
    fwd: ForwardSpec,
    params,
    *,
    cp: int = 1,
    grid: COSGrid | None = None,
    N: int = 1024,
    L: float = 12.0,
) -> StripGreeks:
    """Price, delta, gamma and every parameter sensitivity for a European strip.

    Parameters
    ----------
    model, strikes, fwd, params
        As for ``price_strip``.
    cp
        ``+1`` calls, ``-1`` puts.
    grid
        COS grid; built from the cumulants with ``N`` terms and half-width
        ``L`` when omitted. ``N = 1024`` holds delta and gamma to about 1e-9
        for models whose CF decays exponentially; VG, whose CF decays only
        algebraically, needs a larger ``N`` for a sharp gamma at short
        maturities.
    """
    if model not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {model!r}")
    if cp not in (1, -1):
        raise ValueError(f"cp must be +1 or -1, got {cp}")
    K = np.atleast_1d(np.asarray(strikes, dtype=np.float64))
    if K.size == 0 or np.any(K <= 0.0) or not np.all(np.isfinite(K)):
        raise ValueError("strikes must be non-empty, finite and > 0")

    entry = MODEL_REGISTRY[model]
    if grid is None:
        grid = cos_auto_grid(entry.cumulants(fwd, params), N=N, L=L)

    def phi(u):
        return entry.cf(u, fwd, params)

    base = cos_price_and_greeks(phi, fwd, K, grid)
    price, delta = base.call_prices, base.delta
    if cp == -1:
        price = price - fwd.disc * (fwd.F0 - K)
        delta = delta - np.exp(-fwd.q * fwd.T)

    a, b = grid.a, grid.b
    _, _, V_put, omega, *_ = _chi_psi_put(a, b, grid.N, K, fwd.F0)
    _, dphi = cf_and_gradient(model, omega, fwd, params)
    A = np.real(dphi * np.exp(-1j * omega * a)[None, :])  # (n_params, N)
    A[:, 0] *= 0.5
    dprice = fwd.disc * (A @ V_put)  # (n_params, nK)
    sens = {name: dprice[j] for j, name in enumerate(param_names(model))}

    return StripGreeks(
        strikes=K,
        cp=cp,
        price=np.asarray(price, dtype=np.float64),
        delta=np.asarray(delta, dtype=np.float64),
        gamma=np.asarray(base.gamma, dtype=np.float64),
        sensitivities=sens,
        analytic=model in ANALYTIC_GRADIENT_MODELS,
    )
