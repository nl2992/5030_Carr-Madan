"""Exact cliquet pricing for Levy models via per-period CF collars.

For a Levy log-return process the period returns
``R_k = S_{t_k} / S_{t_{k-1}} - 1`` are independent, and the locally
collared return decomposes into a static call spread:

    clip(R, lf, lc) = lf + (R - lf)^+ - (R - lc)^+,

so each period expectation is two undiscounted European calls on a
unit-spot asset over that period. Without a *global* collar the payoff is
separable:

    additive:        V = D(T) * cp * sum_k  E[clip(R_k, lf, lc)]
    multiplicative:  V = D(T) * ( prod_k (1 + E[clip(R_k, lf, lc)]) - 1 )

(the product form uses independence of the periods). Both are exact for
every Levy model in the registry -- the same decomposition used by the
cliquet/EIA pricers in the PROJ literature (Kirkby & Deng 2016). A global
floor or cap couples the periods and needs a genuinely path-dependent
method; those cases are rejected here and belong to `cliquet_mc`.

Strikes ``1 + lf <= 0`` (e.g. no floor) are handled analytically:
``E[(R - a)^+] = E[R] - a`` because ``R > -1`` almost surely.

References
----------
Kirkby, J.L. & Deng, S. (2016). Static hedging and pricing of exotic
options with discrete averaging (cliquet/EIA decompositions in the PROJ
framework). *SSRN*.

Wilmott, P. (2002). Cliquet options and volatility models. *Wilmott
Magazine*, 6, 78-83.

Heston and Bates period returns are not independent (variance carries
across periods), but each period's *marginal* forward CF is still known in
closed form (:func:`foureng.models.forward_cf.forward_log_return_cf`,
Kruse & Nogel 2005), since the CIR variance at the start of any period has
a known marginal law regardless of the path taken to get there. The
additive decomposition above only ever needs those per-period marginals --
it is linear in the collared returns, so no joint law across periods is
required -- and is therefore exact under Heston/Bates too. The
*multiplicative* form is different: it needs ``E[prod_k (1 + clip(R_k))]``,
and that factorizes into ``prod_k E[1 + clip(R_k)]`` only under
independence, which fails once variance is stochastic. Multiplicative
cliquets under Heston/Bates are rejected here as unsupported (not merely
inexact) rather than silently priced wrong.

Kruse, S. & Nogel, U. (2005). On the pricing of forward starting options in
Heston's model on stochastic volatility. *Finance and Stochastics*, 9(2),
233-250.
"""

from __future__ import annotations

import numpy as np

from ..models.base import ForwardSpec
from ..models.forward_cf import SV_FORWARD_MODELS, forward_log_return_cf
from ..models.registry import MODEL_REGISTRY
from ..products.cliquet import CliquetOption
from ..utils.cumulants import cumulants_from_cf
from .cos import cos_auto_grid, cos_prices

#: Models with independent stationary increments, for which the per-period
#: collar decomposition is exact.
LEVY_CLIQUET_MODELS = frozenset(
    {"bsm", "kou", "merton_jd", "vg", "nig", "cgmy", "meixner", "bilateral_gamma"}
)

#: Stochastic-volatility models supported for *additive* cliquets via the
#: per-period forward CF (Kruse & Nogel). Multiplicative cliquets are not
#: separable under SV and are rejected -- see module docstring.
SV_CLIQUET_MODELS = SV_FORWARD_MODELS


def _undiscounted_call(
    model: str, fwd: ForwardSpec, params, t_start: float, dt: float, K: float, N: int, L: float
) -> float:
    """E[(S_dt - K)^+] for a unit-spot asset over one period ``[t_start, t_start+dt]``."""
    fwd_dt = ForwardSpec(S0=1.0, r=fwd.r, q=fwd.q, T=dt)
    if K <= 0.0:
        return float(fwd_dt.F0 - K)
    if model in SV_CLIQUET_MODELS:
        phi = lambda u: forward_log_return_cf(model, u, t_start, dt, params)  # noqa: E731
        c1, c2, _, c4 = cumulants_from_cf(phi, order=4)
        cumulants = (c1, c2, c4)
    else:
        entry = MODEL_REGISTRY[model]
        phi = lambda u: entry.cf(u, fwd_dt, params)  # noqa: E731
        cumulants = entry.cumulants(fwd_dt, params)
    grid = cos_auto_grid(cumulants, N=N, L=L)
    call = float(cos_prices(phi, fwd_dt, np.array([K]), grid).call_prices[0])
    return call / fwd_dt.disc


def levy_cliquet_price(
    model: str,
    fwd: ForwardSpec,
    params,
    product: CliquetOption,
    *,
    N: int = 1 << 11,
    L: float = 12.0,
) -> float:
    """Exact locally collared cliquet price under a Levy model.

    Supports additive and multiplicative payoffs with per-period floor/cap.
    Global floors/caps couple the periods and are rejected -- use
    ``method='cliquet_mc'`` for those contracts.
    """
    is_sv = model in SV_CLIQUET_MODELS
    if not is_sv and model not in LEVY_CLIQUET_MODELS:
        raise ValueError(
            f"levy_cliquet_price: model {model!r} is not supported; choose from "
            f"{sorted(LEVY_CLIQUET_MODELS | SV_CLIQUET_MODELS)}"
        )
    if np.isfinite(product.global_floor) or np.isfinite(product.global_cap):
        raise NotImplementedError(
            "levy_cliquet_price: global floors/caps couple the periods and are "
            "not separable; use method='cliquet_mc' for globally collared cliquets."
        )
    if is_sv and product.payoff_type == "multiplicative":
        raise NotImplementedError(
            f"levy_cliquet_price: multiplicative cliquets need independent period "
            f"returns to factorize E[prod_k (1+R_k)] = prod_k E[1+R_k], which fails "
            f"under stochastic volatility (model={model!r}); use payoff_type="
            f"'additive', or price this contract with method='cliquet_mc'."
        )

    lf, lc = float(product.local_floor), float(product.local_cap)
    t = np.asarray(product.reset_times, dtype=np.float64)
    t_starts = np.concatenate(([0.0], t))[:-1]
    dts = np.diff(np.concatenate(([0.0], t)))

    # E[clip(R, lf, lc)] per period. For Levy models only the period length
    # matters, so periods of equal length share one COS call spread; under SV
    # the period's start time also matters (CIR variance grows more spread
    # out over time), so the cache key includes it there.
    cache: dict[tuple[float, float], float] = {}
    expectations = []
    for t_start, dt in zip(t_starts, dts):
        key = (round(float(t_start), 14) if is_sv else 0.0, round(float(dt), 14))
        if key not in cache:
            fwd_dt = ForwardSpec(S0=1.0, r=fwd.r, q=fwd.q, T=float(dt))
            e_r = float(fwd_dt.F0 - 1.0)  # E[R] = e^{(r-q)dt} - 1
            if not np.isfinite(lf):
                # E[min(R, lc)] = E[R] - E[(R - lc)^+]
                val = e_r
                if np.isfinite(lc):
                    val -= _undiscounted_call(
                        model, fwd, params, float(t_start), float(dt), 1.0 + lc, N, L
                    )
            else:
                val = lf + _undiscounted_call(
                    model, fwd, params, float(t_start), float(dt), 1.0 + lf, N, L
                )
                if np.isfinite(lc):
                    val -= _undiscounted_call(
                        model, fwd, params, float(t_start), float(dt), 1.0 + lc, N, L
                    )
            cache[key] = val
        expectations.append(cache[key])

    disc = float(np.exp(-fwd.r * product.maturity))
    if product.payoff_type == "additive":
        return disc * product.cp * float(np.sum(expectations))
    # multiplicative: independence factorizes the product of gross returns
    # (Levy only -- SV is rejected above).
    return disc * float(np.prod([1.0 + e for e in expectations]) - 1.0)


__all__ = ["LEVY_CLIQUET_MODELS", "SV_CLIQUET_MODELS", "levy_cliquet_price"]
