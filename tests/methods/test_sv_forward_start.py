"""Heston/Bates forward-start and cliquet pricing via the forward CF.

Independent references:
- the forward CF must equal the registry CF exactly when start_time = 0
  (variance at t1 = 0 is v0 deterministically);
- it must be martingale-normalised, phi(-i) = 1;
- as start_time -> 0 the forward-start price must equal a vanilla European
  struck at alpha*S0;
- Heston forward-start and additive-cliquet prices must sit inside a
  bias-free "conditional" Monte Carlo band: variance is sampled exactly
  (noncentral chi-square transitions, no discretisation error), and each
  leg's log-return is priced analytically conditional on the sampled
  variance path (Broadie & Kaya 2006's exact scheme, as already used by
  foureng.mc.heston_conditional_mc for terminal Europeans) -- so the only
  Monte Carlo error left is the finite-path-count average and the
  trapezoidal quadrature of the integrated variance, both tiny at these
  settings;
- Bates with zero jump intensity must equal Heston to 1e-12;
- a multiplicative cliquet under Heston must raise NotImplementedError,
  since the independence the product decomposition needs fails once
  volatility is stochastic.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from foureng.models.base import ForwardSpec
from foureng.models.bates import BatesParams, bates_cf
from foureng.models.forward_cf import forward_log_return_cf
from foureng.models.heston import HestonParams, heston_cf
from foureng.models.registry import MODEL_REGISTRY
from foureng.pipeline import price
from foureng.pricers.cliquet import levy_cliquet_price
from foureng.pricers.cos import cos_auto_grid, cos_prices
from foureng.pricers.forward_start import levy_forward_start_price
from foureng.products.cliquet import CliquetOption
from foureng.products.forward_start import ForwardStartOption

pytestmark = [pytest.mark.derived_reference]

_FWD = ForwardSpec(S0=100.0, r=0.03, q=0.01, T=1.0)
_HP = HestonParams(kappa=2.0, theta=0.04, nu=0.35, rho=-0.6, v0=0.05)
_BP = BatesParams(
    kappa=2.0, theta=0.04, nu=0.35, rho=-0.6, v0=0.05, lam_j=0.3, mu_j=-0.1, sigma_j=0.15
)


# ---------------------------------------------------------------------------
# Exact-variance conditional Monte Carlo (Broadie-Kaya conditional law),
# independent of the closed-form pricers under test.
# ---------------------------------------------------------------------------


def _sim_cir_leg(v_start, kappa, theta, nu, dt_total, n_steps, rng):
    """Advance a CIR variance array over horizon dt_total by exact
    noncentral-chi-square transitions; returns (v_end, trapezoidal int v dt).
    Zero discretisation bias in the variance itself (only the trapezoidal
    quadrature of the running integral is approximate).
    """
    h = dt_total / n_steps
    df = 4.0 * kappa * theta / (nu * nu)
    v = np.array(v_start, dtype=float)
    integral = v * (h / 2.0)
    c = nu * nu * (1.0 - np.exp(-kappa * h)) / (4.0 * kappa)
    exp_kh = np.exp(-kappa * h)
    for s in range(1, n_steps + 1):
        lam = v * exp_kh / c
        v = c * rng.noncentral_chisquare(df, lam)
        v = np.maximum(v, 0.0)
        integral += v * (h / 2.0 if s == n_steps else h)
    return v, integral


def _cond_log_return(v_start, v_end, integral, kappa, theta, nu, rho, r, q, dt_total):
    """(mu, sigma) such that log(S_end/S_start) | variance path ~ N(mu, sigma^2)
    (Broadie & Kaya 2006's exact conditional law).
    """
    adj = (rho / nu) * (v_end - v_start + kappa * (integral - theta * dt_total))
    mu = (r - q) * dt_total + adj - 0.5 * integral
    sigma = np.sqrt(np.maximum((1.0 - rho * rho) * integral, 1e-16))
    return mu, sigma


def _heston_forward_start_conditional_mc(hp, fwd, alpha, t1, tau, n_paths, n_steps, seed):
    """Bias-free reference for the Heston forward-start price.

    log(S_T/S_t1) | variance path is Gaussian and independent of S_t1 given
    the variance path, so E[(S_T-alpha S_t1)^+ | path] = S_t1_bar * BS-factor
    with S_t1_bar = E[S_t1 | leg-1 variance path] (itself analytic).
    """
    rng = np.random.default_rng(seed)
    v_t1, v1_int = _sim_cir_leg(
        np.full(n_paths, hp.v0), hp.kappa, hp.theta, hp.nu, t1, n_steps, rng
    )
    v_T, v2_int = _sim_cir_leg(v_t1, hp.kappa, hp.theta, hp.nu, tau, n_steps, rng)

    mu1, sigma1 = _cond_log_return(
        hp.v0, v_t1, v1_int, hp.kappa, hp.theta, hp.nu, hp.rho, fwd.r, fwd.q, t1
    )
    mu2, sigma2 = _cond_log_return(
        v_t1, v_T, v2_int, hp.kappa, hp.theta, hp.nu, hp.rho, fwd.r, fwd.q, tau
    )
    s_t1_bar = fwd.S0 * np.exp(mu1 + 0.5 * sigma1**2)
    d1 = (-np.log(alpha) + mu2 + sigma2**2) / sigma2
    d2 = d1 - sigma2
    bs_factor = np.exp(mu2 + 0.5 * sigma2**2) * norm.cdf(d1) - alpha * norm.cdf(d2)

    per_path = s_t1_bar * bs_factor
    disc = np.exp(-fwd.r * (t1 + tau))
    mc_price = disc * float(np.mean(per_path))
    se = disc * float(np.std(per_path)) / np.sqrt(n_paths)
    return mc_price, se


def _clip_expectation(mu, sigma, lf, lc):
    def call(strike):
        d1 = (-np.log(strike) + mu + sigma**2) / sigma
        d2 = d1 - sigma
        return np.exp(mu + 0.5 * sigma**2) * norm.cdf(d1) - strike * norm.cdf(d2)

    if not np.isfinite(lf):
        val = np.exp(mu + 0.5 * sigma**2) - 1.0
        if np.isfinite(lc):
            val = val - call(1.0 + lc)
    else:
        val = lf + call(1.0 + lf)
        if np.isfinite(lc):
            val = val - call(1.0 + lc)
    return val


def _heston_additive_cliquet_conditional_mc(hp, fwd, product, n_paths, n_steps_per_period, seed):
    """Bias-free reference for a Heston additive locally-collared cliquet."""
    rng = np.random.default_rng(seed)
    t_starts = np.concatenate(([0.0], product.reset_times))[:-1]
    dts = np.diff(np.concatenate(([0.0], product.reset_times)))

    v_cur = np.full(n_paths, hp.v0)
    running_sum = np.zeros(n_paths)
    for _t_start, dt in zip(t_starts, dts):
        v_next, integral = _sim_cir_leg(
            v_cur, hp.kappa, hp.theta, hp.nu, float(dt), n_steps_per_period, rng
        )
        mu, sigma = _cond_log_return(
            v_cur, v_next, integral, hp.kappa, hp.theta, hp.nu, hp.rho, fwd.r, fwd.q, float(dt)
        )
        running_sum += _clip_expectation(mu, sigma, product.local_floor, product.local_cap)
        v_cur = v_next

    disc = np.exp(-fwd.r * product.maturity)
    mc_price = disc * product.cp * float(np.mean(running_sum))
    se = disc * float(np.std(running_sum)) / np.sqrt(n_paths)
    return mc_price, se


# ---------------------------------------------------------------------------
# Forward CF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model, params, registry_cf", [("heston", _HP, heston_cf), ("bates", _BP, bates_cf)]
)
@pytest.mark.parametrize("weighted", [False, True])
def test_forward_cf_matches_registry_at_t1_zero(model, params, registry_cf, weighted):
    tau = 0.75
    u = np.array([-2.3, -1.0, -0.3, 0.3, 0.7, 1.5, 3.1])
    phi_fwd = forward_log_return_cf(model, u, 0.0, tau, params, weighted=weighted)
    fwd_tau = ForwardSpec(S0=1.0, r=_FWD.r, q=_FWD.q, T=tau)
    phi_reg = registry_cf(u, fwd_tau, params)
    assert np.max(np.abs(phi_fwd - phi_reg)) < 1e-13


@pytest.mark.parametrize("model, params", [("heston", _HP), ("bates", _BP)])
@pytest.mark.parametrize("weighted", [False, True])
def test_forward_cf_is_martingale_normalised(model, params, weighted):
    phi = forward_log_return_cf(model, np.array([-1j]), 0.6, 0.4, params, weighted=weighted)
    assert abs(complex(phi[0]) - 1.0) < 1e-10


# ---------------------------------------------------------------------------
# Forward-start price
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model, params", [("heston", _HP), ("bates", _BP)])
def test_forward_start_t1_to_zero_matches_vanilla(model, params):
    alpha = 1.1
    fs = ForwardStartOption(start_time=1e-9, maturity=1.0, cp=1, alpha=alpha)
    fwd_price = price(fs, model, "forward_start_cf", _FWD, params)

    entry = MODEL_REGISTRY[model]
    phi = lambda u: entry.cf(u, _FWD, params)  # noqa: E731
    grid = cos_auto_grid(entry.cumulants(_FWD, params), N=1 << 11, L=12.0)
    call = float(cos_prices(phi, _FWD, np.array([alpha * _FWD.S0]), grid).call_prices[0])
    assert fwd_price == pytest.approx(call, rel=2e-5)


def test_bates_zero_intensity_matches_heston():
    bp0 = BatesParams(
        kappa=2.0, theta=0.04, nu=0.35, rho=-0.6, v0=0.05, lam_j=0.0, mu_j=-0.1, sigma_j=0.15
    )
    p_bates = levy_forward_start_price(
        "bates", _FWD, bp0, alpha=1.0, start_time=0.5, maturity=1.0, cp=1
    )
    p_heston = levy_forward_start_price(
        "heston", _FWD, _HP, alpha=1.0, start_time=0.5, maturity=1.0, cp=1
    )
    assert p_bates == pytest.approx(p_heston, abs=1e-12)


def test_heston_forward_start_matches_conditional_mc():
    t1, tau, alpha = 0.5, 0.5, 1.0
    fs = ForwardStartOption(start_time=t1, maturity=t1 + tau, cp=1, alpha=alpha)
    analytic = price(fs, "heston", "forward_start_cf", _FWD, _HP)

    mc_price, se = _heston_forward_start_conditional_mc(
        _HP, _FWD, alpha, t1, tau, n_paths=60_000, n_steps=60, seed=7
    )
    assert abs(analytic - mc_price) < 4.0 * se


# ---------------------------------------------------------------------------
# Cliquet
# ---------------------------------------------------------------------------


def test_heston_additive_cliquet_matches_conditional_mc():
    product = CliquetOption(
        maturity=1.0,
        reset_times=np.array([0.25, 0.5, 0.75, 1.0]),
        local_floor=-0.03,
        local_cap=0.05,
        payoff_type="additive",
        cp=1,
    )
    analytic = levy_cliquet_price("heston", _FWD, _HP, product)
    mc_price, se = _heston_additive_cliquet_conditional_mc(
        _HP, _FWD, product, n_paths=60_000, n_steps_per_period=40, seed=11
    )
    assert abs(analytic - mc_price) < 4.0 * se


def test_bates_zero_intensity_cliquet_matches_heston():
    bp0 = BatesParams(
        kappa=2.0, theta=0.04, nu=0.35, rho=-0.6, v0=0.05, lam_j=0.0, mu_j=-0.1, sigma_j=0.15
    )
    product = CliquetOption(
        maturity=1.0,
        reset_times=np.array([0.25, 0.5, 0.75, 1.0]),
        local_floor=-0.03,
        local_cap=0.05,
        payoff_type="additive",
        cp=1,
    )
    p_bates = levy_cliquet_price("bates", _FWD, bp0, product)
    p_heston = levy_cliquet_price("heston", _FWD, _HP, product)
    assert p_bates == pytest.approx(p_heston, abs=1e-12)


def test_multiplicative_cliquet_under_heston_raises():
    product = CliquetOption(
        maturity=1.0,
        reset_times=np.array([0.25, 0.5, 0.75, 1.0]),
        local_floor=-0.03,
        local_cap=0.05,
        payoff_type="multiplicative",
        cp=1,
    )
    with pytest.raises(NotImplementedError):
        levy_cliquet_price("heston", _FWD, _HP, product)
    with pytest.raises(NotImplementedError):
        price(product, "heston", "cliquet_cf", _FWD, _HP)


def test_multiplicative_cliquet_under_bates_raises():
    product = CliquetOption(
        maturity=1.0,
        reset_times=np.array([0.25, 0.5, 0.75, 1.0]),
        payoff_type="multiplicative",
        cp=1,
    )
    with pytest.raises(NotImplementedError):
        levy_cliquet_price("bates", _FWD, _BP, product)


def test_share_measure_twist_is_continuous_through_zero_mean_reversion():
    """kappa_S = kappa - rho*nu can hit 0 for rho > 0; the CF must stay finite and continuous."""
    u = np.array([0.3, 1.0, 4.0])
    nu, rho = 0.5, 0.8
    vals = {}
    for kappa in (rho * nu - 1e-7, rho * nu, rho * nu + 1e-7):
        hp = HestonParams(kappa=kappa, theta=0.04, nu=nu, rho=rho, v0=0.04)
        vals[kappa] = forward_log_return_cf("heston", u, 1.0, 0.5, hp, weighted=True)
    lo, mid, hi = vals.values()
    assert np.all(np.isfinite(mid))
    assert np.max(np.abs(mid - 0.5 * (lo + hi))) < 1e-9


def test_forward_start_positive_rho_matches_conditional_mc():
    """rho > 0 exercises the share-measure twist with the opposite sign to the main test."""
    hp = HestonParams(kappa=1.5, theta=0.05, nu=0.45, rho=0.5, v0=0.04)
    alpha, t1, tau = 1.05, 0.5, 0.5
    analytic = levy_forward_start_price(
        "heston", _FWD, hp, alpha=alpha, start_time=t1, maturity=t1 + tau
    )
    mc_price, se = _heston_forward_start_conditional_mc(
        hp, _FWD, alpha, t1, tau, n_paths=60_000, n_steps=60, seed=17
    )
    assert abs(analytic - mc_price) < 4.0 * se
