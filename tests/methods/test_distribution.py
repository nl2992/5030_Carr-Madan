"""Density, distribution function, quantiles and moments recovered from the CF (B7).

References used:
* BSM: the log return is normal, so scipy.stats.norm is exact.
* Other models: the density against direct numerical Fourier inversion
  (scipy.integrate.quad, independent of the cosine series); the survival
  function against the strike slope of contour-engine call prices,
  P(S_T > K) = -e^{rT} dC/dK; the moments against each model's own
  cumulant function.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import IntegrationWarning, quad, trapezoid
from scipy.stats import norm

import foureng as fe
from foureng.models.registry import MODEL_REGISTRY

_FWD = fe.ForwardSpec(S0=100.0, r=0.03, q=0.01, T=0.5)
_X = np.array([-0.4, -0.15, 0.0, 0.1, 0.3])
_CASES = [
    ("vg", fe.VGParams(sigma=0.12, nu=0.3, theta=-0.14)),
    ("nig", fe.NigParams(sigma=0.2, nu=0.3, theta=-0.1)),
    ("heston", fe.HestonParams(kappa=2.0, theta=0.04, nu=0.5, rho=-0.5, v0=0.04)),
    ("cgmy", fe.CgmyParams(C=1.0, G=5.0, M=5.0, Y=0.5)),
    ("kou", fe.KouParams(sigma=0.15, lam=0.5, p=0.4, eta1=10.0, eta2=5.0)),
    (
        "bates",
        fe.BatesParams(
            kappa=2.0, theta=0.04, nu=0.5, rho=-0.5, v0=0.04, lam_j=0.5, mu_j=-0.1, sigma_j=0.15
        ),
    ),
]


def _bsm_law(sigma):
    T = _FWD.T
    return norm(loc=-0.5 * sigma * sigma * T, scale=sigma * np.sqrt(T))


def test_bsm_density_cdf_quantile_match_normal():
    p = fe.BsmParams(sigma=0.25)
    law = _bsm_law(0.25)
    x = np.linspace(-0.6, 0.5, 41)
    q = np.array([1e-4, 0.01, 0.05, 0.5, 0.95, 0.99, 1 - 1e-4])

    assert_allclose(fe.return_density("bsm", x, _FWD, p), law.pdf(x), atol=1e-12)
    assert_allclose(fe.return_cdf("bsm", x, _FWD, p), law.cdf(x), atol=1e-12)
    assert_allclose(fe.return_quantile("bsm", q, _FWD, p), law.ppf(q), atol=1e-11)


def test_bsm_moments_match_normal():
    m = fe.return_moments("bsm", _FWD, fe.BsmParams(sigma=0.25))
    assert m.mean == pytest.approx(-0.5 * 0.0625 * 0.5, abs=1e-14)
    assert m.variance == pytest.approx(0.0625 * 0.5, rel=1e-12)
    assert m.std == pytest.approx(0.25 * np.sqrt(0.5), rel=1e-12)
    assert abs(m.skewness) < 1e-9 and abs(m.excess_kurtosis) < 1e-8


@pytest.mark.parametrize("model,params", _CASES[:4])
def test_density_matches_direct_fourier_inversion(model, params):
    entry = MODEL_REGISTRY[model]

    def integrand(u, x):
        return np.real(np.exp(-1j * u * x) * entry.cf(np.array([u + 0j]), _FWD, params)[0])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        ref = [
            quad(integrand, 0, np.inf, args=(x,), limit=2000, epsabs=1e-13)[0] / np.pi for x in _X
        ]
    # VG's CF decays algebraically, so both the quadrature and the cosine
    # series converge more slowly there.
    tol = 1e-6 if model == "vg" else 1e-9
    assert_allclose(fe.return_density(model, _X, _FWD, params), ref, atol=tol)


@pytest.mark.parametrize("model,params", _CASES)
def test_survival_matches_strike_slope_of_call_prices(model, params):
    K = _FWD.F0 * np.exp(_X)
    h = 1e-4 * K
    up = fe.price_strip(model, "contour", K + h, _FWD, params, cp=1)
    dn = fe.price_strip(model, "contour", K - h, _FWD, params, cp=1)
    survival = -(up - dn) / (2 * h) / _FWD.disc
    assert_allclose(1.0 - fe.return_cdf(model, _X, _FWD, params), survival, atol=5e-7)


@pytest.mark.parametrize("model,params", _CASES)
def test_density_integrates_to_one_and_is_a_martingale(model, params):
    x = np.linspace(-4.0, 3.0, 70_001)
    f = fe.return_density(model, x, _FWD, params)
    assert trapezoid(f, x) == pytest.approx(1.0, abs=1e-5)
    assert trapezoid(f * np.exp(x), x) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("model,params", _CASES)
def test_quantile_inverts_cdf(model, params):
    q = np.array([0.001, 0.025, 0.25, 0.5, 0.75, 0.975, 0.999])
    xq = fe.return_quantile(model, q, _FWD, params)
    assert np.all(np.diff(xq) > 0)
    assert_allclose(fe.return_cdf(model, xq, _FWD, params), q, atol=1e-11)


@pytest.mark.parametrize("model,params", [*_CASES, ("bsm", fe.BsmParams(sigma=0.2))])
def test_moments_match_model_cumulants(model, params):
    c1, c2, c4 = MODEL_REGISTRY[model].cumulants(_FWD, params)
    m = fe.return_moments(model, _FWD, params)
    assert m.mean == pytest.approx(c1, rel=1e-10, abs=1e-14)
    assert m.variance == pytest.approx(c2, rel=1e-10)
    assert m.cumulants[3] == pytest.approx(c4, rel=1e-8, abs=1e-12)


def test_negative_skew_models_have_negative_skewness():
    for model, params in (_CASES[0], _CASES[2]):
        assert fe.return_moments(model, _FWD, params).skewness < 0.0


def test_rejects_bad_inputs():
    p = fe.BsmParams(sigma=0.2)
    with pytest.raises(ValueError, match="strictly between"):
        fe.return_quantile("bsm", [0.0, 0.5], _FWD, p)
    with pytest.raises(ValueError, match="unknown model"):
        fe.return_density("nope", [0.0], _FWD, p)
    with pytest.raises(ValueError, match="b > a"):
        fe.cf_density(lambda u: np.ones_like(u), [0.0], 1.0, -1.0)
