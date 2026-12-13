"""greeks_strip: delta, gamma and parameter sensitivities for any registry model (C1).

References: BSM closed-form Greeks; for other models, bump-and-reprice with
the contour engine (Richardson-extrapolated central differences in the spot,
central differences in each parameter).
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import foureng as fe
from foureng.analytics.bsm_greeks import bsm_delta, bsm_gamma, bsm_vega
from foureng.models.cf_gradients import param_names, params_from_vector, params_to_vector

_FWD = fe.ForwardSpec(S0=100.0, r=0.03, q=0.01, T=0.75)
_K = np.array([70.0, 90.0, 100.0, 110.0, 140.0])
_CASES = [
    ("heston", fe.HestonParams(kappa=2.0, theta=0.04, nu=0.5, rho=-0.5, v0=0.04)),
    (
        "bates",
        fe.BatesParams(
            kappa=2.0, theta=0.04, nu=0.5, rho=-0.5, v0=0.04, lam_j=0.5, mu_j=-0.1, sigma_j=0.15
        ),
    ),
    ("kou", fe.KouParams(sigma=0.15, lam=0.5, p=0.4, eta1=10.0, eta2=5.0)),
    ("vg", fe.VGParams(sigma=0.12, nu=0.3, theta=-0.14)),
    ("ousv", fe.OusvParams(sigma0=0.2, kappa=2.0, theta=0.2, nu=0.3, rho=-0.5)),
]


def _contour(model, params, S0=100.0, cp=1):
    fwd = fe.ForwardSpec(S0=S0, r=_FWD.r, q=_FWD.q, T=_FWD.T)
    return fe.price_strip(model, "contour", _K, fwd, params, cp=cp)


@pytest.mark.parametrize("cp", [1, -1])
def test_bsm_matches_closed_form(cp):
    s = 0.22
    g = fe.greeks_strip("bsm", _K, _FWD, fe.BsmParams(sigma=s), cp=cp)
    args = (_FWD.S0, _FWD.r, _FWD.q, _FWD.T, s, cp)

    def ref(f):
        return np.array([f(args[0], k, *args[1:]) for k in _K])

    assert_allclose(g.delta, ref(bsm_delta), atol=1e-12)
    assert_allclose(g.gamma, ref(bsm_gamma), atol=1e-12)
    assert_allclose(g.sensitivities["sigma"], ref(bsm_vega), atol=1e-11)
    assert g.analytic


@pytest.mark.parametrize("model,params", _CASES)
def test_delta_gamma_match_contour_bumps(model, params):
    def d(h):
        return (_contour(model, params, 100 + h) - _contour(model, params, 100 - h)) / (2 * h)

    def gm(h):
        up, mid, dn = (_contour(model, params, 100 + s) for s in (h, 0.0, -h))
        return (up - 2 * mid + dn) / h**2

    g = fe.greeks_strip(model, _K, _FWD, params)
    assert_allclose(g.delta, (4 * d(0.25) - d(0.5)) / 3, atol=1e-7)
    assert_allclose(g.gamma, (4 * gm(0.5) - gm(1.0)) / 3, atol=1e-7)
    assert_allclose(g.price, _contour(model, params), atol=1e-9)


@pytest.mark.parametrize("model,params", _CASES)
def test_parameter_sensitivities_match_contour_bumps(model, params):
    g = fe.greeks_strip(model, _K, _FWD, params)
    x = params_to_vector(model, params)
    names = param_names(model)
    assert set(g.sensitivities) == set(names)
    for j, name in enumerate(names):
        e = 1e-4 * max(abs(x[j]), 0.1)
        up, dn = x.copy(), x.copy()
        up[j] += e
        dn[j] -= e
        bump = (
            _contour(model, params_from_vector(model, up, params))
            - _contour(model, params_from_vector(model, dn, params))
        ) / (2 * e)
        assert_allclose(g.sensitivities[name], bump, atol=5e-7, err_msg=f"{model}.{name}")


@pytest.mark.parametrize("model,params", _CASES[:2])
def test_put_greeks_follow_parity(model, params):
    c = fe.greeks_strip(model, _K, _FWD, params, cp=1)
    p = fe.greeks_strip(model, _K, _FWD, params, cp=-1)
    assert_allclose(c.price - p.price, _FWD.disc * (_FWD.F0 - _K), atol=1e-12)
    assert_allclose(c.delta - p.delta, np.exp(-_FWD.q * _FWD.T), atol=1e-12)
    assert_allclose(c.gamma, p.gamma, atol=0)
    for name in c.sensitivities:
        assert_allclose(c.sensitivities[name], p.sensitivities[name], atol=0)


def test_analytic_flag_reports_gradient_route():
    assert fe.greeks_strip("heston", _K, _FWD, _CASES[0][1]).analytic
    assert not fe.greeks_strip("ousv", _K, _FWD, _CASES[4][1]).analytic


def test_rejects_bad_inputs():
    p = fe.BsmParams(sigma=0.2)
    with pytest.raises(ValueError, match="cp"):
        fe.greeks_strip("bsm", _K, _FWD, p, cp=0)
    with pytest.raises(ValueError, match="strikes"):
        fe.greeks_strip("bsm", [0.0], _FWD, p)
    with pytest.raises(ValueError, match="unknown model"):
        fe.greeks_strip("nope", _K, _FWD, p)
