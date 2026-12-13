"""Saddlepoint far-wing prices and tail probabilities (B6, Carr & Madan 2009).

The saddlepoint is an asymptotic approximation: its relative error is a few
tenths of a percent near the money and falls into the wings, where Fourier
engines on a fixed grid lose relative accuracy to cancellation. References:
the BSM closed form and normal law, and the contour engine for other models.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

import foureng as fe
from foureng.models.registry import MODEL_REGISTRY
from foureng.pricers.saddlepoint import _CGF

_FWD = fe.ForwardSpec(S0=100.0, r=0.03, q=0.01, T=0.5)
_SIG = 0.25
_FAR_CALLS = np.array([200.0, 300.0, 400.0])
_FAR_PUTS = np.array([40.0, 25.0, 15.0])


def _bsm_exact(K, cp):
    F, T, s = _FWD.F0, _FWD.T, _SIG
    d1 = (np.log(F / K) + 0.5 * s * s * T) / (s * np.sqrt(T))
    d2 = d1 - s * np.sqrt(T)
    return _FWD.disc * cp * (F * norm.cdf(cp * d1) - K * norm.cdf(cp * d2))


@pytest.mark.parametrize("cp,K", [(1, _FAR_CALLS), (-1, _FAR_PUTS)])
def test_bsm_far_wing_prices_match_closed_form(cp, K):
    sp = fe.saddlepoint_price_at_strikes("bsm", K, _FWD, fe.BsmParams(sigma=_SIG), cp=cp)
    rel = np.abs(sp / _bsm_exact(K, cp) - 1.0)
    assert np.all(rel < 5e-4), rel
    assert rel[-1] < 2e-5  # prices of 1e-14 (calls) and 1e-27 (puts)


def test_second_order_correction_helps():
    p = fe.BsmParams(sigma=_SIG)
    K = np.array([120.0, 140.0, 170.0])
    exact = _bsm_exact(K, 1)
    with_c = np.abs(fe.saddlepoint_price_at_strikes("bsm", K, _FWD, p) / exact - 1)
    without = np.abs(
        fe.saddlepoint_price_at_strikes("bsm", K, _FWD, p, correction=False) / exact - 1
    )
    assert np.all(with_c < without / 3.0)


_LEVY_SV = [
    ("vg", fe.VGParams(sigma=0.12, nu=0.3, theta=-0.14)),
    ("nig", fe.NigParams(sigma=0.2, nu=0.3, theta=-0.1)),
    ("heston", fe.HestonParams(kappa=2.0, theta=0.04, nu=0.5, rho=-0.5, v0=0.04)),
    ("cgmy", fe.CgmyParams(C=1.0, G=5.0, M=5.0, Y=0.5)),
]


@pytest.mark.parametrize("model,params", _LEVY_SV)
@pytest.mark.parametrize("cp,K", [(1, _FAR_CALLS), (-1, _FAR_PUTS)])
def test_far_wing_prices_match_contour(model, params, cp, K):
    ref = fe.price_strip(model, "contour", K, _FWD, params, cp=cp)
    sp = fe.saddlepoint_price_at_strikes(model, K, _FWD, params, cp=cp)
    # CGMY with G = M = 5 is still fat-tailed at K = 200 (price 0.46), hence 1.5e-2.
    assert np.all(np.abs(sp / ref - 1.0) < 1.5e-2)


@pytest.mark.parametrize("model,params", [_LEVY_SV[0], _LEVY_SV[2]])
def test_beats_default_cos_in_the_far_wing(model, params):
    """At K = 400 default COS has lost the price to cancellation; the saddlepoint has not."""
    K = np.array([400.0])
    ref = fe.price_strip(model, "contour", K, _FWD, params)
    cos_err = abs(fe.price_strip(model, "cos", K, _FWD, params)[0] / ref[0] - 1)
    sp_err = abs(fe.saddlepoint_price_at_strikes(model, K, _FWD, params)[0] / ref[0] - 1)
    assert sp_err < 5e-3 < cos_err


@pytest.mark.parametrize("upper", [True, False])
def test_bsm_tail_probability_matches_normal(upper):
    law = norm(loc=-0.5 * _SIG**2 * _FWD.T, scale=_SIG * np.sqrt(_FWD.T))
    x = np.array([0.2, 0.5, 1.0, 2.0]) * (1 if upper else -1)
    ref = law.sf(x) if upper else law.cdf(x)
    sp = fe.saddlepoint_tail_probability("bsm", x, _FWD, fe.BsmParams(sigma=_SIG), upper=upper)
    rel = np.abs(sp / ref - 1.0)
    assert np.all(np.diff(rel) < 0), rel  # better further into the tail
    assert rel[-1] < 2e-6  # P is about 1e-30 here


@pytest.mark.parametrize("model,params", _LEVY_SV[:3])
def test_tail_probability_matches_cos_distribution(model, params):
    x = np.array([0.2, 0.35, 0.5])
    up = 1.0 - fe.return_cdf(model, x, _FWD, params, N=16384)
    lo = fe.return_cdf(model, -x, _FWD, params, N=16384)
    assert np.all(np.abs(fe.saddlepoint_tail_probability(model, x, _FWD, params) / up - 1) < 2e-2)
    sp_lo = fe.saddlepoint_tail_probability(model, -x, _FWD, params, upper=False)
    assert np.all(np.abs(sp_lo / lo - 1) < 4e-2)


def test_moment_strip_stops_at_kou_poles():
    """Kou's MGF has poles at s = eta1 and s = -eta2; its formula continues past them.

    The edge found is where phi(-i s) overflows, a little inside the pole.
    """
    p = fe.KouParams(sigma=0.15, lam=0.5, p=0.4, eta1=10.0, eta2=5.0)
    cgf = _CGF(lambda u: MODEL_REGISTRY["kou"].cf(u, _FWD, p))
    assert 9.99 < cgf.hi <= 10.0
    assert -5.0 <= cgf.lo < -4.99


def test_rejects_bad_inputs():
    p = fe.BsmParams(sigma=_SIG)
    with pytest.raises(ValueError, match="cp"):
        fe.saddlepoint_price_at_strikes("bsm", [120.0], _FWD, p, cp=0)
    with pytest.raises(ValueError, match="strikes"):
        fe.saddlepoint_price_at_strikes("bsm", [-1.0], _FWD, p)
    with pytest.raises(ValueError, match="unknown model"):
        fe.saddlepoint_tail_probability("nope", [0.1], _FWD, p)
