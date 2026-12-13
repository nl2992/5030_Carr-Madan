"""Tests for the true CONV method (Lord, Fang, Bervoets & Oosterlee 2008).

``method="conv"`` is now the FFT-convolution recursion of Lord et al. (2008),
not the Gil-Pelaez probability inversion that used to sit behind that name
(see tests/methods/test_conv_pricing.py, now ``method="gil_pelaez"``).

Accuracy targets:
* European calls/puts agree with the optimal-contour reference to about
  1e-6 for bsm, vg, kou, heston at T=1 with the default grid (N=16384).
* Bermudan puts with 12 exercise dates agree with ``cos_bermudan_price``
  (a well-converged FO2009 COS reference) to about 1e-5 for bsm, vg, kou.
* The European price converges as N grows.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import foureng as fe
from foureng.models.registry import MODEL_REGISTRY
from foureng.pipeline import price, price_strip
from foureng.pricers.conv_lord import conv_lord_auto_grid, conv_lord_price_at_strikes
from foureng.pricers.cos_bermudan import cos_bermudan_price
from foureng.products.bermudan import BermudanOption


def _levy_and_sv_cases():
    return [
        ("bsm", fe.BsmParams(sigma=0.2)),
        ("vg", fe.VGParams(sigma=0.12, nu=0.3, theta=-0.14)),
        ("kou", fe.KouParams(sigma=0.15, lam=0.5, p=0.4, eta1=10.0, eta2=5.0)),
        (
            "heston",
            fe.HestonParams(kappa=2.0, theta=0.04, nu=0.5, rho=-0.5, v0=0.04),
        ),
    ]


@pytest.mark.parametrize("model,params", _levy_and_sv_cases())
def test_conv_european_matches_contour_calls(model, params):
    """Default grid (N=16384): measured max error about 3e-6 against the contour engine."""
    fwd = fe.ForwardSpec(S0=100.0, r=0.05, q=0.0, T=1.0)
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])

    calls = price_strip(model, "conv", strikes, fwd, params, cp=1)
    ref = price_strip(model, "contour", strikes, fwd, params, cp=1)

    assert_allclose(calls, ref, atol=1e-5, rtol=0)


@pytest.mark.parametrize("model,params", _levy_and_sv_cases())
def test_conv_european_matches_contour_puts(model, params):
    fwd = fe.ForwardSpec(S0=100.0, r=0.05, q=0.0, T=1.0)
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])

    puts = price_strip(model, "conv", strikes, fwd, params, cp=-1)
    ref = price_strip(model, "contour", strikes, fwd, params, cp=-1)

    assert_allclose(puts, ref, atol=1e-5, rtol=0)


def test_conv_european_works_for_any_registry_model_no_levy_restriction():
    """European CONV needs no i.i.d.-increment assumption: any registry model works."""
    fwd = fe.ForwardSpec(S0=100.0, r=0.03, q=0.01, T=0.75)
    params = fe.HestonParams(kappa=1.5, theta=0.05, nu=0.4, rho=-0.7, v0=0.05)
    strikes = np.array([90.0, 100.0, 110.0])

    calls = price_strip("heston", "conv", strikes, fwd, params, cp=1)
    assert np.all(np.isfinite(calls))
    assert np.all(calls >= 0.0)


def test_conv_european_converges_as_n_grows():
    fwd = fe.ForwardSpec(S0=100.0, r=0.05, q=0.0, T=1.0)
    params = fe.VGParams(sigma=0.12, nu=0.3, theta=-0.14)
    entry = MODEL_REGISTRY["vg"]
    phi = lambda u: entry.cf(u, fwd, params)
    strikes = np.array([90.0, 100.0, 110.0])
    ref = price_strip("vg", "contour", strikes, fwd, params, cp=1)

    errors = []
    for N in (1024, 4096, 16384, 65536):
        grid = conv_lord_auto_grid(entry.cumulants(fwd, params), N=N)
        calls = conv_lord_price_at_strikes(phi, fwd, grid, strikes, cp=1)
        errors.append(float(np.max(np.abs(calls - ref))))

    # Error should shrink (monotonically, up to a small numerical-noise floor)
    # as the grid refines.
    assert errors[-1] < errors[0] / 100.0, f"errors did not shrink with N: {errors}"
    assert errors[1] <= errors[0] * 1.01
    assert errors[2] <= errors[1] * 1.01
    assert errors[3] <= errors[2] * 1.01


@pytest.mark.parametrize(
    "model,params",
    [
        ("bsm", fe.BsmParams(sigma=0.2)),
        ("vg", fe.VGParams(sigma=0.12, nu=0.3, theta=-0.14)),
        ("kou", fe.KouParams(sigma=0.15, lam=0.5, p=0.4, eta1=10.0, eta2=5.0)),
    ],
)
def test_conv_bermudan_put_matches_cos_bermudan(model, params):
    """12 exercise dates; cos_bermudan_price with a large N is the converged FO2009 reference."""
    fwd = fe.ForwardSpec(S0=100.0, r=0.05, q=0.0, T=1.0)
    ex = np.linspace(1.0 / 12.0, 1.0, 12)
    product = BermudanOption(strike=100.0, maturity=1.0, cp=-1, exercise_times=ex)

    conv_price = price(product, model, "conv", fwd, params)
    ref = cos_bermudan_price(model, fwd, params, product, N=4096)

    assert abs(conv_price - ref) / ref < 1e-5, (
        f"{model}: conv={conv_price:.8f} cos_bermudan={ref:.8f}"
    )


def test_conv_bermudan_call_matches_cos_bermudan_bsm():
    fwd = fe.ForwardSpec(S0=100.0, r=0.05, q=0.0, T=1.0)
    params = fe.BsmParams(sigma=0.2)
    ex = np.linspace(1.0 / 12.0, 1.0, 12)
    product = BermudanOption(strike=100.0, maturity=1.0, cp=1, exercise_times=ex)

    conv_price = price(product, "bsm", "conv", fwd, params)
    ref = cos_bermudan_price("bsm", fwd, params, product, N=4096)

    assert abs(conv_price - ref) / ref < 1e-5


def test_conv_bermudan_rejects_sv_model():
    fwd = fe.ForwardSpec(S0=100.0, r=0.05, q=0.0, T=1.0)
    params = fe.HestonParams(kappa=2.0, theta=0.04, nu=0.5, rho=-0.5, v0=0.04)
    product = BermudanOption(
        strike=100.0, maturity=1.0, cp=-1, exercise_times=np.linspace(0.25, 1.0, 4)
    )
    with pytest.raises(NotImplementedError, match="1-D CONV Bermudan"):
        price(product, "heston", "conv", fwd, params)


def test_conv_bermudan_exceeds_european():
    fwd = fe.ForwardSpec(S0=100.0, r=0.05, q=0.0, T=1.0)
    params = fe.VGParams(sigma=0.12, nu=0.3, theta=-0.14)
    product_eur = BermudanOption(strike=100.0, maturity=1.0, cp=-1, exercise_times=np.array([1.0]))
    product_4 = BermudanOption(
        strike=100.0, maturity=1.0, cp=-1, exercise_times=np.linspace(0.25, 1.0, 4)
    )
    p_eur = price(product_eur, "vg", "conv", fwd, params)
    p_4 = price(product_4, "vg", "conv", fwd, params)
    assert p_4 >= p_eur - 1e-6


def test_capability_registry_reports_conv_bermudan_support():
    from foureng.core.capabilities import explain_capability

    assert explain_capability("bsm", "bermudan", "conv").startswith("Supported")
    assert explain_capability("vg", "bermudan", "conv").startswith("Supported")
    assert explain_capability("heston", "bermudan", "conv").startswith("Not supported")
    assert explain_capability("heston", "european", "conv").startswith("Supported")
    assert explain_capability("bsm", "european", "gil_pelaez").startswith("Supported")


def test_conv_with_old_convgrid_keeps_gil_pelaez_numbers_and_warns():
    """0.24 callers passing CONVGrid to method='conv' keep their old prices."""
    fwd = fe.ForwardSpec(S0=100.0, r=0.03, q=0.01, T=1.0)
    params = fe.BsmParams(sigma=0.22)
    strikes = np.array([90.0, 100.0, 110.0])
    grid = fe.CONVGrid(N=4096, u_max=180.0)

    with pytest.warns(DeprecationWarning, match="gil_pelaez"):
        old = price_strip("bsm", "conv", strikes, fwd, params, grid=grid)
    gp = price_strip("bsm", "gil_pelaez", strikes, fwd, params, grid=grid)

    assert_allclose(old, gp, rtol=0, atol=0)


@pytest.mark.parametrize(
    "model,params,cp",
    [
        ("kou", fe.KouParams(sigma=0.15, lam=0.5, p=0.4, eta1=10.0, eta2=5.0), 1),
        ("cgmy", fe.CgmyParams(C=1.0, G=5.0, M=5.0, Y=0.5), -1),
        ("cgmy", fe.CgmyParams(C=1.0, G=5.0, M=5.0, Y=0.5), 1),
    ],
)
def test_conv_bermudan_kou_cgmy_both_sides_match_cos_bermudan(model, params, cp):
    """Calls exercise the +alpha damping, puts the -alpha damping."""
    fwd = fe.ForwardSpec(S0=100.0, r=0.05, q=0.02, T=1.0)
    ex = np.linspace(1.0 / 12.0, 1.0, 12)
    product = BermudanOption(strike=100.0, maturity=1.0, cp=cp, exercise_times=ex)

    conv_price = price(product, model, "conv", fwd, params)
    ref = cos_bermudan_price(model, fwd, params, product, N=4096)

    assert abs(conv_price - ref) / ref < 1e-5, (
        f"{model} cp={cp}: conv={conv_price:.8f} cos_bermudan={ref:.8f}"
    )
