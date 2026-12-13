"""fourier-option-pricer: Fourier option pricing under characteristic-function models.

All 27 model dataclasses, characteristic functions, and cumulants are
available directly from this top-level package:

    import foureng as fe

    fwd    = fe.ForwardSpec(S0=100, r=0.01, q=0.0, T=1.0)
    params = fe.HestonParams(kappa=4.0, theta=0.25, nu=1.0, rho=-0.5, v0=0.04)
    phi    = lambda u: fe.heston_cf_form2(u, fwd, params)
    grid   = fe.cos_auto_grid(fe.heston_cumulants(fwd, params), N=256, L=10.0)
    result = fe.cos_prices(phi, fwd, [90, 100, 110], grid)

    # or use the unified dispatcher
    prices = fe.price_strip("heston", "cos", [90, 100, 110], fwd, params)

Submodules ``foureng.models``, ``foureng.pricers``, ``foureng.mc``,
``foureng.iv``, ``foureng.surface``, and ``foureng.greeks`` are also
importable for finer-grained access.
"""

from __future__ import annotations

from ._version import __version__
from .analytics.bsm_asian import (
    bsm_discrete_geometric_asian,
    bsm_geometric_asian,
    bsm_geometric_asian_parity,
)
from .analytics.bsm_barrier import bsm_barrier_price
from .analytics.bsm_chooser import bsm_chooser_price
from .analytics.bsm_compound import geske_compound_price
from .analytics.bsm_exotics import (
    bsm_forward_start,
    bsm_gap_call,
    bsm_lookback_floating,
    kirk_spread,
    margrabe_exchange,
)
from .analytics.bsm_greeks import (
    bsm_all_greeks,
    bsm_delta,
    bsm_gamma,
    bsm_rho,
    bsm_theta,
    bsm_vanna,
    bsm_vega,
    bsm_volga,
)
from .analytics.bsm_quanto import bsm_quanto_forward, bsm_quanto_option
from .analytics.bsm_variance import bsm_variance_option_integrated, bsm_variance_swap
from .analytics.distribution import (
    ReturnMoments,
    cf_cdf,
    cf_density,
    cf_moments,
    cf_quantile,
    return_cdf,
    return_density,
    return_moments,
    return_quantile,
)
from .analytics.levy_credit import (
    cds_par_spread_from_survival,
    levy_cds_spread,
    levy_survival_curve,
)
from .analytics.levy_variance import levy_variance_fair_strike, levy_variance_swap
from .analytics.model_free_variance import (
    log_contract_variance,
    log_contract_variance_from_strip,
    vix_style_index,
)
from .greeks import (
    COSGreeks,
    cos_delta_gamma,
    cos_parameter_sensitivity,
    cos_price_and_greeks,
)
from .greeks.strip_greeks import StripGreeks, greeks_strip
from .iv.implied_vol import (
    BSInputs,
    bs_price_from_fwd,
    implied_vol_brent,
    implied_vol_newton_safeguarded,
)
from .iv.lets_be_rational import black_price, implied_vol_lets_be_rational
from .mc.black_scholes_mc import european_call_mc
from .mc.control_variate import CVResult, bs_call_cv, heston_call_bs_control
from .mc.engine import MCResult, MCSpec, mc_price
from .mc.heston_conditional_mc import HestonMCScheme, heston_conditional_mc_calls
from .models.affine import AffineParams, affine_cf, affine_cumulants
from .models.base import CharFunc, ForwardSpec, ModelSpec
from .models.bates import BatesParams, bates_cf, bates_cumulants
from .models.bilateral_gamma import (
    BilateralGammaParams,
    bilateral_gamma_cf,
    bilateral_gamma_cumulants,
)
from .models.bns import BNSParams, bns_cf, bns_cumulants
from .models.bsm import (
    BsmParams,
    bsm_asset_or_nothing,
    bsm_cash_or_nothing,
    bsm_cf,
    bsm_cumulants,
)
from .models.cf_gradients import ANALYTIC_GRADIENT_MODELS, cf_and_gradient
from .models.cgmy import CgmyParams, cgmy_cf, cgmy_cumulants
from .models.double_heston import DoubleHestonParams, double_heston_cf, double_heston_cumulants
from .models.fmls import FMLSParams, fmls_cf, fmls_cumulants
from .models.garch_wmw2012 import GarchWMW2012Params, garch_wmw2012_cf, garch_wmw2012_cumulants
from .models.generalized_hyperbolic import GHParams, gh_cf, gh_cumulants
from .models.heston import HestonParams, heston_cf_form2, heston_cumulants, heston_riccati_cd
from .models.heston_cgmy import HestonCGMYParams, heston_cgmy_cf, heston_cgmy_cumulants
from .models.heston_kou import HestonKouParams, heston_kou_cf, heston_kou_cumulants
from .models.hull_white_hybrid import (
    HullWhiteHybridParams,
    hw_bond_variance,
    hw_hybrid_cf,
    hw_hybrid_cumulants,
)
from .models.joint import JOINT_MODELS, Bsm2dParams, Heston2dParams, Vg2dParams, joint_cf
from .models.kou import KouParams, kou_cf, kou_cumulants
from .models.lifted_heston import (
    LiftedHestonParams,
    lifted_heston_cf,
    lifted_heston_cumulants,
    lifted_kernel,
)
from .models.meixner import MeixnerParams, meixner_cf, meixner_cumulants
from .models.merton_jd import MertonJDParams, merton_jd_cf, merton_jd_cumulants
from .models.nig import NigParams, nig_cf, nig_cumulants
from .models.ousv import OusvParams, ousv_cf, ousv_cumulants
from .models.regime_switching import (
    RegimeSwitchingBsmParams,
    regime_switching_cf,
    regime_switching_cumulants,
)
from .models.rough_heston import RoughHestonParams, rough_heston_cf, rough_heston_cumulants
from .models.sabr import SabrParams, sabr_hagan_implied_vol
from .models.sv32 import Sv32Params, sv32_cf, sv32_cumulants
from .models.sv42 import Sv42Params, sv42_cf, sv42_cumulants
from .models.time_changed import (
    CirClock,
    GammaOUClock,
    TimeChangedLevyParams,
    time_changed_levy_cf,
    time_changed_levy_cumulants,
)
from .models.variance_gamma import VGParams, vg_cf, vg_cumulants
from .models.vgsa import VGSAParams, vgsa_cf, vgsa_cumulants
from .pipeline import price, price_strip
from .pricers.arithmetic_asian import levy_arithmetic_asian_price
from .pricers.carr_madan import carr_madan_fft_prices, carr_madan_price_at_strikes
from .pricers.cliquet import levy_cliquet_price
from .pricers.contour import contour_price_at_strikes
from .pricers.conv import conv_price_at_strikes
from .pricers.conv_lord import conv_lord_auto_grid, conv_lord_price, conv_lord_price_at_strikes
from .pricers.cos import (
    COSPolicyDecision,
    COSResult,
    cos_adaptive_decision,
    cos_auto_grid,
    cos_improved_grid,
    cos_prices,
    recommended_cos_policy,
)
from .pricers.cos_bermudan import (
    cos_american_price,
    cos_bermudan_price,
    cos_bermudan_price_strip,
)
from .pricers.cos_ctmc import (
    CTMCVarianceGrid,
    cos_ctmc_american_price,
    cos_ctmc_barrier_price,
    cos_ctmc_bermudan_price,
)
from .pricers.cos_digital import cos_digital_price, cos_digital_price_strip
from .pricers.ctmc import (
    CTMCGrid,
    ctmc_american_price,
    ctmc_european_price,
    ctmc_european_price_at_strikes,
)
from .pricers.fader import levy_fader_price
from .pricers.filtered_cos import FilteredCOSDecision, filtered_cos_prices
from .pricers.forward_start import levy_forward_start_price
from .pricers.fourier_2d import (
    Fourier2DGrid,
    fourier_exchange_price,
    fourier_rainbow_price,
    fourier_spread_price,
)
from .pricers.frft import frft_price_at_strikes, frft_prices
from .pricers.geometric_asian import levy_geometric_asian_price
from .pricers.gil_pelaez import gil_pelaez_price_at_strikes
from .pricers.hilbert import hilbert_itm_probabilities, hilbert_price_at_strikes
from .pricers.hilbert_exotics import hilbert_barrier_price, hilbert_lookback_price
from .pricers.lattice import LatticeGrid, bsm_lattice_price, bsm_lattice_price_at_strikes
from .pricers.lewis import lewis_call_prices, lewis_prices
from .pricers.mellin import mellin_price_at_strikes
from .pricers.pde_fd import PDEGrid, bsm_pde_fd_price, bsm_pde_fd_price_at_strikes
from .pricers.proj import (
    proj_asian_price_cv,
    proj_auto_grid,
    proj_barrier_price,
    proj_bermudan_put,
    proj_double_barrier_price,
    proj_european_price_at_strikes,
    proj_price_at_strikes,
    proj_step_price,
    proj_survival_probability,
    proj_swing_price,
)
from .pricers.sabr import sabr_hagan_price_at_strikes
from .pricers.saddlepoint import (
    cf_saddlepoint_price_at_strikes,
    cf_saddlepoint_tail_probability,
    saddlepoint_price_at_strikes,
    saddlepoint_tail_probability,
)
from .pricers.sinc import sinc_price_at_strikes, sinc_smile
from .pricers.swift import swift_price_at_strikes
from .products.chooser import ChooserOption
from .products.compound import CompoundOption
from .products.fader import FaderOption
from .products.multi_asset import RainbowOption
from .products.quanto import QuantoOption
from .products.step import StepOption
from .products.swing import SwingOption
from .surface import (
    CalibrationResult,
    LocalVolSurface,
    SabrSmileCalibResult,
    SSVIFitResult,
    SSVIParams,
    SurfaceSpec,
    SVIFitResult,
    SVIParams,
    calibrate_cgmy,
    calibrate_heston,
    calibrate_kou,
    calibrate_nig,
    calibrate_sabr_smile,
    calibrate_vg,
    dupire_local_vol_from_svi,
    dupire_local_vol_grid,
    fit_ssvi_surface,
    fit_svi_smile,
    model_iv_surface,
    model_price_surface,
    ssvi_check_butterfly_free,
    ssvi_check_calendar_free,
    ssvi_implied_vol,
    ssvi_phi_heston,
    ssvi_phi_power_law,
    ssvi_total_variance,
    svi_butterfly_density,
    svi_check_butterfly_arbitrage,
    svi_implied_vol,
    svi_total_variance,
)
from .surface.model_calibration import CalibrationFit, MarketQuotes, calibrate
from .utils.grids import (
    ContourGrid,
    CONVGrid,
    ConvLordGrid,
    COSGrid,
    COSGridPolicy,
    FFTGrid,
    FRFTGrid,
    GilPelaezGrid,
    HilbertGrid,
    ProjGrid,
    SincGrid,
)
from .utils.spectral_filters import COSFilterSpec, cos_filter_weights

__all__ = [
    "ReturnMoments",
    "StripGreeks",
    "greeks_strip",
    "cf_saddlepoint_price_at_strikes",
    "cf_saddlepoint_tail_probability",
    "saddlepoint_price_at_strikes",
    "saddlepoint_tail_probability",
    "cf_cdf",
    "cf_density",
    "cf_moments",
    "cf_quantile",
    "return_cdf",
    "return_density",
    "return_moments",
    "return_quantile",
    "__version__",
    # base
    "ForwardSpec",
    "CharFunc",
    "ModelSpec",
    # models  -  params, CF, cumulants (all 22)
    "BsmParams",
    "bsm_cf",
    "bsm_cumulants",
    "HestonParams",
    "heston_cf_form2",
    "heston_cumulants",
    "OusvParams",
    "ousv_cf",
    "ousv_cumulants",
    "VGParams",
    "vg_cf",
    "vg_cumulants",
    "CgmyParams",
    "cgmy_cf",
    "cgmy_cumulants",
    "NigParams",
    "nig_cf",
    "nig_cumulants",
    "KouParams",
    "ANALYTIC_GRADIENT_MODELS",
    "cf_and_gradient",
    "calibrate",
    "CalibrationFit",
    "MarketQuotes",
    "JOINT_MODELS",
    "Bsm2dParams",
    "Vg2dParams",
    "Heston2dParams",
    "joint_cf",
    "kou_cf",
    "kou_cumulants",
    "LiftedHestonParams",
    "lifted_heston_cf",
    "lifted_heston_cumulants",
    "lifted_kernel",
    "BatesParams",
    "bates_cf",
    "bates_cumulants",
    "HestonKouParams",
    "heston_kou_cf",
    "heston_kou_cumulants",
    "HestonCGMYParams",
    "heston_cgmy_cf",
    "heston_cgmy_cumulants",
    "Sv32Params",
    "sv32_cf",
    "sv32_cumulants",
    "Sv42Params",
    "sv42_cf",
    "sv42_cumulants",
    "AffineParams",
    "affine_cf",
    "affine_cumulants",
    "BNSParams",
    "bns_cf",
    "bns_cumulants",
    "CirClock",
    "GammaOUClock",
    "TimeChangedLevyParams",
    "time_changed_levy_cf",
    "time_changed_levy_cumulants",
    "GarchWMW2012Params",
    "garch_wmw2012_cf",
    "garch_wmw2012_cumulants",
    "HullWhiteHybridParams",
    "hw_bond_variance",
    "hw_hybrid_cf",
    "hw_hybrid_cumulants",
    "RegimeSwitchingBsmParams",
    "regime_switching_cf",
    "regime_switching_cumulants",
    "RoughHestonParams",
    "rough_heston_cf",
    "rough_heston_cumulants",
    "MertonJDParams",
    "merton_jd_cf",
    "merton_jd_cumulants",
    "MeixnerParams",
    "meixner_cf",
    "meixner_cumulants",
    "BilateralGammaParams",
    "bilateral_gamma_cf",
    "bilateral_gamma_cumulants",
    "GHParams",
    "gh_cf",
    "gh_cumulants",
    "FMLSParams",
    "fmls_cf",
    "fmls_cumulants",
    "DoubleHestonParams",
    "double_heston_cf",
    "double_heston_cumulants",
    "heston_riccati_cd",
    "VGSAParams",
    "vgsa_cf",
    "vgsa_cumulants",
    "SabrParams",
    "sabr_hagan_implied_vol",
    "bsm_variance_swap",
    "bsm_variance_option_integrated",
    # pipeline
    "price",
    "price_strip",
    # grids
    "COSGrid",
    "COSGridPolicy",
    "ContourGrid",
    "SincGrid",
    "FFTGrid",
    "FRFTGrid",
    "HilbertGrid",
    "CONVGrid",
    "GilPelaezGrid",
    "ConvLordGrid",
    "LatticeGrid",
    "PDEGrid",
    # pricers
    "cos_prices",
    "cos_auto_grid",
    "cos_improved_grid",
    "recommended_cos_policy",
    "cos_adaptive_decision",
    "COSResult",
    "COSPolicyDecision",
    "carr_madan_price_at_strikes",
    "carr_madan_fft_prices",
    "contour_price_at_strikes",
    "conv_price_at_strikes",
    "gil_pelaez_price_at_strikes",
    "conv_lord_price_at_strikes",
    "conv_lord_price",
    "conv_lord_auto_grid",
    "CTMCGrid",
    "ctmc_american_price",
    "ctmc_european_price",
    "ctmc_european_price_at_strikes",
    "cos_american_price",
    "cos_bermudan_price",
    "cos_bermudan_price_strip",
    "frft_price_at_strikes",
    "frft_prices",
    "hilbert_itm_probabilities",
    "hilbert_price_at_strikes",
    "hilbert_barrier_price",
    "hilbert_lookback_price",
    "CTMCVarianceGrid",
    "cos_ctmc_american_price",
    "cos_ctmc_barrier_price",
    "cos_ctmc_bermudan_price",
    "Fourier2DGrid",
    "fourier_exchange_price",
    "fourier_rainbow_price",
    "fourier_spread_price",
    "cds_par_spread_from_survival",
    "levy_cds_spread",
    "levy_survival_curve",
    "levy_cliquet_price",
    "levy_fader_price",
    "levy_forward_start_price",
    "levy_geometric_asian_price",
    "levy_arithmetic_asian_price",
    "levy_variance_fair_strike",
    "levy_variance_swap",
    "log_contract_variance",
    "log_contract_variance_from_strip",
    "vix_style_index",
    "lewis_call_prices",
    "lewis_prices",
    "mellin_price_at_strikes",
    "proj_european_price_at_strikes",
    "proj_price_at_strikes",
    "proj_auto_grid",
    "proj_bermudan_put",
    "proj_double_barrier_price",
    "proj_step_price",
    "proj_survival_probability",
    "proj_swing_price",
    "proj_barrier_price",
    "proj_asian_price_cv",
    "ProjGrid",
    "sabr_hagan_price_at_strikes",
    "sinc_price_at_strikes",
    "sinc_smile",
    "swift_price_at_strikes",
    "bsm_lattice_price",
    "bsm_lattice_price_at_strikes",
    "bsm_pde_fd_price",
    "bsm_pde_fd_price_at_strikes",
    # filtered COS extension
    "COSFilterSpec",
    "cos_filter_weights",
    "filtered_cos_prices",
    "FilteredCOSDecision",
    # iv
    "BSInputs",
    "bs_price_from_fwd",
    "implied_vol_brent",
    "implied_vol_newton_safeguarded",
    "implied_vol_lets_be_rational",
    "black_price",
    # surface + calibration
    "SurfaceSpec",
    "model_iv_surface",
    "model_price_surface",
    "CalibrationResult",
    "SabrSmileCalibResult",
    "calibrate_heston",
    "calibrate_cgmy",
    "calibrate_vg",
    "calibrate_kou",
    "calibrate_nig",
    "calibrate_sabr_smile",
    # SVI
    "SVIParams",
    "SVIFitResult",
    "svi_total_variance",
    "svi_implied_vol",
    "svi_butterfly_density",
    "svi_check_butterfly_arbitrage",
    "fit_svi_smile",
    # local volatility (Dupire)
    "LocalVolSurface",
    "dupire_local_vol_from_svi",
    "dupire_local_vol_grid",
    # SSVI (Surface SVI, Gatheral & Jacquier 2014)
    "SSVIParams",
    "SSVIFitResult",
    "ssvi_phi_power_law",
    "ssvi_phi_heston",
    "ssvi_total_variance",
    "ssvi_implied_vol",
    "ssvi_check_butterfly_free",
    "ssvi_check_calendar_free",
    "fit_ssvi_surface",
    # greeks
    "COSGreeks",
    "cos_delta_gamma",
    "cos_price_and_greeks",
    "cos_parameter_sensitivity",
    # mc
    "european_call_mc",
    "MCSpec",
    "MCResult",
    "mc_price",
    "heston_conditional_mc_calls",
    "HestonMCScheme",
    "bs_call_cv",
    "heston_call_bs_control",
    "CVResult",
    # analytics
    "bsm_discrete_geometric_asian",
    "bsm_geometric_asian",
    "bsm_geometric_asian_parity",
    "bsm_barrier_price",
    "bsm_forward_start",
    "bsm_gap_call",
    "bsm_lookback_floating",
    "kirk_spread",
    "margrabe_exchange",
    # BSM greeks
    "bsm_delta",
    "bsm_gamma",
    "bsm_vega",
    "bsm_theta",
    "bsm_rho",
    "bsm_vanna",
    "bsm_volga",
    "bsm_all_greeks",
    # compound + chooser
    "geske_compound_price",
    "bsm_chooser_price",
    "CompoundOption",
    "ChooserOption",
    "FaderOption",
    "RainbowOption",
    "StepOption",
    "SwingOption",
    # quanto
    "bsm_quanto_forward",
    "bsm_quanto_option",
    "QuantoOption",
    # digital
    "bsm_asset_or_nothing",
    "bsm_cash_or_nothing",
    "cos_digital_price",
    "cos_digital_price_strip",
]
