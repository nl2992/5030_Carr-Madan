"""Pricing-method capability registry.

This module answers the question: *can method M price product P under model X?*

Usage
-----
    from foureng.core.capabilities import METHOD_REGISTRY, explain_capability

    spec = METHOD_REGISTRY["cos"]
    print(spec.supports_products)
    # {'european', 'digital'}

    print(explain_capability("heston", "asian", "cos"))
    # Not supported: ...

Design principles
-----------------
* Every method has a :class:`MethodSpec` that declares what it can price.
* ``explain_capability`` returns a human-readable string instead of raising,
  so callers can decide whether to raise, warn, or redirect.
* Unsupported pairs never silently produce wrong answers; they always
  surface through this registry before a pricer is invoked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet


@dataclass(frozen=True)
class MethodSpec:
    """Declares what a pricing engine supports.

    Attributes
    ----------
    requires_cf : bool
        Engine uses the model's characteristic function.
    requires_simulation : bool
        Engine requires path simulation (Monte Carlo).
    requires_markov_state : bool
        Engine requires a low-dimensional Markov state (e.g. PDE/CTMC).
    supports_products : FrozenSet[str]
        Product types the engine can price (product_type strings).
    supports_exercise : FrozenSet[str]
        Exercise styles supported (e.g. ``{"european", "bermudan"}``).
    supports_path_dependent : bool
        True if the engine handles path-dependent payoffs natively.
    notes : str
        Optional human-readable notes for explain_capability().
    """

    requires_cf: bool = False
    requires_simulation: bool = False
    requires_markov_state: bool = False
    supports_products: FrozenSet[str] = field(default_factory=frozenset)
    supports_exercise: FrozenSet[str] = field(default_factory=frozenset)
    supports_path_dependent: bool = False
    notes: str = ""


# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

METHOD_REGISTRY: dict[str, MethodSpec] = {
    "cos": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "COS / Fang-Oosterlee (2008). Terminal-payoff transforms only. "
            "Requires a CF-equipped model with known cumulants for truncation. "
            "Digitals are priced by method='cos_digital', not this method."
        ),
    ),
    "cos_improved": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "Adaptive COS with Junike-2024 policy and wide-interval fallback "
            "to Lewis / Carr-Madan. Same product coverage as 'cos'."
        ),
    ),
    "cos_filtered": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "Filtered COS with spectral window (Ruijter et al. 2015). "
            "Same product coverage as 'cos'."
        ),
    ),
    "carr_madan": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes="FFT / Carr-Madan (1999). European calls only.",
    ),
    "frft": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes="FRFT / Chourdakis (2004). European calls only.",
    ),
    "pyfeng_fft": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "PyFENG native FFT. Supported models: BSM, Heston, OUSV, VG, "
            "CGMY, NIG, 3/2 SV, Rough Heston."
        ),
    ),
    "conv": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european", "bermudan"}),
        supports_exercise=frozenset({"european", "bermudan"}),
        supports_path_dependent=False,
        notes=(
            "CONV / damped FFT convolution (Lord, Fang, Bervoets & Oosterlee 2008). "
            "European calls/puts work for any CF-equipped model (a single step with "
            "the model CF over T). Bermudan calls/puts on an exercise-date schedule "
            "back up the value grid one FFT convolution per step against the "
            "transition CF; requires i.i.d. increments, so it is restricted to the "
            "1-D Levy family for the Bermudan route."
        ),
    ),
    "gil_pelaez": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "Trapezoid-rule Gil-Pelaez inversion of the risk-neutral share and cash "
            "probabilities for European calls/puts. This is what method='conv' named "
            "before the true CONV method (Lord et al. 2008) took that name."
        ),
    ),
    "mellin": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "European Mellin-method façade for VG, NIG, FMLS, and bilateral gamma. "
            "First slice uses validated Gil-Pelaez inversion pending model-specific contours."
        ),
    ),
    "swift": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "SWIFT (Ortiz-Gracia & Oosterlee 2016): Shannon-wavelet projection "
            "of the density and payoff with Vieta's cosine approximation; the "
            "scale m sets the frequency truncation, the wavelet index range the "
            "spatial one. Exponential convergence in m."
        ),
    ),
    "sinc": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "SINC (Baschetti, Bormetti, Romagnoli & Rossi 2022): odd-frequency "
            "sign-function expansion on a density-sized window; equal to the "
            "half-integer Hilbert sum with h = 2 pi / X_c. sinc_smile prices a "
            "whole smile with one FFT."
        ),
    ),
    "contour": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "Optimal-contour Fourier inversion (Lord & Kahl 2007) with adaptive "
            "exp-sinh double-exponential quadrature (Andersen & Lake 2018). "
            "Out-of-the-money values are computed residue-free with full "
            "relative precision; a high-precision reference engine."
        ),
    ),
    "lewis": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "Lewis (2001) single-integral Parseval formula at the fixed "
            "contour height c=1/2, with adaptive exp-sinh double-exponential "
            "quadrature scaled to the model's variance. Calls only; puts by "
            "put-call parity."
        ),
    ),
    "asian_cos": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"asian"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Deterministic fixed-strike arithmetic Asians for 1-D Levy models: "
            "Carverhill-Clewlow recursion B_j = Y_j + log(1 + e^{B_{j+1}}) with "
            "COS density recovery and quadrature for the CF of log(1 + e^B) "
            "(ASCOS, Zhang & Oosterlee 2013). Arbitrary monitoring dates."
        ),
    ),
    "hilbert_barrier": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"barrier"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Discretely monitored single barriers for 1-D Levy models by the fast "
            "Hilbert transform (Feng & Linetsky 2008); knock-ins by in-out parity. "
            "price() monitors daily (252 dates) unless grid=<int> is given."
        ),
    ),
    "hilbert_lookback": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"lookback"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Discretely monitored floating- and fixed-strike lookbacks for 1-D Levy "
            "models: Lindley recursions with Hilbert-transform projections (Feng & "
            "Linetsky 2009); fixed strikes via Spitzer duality and Parseval. 252 "
            "dates unless grid=<int>."
        ),
    ),
    "hilbert": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "Feng-Linetsky (2008) discrete Hilbert transform on the half-integer "
            "sinc grid; exponentially convergent Gil-Pelaez probabilities for "
            "strip-analytic characteristic functions."
        ),
    ),
    "sabr_hagan": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"european"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes="Hagan lognormal SABR implied-vol approximation plus Black pricing.",
    ),
    "barrier_bsm": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"barrier"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Closed-form BSM single-barrier pricer for continuously monitored "
            "zero-rebate knock-in/knock-out calls and puts."
        ),
    ),
    "digital_bsm": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"digital"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes="Closed-form BSM cash-or-nothing and asset-or-nothing digital pricer.",
    ),
    "cos_digital": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"digital"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes="COS digital pricer for cash-or-nothing and asset-or-nothing European digitals.",
    ),
    "asian_bsm": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"asian"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes="Closed-form BSM discretely monitored fixed-strike geometric Asian pricer.",
    ),
    "asian_cf": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"asian"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Exact discrete geometric-Asian pricer for Levy models: the average's "
            "CF is the product of per-increment CFs (Fusai-Meucci 2008), inverted "
            "with COS. No lognormal approximation."
        ),
    ),
    "asian_mc": MethodSpec(
        requires_cf=False,
        requires_simulation=True,
        supports_products=frozenset({"asian"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes="BSM Monte Carlo arithmetic/geometric Asian pricer.",
    ),
    "proj_double_barrier": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"double_barrier"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "PROJ double-barrier pricer for 1-D Levy models: Toeplitz-FFT "
            "backward induction with absorption on both sides of the corridor "
            "at each monitoring date; knock-in via same-engine in-out parity."
        ),
    ),
    "double_barrier_mc": MethodSpec(
        requires_cf=False,
        requires_simulation=True,
        supports_products=frozenset({"double_barrier"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes="BSM Monte Carlo double-barrier knock-in/knock-out pricer with zero rebate.",
    ),
    "forward_start_bsm": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"forward_start"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes="Closed-form BSM forward-start pricer with strike set to alpha * S_tstart.",
    ),
    "forward_start_cf": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"forward_start"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Exact Levy forward-start pricer: the homogeneity factorization "
            "V = S0 e^{-q t1} EuroPrice(S0=1, K=alpha, tau) holds exactly for "
            "stationary independent increments; European leg via COS."
        ),
    ),
    "exchange_bsm": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"exchange"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes="Closed-form BSM Margrabe exchange-option pricer for two correlated assets.",
    ),
    "spread_bsm": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"spread"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes="BSM Kirk spread-option approximation for two correlated assets.",
    ),
    "lookback_bsm": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"lookback"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Closed-form BSM floating-strike lookback pricer for continuous monitoring "
            "at inception."
        ),
    ),
    "lookback_mc": MethodSpec(
        requires_cf=False,
        requires_simulation=True,
        supports_products=frozenset({"lookback"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes="BSM Monte Carlo lookback pricer for fixed- or floating-strike contracts.",
    ),
    "variance_analytic_bsm": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"variance_swap", "variance_option"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "BSM analytic variance pricer for realised-variance swaps and "
            "deterministic integrated-variance options."
        ),
    ),
    "variance_levy_analytic": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"variance_swap"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Exact discrete variance-swap fair strike for Levy models from "
            "per-increment CF cumulants; reduces to the BSM closed form when "
            "jumps are switched off."
        ),
    ),
    "variance_mc": MethodSpec(
        requires_cf=False,
        requires_simulation=True,
        supports_products=frozenset({"variance_swap", "variance_option"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes="BSM Monte Carlo pricer for realized-variance swaps and variance options.",
    ),
    "proj_swing": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"swing"}),
        supports_exercise=frozenset({"bermudan"}),
        supports_path_dependent=True,
        notes=(
            "PROJ swing pricer: dynamic programming over (date, rights) with "
            "one Toeplitz convolution per level; n_rights=1 is Bermudan, "
            "n_rights>=dates the sum of per-date Europeans (Carmona-Touzi 2008)."
        ),
    ),
    "proj_step": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"step"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "PROJ step-option pricer (Linetsky 1999 occupation-time damping, "
            "discretely monitored): backward induction with soft killing "
            "exp(-rho dt) beyond the barrier; rho=0 is the vanilla, "
            "rho->inf the knock-out barrier."
        ),
    ),
    "fader_cf": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"fader"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Fade-in/fade-out pricer for Levy models: per-date COS density of "
            "the monitoring marginal times the remaining-life European value "
            "(spot-shift homogeneity turns the conditional values into one COS "
            "strike strip per date)."
        ),
    ),
    "cliquet_cf": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"cliquet"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Exact locally collared cliquet for Levy models: each period's "
            "collared return is a static call spread priced by COS; additive "
            "sums and multiplicative products factorize by independence. "
            "Global collars are rejected (use cliquet_mc)."
        ),
    ),
    "cliquet_mc": MethodSpec(
        requires_cf=False,
        requires_simulation=True,
        supports_products=frozenset({"cliquet"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes="BSM Monte Carlo pricer for additive or multiplicative cliquet contracts.",
    ),
    "monte_carlo": MethodSpec(
        requires_cf=False,
        requires_simulation=True,
        supports_products=frozenset(
            {
                "european",
                "american",
                "bermudan",
                "asian",
                "barrier",
                "double_barrier",
                "lookback",
                "variance_swap",
                "variance_option",
                "cliquet",
                "exchange",
                "basket",
                "spread",
                "best_of",
                "rainbow",
            }
        ),
        supports_exercise=frozenset({"european", "american", "bermudan"}),
        supports_path_dependent=True,
        notes=(
            "BSM Monte Carlo / Longstaff-Schwartz engine for vanilla and exotic "
            "products, including American and Bermudan early exercise."
        ),
    ),
    "multi_asset_mc": MethodSpec(
        requires_cf=False,
        requires_simulation=True,
        supports_products=frozenset({"exchange", "basket", "spread", "best_of", "rainbow"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "BSM Monte Carlo pricer for correlated multi-asset European payoffs "
            "(exchange, basket, spread, best-of, rainbow)."
        ),
    ),
    "cos_ctmc": MethodSpec(
        requires_cf=True,
        requires_markov_state=True,
        supports_products=frozenset({"bermudan", "american", "barrier"}),
        supports_exercise=frozenset({"european", "bermudan", "american"}),
        supports_path_dependent=True,
        notes=(
            "Stochastic-volatility exotics (Cui, Kirkby & Nguyen 2018 hybrid): the "
            "variance becomes a CTMC on a sqrt(v) grid, the decorrelated log-price is "
            "handled by the Fang-Oosterlee COS recursion with one coefficient vector per "
            "variance state. Bermudans, Americans (Richardson in the exercise dates) and "
            "discretely monitored barriers for heston, bates and regime_switching (exact "
            "for the last). Extrapolated in the number of states."
        ),
    ),
    "fourier_2d": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"exchange", "spread", "best_of", "rainbow"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "Two-asset Fourier pricer on the joint CF (Hurd & Zhou 2010): spreads by "
            "the 2-D Gamma-function transform, calls on the minimum by their own 2-D "
            "transform, exchange options and vanillas in 1-D, the rest by static "
            "replication and parity. Models: bsm (with the product's sigma2 and rho), "
            "bsm2d, vg2d and heston2d."
        ),
    ),
    "cos_bermudan": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"bermudan"}),
        supports_exercise=frozenset({"european", "bermudan"}),
        supports_path_dependent=False,
        notes=(
            "COS Bermudan via Fang & Oosterlee (2009) backward induction. "
            "Implemented for supported 1-D Levy models; stochastic-volatility "
            "extensions remain out of scope."
        ),
    ),
    "cos_american": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"american"}),
        supports_exercise=frozenset({"american"}),
        supports_path_dependent=False,
        notes=(
            "American options for 1-D Levy models by 4-point Richardson "
            "extrapolation of FO2009 COS Bermudans (Fang & Oosterlee 2009, "
            "section 5)."
        ),
    ),
    "proj": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"european", "bermudan"}),
        supports_exercise=frozenset({"european", "bermudan"}),
        supports_path_dependent=False,
        notes=(
            "PROJ / Frame Projection (Kirkby 2015, 2017). Real B-spline frame "
            "projection (Haar/linear/quadratic/cubic) for European vanilla "
            "calls/puts on CF-equipped Lévy models, validated against COS to "
            "~1e-7. Bermudan puts on a uniform monitoring grid are priced via "
            "the PROJ Toeplitz-FFT recursion (proj_bermudan_put) for the same "
            "1-D Lévy family; barrier and Asian extensions via proj_barrier and proj_asian."
        ),
    ),
    "proj_barrier": MethodSpec(
        requires_cf=True,
        supports_products=frozenset({"barrier"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "PROJ single-barrier pricer (Kirkby 2015) for 1-D Lévy models. "
            "All four barrier types (down-out, up-out, down-in, up-in) for "
            "calls and puts via backward induction with barrier absorption. "
            "Supports the 1-D Levy model family (bsm, vg, cgmy, nig, kou, "
            "merton_jd, bilateral_gamma, generalized_hyperbolic, fmls, meixner)."
        ),
    ),
    "proj_asian": MethodSpec(
        requires_cf=True,
        requires_simulation=False,
        supports_products=frozenset({"asian"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Deprecated alias: routes to the exact ASCOS arithmetic Asian "
            "engine (same as method='asian_cos'), not the older MC-with-"
            "control-variate implementation. Kept for backward compatibility."
        ),
    ),
    # ── Non-CF baseline / Markov-state methods (implemented) ──────────────
    "pde_fd": MethodSpec(
        requires_cf=False,
        requires_markov_state=True,
        supports_products=frozenset({"european", "american"}),
        supports_exercise=frozenset({"european", "american"}),
        supports_path_dependent=False,
        notes=(
            "Crank-Nicolson finite-difference PDE. Requires a Markov-state "
            "model (BSM or 1-D diffusion). "
            "American via free-boundary / PSOR."
        ),
    ),
    "lattice": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"european", "american"}),
        supports_exercise=frozenset({"european", "american"}),
        supports_path_dependent=False,
        notes=(
            "Binomial / trinomial tree (CRR, Jarrow-Rudd). "
            "American exercise via backward induction. "
            "BSM and simple local-vol only."
        ),
    ),
    "ctmc": MethodSpec(
        requires_cf=False,
        requires_markov_state=True,
        supports_products=frozenset({"european", "american"}),
        supports_exercise=frozenset({"european", "american"}),
        supports_path_dependent=False,
        notes=(
            "Continuous-time Markov chain approximation (Mijatovic-Pistorius / "
            "Lo-Skindilias generator): European vanillas via one matrix "
            "exponential, Americans via Bermudan time-stepping. Constant or "
            "local (state-dependent) volatility. Not a route for barrier or "
            "Bermudan products (use method='cos_ctmc' for those)."
        ),
    ),
    "double_barrier_bsm": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"double_barrier"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes=(
            "Closed-form BSM double-barrier eigenfunction expansion "
            "(Kunitomo-Ikeda 1992) for zero-rebate double knock-out or "
            "knock-in corridors. BSM model only."
        ),
    ),
    "parisian_mc": MethodSpec(
        requires_cf=False,
        requires_simulation=True,
        supports_products=frozenset({"parisian"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=True,
        notes="Monte Carlo pricer for discretely monitored Parisian barrier options. BSM model only.",
    ),
    "geske": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"compound"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes=(
            "Closed-form BSM compound-option pricer (Geske 1979 / Haug 2007) "
            "via the bivariate normal CDF. BSM model only."
        ),
    ),
    "analytic": MethodSpec(
        requires_cf=False,
        supports_products=frozenset({"compound"}),
        supports_exercise=frozenset({"european"}),
        supports_path_dependent=False,
        notes="Alias for method='geske'; same closed-form compound-option pricer. BSM model only.",
    ),
}


# ---------------------------------------------------------------------------
# Model-capability hints
# ---------------------------------------------------------------------------

# Models with one-dimensional Lévy log-price process — eligible for
# standard COS Bermudan backward induction.
_LEVY_1D_MODELS = {
    "bsm",
    "vg",
    "cgmy",
    "nig",
    "kou",
    "merton_jd",
    "bilateral_gamma",
    "generalized_hyperbolic",
    "fmls",
    "meixner",
}

# Models with stochastic volatility — COS Bermudan requires 2-D extension.
_SV_MODELS = {
    "heston",
    "ousv",
    "sv32",
    "sv42",
    "bns",
    "affine",
    "time_changed_levy",
    "lifted_heston",
    "rough_heston",
    "garch_wmw2012",
    "double_heston",
    "vgsa",
}

# Jump-diffusion models that layer jumps on a SV base
_SVJD_MODELS = {
    "bates",
    "heston_kou",
    "heston_cgmy",
}


def explain_capability(
    model: str,
    product: str,
    method: str,
) -> str:
    """Return a human-readable explanation of whether (model, product, method) is supported.

    Parameters
    ----------
    model : str
        Model registry key (e.g. ``"heston"``).
    product : str
        Product type string (e.g. ``"asian"``).
    method : str
        Method key (e.g. ``"cos"``).

    Returns
    -------
    str
        ``"Supported: ..."`` or ``"Not supported: ..."`` with a reason and
        suggested alternative where applicable.
    """
    from foureng.models.registry import MODEL_REGISTRY  # avoid circular at import time

    # --- registry checks ---
    if method not in METHOD_REGISTRY:
        known = sorted(METHOD_REGISTRY)
        return (
            f"Not supported: method={method!r} is not in the method registry. "
            f"Known methods: {known}."
        )

    from foureng.models.joint import JOINT_MODELS

    if model in JOINT_MODELS:
        if method != "fourier_2d":
            return (
                f"Not supported: model={model!r} is a two-asset model; price it with "
                "method='fourier_2d'."
            )
    elif model not in MODEL_REGISTRY:
        return f"Not supported: model={model!r} is not in the model registry."

    spec = METHOD_REGISTRY[method]

    # --- product check ---
    if product not in spec.supports_products:
        supported = sorted(spec.supports_products)
        hint = _product_hint(model, product, method)
        return (
            f"Not supported: method={method!r} does not support product_type={product!r}. "
            f"Supported products for this method: {supported}. {hint}"
        )

    # --- model-specific restrictions ---
    restriction = _model_restriction(model, product, method)
    if restriction:
        return f"Not supported: {restriction}"

    # --- success ---
    notes = spec.notes or f"method={method!r} supports product={product!r}."
    return f"Supported: {notes}"


def _product_hint(model: str, product: str, method: str) -> str:
    """Return a suggested alternative for an unsupported (product, method) pair."""
    hints: dict[str, str] = {
        "asian": (
            "Asian arithmetic payoff is path-dependent; COS implementation "
            "currently handles terminal-payoff transforms only. "
            "Use `asian_cos` (1-D Levy), `asian_cf` (geometric, Levy), `asian_bsm` "
            "(BSM geometric closed-form), or `asian_mc`."
        ),
        "barrier": (
            "Barrier monitoring requires path knowledge between payoff dates. "
            "Use `barrier_bsm` (BSM closed-form), `hilbert_barrier` or `proj_barrier` "
            "(1-D Levy), `cos_ctmc` (heston, bates, regime_switching), or `monte_carlo`."
        ),
        "lookback": (
            "Lookback payoff is path-dependent. "
            "Use `lookback_bsm` (BSM closed-form), `hilbert_lookback` (1-D Levy), or `lookback_mc`."
        ),
        "bermudan": (
            "Bermudan early-exercise requires backward induction. "
            "Use `cos_bermudan` (1-D Levy models), `cos_ctmc` (heston, bates, "
            "regime_switching), `proj` (1-D Levy puts), `conv` (1-D Levy calls/puts), "
            "or `monte_carlo`."
        ),
        "american": (
            "American exercise requires backward induction. Use `cos_american` "
            "(1-D Levy), `cos_ctmc` (heston, bates, regime_switching), `lattice`, "
            "`pde_fd`, `ctmc`, or `monte_carlo` (all BSM only except cos_american/cos_ctmc)."
        ),
        "variance_swap": (
            "Variance swap payoff is path-dependent. "
            "Use `variance_levy_analytic` (Levy), `variance_analytic_bsm` (BSM), or `variance_mc`."
        ),
        "variance_option": ("Variance option payoff is path-dependent. Use `variance_mc`."),
        "cliquet": (
            "Cliquet payoff is path-dependent across reset periods. "
            "Use `cliquet_cf` (Levy, locally collared) or `cliquet_mc`."
        ),
        "exchange": "Use `fourier_2d`, `multi_asset_mc` or the Margrabe closed-form.",
        "basket": "Use `multi_asset_mc` or log-normal basket approximation.",
        "spread": "Use `fourier_2d`, `multi_asset_mc` or the Kirk approximation.",
        "best_of": "Use `fourier_2d` (two assets) or `multi_asset_mc`.",
        "rainbow": "Use `fourier_2d` or `multi_asset_mc`.",
        "digital": (
            "Cash-or-nothing / asset-or-nothing digital. "
            "Use `cos_digital` (COS extended payoff) or `digital_bsm` (BSM closed-form)."
        ),
    }
    return hints.get(product, f"Consult the capability matrix for product={product!r}.")


def _model_restriction(model: str, product: str, method: str) -> str:
    """Return a restriction string if a model-specific limitation applies, else ''."""
    if method in {"cos_bermudan", "cos_american"}:
        if model in _SV_MODELS:
            return (
                f"model={model!r} is a stochastic-volatility model; the standard "
                "COS Bermudan backward induction (Fang & Oosterlee 2009) handles "
                "only one-dimensional Markov states. Use method='cos_ctmc' "
                "(heston, bates, regime_switching)."
            )
        if model in _SVJD_MODELS:
            return (
                f"model={model!r} combines stochastic volatility with jumps; "
                "the 1-D COS Bermudan does not apply. Use method='cos_ctmc' for "
                "bates, or Monte Carlo."
            )
    if method == "cos_ctmc":
        from foureng.pricers.cos_ctmc import CTMC_MODELS

        if model not in CTMC_MODELS:
            return (
                f"method='cos_ctmc' supports {list(CTMC_MODELS)}; model={model!r} "
                "has no variance chain here."
            )

    if method == "pyfeng_fft":
        from foureng.models.registry import MODEL_REGISTRY

        if model in MODEL_REGISTRY and not MODEL_REGISTRY[model].pyfeng_fft:
            return (
                f"model={model!r} is not backed by a PyFENG FFT pricer. "
                f"Use 'cos', 'cos_improved', 'frft', or 'carr_madan'."
            )

    # Methods restricted to the 1-D Levy family in cos_bermudan._SUPPORTED_MODELS
    # (bsm, vg, cgmy, nig, kou, merton_jd, bilateral_gamma, generalized_hyperbolic,
    # fmls, meixner). 'proj' and 'conv' Europeans work for every CF-equipped model;
    # only their Bermudan routes are Levy-only (i.i.d. increments), so those are
    # gated here on product=='bermudan'.
    _levy_l10_methods = {
        "hilbert_barrier",
        "hilbert_lookback",
        "proj_barrier",
        "proj_double_barrier",
        "proj_asian",
        "proj_step",
        "proj_swing",
        "asian_cos",
        "cos_bermudan",
        "cos_american",
    }
    if method in _levy_l10_methods or (method in {"proj", "conv"} and product == "bermudan"):
        from foureng.pricers.cos_bermudan import _SUPPORTED_MODELS as _levy_l10_models

        if model not in _levy_l10_models:
            return (
                f"method={method!r} supports the 1-D Levy model family "
                f"{sorted(_levy_l10_models)}; model={model!r} is not one of them."
            )

    # Methods restricted to the smaller 8-model Levy family (LEVY_*_MODELS in
    # their own pricer modules): bsm, kou, merton_jd, vg, nig, cgmy, meixner,
    # bilateral_gamma.
    if method == "asian_cf":
        from foureng.pricers.geometric_asian import LEVY_GEOMETRIC_ASIAN_MODELS

        if model not in LEVY_GEOMETRIC_ASIAN_MODELS:
            return (
                f"method='asian_cf' supports {sorted(LEVY_GEOMETRIC_ASIAN_MODELS)}; "
                f"model={model!r} is not one of them."
            )
    if method == "forward_start_cf":
        from foureng.pricers.forward_start import (
            LEVY_FORWARD_START_MODELS,
            SV_FORWARD_START_MODELS,
        )

        allowed = LEVY_FORWARD_START_MODELS | SV_FORWARD_START_MODELS
        if model not in allowed:
            return f"method='forward_start_cf' supports {sorted(allowed)}; model={model!r} is not one of them."
    if method == "cliquet_cf":
        from foureng.pricers.cliquet import LEVY_CLIQUET_MODELS, SV_CLIQUET_MODELS

        allowed = LEVY_CLIQUET_MODELS | SV_CLIQUET_MODELS
        if model not in allowed:
            return (
                f"method='cliquet_cf' supports {sorted(allowed)}; "
                f"model={model!r} is not one of them (multiplicative payoffs are "
                "additionally unsupported under heston/bates -- additive only)."
            )
    if method == "fader_cf":
        from foureng.pricers.fader import LEVY_FADER_MODELS

        if model not in LEVY_FADER_MODELS:
            return (
                f"method='fader_cf' supports {sorted(LEVY_FADER_MODELS)}; "
                f"model={model!r} is not one of them."
            )
    if method == "variance_levy_analytic":
        from foureng.analytics.levy_variance import LEVY_VARIANCE_MODELS

        if model not in LEVY_VARIANCE_MODELS:
            return (
                f"method='variance_levy_analytic' supports {sorted(LEVY_VARIANCE_MODELS)}; "
                f"model={model!r} is not one of them."
            )

    if method == "mellin":
        from foureng.pricers.mellin import MELLIN_SUPPORTED_MODELS

        if model not in MELLIN_SUPPORTED_MODELS:
            return (
                f"method='mellin' supports {sorted(MELLIN_SUPPORTED_MODELS)}; "
                f"model={model!r} is not one of them."
            )

    if method in {
        "barrier_bsm",
        "digital_bsm",
        "asian_bsm",
        "asian_mc",
        "double_barrier_mc",
        "double_barrier_bsm",
        "forward_start_bsm",
        "monte_carlo",
        "exchange_bsm",
        "spread_bsm",
        "lookback_bsm",
        "lookback_mc",
        "variance_analytic_bsm",
        "variance_mc",
        "cliquet_mc",
        "multi_asset_mc",
        "parisian_mc",
        "geske",
        "analytic",
    }:
        if model != "bsm":
            return f"method={method!r} is currently implemented only for model='bsm'."

    return ""
