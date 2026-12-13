"""Forward-return characteristic function for Heston and Bates.

Under a Levy model the return over a future period ``[t1, t1+tau]`` is
independent of the past, so a forward-start payoff factorizes exactly (see
:mod:`foureng.pricers.forward_start`). Under Heston the increment is not
independent of history, but its conditional CF given ``v(t1)`` is the usual
Heston CF over the remaining tenor ``tau``, and ``v(t1)`` has a known
marginal law: the CIR transition density started at ``v0`` is a scaled
noncentral chi-square (Cox, Ingersoll & Ross 1985). Averaging the Heston CF
over that law gives the forward CF in closed form (Kruse & Nogel 2005).

Write the Heston CF over a horizon ``tau`` as ``phi(u; tau) = exp(A(u,tau) +
B(u,tau) v)`` for variance started at ``v`` (the little-trap Riccati
solution already used by :func:`foureng.models.heston.heston_riccati_cd`,
``C = A``, ``D = B``). Since jumps in Bates are independent of the variance
path, conditioning on ``v(t1)`` gives

    E[exp(i u X_tau) | v(t1)] = exp(A(u,tau) + B(u,tau) v(t1)) * phi_jump(u,tau),

and taking expectations over the CIR marginal law of ``v(t1)``,

    phi_fwd(u) = exp(A(u,tau)) * E[exp(B(u,tau) v(t1))] * phi_jump(u,tau)
               = exp(A(u,tau)) * M_v(t1)(B(u,tau)) * phi_jump(u,tau),

where ``M_v(t1)`` is the CIR moment generating function

    M_v(t1)(s) = E[exp(s v(t1))] = (1 - 2 c s)^(-d/2) exp(lambda c s / (1 - 2 c s)),
    c = nu^2 (1 - e^{-kappa t1}) / (4 kappa),
    d = 4 kappa theta / nu^2,
    lambda = v0 e^{-kappa t1} / c.

At ``t1 = 0``, ``v(t1) = v0`` deterministically and ``phi_fwd`` reduces to
the ordinary Heston/Bates CF over ``tau`` exactly. This module returns the
CF of the *forward* log-return ``log(S_{t1+tau} / F_{t1,t1+tau})``, so it is
already martingale-normalised (``phi_fwd(-i) = 1``) and can be fed to any
European engine that only needs an arbitrary CF (COS, contour, sinc, ...).
This plain ``phi_fwd`` is exactly what a per-period cliquet return needs:
``E[clip(R_k)]`` is a function of the ratio ``S_{t_k}/S_{t_{k-1}}`` alone, so
by the strong Markov property it equals the unconditional expectation of a
function of ``v(t_{k-1})`` under its own (untwisted) marginal law -- no
extra correction, and validated numerically against a bias-free
"exact-variance" conditional Monte Carlo (see tests) to within a fraction
of a standard error.

Pricing an actual forward-*start option* needs something different, and
this is the subtlety Kruse & Nogel (2005) resolve: the payoff carries an
extra factor of ``S_t1`` itself (from ``K = alpha S_t1``), and ``S_t1`` is
correlated with ``v(t1)`` whenever ``rho != 0`` (the leverage effect), so
``E[S_t1 * h(v(t1))] != E[S_t1] * E[h(v(t1))]`` in general -- averaging the
conditional CF over the *plain* marginal law of ``v(t1)`` silently prices
the wrong claim (confirmed numerically: for rho=-0.6 the naive average
missed a bias-free conditional-MC reference by dozens of standard errors).
The fix is a change of numeraire to the "share measure" with
``dQ^S/dQ|_{F_t1} = S_t1 e^{-(r-q) t1} / S0``: under ``Q^S``, Girsanov shifts
the variance drift by ``rho * nu * v``, so ``v(t1)`` is still CIR but with
``kappa`` replaced by ``kappa_S = kappa - rho * nu`` (and ``theta_S = kappa
theta / kappa_S`` to keep ``kappa theta`` -- the CIR mean level times speed
-- unchanged). Dynamics *after* t1 are untouched by this F_t1-measurable
change of measure, so the tau-leg CF (and, for Bates, its jump factor,
independent of the diffusion) stays exactly as above. This gives

    V0 = S0 e^{-q t1} * E^{Q^S}[C(v(t1), tau; alpha)]
       = S0 e^{-q t1} * EuropeanPrice(unit spot, K=alpha, phi=phi_fwd_weighted),
    phi_fwd_weighted(u) = exp(A(u,tau)) * M^{kappa_S,theta_S}_v(t1)(B(u,tau)) * phi_jump(u,tau),

i.e. the same formula with the *twisted* CIR parameters feeding the MGF.
:func:`forward_log_return_cf` computes this with ``weighted=True``, used by
:mod:`foureng.pricers.forward_start`; :mod:`foureng.pricers.cliquet` uses
``weighted=False`` (the default).

References
----------
Kruse, S. & Nogel, U. (2005). On the pricing of forward starting options in
Heston's model on stochastic volatility. *Finance and Stochastics*, 9(2),
233-250.

Cox, J.C., Ingersoll, J.E. & Ross, S.A. (1985). A theory of the term
structure of interest rates. *Econometrica*, 53(2), 385-407.
"""

from __future__ import annotations

import numpy as np

from .bates import BatesParams, bates_jump_log_cf
from .heston import HestonParams, heston_riccati_cd

#: Stochastic-volatility models with a closed-form forward/period CF via the
#: CIR-variance averaging trick above.
SV_FORWARD_MODELS = frozenset({"heston", "bates"})


def _cir_variance_mgf(
    s: np.ndarray, t1: float, kappa: float, kappa_theta: float, nu: float, v0: float
) -> np.ndarray:
    """``E[exp(s * v_t1)]`` for a CIR process started at ``v0``.

    ``v_t1 = c * X`` with ``X`` a noncentral chi-square(d, lambda), so
    ``E[exp(s v_t1)] = E[exp((c s) X)] = (1 - 2 c s)^(-d/2) exp(lambda c s /
    (1 - 2 c s))``. At ``t1 = 0``, ``v_t1 = v0`` deterministically.

    The drift enters as ``kappa`` and the product ``kappa * theta``, so the
    share-measure twist (which can make ``kappa`` zero or negative while
    keeping ``kappa * theta``) needs no division by ``kappa``. As ``kappa ->
    0`` the scale ``c`` tends to ``nu^2 t1 / 4``.
    """
    s = np.asarray(s, dtype=np.complex128)
    if t1 <= 0.0:
        return np.exp(s * v0)
    kt = kappa * t1
    # (1 - e^{-kappa t}) / kappa, continuous through kappa = 0.
    growth = t1 if abs(kt) < 1e-12 else -np.expm1(-kt) / kappa
    c = nu * nu * growth / 4.0
    d = 4.0 * kappa_theta / (nu * nu)
    lam = v0 * np.exp(-kt) / c
    one_minus_2cs = 1.0 - 2.0 * c * s
    return one_minus_2cs ** (-0.5 * d) * np.exp(lam * c * s / one_minus_2cs)


def forward_log_return_cf(
    model: str, u: np.ndarray, t1: float, tau: float, params, *, weighted: bool = False
) -> np.ndarray:
    """CF of the forward log-return ``log(S_{t1+tau}/F_{t1,t1+tau})``.

    Parameters
    ----------
    model :
        ``"heston"`` or ``"bates"``.
    u :
        Frequency grid (real or complex).
    t1 :
        Strike-setting / period-start date (>= 0).
    tau :
        Remaining tenor / period length (> 0).
    params :
        :class:`~foureng.models.heston.HestonParams` or
        :class:`~foureng.models.bates.BatesParams`.
    weighted :
        ``False`` (default) gives the plain unconditional CF of the ratio
        ``S_{t1+tau}/S_t1`` -- what a cliquet period needs. ``True`` gives
        the share-measure-weighted version needed for
        ``E[S_t1 * h(v(t1))]``-type expectations -- what pricing an actual
        forward-start *option* needs, since its payoff carries an extra
        factor of ``S_t1`` from the strike ``K = alpha S_t1`` (see module
        docstring). The two agree whenever ``rho == 0`` or ``t1 == 0``.

    Returns
    -------
    np.ndarray
        Complex CF, same shape as ``u``. Martingale-normalised:
        ``phi(-i) = 1`` in both cases.
    """
    if model not in SV_FORWARD_MODELS:
        raise ValueError(
            f"forward_log_return_cf: model {model!r} is not supported; "
            f"choose from {sorted(SV_FORWARD_MODELS)}"
        )
    if t1 < 0.0:
        raise ValueError(f"forward_log_return_cf: t1 must be >= 0, got {t1}")
    if tau <= 0.0:
        raise ValueError(f"forward_log_return_cf: tau must be > 0, got {tau}")

    hp: HestonParams = params.heston_params if model == "bates" else params
    u_c = np.asarray(u, dtype=np.complex128)

    C, D = heston_riccati_cd(u_c, float(tau), hp)
    if weighted and t1 > 0.0:
        # Share-measure twist: kappa -> kappa - rho*nu with kappa*theta
        # unchanged, so only kappa and kappa*theta are passed on (kappa_S may
        # be zero or negative). See the module docstring for the derivation.
        kappa_s = hp.kappa - hp.rho * hp.nu
    else:
        kappa_s = hp.kappa
    mgf = _cir_variance_mgf(D, float(t1), kappa_s, hp.kappa * hp.theta, hp.nu, hp.v0)
    phi = np.exp(C) * mgf

    if model == "bates":
        p: BatesParams = params
        phi = phi * np.exp(bates_jump_log_cf(u_c, float(tau), p))

    return phi


__all__ = ["SV_FORWARD_MODELS", "forward_log_return_cf"]
