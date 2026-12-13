"""Bates (1996) SV + lognormal-jump model  -  SVJ.

Bates = Heston diffusion + Merton (1976) compound-Poisson jumps with
log-normal jump sizes, all under the project's log-forward convention
``X_T = log(S_T/F_0)``. The CF factorises:

    phi_B(u) = phi_H(u) * phi_jump(u)

where ``phi_H`` is Heston's CF (PyFENG-backed via :mod:`.heston`) and
``phi_jump`` is the usual martingale-corrected compound-Poisson factor
 -  the same pattern already used for Kou in :mod:`.kou`.

References
----------
* Bates, D. (1996), "Jumps and Stochastic Volatility: Exchange Rate
  Processes Implicit in Deutsche Mark Options".
* Merton, R. (1976), "Option pricing when underlying stock returns are
  discontinuous".
* Fang & Oosterlee (2008) for the COS truncation rule this cumulants
  function feeds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import ForwardSpec, ModelSpec
from .heston import HestonParams, heston_cf, heston_cumulants


@dataclass(frozen=True)
class BatesParams(ModelSpec):
    """Bates (SVJ) parameters  -  Heston block + log-normal jump block.

    Heston block
    ------------
    ``kappa, theta, nu, rho, v0``  -  same meaning as :class:`HestonParams`.
    Feller condition: ``2*kappa*theta >= nu^2``.

    Jump block (Merton, 1976)
    -------------------------
    ``lam_j`` : Poisson intensity (jumps per unit time).
    ``mu_j``  : mean of the log-jump size.
    ``sigma_j`` : std. dev. of the log-jump size.

    The jump-size variable is ``Y ~ Normal(mu_j, sigma_j^2)`` and the
    martingale correction ``omega_j = -lam_j * zeta`` with
    ``zeta = exp(mu_j + 0.5*sigma_j^2) - 1`` is applied inside
    :func:`bates_cf` / :func:`bates_cumulants`.
    """

    # Heston part
    kappa: float
    theta: float
    nu: float
    rho: float
    v0: float
    # Jump part
    lam_j: float
    mu_j: float
    sigma_j: float

    def __init__(
        self,
        kappa: float,
        theta: float,
        nu: float,
        rho: float,
        v0: float,
        lam_j: float,
        mu_j: float,
        sigma_j: float,
    ):
        if not (np.isfinite(kappa) and kappa > 0):
            raise ValueError(f"BatesParams: kappa must be > 0; got {kappa}")
        if not (np.isfinite(theta) and theta > 0):
            raise ValueError(f"BatesParams: theta must be > 0; got {theta}")
        if not (np.isfinite(nu) and nu >= 0):
            raise ValueError(f"BatesParams: nu must be >= 0; got {nu}")
        if not (np.isfinite(rho) and -1.0 < rho < 1.0):
            raise ValueError(f"BatesParams: rho must be in (-1, 1); got {rho}")
        if not (np.isfinite(v0) and v0 > 0):
            raise ValueError(f"BatesParams: v0 must be > 0; got {v0}")
        if not (np.isfinite(lam_j) and lam_j >= 0):
            raise ValueError(f"BatesParams: lam_j must be >= 0; got {lam_j}")
        if not np.isfinite(mu_j):
            raise ValueError(f"BatesParams: mu_j must be finite; got {mu_j}")
        if not (np.isfinite(sigma_j) and sigma_j >= 0):
            raise ValueError(f"BatesParams: sigma_j must be >= 0; got {sigma_j}")
        object.__setattr__(self, "name", "bates")
        object.__setattr__(self, "kappa", kappa)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "nu", nu)
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "v0", v0)
        object.__setattr__(self, "lam_j", lam_j)
        object.__setattr__(self, "mu_j", mu_j)
        object.__setattr__(self, "sigma_j", sigma_j)

    @property
    def heston_params(self) -> HestonParams:
        """View of the Heston block for reuse by :func:`heston_cf` etc."""
        return HestonParams(
            kappa=self.kappa,
            theta=self.theta,
            nu=self.nu,
            rho=self.rho,
            v0=self.v0,
        )


# ---------------------------------------------------------------------------
# Characteristic function
# ---------------------------------------------------------------------------


def bates_jump_log_cf(u: np.ndarray, T: float, p: BatesParams) -> np.ndarray:
    """Log of the Merton-style compound-Poisson jump factor over horizon T.

        zeta        = exp(mu_j + 0.5*sigma_j^2) - 1,
        omega_j     = -lam_j * zeta,
        phi_Y(u)    = exp(i*u*mu_j - 0.5*sigma_j^2*u^2),
        log phi_jump(u) = T * ( i*u*omega_j + lam_j*(phi_Y(u) - 1) ).

    The compensator makes the jump block itself a martingale contribution,
    independent of the horizon over which it is applied  -  reused as-is by
    :func:`bates_cf` (horizon ``fwd.T``) and by
    :func:`foureng.models.forward_cf.forward_log_return_cf` (horizon
    ``tau``, the period length, since jumps are independent of the CIR
    variance path).
    """
    u_c = np.asarray(u, dtype=np.complex128)
    # Use expm1 to avoid cancellation when mu_j + 0.5*sig_j^2 is close to 0.
    lam_j, mu_j, sig_j = p.lam_j, p.mu_j, p.sigma_j
    zeta = np.expm1(mu_j + 0.5 * sig_j * sig_j)
    omega_j = -lam_j * zeta
    phi_Y = np.exp(1j * u_c * mu_j - 0.5 * sig_j * sig_j * u_c * u_c)
    return T * (1j * u_c * omega_j + lam_j * (phi_Y - 1.0))


def bates_cf(u: np.ndarray, fwd: ForwardSpec, p: BatesParams) -> np.ndarray:
    """Bates CF of X_T = log(S_T/F_0).

        phi_B(u) = phi_H(u) * phi_jump(u)

    with ``phi_H(u)`` the PyFENG-backed Heston CF and ``phi_jump(u)`` from
    :func:`bates_jump_log_cf`. The compensator makes ``E[exp(X_T)] = 1`` so
    ``F_0`` remains the martingale of the discounted price, consistent with
    every other CF in this project.
    """
    u_c = np.asarray(u, dtype=np.complex128)

    # Continuous part  -  delegates to PyFENG via heston_cf.
    phi_H = heston_cf(u_c, fwd, p.heston_params)
    phi_jump = np.exp(bates_jump_log_cf(u_c, fwd.T, p))

    return phi_H * phi_jump


# ---------------------------------------------------------------------------
# Cumulants (independent components → cumulants add)
# ---------------------------------------------------------------------------


def bates_cumulants(fwd: ForwardSpec, p: BatesParams) -> tuple[float, float, float]:
    """Cumulants (c1, c2, c4) of X_T under Bates.

    Heston and jump contributions are independent, so cumulants add:

        c_n^B = c_n^H + c_n^jump.

    Compound-Poisson contribution with Y ~ Normal(mu_j, sigma_j^2):

        E[Y]    = mu_j
        E[Y^2]  = mu_j^2 + sigma_j^2
        E[Y^4]  = mu_j^4 + 6*mu_j^2*sigma_j^2 + 3*sigma_j^4

        c1_j = lam_j * T * (mu_j - zeta)       [includes omega_j drift]
        c2_j = lam_j * T * E[Y^2]
        c4_j = lam_j * T * E[Y^4].

    The Heston block is handed off to :func:`heston_cumulants`, which
    estimates c1, c2 and c4 numerically from the CF by Cauchy contour
    integration (see :func:`foureng.utils.cumulants.cumulants_from_cf`).
    """
    T = fwd.T
    lam_j, mu_j, sig_j = p.lam_j, p.mu_j, p.sigma_j

    # Diffusion cumulants from the Heston CF (shared convention).
    c1_H, c2_H, c4_H = heston_cumulants(fwd, p.heston_params)

    # Jump raw moments and compensator.
    # Use expm1 to avoid cancellation when mu_j + 0.5*sig_j^2 is close to 0.
    zeta = float(np.expm1(mu_j + 0.5 * sig_j * sig_j))
    EY2 = mu_j * mu_j + sig_j * sig_j
    EY4 = mu_j**4 + 6.0 * mu_j * mu_j * sig_j * sig_j + 3.0 * sig_j**4

    c1_j = lam_j * T * (mu_j - zeta)
    c2_j = lam_j * T * EY2
    c4_j = lam_j * T * EY4

    return float(c1_H + c1_j), float(c2_H + c2_j), float(c4_H + c4_j)
