from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FFTGrid:
    """Carr-Madan FFT grid. Nyquist binds eta and lam: eta*lam = 2*pi/N.

    Parameters
    ----------
    N : int
        Number of FFT points (power of 2 recommended, e.g. 4096).
    eta : float
        Frequency-domain step size. Smaller eta → finer frequency resolution
        but coarser log-strike spacing (lam = 2π / (N·η)).
    alpha : float
        Carr-Madan dampening exponent. Requires E[S_T^{alpha+1}] < ∞.
        The standard choice **alpha = 1.5** (from CM1999) is valid for
        BSM, Heston, VG, and most common models at typical maturities.
        For Kou, the hard upper bound is alpha < eta1 - 1; for VG it
        depends on the parametrisation. Use
        :func:`~foureng.utils.validity.check_alpha` to verify.
    """

    N: int
    eta: float
    alpha: float

    def u(self) -> np.ndarray:
        return np.arange(self.N) * self.eta

    @property
    def lam(self) -> float:
        return 2.0 * np.pi / (self.N * self.eta)

    @property
    def b(self) -> float:
        """Half-width of the log-strike grid, centered at k0."""
        return self.N * self.lam / 2.0

    def k_grid(self, k0: float = 0.0) -> np.ndarray:
        """Log-strike grid centered at k0. Spacing = lam."""
        return (k0 - self.b) + np.arange(self.N) * self.lam


@dataclass(frozen=True)
class FRFTGrid:
    """Fractional FFT grid  -  eta (freq step) and lam (log-strike step) independent.

    Unlike :class:`FFTGrid`, the Nyquist constraint does not bind here:
    eta and lam are chosen freely, and the FRFT fraction
    ``zeta = eta·lam / (2π)`` need not equal ``1/N``. This decoupling
    lets you tune frequency resolution and strike spacing independently.

    Parameters
    ----------
    N : int
        Number of FRFT points (power of 2 recommended).
    eta : float
        Frequency-domain step size (same role as in :class:`FFTGrid`).
    lam : float
        Log-strike grid spacing. Choose independently of eta.
    alpha : float
        Dampening exponent  -  same meaning and default guidance as in
        :class:`FFTGrid`. The standard choice **alpha = 1.5** works for
        most models; see :func:`~foureng.utils.validity.check_alpha`.
    """

    N: int
    eta: float
    lam: float
    alpha: float

    def u(self) -> np.ndarray:
        return np.arange(self.N) * self.eta

    @property
    def zeta(self) -> float:
        """FRFT fraction: zeta = eta * lam / (2*pi)."""
        return self.eta * self.lam / (2.0 * np.pi)

    def k_grid(self, k0: float = 0.0) -> np.ndarray:
        return (k0 - self.N * self.lam / 2.0) + np.arange(self.N) * self.lam


@dataclass(frozen=True)
class GilPelaezGrid:
    """Fourier-inversion grid for the Gil-Pelaez European pricer (``method="gil_pelaez"``).

    Trapezoid-rule quadrature over two one-dimensional Gil-Pelaez inversions
    (the share and cash probabilities).  ``N`` controls the number of
    positive frequency nodes and ``u_max`` the integration cutoff.

    This class was previously named ``CONVGrid``; that name is kept as a
    deprecated alias (see :data:`CONVGrid`) since ``method="conv"`` now names
    the true CONV method of Lord, Fang, Bervoets & Oosterlee (2008), which
    uses :class:`ConvLordGrid` instead.
    """

    N: int = 4096
    u_max: float = 200.0

    def u(self) -> np.ndarray:
        if self.N < 2:
            raise ValueError("GilPelaezGrid: N must be at least 2")
        if self.u_max <= 0.0:
            raise ValueError("GilPelaezGrid: u_max must be > 0")
        return np.linspace(1e-10, self.u_max, self.N)


# Deprecated alias: ``method="conv"`` used to be this probability-inversion
# grid; the name now belongs to the true CONV method (Lord et al. 2008) and
# this class lives on as ``GilPelaezGrid`` for ``method="gil_pelaez"``.
CONVGrid = GilPelaezGrid


@dataclass(frozen=True)
class ConvLordGrid:
    """Uniform grid for the true CONV method (Lord, Fang, Bervoets & Oosterlee 2008).

    The state variable is ``x = log(S_t / F_t)`` on the uniform, periodic FFT
    domain ``x_j = a + j*dx`` for ``j = 0, ..., N-1`` with ``dx = (b-a)/N``.
    The conjugate frequency grid follows the Nyquist relation ``dx*du =
    2*pi/N`` (``u = 2*pi*fftfreq(N, dx)``, wrapped to ``[-pi/dx, pi/dx)`` the
    way ``numpy.fft`` expects it).

    Parameters
    ----------
    N : int
        FFT grid size (a power of two is fastest).
    a, b : float
        Domain bounds for ``x``; sized from the model cumulants at maturity
        by :func:`~foureng.pricers.conv_lord.conv_lord_auto_grid`.
    alpha : float
        Damping magnitude (Lord et al. 2008, section 3). The pricer applies
        the sign from ``cp`` (``+alpha`` for calls, whose payoff grows like
        ``e^x``; ``-alpha`` for puts, whose payoff is bounded but does not
        decay towards ``x -> -inf`` without damping).
    """

    N: int = 4096
    a: float = -2.5
    b: float = 2.5
    alpha: float = 1.5

    @property
    def dx(self) -> float:
        if self.N < 2:
            raise ValueError("ConvLordGrid: N must be at least 2")
        if self.b <= self.a:
            raise ValueError("ConvLordGrid: b must be > a")
        return (self.b - self.a) / self.N

    def x(self) -> np.ndarray:
        return self.a + np.arange(self.N) * self.dx

    def u(self) -> np.ndarray:
        return 2.0 * np.pi * np.fft.fftfreq(self.N, d=self.dx)


@dataclass(frozen=True)
class ContourGrid:
    """Controls for the optimal-contour double-exponential pricer.

    Parameters
    ----------
    rel_tol : float
        Target relative accuracy of each out-of-the-money value; the
        quadrature halves its step until successive levels agree to this.
    c : float, optional
        Fixed contour height ``Im z = c`` (not 0 or 1). ``None`` picks the
        Lord-Kahl (2007) optimum per strike.
    c_bound : float
        Largest ``|c|`` searched when the moment generating function is
        finite everywhere (e.g. BSM).
    max_levels : int
        Maximum number of step halvings of the exp-sinh rule.
    """

    rel_tol: float = 1e-13
    c: float | None = None
    c_bound: float = 200.0
    max_levels: int = 12


@dataclass(frozen=True)
class SincGrid:
    """Truncation window and size for the SINC pricer (Baschetti et al. 2022).

    Parameters
    ----------
    X_c : float, optional
        Half-width of the log-moneyness window on which the sign function is
        expanded; ``None`` sizes it from the cumulants so that every strike's
        window covers the density.
    N : int, optional
        Number of odd frequencies ``(2n + 1) pi / X_c``; ``None`` picks the
        smallest power of two at which the CF has decayed to 1e-15.
    L : float
        Cumulant truncation multiplier for the density support.
    """

    X_c: float | None = None
    N: int | None = None
    L: float = 10.0


@dataclass(frozen=True)
class HilbertGrid:
    """Frequency grid for the Hilbert-transform pricer of Feng & Linetsky (2008).

    The pricer evaluates Gil-Pelaez-style probability integrals on the
    half-integer sinc grid ``u_m = (m + 1/2) * h`` for ``m = 0..N-1``. The
    half-integer offset skips the ``u = 0`` singularity of the integrand and
    turns the midpoint sum into the discrete Hilbert transform, whose error
    decays like ``exp(-c/h)`` for characteristic functions analytic in a
    horizontal strip (Feng & Linetsky 2008; Stenger 1993).

    Parameters
    ----------
    h : float
        Frequency step. Smaller ``h`` reduces the discretization error
        (exponentially, for strip-analytic CFs).
    N : int
        Number of half-integer nodes; the effective cutoff is ``N * h``,
        which must be large enough for the CF tail to have decayed.
    """

    h: float = 0.05
    N: int = 1 << 13

    def u(self) -> np.ndarray:
        if self.N < 2:
            raise ValueError("HilbertGrid: N must be at least 2")
        if self.h <= 0.0:
            raise ValueError("HilbertGrid: h must be > 0")
        return (np.arange(self.N) + 0.5) * self.h


@dataclass(frozen=True)
class ProjGrid:
    """Grid for the PROJ (frame-projection) pricer of Kirkby (2015, 2017).

    PROJ expands the risk-neutral density on a uniform grid of shifted
    B-spline generators of a given ``order`` and recovers the coefficients
    from the characteristic function via a single FFT.

    Parameters
    ----------
    N : int
        Number of grid / basis points. Power of two (e.g. ``2**12``) so the
        FFT is efficient. Effective spatial resolution is ``2*alph/(N-1)``.
    alph : float
        Half-width of the log-return grid; the grid spans ``[-alph, alph]``
        around the (cumulant-centered) mean. Choose ``alph`` large enough to
        cover the tails — a few times ``sqrt(c2)`` plus skew/kurtosis slack.
    order : int
        B-spline order: ``0`` Haar, ``1`` linear, ``2`` quadratic, ``3`` cubic.
        Cubic (the default) gives the highest convergence order and is the
        standard PROJ choice.
    """

    N: int = 1 << 12
    alph: float = 0.5
    order: int = 3

    @property
    def dx(self) -> float:
        """Grid spacing ``2*alph/(N-1)``."""
        return 2.0 * self.alph / (self.N - 1)


@dataclass(frozen=True)
class COSGrid:
    """COS truncation interval [a,b] and number of cosine terms N.

    ``center`` is an optional shift of the integration variable. With
    ``center = m`` the COS expansion variable is

        z = log(S_T / F_0) - m,

    while the payoff is still evaluated on the true asset level
    ``S_T = F_0 * exp(m) * exp(z)``. This lets us keep a symmetric interval
    around zero for the centered state variable without changing the public
    pricing API.
    """

    N: int
    a: float
    b: float
    center: float = 0.0
    label: str = "manual"

    def u(self) -> np.ndarray:
        """Frequency grid for the COS expansion: k * π / (b - a) for k = 0 … N-1."""
        return np.arange(self.N) * np.pi / (self.b - self.a)

    @property
    def width(self) -> float:
        return float(self.b - self.a)

    @property
    def dx(self) -> float:
        """Effective spatial resolution (b - a) / N."""
        return self.width / float(self.N)


@dataclass(frozen=True)
class COSGridPolicy:
    """Adaptive COS grid-selection policy.

    Parameters
    ----------
    mode
        High-level preset. ``"benchmark"`` targets tighter spatial resolution
        while ``"surface"`` trades some accuracy for speed.
    truncation
        One of:
        - ``"heuristic"``  : classic Fang-Oosterlee style rule with a fixed L,
        - ``"tolerance"``  : increase L until a tail proxy drops below
          ``eps_trunc``,
        - ``"paper"``      : reproduce a paper-specified L exactly.
    centered
        If True, the interval is built for the centered variable
        ``X_T - E[X_T]`` and made symmetric around zero.
    dx_target
        Target effective spatial resolution ``(b-a)/N``. If omitted, a
        model-dependent default is chosen.
    fixed_N
        Optional hard override. When omitted, N is chosen adaptively from the
        interval width and ``dx_target``.
    L, paper_L
        Heuristic or paper truncation multipliers.
    eps_trunc
        Target tail proxy for ``truncation="tolerance"``.
    width_fallback, fallback_method
        If the chosen COS interval is too wide, the improved pipeline can route
        the request to another Fourier engine rather than forcing COS into an
        unfavorable geometry.
    """

    mode: str = "benchmark"
    truncation: str = "tolerance"
    centered: bool = True
    dx_target: float | None = None
    fixed_N: int | None = None
    L: float | None = None
    paper_L: float | None = None
    eps_trunc: float = 1e-10
    eps_series: float = 1e-10
    min_N: int = 32
    max_N: int = 16384
    width_fallback: float = 40.0
    fallback_method: str | None = None
