<div align="center">

<img src="https://raw.githubusercontent.com/nl2992/fourier-option-pricer/main/docs/assets/logo.png" alt="fourier-option-pricer logo" width="150">

<h1>fourier-option-pricer</h1>

<p><b>One characteristic function in, a whole strike strip of near-machine-precision prices out.</b></p>

<p>
  <a href="https://pypi.org/project/fourier-option-pricer/"><img src="https://img.shields.io/pypi/v/fourier-option-pricer?style=flat-square&color=1e3a8a" alt="PyPI"></a>
  <a href="https://pypi.org/project/fourier-option-pricer/"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.14-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://github.com/nl2992/fourier-option-pricer/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/nl2992/fourier-option-pricer/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/nl2992/fourier-option-pricer/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-22c55e?style=flat-square" alt="License: MIT"></a>
  <a href="https://github.com/nl2992/fourier-option-pricer/stargazers"><img src="https://img.shields.io/github/stars/nl2992/fourier-option-pricer?style=flat-square&logo=github&color=f59e0b" alt="Stars"></a>
  <a href="https://colab.research.google.com/github/nl2992/fourier-option-pricer/blob/main/notebooks/demo.ipynb"><img src="https://img.shields.io/badge/Colab-open%20demo-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
</p>

<p>
  <a href="#-quick-start">Quick Start</a> ·
  <a href="https://github.com/nl2992/fourier-option-pricer/blob/main/docs/model_zoo.md">Model Zoo</a> ·
  <a href="https://github.com/nl2992/fourier-option-pricer/blob/main/docs/api_reference.md">API Reference</a> ·
  <a href="https://github.com/nl2992/fourier-option-pricer/blob/main/docs/README.md">Docs</a> ·
  <a href="https://github.com/nl2992/fourier-option-pricer/blob/main/CHANGELOG.md">Changelog</a> ·
  <a href="#-citation">Citation</a>
</p>

<p><i>27 models (+3 two-asset) · 15 Fourier engines · 24 products · CF-gradient calibration · 2,500+ tests</i></p>

</div>

---

## 📰 News

- **2026-12** 🚀 **v0.25.0**: `method="conv"` is now the true CONV engine of Lord et al. (2008), for Europeans and Bermudans. New: forward-starts and cliquets under Heston and Bates, `greeks_strip` (delta, gamma and every parameter sensitivity), the return density and quantiles from the CF, and saddlepoint prices for the far wings.
- **2026-12** **v0.24.0**: `method="lewis"` is public and agrees with the contour engine to 1e-9 across eight models. `cos_improved` defaults now reach about 1e-12, and the PROJ recursions for barriers, Bermudans, step, swing and CDS are fixed.
- **2026-09** 🔥 **v0.23.0**: two-asset spreads, exchanges and rainbows by 2-D Fourier inversion (Hurd & Zhou 2010), a single calibrator for every model, and Bermudans, Americans and barriers under Heston and Bates.
- **2026-09** **v0.22.0**: Let's Be Rational implied vol (max error 4e-15), Lévy Americans, discrete barriers and lookbacks, arithmetic Asians, and the SINC, SWIFT and optimal-contour engines, plus five new models.
- **2026-07** **v0.11 to v0.21**: Hilbert-transform pricing, PROJ double barriers, regime switching, Hull-White hybrids, faders, step and swing options, structural CDS and CTMC approximations.

Full history: [CHANGELOG.md](https://github.com/nl2992/fourier-option-pricer/blob/main/CHANGELOG.md).

## 📖 Contents

- [Highlights](#-highlights)
- [Quick Start](#-quick-start)
- [Engines](#-engines)
- [Models and Products](#-models-and-products)
- [More Examples](#-more-examples)
- [Benchmarks and Validation](#-benchmarks-and-validation)
- [Why Improved COS](#-why-improved-cos)
- [Installation and Development](#%EF%B8%8F-installation-and-development)
- [Notebooks](#-notebooks)
- [Roadmap](#%EF%B8%8F-roadmap)
- [Citation](#-citation)
- [Contributing](#-contributing)

## ✨ Highlights

- **One call, any model, any engine.** `price_strip(model, method, strikes, fwd, params)` prices a whole strip. Swap `"heston"` for any of 27 models, or `"cos_improved"` for any of 15 engines, and nothing else changes.
- **Machine-precision Europeans.** The improved COS truncation (Junike & Pankrashkin 2022; Junike 2024) and an original adaptive spectral-filter extension reach errors of 1e-9 to 1e-12 in under a millisecond.
- **Exotics from the same CF.** Americans, Bermudans, discrete barriers and lookbacks, arithmetic Asians, step, swing and fader options, cliquets and variance swaps run under Lévy models. Bermudans, Americans and barriers also run under Heston, Bates and regime switching, and forward-starts and cliquets under Heston and Bates.
- **Two-asset options.** Spreads, exchange options and calls or puts on the max or min of two assets, priced by 2-D Fourier inversion.
- **Fast calibration.** `calibrate` fits any registry model using analytic CF gradients: 18 evaluations for Heston, where Nelder-Mead needs 675.
- **Validated, not just tested.** Every feature is checked against a closed form, a published table, a model it reduces to, a 50-digit mpmath reference or Monte Carlo, across 2,500+ tests.

## 🚀 Quick Start

```bash
pip install fourier-option-pricer
```

```python
import numpy as np
import foureng as fe

fwd    = fe.ForwardSpec(S0=100.0, r=0.01, q=0.02, T=1.0)
params = fe.HestonParams(kappa=4.0, theta=0.25, nu=1.0, rho=-0.5, v0=0.04)
strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])

calls = fe.price_strip("heston", "cos_improved", strikes, fwd, params)
puts  = fe.price_strip("heston", "cos_improved", strikes, fwd, params, cp=-1)
vols  = fe.implied_vol_lets_be_rational(calls, fwd.F0, strikes, fwd.T, disc=fwd.disc)
```

To switch engine or model, change the strings and the parameter object:

```python
for method in ["cos_filtered", "sinc", "swift", "hilbert", "contour", "lewis"]:
    prices = fe.price_strip("heston", method, strikes, fwd, params)   # agree to ~1e-11

bates = fe.BatesParams(kappa=4.0, theta=0.25, nu=1.0, rho=-0.5, v0=0.04,
                       lam_j=0.5, mu_j=-0.1, sigma_j=0.15)
prices = fe.price_strip("bates", "cos_improved", strikes, fwd, bates)
```

Or open the [demo notebook in Colab](https://colab.research.google.com/github/nl2992/fourier-option-pricer/blob/main/notebooks/demo.ipynb), which needs no local setup.

## 🧠 Engines

| Engine | `method=` | Idea | Convergence |
|--------|-----------|------|-------------|
| COS | `cos` · `cos_improved` · `cos_filtered` | Fourier-cosine density expansion (Fang & Oosterlee 2008) with Junike truncation and adaptive spectral filtering | exponential |
| Carr-Madan FFT | `carr_madan` | Damped-call FFT over log-strike (Carr & Madan 1999) | algebraic |
| Fractional FFT | `frft` | FFT with decoupled strike and frequency spacing (Chourdakis 2004) | algebraic |
| Hilbert transform | `hilbert` | Gil-Pelaez probabilities on a half-integer sinc grid (Feng & Linetsky 2008) | exponential |
| SINC | `sinc` | Odd-frequency sum on a density-sized window (Baschetti et al. 2022); `sinc_smile` prices a smile in one FFT | exponential |
| SWIFT | `swift` | Shannon-wavelet projection (Ortiz-Gracia & Oosterlee 2016) | exponential in `m` |
| Optimal contour | `contour` | Lord-Kahl contour with double-exponential quadrature; full *relative* accuracy deep OTM | double-exponential |
| Lewis | `lewis` | Parseval contour integral (Lewis 2001), adaptive exp-sinh quadrature | spectral |
| CONV | `conv` | Damped FFT convolution of the value grid with the CF (Lord, Fang, Bervoets & Oosterlee 2008), Europeans and Bermudans | second order |
| Gil-Pelaez | `gil_pelaez` | Trapezoid inversion of the share and cash probabilities | algebraic |
| PROJ | `proj` | B-spline frame projection (Kirkby 2015/2017): Europeans, Bermudans, barriers, Asian CV | polynomial |
| 2-D Fourier | `fourier_2d` | Joint-CF inversion for two-asset options (Hurd & Zhou 2010) | exponential |
| COS + variance chain | `cos_ctmc` | COS in log-price, Markov chain in variance, for SV exotics (Cui, Kirkby & Nguyen 2018) | exponential in N |
| Mellin | `mellin` | Mellin-transform pricing for selected Lévy models | n/a |
| PyFENG FFT | `pyfeng_fft` | Third-party reference engine for 8 models | n/a |

<details>
<summary><b>Which engine should I use?</b></summary>

| Situation | Engine |
|-----------|--------|
| Default for European strips | `cos_improved` |
| Heavy tails, very short maturities, or ripples in COS prices | `cos_filtered` |
| A whole smile at once, or very few CF evaluations | `sinc` / `sinc_smile` |
| One knob for accuracy (wavelet scale `m`) | `swift` |
| Reference prices, or deep OTM where relative error matters | `contour` |
| CFs solved by ODEs (`lifted_heston`, `affine`) | `cos_improved` or `sinc` |
| Dense uniform strike grids | `carr_madan`, or `frft` with an explicit `FRFTGrid` |
| Spreads, exchanges, options on the max or min of two assets | `fourier_2d` (through `price`) |
| Bermudans, Americans, discrete barriers under Heston, Bates, regime switching | `cos_ctmc` (through `price`) |

</details>

Non-Fourier baselines are included for cross-checking: CRR lattice, implicit PDE, CTMC generators, and Monte Carlo with control variates and Longstaff-Schwartz.

## 🧬 Models and Products

| Family | Models |
|--------|--------|
| Black-Scholes | `bsm` |
| Stochastic volatility | `heston`, `double_heston`, `ousv` (Schöbel-Zhu), `sv32`, `sv42` (4/2), `garch_wmw2012`, `bns` (Γ-OU) |
| Rough volatility | `rough_heston`, `lifted_heston` |
| Jump-diffusion | `merton_jd`, `kou` |
| Pure Lévy | `vg`, `nig`, `cgmy`, `meixner`, `bilateral_gamma`, `generalized_hyperbolic`, `fmls` |
| SV + jumps | `bates`, `heston_kou`, `heston_cgmy` |
| Time-changed and hybrid | `vgsa`, `time_changed_levy`, `hw_hybrid` (Hull-White rates), `regime_switching` |
| Generic | `affine` (Duffie-Pan-Singleton) |
| Two-asset | `bsm2d`, `vg2d`, `heston2d` |

A SABR implied-vol surface (Hagan approximation) is available through `method="sabr_hagan"`.

**24 product dataclasses** are priced through `fe.price(product, model, method, fwd, params)`: Europeans, digitals, Americans, Bermudans, single and double barriers, Parisians, lookbacks, geometric and arithmetic Asians, forward starts, choosers, compounds, cliquets, faders, step and swing options, quantos, variance swaps and options, spreads, exchanges, best-of, baskets and rainbows.

Parameters for every model: [docs/model_zoo.md](https://github.com/nl2992/fourier-option-pricer/blob/main/docs/model_zoo.md). Every public function: [docs/api_reference.md](https://github.com/nl2992/fourier-option-pricer/blob/main/docs/api_reference.md).

## 🧪 More Examples

<details>
<summary><b>Exotics under Lévy models</b> (Americans, discrete barriers, lookbacks, arithmetic Asians)</summary>

```python
from foureng.products.american import AmericanOption
from foureng.products.asian import AsianOption
from foureng.products.barrier import BarrierOption
from foureng.products.lookback import LookbackOption

fwd_l = fe.ForwardSpec(S0=100.0, r=0.05, q=0.0, T=1.0)
kou   = fe.KouParams(sigma=0.15, lam=1.0, p=0.4, eta1=10.0, eta2=5.0)

american = fe.price(AmericanOption(strike=100.0, maturity=1.0, cp=-1),
                    "kou", "cos_american", fwd_l, kou)
barrier  = fe.price(BarrierOption(strike=100.0, barrier=85.0, maturity=1.0,
                                  barrier_type="down_out", monitoring="discrete"),
                    "kou", "hilbert_barrier", fwd_l, kou, grid=52)
lookback = fe.price(LookbackOption(maturity=1.0, cp=-1, strike_type="floating",
                                   monitoring="discrete"),
                    "kou", "hilbert_lookback", fwd_l, kou, grid=52)
asian    = fe.price(AsianOption(strike=100.0, maturity=1.0,
                                monitoring_times=np.linspace(1 / 12, 1.0, 12)),
                    "kou", "asian_cos", fwd_l, kou)
```

The same calls work for the other 1-D Lévy models (`bsm`, `vg`, `nig`, `cgmy`, `merton_jd`, `meixner` and so on). For discretely monitored routes, `grid` is the number of monitoring dates.

</details>

<details>
<summary><b>Exotics under stochastic volatility</b> (Bermudans, Americans, barriers with <code>cos_ctmc</code>)</summary>

```python
from foureng.products import BermudanOption

fwd_sv = fe.ForwardSpec(S0=10.0, r=0.1, q=0.0, T=0.25)
heston = fe.HestonParams(kappa=5.0, theta=0.16, nu=0.9, rho=0.1, v0=0.0625)
bermudan = BermudanOption(strike=10.0, maturity=0.25, cp=-1,
                          exercise_times=np.linspace(0.025, 0.25, 10))
value = fe.price(bermudan, "heston", "cos_ctmc", fwd_sv, heston)
```

With `AmericanOption(strike=10.0, maturity=0.25, cp=-1)` the same call gives 0.52003; Ikonen & Toivanen (2004) report 0.520038. `"bates"` and `"regime_switching"` work the same way.

</details>

<details>
<summary><b>Two-asset options</b> (spreads and rainbows with <code>fourier_2d</code>)</summary>

```python
from foureng.products import RainbowOption, SpreadOption

fwd2   = fe.ForwardSpec(S0=100.0, r=0.05, q=0.0, T=1.0)
spread = SpreadOption(strike=5.0, maturity=1.0, spot2=95.0, sigma2=0.3, rho=0.6)
exact  = fe.price(spread, "bsm", "fourier_2d", fwd2, fe.BsmParams(sigma=0.2))
kirk   = fe.price(spread, "bsm", "spread_bsm", fwd2, fe.BsmParams(sigma=0.2))  # Kirk approx.

vg2 = fe.Vg2dParams(sigma1=0.2, sigma2=0.3, theta1=-0.1, theta2=-0.05, nu=0.3, rho=0.6)
call_on_max = fe.price(RainbowOption(strike=100.0, maturity=1.0, kind="max", spot2=95.0),
                       "vg2d", "fourier_2d", fwd2, vg2)
```

</details>

<details>
<summary><b>Calibration</b> (any model, analytic CF gradients)</summary>

```python
true = fe.HestonParams(kappa=2.5, theta=0.06, nu=0.7, rho=-0.65, v0=0.04)
mats, ks = np.repeat([0.25, 0.5, 1.0], 7), np.tile(np.linspace(80.0, 120.0, 7), 3)
vols = []
for T, K in zip(mats, ks):
    f = fe.ForwardSpec(S0=100.0, r=0.02, q=0.01, T=T)
    c = fe.price_strip("heston", "contour", np.array([K]), f, true)
    vols.append(fe.implied_vol_lets_be_rational(c, f.F0, K, T, disc=f.disc)[0])

quotes = fe.MarketQuotes(S0=100.0, r=0.02, q=0.01, maturities=mats, strikes=ks, ivs=np.array(vols))
fit = fe.calibrate("heston", quotes, fe.HestonParams(kappa=1.0, theta=0.03, nu=0.3, rho=-0.2, v0=0.02))
print(fit.values, fit.rmse_iv)
```

Parameters can be fixed (`fixed=["rho"]`), bounded and weighted.

</details>

<details>
<summary><b>Newer models</b> (BNS, time-changed Lévy, lifted Heston)</summary>

```python
bns = fe.BNSParams(v0=0.04, lam=1.5, a=1.2, b=30.0, rho=-2.0)
prices = fe.price_strip("bns", "cos_improved", strikes, fwd, bns)

vg_on_cir = fe.TimeChangedLevyParams("vg", fe.VGParams(sigma=0.2, nu=0.3, theta=-0.1),
                                     fe.CirClock(y0=1.0, kappa=2.0, eta=1.0, lam=1.0))
prices = fe.price_strip("time_changed_levy", "cos_improved", strikes, fwd, vg_on_cir)

lifted = fe.LiftedHestonParams(v0=0.04, kappa=0.3, theta=0.04, nu=0.3, rho=-0.7,
                               H=0.1, n=20, r_n=2.5)
prices = fe.price_strip("lifted_heston", "sinc", strikes, fwd, lifted)
```

</details>

## 📊 Benchmarks and Validation

<div align="center">
<img src="https://raw.githubusercontent.com/nl2992/fourier-option-pricer/main/benchmarks/mc_vs_fourier_methods/outputs/figures/cross_model_frontier.png" alt="Best error and fastest method by model" width="95%">
<p><i>Best error against each model's benchmark, and the fastest in-house method: 1e-9 to 1e-12 in under 0.6 ms.</i></p>
</div>

| Check | Reference | Result |
|-------|-----------|--------|
| Carr-Madan VG, Lewis Heston, Kelly double Heston | Published tables | atol 1e-3 to 1e-4 |
| Bates prices, FFT surface and delta | MathWorks `optByBatesNI` / `optByBatesFFT` | atol 1e-2 to 5e-3 |
| FO2008 COS tables 1–10 | Paper-grid replay | improved COS beats paper grid in 7 of 8 cases |
| Implied vol (Let's Be Rational) | 50-digit mpmath, 20k OTM quotes | rel 5e-14 |
| Contour engine (BSM, VG) | Closed form, gamma-mixture quadrature | rel 5e-14 |
| COS Americans (BSM, Kou, CGMY) | Extrapolated binomial trees, PROJ | atol 2e-5 |
| Heston American puts (`cos_ctmc`) | Ikonen & Toivanen (2004) | atol 2e-5 |
| Two-asset Fourier (BSM, VG) | Conditional quadrature, Margrabe | ~1e-12 relative |
| `calibrate` round trips (6 models) | Generating parameters | rtol 1e-6 to 1e-4 |

The full per-paper matrix is in [docs/paper_validation_matrix.md](https://github.com/nl2992/fourier-option-pricer/blob/main/docs/paper_validation_matrix.md), and evidence levels are defined in [docs/validation_hierarchy.md](https://github.com/nl2992/fourier-option-pricer/blob/main/docs/validation_hierarchy.md).

## 💡 Why Improved COS

Most models beyond Black-Scholes (Heston, Bates, VG, CGMY and so on) have no closed-form price, but they do have an analytic characteristic function $\varphi_T(u) = \mathbb{E}[e^{iuX_T}]$. Monte Carlo error shrinks like $\sigma/\sqrt{n}$, so 10x the accuracy costs 100x the paths. A Fourier method prices a whole strip from one CF evaluation and a deterministic transform.

The COS method (Fang & Oosterlee 2008) is usually the fastest, but it expands the density on a finite window chosen by a heuristic:

$$[a, b] = \left[c_1 - L\sqrt{c_2 + \sqrt{|c_4|}},\; c_1 + L\sqrt{c_2 + \sqrt{|c_4|}}\right]$$

If the window is too narrow, tail mass is lost and no number of extra terms can recover it. Heavy tails and short maturities break the heuristic $L$.

<div align="center">
<img src="https://raw.githubusercontent.com/nl2992/fourier-option-pricer/main/docs/assets/adaptive_filtered_cos_schematic.png" alt="Adaptive filtered-COS: interval selection and spectral damping" width="85%">
</div>

This package replaces $L$ with the rigorous tail-mass bound of **Junike & Pankrashkin (2022)** and **Junike (2024)**, which beats the paper-grid COS in 7 of 8 FO2008 cases. On top of it sits an **original adaptive filtered-COS extension**: spectral weights $\sigma_k \in [0, 1]$ (Fejér, Lanczos, raised-cosine, exponential) damp residual oscillation, and a policy search returns the fastest grid and filter that meet your tolerance.

Read more in the [methodology appendix](https://github.com/nl2992/fourier-option-pricer/blob/main/appendix.md), the [filtered-COS write-up](https://github.com/nl2992/fourier-option-pricer/blob/main/docs/filtered_cos_extension.md) and the [architecture overview](https://github.com/nl2992/fourier-option-pricer/blob/main/docs/architecture_overview.md).

## 🛠️ Installation and Development

```bash
pip install fourier-option-pricer            # core: numpy, scipy, pyfeng, statsmodels
pip install "fourier-option-pricer[viz]"     # + matplotlib and pandas for foureng.viz
```

Requires Python 3.10 to 3.14. The package ships inline type hints (`py.typed`).

To run the notebooks, reproduce results or contribute:

```bash
git clone https://github.com/nl2992/fourier-option-pricer.git
cd fourier-option-pricer
python -m venv .venv && source .venv/bin/activate   # or: conda env create -f environment.yml
pip install -e ".[dev]"

python -m pytest -q -m "not slow"    # fast suite, about 1.5 minutes
python -m pytest -q                  # full suite, including notebook guards
ruff check foureng/ tests/ && python -m mypy foureng
```

<details>
<summary><b>Optional extras</b></summary>

| Extra | Adds |
|-------|------|
| `[viz]` | `matplotlib`, `pandas` |
| `[notebook]` | `matplotlib`, `pandas`, `jupyter`, `ipykernel`, `nbformat` |
| `[test]` | `pytest`, `pytest-cov`, `hypothesis`, `pandas`, `mpmath` |
| `[dev]` | all of the above, plus `nbmake`, `build`, `twine`, `ruff`, `mypy`, `pyperf` |

`requirements.txt` and `environment.yml` cover runtime, notebook and test dependencies in one file. Test markers `paper` and `software_reference` run the paper replications and the MathWorks Bates checks on their own.

</details>

## 📓 Notebooks

| Notebook | What it shows |
|----------|---------------|
| [`demo.ipynb`](https://github.com/nl2992/fourier-option-pricer/blob/main/notebooks/demo.ipynb) | **Start here.** Carr-Madan, COS and FRFT on a Heston strip. Runs in Colab. |
| [`supplementary/demo_advanced.ipynb`](https://github.com/nl2992/fourier-option-pricer/blob/main/notebooks/supplementary/demo_advanced.ipynb) | Model zoo, all pricers, Greeks, IV surface, calibration, Monte Carlo |
| [`fo2008_replication.ipynb`](https://github.com/nl2992/fourier-option-pricer/blob/main/notebooks/fo2008_replication.ipynb) | Fang & Oosterlee (2008) Tables 2, 5, 7 and 8–10 |
| [`bates_mathworks_replication.ipynb`](https://github.com/nl2992/fourier-option-pricer/blob/main/notebooks/paper_replications/bates_mathworks_replication.ipynb) | All engines against the MathWorks Bates reference |
| [`three_halves_replication.ipynb`](https://github.com/nl2992/fourier-option-pricer/blob/main/notebooks/paper_replications/three_halves_replication.ipynb) | 3/2 stochastic volatility (Lewis 2000; Baldeaux & Badran 2012) |
| [`cos_method_improved.ipynb`](https://github.com/nl2992/fourier-option-pricer/blob/main/notebooks/research/cos_method_improved.ipynb) | Junike truncation, including the Heston T=10 stress case |
| [`adaptive_cos.ipynb`](https://github.com/nl2992/fourier-option-pricer/blob/main/notebooks/research/adaptive_cos.ipynb) | Adaptive filtered COS on BSM, Heston, VG and CGMY |

## 🗺️ Roadmap

- [x] Fourier Europeans across 27 models with 15 engines
- [x] Lévy exotics: Americans, barriers, lookbacks, Asians, step, swing, fader, cliquet, CDS
- [x] Stochastic-volatility exotics with COS plus a variance chain
- [x] Two-asset options by 2-D Fourier inversion
- [x] Registry-wide calibration with CF gradients
- [x] Greeks, return distributions and saddlepoint far-wing prices from the CF
- [ ] SABR and stochastic local volatility through the variance-chain engine
- [ ] Asian and lookback options under stochastic volatility
- [ ] Baskets on more than two assets

<details>
<summary><b>Key papers</b></summary>

| Topic | Reference |
|-------|-----------|
| Carr-Madan FFT | Carr & Madan (1999), *Option Valuation Using the Fast Fourier Transform* |
| COS method | Fang & Oosterlee (2008), *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions* |
| Improved COS truncation | Junike & Pankrashkin (2022), *Precise Option Pricing by the COS Method: How to Choose the Truncation Range* |
| COS term count | Junike (2024), *On the Number of Terms in the COS Method for European Option Pricing* |
| Spectral filtering | Ruijter, Versteegh & Oosterlee (2015), *On the Application of Spectral Filters in a Fourier Option Pricing Technique* |
| Hilbert transform | Feng & Linetsky (2008), *Pricing Discretely Monitored Barrier Options and Defaultable Bonds in Lévy Process Models* |
| PROJ | Kirkby (2015), *Efficient Option Pricing by Frame Duality with the Fast Fourier Transform* |
| Optimal contours | Lord & Kahl (2007), *Optimal Fourier Inversion in Semi-Analytical Option Pricing* |
| SINC / SWIFT | Baschetti et al. (2022); Ortiz-Gracia & Oosterlee (2016) |
| Spread options | Hurd & Zhou (2010), *A Fourier Transform Method for Spread Option Pricing* |
| Variance chains | Cui, Kirkby & Nguyen (2018), *A General Valuation Framework for SABR and Stochastic Local Volatility Models* |
| Implied volatility | Jäckel (2015), *Let's Be Rational* |

Full bibliography with DOIs: [docs/papers.md](https://github.com/nl2992/fourier-option-pricer/blob/main/docs/papers.md).

</details>

## 📝 Citation

If this library helps your research, please cite it, together with the papers behind the methods you use:

```bibtex
@software{li_fourier_option_pricer,
  author  = {Li, Nigel},
  title   = {fourier-option-pricer: Characteristic-Function Option Pricing in Python},
  year    = {2026},
  version = {0.25.1},
  url     = {https://github.com/nl2992/fourier-option-pricer},
  license = {MIT}
}
```

## 🤝 Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](https://github.com/nl2992/fourier-option-pricer/blob/main/CONTRIBUTING.md) for the quality gates (ruff, mypy, fast pytest) and the validation standard new features are held to.

foureng started in 2026 as a project on Fourier methods for European options and grew from there into a general characteristic-function pricing library. How it was built, including where AI tools were used and how their output was checked, is written up in [docs/ai_workflow_and_contribution.md](https://github.com/nl2992/fourier-option-pricer/blob/main/docs/ai_workflow_and_contribution.md).

<div align="center">

<a href="https://star-history.com/#nl2992/fourier-option-pricer&Date"><img src="https://api.star-history.com/svg?repos=nl2992/fourier-option-pricer&type=Date" alt="Star history" width="70%"></a>

<sub>Released under the <a href="https://github.com/nl2992/fourier-option-pricer/blob/main/LICENSE">MIT License</a>.</sub>

</div>
