# Doppler code review — December 2026 (branch `review-2026`)

## Fixed on this branch

| # | File | Bug | Effect |
|---|------|-----|--------|
| 1 | rv.py `fit_cannon` step 8 | Fine-grid half-width was `max(vrel, 20)`, i.e. set by the RV *value*; 30 points, then linear interpolation of chi², whose minimum always falls on a grid node | RVs quantized to the grid spacing (≈11 km/s at vrel=165); 0.4–0.6 km/s errors with 0.02 km/s reported errors |
| 2 | rv.py `fit_payne` | Same linear-interpolation quantization (0.67 km/s steps) | Payne RVs quantized |
| 3 | cannon.py `DopplerCannonModel.__call__` | Model fluxes built in float32; `curve_fit` default finite-difference step (~1e-8) is below float32 precision | Noisy Jacobian, LSQ stalls near the starting point; worst for hot stars (12000 K injection off by 17.7 km/s) |
| 4 | rv.py `fit_lsq_cannon` | No `diff_step` | Same as 3; now `diff_step=1e-4` |
| 5 | rv.py `fit_xcorrgrid_cannon` | Default grid only at [Fe/H]=−0.5 | Metal-poor stars matched to hot templates (4800/1.5/−2.0 → Teff 21000) |
| 6 | rv.py `fit_xcorrgrid_cannon` | `samples=` input used undefined `teff/logg/feh` | NameError whenever samples were supplied |
| 7 | rv.py `fit_cannon` step 6 | Rest-frame wavelengths used the initial RV, not the improved step-5 RV | Labels re-derived at the wrong RV |
| 8 | rv.py `fit_payne` | `ALPHA_FE` estimate written to an unused key | Alpha estimate ignored |
| 9 | rv.py `fit_payne` | `spec.nobc` ignored | Barycentric correction applied twice for spectra that already have it |
| 10 | cannon.py `DopplerCannonModel.prepare` | `if self.prepare is True` (method, always False) | Re-preparing a prepared model convolved the LSF twice |
| 11 | cannon.py `DopplerCannonModelSet.prepare` | No unprepare when already prepared | Same double convolution |
| 12 | cannon.py `DopplerCannonModelSet.flatten` | `DopplerCannonModelSet(model)` | NameError |
| 13 | cannon.py `DopplerCannonModelSet.model` | Used `labels` (undefined) and the return value of `prepare()` (None) | Method unusable |
| 14 | cannon.py `load_models` | Did not re-glob after downloading | First run after install failed |
| 15 | utils.py `specprep` | Low-S/N pixels masked only if no mask existed | Bad pixels left unmasked |
| 16 | spec1d.py `Spec1D.interp` | Mask array built from `self.err` | Masks lost on interpolation (CCF used masked pixels) |
| 17 | payne.py, cannon.py, utils.py | `pdb.set_trace()` in library code | Pipeline jobs hang |
| 18 | rv.py `fit_cannon` / `fit_lsq_cannon` | Hot stars: [Fe/H] is degenerate with the RV (few metal lines) | 5 of 30 hot-star injections off by 10–23 km/s, all with [Fe/H] driven to −1.5 to −2.5. Now a Gaussian [Fe/H] prior (0.0 ± 0.3) is applied when the initial Teff ≥ 8500 K (`hotteff`, `hotfehprior` keywords) |

## Found, not yet fixed

- **specxcorr: CCF "continuum" subtraction** (`gsmooth(ccf,100)`) partly removes the broad CCF peak of hot stars with wide Brackett lines. The initial RV for a 12000 K star is biased by +11 km/s. The least-squares fit now recovers from this, but a hot-star branch should skip or widen the subtraction.
- **specxcorr:** `dpars3` is computed and never used, and `estimates3` uses `lo1/hi1/yfit1` where `lo2/hi2/yfit2` were probably meant.
- **Continuum normalization (real hot stars):** the APOGEE reader uses the 75th percentile in bins of 15% of the chip, which eats into the Brackett-line wings, so the observed lines come out too shallow. Proposed fix: for Teff > 8000 K, renormalize with a model-based low-order polynomial (`tweakcontinuum(usepoly=True)`) rather than Gaussian smoothing with `npix/10`.
- **Hot-star Cannon model:** a single cubic covers Teff 8000–40000 K. Proposed fix: split it into several Teff ranges, or switch hot stars to the Payne. There is also no vsini label, and real hot stars rotate fast. `utils.broaden` exists and could be used for a vsini dimension.
- **Metal-poor limit:** the training grid ends at [Fe/H] = −2.5, so stars below that pile up at the boundary.
- **Uncertainties:** `curve_fit(absolute_sigma=False)` rescales the errors by the reduced chi²; the fine-grid curvature error is computed but not yet reported.
- **Payne xcorr grid:** samples only [Fe/H] = −1.5 and −0.5.
- **Not yet reviewed in depth:** jointfit paths, lsf.py, reader.py, payne.py internals.

## Injection test (model-generated spectra, S/N 50, apVisit wavelengths/LSF)

| Teff/logg/[Fe/H] | master ΔRV (km/s) | branch ΔRV (σ) |
|---|---|---|
| 4800/1.5/−2.0 | +1.64 (labels → 21247 K) | +0.08 (0.12) |
| 4500/1.0/−2.4 | +0.33 (labels → 22018 K) | −0.19 (0.14) |
| 5800/4.3/−2.0 | +0.65 (labels → 33485 K) | +0.57 (0.28) |
| 6000/4.3/0.0 | +0.60 | +0.04 (0.04) |
| 12000/4.0/0.0 | +7.23 | +0.20 (0.47) |
| 15000/4.0/0.0 | −0.84 | −0.83 (1.12) |

## Injection Monte Carlo after the fixes (5 seeds each, S/N 20 and 100)

Cool and metal-poor stars (4500–7000 K, [Fe/H] 0 to −2.4): mean RV bias ≤0.2 km/s, and rms(ΔRV/σ) is 0.8–1.4 at S/N 20 and 0.8–2.0 at S/N 100.
Examples: 4800/1.5/−2.0 has an rms of 0.26 km/s at S/N 20 and 0.05 km/s at S/N 100; 5800/4.3/−2.0 has 0.85 and 0.18 km/s.

Hot stars (≥9000 K): 5 outliers in 30 fits at S/N 20 and 100, with RV off by 10–23 km/s.
**Every outlier has [Fe/H] pulled to −1.5 to −2.5**, which points to a [Fe/H]–RV degeneracy in the hot Cannon model (it has few metal lines).
Candidate fix: hold [Fe/H] fixed (or apply a prior) for Teff > ~9000 K, and/or refit from several [Fe/H] starting points and keep the lowest chi².

### With the hot-star [Fe/H] prior (same 5 seeds, S/N 20 and 100)

There are no outliers left. The largest |ΔRV| is 3.9 km/s at 20000 K and S/N 20 (σ = 3.2); at S/N 100 the largest is 1.2 km/s (σ = 0.62).
I also injected hot stars at [Fe/H] = −1 (10000/14000/18000 K, S/N 50, 4 seeds each). 11 of 12 RVs are within about 1.5σ, and one is at 4σ (−7.3 km/s at 14000 K).
The prior pulls [Fe/H] toward 0 (fitted −0.4 to −0.8 at 14000–18000 K), so hot-star [Fe/H] values should not be used for science.

## Tests

- `doppler/tests/test_rv_unit.py` (fast, about 10 s) has regression tests for each fixed bug. 16 of its 20 tests fail on the pre-review code.
- `doppler/tests/test_validation.py` (slow, about 2.5 min) fits injected spectra across Teff/[Fe/H]/S/N, checks that the RV residuals are normally distributed, runs a real-apVisit regression, and checks that Cannon and Payne agree.
  Run it with `pytest doppler/tests --runslow`.
- Note: `setup.cfg` sets `testpaths = "docs"`, so a bare `pytest` does not collect `doppler/tests`. Pass the path explicitly.
