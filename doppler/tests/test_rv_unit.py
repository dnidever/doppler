"""Unit tests for the RV-fitting machinery, including regression tests for
the bugs fixed in the December 2026 review (see REVIEW_2026.md)."""

import warnings

import numpy as np
import pytest

from doppler import rv, utils, cannon
from doppler.spec1d import Spec1D


def simple_spec(npix=200, snr=100.0):
    """
    Flat, noiseless single-order spectrum with a Gaussian LSF.

    Parameters
    ----------
    npix : int, optional
        Number of pixels.  Default is 200.
    snr : float, optional
        Signal-to-noise ratio that sets the flux errors.  Default is 100.

    Returns
    -------
    spec : Spec1D object
        The spectrum, covering 15100-15300 Angstroms.
    """
    wave = np.linspace(15100.0, 15300.0, npix)
    flux = np.ones(npix)
    err = np.ones(npix)/snr
    return Spec1D(flux, err=err, wave=wave, lsfsigma=np.ones(npix)*0.3)


# -------------------------------------------------------------------------
# fine_rv_grid: the minimum must not be quantized to the grid spacing
# -------------------------------------------------------------------------

@pytest.mark.parametrize('vtrue', [-153.37, -0.21, 12.345, 187.9])
def test_fine_rv_grid_not_quantized(vtrue):
    """
    The best velocity and its error must be exact for a parabola.

    Parameters
    ----------
    vtrue : float
        True velocity of the chi-squared minimum (km/s).
    """
    sig = 0.4
    func = lambda v: ((v-vtrue)/sig)**2 + 1000.0
    v0 = vtrue + 3.1   # start off-center
    vbest, verr, chisq, vel, _ = rv.fine_rv_grid(func, v0, halfwidth=10.0)
    assert abs(vbest-vtrue) < 1e-6
    assert verr == pytest.approx(sig, rel=1e-6)
    assert chisq == pytest.approx(1000.0, abs=1e-6)
    # grid spacing is 0.5 km/s, the result must be finer than that
    assert np.min(np.abs(vel-vbest)) > 0 or vtrue in vel


def test_fine_rv_grid_recenters_when_minimum_off_grid():
    """A minimum outside of the first grid must still be found."""
    vtrue = 45.0
    func = lambda v: (v-vtrue)**2
    vbest, verr, _, _, _ = rv.fine_rv_grid(func, 20.0, halfwidth=10.0)
    assert vbest == pytest.approx(vtrue, abs=1e-6)
    assert np.isfinite(verr)


def test_fine_rv_grid_flat_returns_nan_error():
    """A flat chi-squared curve has no defined velocity error."""
    vbest, verr, _, _, _ = rv.fine_rv_grid(lambda v: 5.0, 0.0, halfwidth=5.0)
    assert np.isnan(verr)


# -------------------------------------------------------------------------
# Initial cross-correlation grid
# -------------------------------------------------------------------------

def test_default_xcorr_samples_include_metal_poor():
    """The default templates must cover metal-poor, metal-rich and hot stars."""
    samples = rv.default_xcorr_samples_cannon()
    cool = samples['teff'] < 8000
    assert np.any(cool & (samples['feh'] <= -2.0))
    assert np.any(cool & (samples['feh'] >= -0.5))
    assert np.any(samples['teff'] >= 9000)


def test_xcorrgrid_cannon_accepts_samples(apvisit, prepared_models):
    """Passing samples= used to raise a NameError."""
    dt = np.dtype([('teff', float), ('logg', float), ('feh', float)])
    samples = np.zeros(2, dtype=dt)
    samples[0] = (4700.0, 2.5, -0.3)
    samples[1] = (6000.0, 4.4, -0.3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        beststr, bmodel = rv.fit_xcorrgrid_cannon(apvisit, prepared_models, samples=samples)
    assert beststr['teff'] in (4700.0, 6000.0)
    assert np.isfinite(beststr['vrel'])


def test_xcorrgrid_cannon_skips_samples_outside_models(apvisit, prepared_models):
    """Templates that no model covers must be skipped, not crash the fit."""
    dt = np.dtype([('teff', float), ('logg', float), ('feh', float)])
    samples = np.zeros(2, dtype=dt)
    samples[0] = (4700.0, 2.5, -0.3)
    samples[1] = (99999.0, 4.0, 0.0)    # no model covers this
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        beststr, _ = rv.fit_xcorrgrid_cannon(apvisit, prepared_models, samples=samples)
    assert beststr['teff'] == 4700.0


# -------------------------------------------------------------------------
# Cannon model handling
# -------------------------------------------------------------------------

def test_cannon_model_flux_is_float64(prepared_models):
    """float32 fluxes made curve_fit's finite-difference derivatives noise."""
    m = prepared_models(teff=4800.0, logg=2.5, feh=0.0, rv=10.0)
    assert m.flux.dtype == np.float64


def test_cannon_model_rv_derivative_is_smooth(prepared_models):
    """A tiny RV step must change the model smoothly (it was lost in float32)."""
    f0 = prepared_models(teff=4800.0, logg=2.5, feh=0.0, rv=10.0).flux
    f1 = prepared_models(teff=4800.0, logg=2.5, feh=0.0, rv=10.0+1e-3).flux
    f2 = prepared_models(teff=4800.0, logg=2.5, feh=0.0, rv=10.0+2e-3).flux
    d1 = f1-f0
    d2 = f2-f0
    gd = np.abs(d2) > 1e-9
    assert np.sum(gd) > 100
    assert np.median(d2[gd]/d1[gd]) == pytest.approx(2.0, rel=0.01)


def test_prepare_twice_does_not_double_convolve(apvisit):
    """Preparing an already prepared model used to apply the LSF twice."""
    m1 = cannon.models.copy()
    m1.prepare(apvisit)
    f1 = m1(teff=4800.0, logg=2.5, feh=0.0, rv=0.0).flux
    m1.prepare(apvisit)
    f2 = m1(teff=4800.0, logg=2.5, feh=0.0, rv=0.0).flux
    np.testing.assert_allclose(f1, f2, atol=1e-6)


def test_modelset_flatten(prepared_models):
    """DopplerCannonModelSet.flatten() used an undefined name."""
    flat = prepared_models.flatten()
    assert isinstance(flat, cannon.DopplerCannonModelSet)
    assert flat.nmodel == prepared_models.nmodel


def test_modelset_model_method(apvisit, prepared_models):
    """DopplerCannonModelSet.model() used an undefined name."""
    m = prepared_models.model(apvisit, teff=4800.0, logg=2.5, feh=0.0, rv=0.0)
    assert m.flux.shape == apvisit.flux.shape
    assert m.TEFF == 4800.0


def test_get_best_model_outside_ranges(prepared_models):
    """Labels outside of all models must return None."""
    assert prepared_models.get_best_model([99999.0, 4.0, 0.0]) is None
    assert prepared_models(teff=99999.0, logg=4.0, feh=0.0) is None


# -------------------------------------------------------------------------
# Spectrum preparation and masking
# -------------------------------------------------------------------------

def test_specprep_masks_low_snr_with_existing_mask():
    """Zero-S/N pixels were only masked when no mask existed yet."""
    spec = simple_spec()
    spec.mask = np.zeros(spec.npix, bool)
    spec.flux[50:55] = 0.0
    spec.normalized = True
    spec = utils.specprep(spec)
    assert np.all(spec.mask[50:55])


def test_specprep_nan_flux_masked():
    """NaN fluxes must be masked and replaced with finite values."""
    spec = simple_spec()
    spec.flux[10] = np.nan
    spec.normalized = True
    spec = utils.specprep(spec)
    assert spec.mask[10]
    assert spec.err[10] >= 1e20
    assert np.isfinite(spec.flux[10])


def test_interp_preserves_mask():
    """Spec1D.interp() built the mask from the error array."""
    spec = simple_spec()
    spec.mask = np.zeros(spec.npix, bool)
    spec.mask[100:110] = True
    newwave = np.linspace(15110.0, 15290.0, 300)
    out = spec.interp(newwave)
    inside = (newwave > spec.wave[101]) & (newwave < spec.wave[108])
    outside = (newwave < spec.wave[90]) | (newwave > spec.wave[120])
    assert np.all(out.mask[inside])
    assert not np.any(out.mask[outside])


def test_maskdiscrepant_masks_spike():
    """A single bad pixel must be masked without losing its neighbors."""
    spec = simple_spec()
    rng = np.random.default_rng(3)
    spec.flux = spec.flux + rng.standard_normal(spec.npix)*0.01
    spec.mask = np.zeros(spec.npix, bool)
    model = spec.copy()
    model.flux = np.ones(spec.npix)
    spec.flux[77] = 2.0
    out = utils.maskdiscrepant(spec, model)
    assert out.mask[77]
    assert out.err[77] >= 1e20
    assert np.sum(out.mask) < 5


# -------------------------------------------------------------------------
# Least-squares fit with the hot-star [Fe/H] prior
# -------------------------------------------------------------------------

def test_fit_lsq_cannon_fehprior_pulls_toward_mean(apvisit, prepared_models):
    """The [Fe/H] prior must move a hot-star fit toward the prior mean."""
    from conftest import make_injected
    s = make_injected(apvisit, prepared_models, 15000.0, 4.0, -1.5, 50.0, snr=20, seed=7)
    init = [15000.0, 4.0, -1.5, 50.0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out0, _ = rv.fit_lsq_cannon(s, prepared_models, initpar=init)
        out1, _ = rv.fit_lsq_cannon(s, prepared_models, initpar=init, fehprior=(0.0, 0.1))
    feh0 = out0['pars'][0][2]
    feh1 = out1['pars'][0][2]
    assert abs(feh1) < abs(feh0)
    assert abs(feh1) < 0.35


# -------------------------------------------------------------------------
# Fast versions of the numerical kernels must match the direct calculations
# -------------------------------------------------------------------------

def test_lagsum_matches_direct_sum():
    """The FFT lag sums must equal the explicit sums at every lag."""
    rng = np.random.default_rng(0)
    n = 500
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    lag = np.arange(-60, 61)
    direct = [np.sum(a[0:n-k]*b[k:]) if k > 0 else np.sum(b[0:n+k]*a[-k:]) for k in lag]
    np.testing.assert_allclose(rv._lagsum(a, b, lag), direct, atol=1e-10)


def test_convolve_sparse_matches_direct_sum():
    """The cached sparse convolution must equal a direct, edge-normalized sum."""
    rng = np.random.default_rng(1)
    npix, nlsf = 80, 9
    hlf = nlsf//2
    flux = rng.uniform(0.5, 1.0, npix)
    # Two different LSFs, to check that the cache does not mix them up
    for sigma in [1.0, 1.7]:
        lsf = np.exp(-0.5*((np.arange(nlsf)-hlf)/sigma)**2)*np.ones((npix, 1))
        lsf /= np.sum(lsf, axis=1)[:, None]
        original = lsf.copy()
        direct = np.zeros(npix)
        for i in range(npix):
            pix = np.arange(i-hlf, i+hlf+1)
            good = (pix >= 0) & (pix < npix)
            direct[i] = np.sum(flux[pix[good]]*lsf[i, good])/np.sum(lsf[i, good])
        # The second call uses the cache
        for _ in range(2):
            np.testing.assert_allclose(utils.convolve_sparse(flux, lsf), direct, rtol=1e-12)
        np.testing.assert_array_equal(lsf, original)


def test_cubic_interp_matches_interp1d():
    """cubic_interp must match interp1d, including outside of the range."""
    from scipy.interpolate import interp1d
    x = np.linspace(0.0, 10.0, 200)
    y = np.sin(x)
    xout = np.linspace(-0.5, 10.5, 333)
    ref = interp1d(x, y, kind='cubic', bounds_error=False, fill_value=np.nan)(xout)
    np.testing.assert_allclose(utils.cubic_interp(x, y, xout), ref, atol=1e-12)
    y[5] = np.nan
    assert np.all(np.isnan(utils.cubic_interp(x, y, xout)))


def test_specxcorr_nearly_flat_ccf(monkeypatch):
    """
    A CCF with an extremely weak peak does not crash the fit of the peak.

    The first guess of the height used to be below its lower limit of 0.001.
    """
    def weak_ccf(template, spec, lag, err):
        """CCF with a peak of 0.0005 at a lag of 12 pixels."""
        return 5e-4*np.exp(-0.5*((lag-12)/5.0)**2), np.full(len(lag), 1e-3)
    monkeypatch.setattr(rv, 'ccorrelate', weak_ccf)
    wave = 15200*10**(6e-6*np.arange(4000.0))
    flux = 1+0.01*np.random.default_rng(1).standard_normal(4000)
    out = rv.specxcorr(wave, np.ones(4000), flux, np.full(4000, 0.01), maxlag=200)
    assert out['xshift'][0] == pytest.approx(12, abs=4)
    assert np.isfinite(out['chisq'][0])
