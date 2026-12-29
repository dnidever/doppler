"""Validation tests: full fits of injected spectra and of real APOGEE spectra.

These run the complete fitting pipeline and take a few seconds per fit, so
they are skipped unless pytest is run with --runslow:

    pytest doppler/tests --runslow

The injected spectra are generated with doppler's own Cannon models on the
wavelength grid and LSF of a real APOGEE visit, so they test the fitting
algorithm (initial grid, least squares, fine RV grid, uncertainties), not the
accuracy of the models themselves.
"""

import warnings

import numpy as np
import pytest

import doppler
from doppler import rv, utils
from doppler.spec1d import Spec1D

from conftest import make_injected

pytestmark = pytest.mark.slow

# (teff, logg, feh, vrel, snr, seed)
INJECTIONS = [
    # cool, solar and mildly metal-poor
    (4800.0, 2.5,  0.0,  -33.19, 50, 1),
    (4800.0, 2.5, -1.0,  121.77, 50, 2),
    (6000.0, 4.3,  0.0,  165.67, 50, 3),
    (7000.0, 4.0, -0.5, -170.56, 50, 4),
    # metal-poor giants and dwarf: used to be fit with the hot-star model
    (4800.0, 1.5, -2.0,  168.52, 50, 5),
    (4500.0, 1.0, -2.4, -138.81, 50, 6),
    (5800.0, 4.3, -2.0,  -30.57, 50, 7),
    # hot stars: used to stall in the least-squares fit
    (9000.0, 4.0,  0.0,   35.61, 50, 8),
    (12000.0, 4.0, 0.0,  169.35, 50, 9),
    (15000.0, 4.0, 0.0,  -54.52, 50, 10),
    (20000.0, 4.0, 0.0,  -94.37, 50, 11),
    # low S/N
    (4800.0, 2.5,  0.0,   87.30, 15, 12),
    (4800.0, 1.5, -2.0,  -62.10, 15, 13),
]


def run_fit(spec):
    """
    Fit a spectrum with the Cannon models, without warnings.

    Parameters
    ----------
    spec : Spec1D object
        Spectrum to fit.

    Returns
    -------
    out : numpy structured array element
        The row of best-fit values from fit_cannon().
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out, model, specm = rv.fit_cannon(spec)
    return out[0]


@pytest.mark.parametrize('teff,logg,feh,vrel,snr,seed', INJECTIONS)
def test_injected_rv_and_labels(apvisit, prepared_models, teff, logg, feh, vrel, snr, seed):
    """
    The RV and labels of an injected spectrum must be recovered.

    Parameters
    ----------
    apvisit : Spec1D object
        Spectrum that supplies the wavelengths and LSF (fixture).
    prepared_models : DopplerCannonModelSet object
        Cannon models prepared for `apvisit` (fixture).
    teff, logg, feh : float
        Injected Teff (K), logg (dex) and [Fe/H] (dex).
    vrel : float
        Injected radial velocity (km/s).
    snr : float
        Signal-to-noise ratio per pixel.
    seed : int
        Seed of the random number generator.
    """
    spec = make_injected(apvisit, prepared_models, teff, logg, feh, vrel, snr, seed)
    o = run_fit(spec)
    drv = o['vrel']-vrel
    # RV within 4 sigma (with a small floor for numerical precision)
    assert abs(drv) < max(4*o['vrelerr'], 0.1), (drv, o['vrelerr'])
    # Uncertainty must be realistic, not the old ~0.01 km/s values for hot stars
    assert o['vrelerr'] > 0
    # Labels: the fit must stay in the right part of parameter space
    if teff < 8000:
        assert abs(o['teff']-teff) < 300
        assert abs(o['logg']-logg) < 0.5
        assert abs(o['feh']-feh) < 0.3
    else:
        assert abs(o['teff']-teff)/teff < 0.1
        assert abs(o['logg']-logg) < 0.5


def test_injected_rv_ensemble_scatter(apvisit, prepared_models):
    """Normalized RV residuals of a cool-star ensemble should be ~unit Gaussian."""
    z = []
    for seed in range(8):
        rng = np.random.default_rng(100+seed)
        vrel = rng.uniform(-200, 200)
        spec = make_injected(apvisit, prepared_models, 4800.0, 2.5, -0.5, vrel, 30, 100+seed)
        o = run_fit(spec)
        z.append((o['vrel']-vrel)/o['vrelerr'])
    z = np.array(z)
    assert abs(np.mean(z)) < 1.5
    assert 0.3 < np.std(z) < 3.0


def test_real_apvisit_regression():
    """APOGEE apVisit test spectrum: RV and labels must stay stable."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        spec = doppler.read(utils.datadir()+'apVisit-r13-9518-57729-104.fits')
        out, model, specm = rv.fit_cannon(spec)
    o = out[0]
    assert o['vhelio'] == pytest.approx(-81.97, abs=0.15)
    assert o['teff'] == pytest.approx(4667, abs=100)
    assert o['logg'] == pytest.approx(2.29, abs=0.2)
    assert o['feh'] == pytest.approx(-0.14, abs=0.1)
    assert o['chisq'] < 3


def test_real_apvisit_cannon_payne_agree():
    """Cannon and Payne RVs for the same spectrum should agree."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        spec = doppler.read(utils.datadir()+'apVisit-r13-9518-57729-104.fits')
        cout, _, _ = rv.fit_cannon(spec.copy())
        try:
            pout, _, _ = rv.fit_payne(spec.copy(), fitparams=['TEFF','LOGG','FE_H','ALPHA_H','RV'])
        except (FileNotFoundError, OSError) as e:
            pytest.skip('Payne model files not available: '+str(e))
    assert abs(cout['vhelio'][0]-pout['vhelio'][0]) < 0.3


def test_payne_model_reused_for_second_spectrum(apvisit):
    """A Payne model prepared for one spectrum must work for a different one."""
    from doppler import payne
    try:
        model = payne.load_models()
    except (FileNotFoundError, OSError) as e:
        pytest.skip('Payne model files not available: '+str(e))
    labels = {'TEFF': 4800.0, 'LOGG': 2.5, 'FE_H': 0.0, 'RV': 0.0}
    # Second spectrum with different wavelengths, so the LSF array differs
    npix = 3000
    wave = np.linspace(15200.0, 15700.0, npix)
    other = Spec1D(np.ones(npix), err=np.ones(npix)*0.01, wave=wave,
                   mask=np.zeros(npix, bool), lsfsigma=wave/22500.0/2.35482,
                   lsftype='Gaussian', lsfxtype='Wave')
    fresh = payne.load_models()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.prepare(apvisit)
        model.prepare(other)
        fresh.prepare(other)
        reused = model(model.mklabels(labels)).flux
        expected = fresh(fresh.mklabels(labels)).flux
    np.testing.assert_allclose(reused, expected)
