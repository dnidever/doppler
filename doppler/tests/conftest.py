"""Shared pytest fixtures and options for the doppler tests."""

import warnings

import numpy as np
import pytest


def pytest_addoption(parser):
    """
    Add the --runslow command-line option.

    Parameters
    ----------
    parser : pytest.Parser
        The pytest command-line parser.
    """
    parser.addoption('--runslow', action='store_true', default=False,
                     help='run the slow validation tests (full fits of injected spectra)')


def pytest_configure(config):
    """
    Register the "slow" marker.

    Parameters
    ----------
    config : pytest.Config
        The pytest configuration object.
    """
    config.addinivalue_line('markers', 'slow: slow validation test, needs --runslow')


def pytest_collection_modifyitems(config, items):
    """
    Skip the tests marked "slow" unless --runslow is given.

    Parameters
    ----------
    config : pytest.Config
        The pytest configuration object.
    items : list
        The collected test items.  Modified in place.
    """
    if config.getoption('--runslow'):
        return
    skip_slow = pytest.mark.skip(reason='needs --runslow')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture(scope='session')
def apvisit():
    """
    APOGEE apVisit test spectrum, prepared (normalized and masked).

    Returns
    -------
    spec : Spec1D object
        The prepared spectrum.
    """
    import doppler
    from doppler import utils
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        spec = doppler.read(utils.datadir()+'apVisit-r13-9518-57729-104.fits')
        spec = utils.specprep(spec)
    return spec


@pytest.fixture(scope='session')
def prepared_models(apvisit):
    """
    Cannon models prepared (LSF-convolved, interpolated) for the apVisit spectrum.

    Parameters
    ----------
    apvisit : Spec1D object
        The prepared apVisit spectrum (fixture).

    Returns
    -------
    pm : DopplerCannonModelSet object
        The prepared models.
    """
    from doppler import cannon
    pm = cannon.models.copy()
    pm.prepare(apvisit)
    return pm


TOY_LABELS = ['TEFF', 'LOGG', 'VTURB', 'C_H', 'O_H', 'MG_H', 'FE_H', 'NI_H']


def make_toy_payne(wavevac=True):
    """
    Small synthetic Payne network whose flux is linear in the labels.

    It has the same structure as the real networks, so all of the Payne fitting
    code can be tested quickly and without downloading the 30 model files.

    Parameters
    ----------
    wavevac : bool, optional
        Whether the wavelengths are in vacuum.  Default is True.

    Returns
    -------
    model : DopplerPayneModel object
        The model, covering 15000-16100 A.
    """
    from doppler import payne
    rng = np.random.default_rng(42)
    wave = np.arange(15000.0, 16100.0, 0.05)
    nlab = len(TOY_LABELS)
    ref = np.array([4800.0, 2.5, 1.5]+[0.0]*(nlab-3))
    xmin = np.array([3000.0, 0.0, 0.0]+[-2.5]*(nlab-3))
    xmax = np.array([8000.0, 5.0, 3.0]+[0.5]*(nlab-3))
    # Flux and its derivative with respect to each label (physical units)
    flux = np.ones(len(wave))
    dflux = np.zeros((len(wave), nlab))
    elements = np.arange(3, nlab)
    for k, center in enumerate(np.sort(rng.uniform(15010, 16090, 400))):
        lo, hi = np.searchsorted(wave, [center-1.5, center+1.5])
        line = np.exp(-0.5*((wave[lo:hi]-center)/0.15)**2)
        flux[lo:hi] -= rng.uniform(0.35, 0.55)*line
        dflux[lo:hi, 0] -= rng.uniform(-1.0e-4, 1.0e-4)*line    # per K
        dflux[lo:hi, 1] -= rng.uniform(-0.05, 0.05)*line        # per dex
        dflux[lo:hi, 2] -= rng.uniform(0.0, 0.06)*line          # per km/s
        dflux[lo:hi, elements[k % len(elements)]] -= 0.13*line  # per dex
    # Two identity layers with a large offset, which keeps leaky_relu() linear
    offset = 50.0
    w2 = dflux*(xmax-xmin)
    b2 = flux+dflux.dot(xmin+0.5*(xmax-xmin)-ref)-w2.sum(axis=1)*offset
    coeffs = (np.eye(nlab), np.eye(nlab), w2, np.full(nlab, offset), np.zeros(nlab), b2, xmin, xmax)
    return payne.DopplerPayneModel(payne.PayneModel(coeffs, wave, list(TOY_LABELS), wavevac=wavevac))


def make_toy_spectrum(model, labels, snr=100.0, seed=1, npix=3000, bc=0.0):
    """
    Noisy spectrum made with the toy Payne model.

    Parameters
    ----------
    model : DopplerPayneModel object
        Model from make_toy_payne().
    labels : dict
        Label values.  Needs at least TEFF, LOGG and FE_H.
    snr : float, optional
        Signal-to-noise ratio per pixel.  Default is 100.
    seed : int, optional
        Seed of the random number generator.
    npix : int, optional
        Number of pixels.  Default is 3000.
    bc : float, optional
        Barycentric correction (km/s).  Default is 0.

    Returns
    -------
    spec : Spec1D object
        Normalized spectrum from 15200 to 15900 A at a resolution of 22500.
    """
    from doppler.spec1d import Spec1D
    rng = np.random.default_rng(seed)
    wave = np.linspace(15200.0, 15900.0, npix)
    spec = Spec1D(np.ones(npix), err=np.full(npix, 1.0/snr), wave=wave, mask=np.zeros(npix, bool),
                  lsfsigma=wave/22500.0/2.35482, lsftype='Gaussian', lsfxtype='Wave',
                  filename='toy%d.fits' % seed)
    mod = model.copy()
    mod.prepare(spec)
    spec.flux = mod(mod.mklabels(labels)).flux+rng.standard_normal(npix)/snr
    spec.normalized = True
    spec._cont = np.ones(npix)
    spec.bc = bc
    return spec


@pytest.fixture(scope='session')
def toy_payne():
    """
    Synthetic Payne model.

    Returns
    -------
    model : DopplerPayneModel object
        The model.  Tests that prepare it must use a copy.
    """
    return make_toy_payne()


@pytest.fixture(scope='session')
def real_payne():
    """
    The real Payne model.  Skips the test if the files are not already there.

    Returns
    -------
    model : DopplerPayneModel object
        The default model.
    """
    from glob import glob
    from doppler import payne, utils
    if len(glob(utils.datadir()+'payne_coolhot_*.npz')) < 30:
        pytest.skip('Payne model files not available, run doppler.download_data()')
    return payne.load_models()


def make_injected(spec, models, teff, logg, feh, vrel, snr, seed):
    """
    Noisy model spectrum with known labels and RV.

    Parameters
    ----------
    spec : Spec1D object
        Spectrum that supplies the wavelengths and LSF.
    models : DopplerCannonModelSet object
        Cannon models prepared for `spec`.
    teff : float
        Effective temperature (K).
    logg : float
        Surface gravity (dex).
    feh : float
        Metallicity, [Fe/H] (dex).
    vrel : float
        Radial velocity (km/s).
    snr : float
        Signal-to-noise ratio per pixel.
    seed : int
        Seed of the random number generator.

    Returns
    -------
    s : Spec1D object
        The synthetic, normalized spectrum with Gaussian noise.
    """
    rng = np.random.default_rng(seed)
    m = models(teff=teff, logg=logg, feh=feh, rv=vrel)
    s = spec.copy()
    s.flux = m.flux + rng.standard_normal(m.flux.shape)/snr
    s.err = np.ones(m.flux.shape)/snr
    s.mask = np.zeros(m.flux.shape, bool)
    s.normalized = True
    s._cont = np.ones(m.flux.shape)
    return s
