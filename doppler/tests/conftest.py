"""Shared pytest fixtures and options for the doppler tests."""

import warnings

import numpy as np
import pytest


def pytest_addoption(parser):
    parser.addoption('--runslow', action='store_true', default=False,
                     help='run the slow validation tests (full fits of injected spectra)')


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: slow validation test, needs --runslow')


def pytest_collection_modifyitems(config, items):
    if config.getoption('--runslow'):
        return
    skip_slow = pytest.mark.skip(reason='needs --runslow')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture(scope='session')
def apvisit():
    """APOGEE apVisit test spectrum, prepared (normalized and masked)."""
    import doppler
    from doppler import utils
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        spec = doppler.read(utils.datadir()+'apVisit-r13-9518-57729-104.fits')
        spec = utils.specprep(spec)
    return spec


@pytest.fixture(scope='session')
def prepared_models(apvisit):
    """Cannon models prepared (LSF-convolved, interpolated) for the apVisit spectrum."""
    from doppler import cannon
    pm = cannon.models.copy()
    pm.prepare(apvisit)
    return pm


def make_injected(spec, models, teff, logg, feh, vrel, snr, seed):
    """Noisy model spectrum with known labels and RV on the spectrum's wavelengths and LSF."""
    rng = np.random.default_rng(seed)
    m = models(teff=teff, logg=logg, feh=feh, rv=vrel)
    s = spec.copy()
    s.flux = m.flux + rng.standard_normal(m.flux.shape)/snr
    s.err = np.ones(m.flux.shape)/snr
    s.mask = np.zeros(m.flux.shape, bool)
    s.normalized = True
    s._cont = np.ones(m.flux.shape)
    return s
