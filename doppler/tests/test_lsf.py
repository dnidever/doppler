"""Tests for the APOGEE Gauss-Hermite LSF evaluation in doppler.lsf.

The reference is IDL apogeereduce lsf_gh/apgprofile/gausshermitebin:
  GHinpar = [height=1-W0, center, sigma, H0=1, H1, ..., Hn]
  LSF = height/sqrt(2pi) * Int_pixel exp(-w^2/2) * Sum_i H_i He_i(w)/sqrt(i!) dw + wings
"""

import math
import os

import numpy as np
import pytest
from numpy.polynomial import hermite_e

from doppler import lsf as dlsf


def gh_reference(x, height, center, sigma, hcoef, binsize=1.0, nsub=2001):
    """Brute-force binned Gauss-Hermite profile (IDL gausshermitebin definition)."""
    out = np.zeros(len(x))
    for k, xx in enumerate(x):
        xs = np.linspace(xx - 0.5 * binsize, xx + 0.5 * binsize, nsub)
        w = (xs - center) / sigma
        poly = np.zeros_like(w)
        for i, h in enumerate(hcoef):
            c = np.zeros(i + 1)
            c[i] = 1.0
            poly += h * hermite_e.hermeval(w, c) / np.sqrt(math.factorial(i))
        f = np.exp(-0.5 * w**2) * poly
        out[k] = np.sum(0.5*(f[1:]+f[:-1])*np.diff(w))     # trapezoidal rule
    return height * out / np.sqrt(2 * np.pi)


@pytest.mark.parametrize('nherm', range(1, 11))
def test_gausshermitebin_all_orders(nherm):
    """Every Hermite order, including the highest, must be included."""
    rng = np.random.default_rng(nherm)
    hcoef = np.concatenate(([1.0], 0.05 * rng.standard_normal(nherm - 1)))
    x = (np.arange(29) - 14) * 0.5 + 1000.0
    height, center, sigma = 0.9, 1000.2, 1.1
    par = np.tile(np.concatenate(([height, center, sigma], hcoef)), (len(x), 1))
    got = dlsf.gausshermitebin(x, par, 1.0)
    ref = gh_reference(x, height, center, sigma, hcoef)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-7)


def synthetic_lsfarr(horder=5):
    """A packed APOGEE GH LSF parameter array with Horder=horder and Gaussian wings."""
    p = {}
    p['binsize'] = 1.0
    p['Xoffset'] = -1024.0
    p['Horder'] = horder
    p['Porder'] = np.ones(horder + 1, int)
    ghc = np.zeros((horder + 1, 2))
    ghc[0] = [1.15, 1e-4]                      # sigma
    hvals = [0.03, 0.06, -0.02, 0.015, 0.01, -0.008, 0.004, 0.003, -0.002]
    for i in range(1, horder + 1):
        ghc[i] = [hvals[i - 1], 2e-6]
    p['GHcoefs'] = ghc
    p['Wproftype'] = 1
    p['nWpar'] = 2
    p['WPorder'] = np.array([1, 1])
    p['Wcoefs'] = np.array([[0.06, 1e-6], [3.5, 1e-4]])   # W0 (area), W1 (sigma)
    return pack_ghlsf_params(p)


def pack_ghlsf_params(p):
    """Pack a GH LSF dict into the APOGEE LSFPARS layout (inverse of unpack_ghlsf_params)."""
    arr = [p['binsize'], p['Xoffset'], p['Horder']] + list(p['Porder'])
    for i, po in enumerate(p['Porder']):
        arr += list(p['GHcoefs'][i, :po + 1])
    arr += [p['Wproftype'], p['nWpar']] + list(p['WPorder'])
    for i, wo in enumerate(p['WPorder']):
        arr += list(p['Wcoefs'][i, :wo + 1])
    return np.array(arr, float)


def ghlsf_reference(xoff, xcenter, lsfarr):
    p = dlsf.unpack_ghlsf_params(lsfarr)
    xx = xcenter + p['Xoffset']
    sigma = np.polynomial.Polynomial(p['GHcoefs'][0])(xx)
    hcoef = [1.0] + [np.polynomial.Polynomial(p['GHcoefs'][i])(xx) for i in range(1, p['Horder'] + 1)]
    w0 = np.polynomial.Polynomial(p['Wcoefs'][0])(xx)
    w1 = np.polynomial.Polynomial(p['Wcoefs'][1])(xx)
    x = xoff + xcenter
    core = gh_reference(x, 1.0 - w0, xcenter, sigma, hcoef, p['binsize'])
    wpar = np.tile([w0, xcenter, w1], (len(x), 1))
    wings = dlsf.ghwingsbin(x, wpar, p['binsize'], p['Wproftype'])
    return core + wings


@pytest.mark.parametrize('horder', [0, 2, 4, 5, 7, 9])
def test_ghlsf_matches_idl_definition(horder):
    lsfarr = synthetic_lsfarr(horder)
    xoff = (np.arange(29) - 14) * 0.5
    for xc in [100.0, 1000.0, 1950.0]:
        got = dlsf.ghlsf(xoff, np.array([xc]), lsfarr)
        ref = ghlsf_reference(xoff, xc, lsfarr)
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-7)


def test_ghlsf_unit_integral():
    """GH core (height 1-W0) plus wings must integrate to ~1."""
    lsfarr = synthetic_lsfarr(5)
    xoff = np.arange(-60, 61).astype(float)
    out = dlsf.ghlsf(xoff, np.array([500.0, 1024.0, 1800.0]), lsfarr)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-4)


# IDL lsf_gh(offsets+1000, 1000, LSFPARS[*,150]) for apLSF-c-53780015.fits
IDL_53780015_C_F150 = np.array([
    0.00097, 0.00102, 0.00107, 0.00112, 0.00122, 0.00154, 0.00249, 0.00464, 0.00816, 0.01450,
    0.03474, 0.09660, 0.22092, 0.36961, 0.44453, 0.38283, 0.23331, 0.09867, 0.02984, 0.00966,
    0.00600, 0.00420, 0.00253, 0.00159, 0.00124, 0.00112, 0.00107, 0.00102, 0.00097])

APLSF_FILE = os.environ.get(
    'DOPPLER_TEST_APLSF',
    os.path.join(os.path.dirname(__file__), 'data', 'apLSF-c-53780015.fits'))


@pytest.mark.skipif(not os.path.exists(APLSF_FILE),
                    reason='apLSF-c-53780015.fits not available (set DOPPLER_TEST_APLSF)')
def test_ghlsf_matches_idl_apogee_53780015():
    from astropy.io import fits
    pars = fits.getdata(APLSF_FILE, 'LSFPARS')[:, 150]
    xoff = (np.arange(29) - 14) * 0.5
    got = dlsf.ghlsf(xoff, np.array([1000.0]), pars)
    np.testing.assert_allclose(got, IDL_53780015_C_F150, rtol=0, atol=1e-5)


def test_gausshermitelsf_array_anyarray():
    lsfarr = synthetic_lsfarr(5)
    npix = 2048
    pars = np.vstack([lsfarr, lsfarr]).T          # two orders
    wave = np.vstack([np.linspace(15100, 15800, npix), np.linspace(15860, 16430, npix)]).T
    lsf = dlsf.GaussHermiteLsf(wave=wave, pars=pars)
    arr = lsf.array()
    assert arr.ndim == 3 and arr.shape[0] == npix and arr.shape[2] == 2
    assert np.all(np.isfinite(arr))
    np.testing.assert_allclose(arr.sum(axis=1), 1.0, atol=1e-6)   # array() normalizes
    # Peak column agrees with direct ghlsf
    nlsf = arr.shape[1]
    xlsf = np.arange(nlsf) - nlsf // 2
    direct = np.clip(dlsf.ghlsf(xlsf, np.array([1000.0]), lsfarr), 0, None)
    np.testing.assert_allclose(arr[1000, :, 0], direct / direct.sum(), atol=1e-6)
    any1 = lsf.anyarray(np.array([500.0, 1000.5, 1500.0]), xtype='pixels', order=0)
    assert np.all(np.isfinite(any1))
    assert any1.shape[0] == 3


def gaussian_lsf(xtype, norder=1, npix=300):
    """
    GaussianLsf with a constant sigma of 0.3 A (1.5 pixels).

    Parameters
    ----------
    xtype : str
        Units of the sigma, 'Wave' or 'Pixels'.
    norder : int, optional
        Number of orders.
    npix : int, optional
        Number of pixels.

    Returns
    -------
    lsf : GaussianLsf object
        The LSF.
    """
    wave = np.array([6000+100*o+0.2*np.arange(npix) for o in range(norder)]).T
    if norder == 1:
        wave = wave.flatten()
    return dlsf.GaussianLsf(wave=wave, xtype=xtype, sigma=np.full(wave.shape, 0.3 if xtype == 'Wave' else 1.5))


def lsf_sigma(profile):
    """
    Standard deviation of LSF rows, in pixels.

    Parameters
    ----------
    profile : numpy array
        LSF array [Npix,Nlsf].

    Returns
    -------
    sigma : numpy array
        Standard deviation of each row.
    """
    x = np.arange(profile.shape[1])-profile.shape[1]//2
    return np.sqrt(np.sum(profile*x**2, axis=1)/np.sum(profile, axis=1))


@pytest.mark.parametrize('norder', [1, 2])
@pytest.mark.parametrize('xtype', ['Wave', 'Pixels'])
def test_gaussian_lsf_width(xtype, norder):
    """All ways to get the LSF give the same width and unit integral."""
    g = gaussian_lsf(xtype, norder)
    o = norder-1
    full = g.array(order=o)
    if full.ndim == 3:
        full = full[:, :, o]
    for arr in [full, g.anyarray(np.arange(50, 60), order=o),
                g(np.array([50, 150, 250]), order=o)]:
        np.testing.assert_allclose(arr.sum(axis=1), 1.0)
        np.testing.assert_allclose(lsf_sigma(arr), 1.5, rtol=0.03)
    # On a new wavelength scale with half the step the width doubles in pixels
    fine = g.anyarray(6010+100*o+0.1*np.arange(200), xtype='Wave', order=o, original=False)
    np.testing.assert_allclose(lsf_sigma(fine), 3.0, rtol=0.03)


def test_gaussian_lsf_fwhm_and_pars():
    """FWHM is 2.35 sigma, and polynomial coefficients are evaluated in the right units."""
    g = gaussian_lsf('Wave')
    np.testing.assert_allclose(g.fwhm(), 0.3*2.35)
    p = dlsf.GaussianLsf(wave=g.wave, xtype='Pixels', pars=np.array([1.0, 0.01]))
    np.testing.assert_allclose(np.squeeze(p.sigma(np.array([0.0, 100.0]))), [1.0, 2.0])


def test_gaussian_lsf_clean_and_trim():
    """Zeros in the input sigma are replaced, and trimming keeps arrays in step."""
    g = gaussian_lsf('Wave')
    g._sigma[100:103] = 0.0
    g.clean()
    np.testing.assert_allclose(g.sigma(), 0.3, rtol=0.05)
    g.trim(6010.0, 6030.0)
    assert g.npix == len(g.sigma())
    assert g.wave.min() >= 6010 and g.wave.max() <= 6030


@pytest.mark.parametrize('profile', [1, 2])
def test_wings_integral(profile):
    """The LSF wings integrate to their amplitude (also with numpy 1, no np.atan)."""
    x = np.arange(4001.0)-2000
    wings = dlsf.ghwingsbin(x, np.tile([0.1, 0.0, 3.0], (4001, 1)), Wproftype=profile)
    assert np.sum(wings) == pytest.approx(0.1, rel=0.02)
