"""Unit tests of the helper functions in doppler.utils."""

import numpy as np
import pytest

from doppler import utils
from doppler.spec1d import Spec1D

CSPEED = 2.99792458e5  # km/s


def line_profile(wave, center=15500.0, sigma=0.05):
    """
    Continuum of 1 with a narrow Gaussian absorption line.

    Parameters
    ----------
    wave : numpy array
        Wavelengths (A).
    center : float, optional
        Line center (A).
    sigma : float, optional
        Gaussian sigma (A).

    Returns
    -------
    flux : numpy array
        The flux.
    """
    return 1-0.5*np.exp(-0.5*((wave-center)/sigma)**2)


def moments(wave, flux):
    """
    Equivalent width, centroid and standard deviation of an absorption line.

    Parameters
    ----------
    wave : numpy array
        Wavelengths (A).
    flux : numpy array
        Normalized flux.

    Returns
    -------
    ew, cen, sig : float
        Equivalent width, centroid and standard deviation (A).
    """
    d = 1-flux
    dw = np.gradient(wave)
    ew = np.sum(d*dw)
    cen = np.sum(d*wave*dw)/ew
    return ew, cen, np.sqrt(np.sum(d*(wave-cen)**2*dw)/ew)


@pytest.mark.parametrize('direction', [1, -1])
def test_w2p_p2w_round_trip(direction):
    """Wavelength to pixel and back, for increasing and decreasing wavelengths."""
    disp = (5000+0.5*np.arange(500)+1e-5*np.arange(500)**2)[::direction]
    x = np.linspace(-20.0, 519.0, 77)     # includes extrapolation at both ends
    np.testing.assert_allclose(utils.w2p(disp, utils.p2w(disp, x)), x, atol=0.01)


def test_w2p_no_extrapolation():
    """Outside of the range is NaN if extrapolation is turned off."""
    disp = np.linspace(5000, 5100, 101)
    x = utils.w2p(disp, np.array([4990.0, 5050.0, 5110.0]), extrapolate=False)
    assert np.isnan(x[0]) and np.isnan(x[2]) and x[1] == pytest.approx(50)


def test_gausskernel_width_is_fwhm():
    """The Gaussian kernel is normalized and vgauss is its FWHM."""
    wave = np.linspace(15400, 15600, 4001)
    kernel = utils.gausskernel(wave, 20.0)
    np.testing.assert_allclose(kernel.sum(axis=1), 1.0)
    x = np.arange(kernel.shape[1])-kernel.shape[1]//2
    sig = np.sqrt(np.sum(kernel[2000]*x**2))*0.05
    # Truncated at 3 sigma, so slightly narrower
    assert sig*2.3548/15500*CSPEED == pytest.approx(20.0, rel=0.03)


@pytest.mark.parametrize('logwave', [False, True])
@pytest.mark.parametrize('kw', [{'vgauss': 15.0}, {'vsini': 25.0}, {'vgauss': 10.0, 'vsini': 25.0},
                                {'vgauss': 0.01, 'vsini': 25.0}])
def test_broaden_conserves_line(logwave, kw):
    """
    Broadening keeps the equivalent width and centroid, and adds the right width.

    The last case has a negligible vgauss, which must not switch off the rotation.
    """
    wave = np.linspace(15480, 15520, 4001)
    if logwave:
        wave = np.geomspace(15480, 15520, 4001)
    flux = line_profile(wave)
    ew0, cen0, sig0 = moments(wave, flux)
    s = slice(300, -300)     # away from the edges
    ew, cen, sig = moments(wave[s], utils.broaden(wave, flux, **kw)[s])
    assert ew == pytest.approx(ew0, rel=1e-3)
    assert cen == pytest.approx(cen0, abs=0.01)
    # Variance of the rotational profile (Gray) with limb darkening of 0.6 is vsini^2*0.23
    eps = 0.6
    var = (kw.get('vgauss', 0)/2.3548)**2
    var += kw.get('vsini', 0)**2*((1-eps)/4+eps/5*(2/3))/(1-eps/3)
    expected = np.sqrt(sig0**2+var*(15500/CSPEED)**2)
    assert sig == pytest.approx(expected, rel=0.03)


def test_broaden_none_is_noop():
    """No broadening requested returns the same flux."""
    wave = np.linspace(15480, 15520, 1001)
    flux = line_profile(wave)
    np.testing.assert_array_equal(utils.broaden(wave, flux), flux)
    np.testing.assert_array_equal(utils.broaden(wave, flux, vgauss=0.0, vsini=0.0), flux)


def test_make_logwave_scale():
    """The new scale is logarithmic, covers +/-vel, and contains the first wavelength."""
    wave = np.linspace(15200, 15800, 2000)
    lw = utils.make_logwave_scale(wave, vel=500.0)
    dlog = np.diff(np.log(lw))
    np.testing.assert_allclose(dlog, dlog[0], rtol=1e-3)
    assert lw[0] <= 15200*(1-500/CSPEED)+0.5 and lw[-1] >= 15800*(1+500/CSPEED)-0.5
    assert np.min(np.abs(lw-wave[0])) < 1e-6


def test_make_logwave_scale_multiorder():
    """Each order keeps its own starting wavelength and they all share one step."""
    wave = np.array([np.linspace(15200, 15400, 1000), np.linspace(15900, 16100, 1000)]).T
    lw = utils.make_logwave_scale(wave, vel=100.0)
    assert lw.ndim == 2 and lw.shape[1] == 2
    step = np.median(np.diff(np.log(lw), axis=0), axis=0)
    assert step[0] == pytest.approx(step[1], rel=1e-3)
    for i in range(2):
        assert np.min(np.abs(lw[:, i]-wave[0, i])) < 1e-6


@pytest.mark.parametrize('name, expected', [
    ('/a/b/star.fits', ('/a/b', 'star', '.fits')),
    ('star.fits.gz', ('', 'star', '.fits.gz')),
    ('dir/star.fit.fz', ('dir', 'star', '.fit.fz')),
    ('dir/star.txt', ('dir', 'star.txt', '')),
])
def test_splitfilename(name, expected):
    """Directory, base and FITS extension.  Other extensions stay in the base."""
    assert utils.splitfilename(name) == expected


def test_maskoutliers():
    """Positive spikes and negative pixels are masked, ordinary lines are not."""
    rng = np.random.default_rng(3)
    wave = np.linspace(15200, 15800, 2000)
    flux = 100*(1+rng.standard_normal(2000)*0.01)
    flux[500], flux[900] = 300.0, -20.0
    flux[1200:1203] = 60.0        # absorption line
    spec = Spec1D(flux, err=np.ones(2000), wave=wave, mask=np.zeros(2000, bool))
    out = utils.maskoutliers(spec)
    assert out.mask[500] and out.mask[900] and out.err[500] == 1e30
    assert not out.mask[1200:1203].any()
    assert spec.flux[500] == 300.0       # input is not changed


def test_specprep_all_masked_raises():
    """An entirely masked spectrum gives a clear error."""
    spec = Spec1D(np.ones(100), err=np.ones(100), wave=np.linspace(5000, 5100, 100),
                  mask=np.ones(100, bool))
    with pytest.raises(ValueError, match='masked'):
        utils.specprep(spec)
