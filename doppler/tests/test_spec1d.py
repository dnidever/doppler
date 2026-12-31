"""Unit tests of the Spec1D class, continuum() and combine()."""

import numpy as np
import pytest

from doppler import reader
from doppler.spec1d import Spec1D, combine, continuum


def make_spec(npix=400, norder=1, snr=50.0, seed=0, **kwargs):
    """
    Simple spectrum with a sloped continuum and a few lines.

    Parameters
    ----------
    npix : int, optional
        Number of pixels per order.
    norder : int, optional
        Number of orders.
    snr : float, optional
        Signal-to-noise ratio.
    seed : int, optional
        Seed of the random number generator.
    **kwargs
        Passed to Spec1D.

    Returns
    -------
    spec : Spec1D object
        The spectrum.  Orders are 60 A apart.
    """
    rng = np.random.default_rng(seed)
    wave = np.array([5000+60*o+0.1*np.arange(npix) for o in range(norder)]).T
    flux = 1000*(1+0.002*(wave-5000))
    for c in np.arange(5005.0, 5000+60*norder, 7.0):
        flux *= 1-0.4*np.exp(-0.5*((wave-c)/0.25)**2)
    err = flux/snr
    flux = flux+rng.standard_normal(flux.shape)*err
    sigma = np.full(wave.shape, 0.12)
    if norder == 1:
        wave, flux, err, sigma = [a.flatten() for a in (wave, flux, err, sigma)]
    kw = dict(err=err, wave=wave, mask=np.zeros(wave.shape, bool), lsfsigma=sigma, lsfxtype='Wave')
    kw.update(kwargs)
    return Spec1D(flux, **kw)


@pytest.mark.parametrize('norder', [1, 3])
def test_shapes(norder):
    """Basic size properties of single- and multi-order spectra."""
    s = make_spec(norder=norder)
    assert (s.npix, s.norder, s.size) == (400, norder, 400*norder)
    assert s.wrange[0] == pytest.approx(5000)
    assert s.wrange[1] == pytest.approx(5039.9+60*(norder-1))
    assert s.snr == pytest.approx(50, rel=0.1)
    assert 'Dimensions' in repr(s)


def test_mismatched_shapes_raise():
    """Arrays with different sizes are rejected."""
    for name in ['err', 'mask']:
        with pytest.raises(ValueError):
            Spec1D(np.ones(10), **{'wave': np.arange(10.)+5000, name: np.ones(9)})


def test_list_of_orders_input():
    """Orders of different lengths can be given as lists, and are padded."""
    s = Spec1D([np.ones(10), np.full(6, 2.0)], err=[np.ones(10), np.ones(6)],
               wave=[5000+np.arange(10.), 6000+np.arange(6.)])
    assert s.norder == 2 and list(s.numpix) == [10, 6]
    assert s[1].npix == 6 and np.all(s[1].flux == 2)


def test_getitem():
    """Orders and slices refer to the same data."""
    s = make_spec(norder=3)
    assert len(list(s)) == 3
    np.testing.assert_array_equal(s[1].flux, s.flux[:, 1])
    np.testing.assert_array_equal(s[10:20, 2].wave, s.wave[10:20, 2])
    assert s[1].lsf.sigma().shape == (400,)
    with pytest.raises(IndexError):
        s[3]


def test_arithmetic():
    """Operators act on the flux and errors, with scalars on either side."""
    s = make_spec()
    np.testing.assert_allclose((s+5).flux, s.flux+5)
    np.testing.assert_allclose((5+s).flux, s.flux+5)
    np.testing.assert_allclose((s-5).flux, s.flux-5)
    np.testing.assert_allclose((5-s).flux, 5-s.flux)
    np.testing.assert_allclose((s*2).err, s.err*2)
    np.testing.assert_allclose((s/2).err, s.err/2)
    inv = 1/s
    np.testing.assert_allclose(inv.flux, 1/s.flux)
    np.testing.assert_allclose(inv.err, s.err/s.flux**2)
    np.testing.assert_allclose((s+s).err, np.sqrt(2)*s.err)
    with pytest.raises(ValueError):
        s+make_spec(npix=300)


def test_copy_is_independent():
    """Changing a copy leaves the original alone, and user attributes are kept."""
    s = make_spec()
    s.star = 'HD1'
    c = s.copy()
    c.flux[:] = 0
    c.lsf._sigma[:] = 9
    assert c.star == 'HD1'
    assert np.all(s.flux > 0) and np.all(s.lsf._sigma < 1)


def test_wavevac_conversion():
    """Air/vacuum conversion has the right size and sign, and is reversible."""
    s = make_spec(wavevac=True)
    w0 = s.wave.copy()
    s.wavevac = False
    # 1.39 A at 5000 A
    np.testing.assert_allclose(w0-s.wave, 1.39, atol=0.03)
    s.wavevac = True
    np.testing.assert_allclose(s.wave, w0, atol=1e-3)


@pytest.mark.parametrize('norder', [1, 2])
def test_wave2pix_pix2wave(norder):
    """The spectrum's own wavelength/pixel conversions agree with its wavelengths."""
    s = make_spec(norder=norder)
    x = np.array([10.0, 100.5, 350.0])
    w = s.pix2wave(x, order=norder-1)
    np.testing.assert_allclose(w, 5000+60*(norder-1)+0.1*x, atol=1e-6)
    np.testing.assert_allclose(s.wave2pix(w, order=norder-1), x, atol=1e-5)
    np.testing.assert_allclose(s.dispersion(order=norder-1), 0.1, atol=1e-6)


@pytest.mark.parametrize('norder', [1, 2])
def test_continuum_and_normalize(norder):
    """The continuum follows the true one, and normalize() divides by it only once."""
    s = make_spec(npix=2000, norder=norder, snr=200)
    true = 1000*(1+0.002*(s.wave-5000))
    f0 = s.flux.copy()
    ratio = continuum(s)/true
    assert np.median(ratio) == pytest.approx(1.0, abs=0.02)
    assert np.percentile(np.abs(ratio-1), 90) < 0.05
    s.normalize()
    np.testing.assert_allclose(s.flux*s.cont, f0)
    f1 = s.flux.copy()
    s.normalize()
    np.testing.assert_array_equal(s.flux, f1)


def test_interp():
    """Interpolation onto new wavelengths keeps the flux, mask, LSF and air/vacuum state."""
    s = make_spec(snr=1e5, wavevac=False)
    s.mask[200] = True
    new = s.interp(np.linspace(5010.03, 5030.03, 201))
    np.testing.assert_allclose(new.flux, np.interp(new.wave, s.wave, s.flux), rtol=0.02)
    assert new.mask.sum() >= 1
    np.testing.assert_allclose(new.lsf.sigma(), 0.12, rtol=1e-3)
    assert new.wavevac is False


def test_trim():
    """Trimming keeps only the requested range in all arrays."""
    s = make_spec()
    s.trim(5010.0, 5020.0)
    assert s.wave.min() >= 5010 and s.wave.max() <= 5020
    assert s.flux.shape == s.err.shape == s.mask.shape == s.wave.shape
    assert s.lsf.npix == s.npix
    with pytest.raises(ValueError):
        s.trim(9000, 9100)


@pytest.mark.parametrize('mean', [True, False])
def test_rebin(mean):
    """Rebinning averages or sums the flux and combines errors in quadrature."""
    s = make_spec()
    f, e = s.flux.copy(), s.err.copy()
    s.rebin(4, mean=mean)
    scale = 4 if mean else 1
    np.testing.assert_allclose(s.flux, f.reshape(-1, 4).sum(axis=1)/scale)
    np.testing.assert_allclose(s.err, np.sqrt((e**2).reshape(-1, 4).sum(axis=1))/scale)
    assert s.npix == 100


def test_append_and_remove_order():
    """Appending a spectrum adds an order, including its LSF."""
    a, b = make_spec(norder=2), make_spec(norder=2, seed=1)
    b.lsf._sigma = b.lsf._sigma*2
    a.append(b)
    assert a.norder == 4 and len(a.numpix) == 4
    np.testing.assert_allclose(a.lsf.sigma(order=3), 0.24)
    a.remove_order(0)
    assert a.norder == 3
    np.testing.assert_array_equal(a.flux[:, 1], b.flux[:, 0])


def test_flatten():
    """Orders are stacked into one long spectrum."""
    s = make_spec(norder=3)
    f = s.flatten()
    assert f.ndim == 1 and f.npix == 1200
    np.testing.assert_array_equal(f.flux[400:800], s.flux[:, 1])


def test_combine_averages_the_spectra():
    """The stack is the weighted mean of all spectra, not only of the first one."""
    specs = [make_spec(snr=snr) for snr in (20, 20, 20)]
    for i, s in enumerate(specs):
        s.flux = np.full(400, 10.0*(i+1))
        s.err = np.full(400, 1.0)
    specs[2].err[:] = 2.0
    specs[0].mask[100] = True
    for s in specs:
        s.mask[200] = True
    c = combine(specs)
    expected = (10+20+30/4)/(2+1/4)
    np.testing.assert_allclose(c.flux[5:95], expected, rtol=1e-6)
    np.testing.assert_allclose(c.err[5:95], 1/np.sqrt(2.25), rtol=1e-6)
    assert c.flux[100] == pytest.approx((20+30/4)/(1+1/4), rel=1e-6)
    assert c.mask[200] and not c.mask[100]
    np.testing.assert_array_equal(c.wave, specs[0].wave)


@pytest.mark.parametrize('norder', [1, 2])
@pytest.mark.parametrize('wavevac', [True, False])
def test_write_read_round_trip(tmp_path, norder, wavevac):
    """A saved spectrum comes back the same."""
    s = make_spec(norder=norder, wavevac=wavevac, instrument='TEST')
    s.normalize()
    s.bc = 12.3
    s.star = 'HD1'
    fname = str(tmp_path/'spec.fits')
    s.write(fname)
    r = reader.read(fname)
    assert r.reader == 'spec1d'
    for name in ['flux', 'err', 'wave', 'mask', '_cont']:
        np.testing.assert_allclose(getattr(r, name), getattr(s, name), err_msg=name)
    np.testing.assert_allclose(r.lsf.sigma(order=norder-1), s.lsf.sigma(order=norder-1))
    assert r.lsf.xtype == s.lsf.xtype
    assert (r.wavevac, r.normalized, r.bc) == (wavevac, True, 12.3)
    assert r.instrument == 'TEST' and r.star == 'HD1'
