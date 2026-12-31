"""Tests of the spectrum readers with small synthetic files and the bundled spectra."""

import shutil

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from doppler import reader, utils
from doppler.spec1d import Spec1D

APVISIT = utils.datadir()+'apVisit-r13-9518-57729-104.fits'
BOSS = utils.datadir()+'spec-3586-55181-0500.fits'


def check_basic(spec, name, npix, wavevac):
    """
    Checks that hold for the output of every reader.

    Parameters
    ----------
    spec : Spec1D object
        The spectrum that was read.
    name : str
        Expected reader name.
    npix : int
        Expected number of pixels per order.
    wavevac : bool
        Whether the wavelengths should be in vacuum.
    """
    assert isinstance(spec, Spec1D)
    assert spec.reader == name
    assert spec.npix == npix
    assert spec.wavevac is wavevac
    assert spec.flux.shape == spec.err.shape == spec.wave.shape == spec.mask.shape
    good = ~spec.mask
    assert np.all(np.isfinite(spec.flux[good])) and np.all(spec.err[good] > 0)
    assert np.all(np.isfinite(spec.lsf.sigma()))


def test_apvisit_real_file():
    """The bundled apVisit spectrum, recognized without giving the format."""
    s = reader.read(APVISIT)
    check_basic(s, 'apvisit', s.npix, True)
    assert s.norder == 3 and s.observatory == 'apo' and s.instrument == 'APOGEE'
    assert 15000 < s.wrange[0] < 15200 and 16900 < s.wrange[1] < 17000
    # Resolution of about 22,500
    r = 16000/np.median(s.lsf.fwhm(order=1)*s.dispersion(order=1))
    assert 18000 < r < 27000


def test_apvisit_bad_pixels(tmp_path):
    """NaNs, non-positive errors and flagged pixels are masked with a large error."""
    fname = str(tmp_path/'apVisit-bad.fits')
    shutil.copy(APVISIT, fname)
    with fits.open(fname, mode='update') as h:
        h[1].data[0, 1000] = np.nan
        h[2].data[1, 1100] = 0.0
        h[3].data[2, 1200] |= 1       # BADPIX
        h[3].data[2, 1300] = 2**9     # PERSIST_HIGH, not a reason to mask
    s = reader.read(fname)
    assert s.mask[1000, 0] and s.flux[1000, 0] == 0 and s.err[1000, 0] > 9e29
    assert s.mask[1100, 1] and s.err[1100, 1] > 9e29
    assert s.mask[1200, 2] and not s.mask[1300, 2]


def write_apstar(fname, lsf):
    """
    Write a small apStar-like file.

    Parameters
    ----------
    fname : str
        Output file name.
    lsf : numpy array or None
        LSF coefficients for HDU8.
    """
    npix = 500
    good = np.ones((3, npix), dtype=np.float32)
    primary = fits.PrimaryHDU()
    primary.header['STARFLAG'] = 0
    primary.header['OBJID'] = '2M00000000+0000000'
    flux = fits.ImageHDU(good*100)
    flux.header['CRVAL1'] = 4.179
    flux.header['CDELT1'] = 6e-6
    mask = np.zeros((3, npix), dtype=np.int32)
    mask[0, 50] = 1
    err = good.copy()
    err[0, 60] = 0
    data = [err, mask, good*0.1, good, good, good*0.01]
    table = fits.BinTableHDU(Table({'vhelio': [1.0]}))
    fits.HDUList([primary, flux]+[fits.ImageHDU(d) for d in data]+[fits.ImageHDU(lsf), table]).writeto(fname)


@pytest.mark.parametrize('name, obs', [('apStar-dr17-test.fits', 'apo'), ('asStar-dr17-test.fits', 'lco')])
def test_apstar_without_lsf(tmp_path, name, obs):
    """DR17 apStar files have no LSF, a Gaussian with R=22,500 is used."""
    fname = str(tmp_path/name)
    write_apstar(fname, None)
    s = reader.read(fname)
    check_basic(s, 'apstar', 500, True)
    assert s.observatory == obs
    assert s.flux[0] == pytest.approx(100e-17)
    np.testing.assert_allclose(s.wave[0], 10**4.179)
    np.testing.assert_allclose(s.wave/(s.lsf.sigma()*2.35482), 22500)
    assert s.mask[50] and s.mask[60] and s.mask.sum() == 2


def test_apstar_rejects_other_files():
    """A file of another type gives None, not a crash."""
    assert reader.apstar(BOSS) is None


def test_boss_real_file():
    """The bundled BOSS spectrum."""
    s = reader.read(BOSS)
    check_basic(s, 'boss', s.npix, True)
    assert s.norder == 1 and s.instrument == 'BOSS'
    assert s.wrange[0] < 4000 and s.wrange[1] > 9000
    assert np.all(s.err[s.mask] >= 1e30)
    fwhm = np.median(s.lsf.fwhm()*(s.dispersion() if s.lsf.xtype.lower().startswith('pix') else 1))
    assert 1 < fwhm < 6       # Angstroms


def test_boss_uses_wresl(tmp_path):
    """WRESL (in Angstroms) is preferred for the LSF, and ivar=0 pixels are masked."""
    npix = 300
    ivar = np.full(npix, 4.0)
    ivar[10] = 0
    tab = Table({'flux': np.ones(npix), 'loglam': 3.6+1e-4*np.arange(npix), 'ivar': ivar,
                 'and_mask': np.zeros(npix, int), 'or_mask': np.zeros(npix, int),
                 'wdisp': np.ones(npix), 'sky': np.zeros(npix), 'wresl': np.full(npix, 2.35)})
    cat = Table({'racat': [10.0], 'deccat': [20.0], 'mjd_final': [59000.0]})
    fname = str(tmp_path/'spec-test.fits')
    fits.HDUList([fits.PrimaryHDU(), fits.table_to_hdu(tab), fits.table_to_hdu(cat)]).writeto(fname)
    s = reader.read(fname, format='boss')
    check_basic(s, 'boss', npix, True)
    assert s.lsf.xtype == 'Wave'
    np.testing.assert_allclose(s.lsf.sigma(), 1.0)
    assert s.mask[10] and s.err[10] == 1e30 and s.err[11] == 0.5
    assert s.head['DATE-OBS'].startswith('2020-05-31')
    assert s.head['RA'] == 10.0


def test_mastar(tmp_path):
    """MaStar table with one row per star."""
    npix = 200
    wave = np.geomspace(3600, 10300, npix)
    ivar = np.full(npix, 25.0)
    ivar[5] = 0
    cols = {'FLUX': [np.ones(npix)], 'IVAR': [ivar], 'WAVE': [wave], 'MASK': [np.zeros(npix, int)],
            'DISP': [np.ones(npix)], 'PREDISP': [np.ones(npix)]}
    for c in ['DRPVER', 'MPROCVER', 'MANGAID', 'PLATE', 'IFUDESIGN', 'MJD', 'IFURA', 'IFUDEC', 'OBJRA',
              'OBJDEC', 'PSFMAG', 'MNGTARG2', 'NEXP', 'HELIOV', 'VERR', 'V_ERRCODE', 'MJDQUAL', 'SNR',
              'PARS', 'PARERR']:
        cols[c] = [1.0]
    fname = str(tmp_path/'mastar-test.fits')
    Table(cols).write(fname)
    s = reader.read(fname)     # recognized from its columns
    check_basic(s, 'mastar', npix, True)
    np.testing.assert_allclose(s.wave, wave)
    assert s.mask[5] and s.err[6] == pytest.approx(0.2)


def write_bands(fname, header, npix=400, nband=3):
    """
    Write an IRAF multispec-like image with flux, sigma and mask bands.

    Parameters
    ----------
    fname : str
        Output file name.
    header : dict
        Header keywords.
    npix : int, optional
        Number of pixels.
    nband : int, optional
        Number of bands.  A single band gives a 1-D image.
    """
    data = np.ones((3, 1, npix), dtype=np.float32)*np.array([100., 2., 0.])[:, None, None]
    data[2, 0, 30] = 1
    hdu = fits.PrimaryHDU(data if nband == 3 else data[0, 0])
    hdu.header.update(header)
    hdu.writeto(fname)


def test_imacs(tmp_path):
    """IMACS spectrum with polynomial wavelength coefficients, in air."""
    fname = str(tmp_path/'imacs.fits')
    write_bands(fname, {'NWPAR': 3, 'WPAR1': 4300.0, 'WPAR2': 1.7, 'WPAR3': -4e-6})
    s = reader.read(fname, format='imacs')
    check_basic(s, 'imacs', 400, False)
    x = np.arange(400)
    np.testing.assert_allclose(s.wave, 4300+1.7*x-4e-6*x**2)
    assert s.mask[30] and s.mask.sum() == 1 and np.all(s.err == 2)


@pytest.mark.parametrize('logwave', [False, True])
def test_hydra_bands(tmp_path, logwave):
    """HYDRA spectrum with a linear or logarithmic wavelength scale, in air."""
    fname = str(tmp_path/'hydra.fits')
    head = {'CRVAL1': 5000.0, 'CRPIX1': 1.0, 'CDELT1': 0.5, 'OBSERVAT': 'KPNO'}
    if logwave:
        head.update({'CRVAL1': 3.7, 'CDELT1': 1e-5, 'DC-FLAG': 1})
    write_bands(fname, head)
    s = reader.read(fname, format='hydra')
    check_basic(s, 'hydra', 400, False)
    x = np.arange(400)
    np.testing.assert_allclose(s.wave, 10**(3.7+1e-5*x) if logwave else 5000+0.5*x)
    assert s.mask[30] and s.observatory == 'kpno'


def test_iraf_1d(tmp_path):
    """Plain 1-D image with a linear wavelength scale and Poisson errors."""
    fname = str(tmp_path/'iraf.fits')
    write_bands(fname, {'CRVAL1': 5000.0, 'CRPIX1': 1.0, 'CDELT1': 0.5}, nband=1)
    s = reader.read(fname)
    check_basic(s, 'iraf', 400, s.wavevac)
    np.testing.assert_allclose(s.wave, 5000+0.5*np.arange(400))
    np.testing.assert_allclose(s.err, 10)


def test_missing_file_and_unknown_format(tmp_path):
    """A missing file gives None, an unknown format raises."""
    assert reader.read(str(tmp_path/'nothere.fits')) is None
    with pytest.raises(ValueError, match='not found'):
        reader.read(BOSS, format='nosuchformat')


def test_format_is_case_insensitive():
    """The format name can be given in any case."""
    assert reader.read(BOSS, format='BOSS').reader == 'boss'


def test_register_custom_reader(tmp_path, monkeypatch):
    """A user-supplied reader can be registered and used."""
    monkeypatch.setattr(reader, '_readers', dict(reader._readers))
    fname = str(tmp_path/'my.fits')
    fits.PrimaryHDU(np.arange(10.0)).writeto(fname)

    def myreader(filename):
        """Read the test file into a Spec1D."""
        return Spec1D(fits.getdata(filename), err=np.ones(10), wave=np.arange(10.)+5000)

    reader.register('myreader', myreader)
    assert reader.read(fname, format='myreader').npix == 10
