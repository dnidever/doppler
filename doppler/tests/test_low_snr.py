"""Velocity search, continuum and masking for faint spectra."""

import warnings

import numpy as np
import pytest

from doppler import rv, utils
from doppler.spec1d import Spec1D

SAMPLES = np.array([(5000.0, 4.0, 0.0), (9000.0, 4.0, 0.0), (99999.0, 4.0, 0.0)],
                   dtype=[('teff', float), ('logg', float), ('feh', float)])


def make_model(sample, wave, vel=0.0):
    """
    Toy star with 60 Gaussian lines, which are ten times weaker above 8000 K.

    Parameters
    ----------
    sample : numpy record
        One row of SAMPLES.
    wave : numpy array
        Wavelengths (Angstroms).
    vel : float, optional
        Velocity (km/s).  Default is 0.

    Returns
    -------
    model : Spec1D object or None
        The spectrum, or None if the temperature is not covered.
    """
    if sample['teff'] > 50000:
        return None
    rng = np.random.default_rng(5)
    flux = np.ones(len(wave))
    for center, depth in zip(rng.uniform(4950, 5550, 60), rng.uniform(0.1, 0.5, 60)):
        center = center*(1+vel/rv.cspeed)
        flux -= depth*(0.1 if sample['teff'] > 8000 else 1)*np.exp(-0.5*((wave-center)/0.8)**2)
    return Spec1D(np.maximum(flux, 0.05), wave=wave.copy(), err=np.ones(len(wave)), lsfsigma=np.full(len(wave), 0.8))


def make_spectrum(snr, vel, seed, npix=1200, teff=5000.0):
    """
    Toy spectrum with noise.

    Parameters
    ----------
    snr : float
        Signal-to-noise ratio per pixel.
    vel : float
        Velocity (km/s).
    seed : int
        Seed of the random numbers.
    npix : int, optional
        Number of pixels.  Default is 1200.
    teff : float, optional
        Teff of the row of SAMPLES to use (K).  Default is 5000.

    Returns
    -------
    spec : Spec1D object
        The spectrum, with a continuum of 1.
    """
    wave = np.linspace(5000.0, 5500.0, npix)
    sample = SAMPLES[SAMPLES['teff'] == teff][0]
    spec = make_model(sample, wave, vel)
    spec.err = np.full(npix, 1/snr)
    spec.flux = spec.flux+np.random.default_rng(seed).normal(size=npix)/snr
    spec.mask = np.zeros(npix, bool)
    spec.normalized = True
    return spec


def test_chisqlag_is_a_weighted_fit():
    """The result of the FFTs is the same as fitting the shifted template directly."""
    rng = np.random.default_rng(1)
    spec = make_spectrum(10, 0.0, 2, npix=300)
    spec.err = spec.err*rng.uniform(0.5, 3, 300)
    spec.err[40:50] = 1e30
    template = make_model(SAMPLES[0], spec.wave)
    lag = np.arange(-20, 21)
    dchisq, chisq0, npix = rv.chisqlag(spec, template, lag, npoly=2)
    assert npix == 290
    x = np.linspace(-1, 1, 300)

    def direct(a, k):
        """Chi-squared of a straight line times `a`, shifted by `k` pixels, for the pixels with a template."""
        j = np.arange(300)
        use = (j-k >= 0) & (j-k < 300) & (spec.err < 1e10)
        design = np.vander(x[use], 2)*a[j[use]-k][:, None]/spec.err[use][:, None]
        data = spec.flux[use]/spec.err[use]
        return np.sum((data-design @ np.linalg.lstsq(design, data, rcond=None)[0])**2)

    for i in [0, 7, 20, 33, 40]:
        want = direct(np.ones(300), lag[i])-direct(template.flux, lag[i])
        assert dchisq[i] == pytest.approx(want, abs=1e-3)
    assert lag[np.argmax(dchisq)] == 0


def test_chisqlag_ignores_the_continuum():
    """A sloped continuum does not change the result."""
    spec = make_spectrum(20, 0.0, 3)
    template = make_model(SAMPLES[0], spec.wave)
    lag = np.arange(-50, 51)
    want = rv.chisqlag(spec, template, lag)[0]
    sloped = spec.copy()
    slope = 1.5+np.linspace(-1, 1, spec.npix)
    template.flux = template.flux*1.0
    sloped.flux, sloped.err = spec.flux*3, spec.err*3
    np.testing.assert_allclose(rv.chisqlag(sloped, template, lag)[0], want, rtol=1e-6)
    sloped.flux, sloped.err = spec.flux*slope, spec.err*slope
    assert lag[np.argmax(rv.chisqlag(sloped, template, lag)[0])] == 0


def test_find_starts_bright():
    """A bright spectrum has one velocity, and models that are not covered are skipped."""
    starts = rv.find_starts(make_spectrum(50, 137.0, 4), make_model, SAMPLES)
    assert starts[0]['TEFF'] == 5000
    assert all(s['RV'] == pytest.approx(137, abs=3) for s in starts)
    assert all(s['TEFF'] < 50000 for s in starts)
    with pytest.raises(ValueError, match='do not cover'):
        rv.find_starts(make_spectrum(50, 137.0, 4), make_model, SAMPLES[2:])


@pytest.mark.parametrize('maxvel,right', [([-300, 0], False), ([50, 300], True), ([90, 130], True), (150, True)])
def test_find_starts_velocity_range(maxvel, right):
    """Only velocities in the range are used, also if it does not include zero."""
    starts = rv.find_starts(make_spectrum(50, 112.0, 3), make_model, SAMPLES, maxvel=maxvel)
    vlo, vhi = rv.velocity_range(maxvel)
    assert all(vlo <= s['RV'] <= vhi for s in starts)
    assert (abs(starts[0]['RV']-112) < 5) == right


@pytest.mark.parametrize('maxvel', [[100, -100], [0, 2000], 0, [1, 2, 3], np.nan])
def test_wrong_velocity_range(maxvel):
    """Impossible ranges give an error."""
    with pytest.raises(ValueError):
        rv.velocity_range(maxvel)


def test_ccf_width():
    """Position and width of a Gaussian peak, and NaN at the edge."""
    vel = np.arange(-1000.0, 1000.0, 7.0)
    vpeak, peak, fwhm = rv.ccf_width(vel, 0.8*np.exp(-0.5*((vel-33)/40)**2))
    assert vpeak == pytest.approx(33, abs=0.5)
    assert peak == pytest.approx(0.8, abs=0.01)
    assert fwhm == pytest.approx(40*2.3548, rel=0.01)
    assert np.isnan(rv.ccf_width(vel, np.exp(-0.5*((vel+1000)/40)**2))[2])


def test_final_ccf():
    """The cross-correlation gives the velocity, and is wider for a rotating star or a binary."""
    model = make_model(SAMPLES[0], np.linspace(5000.0, 5500.0, 1200), 100.0)
    single = make_spectrum(50, 130.0, 1)
    ccf = rv.final_ccf(single, model, rv=100.0)
    assert ccf['xcorr_vrel'][0] == pytest.approx(130, abs=3)
    assert ccf['ccpfwhm'][0] == pytest.approx(ccf['autofwhm'][0], rel=0.05)
    assert ccf['vel'][0][np.argmax(ccf['autoccf'][0])] == pytest.approx(100)
    binary = single.copy()
    binary.flux = 0.5*(single.flux+make_spectrum(50, 270.0, 2).flux)
    assert rv.final_ccf(binary, model, rv=100.0)['ccpfwhm'][0] > 1.3*ccf['ccpfwhm'][0]
    single.mask[:] = True
    assert np.isnan(rv.final_ccf(single, model)['ccpfwhm'][0])


def test_find_starts_faint():
    """All plausible velocities of a faint spectrum are returned, up to the maximum number."""
    found, several = 0, 0
    for seed in range(10):
        spec = make_spectrum(1.0, -210.0, seed)
        starts = rv.find_starts(spec, make_model, SAMPLES)
        several += len(starts) > 2
        found += any(abs(s['RV']+210) < 30 for s in starts)
        assert len(starts) <= 6
        assert len(rv.find_starts(spec, make_model, SAMPLES, nvelstarts=0)) <= 2
    assert found >= 9
    assert several >= 5


@pytest.mark.parametrize('usepoly', [False, True])
def test_tweak_is_not_biased_for_faint_spectra(usepoly):
    """The mean continuum correction is 1 when the noise makes many pixels negative."""
    corr = []
    for seed in range(10):
        spec = make_spectrum(1.0, 0.0, seed)
        assert np.mean(spec.flux < 0) > 0.1
        new = rv.tweakcontinuum(spec, make_model(SAMPLES[0], spec.wave), usepoly=usepoly)
        corr.append(np.mean(spec.err/new.err))
    assert np.mean(corr) == pytest.approx(1.0, abs=0.03)


def test_tweak_strength():
    """Bright spectra get the full correction, and faint ones only what is significant."""
    model = make_model(SAMPLES[0], np.linspace(5000.0, 5500.0, 1200))
    wiggle = 1+0.05*np.sin(np.linspace(0, 4*np.pi, 1200))
    spec = make_spectrum(100, 0.0, 1)
    spec.flux, spec.err = spec.flux*wiggle, spec.err*wiggle
    new = rv.tweakcontinuum(spec, model)
    assert np.std((spec.flux/new.flux/wiggle)[100:-100]) < 0.015
    full = rv.tweakcontinuum(spec, model, conterr=1e3)
    np.testing.assert_allclose(new.flux, full.flux, atol=2e-3)
    faint = make_spectrum(1.0, 0.0, 1)
    some, full = [faint.err/rv.tweakcontinuum(faint, model, conterr=c).err for c in [0.05, 1e3]]
    line = lambda y: y-np.polyval(np.polyfit(np.arange(1200), y, 1), np.arange(1200))
    assert np.std(line(some)) < 0.5*np.std(line(full))


def test_negative_noise_is_kept():
    """Only significantly negative pixels are masked, and those without flux."""
    spec = make_spectrum(2.0, 0.0, 1)
    spec.flux[100] = -0.4    # 0.8 sigma
    spec.flux[200] = -6.0    # 12 sigma
    spec.flux[300] = 0.0
    spec.flux[400], spec.err[400] = -0.1, 1e30
    out = utils.specprep(spec.copy())
    np.testing.assert_array_equal(out.mask[[100, 200, 300, 400]], [False, True, True, True])
    out = utils.maskoutliers(spec)
    np.testing.assert_array_equal(out.mask[[100, 200]], [False, True])
    # In a bright spectrum, the same pixel is far below the continuum
    spec = make_spectrum(30.0, 0.0, 1)
    spec.flux[100] = -0.02
    assert utils.maskoutliers(spec).mask[100]


def test_outliers_with_varying_noise():
    """Noisy ends of a spectrum are kept, but sky-line residuals with large errors are masked."""
    spec = make_spectrum(100.0, 0.0, 1)
    rng = np.random.default_rng(2)
    spec.err[:300] = 0.3
    spec.flux[:300] += rng.normal(size=300)*0.3
    spec.flux[800:803], spec.err[800:803] = 1.6, 0.2
    mask = utils.maskoutliers(spec).mask
    assert np.sum(mask[:300]) < 5
    assert np.all(mask[800:803])


def test_continuum_stays_positive():
    """The noise correction does not make the continuum of a very faint spectrum negative."""
    spec = make_spectrum(0.4, 0.0, 1)
    spec.normalized = False
    _, cont, _ = rv.normspec(spec)
    assert np.all(cont > 0)


def test_polynomial_continuum():
    """The best continuum is found, and the derivatives match numerical ones."""
    rng = np.random.default_rng(12)
    x = np.linspace(-1, 1, 400)[:, None]
    cont = 1+np.array([0.2, -0.1])*x+np.array([-0.1, 0.3])*x**3
    line = lambda c, w: 1-0.5*np.exp(-0.5*((x-c)/w)**2)*np.ones(2)
    err = np.full((400, 2), 0.01)
    err[100:120, 0] = 1e30
    flux = line(0.1, 0.05)*cont
    spec = Spec1D(flux.copy(), err=err, wave=np.linspace(5000, 5100, 400)[:, None]+np.array([0, 100.0]),
                  mask=err > 1e20, lsfsigma=np.ones((400, 2)))
    spec.flux[100:120, 0] = 50.0    # bad pixels are ignored
    poly = rv.PolyContinuum(spec)
    np.testing.assert_allclose(poly.solve(line(0.1, 0.05)), cont, atol=1e-6)
    # Derivatives at a wrong position, with noise: the gradient of chi-squared has to be right
    poly.flux = poly.flux+rng.normal(size=flux.shape)*0.01
    model = lambda p: line(p[0], p[1])*poly.solve(line(p[0], p[1]))
    chisq = lambda p: np.sum(((poly.flux-model(p))*poly.weight)**2)
    pars, step = np.array([0.13, 0.06]), 1e-5
    jac = np.array([(line(*(pars+step*e))-line(*(pars-step*e))).flatten()/(2*step) for e in np.eye(2)]).T
    jac = poly.project(line(*pars), poly.solve(line(*pars)), jac)
    resid = ((poly.flux-model(pars))*poly.weight**2).flatten()
    numerical = [(chisq(pars+step*e)-chisq(pars-step*e))/(2*step) for e in np.eye(2)]
    np.testing.assert_allclose(-2*resid @ jac, numerical, rtol=1e-3)


def test_flatten_continuum():
    """The original shape of the spectrum is restored, also for spectra without a continuum."""
    spec = make_spectrum(50, 0.0, 1)
    original = spec.flux.copy()
    shape = np.linspace(1, 3, spec.npix)
    spec.flux, spec.cont = spec.flux/shape, 100*shape
    flat = rv.flatten_continuum(spec)
    np.testing.assert_allclose(flat.flux/original, np.median(flat.flux/original), rtol=1e-6)
    np.testing.assert_allclose(flat.flux*flat.cont, original*100, rtol=1e-6)
    spec = make_spectrum(50, 0.0, 1)
    spec.cont = None
    flat = rv.flatten_continuum(spec)
    np.testing.assert_allclose(flat.flux*flat.cont, spec.flux, rtol=1e-6)


def test_faint_fit_finds_the_velocity():
    """Full Cannon fits of low-resolution optical spectra at S/N 5."""
    from doppler import cannon
    wave = np.linspace(3900.0, 5900.0, 2000)
    models = cannon.models.copy()
    for seed, (teff, logg, feh, vel) in enumerate([(4600, 1.5, -2.0, 210.0), (5700, 4.4, 0.0, -140.0),
                                                   (5300, 3.0, -1.5, 330.0)]):
        blank = Spec1D(np.ones(2000), err=np.full(2000, 0.2), wave=wave, mask=np.zeros(2000, bool),
                       lsfpars=np.array([1.6]), lsftype='Gaussian', lsfxtype='Wave')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            truth = models.copy()
            truth.prepare(blank)
            blank.flux = truth(teff=teff, logg=logg, feh=feh, rv=vel).flux.flatten()
            blank.flux = 100*(blank.flux+np.random.default_rng(seed).normal(size=2000)*0.2)
            blank.err = blank.err*100
            blank.bc = 0.0
            out = rv.fit_cannon(blank, models=models.copy())[0]
        assert abs(out['vrel'][0]-vel) < 5*out['vrelerr'][0]+20


def test_prior_only_decides_between_equal_solutions():
    """The penalty is small, and real hot or fast stars are still found."""
    assert rv.solution_penalty(6000.0, 0.0) == 0
    assert rv.solution_penalty(30000.0, 0.0) == pytest.approx(9.2, abs=0.1)
    assert rv.solution_penalty(6000.0, -900.0) == pytest.approx(9.0)
    spec = make_spectrum(20, 850.0, 7)
    starts = rv.find_starts(spec, make_model, SAMPLES)
    assert starts[0]['RV'] == pytest.approx(850, abs=5)
    spec = make_spectrum(60, 50.0, 8, teff=9000.0)
    grid = SAMPLES.copy()
    grid['teff'][1] = 12000.0     # the weak-lined star is now a hot one
    assert rv.find_starts(spec, make_model, grid)[0]['TEFF'] == 12000


def test_multistart_prior_breaks_a_tie():
    """Two solutions that fit equally well: the common one is chosen with the prior."""
    spec = make_spectrum(3, 0.0, 9)
    model = make_model(SAMPLES[0], spec.wave)

    def lsqfit(fitspec, initpar, tol):
        """Stand-in for a fit that stays at the start."""
        return dict(initpar), model

    def run(starts, **kwargs):
        """Choose between the starts."""
        return rv.fit_multistart(spec, starts, lsqfit, lambda p: model, lambda out: out, tweak=False, **kwargs)[0]

    fast, slow = {'TEFF': 5000, 'RV': 900.0}, {'TEFF': 5000, 'RV': 10.0}
    assert run([fast, slow]) == slow
    assert run([fast, slow], prior=False) == fast
