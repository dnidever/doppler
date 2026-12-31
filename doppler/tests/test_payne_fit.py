"""Fits with a small synthetic Payne network: options, joint fits and MCMC."""

import warnings

import numpy as np
import pytest

from doppler import payne, rv
from conftest import make_toy_payne, make_toy_spectrum

TRUE = {'TEFF': 4700.0, 'LOGG': 2.2, 'FE_H': -0.4, 'ALPHA_H': -0.2, 'RV': 25.0}


def quiet_fit(func, *args, **kwargs):
    """
    Run a fit without its warnings.

    Parameters
    ----------
    func : function
        The fitting function.
    *args, **kwargs
        Passed to the function.

    Returns
    -------
    out
        Output of the function.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return func(*args, **kwargs)


def check_labels(out, true, teff=40, logg=0.12, abund=0.04, rvtol=0.15):
    """
    Compare fitted labels with the true ones.

    Parameters
    ----------
    out : numpy structured array
        Fit output with lower-case label names and `vrel`.
    true : dict
        True labels, upper-case names.
    teff, logg, abund, rvtol : float, optional
        Tolerances (K, dex, dex, km/s).
    """
    tol = {'TEFF': teff, 'LOGG': logg, 'VTURB': 0.15}
    for name, value in true.items():
        if name != 'RV' and name.lower() in out.dtype.names:
            assert out[name.lower()][0] == pytest.approx(value, abs=tol.get(name, abund)), name
    if 'RV' in true and 'vrel' in out.dtype.names:
        assert out['vrel'][0] == pytest.approx(true['RV'], abs=rvtol)


@pytest.mark.parametrize('rvel', [-310.0, 0.0, 25.0, 240.0])
def test_default_fit(toy_payne, rvel):
    """The default five parameters are recovered over a wide range of RV."""
    true = dict(TRUE, RV=rvel)
    spec = make_toy_spectrum(toy_payne, true)
    out, model, specm = quiet_fit(rv.fit_payne, spec, model=toy_payne.copy())
    check_labels(out, true)
    assert 0.8 < out['chisq'][0] < 1.2
    assert 0 < out['vrelerr'][0] < 0.2
    assert model.flux.shape == spec.flux.shape


def test_input_spectrum_is_not_modified(toy_payne):
    """fit_payne() works on a copy."""
    spec = make_toy_spectrum(toy_payne, TRUE)
    flux, err = spec.flux.copy(), spec.err.copy()
    quiet_fit(rv.fit_payne, spec, model=toy_payne.copy())
    np.testing.assert_array_equal(spec.flux, flux)
    np.testing.assert_array_equal(spec.err, err)


def test_barycentric_correction_added(toy_payne):
    """vhelio = vrel + BC."""
    out, _, _ = quiet_fit(rv.fit_payne, make_toy_spectrum(toy_payne, TRUE, bc=-12.5),
                          model=toy_payne.copy())
    assert out['vhelio'][0] == pytest.approx(out['vrel'][0]-12.5, abs=1e-4)


def test_air_wavelengths():
    """An air spectrum gives the same RV as a vacuum one (4.5 A = 80 km/s apart)."""
    model = make_toy_payne()
    spec = make_toy_spectrum(model, TRUE)
    spec.wavevac = False
    out, _, _ = quiet_fit(rv.fit_payne, spec, model=make_toy_payne())
    check_labels(out, TRUE)


def test_fit_vturb(toy_payne):
    """VTURB is recovered when it is fitted."""
    true = dict(TRUE, VTURB=2.2)
    out, _, _ = quiet_fit(rv.fit_payne, make_toy_spectrum(toy_payne, true), model=toy_payne.copy(),
                          fitparams=['TEFF', 'LOGG', 'VTURB', 'FE_H', 'ALPHA_H', 'RV'])
    check_labels(out, true)


def test_fix_vturb_alias_and_case(toy_payne):
    """A fixed value given as lower-case 'vmicro' is used in the fit."""
    true = dict(TRUE, VTURB=2.6)
    spec = make_toy_spectrum(toy_payne, true)
    out, _, _ = quiet_fit(rv.fit_payne, spec, model=toy_payne.copy(), fixparams={'vmicro': 2.6})
    check_labels(out, true)
    assert out['chisq'][0] < 1.1


def test_fix_alpha(toy_payne):
    """A fixed ALPHA_H is used while the iron abundance is fitted."""
    spec = make_toy_spectrum(toy_payne, TRUE)
    out, _, _ = quiet_fit(rv.fit_payne, spec, model=toy_payne.copy(),
                          fitparams=['TEFF', 'LOGG', 'FE_H', 'RV'], fixparams={'ALPHA_H': -0.2})
    check_labels(out, TRUE)
    assert out['chisq'][0] < 1.1


def test_individual_elements(toy_payne):
    """Individual abundances are recovered."""
    true = {'TEFF': 4700.0, 'LOGG': 2.2, 'VTURB': 1.4, 'FE_H': -0.4, 'C_H': -0.6, 'O_H': 0.1,
            'MG_H': -0.1, 'NI_H': -0.45, 'RV': 25.0}
    out, _, _ = quiet_fit(rv.fit_payne, make_toy_spectrum(toy_payne, true), model=toy_payne.copy(),
                          fitparams=list(true))
    check_labels(out, true, abund=0.05)


def test_metal_poor_elements(toy_payne):
    """
    Abundances far below solar are recovered.

    The elements used to start at the solar value, with bounds of 0.75 dex around it.
    """
    true = {'TEFF': 4700.0, 'LOGG': 2.2, 'VTURB': 1.9, 'FE_H': -2.1, 'C_H': -2.35, 'O_H': -1.6,
            'MG_H': -1.8, 'NI_H': -2.2, 'RV': 25.0}
    out, _, _ = quiet_fit(rv.fit_payne, make_toy_spectrum(toy_payne, true), model=toy_payne.copy(),
                          fitparams=list(true))
    check_labels(out, true, abund=0.05)


def test_element_estimate_is_used(toy_payne, monkeypatch):
    """Estimates of elements reach the fit of all parameters, the others start at FE_H or ALPHA_H."""
    starts = []
    original = rv.curve_fit

    def record(*args, **kwargs):
        """Save the starting values."""
        starts.append(np.array(kwargs['p0']))
        return original(*args, **kwargs)
    monkeypatch.setattr(rv, 'curve_fit', record)
    names = ['TEFF', 'LOGG', 'FE_H', 'C_H', 'O_H', 'NI_H', 'RV']
    true = dict(TRUE, C_H=-1.0)
    quiet_fit(rv.fit_payne, make_toy_spectrum(toy_payne, true), model=toy_payne.copy(), fitparams=names,
              estimates={'teff': 4700, 'logg': 2.2, 'fe_h': -0.4, 'c_h': -1.1, 'rv': 25.0}, notweak=True)
    basic, full = starts    # basic parameters first, then all of them
    assert len(basic) == 5 and len(full) == len(names)
    full = dict(zip(names, full))
    assert full['C_H'] == -1.1
    # The basic fit uses one abundance for C, Fe and Ni, so it is a bit too low
    assert full['NI_H'] == full['FE_H'] == pytest.approx(-0.5, abs=0.2)
    assert full['O_H'] == pytest.approx(-0.2, abs=0.1)


def test_elements_start_at_fixed_alpha(toy_payne, monkeypatch):
    """A fixed ALPHA_H has priority over the estimate for the starting values of the elements."""
    starts = []

    def record(*args, **kwargs):
        """Save the starting values and stop."""
        starts.append(kwargs['p0'])
        raise RuntimeError('stop')
    monkeypatch.setattr(rv, 'curve_fit', record)
    spec = quiet_fit(rv.utils.specprep, make_toy_spectrum(toy_payne, TRUE))
    model = toy_payne.copy()
    model.prepare(spec)
    with pytest.raises(RuntimeError):
        rv.fit_lsq_payne(spec, model, initpar=dict(TRUE), fitparams=['TEFF', 'LOGG', 'FE_H', 'O_H', 'NI_H', 'RV'],
                         fixparams={'ALPHA_H': 0.1})
    np.testing.assert_allclose(starts[0][2:5], [-0.4, 0.1, -0.4])


def test_bounds_are_training_limits(toy_payne):
    """Fits may use the whole range of the network, whatever the initial guess is."""
    limits = toy_payne.limits
    assert limits['TEFF'] == (3000.0, 8000.0)
    assert limits['FE_H'] == limits['ALPHA_H'] == (-2.5, 0.5)
    names = ['TEFF', 'LOGG', 'MG_H', 'ALPHA_H', 'RV']
    for start in [[3500.0, 0.5, 0.0, 0.0, 0.0], [7900.0, 4.9, -2.4, 0.4, 300.0]]:
        lo, hi = rv.make_payne_bounds(names, start, limits)
        np.testing.assert_allclose(lo, [3000, 0, -2.5, -2.5, -1000])
        np.testing.assert_allclose(hi, [8000, 5, 0.5, 0.5, 1000])
    # Distributed networks if there are no limits
    lo, hi = payne.mkbounds(['TEFF', 'C_H', 'VMICRO', 'VROT'], [5000.0, 0.0, 1.0, 30.0])
    np.testing.assert_allclose(lo, [3007, -2.94, 0, 10])
    np.testing.assert_allclose(hi, [50000, 1.49, 3, 80])


def test_limits_of_real_networks(real_payne):
    """The default limits are not wider than the range of the distributed networks."""
    for name, (lo, hi) in real_payne.limits.items():
        lower, upper = payne.LABEL_LIMITS.get(name, payne.ELEMENT_LIMITS)
        assert lower >= lo-0.01 and upper <= hi+0.01, name


def test_move_inside_bounds():
    """Starting values outside or on the bounds are moved inside, others are kept."""
    new = rv.move_inside_bounds(np.array([-5.0, 0.0, 4.0, 10.0]), (np.zeros(4), np.full(4, 10.0)))
    np.testing.assert_allclose(new, [0.01, 0.01, 4.0, 9.99])


def test_select_starts():
    """The starting points are good samples of different temperatures."""
    rows = [(1.05, 9.0, 5000, 4.6, -0.5, 0.0), (1.00, 7.0, 4800, 2.0, -0.5, 0.3), (1.10, -80.0, 10000, 4.0, 0.0, 0.0),
            (1.15, 60.0, 25000, 4.0, 0.0, 0.0), (1.90, 0.0, 3500, 4.8, 0.0, 0.0)]
    grid = np.array(rows, dtype=[(n, float) for n in ['chisq', 'vrel', 'teff', 'logg', 'feh', 'alphafe']])
    starts = rv.select_starts(grid, nstarts=4, maxratio=1.5)
    assert [s['TEFF'] for s in starts] == [4800, 10000, 25000]
    assert starts[0] == {'TEFF': 4800, 'LOGG': 2.0, 'FE_H': -0.5, 'ALPHA_H': -0.2, 'RV': 7.0}
    assert len(rv.select_starts(grid, nstarts=2, maxratio=1.5)) == 2


def test_grid_has_all_kinds_of_stars():
    """Metal-poor stars and temperatures near 10,000 K are in the default grid."""
    s = rv.default_xcorr_samples_payne()
    assert np.any((s['feh'] < -2) & (s['teff'] == 6000))
    teff = np.unique(s['teff'])
    assert np.max(teff[1:]/teff[:-1]) < 1.7


def test_input_samples(toy_payne):
    """The columns of the input samples are those in the documentation."""
    spec = make_toy_spectrum(toy_payne, TRUE)
    spec = quiet_fit(rv.utils.specprep, spec)
    samples = rv.default_xcorr_samples_payne()[[2, 11]]
    best, _, grid = rv.fit_xcorrgrid_payne(spec, toy_payne.copy(), samples=samples, returngrid=True)
    assert len(grid) == 2
    assert best['chisq'] == grid['chisq'].min()
    with pytest.raises(ValueError):
        rv.fit_xcorrgrid_payne(spec, toy_payne.copy(), samples=samples[['teff', 'logg', 'feh']])


def test_multistart_keeps_best(toy_payne, monkeypatch):
    """The best of several solutions is returned, and a start that fails is skipped."""
    spec = quiet_fit(rv.utils.specprep, make_toy_spectrum(toy_payne, TRUE))
    model = toy_payne.copy()
    model.prepare(spec)
    good = dict(TEFF=5000, LOGG=3.0, FE_H=0.0, ALPHA_H=0.0, RV=24.0)
    wrong = dict(good, RV=-400.0)   # too far away to find the right RV
    alone = quiet_fit(rv.fit_multistart_payne, spec, model, [wrong])[0]
    assert abs(alone['pars'][0][4]-25) > 50
    for starts in [[wrong, good], [good, wrong]]:
        out, bmodel, newspec = quiet_fit(rv.fit_multistart_payne, spec, model, starts)
        assert bmodel.flux.shape == newspec.flux.shape == spec.flux.shape
        assert out['pars'][0][4] == pytest.approx(25, abs=0.2)
    original = rv.fit_lsq_payne

    def some_fail(*args, initpar=None, **kwargs):
        """Stand-in that does not converge for the wrong start."""
        if initpar['RV'] < 0:
            raise RuntimeError('no convergence')
        return original(*args, initpar=initpar, **kwargs)
    monkeypatch.setattr(rv, 'fit_lsq_payne', some_fail)
    out = quiet_fit(rv.fit_multistart_payne, spec, model, [wrong, good])[0]
    assert out['pars'][0][4] == pytest.approx(25, abs=0.2)
    with pytest.raises(RuntimeError):
        rv.fit_multistart_payne(spec, model, [wrong])


def test_multistart_compares_after_tweak(toy_payne):
    """
    The right solution wins even if the first continuum fits another one better.

    The solutions used to be compared before the continuum was tweaked.
    """
    spec = quiet_fit(rv.utils.specprep, make_toy_spectrum(toy_payne, TRUE))
    x = np.linspace(-1, 1, spec.npix)
    trend = 1+0.05*x**2-0.03*x
    spec.flux = spec.flux*trend
    flux = spec.flux.copy()
    model = toy_payne.copy()
    model.prepare(spec)
    start = dict(TEFF=5000, LOGG=3.0, FE_H=0.0, ALPHA_H=0.0, RV=24.0)
    out, _, newspec = quiet_fit(rv.fit_multistart_payne, spec, model, [start])
    np.testing.assert_array_equal(spec.flux, flux)    # input is not changed
    assert np.std((newspec.cont/spec.cont/trend)[100:-100]) < 0.01
    raw = quiet_fit(rv.fit_multistart_payne, spec, model, [start], tweak=False)[0]
    assert out['chisq'][0] < 1.15 < raw['chisq'][0]
    assert out['pars'][0][4] == pytest.approx(25, abs=0.2)


def test_metal_poor_joint_fit(toy_payne):
    """A joint fit is not limited to abundances near the starting values either."""
    true = {'TEFF': 4700.0, 'LOGG': 2.2, 'FE_H': -2.0, 'MG_H': -1.6}
    specs = [make_toy_spectrum(toy_payne, dict(true, RV=v), seed=i) for i, v in enumerate([10.0, 40.0])]
    out = quiet_fit(rv.jointfit, specs, models=toy_payne.copy(), payne=True, fitparams=list(true))[0]
    check_labels(out, true)


def test_estimates_skip_cross_correlation(toy_payne, monkeypatch):
    """Complete input estimates replace the cross-correlation step."""
    def fail(*args, **kwargs):
        """Stand-in that must not be called."""
        raise AssertionError('cross-correlation was run')
    monkeypatch.setattr(rv, 'fit_xcorrgrid_payne', fail)
    out, _, _ = quiet_fit(rv.fit_payne, make_toy_spectrum(toy_payne, TRUE), model=toy_payne.copy(),
                          estimates={'teff': 4900, 'logg': 2.5, 'fe_h': -0.2, 'rv': 23.0})
    check_labels(out, TRUE)


@pytest.mark.parametrize('kw', [{'notweak': True}, {'tpoly': True, 'tpolyorder': 2}])
def test_continuum_options(toy_payne, kw):
    """The continuum options run through rv.fit() and give the same answer."""
    out, _, _ = quiet_fit(rv.fit, make_toy_spectrum(toy_payne, TRUE), models=toy_payne.copy(),
                          payne=True, **kw)
    check_labels(out, TRUE)


def test_figure(toy_payne, tmp_path):
    """The diagnostic figure is written."""
    fig = tmp_path/'fit.png'
    quiet_fit(rv.fit_payne, make_toy_spectrum(toy_payne, TRUE), model=toy_payne.copy(), figfile=str(fig))
    assert fig.stat().st_size > 1000


def test_uncertainties_are_realistic(toy_payne):
    """Normalized residuals of an ensemble are close to a unit Gaussian."""
    z = []
    for seed in range(8):
        spec = make_toy_spectrum(toy_payne, TRUE, snr=40, seed=seed)
        out, _, _ = quiet_fit(rv.fit_payne, spec, model=toy_payne.copy(), notweak=True,
                              estimates={'TEFF': 4700, 'LOGG': 2.2, 'FE_H': -0.4, 'RV': 25.0})
        z.append([(out['vrel'][0]-25)/out['vrelerr'][0], (out['fe_h'][0]+0.4)/out['fe_herr'][0]])
    rms = np.sqrt(np.mean(np.array(z)**2, axis=0))
    assert np.all((rms > 0.4) & (rms < 1.9)), rms


@pytest.mark.parametrize('fixparams', [{}, {'VTURB': 2.4}])
def test_joint_fit(toy_payne, fixparams):
    """
    Joint fit of three spectra, one of them below the S/N cut.

    The faint one is listed first: it used to add an extra spectrum to the list,
    or crash if no other one had been fitted yet.
    """
    vrel, bc, snr = [-40.0, 30.0, 62.0], [65.0, -5.0, -37.0], [6, 80, 80]
    specs = [make_toy_spectrum(toy_payne, dict(TRUE, RV=v, **fixparams), snr=s, seed=i, bc=b)
             for i, (v, s, b) in enumerate(zip(vrel, snr, bc))]
    out, final, models, specm = quiet_fit(rv.jointfit, specs, models=toy_payne.copy(), payne=True,
                                          fixparams=dict(fixparams), verbose=True)
    assert len(final) == len(models) == len(specm) == 3
    check_labels(out, {k: v for k, v in TRUE.items() if k != 'RV'})
    assert out['vhelio'][0] == pytest.approx(25.0, abs=0.15)
    np.testing.assert_allclose(final['vrel'][1:], vrel[1:], atol=0.2)
    assert final['vrel'][0] == pytest.approx(vrel[0], abs=2.0)
    np.testing.assert_allclose(final['chisq'], 1.0, atol=0.2)
    # Every spectrum gets the joint labels
    for name in ['teff', 'logg', 'fe_h', 'alpha_h']:
        np.testing.assert_allclose(final[name], out[name][0], rtol=1e-6)


def test_velocity_range(toy_payne):
    """The velocity stays inside of the allowed range, for single and joint fits."""
    spec = make_toy_spectrum(toy_payne, TRUE)
    out = quiet_fit(rv.fit, spec, models=toy_payne.copy(), payne=True, maxvel=[-50, 100])[0]
    check_labels(out, TRUE)
    out = quiet_fit(rv.fit, spec, models=toy_payne.copy(), payne=True, maxvel=[-300, -100])[0]
    assert -300 <= out['vrel'][0] <= -100
    final = quiet_fit(rv.jointfit, [spec, spec.copy()], models=toy_payne.copy(), payne=True, maxvel=[-50, 100])[1]
    np.testing.assert_allclose(final['vrel'], TRUE['RV'], atol=0.2)


def test_ccf_columns(toy_payne):
    """The cross-correlation agrees with the fit, and the width with that of the model."""
    out, model, specm = quiet_fit(rv.fit, make_toy_spectrum(toy_payne, TRUE), models=toy_payne.copy(), payne=True)
    assert out['xcorr_vrel'][0] == pytest.approx(TRUE['RV'], abs=1.0)
    assert out['ccpeak'][0] > 0.9
    assert out['ccpfwhm'][0] == pytest.approx(out['autofwhm'][0], rel=0.05)


def test_joint_fit_with_bad_spectra(toy_payne, monkeypatch):
    """A spectrum without data is left out, and one with a failed fit is still used in the joint fit."""
    vrel = [10.0, 30.0, 50.0, 70.0]
    specs = [make_toy_spectrum(toy_payne, dict(TRUE, RV=v), seed=i) for i, v in enumerate(vrel)]
    for i, s in enumerate(specs):
        s.filename, s.bc = 'visit%d.fits' % i, 25-vrel[i]
    specs[0].mask[:] = True
    specs[0].err[:] = 1e30
    fit_payne = rv.fit_payne

    def fail_one(spec, **kwargs):
        """fit_payne(), but it fails for one of the spectra."""
        if spec.filename == 'visit2.fits':
            raise RuntimeError('no convergence')
        return fit_payne(spec, **kwargs)
    monkeypatch.setattr(rv, 'fit_payne', fail_one)
    with pytest.warns(RuntimeWarning) as record:
        out, final, models, specm = rv.jointfit(specs, models=toy_payne.copy(), payne=True)
    text = [str(r.message) for r in record]
    assert any('Leaving out' in x and 'visit0' in x for x in text)
    assert any('failed' in x and 'visit2' in x for x in text)
    check_labels(out, {k: v for k, v in TRUE.items() if k != 'RV'})
    assert len(final) == len(models) == len(specm) == 4
    assert np.isnan(final['vrel'][0]) and final['filename'][0] == 'visit0.fits' and models[0] is None
    np.testing.assert_allclose(final['vrel'][1:], vrel[1:], atol=0.3)


def test_joint_fit_raises_if_everything_fails(toy_payne, monkeypatch):
    """A problem of all spectra, like a wrong option, is not hidden."""
    specs = [make_toy_spectrum(toy_payne, TRUE, seed=i) for i in range(2)]

    def fail(*args, **kwargs):
        """Stand-in that always fails."""
        raise RuntimeError('wrong option')
    monkeypatch.setattr(rv, 'fit_payne', fail)
    with pytest.raises(RuntimeError, match='wrong option'):
        quiet_fit(rv.jointfit, specs, models=toy_payne.copy(), payne=True)
    for s in specs:
        s.mask[:] = True
        s.err[:] = 1e30
    with pytest.raises(ValueError, match='None of the spectra'):
        quiet_fit(rv.jointfit, specs, models=toy_payne.copy(), payne=True)


def test_joint_fit_does_not_load_default_model(toy_payne, monkeypatch):
    """The input model is used for the individual fits as well."""
    def fail():
        """Stand-in that must not be called."""
        raise AssertionError('default model was loaded')
    monkeypatch.setattr(payne, 'load_models', fail)
    specs = [make_toy_spectrum(toy_payne, TRUE, seed=i) for i in range(2)]
    out = quiet_fit(rv.jointfit_payne, specs, model=toy_payne.copy())[0]
    check_labels(out, {'TEFF': 4700.0, 'FE_H': -0.4})


@pytest.mark.parametrize('fixparams', [{}, {'VTURB': 2.4}])
def test_mcmc(toy_payne, fixparams):
    """The MCMC posterior covers the true values, also with fixed parameters."""
    np.random.seed(7)
    spec = make_toy_spectrum(toy_payne, dict(TRUE, **fixparams))
    names = ['TEFF', 'LOGG', 'FE_H', 'ALPHA_H', 'RV']
    out, model = quiet_fit(rv.fit_mcmc_payne, spec, model=toy_payne.copy(), fitparams=names,
                           fixparams=fixparams, initpar=np.array([TRUE[n] for n in names]), steps=150,
                           verbose=True)
    for i, (n, tol) in enumerate(zip(names, [80, 0.25, 0.08, 0.08, 0.3])):
        assert out['pars'][0][i] == pytest.approx(TRUE[n], abs=tol), n
    assert np.all(out['parerr'] > 0)
    assert out['chisq'][0] < 1.2


def test_model_file_round_trip(tmp_path):
    """A network saved in the npz format is read back, including the air/vacuum flag."""
    model = make_toy_payne(wavevac=False)._data
    names = ['w_array_0', 'w_array_1', 'w_array_2', 'b_array_0', 'b_array_1', 'b_array_2', 'x_min', 'x_max']
    fname = str(tmp_path/'net.npz')
    np.savez(fname, wavelength=model.dispersion, labels=np.array(model.labels), wavevac=False,
             **dict(zip(names, model._coeffs)))
    new = payne.DopplerPayneModel.read([fname])
    lab = {'TEFF': 5000, 'LOGG': 3.0, 'FE_H': 0.0}
    np.testing.assert_allclose(new(new.mklabels(lab)).flux, model(new.mklabels(lab)[:-3]).flux)
    assert new.wavevac is False
    with pytest.raises(ValueError):
        payne.load_payne_model(str(tmp_path/'missing.npz'))


def test_model_copy_keeps_wavevac():
    """Copies must not lose the vacuum flag, that shifts the RV by 80 km/s."""
    assert make_toy_payne(wavevac=True)._data.copy().wavevac is True


def test_model_set_matches_single_model(toy_payne):
    """A model split into two wavelength chunks gives the same spectrum."""
    m = toy_payne._data
    half = m.npix//2
    chunks = []
    for s in [slice(0, half), slice(half, None)]:
        c = list(m._coeffs)
        c[2], c[5] = c[2][s], c[5][s]
        chunks.append(payne.PayneModel(tuple(c), m.dispersion[s].copy(), list(m.labels), wavevac=True))
    both = payne.DopplerPayneModel(payne.PayneModelSet(chunks))
    spec = make_toy_spectrum(toy_payne, TRUE)
    single = toy_payne.copy()
    both.prepare(spec)
    single.prepare(spec)
    lab = single.mklabels(dict(TRUE, VSINI=8.0))
    np.testing.assert_allclose(both(lab).flux, single(lab).flux, atol=1e-6)


def test_vsini_and_rv_labels(toy_payne):
    """Rotation makes lines shallower and the RV label shifts them."""
    model = toy_payne.copy()
    spec = make_toy_spectrum(toy_payne, TRUE)
    model.prepare(spec)
    lab = dict(TRUE, RV=0.0)
    f0 = model(model.mklabels(lab)).flux
    broad = model(model.mklabels(dict(lab, VSINI=30.0))).flux
    assert broad.min() > f0.min()+0.05
    assert np.mean(1-broad) == pytest.approx(np.mean(1-f0), rel=0.02)
    shifted = model(model.mklabels(dict(lab, RV=50.0))).flux
    np.testing.assert_allclose(np.interp(spec.wave[50:-50], spec.wave*(1+50/2.99792458e5), f0),
                               shifted[50:-50], atol=0.06)
