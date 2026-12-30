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
