"""Joint and MCMC fits with the Cannon models, and model evaluation."""

import warnings

import numpy as np
import pytest

from doppler import cannon, rv, utils
from conftest import make_injected


def test_model_continuity_across_labels(prepared_models):
    """Small label steps give small flux changes."""
    f0 = prepared_models(teff=4800, logg=2.5, feh=-0.3, rv=10.0).flux
    f1 = prepared_models(teff=4801, logg=2.5, feh=-0.3, rv=10.0).flux
    assert 0 < np.max(np.abs(f1-f0)) < 0.01


def test_metallicity_changes_line_depth(prepared_models):
    """Metal-rich stars have more absorption."""
    rich = prepared_models(teff=4800, logg=2.5, feh=0.2, rv=0.0).flux
    poor = prepared_models(teff=4800, logg=2.5, feh=-1.5, rv=0.0).flux
    assert np.nanmean(rich) < np.nanmean(poor)-0.01


def test_outside_grid_returns_none(prepared_models):
    """Labels outside of the grid give None."""
    assert prepared_models(teff=50000, logg=2.5, feh=0.0) is None


def test_unprepare_restores_dispersion():
    """A model can be prepared, un-prepared and used again."""
    m = cannon.models.copy()
    assert not m.prepared
    m.unprepare()
    assert m(teff=4800, logg=2.5, feh=0.0) is not None


def test_verbose_cannon_fit(apvisit, prepared_models, capsys):
    """The printed output works with every numpy version."""
    s = make_injected(apvisit, prepared_models, 4700.0, 2.3, -0.4, 20.0, 60, 4)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out, _, _ = rv.fit_cannon(s, verbose=True)
    assert out['vrel'][0] == pytest.approx(20.0, abs=0.15)
    assert '+/-' in capsys.readouterr().out


def test_prepared_models_can_be_copied_and_reused(apvisit):
    """Prepare, reset, copy and prepare again, in different orders."""
    kw = dict(teff=4800, logg=2.5, feh=-0.3, rv=10.0)
    models = cannon.models.copy()
    raw = models(teff=4800, logg=2.5, feh=-0.3).flux
    models.prepare(apvisit)
    flux = models(**kw).flux
    copied = models.copy()
    assert copied.prepared
    np.testing.assert_array_equal(copied(**kw).flux, flux)
    for m in [models, copied]:
        m.unprepare()
        assert not m.prepared
        np.testing.assert_array_equal(m.copy()(teff=4800, logg=2.5, feh=-0.3).flux, raw)
        for _ in range(2):
            m.prepare(apvisit)
            np.testing.assert_array_equal(m(**kw).flux, flux)


def test_joint_least_squares_changes_the_velocities(apvisit, prepared_models):
    """The joint fit corrects wrong initial RVs, also when it starts at [Fe/H]=0."""
    vrel = [-40.0, 30.0]
    specs = [make_injected(apvisit, prepared_models, 4700.0, 2.3, -0.4, v, 60, 70+i) for i, v in enumerate(vrel)]
    specs = [utils.specprep(s) for s in specs]
    initpar = np.array([4800.0, 2.5, 0.0, vrel[0]+3, vrel[1]-3])
    out, _ = rv.multifit_lsq_cannon(specs, [prepared_models, prepared_models], initpar)
    pars, err = out['pars'][0], out['parerr'][0]
    np.testing.assert_allclose(pars[3:], vrel, atol=0.3)
    assert pars[0] == pytest.approx(4700, abs=80)
    assert pars[2] == pytest.approx(-0.4, abs=0.08)
    assert np.all((err[3:] > 0) & (err[3:] < 0.5))


@pytest.mark.slow
def test_joint_cannon_fit(apvisit, prepared_models):
    """Joint fit of three epochs, the faint one is below the S/N cut."""
    vrel, bc, snr = [-40.0, 30.0, 62.0], [65.0, -5.0, -37.0], [7, 60, 60]
    specs = []
    for i in range(3):
        s = make_injected(apvisit, prepared_models, 4700.0, 2.3, -0.4, vrel[i], snr[i], 50+i)
        s.bc = bc[i]
        s.filename = 'visit%d.fits' % i
        specs.append(s)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out, final, models, specm = rv.jointfit(specs, verbose=True)
    assert len(final) == len(models) == len(specm) == 3
    assert out['vhelio'][0] == pytest.approx(25.0, abs=0.15)
    assert out['teff'][0] == pytest.approx(4700, abs=80)
    assert out['feh'][0] == pytest.approx(-0.4, abs=0.08)
    np.testing.assert_allclose(final['vrel'][1:], vrel[1:], atol=0.2)
    assert final['vrel'][0] == pytest.approx(vrel[0], abs=1.0)


@pytest.mark.slow
def test_joint_fit_of_faint_spectra(apvisit, prepared_models):
    """Spectra that are too faint for their own fit do not bias the joint fit."""
    rng = np.random.default_rng(5)
    specs = []
    for i in range(6):
        s = observed_shape(make_injected(apvisit, prepared_models, 4700.0, 2.3, -0.4, 10.0*i, 5, 70+i), rng)
        s.bc = -10.0*i
        specs.append(s)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out, final, _, _ = rv.jointfit(specs)
    assert out['teff'][0] == pytest.approx(4700, abs=100)
    assert out['logg'][0] == pytest.approx(2.3, abs=0.3)
    assert out['feh'][0] == pytest.approx(-0.4, abs=0.1)
    np.testing.assert_allclose(final['vrel'], 10.0*np.arange(6), atol=2.5)


def observed_shape(spec, rng):
    """
    Give a normalized spectrum the smooth continuum of an observed one.

    Parameters
    ----------
    spec : Spec1D object
        The normalized spectrum.  It is changed.
    rng : numpy random generator
        For the shape of the continuum.

    Returns
    -------
    spec : Spec1D object
        The spectrum, not normalized.
    """
    x = np.linspace(-1, 1, spec.npix)[:, None]
    slope, curve = rng.uniform(-0.3, 0.3, (2, spec.norder))
    cont = 1000*(1+slope*x+curve*x**2)
    spec.flux = spec.flux*cont
    spec.err = np.where(spec.err < 1e20, spec.err*cont, spec.err)
    spec.cont = None
    spec.normalized = False
    return spec


@pytest.mark.slow
@pytest.mark.parametrize('teff,logg,vel', [(8800.0, 4.0, 40.0), (9500.0, 3.8, -60.0), (12000.0, 4.0, 10.0)])
def test_broad_lines_of_hot_stars(apvisit, prepared_models, teff, logg, vel):
    """The first continuum does not change the temperature and velocity of hot stars."""
    s = make_injected(apvisit, prepared_models, teff, logg, 0.0, vel, 150, 21)
    s = observed_shape(s, np.random.default_rng(3))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out, model, specm = rv.fit_cannon(s)
    assert out['teff'][0] == pytest.approx(teff, rel=0.04)
    assert out['vrel'][0] == pytest.approx(vel, abs=float(4*out['vrelerr'][0]+0.3))
    # The output spectrum is normalized
    good = specm.err < 1e20
    assert np.median((specm.flux/model.flux)[good]) == pytest.approx(1.0, abs=0.002)


@pytest.mark.slow
def test_joint_fit_of_hot_star(apvisit, prepared_models):
    """Joint fit with a polynomial continuum.  One spectrum is below the S/N cut."""
    rng = np.random.default_rng(8)
    vrel, snr = [-40.0, 20.0, 55.0], [100, 100, 9]
    specs = []
    for i in range(3):
        s = observed_shape(make_injected(apvisit, prepared_models, 9500.0, 4.0, 0.0, vrel[i], snr[i], 90+i), rng)
        s.bc = -vrel[i]
        specs.append(s)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out, final, models, specm = rv.jointfit(specs)
    assert out['teff'][0] == pytest.approx(9500, rel=0.04)
    assert np.all(np.abs(final['vrel']-vrel) < 4*final['vrelerr']+0.3)
    assert final['chisq'][0] == pytest.approx(1.0, abs=0.1)
    assert all(s.contorder == rv.HOTCONT_ORDER for s in specm)


@pytest.mark.slow
def test_joint_cannon_fit_with_bad_spectrum(apvisit, prepared_models):
    """A spectrum without data does not stop the joint fit, and the velocity range is used."""
    vrel = [-40.0, 10.0, 30.0]
    specs = [make_injected(apvisit, prepared_models, 4700.0, 2.3, -0.4, v, 60, 80+i) for i, v in enumerate(vrel)]
    for i, s in enumerate(specs):
        s.bc, s.filename = -vrel[i], 'visit%d.fits' % i
    specs[1].mask[:] = True
    specs[1].err[:] = 1e30
    with pytest.warns(RuntimeWarning, match='Leaving out spectrum 2'):
        out, final, models, _ = rv.jointfit(specs, maxvel=[-100, 100])
    np.testing.assert_allclose(final['vrel'][[0, 2]], [-40, 30], atol=0.2)
    np.testing.assert_allclose(final['xcorr_vrel'][[0, 2]], [-40, 30], atol=1)
    assert np.isnan(final['vrel'][1]) and models[1] is None
    assert np.isfinite(out['vhelio'][0])


@pytest.mark.slow
def test_cannon_mcmc(apvisit, prepared_models):
    """The MCMC posterior is centered near the true values."""
    np.random.seed(3)
    s = make_injected(apvisit, prepared_models, 4700.0, 2.3, -0.4, 20.0, 50, 9)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out, _ = rv.fit_mcmc_cannon(s, models=prepared_models, initpar=np.array([4700.0, 2.3, -0.4, 20.0]),
                                    steps=100, verbose=True)
    assert out['pars'][0] == pytest.approx([4700, 2.3, -0.4, 20.0], abs=100)
    assert out['pars'][0][3] == pytest.approx(20.0, abs=0.5)
    assert np.all(out['parerr'][0] > 0)


def make_grid(rows):
    """
    Make a cross-correlation grid like the one of fit_xcorrgrid_cannon().

    Parameters
    ----------
    rows : list of tuple
        Teff (K), logg, [Fe/H], velocity (km/s) and chisq of each sample.

    Returns
    -------
    grid : numpy structured array
        The grid.
    """
    return np.array(rows, dtype=[(n, float) for n in ['teff', 'logg', 'feh', 'vrel', 'chisq']])


def test_select_starts_adds_a_metal_poor_star():
    """Hot samples do not crowd out the metal-poor one, and bad samples are never used."""
    rows = [(9000, 4, 0, -130, 1.52), (12000, 4, 0, -130, 1.57), (7000, 4.2, -0.5, -130, 1.60),
            (15000, 4, 0, -115, 1.65), (4300, 1, -2, -129, 1.66), (4700, 2, -2, -130, 1.75)]
    grid = make_grid(rows)
    assert [s['TEFF'] for s in rv.select_starts(grid)] == [9000, 12000, 7000, 15000]
    starts = rv.select_starts(grid, metalpoor=True)
    assert [s['TEFF'] for s in starts] == [9000, 12000, 7000, 15000, 4300]
    assert starts[-1] == {'TEFF': 4300, 'LOGG': 1, 'FE_H': -2, 'RV': -129}
    # Not added twice, and not if it is much worse than the best sample
    assert len(rv.select_starts(make_grid(rows[4:]), metalpoor=True)) == 1
    assert len(rv.select_starts(grid, maxratio=1.09, metalpoor=True)) == 4
    # Samples outside of the models have an infinite chisq
    grid['chisq'][4:] = np.inf
    assert len(rv.select_starts(grid, metalpoor=True)) == 4


def test_xcorrgrid_cannon_returns_the_grid(apvisit, prepared_models):
    """The grid has all samples, and its lowest chisq is the best one."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        best, _, grid = rv.fit_xcorrgrid_cannon(apvisit, prepared_models, returngrid=True)
    assert len(grid) == len(rv.default_xcorr_samples_cannon())
    assert best['chisq'] == grid['chisq'].min()


def test_multistart_cannon_leaves_a_wrong_hot_solution(apvisit, prepared_models):
    """A metal-poor giant is recovered when the best-ranked start is a hot star."""
    s = make_injected(apvisit, prepared_models, 4600.0, 1.5, -2.0, 20.0, 40, 11)
    hot = {'TEFF': 9000.0, 'LOGG': 4.0, 'FE_H': 0.0, 'RV': 20.0}
    cool = {'TEFF': 4300.0, 'LOGG': 1.0, 'FE_H': -2.0, 'RV': 20.0}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        models = cannon.models.copy()
        models.prepare(s)
        single = rv.fit_multistart_cannon(s, models, [hot], hotcont=False)[0]
        again = rv.fit_multistart_cannon(s, models, [hot])[0]
        both = rv.fit_multistart_cannon(s, models, [hot, cool])[0]
    assert single['pars'][0][0] > 6000
    # The fit with a polynomial continuum also starts at other temperatures
    assert again['pars'][0][0] == pytest.approx(4600, abs=150)
    assert both['pars'][0][0] == pytest.approx(4600, abs=150)
    assert both['pars'][0][2] == pytest.approx(-2.0, abs=0.2)
    assert both['pars'][0][3] == pytest.approx(20.0, abs=1.0)


def test_cannon_estimates(apvisit, prepared_models):
    """All estimates skip the cross-correlation, and impossible ones are refused."""
    s = make_injected(apvisit, prepared_models, 4700.0, 2.3, -0.4, 20.0, 60, 4)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        est = {'teff': 4800, 'logg': 2.5, 'fe_h': -0.3, 'rv': 19.0}
        out = rv.fit_cannon(s, estimates=est)[0]
        assert out['vrel'][0] == pytest.approx(20.0, abs=0.15)
        with pytest.raises(ValueError, match='do not cover'):
            rv.fit_cannon(s, estimates=dict(est, teff=90000))
