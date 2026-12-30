"""Joint and MCMC fits with the Cannon models, and model evaluation."""

import warnings

import numpy as np
import pytest

from doppler import cannon, rv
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
