"""Tests of the default microturbulence in the Payne fits."""

import warnings

import numpy as np
import pytest

from doppler import payne, rv
from doppler.payne import vturb_relation


class FakePayne:
    """
    Minimal stand-in for a DopplerPayneModel, so no model files are needed.

    Parameters
    ----------
    labels : list, optional
        Model label names.
    """

    def __init__(self, labels=('TEFF', 'LOGG', 'VTURB', 'O_H', 'MG_H', 'FE_H', 'NI_H',
                               'VSINI', 'VMACRO', 'RV')):
        self.labels = list(labels)
        self.prepared = True

    def __call__(self, labels):
        """
        Linear "spectrum": each label scales its own sine wave.

        Parameters
        ----------
        labels : numpy array
            Label values.

        Returns
        -------
        out : object
            Object with a `flux` attribute (numpy array).
        """
        scale = np.array([1e-3 if n == 'TEFF' else 1.0 for n in self.labels])
        x = np.arange(120.0)
        flux = sum(v*s*np.sin(x/(3.0+i)) for i, (v, s) in enumerate(zip(labels, scale)))
        return type('Spec', (), {'flux': flux})()


def make_fitter(fitparams, fixparams={}):
    """
    PayneSpecFitter for a fake model and a flat spectrum.

    Parameters
    ----------
    fitparams : list
        Labels to fit.
    fixparams : dict, optional
        Labels to hold fixed.

    Returns
    -------
    sp : PayneSpecFitter
        The fitter.
    """
    from doppler.spec1d import Spec1D
    npix = 120
    wave = np.linspace(15200.0, 15300.0, npix)
    spec = Spec1D(np.ones(npix), err=np.full(npix, 0.01), wave=wave, mask=np.zeros(npix, bool),
                  lsfsigma=np.full(npix, 0.3), lsftype='Gaussian', lsfxtype='Wave')
    return payne.PayneSpecFitter(spec, FakePayne(), fitparams, fixparams)


@pytest.mark.parametrize('teff, logg, expected, tol', [
    (4200.0, 1.0, 1.87, 0.03),    # upper giant branch
    (4800.0, 2.5, 1.30, 0.03),    # red clump
    (5000.0, 3.5, 1.02, 0.03),    # lower giant branch
    (5777.0, 4.44, 0.85, 0.05),   # Sun
    (6250.0, 4.1, 1.45, 0.2),     # F dwarf
    (9000.0, 4.0, 2.0, 1e-6),     # hot star, constant
    (20000.0, 4.0, 2.0, 1e-6),
])
def test_relation_values(teff, logg, expected, tol):
    """The relation gives sensible values across the HR diagram."""
    assert vturb_relation(teff, logg) == pytest.approx(expected, abs=tol)


def test_relation_bounded_and_continuous():
    """No jumps or out-of-range values, which would upset the least-squares fit."""
    teff = np.arange(3000.0, 12000.0, 5.0)
    for logg in np.arange(-0.5, 5.6, 0.1):
        v = vturb_relation(teff, logg)
        assert np.all((v > 0) & (v <= payne.VTURB_MAX))
        assert np.max(np.abs(np.diff(v))) < 0.05
    logg = np.arange(0.0, 5.0, 0.005)
    for t in np.arange(3500.0, 9000.0, 250.0):
        assert np.max(np.abs(np.diff(vturb_relation(t, logg)))) < 0.05


def test_relation_scalar_and_array():
    """Scalars return a float and arrays return an array of the same values."""
    assert isinstance(vturb_relation(4800, 2.5), float)
    v = vturb_relation([4800, 6000], [2.5, 4.0])
    assert v.shape == (2,)
    assert v[0] == vturb_relation(4800, 2.5)


def test_default_vturb_follows_teff_logg():
    """VTURB not fitted or fixed: recomputed from the trial Teff and logg."""
    sp = make_fitter(['TEFF', 'LOGG', 'FE_H', 'RV'])
    ind = sp.labels.index('VTURB')
    for teff, logg in [(4200, 1.0), (4800, 2.5), (6200, 4.0)]:
        assert sp.mklabels([teff, logg, 0.0, 0.0])[ind] == vturb_relation(teff, logg)


def test_default_vturb_with_fixed_teff_logg():
    """The relation uses Teff and logg from FIXPARAMS if they are held fixed."""
    sp = make_fitter(['FE_H', 'RV'], {'TEFF': 4300.0, 'LOGG': 1.2})
    assert sp.mklabels([0.0, 0.0])[sp.labels.index('VTURB')] == vturb_relation(4300.0, 1.2)


def test_user_vturb_wins():
    """A fixed VTURB is never replaced by the relation."""
    sp = make_fitter(['TEFF', 'LOGG', 'FE_H', 'RV'], {'VTURB': 2.7})
    assert sp.mklabels([4200, 1.0, 0.0, 0.0])[sp.labels.index('VTURB')] == 2.7


def test_fitted_vturb_is_used():
    """A fitted VTURB takes the trial value."""
    sp = make_fitter(['TEFF', 'LOGG', 'VTURB', 'RV'])
    assert sp.mklabels([4200, 1.0, 0.4, 0.0])[sp.labels.index('VTURB')] == 0.4


def test_vturb_bounds_within_training_range():
    """Fits must not go past the edge of the Payne training range."""
    lo, hi = payne.mkbounds(['VTURB'], [2.8])
    assert lo[0] >= 0 and hi[0] == payne.VTURB_MAX


def test_fixed_alpha_is_held_in_fit():
    """A fixed ALPHA_H must reach the alpha elements while FE_H is fitted."""
    sp = make_fitter(['TEFF', 'LOGG', 'FE_H', 'RV'], {'ALPHA_H': 0.3})
    labels = dict(zip(sp.labels, sp.mklabels([4800, 2.5, -0.5, 0.0])))
    assert labels['MG_H'] == 0.3 and labels['O_H'] == 0.3
    assert labels['FE_H'] == -0.5 and labels['NI_H'] == -0.5


def test_check_params_case_and_aliases():
    """Lower-case names and the VMICRO/VROT aliases are accepted."""
    model = FakePayne()
    assert payne.check_params(model, {'vmicro': 1.5, 'teff': 5000}) == {'VTURB': 1.5, 'TEFF': 5000}
    assert payne.check_params(model, ['Teff', 'vrot']) == ['TEFF', 'VSINI']
    with pytest.raises(ValueError):
        payne.check_params(model, ['TEFF', 'teff'])
    with pytest.raises(ValueError):
        payne.check_params(model, ['NOTALABEL'])


@pytest.mark.slow
def test_vturb_range_matches_training_range(real_payne):
    """VTURB_MAX must equal the largest VTURB the networks were trained on."""
    data = real_payne._data
    for m in getattr(data, '_data', [data]) if not isinstance(data, payne.PayneModel) else [data]:
        ind = list(m.labels).index('VTURB')
        assert m._coeffs[7][ind] == pytest.approx(payne.VTURB_MAX, abs=0.05)


@pytest.mark.slow
@pytest.mark.parametrize('feh', [0.0, -1.5])
def test_injected_vturb_default_recovers_labels(real_payne, apvisit, feh):
    """A model made with the typical vturb is recovered without fitting VTURB."""
    rng = np.random.default_rng(5)
    true = {'TEFF': 4500.0, 'LOGG': 1.7, 'FE_H': feh, 'ALPHA_H': feh+0.1, 'RV': 32.0}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        real_payne.prepare(apvisit)
        m = real_payne(real_payne.mklabels(true))
        s = apvisit.copy()
        s.flux = m.flux+rng.standard_normal(m.flux.shape)/100
        s.err = np.full(m.flux.shape, 0.01)
        s.mask = np.zeros(m.flux.shape, bool)
        s.normalized = True
        s._cont = np.ones(m.flux.shape)
        out, _, _ = rv.fit_payne(s, model=real_payne)
    assert out['fe_h'][0] == pytest.approx(feh, abs=0.05)
    assert out['teff'][0] == pytest.approx(4500, abs=50)
    assert out['logg'][0] == pytest.approx(1.7, abs=0.15)
    assert out['vrel'][0] == pytest.approx(32.0, abs=0.1)
