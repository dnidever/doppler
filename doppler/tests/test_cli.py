"""Tests of the doppler command-line program."""

import os
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

import doppler
from doppler import utils

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(doppler.__file__)))
SCRIPT = os.path.join(ROOT, 'bin', 'doppler')
APVISIT = utils.datadir()+'apVisit-r13-9518-57729-104.fits'
APVISIT2 = utils.datadir()+'apVisit-r13-5095-55844-128.fits'

pytestmark = pytest.mark.skipif(not os.path.exists(SCRIPT), reason='bin/doppler is only in the repository')


def run(*args):
    """
    Run the command-line program.

    Parameters
    ----------
    *args : str
        Command-line arguments.

    Returns
    -------
    out : subprocess.CompletedProcess
        The finished process, with text output.
    """
    env = dict(os.environ, PYTHONPATH=ROOT, MPLBACKEND='Agg')
    return subprocess.run([sys.executable, SCRIPT]+[str(a) for a in args], env=env,
                          capture_output=True, text=True, timeout=600)


def test_help():
    """--help works and lists the main options."""
    out = run('--help')
    assert out.returncode == 0
    for opt in ['--payne', '--joint', '--fixpars', '--maxvel']:
        assert opt in out.stdout


def test_failure_is_reported(tmp_path):
    """A file that cannot be read is reported even without --verbose."""
    bad = tmp_path/'bad.fits'
    fits.PrimaryHDU().writeto(bad)
    out = run(bad)
    assert 'failed' in out.stderr


@pytest.mark.slow
def test_single_spectrum(tmp_path):
    """Fit one spectrum with verbose, time-stamped output and a plot."""
    out = run(APVISIT, '-d', tmp_path, '-v', '-t', '-p', '--maxvel', -200, 100)
    assert out.returncode == 0, out.stderr
    base = 'apVisit-r13-9518-57729-104'
    tab = Table.read(str(tmp_path/(base+'_doppler.fits')), 1)
    assert tab['vhelio'][0] == pytest.approx(-81.97, abs=0.15)
    assert (tmp_path/(base+'_dopfit.png')).exists()
    with fits.open(str(tmp_path/(base+'_doppler.fits'))) as h:
        assert h[2].data.shape == (h[2].header['NAXIS2'], h[2].header['NAXIS1'])
        assert np.isfinite(h[2].data).any()


@pytest.mark.slow
def test_list_input(tmp_path):
    """A text file with relative names, next to the spectra."""
    for f in [APVISIT, APVISIT2]:
        os.symlink(f, tmp_path/os.path.basename(f))
    lst = tmp_path/'list.txt'
    lst.write_text('\n'.join(os.path.basename(f) for f in [APVISIT, APVISIT2])+'\n')
    out = run('-l', lst)
    assert out.returncode == 0, out.stderr
    assert len(list(tmp_path.glob('*_doppler.fits'))) == 2
