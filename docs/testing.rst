*******
Testing
*******

|Doppler| has a test suite in ``doppler/tests`` and a larger science validation in ``validation``.  Install the test
requirements with ``pip install -e ".[test]"``.

Running the tests
=================

From the top-level directory of the repository, run the fast tests (about 1.5 minutes) with

.. code-block:: bash

    pytest

and all of the tests, including the slow ones (about 5 minutes), with

.. code-block:: bash

    pytest --runslow

Tests that need the real Payne model files (1 GB) are skipped if the files are not installed (see :doc:`install`).  The fast
tests also run on GitHub for every pull request, with numpy 1 and numpy 2.

What the tests cover
====================

``test_utils.py``, ``test_spec1d.py``, ``test_lsf.py``
    Helper functions, the ``Spec1D`` class (arithmetic, rebinning, combining, writing and reading), and the Gaussian and
    Gauss-Hermite LSFs.  The latter is compared to the IDL (APOGEE pipeline) definition.

``test_readers.py``
    Every spectrum reader, with the bundled spectra and small synthetic files, including bad pixels and invalid files.

``test_rv_unit.py``, ``test_vturb.py``
    Parts of the fitting code, regression tests of fixed bugs, and the default microturbulence of the Payne model.

``test_low_snr.py``
    The velocity search, continuum tweak and masking for faint spectra.

``test_payne_fit.py``
    Full Payne fits with a small synthetic network: all of the options, joint fits and MCMC.

``test_cannon_fit.py``, ``test_cli.py``
    Cannon model handling, joint and MCMC fits, and the ``doppler`` command.

``test_validation.py`` (slow)
    Cannon fits of *injected* spectra, from cool to hot stars.  Each fit must recover the RV within 4 sigma, and the
    normalized RV residuals of an ensemble must be close to a unit Gaussian.  It also checks a real APOGEE spectrum.

Science validation
==================

The scripts in ``validation`` compare |Doppler| with APOGEE DR17, Gaia and star clusters, and write a report with
figures.  They need about 20 core-hours.  See ``validation/README.md``.

Because injected spectra are made with |Doppler|'s own models, they check the fitting algorithm
(initial grid, least squares, fine RV grid, uncertainties), not how well the models match real stars.

Injecting your own test spectra
===============================

``doppler/tests/conftest.py`` has a helper, ``make_injected()``, that is useful for your own tests, for example with your
instrument's wavelength grid and LSF:

.. code-block:: python

    import sys
    sys.path.insert(0, 'doppler/tests')
    from conftest import make_injected
    import doppler
    from doppler import cannon, rv, utils

    spec = utils.specprep(doppler.read('myspectrum.fits'))
    models = cannon.models.copy()
    models.prepare(spec)
    # Teff, logg, [Fe/H], RV (km/s), S/N, random seed
    inj = make_injected(spec, models, 4800.0, 2.5, -1.0, 55.0, 30, 1)
    out, model, specm = rv.fit_cannon(inj)
    print(out['vrel'][0]-55.0, out['vrelerr'][0])
