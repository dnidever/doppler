*******
Testing
*******

|Doppler| has a test suite in ``doppler/tests``.  Install ``pytest`` first (``pip install pytest``).  The Cannon and Payne model
files are needed and are downloaded automatically the first time if they are missing (see :doc:`install`).

Running the tests
=================

From the top-level directory of the repository, run the fast unit tests with

.. code-block:: bash

    pytest doppler/tests

and all of the tests, including the slow validation tests, with

.. code-block:: bash

    pytest doppler/tests --runslow

Give the ``doppler/tests`` path explicitly.  ``setup.cfg`` sets ``testpaths`` to ``docs``, so a bare ``pytest`` does not
collect the package tests.

What the tests cover
====================

``test_rv_unit.py`` (fast, about 10 seconds)
    Regression tests for bugs fixed in the 2026 code review, e.g. the fine RV grid and its parabola fit
    (``rv.fine_rv_grid``), float64 model fluxes, the cross-correlation sample grid, model preparation (no double
    LSF convolution), mask handling in ``Spec1D.interp``, ``utils.specprep`` and ``utils.maskdiscrepant``, and the hot-star [Fe/H] prior.

``test_lsf.py`` (fast)
    The Gauss-Hermite LSF used for APOGEE: agreement with the IDL (APOGEE pipeline) definition, unit integral, all
    Hermite orders included in the binned profile, and consistency of ``array()`` and ``anyarray()``.

``test_validation.py`` (slow, about 2.5 minutes; needs ``--runslow``)
    Full ``rv.fit_cannon()`` fits of *injected* spectra: noisy Cannon model spectra with known labels and RV, generated
    on the wavelength grid and LSF of a real APOGEE visit.  The injections span cool, metal-poor and hot stars at S/N 15-50.
    Each fit must recover the RV within 4 sigma and stay in the right part of label space, and the normalized RV
    residuals of an ensemble must be close to a unit Gaussian.  The file also has a regression test on a real APOGEE
    apVisit spectrum and checks that the Cannon and Payne RVs of that spectrum agree.

Because the injected spectra are made with |Doppler|'s own models, the validation tests check the fitting algorithm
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
