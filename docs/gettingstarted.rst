***************
Getting Started
***************



How it works
============

|Doppler| uses Cannon or Payne models to create stellar spectra of various stellar types (e.g, effective temperature, surface gravity and metallicity).
The Cannon is machine-learning software generally trained on observed stellar spectrum.  I have trained it instead on a large grid of synthetic
stellar spectra and use it as a quick spectral emulator/interpolator. The Payne is similar to The Cannon but uses an Artificial Neural Network to
represent the spectra.  The Payne model included in |Doppler| has 33 labels and was also trained on synthetic spectra.

First, the stellar parameter space is sparsely sampled and the synthetic spectra are compared with the observed spectrum at all
velocities.  All labels and the RV are then fit together with non-linear least squares, starting from several of the best samples,
and the solution that fits best is kept.  The RV is refined on a fine velocity grid with a parabola fit to the chi-squared minimum.
At the end, MCMC (with "emcee") can be run to determine more accurate uncertainties in the
output parameters.  The procedure is the same if The Payne is used.

Quickstart
==========

This is how you can run |Doppler| directly from python. Import the package and load your spectrum

.. code-block:: python

	import doppler
	spec = doppler.read('spectrum.fits')


Now fit the spectrum:

.. code-block:: python
		
	out, model, specm = doppler.rv.fit(spec)

``out`` is a catalog that contains the best-fit parameters, uncertainties, chi-squared and so on. ``model`` is the best-fitting model spectrum.
``specm`` is the observed spectrum that has been masked and continuum tweaked by |Doppler| and was used in the fitting.

	

The Spec1D Object
=================

The |Doppler| package represents spectra as Spec1D objects.  The 1D indicates that the spectra are 1-dimensional in the sense that
they are flux versus wavelength.  The main properties of a Spec1D object are:

- **flux** (required): Flux array with dimensions of [Npix] or if multiple orders [Npix,Norder].
- **err** (optional, but highly recommended): Flux uncertainty array (same shape as flux).
- **wave**: Wavelength array (same shape as flux).
- **mask**: Boolean bad pixel mask for each pixel (same shape as flux).
- **bitmask** (optional): Bit-mask giving specific information for each pixel.
- **lsf**: Line Spread Function (LSF) object for this spectrum.
- **filename** (optional): Name of spectrum file.
- **instrument** (optional): Instrument on which the spectrum was observed.

Some important Spec1D methods are:

- **normalize()**: Normalize the spectrum.
- **wave2pix()**: Convert wavelengths to pixels (takes ``order`` keyword).
- **pix2wave()**: Convert pixels to wavelengths (takes ``order`` keyword).
- **interp()**: Interpolate the spectrum onto a new wavelength scale.
- **copy()**: Make a copy of this spectrum.
- **barycorr()**: Compute the barycentric correction for this spectrum.

The Line Spread Function (LSF)
------------------------------

It's important to have some information about the spectrum's Line Spectra Function (LSF) or the width and shape of a spectral line
as a function of wavelength (or pixel).  This is necessary to properly convolve the Cannon or Payne model spectrum to the observed spectrum.

|Doppler| has two types of LSF models: **Gaussian** and **Gauss-Hermite**.  The Gauss-Hermite LSF is specifically for APOGEE spectra.  The
Gaussian LSF type should suffice for most other spectra.

If you don't have the LSF information, you can derive it by using comparison or arc-lamp spectra for the same instrumental setup.
Fit Gaussians to all of the mission lines and then fit the Gaussian sigma as a function of pixel or wavelength.  Make sure that the
sigma units and X units are the same (e.g., wavelength in Angstroms or pixels).

The LSF can be easily computed for the entire spectrum by using the ``array()`` method:

.. code-block:: python
		
    lsf = spec.lsf.array()

The output will be a 2D array [Npix,Nlsf] if there is only one order, otherwise 3D [Npix,Nlsf,Norder].

You can obtain the LSF for specific pixels or wavelengths with the ``anyarray()`` method:

.. code-block:: python

    lsf = spec.lsf.anyarray([100,200],xtype='pixels')


The output will be [Npix,Nlsf].

The default of ``anyarray()`` is to put the LSF on the original wavelength scale.  If you want your own new wavelength scale,
then set ``original=False``.

You can use ``utils.convolve_sparse()`` to convolve a flux array with an LSF.

.. code-block:: python
	
    convflux = utils.convolve_sparse(flux,lsf)



The Mask
--------

The Spec1D object uses an internal boolean bad pixel mask called ``mask``, where good pixels have ``False`` and bad pixels ``True`` values.
Normally spectra come with bitmasks which give specific information for each pixel, such as "bad pixel", "saturated", "bright sky line", etc.
But this information is survey or instrument-specific.  Therefore, it is best for each spectral reader (see below) to specify the good
and bad pixels in ``mask``.  It is also good to save the bitmask information (if it exists) in ``bitmask``.


Spectral Orders
---------------

The |Doppler| Spec1D objects can represent spectra with multiple "orders".  For example, an APOGEE visit spectrum has components from three
detectors that are represented as a [4096,3] array.  The three APOGEE spectral orders are non-overlapping in wavelength, but that might
not necessarily always be the case.  DESI spectra have components from three spectrograph arms and their spectra overlap.
|Doppler| handles both of these situations.

|Doppler| can handle multi-order spectra, but the order dimension must always be the last/trailing one.  For example, flux dimensions
of [4096,3] is okay, but [3,4096] is not.

If the order spectra do not have the same number of pixels (e.g., 1900, 2000, and 2100 pixels for three orders), then the arrays should
use the largest number of pixels for a given order, say Npix_max (2100 pixels in the example).  For orders that have less pixels than
this, put the spectrum at the beginning of the array and leave the rest blank but be sure to set the ``mask`` to ``True`` for these pixels
so that they will be ignored by |Doppler|.  For the first order in the example, fill the first 1900 elements of the 2100 element flux
array with the spectrum and leave the rest of the pixels at zero.  Then set the last 200 elements of the ``mask`` array to ``True`` to mark
those pixels as bad.

Most |Doppler| functions and methods have an ``order=X`` keyword if a specific order is desired.


Vacuum or Air Wavelengths
-------------------------

In the past it was the norm to use "air" wavelengths (standard temperature and pressure), but more recently "vacuum" wavelengths are
becoming more common.  |Doppler| can handle wavelengths in both vacuum or air and will properly convert between them as long as it knows
what the observed spectrum uses.  Make sure to set the ``wavevac`` property is properly set.  ``True`` for vacuum wavelengths, and ``False``
for air wavelengths.

Normalization
-------------

|Doppler| works with continuum normalize spectra and the Spec1D objects have a normalize() method.

You may choose to normalize your spectrum using a different method.  To do so:

- normalize the ERR array as well the FLUX, i.e. divide both by the continuum
- save the continuum used in CONT, e.g., ``spec.cont = cont``
- indicate that the spectrum is normalized by setting ``spec.normalized = True``

Then you can use the rest of the |Doppler| functions just as if the normalize() method was used.

Each spectrum reader can also set it's own function to calculate the continuum which is then used by normalize() for the
continuum normalization procedure.  This is the preferred way to custom normalization.  See below for more details.


Creating and adding a custom reader
===================================

The current spectral readers are geared towards SDSS-style spectra, but more will be added in the future and
it's easy to create a new custom spectral reader and add it to the list of readers.  Check the various functions
in reader.py to see examples of how to do it.

Here are the basics:
--------------------

.. code-block:: python

    from doppler.spec1d import Spec1D
    def myreader(filename):
        # Load the flux and wavelength (maybe from header keywords)
        spec = Spec1D(flux,wave=wave)
        return spec

If you are going to add LSF information (highly recommended):

.. code-block:: python

    from doppler.spec1d import Spec1D
    def myreader(filename):
        # Load the flux and wavelength information from the file
        spec = Spec1D(flux,wave=wave,lsfcoef=lsfcoef,lsftype='Gaussian',lsfxtype='Wave')
        return spec

If you know the Gaussian sigma as a polynomial function of Wavelength or Pixels, use ``lsfcoef``.  For multiple orders, the
dimensionality of ``lsfcoef`` should be [Ncoeff, Norder].  The coefficients should be sorted with the highest orders first and
the constant term last, as is usual in python.  **Note**, if your lsfxtype is "Wave", then it is assumed that the resulting
sigmas are also in wavelength units (Angstroms).  If you want to input an array of sigma values per pixel instead, then use ``lsfsigma``.

There is also a "Gauss-Hermite" LSF type, but currently this is only used for APOGEE spectra.

It's useful to check at the beginning of your reader that the file/spectrum is of the right type.  If it's not then just return ``None``.

|Doppler| can handle wavelengths in both vacuum or air and will properly convert between them as long as it knows what the
observed spectrum uses.  Make sure to set ``wavevac = True`` for vacuum wavelengths or ``False`` for air wavelengths.

Readers can specify a custom continuum function that will be used by the normalize() method for the continuum normalization.  Set the
Spec1D property ``continuum_func`` to the function you want to use.  The ``spec1d`` module has a function called ``continuum`` that is
normally used to |Doppler|.  A simple approach is to just modify the default parameters for ``continuum`` using the ``partial`` capability:

For example,

.. code-block:: python

	spec.continuum_func = functools.partial(spec1d.continuum,norder=4,perclevel=75.0,
	                                        binsize=0.15,interp=True)

But a completely separate function can also be used.  It just needs to accept a Spec1D object as the first positional argument and
return the continuum array with the same dimensions as the flux array.
	

Using a custom reader
---------------------

If you are using |Doppler| directly from python, you can add the custrom reader to the list of readers.

.. code-block:: python
		
    from doppler import reader
    from mymodule import myreader
    reader._readers['myreader'] = myreader

Now your reader should work with ``doppler.read()``.

If you are using the ``doppler`` command-line tool, you can use the custom reader by giving the python script filename in the call.

.. code-block:: bash
		
    doppler spectrum1001.fits --reader myreader.py

The name of the reader function has to be the same as the reader filename, e.g. myreader() and myreader.py


.. _faintspectra:

Faint spectra
=============

At a low S/N, noise can make a wrong velocity fit nearly as well as the right one.  Three things help with this:

- All plausible velocities are fitted, not only the best one of the first step.
- The continuum tweak is reduced where it is not significant, so that it does not remove the features of the star.
- If several solutions fit equally well, a weak prior prefers common stars (see ``rv.solution_penalty()``).  It adds
  (RV/300 km/s)\ :sup:`2`, and 9.2 for stars hotter than 10,000 K, to the total chi-squared when solutions are compared.  It does not
  change the fitted values, and does not matter for bright spectra.  Use ``prior=False`` in ``doppler.fit()`` to turn it off,
  for example for a sample of faint hot or hypervelocity stars.

In tests with APOGEE spectra with added noise, no velocity was wrong by more than 20 km/s at a S/N of 5 per pixel, and 2% at 3 (5%
for metal-poor stars).  For simulated low-resolution optical spectra (2000 pixels, R~1200), 2% were wrong at 5 and none at 8.  Real
spectra also have errors in the sky subtraction and wavelengths: with M2FS, 13% were off by more than 100 km/s at a S/N of 5-9, and
26% at 3-5.  Such velocities can be wrong by
hundreds of km/s with small uncertainties, so check them, for example by comparing several exposures.


.. _velocityrange:

Velocity range
==============

By default, velocities between -1000 and 1000 km/s are searched.  If you know more about your stars, a smaller range is safer for
faint spectra.  ``maxvel`` is either the largest absolute velocity or the lowest and highest one.  The velocities are the measured
ones, before the barycentric correction.

.. code-block:: python

    out, model, specm = doppler.fit(spec, maxvel=[-400,400])

On the command line this is ``--maxvel -400 400``.


.. _binaries:

Binaries and rotating stars
===========================

After the fit, the spectrum is cross-correlated with the best-fitting model.  The output has the velocity (``xcorr_vrel``) and height
(``ccpeak``) of the highest peak, and its full width at half maximum (``ccpfwhm``, km/s).  ``autofwhm`` is the width for the model with
itself.  If ``ccpfwhm`` is much larger than ``autofwhm``, then the star may rotate fast or be a binary.  The widths of
very wide peaks (more than about 1000 km/s) are too small.  To see the full function, for example to look for a second peak:

.. code-block:: python

    ccf = doppler.rv.final_ccf(specm, model, rv=out['vrel'][0])
    plt.plot(ccf['vel'][0], ccf['ccf'][0])
    plt.plot(ccf['vel'][0], ccf['autoccf'][0])


.. _hotstars:

Hot stars
=========

**Continuum.**  Hot stars have very broad hydrogen lines.  The first continuum, which is measured before the fit, follows part of these
lines.  They become too weak, and the fitted Teff and RV are wrong.  So if the best solution is hotter than 6500 K, |Doppler| goes back to
the original flux and fits the star again, starting at several temperatures.  Every model is multiplied by the 4th-order polynomial
continuum (one for each order of the spectrum) that fits best.  If this fits much worse than the first solution, for example because the
continuum is not smooth, the first solution is kept.  ``specm`` has the attribute ``contorder`` if the polynomial was used.  The settings are
the constants ``HOTCONT_...`` in ``doppler/rv.py``.  With ``notweak=True`` this step is skipped.  Give |Doppler| spectra of hot stars that are not
normalized, if you have them.

**Metallicity.**  Hot-star spectra have few metal lines, so [Fe/H] is poorly constrained and in the hot Cannon model it is degenerate with the RV.  Without a
constraint the least-squares fit sometimes drives [Fe/H] to -1.5 to -2.5 and the RV off by 10-20 km/s.  Therefore ``rv.fit_cannon()`` puts a
Gaussian prior on [Fe/H] when the initial Teff of a fit is at or above a threshold.  Two keywords control this:

- ``hotteff`` (default 8500.0): Teff threshold in K.  Set it to ``np.inf`` to turn the prior off.
- ``hotfehprior`` (default ``(0.0, 0.3)``): the (mean, sigma) of the [Fe/H] prior.

.. code-block:: python

    from doppler import rv
    # default: prior of 0.0 +/- 0.3 for Teff >= 8500 K
    out, model, specm = rv.fit_cannon(spec)
    # metal-poor halo BHB stars, for example
    out, model, specm = rv.fit_cannon(spec, hotfehprior=(-1.5, 0.5))
    # no prior
    import numpy as np
    out, model, specm = rv.fit_cannon(spec, hotteff=np.inf)

These keywords are only available in ``rv.fit_cannon()``, not yet in ``rv.fit()``, ``rv.jointfit()`` or the ``doppler`` command-line script,
which always use the defaults (and the simultaneous multi-spectrum step of a joint fit does not apply the prior).  Hot-star [Fe/H] values derived with the prior are pulled toward the prior
mean and should not be used for science.

Modules and useful functions
============================

There are 7 main modules:

- rv: This module has RV-related functions:

  - fit(): Fit a Cannon (default) or Payne model to a spectrum.
  - fit_cannon(), fit_payne(): The Cannon and Payne fitting functions called by fit().
  - jointfit(): Fit multiple spectra of the same star together.
  - final_ccf(): Cross-correlate a spectrum with its best-fitting model.
  - fine_rv_grid(): Refine an RV on a velocity grid with a parabola fit to the chi-squared minimum.
  - ccorrelate(): cross-correlate two flux arrays.
  - normspec(): Normalize a spectrum.  Spec1D objects use this for their normalize() method.

- cannon: This module has functions for working with Cannon models:

  - models: The default DopplerCannonModelSet (cool and hot models).  Call it with labels, e.g.
    ``cannon.models(teff=5000, logg=2.5, feh=-0.5, rv=10.0)``, to get a model spectrum.
  - model_spectrum(): Generate a stellar spectrum for specific stellar parameters and radial velocity from a Cannon model.
  - prepare_cannon_model(): Prepare a Cannon model (or list of them) for a specific spectrum.

- payne: This module has functions for working with Payne models.
- spec1d: Contains the Spec1D class and methods.
- lsf: Contains the Lsf classes and methods.
- utils: Various utlity functions.
- reader: Contains the spectrum readers.


