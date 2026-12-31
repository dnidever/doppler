.. doppler documentation master file, created by
   sphinx-quickstart on Tue Feb 16 13:03:42 2021.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

**********
Doppler
**********

Introduction
============
|Doppler| [#f1]_ is a general-purpose stellar radial velocity determination software.  It uses a forward-modeling approach, convolving a
model spectrum to the resolution or Line Spread Function (LSF) of the observed spectrum.  |Doppler| can be used with a high-resolution
model of the `The Cannon <https://github.com/andycasey/AnniesLasso>`_ (`Casey et al. 2016 <https://ui.adsabs.harvard.edu/abs/2016arXiv160303040C/abstract>`_)
and also of `The Payne <https://github.com/tingyuansen/The_Payne>`_ (`Ting et al. 2019 <https://ui.adsabs.harvard.edu/abs/2019ApJ...879...69T/abstract>`_),
both machine-learning approaches to modeling stellar spectra.
Doppler can determine the radial velocity (RV) and stellar parameters
for a spectrum of any wavelength (3000-18000A) and resolution (R<20,000 at the blue end and 120,000 at the red end) with minimal setup.

|Doppler| includes two Cannon models, both cubic in the three labels (Teff, logg, [Fe/H]):

- a cool-star model: Teff 3,500-8,000 K, logg 0-5, [Fe/H] -2.5 to +0.5
- a hot-star model: Teff 8,000-40,000 K, logg 2.5-5, [Fe/H] -2.5 to +0.5

The model whose label range contains the requested labels is used automatically, and the radial velocity is fit along with the labels.
The Payne model is a neural network with 33 labels (Teff, logg, Vmicro, [C/H], [N/H], [O/H], [Na/H], [Mg/H], [Al/H],
[Si/H], [P/H], [S/H], [K/H], [Ca/H], [Ti/H], [V/H], [Cr/H], [Mn/H], [Fe/H], [Co/H], [Ni/H], [Cu/H], [Ge/H], [Ce/H],
[Nd/H], [Ba/H], [Eu/H], [La/H], [Y/H], [Sc/H], [Zr/H], [Pr/H], [Yb/H]); |Doppler| can also fit radial velocity, rotational velocity
and macroturbulence with it.  If the microturbulence is neither fitted nor fixed, it follows a relation with Teff and logg that was
calibrated with APOGEE DR17 (``payne.vturb_relation()``).  All models cover 3000-18000A and were trained on synthetic spectra.

|Doppler| also has the ability to simultaneously fit ("jointfit") multiple spectra of a star, with a single set of stellar parameters and elemental
abundances and separate radial velocities for each spectrum.

.. toctree::
   :maxdepth: 1

   install
   gettingstarted
   examples
   testing
   modules
	      

Description
===========
|Doppler| fits spectra using a multi-step approach to zero-in on the best solution.

The default, multi-step approach using the Cannon is:

1. Compare the spectrum with a rough sampling of the Teff/logg/[Fe/H] parameter space at all velocities.  Cool stars are
   sampled at [Fe/H]=-0.5 and -2.0 (so that metal-poor stars are not matched to hot-star templates), and hot stars at solar
   [Fe/H].  The comparison uses the uncertainties of the pixels and allows for errors in the continuum.
2. Least-squares fitting of all stellar parameters and RV (``scipy.optimize.curve_fit`` with ``diff_step=1e-4``), starting at
   up to four different temperatures that fit well in the previous step, a metal-poor star, and, for faint spectra, up to four
   other velocities.  For each solution the continuum is tweaked, discrepant pixels are masked and the fit is redone, two times.
   Then the best solution is kept.
   For hot stars (initial Teff >= 8500 K) a Gaussian prior of 0.0 +/- 0.3 is put on [Fe/H].
   If the best solution is hotter than 6500 K, the star is fitted again with a polynomial continuum; see :ref:`hotstars`.
3. Fine grid in RV around the least-squares RV, holding the labels fixed.  The grid half-width is set by the RV uncertainty
   (10-30 km/s) and the minimum is found with a parabola fit (``rv.fine_rv_grid``), so the RV is not quantized to the grid spacing.
4. Run MCMC (if requested).

The approach with the Payne is:

1. Compare the spectrum with a rough sampling of the Teff/logg/[Fe/H]/[alpha/Fe] parameter space at all velocities.
2. Least-squares fitting of the basic Payne labels and RV, starting at up to four different temperatures that fit well in the
   previous step, and other velocities if the spectrum is faint.  This avoids local minima.  For each solution the continuum is tweaked, discrepant pixels are masked and the fit
   is redone, two times.  Then the best solution is kept.  Every label can take any value that the network was trained on.
   If the best solution is hotter than 6500 K, the star is fitted again with a polynomial continuum; see :ref:`hotstars`.
3. If abundances of individual elements are requested, fit all labels together.  The elements start at the [Fe/H] and [alpha/H]
   of the previous step.  Tweak the continuum, mask discrepant pixels, and redo the fit.
4. Fine grid in RV with a parabola fit to the minimum (same as for the Cannon).
5. Run MCMC (if requested).

When jointfit is used,

1. Run regular |Doppler| fit on each spectrum separately.
2. Find weighted mean of all labels and Vhelio.
3. Fit all spectra simultaneously determining one set of labels and a separate RV for each spectrum.

Spectra below the S/N cut (``snrcut``) skip step 1.  Their continuum is tweaked with the mean labels before step 3.

If the separate fit of a spectrum fails, there is a warning and the spectrum is only used in step 3.  Spectra with almost no good pixels
are left out, and their results are NaN.

   
|Doppler| can be called from python directly or the command-line script ``doppler`` can be used.


Examples
========

.. toctree::
    :maxdepth: 1

    examples
    gettingstarted


Doppler
=======
Here are the various input arguments for command-line script ``doppler``::

  usage: doppler [-h] [--outfile OUTFILE] [--payne] [--fitpars FITPARS]
                 [--fixpars FIXPARS] [--figfile FIGFILE] [-d OUTDIR] [-l] [-j]
                 [--snrcut SNRCUT] [-p] [-c] [-m] [-r READER] [-v] [-t]
                 [-nth NTHREADS] [--notweak] [--tpoly] [--tpolyorder TPOLYORDER]
                 [--maxvel LOW HIGH]
                 files [files ...]

  Run Doppler fitting on spectra

  positional arguments:
    files                 Spectrum FITS files or list

  optional arguments:
    -h, --help            show this help message and exit
    --outfile OUTFILE     Output filename
    --payne               Fit a Payne model
    --fitpars FITPARS     Payne labels to fit (e.g. TEFF,LOGG,FE_H
    --fixpars FIXPARS     Payne labels to hold fixed (e.g. TEFF:5500,LOGG:2.3
    --figfile FIGFILE     Figure filename
    -d OUTDIR, --outdir OUTDIR
                          Output directory
    -l, --list            Input is a list of FITS files
    -j, --joint           Joint fit all the spectra
    --snrcut SNRCUT       S/N threshold to fit spectrum separately
    -p, --plot            Save the plots
    -c, --corner          Make corner plot with MCMC results
    -m, --mcmc            Run MCMC when fitting spectra individually
    -r READER, --reader READER
                          The spectral reader to use
    -v, --verbose         Verbose output
    -t, --timestamp       Add timestamp to Verbose output
    -nth NTHREADS, --nthreads NTHREADS
                          Number of threads to use
    --notweak             Do not tweak the continuum using the model
    --tpoly               Use low-order polynomial for tweaking
    --tpolyorder TPOLYORDER
                          Polynomial order to use for tweaking
    --maxvel LOW HIGH     Range of velocities to search and fit in km/s (default
                          -1000 1000)

*****
Index
*****

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`			  
			  
.. rubric:: Footnotes

.. [#f1] For `Christian Doppler <https://en.wikipedia.org/wiki/Christian_Doppler>`_ who was an Austrian physicist who discovered the `Doppler effect <https://en.wikipedia.org/wiki/Doppler_effect>`_ which is the change in frequency of a wave due to the relative speed of the source and observer.
