#!/usr/bin/env python

"""RV.PY - Generic Radial Velocity Software

"""

from __future__ import print_function

__authors__ = 'David Nidever <dnidever@montana.edu>'
__version__ = '20210605'  # yyyymmdd                                                                                                                           

import os
#import sys, traceback
import contextlib, io, sys
import numpy as np
import warnings
from astropy.io import fits
from astropy.table import Table
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from astropy.wcs import WCS
from scipy.ndimage import median_filter,gaussian_filter1d
from dlnpyutils.minpack import curve_fit
from scipy.optimize import least_squares
from scipy.interpolate import interp1d
import thecannon as tc
from dlnpyutils import utils as dln, bindata
from .spec1d import Spec1D
from . import (cannon,payne,utils,reader)
import copy
import emcee
import corner
import logging
import time
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
import subprocess
try:
    import __builtin__ as builtins # Python 2
except ImportError:
    import builtins # Python 3
    
# Ignore these warnings, it's a bug
warnings.filterwarnings("ignore", message="numpy.dtype size changed")
warnings.filterwarnings("ignore", message="numpy.ufunc size changed")

cspeed = 2.99792458e5  # speed of light in km/s

def xcorr_dtype(nlag):
    """Return the dtype for the xcorr structure"""
    dtype = np.dtype([("xshift0",float),("ccp0",float),("xshift",float),("xshifterr",float),
                      ("xshift_interp",float),("ccf",(float,nlag)),("ccferr",(float,nlag)),("ccnlag",int),
                      ("cclag",(int,nlag)),("ccpeak",float),("ccpfwhm",float),("ccp_pars",(float,4)),
                      ("ccp_perror",(float,4)),("ccp_polycoef",(float,4)),("vrel",float),
                      ("vrelerr",float),("w0",float),("dw",float),("chisq",float)])
    return dtype

# astropy.modeling can handle errors and constraints


# https://stackoverflow.com/questions/2828953/silence-the-stdout-of-a-function-in-python-without-trashing-sys-stdout-and-resto
# usage:
#  with mute():
#    foo()
@contextlib.contextmanager
def mute():
    '''Prevent print to stdout, but if there was an error then catch it and
    print the output before raising the error.'''

    saved_stdout = sys.stdout
    saved_stderr = sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()    
    try:
        yield
    except Exception:
        saved_output = sys.stdout
        saved_outerr = sys.stderr
        sys.stdout = saved_stdout
        sys.stderr = saved_stderr
        print(saved_output.getvalue())
        print(saved_outerr.getvalue())        
        raise
    sys.stdout = saved_stdout
    sys.stderr = saved_stderr

    
# Typical relative error of the first continuum, for tweakcontinuum()
CONTINUUM_ERROR = 0.05


def tweakcontinuum(spec,model,smlen=None,usepoly=False,polyorder=3,conterr=None):
    """
    Tweak the continuum normalization of an observed spectrum using a good-fit model.

    Parameters
    ----------
    spec : Spec1D object
         The normalized observed spectrum.
    model : Spec1D object
         Model spectrum on the same wavelengths.
    smlen : float, optional
         Gaussian smoothing length (FWHM) of the observed/model ratio in pixels.  Default is
         a tenth of the spectrum.
    usepoly : bool, optional
         Fit the ratio with a low-order polynomial instead of smoothing it.
         Default is False.
    polyorder : int, optional
         Order of the polynomial.  Default is 3.
    conterr : float, optional
         Typical relative error of the continuum on the scale of `smlen`.  Corrections that
         are more uncertain than this are reduced.  Default is CONTINUUM_ERROR.

    Returns
    -------
    spec : Spec1D object
         Copy of the spectrum with the new continuum.  The input is not changed.

    Notes
    -----
    The ratio is the best-fitting scale of the model, with inverse-variance weights.  Pixels
    that are negative because of noise are used as well, otherwise the continuum of a faint
    spectrum would be too high.

    With smoothing, the ratio is a straight line times a smooth correction.  The correction
    is multiplied by conterr**2/(conterr**2+sigma**2), where sigma is its uncertainty.
    For bright spectra this is 1.  For faint ones, the full correction would mostly fit noise
    and could turn the features of a star into continuum, so that a model without
    features fits as well as the right one.
    """

    if model is None or hasattr(model,'flux')==False:
        return spec
    spec = spec.copy()
    
    if smlen is None:
        smlen = spec.npix/10.0
    if conterr is None:
        conterr = CONTINUUM_ERROR
        
    if hasattr(spec,'cont') is False:
        spec.cont = spec.flux.copy()*0+1

    sigpix = smlen/2.35482
    x = np.linspace(-1,1,spec.npix)

    def weighted_polyfit(ratio,wt,order):
        """Polynomial fit of the ratio with weights, evaluated for all pixels."""
        return np.polyval(np.polyfit(x,ratio,order,w=np.sqrt(wt)),x)

    # Loop over orders
    for i in range(spec.norder):
        ind = slice(None) if spec.norder==1 else (slice(None),i)
        flux, err, mflux = spec.flux[ind], spec.err[ind], model.flux[ind]
        good = np.isfinite(flux) & np.isfinite(err) & np.isfinite(mflux)
        good &= (err > 0) & (err < 1e20) & (mflux > 0)
        if spec.mask is not None:
            good &= (spec.mask[ind]==False)
        if np.sum(good) < 10: continue
        ratio = np.ones(spec.npix,float)
        ratio[good] = flux[good]/mflux[good]
        wt = np.zeros(spec.npix,float)
        wt[good] = (mflux[good]/err[good])**2     # inverse variance of the ratio
        wt /= np.max(wt)
        wtscale = np.max((mflux[good]/err[good])**2)
        if usepoly:
            sm = weighted_polyfit(ratio,wt,polyorder)
        else:
            line = weighted_polyfit(ratio,wt,1)
            line = np.maximum(line,0.1)
            sumwt = gaussian_filter1d(wt,sigpix,mode='constant',truncate=5)
            sumwt = np.maximum(sumwt,1e-20)
            corr = gaussian_filter1d(wt*(ratio/line-1),sigpix,mode='constant',truncate=5)/sumwt
            # Variance of the weighted mean.  The square of a Gaussian kernel is a kernel that
            #  is narrower by sqrt(2), times 1/(2*sqrt(pi)*sigma)
            var = gaussian_filter1d(wt,sigpix/np.sqrt(2),mode='constant',truncate=5)
            var *= 1/(2*np.sqrt(np.pi)*sigpix)/sumwt**2/wtscale
            sm = line*(1+corr*conterr**2/(conterr**2+var))
        # The continuum has to stay positive
        sm = np.where(np.isfinite(sm),np.maximum(sm,0.1),1.0)
        spec.cont[ind] *= sm
        spec.flux[ind] /= sm
        spec.err[ind] /= sm
            
    return spec

# Hot stars have hydrogen lines that are much broader than the bins of the first continuum.
#  Their continuum is a polynomial that is fitted together with the star, see PolyContinuum
HOTCONT_TEFF = 6500.0      # K, solutions that are hotter use the polynomial continuum
HOTCONT_ORDER = 4          # order of the polynomial
HOTCONT_STARTS = [6800.0,8000.0,9500.0,12000.0,16000.0,25000.0]     # K, starting points
HOTCONT_TOL = 1e-6          # relative tolerance of the last fit, much smaller than the noise
HOTCONT_MAXRATIO = 1.25    # not used if the reduced chi is larger than before by more than this


def flatten_continuum(spec):
    """
    Undo the normalization of a spectrum, and only divide each order by its median.

    Parameters
    ----------
    spec : Spec1D object
         The normalized spectrum.  If it does not have a continuum (it was already normalized
         when it was read), then the flux is used as it is.

    Returns
    -------
    flat : Spec1D object
         Copy with the original shape of the continuum.  The input is not changed.

    Example
    -------

    .. code-block:: python

         flat = flatten_continuum(spec)

    """
    flat = spec.copy()
    if flat._cont is None:
        flat.cont = np.ones(flat.flux.shape,float)
    cont = np.array(flat.cont,float)
    for i in range(flat.norder):
        ind = slice(None) if flat.norder==1 else (slice(None),i)
        flux = flat.flux[ind]*cont[ind]
        good = np.isfinite(flux) & (flat.err[ind] < 1e20) & (flat.err[ind] > 0)
        scale = np.median(flux[good]) if np.sum(good)>0 else 1.0
        if not np.isfinite(scale) or scale <= 0: scale = 1.0
        flat.flux[ind] = flux/scale
        # Masked pixels keep their very large error
        flat.err[ind] = np.where(flat.err[ind] < 1e20,flat.err[ind]*cont[ind]/scale,flat.err[ind])
        cont[ind] = scale
    flat.cont = cont
    return flat


class PolyContinuum:
    """
    Polynomial continuum for each order, solved for any model spectrum.

    The best coefficients for a model are a linear least-squares problem.  With this, a fit
    of the stellar parameters does not depend on a first guess of the continuum
    ("variable projection").

    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum, e.g. from flatten_continuum().
    order : int, optional
         Order of the polynomials.  Default is HOTCONT_ORDER.

    Example
    -------

    .. code-block:: python

         poly = PolyContinuum(flatten_continuum(spec))
         flux = model.flux*poly.solve(model.flux)

    """

    def __init__(self,spec,order=HOTCONT_ORDER):
        self.shape = spec.flux.shape
        self.npix,self.norder = spec.npix,spec.norder
        flux = np.array(spec.flux,float).reshape(self.npix,self.norder)
        err = np.array(spec.err,float).reshape(self.npix,self.norder)
        good = np.isfinite(flux) & np.isfinite(err) & (err>0) & (err<1e20)
        if spec.mask is not None: good &= ~spec.mask.reshape(self.npix,self.norder)
        self.weight = np.zeros(flux.shape,float)     # 1/err, zero for bad pixels
        self.weight[good] = 1/err[good]
        self.flux = np.where(good,flux,0.0)
        self.basis = np.polynomial.legendre.legvander(np.linspace(-1,1,self.npix),order)

    def solve(self,mflux):
        """
        Best polynomials for a model.

        Parameters
        ----------
        mflux : numpy array
             Flux of the normalized model, in the shape of the spectrum.

        Returns
        -------
        cont : numpy array
             The continuum, in the same shape.
        """
        mflux = np.nan_to_num(np.array(mflux,float).reshape(self.npix,self.norder))
        cont = np.ones(mflux.shape,float)
        for i in range(self.norder):
            wt = self.weight[:,i]
            if np.sum(wt>0) <= 2*self.basis.shape[1]: continue
            design = self.basis*(mflux[:,i]*wt)[:,None]
            coef = np.linalg.lstsq(design,self.flux[:,i]*wt,rcond=None)[0]
            cont[:,i] = self.basis @ coef
        return cont.reshape(self.shape)

    def project(self,mflux,cont,jac):
        """
        Derivatives of the model times its best continuum.

        Parameters
        ----------
        mflux : numpy array
             Flux of the normalized model, in the shape of the spectrum.
        cont : numpy array
             Output of solve() for the model.
        jac : numpy array
             Derivatives of the normalized model.  The first axis is the flattened
             spectrum and the second one is the parameter.

        Returns
        -------
        newjac : numpy array
             The derivatives, in the same shape.  Changes that the continuum can take up
             are removed (Kaufman's approximation).  Zero for bad pixels.
        """
        npar = jac.shape[1]
        mflux = np.nan_to_num(np.array(mflux,float).reshape(self.npix,self.norder))
        cont = cont.reshape(self.npix,self.norder)
        jac = np.nan_to_num(jac.reshape(self.npix,self.norder,npar))
        newjac = np.zeros(jac.shape,float)
        for i in range(self.norder):
            wt = self.weight[:,i]
            good = wt>0
            wjac = jac[good,i,:]*(cont[good,i]*wt[good])[:,None]
            if np.sum(good) > 2*self.basis.shape[1]:
                q,_ = np.linalg.qr(self.basis[good]*(mflux[good,i]*wt[good])[:,None])
                wjac = wjac-q @ (q.T @ wjac)
            newjac[good,i,:] = wjac/wt[good][:,None]
        return newjac.reshape(-1,npar)


def apply_polycontinuum(spec,model,order=HOTCONT_ORDER):
    """
    Divide a spectrum by the polynomial continuum that fits best with a model.

    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum, e.g. from flatten_continuum().
    model : Spec1D object
         Normalized model spectrum on the same wavelengths.
    order : int, optional
         Order of the polynomials.  Default is HOTCONT_ORDER.

    Returns
    -------
    newspec : Spec1D object
         Copy of the spectrum with the new continuum.  Its attribute `contorder` is the
         order of the polynomial.
    """
    newspec = spec.copy()
    cont = np.maximum(PolyContinuum(spec,order).solve(model.flux),0.01)
    newspec.flux = newspec.flux/cont
    newspec.err = np.where(newspec.err < 1e20,newspec.err/cont,newspec.err)
    newspec.cont = newspec.cont*cont
    newspec.contorder = order
    return newspec


def mask_flattened(flat,model,order=HOTCONT_ORDER,verbose=False):
    """
    Mask discrepant pixels in a spectrum that is not normalized.

    Parameters
    ----------
    flat : Spec1D object
         The observed spectrum from flatten_continuum().
    model : Spec1D object
         The best-fitting model, normalized.
    order : int, optional
         Order of the polynomial continuum.  Default is HOTCONT_ORDER.
    verbose : bool, optional
         Verbose output.  Default is False.

    Returns
    -------
    newflat : Spec1D object
         Copy with more masked pixels.  The continuum is not changed.
    """
    masked = utils.maskdiscrepant(apply_polycontinuum(flat,model,order),model,verbose=verbose)
    newflat = flat.copy()
    newflat.err = np.where(masked.err < 1e20,newflat.err,1e30)
    newflat.mask = masked.mask.copy()
    return newflat


def add_polycontinuum(func,jac,speclist,order=HOTCONT_ORDER):
    """
    Multiply the models of several spectra by their best polynomial continuum.

    Parameters
    ----------
    func : function
         Model of all spectra in one array, in the form curve_fit needs.  The spectra are
         flattened order by order.
    jac : function
         Derivatives of `func`.
    speclist : list of Spec1D objects
         The observed spectra.
    order : int, optional
         Order of the polynomials.  Default is HOTCONT_ORDER.

    Returns
    -------
    newfunc : function
         The models times the continuum.
    newjac : function
         Derivatives of `newfunc`.
    """
    polys = [PolyContinuum(s,order) for s in speclist]
    first = np.r_[0,np.cumsum([p.npix*p.norder for p in polys])]

    def split(flux):
        """Fluxes of the individual spectra, with the wavelength on the first axis."""
        return [flux[first[i]:first[i+1]].reshape(p.norder,p.npix).T for i,p in enumerate(polys)]

    def newfunc(x,*pars):
        """Models times their best continuum."""
        flux = func(x,*pars)
        # The models do not cover these parameters
        if np.max(flux)>1000: return flux
        return np.concatenate([(m*p.solve(m).reshape(m.shape)).T.flatten() for p,m in zip(polys,split(flux))])

    def newjac(x,*pars):
        """Derivatives of newfunc()."""
        flux,dflux = func(x,*pars),jac(x,*pars)
        npar = dflux.shape[1]
        out = np.zeros(dflux.shape,float)
        for i,(p,m) in enumerate(zip(polys,split(flux))):
            ind = slice(first[i],first[i+1])
            d = dflux[ind].reshape(p.norder,p.npix,npar).transpose(1,0,2).reshape(-1,npar)
            d = p.project(m,p.solve(m),d)
            out[ind] = d.reshape(p.npix,p.norder,npar).transpose(1,0,2).reshape(-1,npar)
        return out

    return newfunc,newjac


def joint_continuum(speclist,specmlist,fitted,teff,startmodel,tweak=True,usepoly=False,polyorder=3,
                    verbose=False):
    """
    Get the spectra ready for the first joint fit.

    Parameters
    ----------
    speclist : list of Spec1D objects
         The original spectra.
    specmlist : list of Spec1D objects
         The normalized and masked spectra, from the individual fits if there was one.
    fitted : numpy array of bool
         True for the spectra with an individual fit.
    teff : float
         Mean temperature of the individual fits (K).
    startmodel : function
         Returns the model of the mean parameters for the spectrum with a given index.
    tweak : bool, optional
         Correct the continuum.  Default is True.
    usepoly : bool, optional
         Use a polynomial to tweak the continuum.  See tweakcontinuum().  Default is False.
    polyorder : int, optional
         Order of the polynomial.  Default is 3.
    verbose : bool, optional
         Verbose output.  Default is False.

    Returns
    -------
    newlist : list of Spec1D objects
         The spectra for the joint fit.
    contorder : int
         Order of the polynomial continuum for hot stars.  None for other stars.

    Notes
    -----
    The individual fits correct the continuum.  Without this, the continuum of a faint
    spectrum is too high, and the joint fit would get wrong stellar parameters from it.  So
    spectra without an individual fit are corrected with the mean parameters.
    """
    if not tweak or not np.any(fitted): return specmlist,None
    ishot = [getattr(s,'contorder',None) is not None for s,f in zip(specmlist,fitted) if f]
    hot = teff >= HOTCONT_TEFF and np.mean(ishot) >= 0.5
    newlist = []
    for i,specm in enumerate(specmlist):
        if not hot and fitted[i]:
            newlist.append(specm)
            continue
        model = startmodel(i)
        if hot:
            flat = flatten_continuum(prepare_visit(speclist[i])[0])
            newlist.append(flat if model is None else mask_flattened(flat,model,verbose=verbose))
        else:
            newlist.append(tweakcontinuum(specm,model,usepoly=usepoly,polyorder=polyorder))
    return newlist,HOTCONT_ORDER if hot else None


def specfigure(figfile,spec,fmodel,out,annotlabels=None,original=None,verbose=True,figsize=10,ispayne=False):
    """
    Make diagnostic figure.

    Parameters
    ----------
    figfile : str
       Output figure filename.
    spec : Spec1D object
       The observed spectrum used for the fitting (normalized, masked and tweaked).
    fmodel : Spec1D object
       The best-fitting model (Cannon or Payne) spectrum.
    out : numpy structured array
       Catalog of best-fitting values to use for the annotation.
    annotlabels : list, optional
       The list of labels to use for the annotation.  Default is ['teff','logg','feh','vrel'].
    original : Spec1D object, optional
       The original but normalized spectrum.  Not tweaked or masked.
    verbose : boolean, optional
       Verbose output.  Default is True.
    figsize : float, optional
       Figure size to use.  Default is 10 inches.
    ispayne: boolean, optional
       Is this a Payne model.  Default is False.

    Returns
    -------
    Figure is saved to figfile.

    Example
    -------
    .. code-block:: python
           
         specfigure(figfile,specm,fmodel,out,original=orig,verbose=True,ispayne=True,annotlabels=annotlabels)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging    
    
    if annotlabels is None:
        annotlabels = ['teff','logg','feh','vrel']
    #import matplotlib
    backend = matplotlib.rcParams['backend']
    matplotlib.use('Agg')
    #import matplotlib.pyplot as plt
    if os.path.exists(figfile): os.remove(figfile)
    norder = spec.norder
    nlegcol = 2
    if original is not None: nlegcol=3
    # Single-order plot
    if norder==1:
        fig,ax = plt.subplots()
        fig.set_figheight(figsize*0.5)
        fig.set_figwidth(figsize)
        if original is not None:
            plt.plot(original.wave,original.flux,color='green',label='Original',linewidth=1)
        plt.plot(spec.wave,spec.flux,'b',label='Masked Data',linewidth=1)
        plt.plot(fmodel.wave,fmodel.flux,'r',label='Model',linewidth=1,alpha=0.8)
        leg = ax.legend(loc='upper left', frameon=True, framealpha=0.8, ncol=nlegcol)
        plt.xlabel('Wavelength (Angstroms)')
        plt.ylabel('Normalized Flux')
        xr = dln.minmax(spec.wave)
        yr = [np.min([spec.flux,fmodel.flux]), np.max([spec.flux,fmodel.flux])]
        if original is not None:
            yr = [np.min([original.flux,spec.flux,fmodel.flux]), np.max([spec.flux,fmodel.flux])]            
        yr = [yr[0]-dln.valrange(yr)*0.15,yr[1]+dln.valrange(yr)*0.15]
        yr = [np.max([yr[0],-0.2]), np.min([yr[1],2.0])]
        plt.xlim(xr)
        plt.ylim(yr)
        snr = np.nanmedian(spec.flux/spec.err)
        plt.title(spec.filename)
        if ispayne is False:
            ax.annotate(r'S/N=%5.1f   Teff=%5.1f$\pm$%5.1f  logg=%5.2f$\pm$%5.2f  [Fe/H]=%5.2f$\pm$%5.2f   Vrel=%5.2f$\pm$%5.2f   chisq=%5.2f' %
                        (snr, out['teff'], out['tefferr'], out['logg'], out['loggerr'], out['feh'], out['feherr'], out['vrel'], out['vrelerr'], out['chisq']),
                        xy=(np.mean(xr), yr[0]+dln.valrange(yr)*0.05),ha='center')
        else:
            fmt = r'S/N=%5.1f '
            annotarr = [snr]
            for k,name in enumerate(annotlabels):
                fmt += name+r'=%5.1f$\pm$%5.1f  '
                annotarr += [dln.first_el(out[name]),dln.first_el(out[name+'err'])]
            fmt += r' chisq=%5.2f'
            annotarr += [dln.first_el(out['chisq'])]
            ax.annotate(fmt % tuple(annotarr), xy=(np.mean(xr), yr[0]+dln.valrange(yr)*0.05),ha='center')
            
    # Multi-order plot
    else:
        fig,ax = plt.subplots(norder)
        fig.set_figheight(figsize)
        fig.set_figwidth(figsize)
        for i in range(norder):
            if original is not None:
                ax[i].plot(original.wave[:,i],original.flux[:,i],color='green',label='Original',linewidth=1)            
            ax[i].plot(spec.wave[:,i],spec.flux[:,i],'b',label='Masked Data',linewidth=1)
            ax[i].plot(fmodel.wave[:,i],fmodel.flux[:,i],'r',label='Model',linewidth=1,alpha=0.8)
            if i==0:
                leg = ax[i].legend(loc='upper left', frameon=True, framealpha=0.8, ncol=nlegcol)
            ax[i].set_xlabel('Wavelength (Angstroms)')
            ax[i].set_ylabel('Normalized Flux')
            xr = dln.minmax(spec.wave[:,i])
            yr = [np.min([spec.flux[:,i],fmodel.flux[:,i]]), np.max([spec.flux[:,i],fmodel.flux[:,i]])]
            if original is not None:
                yr = [np.min([original.flux[:,i],spec.flux[:,i],fmodel.flux[:,i]]), np.max([spec.flux[:,i],fmodel.flux[:,i]])]
            yr = [yr[0]-dln.valrange(yr)*0.05,yr[1]+dln.valrange(yr)*0.05]
            if i==0:
                yr = [yr[0]-dln.valrange(yr)*0.15,yr[1]+dln.valrange(yr)*0.05]            
            yr = [np.max([yr[0],-0.2]), np.min([yr[1],2.0])]
            ax[i].set_xlim(xr)
            ax[i].set_ylim(yr)
            # legend
            if i==0:
                snr = np.nanmedian(spec.flux/spec.err)
                ax[i].set_title(spec.filename)
                if ispayne is False:
                    ax[i].annotate(r'S/N=%5.1f   Teff=%5.1f$\pm$%5.1f  logg=%5.2f$\pm$%5.2f  [Fe/H]=%5.2f$\pm$%5.2f   Vrel=%5.2f$\pm$%5.2f   chisq=%5.2f' %
                                   ((snr,)+tuple(dln.first_el(out[n]) for n in ['teff','tefferr','logg','loggerr','feh','feherr','vrel','vrelerr','chisq'])),
                                   xy=(np.mean(xr), yr[0]+dln.valrange(yr)*0.05),ha='center')
                else:
                    fmt = r'S/N=%5.1f '
                    annotarr = [snr]
                    for k,name in enumerate(annotlabels):
                        fmt += name+r'=%5.1f$\pm$%5.1f  '
                        annotarr += [dln.first_el(out[name]),dln.first_el(out[name+'err'])]
                    fmt += r' chisq=%5.2f'
                    annotarr += [dln.first_el(out['chisq'])]
                    ax[i].annotate(fmt % tuple(annotarr), xy=(np.mean(xr), yr[0]+dln.valrange(yr)*0.05),ha='center')
    plt.savefig(figfile,bbox_inches='tight')
    plt.close(fig)
    if verbose is True: print('Figure saved to '+figfile)
    matplotlib.use(backend)  # back to the original backend

def _lagsum(a, b, lag):
    """
    Sum the products of two arrays at a set of pixel lags.

    For each lag this returns sum_j a[j]*b[j+lag] over the overlapping
    pixels.  All lags are computed at once with an FFT.

    Parameters
    ----------
    a : numpy array
        First 1D array.  Must be finite.
    b : numpy array
        Second 1D array, with the same length as `a`.  Must be finite.
    lag : numpy array
        Integer lags in pixels, between -(len(a)-1) and len(a)-1.

    Returns
    -------
    out : numpy array
        The lagged product sum for each element of `lag`.

    Notes
    -----
    This replaces an explicit loop over lags in ccorrelate().  The results
    agree with the direct sums to floating-point (FFT round-off) precision.

    Example
    -------
    .. code-block:: python

         cross = _lagsum(x,y,np.arange(-100,101))

    """
    from scipy.signal import correlate
    n = len(a)
    full = correlate(b, a, mode='full', method='fft')   # index m <-> lag m-(n-1)
    return full[np.asarray(lag,int)+n-1]


def ccorrelate(x, y, lag, yerr=None, covariance=False, double=None, nomean=False):
    """This function computes the cross correlation of two samples.

    This function computes the cross correlation Pxy(L) or cross
    covariance Rxy(L) of two sample populations X and Y as a function
    of the lag (L).

    This was translated from APC_CORRELATE.PRO which was itself a
    modification to the IDL C_CORRELATE.PRO function.

    Parameters
    ----------
    x : array
      The first array to cross correlate (e.g., the template).  If y is 2D
      (e.g., [Npix,Norder]), then x can be either 2D or 1D.  If x is 1D, then
      the cross-correlation is performed between x and each order of y and
      a 2D array will be output.  If x is 2D, then the cross-correlation
      of each order of x and y is performed and the results combined.
    y : array
      The second array to cross correlate.  Must be the same lenght as x.
      Can be 2D (e.g., [Npix, Norder]), but the shifting is always done
      on the 1st dimension.
    lag : array
      Vector that specifies the absolute distance(s) between
             indexed elements of x in the interval [-(n-2), (n-2)].
    yerr : array, optional
       Array of uncertainties in y.  Must be the same shape as y.
    covariange : bool
        If true, then the sample cross covariance is computed.

    Returns
    -------
    cross : array
         The cross correlation or cross covariance.
    cerror : array
         The uncertainty in "cross".  Only if "yerr" is input.

    Example
    -------

    Define two n-element sample populations.

    .. code-block:: python

         x = [3.73, 3.67, 3.77, 3.83, 4.67, 5.87, 6.70, 6.97, 6.40, 5.57]
         y = [2.31, 2.76, 3.02, 3.13, 3.72, 3.88, 3.97, 4.39, 4.34, 3.95]

    Compute the cross correlation of X and Y for LAG = -5, 0, 1, 5, 6, 7

    .. code-block:: python

         lag = [-5, 0, 1, 5, 6, 7]
         result = ccorrelate(x, y, lag)

    The result should be:

    .. code-block:: python

         [-0.428246, 0.914755, 0.674547, -0.405140, -0.403100, -0.339685]

    """


    # Compute the sample cross correlation or cross covariance of
    # (Xt, Xt+l) and (Yt, Yt+l) as a function of the lag (l).

    xshape = x.shape
    yshape = y.shape
    nx = xshape[0]
    if x.ndim==1:
        nxorder = 1
    else:
        nxorder = xshape[1]
    ny = yshape[0]
    if y.ndim==1:
        nyorder = 1
    else:
        nyorder = yshape[1]
    npix = nx
    norder = np.maximum(nxorder,nyorder)

    # Check the inputs
    if (nx != len(y)):
        raise ValueError("X and Y arrays must have the same number of pixels in 1st dimension.")

    if (x.ndim>2) | (y.ndim>2):
        raise ValueError("X and Y must be 1D or 2D.")

    if (x.ndim==2) & (y.ndim==1):
        raise ValueError("If X is 2D then Y must be as well.")

    # If X and Y are 2D then their Norders must be the same
    if (x.ndim==2) & (y.ndim==2) & (nxorder!=nyorder):
        raise ValueError("If X and Y are 2D then their length in the 2nd dimension must be the same.")

    # Check that Y and Yerr have the same length
    if yerr is not None:
        if (y.shape != yerr.shape):
            raise ValueError("Y and Yerr must have the same shape.")
    
    if (nx<2):
        raise ValueError("X and Y arrays must contain 2 or more elements.")
    
    # Reshape arrays to [Npix,Norder], even if both are 1D
    xd = x.copy()
    yd = y.copy()
    if yerr is not None: yderr=yerr.copy()
    if (norder>1):
        if (x.ndim==1):
            # make multiple copies of X
            xd = yd.copy()*0.0
            for i in range(norder):
                xd[:,i] = x.copy()
    else:
        xd = xd.reshape(npix,1)
        yd = yd.reshape(npix,1)        
        if yerr is not None:
            yderr = yderr.reshape(npix,1)
        
    # Remove the means
    if nomean is False:
        for i in range(norder):
            xd[:,i] -= np.nanmean(xd[:,i])
            yd[:,i] -= np.nanmean(yd[:,i])
      
    # Set NaNs or Infs to 0.0, mask bad pixels
    fx = np.isfinite(xd)
    ngdx = np.sum(fx)
    nbdx = np.sum((fx==False))
    if nbdx>0: xd[(fx==False)]=0.0
    fy = np.isfinite(yd)
    if yerr is not None:
        fy &= (yderr<1e20)   # mask out high errors as well
    ngdy = np.sum(fy)
    nbdy = np.sum((fy==False))
    if nbdy>0:
        yd[(fy==False)]=0.0
        if yerr is not None: yderr[(fy==False)]=0.0
    nlag = len(lag)

    # MULTI-ORDER with ONE template and ONE spectrum to cross-correlate
    ###################################################################
    # This is 2.3x faster than the original method down below
    #   for (4936, 3) spectra and nlag=765
    if (norder>1) & (nxorder == nyorder):

        # Initialize the output arrays
        cross = np.zeros(nlag,dtype=float)
        cross_error = np.zeros(nlag,dtype=float)
        num = np.zeros(nlag,dtype=int)  # number of "good" points at this lag        
        
        # flatten multi-order to 1D with buffer
        buff = np.max(np.abs(lag))
        xd1 = np.zeros(nx*norder + (norder-1)*buff,float)
        yd1 = np.zeros(nx*norder + (norder-1)*buff,float)
        yderr1 = np.zeros(nx*norder + (norder-1)*buff,float)
        fx1 = np.zeros(nx*norder + (norder-1)*buff,bool)
        fy1 = np.zeros(nx*norder + (norder-1)*buff,bool)    
        for i in range(norder):
            lo = i*(nx+buff)
            hi = lo+nx
            xd1[lo:hi] = xd[:,i]
            yd1[lo:hi] = yd[:,i]
            yderr1[lo:hi] = yderr[:,i]
            fx1[lo:hi] = fx[:,i]
            fy1[lo:hi] = fy[:,i]        
        nx1 = len(xd1)
            
        # All lags at once with FFTs (same sums as the explicit lag loop)
        cross = _lagsum(xd1,yd1,lag)
        num = np.round(_lagsum(fx1.astype(float),fy1.astype(float),lag)).astype(int)
        if yerr is not None:
            cross_error = _lagsum(xd1**2,yderr1**2,lag)

        rmsx = np.sqrt(np.sum((xd*fx)**2))
        if rmsx==0.0: rmsx=1.0
        rmsy = np.sqrt(np.sum((yd*fy)**2))
        if rmsy==0.0: rmsy=1.0    

        # Normalize by number of "good" points
        cross *= np.max(num)
        pnum = (num>0)
        cross[pnum] /= num[pnum]  # normalize by number of "good" points
        # Take sqrt to finish adding errors in quadrature
        cross_error = np.sqrt(cross_error)
        # normalize
        cross_error *= np.max(num)
        cross_error[pnum] /= num[pnum]

        # Divide by N for covariance, or divide by variance for correlation.
        nelements = npix*norder
        if covariance is True:
            cross /= nelements
            cross_error /= nelements
        else:
            cross /= rmsx*rmsy
            cross_error /= rmsx*rmsy

        
    # SIGLE-ORDER OR ONE template with MULTIPLE spectrum to cross-correlate
    #######################################################################
    else:

        # Initialize the output arrays
        cross = np.zeros((nlag,norder),dtype=float)
        cross_error = np.zeros((nlag,norder),dtype=float)
        num = np.zeros((nlag,norder),dtype=int)  # number of "good" points at this lag        
        rmsx = np.zeros(norder,dtype=float)
        rmsy = np.zeros(norder,dtype=float)    
    
        # Loop over orders
        for i in range(norder):
            # All lags at once with FFTs (same sums as the explicit lag loop)
            cross[:,i] = _lagsum(xd[:,i],yd[:,i],lag)
            num[:,i] = np.round(_lagsum(fx[:,i].astype(float),fy[:,i].astype(float),lag)).astype(int)
            if yerr is not None:
                cross_error[:,i] = _lagsum(xd[:,i]**2,yderr[:,i]**2,lag)
                    
            if (npix>2):
                rmsx[i] = np.sum(xd[fx[:,i],i]**2)
                if (rmsx[i]==0): rmsx[i]=1.0
                rmsy[i] = np.sum(yd[fy[:,i],i]**2)
                if (rmsy[i]==0): rmsy[i]=1.0
            else:
                rmsx[i] = 1.0
                rmsy[i] = 1.0
    
        # Both X and Y are 2D, sum data from multiple orders
        if (nxorder>1) & (nyorder>1):
            cross = np.sum(cross,axis=1).reshape(nlag,1)
            cross_error= np.sum(cross_error,axis=1).reshape(nlag,1)
            num = np.sum(num,axis=1).reshape(nlag,1)
            rmsx = np.sqrt(np.sum(rmsx,axis=0)).reshape(1)
            rmsy = np.sqrt(np.sum(rmsy,axis=0)).reshape(1)
            norder = 1
            nelements = npix*norder
        else:
            rmsx = np.sqrt(rmsx)
            rmsy = np.sqrt(rmsy)        
            nelements = npix
  
        # Normalizations
        for i in range(norder):
            # Normalize by number of "good" points
            cross[:,i] *= np.max(num[:,i])
            pnum = (num[:,i]>0)
            cross[pnum,i] /= num[pnum,i]  # normalize by number of "good" points
            # Take sqrt to finish adding errors in quadrature
            cross_error[:,i] = np.sqrt(cross_error[:,i])
            # normalize
            cross_error[:,i] *= np.max(num[:,i])
            cross_error[pnum,i] /= num[pnum,i]

            # Divide by N for covariance, or divide by variance for correlation.
            if covariance is True:
                cross[:,i] /= nelements
                cross_error[:,i] /= nelements
            else:
                cross[:,i] /= rmsx[i]*rmsy[i]
                cross_error[:,i] /= rmsx[i]*rmsy[i]

        # Flatten to 1D if norder=1
        if norder==1:
            cross = cross.flatten()
            cross_error = cross_error.flatten()
            
    if yerr is not None: return cross, cross_error
    return cross


def specxcorr(wave=None,tempspec=None,obsspec=None,obserr=None,maxlag=200,errccf=False,prior=None):
    """This measures the radial velocity of a spectrum vs. a template using cross-correlation.

    This program measures the cross-correlation shift between
    a template spectrum (can be synthetic or observed) and
    an observed spectrum (or multiple spectra) on the same
    logarithmic wavelength scale.

    Parameters
    ----------
    wave : array
          The wavelength array.
    tempspec :
          The template spectrum: normalized and on log-lambda scale.
    obsspec : array
           The observed spectra: normalized and sampled on tempspec scale.
    obserr : array
           The observed error; normalized and sampled on tempspec scale.
    maxlag : int
           The maximum lag or shift to explore.
    prior : array, optional 
           Set a Gaussian prior on the cross-correlation.  The first
           term is the central position (in pixel shift) and the
           second term is the Gaussian sigma (in pixels).

    Returns
    -------
    outstr : numpy structured array
           The output structure of the final derived RVs and errors.
    auto : array
           The auto-correlation function of the template

    Examples
    --------
    .. code-block:: python

         out = apxcorr(wave,tempspec,spec,err)
    
    """

    # Not enough inputs
    if (wave is None) | (tempspec is None) | (obsspec is None) | (obserr is None):
        raise ValueError('Syntax - out = apxcorr(wave,tempspec,spec,err,auto=auto)')
        return

    nwave = len(wave)
    
    # Are there multiple observed spectra
    if obsspec.ndim>1:
        nspec = obsspec.shape[1]
    else:
        nspec = 1
    
    # Set up the cross-correlation parameters
    #  this only gives +/-450 km/s with 2048 pixels, maybe use larger range
    nlag = 2*np.round(np.abs(maxlag))+1
    if ((nlag % 2) == 0): nlag +=1  # make sure nlag is odd
    dlag = 1
    minlag = -int(np.ceil(nlag/2))
    lag = np.arange(nlag)*dlag+minlag+1

    # Initialize the output structure
    outstr = np.zeros(1,dtype=xcorr_dtype(nlag))
    outstr["xshift"] = np.nan
    outstr["xshifterr"] = np.nan
    outstr["vrel"] = np.nan
    outstr["vrelerr"] = np.nan
    outstr["chisq"] = np.nan

    wobs = wave.copy()
    nw = len(wobs)
    spec = obsspec.copy()
    err = obserr.copy()
    template = tempspec.copy()

    # mask bad pixels, set to NAN
    sfix = (spec < 0.01)
    nsfix = np.sum(sfix)
    if nsfix>0: spec[sfix] = np.nan
    tfix = (template < 0.01)
    ntfix = np.sum(tfix)
    if ntfix>0: template[tfix] = np.nan
    
    # set cross-corrlation window to be good range + nlag
    #lo = (0 if (gd[0]-nlag)<0 else gd[0]-nlag)
    #hi = ((nw-1) if (gd[ngd-1]+nlag)>(nw-1) else gd[ngd-1]+nlag)
    
    nindobs = np.sum(np.isfinite(spec) == True)  # only finite values, in case any NAN
    nindtemp = np.sum(np.isfinite(template) == True)  # only finite values, in case any NAN    
    if (nindobs>0) & (nindtemp>0):
        # Cross-Correlation
        #------------------
        # Calculate the CCF uncertainties using propagation of errors
        # Make median filtered error array
        #   high error values give crazy values in ccferr
        obserr1 = err.copy()
        if err.ndim==1:
            bderr = ((obserr1 > 1) | (obserr1 <= 0.0))
            nbderr = np.sum(bderr)
            ngderr = np.sum((bderr==False))
            if (nbderr > 0) & (ngderr > 1): obserr1[bderr]=np.median([obserr1[(bderr==False)]])
            obserr1 = median_filter(obserr1,51)
        if err.ndim==2:
            for i in range(obserr1.shape[1]):
                oerr1 = obserr1[:,i]
                bderr = ((oerr1 > 1) | (oerr1 <= 0.0))
                nbderr = np.sum(bderr)
                ngderr = np.sum((bderr==False))
                if (nbderr > 0) & (ngderr > 1): oerr1[bderr]=np.median([oerr1[(bderr==False)]])
                oerr1 = median_filter(oerr1,51)
                obserr1[:,i] = oerr1

        # Run the cross-correlation
        ccf, ccferr = ccorrelate(template,spec,lag,obserr1)
        
        # Apply flat-topped Gaussian prior with unit amplitude
        #  add a broader Gaussian underneath so the rest of the
        #   CCF isn't completely lost
        if prior is not None:
            ccf *= np.exp(-0.5*(((lag-prior[0])/prior[1])**4))*0.8+np.exp(-0.5*(((lag-prior[0])/150)**2))*0.2
        
    else:   # no good pixels
        ccf = np.zeros(len(lag),float)
        if (errccf is True): ccferr=ccf

    # Remove the median
    ccf -= np.median(ccf)
    
    # Best shift
    best_shiftind0 = np.argmax(ccf)
    best_xshift0 = lag[best_shiftind0]
    #temp = shift( tout, best_xshift0)
    temp = np.roll(template, best_xshift0, axis=0)

    # Find Chisq for each synthetic spectrum
    gdmask = (np.isfinite(spec)==True) & (np.isfinite(temp)==True) & (spec>0.0) & (err>0.0) & (err < 1e5)
    ngdpix = np.sum(gdmask)
    if (ngdpix==0):
        raise Exception('Bad spectrum')
    chisq = np.sqrt( np.sum( (spec[gdmask]-temp[gdmask])**2/err[gdmask]**2 )/ngdpix )
    
    outstr["chisq"] = chisq
    outstr["ccf"] = ccf
    outstr["ccferr"] = ccferr
    outstr["ccnlag"] = nlag
    outstr["cclag"] = lag    
    
    # Remove smooth background at large scales
    #cont = gaussian_filter1d(ccf,100)
    cont = dln.gsmooth(ccf,100)    # this works much better
    ccf_diff = ccf-cont

    # Get peak of CCF
    best_shiftind = np.argmax(ccf_diff)
    best_xshift = lag[best_shiftind]
    
    # Fit ccf peak with a Gaussian plus a line
    #---------------------------------------------
    # Some CCF peaks are SOOO wide that they span the whole width
    # do the first one without background subtraction
    #  The peak can be extremely weak, and then the initial height must be raised to be
    #  inside of the bounds
    lbounds0 = [1e-3, np.min(lag), 0.1, -np.inf]
    estimates0 = [np.maximum(ccf_diff[best_shiftind0],2*lbounds0[0]), best_xshift0, 4.0, 0.0]
    ubounds0 =  [np.inf, np.max(lag), np.max(lag), np.inf]
    pars0, cov0 = dln.gaussfit(lag,ccf_diff,estimates0,ccferr,bounds=(lbounds0,ubounds0))
    perror0 = np.sqrt(np.diag(cov0))

    # Fit the width
    #  keep height, center and constant constrained
    estimates1 = pars0
    estimates1[1] = best_xshift
    lbounds1 = [0.5*estimates1[0], best_xshift-4, 0.3*estimates1[2], dln.lt(np.min(ccf_diff),dln.lt(0,estimates1[3]-0.1)) ]
    ubounds1 =  [1.5*estimates1[0], best_xshift+4, 1.5*estimates1[2], dln.gt(np.max(ccf_diff)*0.5,estimates1[3]+0.1) ]
    lo1 = int(dln.gt(np.floor(best_shiftind-dln.gt(estimates1[2]*2,5)),0))
    hi1 = int(dln.lt(np.ceil(best_shiftind+dln.gt(estimates1[2]*2,5)),len(lag)))
    pars1, cov1 = dln.gaussfit(lag[lo1:hi1],ccf_diff[lo1:hi1],estimates1,ccferr[lo1:hi1],bounds=(lbounds1,ubounds1))
    yfit1 = dln.gaussian(lag[lo1:hi1],*pars1)
    perror1 = np.sqrt(np.diag(cov1))
    
    # Fefit and let constant vary more, keep width constrained
    estimates2 = pars1
    estimates2[1] = dln.limit(estimates2[1],np.min(lag),np.max(lag))    # must be in range
    estimates2[3] = np.median(ccf_diff[lo1:hi1]-yfit1) + pars1[3]
    lbounds2 = [0.5*estimates2[0], dln.limit(best_xshift-dln.gt(estimates2[2],1), np.min(lag), estimates2[1]-1),
                0.3*estimates2[2], dln.lt(np.min(ccf_diff),dln.lt(0,estimates2[3]-0.1)) ]
    ubounds2 = [1.5*estimates2[0], dln.limit(best_xshift+dln.gt(estimates2[2],1), estimates2[1]+1, np.max(lag)),
                1.5*estimates2[2], dln.gt(np.max(ccf_diff)*0.5,estimates2[3]+0.1) ]
    lo2 = int(dln.gt(np.floor( best_shiftind-dln.gt(estimates2[2]*2,5)),0))
    hi2 = int(dln.lt(np.ceil( best_shiftind+dln.gt(estimates2[2]*2,5)),len(lag)))
    pars2, cov2 = dln.gaussfit(lag[lo2:hi2],ccf_diff[lo2:hi2],estimates2,ccferr[lo2:hi2],bounds=(lbounds2,ubounds2))
    yfit2 = dln.gaussian(lag[lo2:hi2],*pars2)    
    perror2 = np.sqrt(np.diag(cov2))
    
    # Refit with even narrower range
    estimates3 = pars2
    estimates3[1] = dln.limit(estimates3[1],np.min(lag),np.max(lag))    # must be in range
    estimates3[3] = np.median(ccf_diff[lo1:hi1]-yfit1) + pars1[3]
    lbounds3 = [0.5*estimates3[0], dln.limit(best_xshift-dln.gt(estimates3[2],1), np.min(lag), estimates3[1]-1),
                0.3*estimates3[2], dln.lt(np.min(ccf_diff),dln.lt(0,estimates3[3]-0.1)) ]
    ubounds3 = [1.5*estimates3[0], dln.limit(best_xshift+dln.gt(estimates3[2],1), estimates3[1]+1, np.max(lag)),
                1.5*estimates3[2], dln.gt(np.max(ccf_diff)*0.5,estimates3[3]+0.1) ]    
    lo3 = int(dln.gt(np.floor(best_shiftind-dln.gt(estimates3[2]*2,5)),0))
    hi3 = int(dln.lt(np.ceil(best_shiftind+dln.gt(estimates3[2]*2,5)),len(lag)))
    pars3, cov3 = dln.gaussfit(lag[lo3:hi3],ccf_diff[lo3:hi3],estimates3,ccferr[lo3:hi3],bounds=(lbounds3,ubounds3))
    yfit3 = dln.gaussian(lag[lo3:hi3],*pars3)    
    perror3 = np.sqrt(np.diag(cov3))

    # This seems to fix high shift/sigma errors
    if (perror3[0]>10) | (perror3[1]>10):
        dlbounds3 = [0.5*estimates3[0], -10+pars3[1], 0.01, dln.lt(np.min(ccf_diff),dln.lt(0,estimates3[3]-0.1)) ]
        dubounds3 = [1.5*estimates3[0], 10+pars3[1], 2*pars3[2], dln.gt(np.max(ccf_diff)*0.5,estimates3[3]+0.1) ]
        dpars3, dcov3 = dln.gaussfit(lag[lo3:hi3],ccf_diff[lo3:hi3],pars3,ccferr[lo3:hi3],bounds=(dlbounds3,dubounds3))
        dyfit3 = dln.gaussian(lag[lo3:hi3],*pars3)    
        perror3 = np.sqrt(np.diag(dcov3))
        
    # Final parameters
    pars = pars3
    perror = perror3
    xshift = pars[1]
    xshifterr = perror[1]
    ccpfwhm_pix = pars[2]*2.35482  # ccp fwhm in pixels
    # v = (10^(delta log(wave))-1)*c
    dwlog = np.median(dln.slope(np.log10(wave)))
    ccpfwhm = ( 10**(ccpfwhm_pix*dwlog)-1 )*cspeed  # in km/s

    # Convert pixel shift to velocity
    #---------------------------------
    # delta log(wave) = log(v/c+1)
    # v = (10^(delta log(wave))-1)*c
    dwlog = np.median(dln.slope(np.log10(wave)))
    vrel = ( 10**(xshift*dwlog)-1 )*cspeed
    # Vrel uncertainty
    dvreldshift = np.log(10.0)*(10**(xshift*dwlog))*dwlog*cspeed  # derivative wrt shift
    vrelerr = dvreldshift * xshifterr
    
    # Make CCF structure and add to STR
    #------------------------------------
    outstr["xshift0"] = best_xshift
    outstr["ccp0"] = np.max(ccf)
    outstr["xshift"] = xshift
    outstr["xshifterr"] = xshifterr
    #outstr[i].xshift_interp = xshift_interp
    outstr["ccpeak"] = pars[0] 
    outstr["ccpfwhm"] = ccpfwhm  # in km/s
    outstr["ccp_pars"] = pars
    outstr["ccp_perror"] = perror
    #outstr[i].ccp_polycoef = polycoef
    outstr["vrel"] = vrel
    outstr["vrelerr"] = vrelerr
    outstr["w0"] = np.min(wave)
    outstr["dw"] = dwlog
    
    return outstr


def normspec(spec=None,ncorder=6,fixbadpix=True,noerrcorr=False,
             binsize=0.05,perclevel=95.0,growsky=False,nsky=5):
    """
    This program normalizes a spectrum.

    Parameters
    ----------
    spec : Spec1D object
           A spectrum object.  This at least needs
                to have a FLUX and WAVE attribute.
    ncorder : int, default=6
            The continuum polynomial order.  The default is 6.
    noerrcorr : bool, default=False
            Do not use a correction for the effects of the errors
            on the continuum measurement.  The default is to make
            this correction if errors are included.
    fixbadpix : bool, default=True
            Set bad pixels to the continuum
    binsize : float, default=0.05
            The binsize to use (in units of 900A) for determining
            the Nth percentile spectrum to fit with a polynomial.

    perclevel : float, default=95
            The Nth percentile to use to determine the continuum.

    Returns
    -------
    nspec : array
         The continuum normalized spectrum.
    cont : array
         The continuum array.
    masked : array
         A boolean array specifying if a pixel was masked (True) or not (False).

    Examples
    --------
    .. code-block:: python

         nspec,cont,masked = normspec(spec)

    """

    # Not enough inputs
    if spec is None:
        raise ValueError("""spec2 = normspec(spec,fixbadpix=fixbadpix,ncorder=ncorder,noerrcorr=noerrcorr,
                                             binsize=binsize,perclevel=perclevel)""")
    musthave = ['flux','err','mask','wave']
    for a in musthave:
        if hasattr(spec,a) is False:
            raise ValueError("spec object must have "+a)

    # Can only do 1D or 2D arrays
    if spec.flux.ndim>2:
        raise Exception("Flux can only be 1D or 2D arrays")
        
    # Do special processing if the input is 2D
    #  Loop over the shorter axis
    if spec.flux.ndim==2:
        nx, ny = spec.flux.shape
        nspec = np.zeros(spec.flux.shape)
        cont = np.zeros(spec.flux.shape)
        masked = np.zeros(spec.flux.shape,bool)
        if nx<ny:
            for i in range(nx):
                flux = spec.flux[i,:]
                err = spec.err[i,:]
                mask = spec.mask[i,:]
                wave = spec.wave[i,:]
                spec1 = Spec1D(flux)
                spec1.err = err
                spec1.mask = mask
                spec1.wave = wave
                nspec1, cont1, masked1 = normspec(spec1,fixbadpix=fixbadpix,ncorder=ncorder,noerrcorr=noerrcorr,
                                                  binsize=binsize,perclevel=perclevel)
                nspec[i,:] = nspec1
                cont[i,:] = cont1
                masked[i,:] = masked1                
        else:
            for i in range(ny):
                flux = spec.flux[:,i]
                err = spec.err[:,i]
                mask = spec.mask[:,i]
                wave = spec.wave[:,i]
                spec1 = Spec1D(flux)
                spec1.err = err
                spec1.mask = mask
                spec1.wave = wave
                nspec1, cont1, masked1 = normspec(spec1,fixbadpix=fixbadpix,ncorder=ncorder,noerrcorr=noerrcorr,
                                                  binsize=binsize,perclevel=perclevel)
                nspec[:,i] = nspec1
                cont[:,i] = cont1
                masked[:,i] = masked1                
        return (nspec,cont,masked)
                
        
    # Continuum Normalize
    #----------------------
    w = spec.wave.copy()
    x = (w-np.median(w))/(np.max(w*0.5)-np.min(w*0.5))  # -1 to +1
    y = spec.flux.copy()
    yerr = None
    if hasattr(spec,'err') is True:
        if spec.err is not None:
            yerr = spec.err.copy()
            
    # Get good pixels, and set bad pixels to NAN
    #--------------------------------------------
    gdmask = (y>0)        # need positive fluxes
    ytemp = y.copy()

    # Exclude pixels with mask=bad
    if hasattr(spec,'mask') is True:
        if spec.mask is not None:
            mask = spec.mask.copy()
            gdmask = (mask == 0)
    gdpix = (gdmask == 1)
    ngdpix = np.sum(gdpix)
    bdpix = (gdmask != 1)
    nbdpix = np.sum(bdpix)
    if nbdpix>0: ytemp[bdpix]=np.nan   # set bad pixels to NAN for now

    # First attempt at continuum
    #----------------------------
    # Bin the data points
    xr = [np.nanmin(x),np.nanmax(x)]
    bins = np.ceil((xr[1]-xr[0])/binsize)+1
    ybin, bin_edges, binnumber = bindata.binned_statistic(x,ytemp,statistic='percentile',
                                                          percentile=perclevel,bins=bins,range=None)
    xbin = bin_edges[0:-1]+0.5*binsize
    gdbin = np.isfinite(ybin)
    ngdbin = np.sum(gdbin)
    if ngdbin<(ncorder+1):
        raise Exception("Not enough good flux points to fit the continuum")
    # Fit with robust polynomial
    coef1 = dln.poly_fit(xbin[gdbin],ybin[gdbin],ncorder,robust=True)
    cont1 = dln.poly(x,coef1)

    # Subtract smoothed error from it to remove the effects
    #  of noise on the continuum measurement
    if (yerr is not None) & (noerrcorr is False):
        smyerr = dln.medfilt(yerr,151)                            # first median filter
        smyerr = dln.gsmooth(smyerr,100)                          # Gaussian smoothing
        coef_err = dln.poly_fit(x,smyerr,ncorder,robust=True)     # fit with robust poly
        #poly_err = dln.poly(x,coef_err)
        #cont1 -= 2*dln.poly_err   # is this right????
        med_yerr = np.median(smyerr)                          # median error
        # The continuum of a very faint spectrum must stay positive
        cont1 = np.maximum(cont1-2*med_yerr,0.3*np.abs(cont1))

    # Second iteration
    #-----------------
    #  This helps remove some residual structure
    ytemp2 = ytemp/cont1
    ybin2, bin_edges2, binnumber2 = bindata.binned_statistic(x,ytemp2,statistic='percentile',
                                                             percentile=perclevel,bins=bins,range=None)
    xbin2 = bin_edges2[0:-1]+0.5*binsize
    gdbin2 = np.isfinite(ybin2)
    ngdbin2 = np.sum(gdbin2)
    if ngdbin2<(ncorder+1):
        raise Exception("Not enough good flux points to fit the continuum")
    # Fit with robust polynomial
    coef2 = dln.poly_fit(xbin2[gdbin2],ybin2[gdbin2],ncorder,robust=True)
    cont2 = dln.poly(x,coef2)

    # Subtract smoothed error again
    if (yerr is not None) & (noerrcorr is False):    
      cont2 = np.maximum(cont2-med_yerr/cont1,0.3*np.abs(cont2))

    # Final continuum
    cont = cont1*cont2  # final continuum

    # "Fix" bad pixels
    if (nbdpix>0) & fixbadpix is True:
        y[bdpix] = cont[bdpix]

    # Create continuum normalized spectrum
    nspec = spec.flux.copy()/cont

    # Add "masked" array
    masked = np.zeros(spec.flux.shape,bool)
    if (fixbadpix is True) & (nbdpix>0):
        masked[bdpix] = True
    
    return (nspec,cont,masked)


def spec_resid(pars,wave,flux,err,models,spec):
    """
    This helper function calculates the residuals between an observed spectrum and a Cannon model spectrum.
    
    Parameters
    ----------
    pars : array
      Input parameters [teff, logg, feh, rv].
    wave : array
      Wavelength array for observed spectrum.
    flux : array
       Observed flux array.
    err : array
        Uncertainties in the observed flux.
    models : list of Cannon models
        List of Cannon models to use
    spec : Spec1D
        The observed spectrum.  Needed to run cannon.model_spectrum().

    Returns
    -------
    resid : array
         Array of residuals between the observed flux array and the Cannon model spectrum.

    Example
    -------
    .. code-block:: python

         resid = spec_resid(pars,wave,flux,err,models,spec)

    """
    #m = cannon.model_spectrum(models,spec,teff=pars[0],logg=pars[1],feh=pars[2],rv=pars[3])
    m = models(teff=pars[0],logg=pars[1],feh=pars[2],rv=pars[3])
    if m is None:
        return np.repeat(1e30,len(flux))
    resid = (flux-m.flux.flatten())/err
    return resid


def velocity_range(maxvel):
    """
    Lowest and highest velocity of a fit.

    Parameters
    ----------
    maxvel : float or list
         The largest absolute velocity, or [lowest, highest] (km/s).

    Returns
    -------
    vlo : float
         Lowest velocity (km/s).
    vhi : float
         Highest velocity (km/s).

    Raises
    ------
    ValueError
         If the range is empty or goes beyond +/-1000 km/s, which the models do not support.

    Example
    -------

    .. code-block:: python

         vlo, vhi = velocity_range([-300,100])

    """
    values = np.atleast_1d(np.asarray(maxvel,float))
    if values.size==1:
        values = np.array([-values[0],values[0]])
    if values.size!=2 or not (-1000 <= values[0] < values[1] <= 1000):
        raise ValueError('maxvel must be a velocity or [lowest, highest], within +/-1000 km/s: '+str(maxvel))
    return float(values[0]),float(values[1])


def ccf_width(vel,ccf):
    """
    Position, height and full width at half maximum of the highest peak.

    The half maximum is measured from the median of the cross-correlation function, so the
    width is too small if the peak fills a large part of the velocity range.

    Parameters
    ----------
    vel : numpy array
         Velocities (km/s).
    ccf : numpy array
         Cross-correlation function.

    Returns
    -------
    vpeak : float
         Velocity of the peak (km/s).
    peak : float
         Height of the peak.
    fwhm : float
         Full width at half maximum (km/s).  NaN if the peak is at the edge of the range.

    Example
    -------

    .. code-block:: python

         vpeak, peak, fwhm = ccf_width(vel,ccf)

    """
    k = np.argmax(ccf)
    vpeak = np.interp(k+_parabola_offset(ccf,k),np.arange(len(ccf)),vel)
    half = 0.5*(ccf[k]+np.median(ccf))
    left, = np.where(ccf[:k]<half)
    right, = np.where(ccf[k:]<half)
    if len(left)==0 or len(right)==0:
        return vpeak,ccf[k],np.nan
    lo,hi = left[-1],k+right[0]
    # Linear interpolation between the pixels around the half maximum
    vlo = np.interp(half,ccf[lo:lo+2],vel[lo:lo+2])
    vhi = np.interp(-half,-ccf[hi-1:hi+1],vel[hi-1:hi+1])
    return vpeak,ccf[k],vhi-vlo


def final_ccf(spec,model,rv=0.0,halfwidth=1000.0):
    """
    Cross-correlation of a spectrum with its best-fitting model.

    It shows features that the fit does not describe.  A second star gives a second peak or
    a wide one, and rotation makes the peak wider than the one of the model with itself.

    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum, normalized and masked, e.g. the third output of fit().
    model : Spec1D object
         The best-fitting model at the velocity of the star, e.g. the second output of fit().
    rv : float, optional
         Velocity of the model (km/s).  Default is 0, which gives velocities relative to it.
    halfwidth : float, optional
         Largest velocity difference from the model (km/s).  Default is 1000 km/s.

    Returns
    -------
    out : numpy structured array
         One element, with the columns
           - vel, ccf, ccferr : velocities (km/s), cross-correlation function and uncertainties
           - autoccf : the model cross-correlated with itself, with the same mask
           - xcorr_vrel : velocity of the highest peak (km/s)
           - ccpeak : height of the peak
           - ccpfwhm, autofwhm : full widths at half maximum of ccf and autoccf (km/s)

    Notes
    -----
    All good pixels have the same weight, so for faint spectra xcorr_vrel is less reliable
    than the fitted velocity.

    Example
    -------

    .. code-block:: python

         out, model, specm = fit(spec)
         ccf = final_ccf(specm,model,rv=out['vrel'][0])
         plt.plot(ccf['vel'][0],ccf['ccf'][0])

    """
    # Put both on the same logarithmic wavelength scale
    wavelog = utils.make_logwave_scale(spec.wave,vel=0.0)
    nw = wavelog.shape[0]
    obs,template = spec.interp(wavelog),model.interp(wavelog)
    dwlog = np.median(dln.slope(np.log10(wavelog)))
    maxlag = int(np.ceil(np.log10(1+halfwidth/cspeed)/dwlog))
    maxlag = np.minimum(np.maximum(maxlag,10),nw-3)
    lag = np.arange(-maxlag,maxlag+1)
    out = np.zeros(1,dtype=[(n,float,len(lag)) for n in ['vel','ccf','ccferr','autoccf']]+
                   [(n,float) for n in CCF_COLUMNS])
    for n in out.dtype.names[1:]: out[n] = np.nan
    # Relativistic terms are negligible, but shifts multiply the wavelengths
    out['vel'] = rv+(10**(lag*dwlog)-1)*(cspeed+rv)
    flux,err,tflux = [np.array(a.reshape(nw,-1),float) for a in (obs.flux,obs.err,template.flux)]
    good = np.isfinite(flux) & np.isfinite(err) & (err>0) & (err<1e10) & np.isfinite(tflux) & (tflux>0)
    if obs.mask is not None: good &= ~obs.mask.reshape(nw,-1)
    # Leave out orders with (almost) no good pixels
    keep = np.sum(good,axis=0)>10
    if not np.any(keep):
        return out
    flux,err,tflux,good = [a[:,keep] for a in (flux,err,tflux,good)]
    # Bad pixels are NaN.  They also need normal uncertainties
    err[~good] = np.median(err[good])
    tflux[~(np.isfinite(tflux) & (tflux>0))] = np.nan
    ccf,ccferr = ccorrelate(tflux,np.where(good,flux,np.nan),lag,err)
    auto,_ = ccorrelate(tflux,np.where(good,tflux,np.nan),lag,err)
    out['ccf'],out['ccferr'],out['autoccf'] = ccf,ccferr,auto
    if np.all(np.isfinite(ccf)):
        out['xcorr_vrel'],out['ccpeak'],out['ccpfwhm'] = ccf_width(out['vel'][0],ccf)
    if np.all(np.isfinite(auto)):
        out['autofwhm'] = ccf_width(out['vel'][0],auto)[2]
    return out

# Results of final_ccf() that are added to the output of the fits
CCF_COLUMNS = ['xcorr_vrel','ccpeak','ccpfwhm','autofwhm']


def prepare_visit(spec,mingood=0.05):
    """
    Normalize and mask one spectrum of a joint fit, and get its barycentric correction.

    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum.  It is not modified.
    mingood : float, optional
         Lowest usable fraction of good pixels.  Default is 0.05.

    Returns
    -------
    sp : Spec1D object
         The normalized and masked spectrum.
    bc : float
         Barycentric correction (km/s).

    Raises
    ------
    ValueError
         If the spectrum has too few good pixels.

    Example
    -------

    .. code-block:: python

         sp, bc = prepare_visit(spec)

    """
    sp = utils.specprep(spec.copy())   # mask and normalize
    # Mask outliers
    sp = utils.maskoutliers(sp)
    good = np.isfinite(sp.flux) & np.isfinite(sp.err) & (sp.err>0) & (sp.err<1e10)
    if sp.mask is not None: good &= ~sp.mask
    if np.mean(good)<mingood:
        raise ValueError('Only %d good pixels' % np.sum(good))
    bc = spec.barycorr() if spec.bc is None else spec.bc
    return sp,bc


def restore_visits(info,good,final,bmodel,specmlist,speclist):
    """
    Put the spectra that a joint fit could not use back into its output.

    Parameters
    ----------
    info : numpy structured array
         Catalog of all spectra, with NaN for those that were not used.
    good : list of int
         Indices of the spectra that were used.
    final : numpy structured array
         Results of the used spectra, with the same columns as `info`.
    bmodel : list of Spec1D objects
         Models of the used spectra.
    specmlist : list of Spec1D objects
         Masked spectra that were used.
    speclist : list of Spec1D objects
         All of the original spectra.

    Returns
    -------
    final : numpy structured array
         Results with one row per input spectrum.  Unused ones only have the filename and S/N.
    bmodel : list
         Models, or None for unused spectra.
    specmlist : list of Spec1D objects
         Masked spectra, or a copy of the original for unused ones.
    """
    allfinal = info.copy()
    allfinal[good] = final
    models,spectra = dict(zip(good,bmodel)),dict(zip(good,specmlist))
    return (allfinal,[models.get(i) for i in range(len(speclist))],
            [spectra[i] if i in spectra else speclist[i].copy() for i in range(len(speclist))])


def fine_rv_grid(chisqfunc,v0,halfwidth=10.0,ngrid=41):
    """
    Refine an RV by evaluating chi-squared on a velocity grid around v0 and
    fitting a parabola to the minimum.

    Parameters
    ----------
    chisqfunc : function
       Function of velocity (km/s) that returns the total (not reduced) chi-squared.
    v0 : float
       Central velocity of the grid (km/s).
    halfwidth : float, optional
       Half-width of the velocity grid (km/s).  Default is 10.
    ngrid : int, optional
       Number of grid points.  Default is 41.

    Returns
    -------
    vbest : float
       Velocity at the chi-squared minimum.
    verr : float
       Uncertainty from the curvature of chi-squared (delta chi^2 = 1).  NaN if
       the curvature is not positive.
    chisqbest : float
       Chi-squared value at the minimum.
    vel : numpy array
       Velocity grid.
    chisq : numpy array
       Chi-squared values on the grid.

    """
    vel = np.linspace(v0-halfwidth,v0+halfwidth,ngrid)
    chisq = np.array([chisqfunc(v) for v in vel],float)
    if np.sum(np.isfinite(chisq))<3:
        return v0,np.nan,np.nan,vel,chisq
    ibest = np.nanargmin(chisq)
    # Minimum at the edge, recenter the grid (up to 3 times)
    niter = 0
    while (ibest==0 or ibest==ngrid-1) and niter<3:
        vel = np.linspace(vel[ibest]-halfwidth,vel[ibest]+halfwidth,ngrid)
        chisq = np.array([chisqfunc(v) for v in vel],float)
        ibest = np.nanargmin(chisq)
        niter += 1
    if ibest==0 or ibest==ngrid-1:
        return vel[ibest],np.nan,chisq[ibest],vel,chisq
    # Fit a parabola to the points around the minimum
    lo = max(ibest-3,0)
    hi = min(ibest+4,ngrid)
    vv = vel[lo:hi]-vel[ibest]
    cc = chisq[lo:hi]
    gd = np.isfinite(cc)
    coef = np.polyfit(vv[gd],cc[gd],2)
    if coef[0]<=0:
        return vel[ibest],np.nan,chisq[ibest],vel,chisq
    dv = np.clip(-coef[1]/(2*coef[0]),vv[0],vv[-1])
    vbest = vel[ibest]+dv
    chisqbest = np.polyval(coef,dv)
    verr = 1/np.sqrt(coef[0])  # delta chisq = 1
    return vbest,verr,chisqbest,vel,chisq


def printpars(pars,parerr=None,names=None,units=None):
    """
    Print out the parameters/labels with optionally uncertainties and units.
    One parameter per line of output.

    Parameters
    ----------
    pars : list or numpy array
       List or array of parameter values to print out.  The default is
         TEFF, LOGG, FE_H and VREL.
    parerr : list or numpy array, optional
       List or array of parameter uncertainties to print out. No uncertainties
         are printed by default.
    names : list, optional
       List of parameter names.  The default is ['Teff','logg','[Fe/H]','Vrel'] if
        4 parameters are input or ['Teff','logg','[Fe/H]','[alpha/Fe]','Vrel'] if
        5 parameteres are input.
    units : list, optional
       List of parameter units.

    Returns
    -------
    Parameter values are printed to the screen, one parameter per line.

    Example
    -------
    .. code-block:: python

         printpars(pars,parerr,names,names)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging

    npars = len(pars)
    if names is None:
        if npars==3:
            names = ['Teff','logg','[Fe/H]']
            units = ['K','','']
        if npars==4:
            names = ['Teff','logg','[Fe/H]','Vrel']
            units = ['K','','','km/s']
        if npars==5:
            names = ['Teff','logg','[Fe/H]','[alpha/Fe]','Vrel']
            units = ['K','','','','km/s']
    if units is None:
        units = [' ' for l in pars]
            
    for i in range(npars):
        if parerr is None:
            err = None
        else:
            err = parerr[i]
        if err is not None:
            err = np.ravel(err)[0]    # can be an array with one element
            print('%-6s =  %8.2f +/- %6.3f %-5s' % (names[i],pars[i],err,units[i]))
        else:
            print('%-6s =  %8.2f %-5s' % (names[i],pars[i],units[i]))


######################### PAYNE PROGRAMS ###########################


def emcee_lnlike_payne(theta, x, y, yerr, sp):
    """
    This helper function calculates the log likelihood for fit_mcmc_payne().
    
    Parameters
    ----------
    theta : array
      Input parameters [teff, logg, feh, rv].
    x : array
      Array of x-values for y.  Not really used.
    y : array
       Observed flux array.
    yerr : array
        Uncertainties in the observed flux.
    sp : PayneSpecFitter
       Special class for fitting Payne models to data.

    Returns
    -------
    lnlike : float
         The log likelihood value.

    """
    mflux = sp.model(x,*theta)
    inv_sigma2 = 1.0/yerr**2
    return -0.5*(np.sum((y-mflux)**2*inv_sigma2))


def emcee_lnprior_payne(theta, sp):
    """
    This helper function calculates the log prior for fit_mcmc_payne().
    It's a flat/uniform prior across the stellar parameter space covered by the
    Payne model.
    
    Parameters
    ----------
    theta : array
      Input parameters [teff, logg, feh, rv, etc.].
    sp : PayneSpecFitter
       Special class for fitting Payne models to data.

    Returns
    -------
    lnprior : float
         The log prior value.

    """
    lbounds,ubounds = sp.bounds
    nfitparams = len(sp.fitparams)
    
    inside = True
    for i in range(nfitparams):
        inside &= (theta[i]>=lbounds[i]) & (theta[i]<=ubounds[i])
    if inside:
        return 0.0
    return -np.inf

def emcee_lnprob_payne(theta, x, y, yerr, sp):
    """
    This helper function calculates the log probability for fit_mcmc_payne().
    
    Parameters
    ----------
    theta : array
      Input parameters [teff, logg, feh, rv, etc.].
    x : array
      Array of x-values for y.  Not really used.
    y : array
       Observed flux array.
    yerr : array
        Uncertainties in the observed flux.
    sp : PayneSpecFitter
       Special class for fitting Payne models to data.

    Returns
    -------
    lnprob : float
         The log probability value, which is the sum of the log prior and the
         log likelihood.

    """
    lp = emcee_lnprior_payne(theta,sp)
    if not np.isfinite(lp):
        return -np.inf
    return lp + emcee_lnlike_payne(theta, x, y, yerr, sp)


def default_xcorr_samples_payne():
    """
    Default Teff/logg/[Fe/H]/[alpha/Fe] grid for the Payne cross-correlation.

    Returns
    -------
    samples : numpy structured array
         Table with teff, logg, feh and alphafe columns.

    Notes
    -----
    A type of star that is missing here can be mistaken for a very different one.  For
    example, metal-poor warm stars look like hot stars if the lowest [Fe/H] is -1.5.
    """
    stars = [(3500.0,4.8),(4000.0,4.8),(5000.0,4.6),(6000.0,4.4),(7500.0,4.0),(10000.0,4.0),(13000.0,4.0),
             (18000.0,4.0),(25000.0,4.0),(40000.0,4.0),(4300.0,1.0),(4700.0,2.0),(5200.0,3.0)]
    metals = [(-2.25,0.3),(-1.5,0.3),(-0.5,0.0),(0.0,0.0)]
    samples = [(teff,logg,feh,alphafe) for feh,alphafe in metals for teff,logg in stars]
    return np.array(samples,dtype=[('teff',float),('logg',float),('feh',float),('alphafe',float)])


def fit_xcorrgrid_payne(spec,model=None,samples=None,verbose=False,maxvel=1000.0,returngrid=False):
    """
    Fit spectrum using cross-correlation with models sampled in the parameter space.
    
    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum to match.
    model : Payne model, optional
         Payne model to use.  The default is to load all of the Payne
         models in the data/ directory and use those.
    samples : numpy structured array, optional
         Catalog of teff/logg/feh/alphafe parameters to use when sampling the parameter space.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    maxvel : float, optional
         The maximum velocity to probe in the cross-correlation.  The default is 1000 km/s.
    returngrid : bool, optional
         Also return the results of all samples.  This is False by default.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    bmodel : Spec1D object
         The best-fitting Payne model spectrum (as Spec1D object).
    grid : numpy structured array
         The same columns as `out` for every sample.  Only if returngrid=True.

    Example
    -------

    .. code-block:: python

         out, bmodel = fit_xcorrgrid_payne(spec)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    # Check that the samples input has the right columns
    if samples is not None:
        for n in ['teff','logg','feh','alphafe']:
            try:
                dum = samples[n]
            except:
                raise ValueError(n+' not found in input SAMPLES')
    
    # Step 1: Prepare the spectrum
    #-----------------------------
    # normalize and mask spectrum
    if spec.normalized is False:
        spec = utils.specprep(spec)

    # Step 2: Load and prepare the Cannon models
    #-------------------------------------------
    if model is None:
        model = payne.load_models()
    # Prepare if necessary
    if model.prepared is False: model.prepare(spec)
        
    # Step 3: put on logarithmic wavelength grid
    #-------------------------------------------
    wavelog = utils.make_logwave_scale(spec.wave,vel=0.0)  # get new wavelength solution
    obs = spec.interp(wavelog)
    # The LSF information will not be correct if using Gauss-Hermite, it uses a Gaussian approximation
    # it's okay because the "model" is prepared for the original spectra (above)
    
    # Step 4: get initial RV using cross-correlation with rough sampling of Teff/logg parameter space
    #------------------------------------------------------------------------------------------------
    dwlog = np.median(dln.slope(np.log10(wavelog)))
    # vrel = ( 10**(xshift*dwlog)-1 )*cspeed
    maxlag = int(np.ceil(np.log10(1+maxvel/cspeed)/dwlog))
    maxlag = np.maximum(maxlag,10)
    if samples is None:
        samples = default_xcorr_samples_payne()
    outdtype = np.dtype([('xshift',np.float32),('vrel',np.float32),('vrelerr',np.float32),('ccpeak',np.float32),('ccpfwhm',np.float32),
                         ('chisq',np.float32),('teff',np.float32),('logg',np.float32),('feh',np.float32),('alphafe',np.float32)])
    outstr = np.zeros(len(samples),dtype=outdtype)
    if verbose is True: print('  TEFF    LOGG   FEH   ALPHAFE    VREL  CCPEAK  CHISQ')
    for i in range(len(samples)):
        inpdict = {'teff':samples['teff'][i],'logg':samples['logg'][i],'fe_h':samples['feh'][i],
                   'alpha_h':samples['alphafe'][i]+samples['feh'][i],'rv':0.0}
        labels = model.mklabels(inpdict)
        m = model(labels,wave=wavelog)
        outstr1 = specxcorr(m.wave,m.flux,obs.flux,obs.err,maxlag)
        #if outstr1['chisq'] > 1000:
        #    import pdb; pdb.set_trace()
        if verbose is True:
            print('%7.0f  %5.2f  %5.2f  %5.2f  %8.2f  %5.2f  %5.2f' % (samples['teff'][i],samples['logg'][i],samples['feh'][i],
                                                                       samples['alphafe'][i],outstr1['vrel'][0],outstr1['ccpeak'][0],
                                                                       outstr1['chisq'][0]))
        for n in ['xshift','vrel','vrelerr','ccpeak','ccpfwhm','chisq']: outstr[n][i] = outstr1[n][0]
        outstr['teff'][i] = samples['teff'][i]
        outstr['logg'][i] = samples['logg'][i]
        outstr['feh'][i] = samples['feh'][i]
        outstr['alphafe'][i] = samples['alphafe'][i]
        #import pdb; pdb.set_trace()
    # Get best fit
    bestind = np.argmin(outstr['chisq'])    
    beststr = outstr[bestind]
    bestlabels = model.mklabels({'teff':beststr['teff'],'logg':beststr['logg'],'fe_h':beststr['feh'],
                                 'alpha_h':beststr['alphafe']+beststr['feh'],'rv':beststr['vrel']})
    bestmodel = model(bestlabels)
    
    if verbose is True:
        print('Initial RV fit:')
        printpars([beststr['teff'],beststr['logg'],beststr['feh'],beststr['alphafe'],beststr['vrel']],
                  [None,None,None,None,beststr['vrelerr']])
        print('chisq = %5.2f' % np.ravel(beststr['chisq'])[0])
        
    if returngrid:
        return beststr, bestmodel, outstr
    return beststr, bestmodel


def select_starts(grid,nstarts=4,maxratio=1.2,metalpoor=False):
    """
    Pick starting points for the least-squares fits from the cross-correlation grid.

    Parameters
    ----------
    grid : numpy structured array
         Results of all samples from fit_xcorrgrid_payne() or fit_xcorrgrid_cannon() with
         returngrid=True.
    nstarts : int, optional
         Largest number of starting points.  Default is 4.
    maxratio : float, optional
         Only use samples with a `chisq` up to this times the lowest one.  Default is 1.2.
    metalpoor : bool, optional
         Add the best cool (Teff < 6500 K), metal-poor ([Fe/H] <= -1.5) sample if none was
         selected, even if there are `nstarts` others.  Default is False.

    Returns
    -------
    starts : list of dict
         Starting values of TEFF, LOGG, FE_H and RV, best sample first.  ALPHA_H is
         included if the grid has an `alphafe` column.

    Notes
    -----
    Samples close in temperature normally end in the same solution, so each new starting
    point has to differ by more than 20% in Teff from the better ones.
    """
    def mkstart(row):
        """Convert a row of the grid to a dictionary of starting values."""
        start = {'TEFF':float(row['teff']),'LOGG':float(row['logg']),'FE_H':float(row['feh']),
                 'RV':float(row['vrel'])}
        if 'alphafe' in grid.dtype.names:
            start['ALPHA_H'] = float(row['alphafe']+row['feh'])
        return start

    grid = grid[np.argsort(grid['chisq'],kind='stable')]
    best = grid['chisq'][0]
    starts = []
    for row in grid:
        if len(starts)==nstarts or (len(starts)>0 and row['chisq'] > maxratio*best):
            break
        if any(abs(np.log(row['teff']/s['TEFF'])) < 0.2 for s in starts):
            continue
        starts.append(mkstart(row))
    # Weak-lined stars can match several hot samples better than the metal-poor ones
    if metalpoor and not any(s['TEFF'] < 6500 and s['FE_H'] <= -1.5 for s in starts):
        poor = grid[(grid['teff'] < 6500) & (grid['feh'] <= -1.5) & (grid['chisq'] <= maxratio*best)]
        if len(poor)>0:
            starts.append(mkstart(poor[0]))
    return starts


def make_payne_initlabels(labels):
    """
    Make initial guesses for Payne labels.

    Parameters
    ----------
    labels : list
        Label names.

    Returns
    -------
    initpars : numpy array
        Initial value for each label.  See payne.mkinitlabels().
    """
    return payne.mkinitlabels(labels)


def make_payne_bounds(labels,initpars=None,limits=None):
    """
    Make upper and lower bounds for Payne labels.

    Parameters
    ----------
    labels : list
        Label names.
    initpars : numpy array, optional
        Initial values.  Default is to use make_payne_initlabels().
    limits : dict, optional
        Lower and upper limit of each label, see DopplerPayneModel.limits.

    Returns
    -------
    bounds : tuple
        Arrays of lower and upper bounds.  See payne.mkbounds().
    """
    return payne.mkbounds(labels,initpars=initpars,limits=limits)


def move_inside_bounds(pars,bounds):
    """
    Move starting values that are outside or on the bounds to just inside.

    Least squares fails for a start outside, and hardly moves for one on the bounds.

    Parameters
    ----------
    pars : numpy array
        Starting values.
    bounds : tuple
        Arrays of lower and upper bounds.

    Returns
    -------
    newpars : numpy array
        The values, at least 0.1% of the allowed range away from the bounds.
    """
    lower,upper = np.asarray(bounds[0]),np.asarray(bounds[1])
    margin = 0.001*(upper-lower)
    return np.clip(pars,lower+margin,upper-margin)


def fit_lsq_payne(spec,model=None,initpar=None,fitparams=None,fixparams={},verbose=False,tol=1e-8,
                  maxvel=1000.0,contorder=None):
    """
    Least Squares fitting with forward modeling of the spectrum.
    
    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum to match.
    model : Payne model, optional
         Payne model to use.  The default is to load all of the Payne
         models in the data/ directory and use those.
    initpar : dictionary or array, optional
         Initial estimates for parameters.  If it is an array, then it is
         assumbed that these are for the FITPARAMS parameters.  If it is a
         dictionary, then the parameters are clear and they do not need to
         cover all FITPARAMS parameters.  Abundances of elements that are not
         in it start at ALPHA_H (alpha elements) or FE_H.  Optional.
    fitparams : list of labels, optional
         List of Payne parameter/label names to fit. Optional.
         The default values are ['TEFF','LOGG','FE_H','ALPHA_H','RV'].
    fixparams : dict, optional
         Dictionary of parameters to hold fixed.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    tol : float, optional
         The fit stops when the relative change of chi-squared or of the parameters is
         smaller than this.  Default is 1e-8.
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.
    contorder : int, optional
         Multiply the model by a polynomial continuum of this order that is solved for each
           model.  See PolyContinuum.  By default the spectrum has to be normalized already.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    bmodel : Spec1D object
         The best-fitting Payne model spectrum (as Spec1D object).

    Example
    -------

    .. code-block:: python

         out, bmodel = fit_lsq_payne(spec,model)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging    
    
    # Prepare the spectrum
    #-----------------------------
    # normalize and mask spectrum
    if spec.normalized is False:
        spec = utils.specprep(spec)

    # Load and prepare the Cannon models
    #-------------------------------------------
    if model is None:
        model = payne.load_models()
    # Prepare if necessary
    if model.prepared is False: model.prepare(spec)

    # Fitting parameters
    if fitparams is None:
        fitparams = ['TEFF','LOGG','FE_H','ALPHA_H','RV']
    else:
        fitparams = [f.upper() for f in fitparams]  # all CAPS
    nfitparams = len(fitparams)
    nfixparams = len(fixparams)
    nallparams = nfitparams+nfixparams
    
    # Get initial estimates
    #  this does not need to include initial guess for all fitparams
    #  that's taken care of below
    if initpar is not None and isinstance(initpar,dict) is False:
        # Array input
        #  must be the initial parameters for FITPARAMS        
        if len(initpar)!=len(fitparams):
            raise Exception("INITPAR must have same number of elements as FITPARAMS")
        initpar = dict(zip(fitparams,initpar))  # make dictionary
            
    # Make initial parameters for all labels
    allinitpar = make_payne_initlabels(fitparams)
    if initpar is not None:
        for name in initpar.keys():
            ind, = np.where(np.char.array(fitparams)==name)
            if len(ind)>0:
                allinitpar[ind[0]] = initpar[name]
    # Start the abundances without an estimate at the mean metallicity.  Solar values are
    #  too far away for metal-poor stars
    known = (initpar or {}) | fixparams
    for k,name in enumerate(fitparams):
        if name.endswith('_H') and name not in known:
            source = 'ALPHA_H' if (name in payne.ALPHA_ELEMENTS and 'ALPHA_H' in known) else 'FE_H'
            allinitpar[k] = known.get(source,allinitpar[k])
    # Start VTURB at the typical value for the initial Teff and logg
    if 'VTURB' in fitparams and (initpar is None or 'VTURB' not in initpar.keys()):
        start = dict(zip(fitparams,allinitpar)) | fixparams
        allinitpar[fitparams.index('VTURB')] = payne.vturb_relation(start.get('TEFF',5000.0),
                                                                    start.get('LOGG',3.5))
            
    # Initialize spectral fitter
    sp = payne.PayneSpecFitter(spec,model,fitparams,fixparams,verbose=False)

    # Calculate the bounds
    bounds = sp.mkbounds(fitparams,allinitpar)
    if 'RV' in fitparams:
        rvind = fitparams.index('RV')
        bounds[0][rvind],bounds[1][rvind] = velocity_range(maxvel)
    allinitpar = move_inside_bounds(allinitpar,bounds)
        
    # Multiply the models by the best polynomial continuum
    func,jac = sp.model,sp.jac
    if contorder is not None:
        poly = PolyContinuum(spec,contorder)

        def func(x,*pars):
            """Model times its best continuum, in the form curve_fit needs."""
            mflux = sp.model(x,*pars)
            return mflux*poly.solve(mflux).flatten()

        def jac(x,*pars):
            """Derivatives of func()."""
            mflux = sp.model(x,*pars)
            return poly.project(mflux,poly.solve(mflux),np.asarray(sp.jac(x,*pars)))

    # Use curve_fit
    lspars, lscov = curve_fit(func,spec.wave.flatten(),spec.flux.flatten(),ftol=tol,xtol=tol,
                              sigma=spec.err.flatten(),p0=allinitpar,bounds=bounds,jac=jac)
    #print(sp.nfev,sp.njac)
    
    # If it hits a boundary then the solution won't change much compared to initpar
    # setting absolute_sigma=True gives crazy low lsperror values
    lsperror = np.sqrt(np.diag(lscov))
    
    if verbose is True:
        print('Least Squares RV and stellar parameters:')
        printpars(lspars,names=fitparams)

    if nfixparams>0:
        all_labels = fitparams+list(fixparams.keys())
        all_pars = np.concatenate((lspars, np.array(list(fixparams.values()))))
    else:
        all_labels = fitparams
        all_pars = lspars

    bestlabels = model.mklabels(dict(zip(all_labels,all_pars)))    
    lsmodel = model(bestlabels)
    
    bestflux = lsmodel.flux if contorder is None else lsmodel.flux*poly.solve(lsmodel.flux)
    lschisq = np.sqrt(np.sum(((spec.flux-bestflux)/spec.err)**2)/(spec.npix*spec.norder))
    if verbose is True: print('chisq = %5.2f' % lschisq)

    # Put it into the output structure
    dtype = np.dtype([('labels','<U100',nfitparams),('pars',float,nfitparams),('parerr',float,nfitparams),
                      ('parcov',float,(nfitparams,nfitparams)),('chisq',float)])
    out = np.zeros(1,dtype=dtype)
    out['labels'] = fitparams
    out['pars'] = lspars
    out['parerr'] = lsperror
    out['parcov'] = lscov
    out['chisq'] = lschisq
    
    return out, lsmodel

# Relative tolerance of the fits that are only a starting point for another fit
ROUGH_TOL = 1e-5


def chisqlag(obs,template,lag,npoly=2):
    """
    Compare a spectrum with a template at many velocities at once.

    At each lag the template is multiplied by a low-order polynomial, which takes out
    errors in the continuum, and fitted to the spectrum with inverse-variance weights.

    Parameters
    ----------
    obs : Spec1D object
         The observed spectrum, on a logarithmic wavelength scale.
    template : Spec1D object
         The template at zero velocity, on the same wavelength scale.
    lag : numpy array
         Consecutive integer shifts of the template (pixels).
    npoly : int, optional
         Number of polynomial coefficients for each order.  Default is 2.

    Returns
    -------
    dchisq : numpy array
         How much lower the total chi-squared is with the template than with only the
         polynomial, for each lag.  The largest value is the best velocity.
    chisq0 : float
         Total chi-squared with only the polynomial at the first lag.
    npix : int
         Number of pixels used.

    Notes
    -----
    A cross-correlation gives all pixels the same weight, and its peak depends on the
    continuum.  For faint spectra, it finds the wrong velocity more often than this.

    Example
    -------

    .. code-block:: python

         dchisq, chisq0, npix = chisqlag(obs,template,np.arange(-100,101))

    """
    nw = obs.flux.shape[0]
    flux,err,tflux = [a.reshape(nw,-1) for a in (obs.flux,obs.err,template.flux)]
    x = np.linspace(-1,1,nw)
    ind = np.add.outer(np.arange(npoly),np.arange(npoly))
    dchisq,chisq0,npix = np.zeros(len(lag)),0.0,0
    for o in range(flux.shape[1]):
        good = np.isfinite(flux[:,o]) & np.isfinite(err[:,o]) & (err[:,o]>0) & (err[:,o]<1e10)
        if np.sum(good) <= 2*npoly: continue
        wt = np.zeros(nw,float)
        wt[good] = 1/err[good,o]**2
        wtflux = wt*np.where(good,flux[:,o],0.0)
        tgood = np.isfinite(tflux[:,o]) & (tflux[:,o]>0)

        def explained(a):
            """Chi-squared explained by a polynomial times `a`, at each lag."""
            rhs = np.array([_lagsum(a,wtflux*x**k,lag) for k in range(npoly)]).T
            sums = np.array([_lagsum(a**2,wt*x**k,lag) for k in range(2*npoly-1)]).T
            mat = sums[:,ind]
            # Tiny ridge, in case there is no overlap
            mat = mat + (1e-10*np.trace(mat,axis1=1,axis2=2)+1e-30)[:,None,None]*np.eye(npoly)
            return np.sum(rhs*np.linalg.solve(mat,rhs[:,:,None])[:,:,0],axis=1)

        flat = explained(tgood.astype(float))
        dchisq += explained(np.where(tgood,tflux[:,o],0.0))-flat
        chisq0 += np.sum(wtflux[good]*flux[good,o])-flat[0]
        npix += np.sum(good)
    return dchisq,chisq0,npix


# Weak prior for the choice between solutions, see solution_penalty()
PRIOR_RVSIGMA = 300.0      # km/s
PRIOR_HOTTEFF = 10000.0    # K
PRIOR_HOTFRAC = 0.01


def solution_penalty(teff,rv):
    """
    Chi-squared penalty for solutions that are unlikely before looking at the spectrum.

    Parameters
    ----------
    teff : float or numpy array
         Effective temperature (K).
    rv : float or numpy array
         Radial velocity (km/s).

    Returns
    -------
    penalty : float or numpy array
         -2*ln(prior), to add to the total chi-squared.

    Notes
    -----
    The prior is a Gaussian in velocity with a sigma of 300 km/s, and 1% for stars hotter
    than 10,000 K.  This is only 9 at 900 km/s and 9.2 for hot stars.  It decides between solutions
    that fit a faint spectrum equally well.  In bright spectra, wrong solutions are
    worse by much more than this, so real hot or fast stars are still found.

    Example
    -------

    .. code-block:: python

         penalty = solution_penalty(12000.0,-50.0)

    """
    hot = np.asarray(teff) >= PRIOR_HOTTEFF
    return (rv/PRIOR_RVSIGMA)**2 + np.where(hot,-2*np.log(PRIOR_HOTFRAC),0.0)


def find_starts(spec,getmodel,samples,maxvel=1000.0,nstarts=4,nvelstarts=4,maxdchisq=25.0,
                maxratio=1.08,metalpoor=False,prior=True,verbose=False):
    """
    Find starting points for the least-squares fits, from templates at all velocities.

    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum, normalized and masked.
    getmodel : function
         Returns the template (Spec1D object) at zero velocity for one row of `samples` and
         a wavelength array, or None if the models do not cover it.
    samples : numpy structured array
         Parameters of the templates, with columns teff (K), logg, feh and optionally alphafe.
    maxvel : float or list, optional
         The maximum velocity, or [lowest, highest] (km/s).  Default is 1000 km/s.
    nstarts : int, optional
         Largest number of starting points with different temperatures.  Default is 4.
    nvelstarts : int, optional
         Largest number of additional starting points at other velocities.  Default is 4.
    maxdchisq : float, optional
         Other velocities are only used if their total chi-squared is higher than the best one
         by less than this, in units of the reduced chi-squared.  Default is 25 (5 sigma).
    maxratio : float, optional
         See select_starts().  Default is 1.08.
    metalpoor : bool, optional
         See select_starts().  Default is False.
    prior : bool, optional
         Use the weak prior of solution_penalty().  Default is True.
    verbose : bool, optional
         Verbose output.  This is False by default.

    Returns
    -------
    starts : list of dict
         Starting values of TEFF, LOGG, FE_H, RV, and ALPHA_H if `samples` has alphafe.

    Notes
    -----
    Bright spectra have only one plausible velocity.  For faint ones, noise can make a
    wrong velocity slightly better than the right one with these coarse templates, so
    all plausible velocities have to be fitted.

    Example
    -------

    .. code-block:: python

         starts = find_starts(spec,lambda s,wave: models([s['teff'],s['logg'],s['feh']],rv=0,wave=wave),
                              default_xcorr_samples_cannon())

    """
    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging

    # Put the spectrum on a logarithmic wavelength scale
    wavelog = utils.make_logwave_scale(spec.wave,vel=0.0)
    obs = spec.interp(wavelog)
    dwlog = np.median(dln.slope(np.log10(wavelog)))
    vlo,vhi = velocity_range(maxvel)
    pixlo,pixhi = [np.sign(v)*np.log10(1+np.abs(v)/cspeed)/dwlog for v in (vlo,vhi)]
    laglo,laghi = int(np.floor(pixlo)),int(np.ceil(pixhi))
    if laghi-laglo<2: laglo,laghi = laglo-1,laghi+1    # a peak needs three points
    maxlag = wavelog.shape[0]-1
    lag = np.arange(np.maximum(laglo,-maxlag),np.minimum(laghi,maxlag)+1)
    vel = (10**(lag*dwlog)-1)*cspeed

    # Chi-squared of each template at all velocities
    grid = np.zeros(len(samples),dtype=[(n,float) for n in samples.dtype.names]+[('vrel',float),('chisq',float)])
    for n in samples.dtype.names: grid[n] = samples[n]
    grid['chisq'] = np.inf
    dchisq = np.full((len(samples),len(lag)),-np.inf)
    for i in range(len(samples)):
        template = getmodel(samples[i],wavelog)
        if template is None: continue    # outside of the model ranges
        dchisq[i],chisq0,npix = chisqlag(obs,template,lag)
        if npix==0:
            raise ValueError('No good pixels')
    if not np.any(np.isfinite(dchisq)):
        raise ValueError('The models do not cover any of the samples')
    # Reduced chi-squared, if the errors are too small or the templates do not match
    redchisq = np.maximum((chisq0-np.max(dchisq))/npix,1.0)
    if prior:
        dchisq -= redchisq*solution_penalty(samples['teff'][:,None],vel)
    for i in range(len(samples)):
        k = np.argmax(dchisq[i])
        if not np.isfinite(dchisq[i,k]): continue
        grid['vrel'][i] = np.interp(k+_parabola_offset(dchisq[i],k),np.arange(len(lag)),vel)
        grid['chisq'][i] = np.sqrt(np.maximum(chisq0-dchisq[i,k],0)/npix)
    starts = select_starts(grid,nstarts=nstarts,maxratio=maxratio,metalpoor=metalpoor)

    # Other velocities that are nearly as good
    best = np.max(dchisq,axis=0)
    limit = np.max(best)-maxdchisq*redchisq
    # Peaks closer than the width of the peak are the same solution.  The width comes from
    #  the best template fitted to itself.
    template = getmodel(samples[np.argmin(grid['chisq'])],wavelog)
    template.err = np.where(np.isfinite(template.flux) & (template.flux>0),1.0,1e30)
    autolag = np.arange(np.minimum(np.maximum(int(np.ceil(np.log10(1+1000.0/cspeed)/dwlog)),10),maxlag)+1)
    auto,_,_ = chisqlag(template,template,autolag)
    low, = np.where(auto < 0.5*auto[0])
    halfwidth = low[0] if len(low)>0 else autolag[-1]
    minsep = (10**(np.minimum(np.maximum(2*halfwidth,3),autolag[-1])*dwlog)-1)*cspeed
    peak = np.r_[False,(best[1:-1]>=best[:-2]) & (best[1:-1]>=best[2:]),False] & (best>limit)
    nvel = 0
    for k in np.where(peak)[0][np.argsort(-best[peak],kind='stable')]:
        if nvel==nvelstarts: break
        if any(abs(vel[k]-s['RV']) < minsep for s in starts): continue
        row = grid[[np.argmax(dchisq[:,k])]].copy()
        row['vrel'] = np.interp(k+_parabola_offset(best,k),np.arange(len(lag)),vel)
        starts += select_starts(row)
        nvel += 1
    # The first and last pixel can be just outside of the range
    for s in starts: s['RV'] = np.clip(s['RV'],vlo,vhi)

    if verbose:
        print('Starting points:')
        print('   TEFF   LOGG   FEH     VREL')
        for s in starts:
            print('%7.0f  %5.2f  %5.2f  %7.2f' % (s['TEFF'],s['LOGG'],s['FE_H'],s['RV']))
    return starts


def _parabola_offset(y,k):
    """
    Position of a maximum between the pixels, with a parabola through three points.

    Parameters
    ----------
    y : numpy array
         The values.
    k : int
         Index of the maximum.

    Returns
    -------
    offset : float
         Offset from `k` (pixels), between -0.5 and 0.5.
    """
    if k==0 or k==len(y)-1: return 0.0
    curve = y[k-1]-2*y[k]+y[k+1]
    if not np.isfinite(curve) or curve >= 0: return 0.0
    return float(np.clip(0.5*(y[k-1]-y[k+1])/curve,-0.5,0.5))


def fit_multistart(spec,starts,lsqfit,startmodel,getpars,tweak=True,usepoly=False,polyorder=3,
                   prior=True,verbose=False,hotcont=False):
    """
    Least-squares fits from several starting points.  The best solution is kept.

    This is the part that is the same for the Cannon and Payne models.

    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum to match, normalized.
    starts : list of dict
         Initial estimates of the parameters for each fit, with at least TEFF.
    lsqfit : function
         Does one least-squares fit.  It is called with the spectrum, a dictionary of
         initial parameters and the relative tolerance, and returns the output structure
         and the best-fitting model spectrum.  With hotcont=True, it also needs the
         keyword `contorder` of fit_lsq_cannon().
    startmodel : function
         Returns the model spectrum (Spec1D object) for a dictionary of parameters.
    getpars : function
         Returns the dictionary of parameters for an output structure of `lsqfit`.
    tweak : bool, optional
         Tweak the continuum with the solutions and mask discrepant pixels.  This is
         True by default.
    usepoly : bool, optional
         Use a polynomial to tweak the continuum.  See tweakcontinuum().  Default is False.
    polyorder : int, optional
         Order of the polynomial.  Default is 3.
    prior : bool, optional
         Use the weak prior of solution_penalty() to choose the best solution.  The
         fits themselves do not use it.  Default is True.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    hotcont : bool, optional
         If the best solution is hotter than HOTCONT_TEFF, then fit the star again with a
         polynomial continuum, also from other temperatures.  This needs tweak=True.
         Default is False.

    Returns
    -------
    out : numpy structured array
         Output structure of `lsqfit` for the best solution.
    bmodel : Spec1D object
         The best-fitting model spectrum.
    specm : Spec1D object
         The spectrum that was fitted last, with the tweaked continuum and mask.

    Raises
    ------
    RuntimeError
         If none of the fits converged.

    Notes
    -----
    With tweak=True, the solutions are compared after two rounds of tweaking the
    continuum and fitting again.  Before that, `chisq` mostly measures how well the
    first continuum happens to match each model, and it often prefers a hot dwarf over
    the right solution for a metal-poor giant.

    Each starting point is used twice: with the original continuum, and with one that
    was tweaked with the model of the starting point.  The second one is better for
    most cool stars, but for hot stars it can remove part of the broad hydrogen lines.
    So it is only used if its `chisq` is lower by more than 0.1%, or less for faint
    spectra, where the noise is larger than the errors of the models.

    The first continuum follows part of the broad hydrogen lines of hot stars, and tweaking
    does not undo this.  The lines are then too weak, which gives a temperature that is too
    high and a wrong velocity.  With hotcont=True, these stars are fitted again with the
    original shape of the spectrum and a polynomial continuum that is solved for each model.
    """
    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging

    # The first fits do not have to be as accurate, because they are refined later
    roughtol = ROUGH_TOL if tweak else 1e-8

    def refit(cand,tol):
        """
        Tweak the continuum with a solution, mask discrepant pixels and fit again.

        Parameters
        ----------
        cand : dict
            The solution, with `out`, `model`, `spec` and `pretweaked`.
        tol : float
            Tolerance of the fit.

        Returns
        -------
        newcand : dict
            The new solution.
        """
        newspec = tweakcontinuum(cand['spec'],cand['model'],usepoly=usepoly,polyorder=polyorder)
        newspec = utils.maskdiscrepant(newspec,cand['model'],verbose=verbose)
        out,bmodel = lsqfit(newspec,getpars(cand['out']),tol)
        return dict(cand,out=out,model=bmodel,spec=newspec,pars=getpars(out))

    def set_chisq(cands):
        """
        Set `chisq` of each solution, using only pixels that are good in all of them.

        Parameters
        ----------
        cands : list of dict
            The solutions.
        """
        good = np.all([c['spec'].err < 1e20 for c in cands],axis=0)
        for c in cands:
            resid = (c['spec'].flux-c['model'].flux)[good]/c['spec'].err[good]
            c['chisq'] = np.sqrt(np.mean(resid**2))
            c['npix'] = len(resid)
        if prior:
            redchisq = max(min(c['chisq'] for c in cands)**2,1.0)
            for c in cands:
                penalty = solution_penalty(c['pars'].get('TEFF',0.0),c['pars'].get('RV',0.0))
                c['chisq'] = np.sqrt(c['chisq']**2+redchisq*penalty/c['npix'])
        # Only as far as the models do not match the spectrum.  If the noise dominates, then
        #  0.1% can be a very significant difference in the total chi-squared.
        handicap = 0.001*np.clip(min(c['chisq'] for c in cands)**2-1,0,1)
        for c in cands:
            if c['pretweaked']: c['chisq'] *= 1+handicap

    # First fits
    cands,error = [],None
    for start in starts:
        for pretweaked in ([False,True] if tweak else [False]):
            if verbose:
                print('Starting at Teff = %.0f K%s' % (start['TEFF'],
                                                       ', with tweaked continuum' if pretweaked else ''))
            startspec = spec
            if pretweaked:
                startspec = tweakcontinuum(spec,startmodel(start),usepoly=usepoly,polyorder=polyorder)
            try:
                out,bmodel = lsqfit(startspec,start,roughtol)
                cand = {'out':out,'model':bmodel,'spec':startspec,'pretweaked':pretweaked,'pars':getpars(out)}
                cands.append(refit(cand,roughtol) if tweak else cand)
            except RuntimeError as e:    # curve_fit() did not converge, other starts may
                error = e
                if verbose: print('Fit failed: '+str(e))
    if len(cands)==0:
        raise RuntimeError('No least squares fit converged') from error
    set_chisq(cands)

    # Second round for the solutions that can still win
    if tweak:
        lowest = min(c['chisq'] for c in cands)
        newcands = []
        for cand in [c for c in cands if c['chisq'] <= 1.05*lowest]:
            try:
                newcands.append(refit(cand,1e-8))
            except RuntimeError as e:
                if verbose: print('Fit failed: '+str(e))
        if len(newcands)>0:
            cands = newcands
            set_chisq(cands)

    best = min(cands,key=lambda c: c['chisq'])

    # Hot stars: fit the star and a polynomial continuum together
    if tweak and hotcont and best['pars'].get('TEFF',0.0) >= HOTCONT_TEFF:
        if verbose: print('Hot star.  Fitting again with a polynomial continuum')
        flat = flatten_continuum(spec)

        def hotfit(start,fitspec,tol):
            """Fit with a polynomial continuum.  Returns the solution like refit()."""
            out,bmodel = lsqfit(fitspec,start,tol,contorder=HOTCONT_ORDER)
            return {'out':out,'model':bmodel,'spec':apply_polycontinuum(fitspec,bmodel),
                    'pretweaked':False,'pars':getpars(out)}

        hotstarts = [dict(best['pars'])]
        for teff in HOTCONT_STARTS:
            start = dict(best['pars'],TEFF=teff)
            for name in start:
                if name=='LOGG': start[name] = 4.0
                if name.endswith('_H'): start[name] = -0.3
            hotstarts.append(start)
        hotcands = []
        for start in hotstarts:
            try:
                hotcands.append(hotfit(start,flat,roughtol))
            except RuntimeError as e:
                if verbose: print('Fit failed: '+str(e))
        if len(hotcands)>0:
            set_chisq(hotcands)
            lowest = min(c['chisq'] for c in hotcands)
            newcands,pars = [],[]
            for cand in sorted(hotcands,key=lambda c: c['chisq']):
                # Many starts end at the same solution
                key = [cand['pars'].get('TEFF',0.0)/20,cand['pars'].get('RV',0.0)]
                if cand['chisq'] > 1.05*lowest or any(np.max(np.abs(np.subtract(key,p)))<1 for p in pars): continue
                pars.append(key)
                newflat = mask_flattened(flat,cand['model'],verbose=verbose)
                try:
                    newcands.append(hotfit(cand['pars'],newflat,HOTCONT_TOL))
                except RuntimeError as e:
                    if verbose: print('Fit failed: '+str(e))
            if len(newcands)>0:
                set_chisq(newcands)
                hotbest = min(newcands,key=lambda c: c['chisq'])
                # Spectra with a continuum that is not a polynomial keep the first solution
                if hotbest['chisq'] <= HOTCONT_MAXRATIO*best['chisq']:
                    best = hotbest
                elif verbose:
                    print('The polynomial continuum does not fit.  Keeping the first solution')
    if verbose and len(cands)>1:
        pars = getpars(best['out'])
        print('Best of %d solutions:' % len(cands))
        printpars(list(pars.values()),names=list(pars.keys()))
    return best['out'],best['model'],best['spec']


def fit_multistart_payne(spec,model,starts,fitparams=None,fixparams={},tweak=True,
                         usepoly=False,polyorder=3,prior=True,verbose=False,maxvel=1000.0,hotcont=True):
    """
    Least-squares fits from several starting points.  The best solution is kept.

    The spectra of very different stars can be similar at a low resolution or S/N, so
    a single fit can end in a local minimum with a wrong temperature and RV.

    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum to match, normalized.
    model : DopplerPayneModel object
         Payne model, prepared for this spectrum.
    starts : list of dict
         Initial estimates of the parameters for each fit.  Each one needs TEFF, LOGG,
         FE_H and RV, unless they are in fixparams.
    fitparams : list of labels, optional
         Names of the labels to fit.  See fit_lsq_payne().
    fixparams : dict, optional
         Dictionary of parameters to hold fixed.
    tweak : bool, optional
         Tweak the continuum with the solutions and mask discrepant pixels.  This is
         True by default.
    usepoly : bool, optional
         Use a polynomial to tweak the continuum.  See tweakcontinuum().  Default is False.
    polyorder : int, optional
         Order of the polynomial.  Default is 3.
    prior : bool, optional
         Use the weak prior of solution_penalty() to choose the best solution.  The
         fits themselves do not use it.  Default is True.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.
    hotcont : bool, optional
         Fit hot stars with a polynomial continuum.  See fit_multistart().  Default is True.

    Returns
    -------
    out : numpy structured array
         Output of fit_lsq_payne() for the best solution.
    bmodel : Spec1D object
         The best-fitting Payne model spectrum.
    specm : Spec1D object
         The spectrum that was fitted last, with the tweaked continuum and mask.

    Raises
    ------
    RuntimeError
         If none of the fits converged.

    Notes
    -----
    See fit_multistart() for how the best solution is chosen.

    Example
    -------

    .. code-block:: python

         out, bmodel, specm = fit_multistart_payne(spec,model,[{'TEFF':5000,'LOGG':4.5,'FE_H':-0.5,'RV':10.0},
                                                               {'TEFF':9000,'LOGG':4.0,'FE_H':0.0,'RV':12.0}])

    """
    def lsqfit(fitspec,initpar,tol,contorder=None):
        """Run fit_lsq_payne().  See fit_multistart()."""
        return fit_lsq_payne(fitspec,model,initpar=initpar,fitparams=fitparams,
                             fixparams=fixparams,verbose=verbose,tol=tol,maxvel=maxvel,contorder=contorder)

    return fit_multistart(spec,[start | fixparams for start in starts],lsqfit,
                          startmodel=lambda pars: model(model.mklabels(pars)),
                          getpars=lambda out: dict(zip(out['labels'][0],out['pars'][0])),
                          tweak=tweak,usepoly=usepoly,polyorder=polyorder,prior=prior,verbose=verbose,
                          hotcont=hotcont)


def mcmc_delta_payne(labels):
    """ Get MCMC deltas for the walkers."""
    delta = np.zeros(len(labels),float)
    for i in range(len(labels)):
        name = labels[i]
        if name=='TEFF':
            step = 50.0
        elif name=='RV':
            step = 5
        elif name=='VROT':
            step = 5
        elif name=='VMICRO':
            step = 1.0
        elif name.endswith('_H'):
            step = 0.1
        else:
            step = 0.1
        delta[i] = step
    return delta


def fit_mcmc_payne(spec,model=None,fitparams=None,fixparams={},initpar=None,steps=100,
                   cornername=None,verbose=False):
    """
    Fit the spectrum with MCMC.
    
    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum to match.
    model: Payne model, optional
         Payne model to use.  The default is to load the Payne model
         in the data/ directory and use those.
    fitparams : list of labels, optional
         List of Payne parameter/label names to fit. Optional.
         The default values are ['TEFF','LOGG','FE_H','ALPHA_H','RV'].
    fixparams : dict, optional
         Dictionary of parameters to hold fixed.
    initpar : numpy array, optional
         Initial estimate for [teff, logg, feh, RV], optional.
    steps : int, optional
         Number of steps to use.  Default is 100.
    cornername : string, optional
         Output filename for the corner plot.  If a corner plot is requested, then the
         minimum number of steps used is 500.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    bmodel : Spec1D object
         The best-fitting Cannon model spectrum (as Spec1D object).

    Example
    -------

    .. code-block:: python

         out, bmodel = fit_mcmc_payne(spec)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    # Prepare the spectrum
    #-----------------------------
    # normalize and mask spectrum
    if spec.normalized is False:
        spec = utils.specprep(spec)

    # Fitting parameters
    if fitparams is None:
        fitparams = ['TEFF','LOGG','FE_H','ALPHA_H','RV'] 
    nfitparams = len(fitparams)
    nfixparams = len(fixparams)

    # Load the Payne model
    #-----------------------
    if model is None: model = payne.load_models()
    model.prepare(spec)
    
    # Initial estimates
    if initpar is None:
        initpar = make_payne_initlabels(fitparams)
            
    # Initialize spectral fitter
    sp = payne.PayneSpecFitter(spec,model,fitparams,fixparams,verbose=False)

    # Calculate the bounds
    bounds = sp.mkbounds(fitparams,initpar)
    sp.bounds = bounds

    # Make sure the RV estimate is within the bounds
    if 'RV' in fitparams:
        rvind = np.where(np.array(fitparams)=='RV')[0][0]
        rvest = initpar[rvind]
        if rvest < bounds[0][rvind]: rvest=bounds[0][rvind]+5
        if rvest > bounds[1][rvind]: rvest=bounds[1][rvind]-5
        initpar[rvind] = rvest
    
    # Set up the MCMC sampler
    ndim, nwalkers = nfitparams, 20
    delta = mcmc_delta_payne(fitparams)
    pos = [initpar + delta*np.random.randn(ndim) for i in range(nwalkers)]        
    sampler = emcee.EnsembleSampler(nwalkers, ndim, emcee_lnprob_payne,
                                    args=(spec.wave.flatten(), spec.flux.flatten(), spec.err.flatten(), sp))
    if cornername is not None: steps=np.maximum(steps,500)  # at least 500 steps
    
    # Run MCMC sampler
    if verbose: print('Running MCMC')
    out = sampler.run_mcmc(pos, steps)
    samples = sampler.chain[:, int(steps/2):, :].reshape((-1, ndim))

    # Get the median and stddev values
    pars = np.zeros(ndim,float)
    parerr = np.zeros(ndim,float)
    if verbose is True: print('MCMC values:')
    for i in range(ndim):
        t=np.percentile(samples[:,i],[16,50,84])
        pars[i] = t[1]
        parerr[i] = (t[2]-t[0])*0.5
    if verbose is True: printpars(pars,parerr,names=fitparams)
        
    # The maximum likelihood parameters
    bestind = np.unravel_index(np.argmax(sampler.lnprobability),sampler.lnprobability.shape)
    pars_ml = sampler.chain[bestind[0],bestind[1],:]

    # Get best model
    if nfixparams>0:
        all_labels = fitparams+list(fixparams.keys())
        all_pars = list(pars)+list(fixparams.values())
    else:
        all_labels = fitparams
        all_pars = pars
    bestlabels = model.mklabels(dict(zip(all_labels,all_pars)))    
    mcmodel = model(bestlabels)
    mcchisq = np.sqrt(np.sum(((spec.flux-mcmodel.flux)/spec.err)**2)/(spec.npix*spec.norder))

    # Put it into the output structure
    dtype = np.dtype([('pars',float,ndim),('pars_ml',float,ndim),('parerr',float,ndim),('chisq',float)])
    out = np.zeros(1,dtype=dtype)
    out['pars'] = pars
    out['pars_ml'] = pars_ml    
    out['parerr'] = parerr
    out['chisq'] = mcchisq
    
    # Corner plot
    if cornername is not None:
        backend = matplotlib.rcParams['backend']        
        matplotlib.use('Agg')
        fig = corner.corner(samples, labels=fitparams, truths=pars)
        plt.savefig(cornername)
        plt.close(fig)
        print('Corner plot saved to '+cornername)
        matplotlib.use(backend)  # back to the original backend
        
    return out,mcmodel
 

def fit_payne(spectrum,model=None,fitparams=None,fixparams={},estimates=None,
              verbose=False,figfile=None,mcmc=False,cornername=None,nthreads=None,
              notweak=False,tpoly=False,tpolyorder=3,nstarts=4,prior=True,
              maxvel=1000.0):
    """
    Fit the spectrum.  Find the best RV and stellar parameters using the Payne model.

    Parameters
    ----------
    spectrum : Spec1D object
         The observed spectrum to match.
    model: Payne model, optional
         Payne model to use.  The default is to load the Payne model
         in the data/ directory and use those.
    fitparams : list of labels, optional
         List of Payne parameter/label names to fit. Optional.
         The default values are ['TEFF','LOGG','FE_H','ALPHA_H','RV'].
    fixparams : dict, optional
         Dictionary of parameters to hold fixed.
    estimates : dict, optional
         Dictionary of initial guesses.  If it has TEFF, LOGG, FE_H and RV then the
         cross-correlation is skipped.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    mcmc : bool, optional
         Run Markov Chain Monte Carlo (MCMC) to get improved parameter uncertainties.
         This is False by default.
    figfile : string, optional
         The filename for a diagnostic plot showing the observed spectrum, model
         spectrum and the best-fit parameters.
    cornername : string, optional
         The filename for a "corner" plot showing the posterior distributions from
         the MCMC run.
    nthreads : int, optional
         The number of threads to use.  By default the number of threads is not limited.
    notweak : boolean, optional
         Don't tweak the observed continuum using the model.  Default is False.
    tpoly : boolean, optional
         Use a low-order polynomial fit for continuum tweaking.  Default is False,
           it uses Gaussian smoothing instead.
    tpolyorder : int, optional
         Polynomial order to use for continuum tweaking if tpoly=True.
           Default is 3 (cubic).
    nstarts : int, optional
         Largest number of temperatures from the cross-correlation to start the least
         squares fit at.  Fewer are used if one is clearly the best, and only one if there
         is an estimate of TEFF or it is held fixed.  Default is 4.
    prior : bool, optional
         Prefer common stars (cooler than 10,000 K, and not very fast) if several solutions
           fit equally well.  See solution_penalty().  Default is True.
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    model : Spec1D object
         The best-fitting Payne model spectrum (as Spec1D object).
    specm : Spec1D object
         The observed spectrum with discrepant and outlier pixels masked.

    Notes
    -----
    If abundances of individual elements are fitted, then a fit of only the basic
    parameters (with a common abundance of the alpha elements) is run first.  It gives
    the starting values for the fit of all parameters.

    Example
    -------

    .. code-block:: python

         out, model = fit_payne(spec)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    # Set threads
    if nthreads is not None:
        os.environ["OMP_NUM_THREADS"] = str(nthreads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(nthreads)
        os.environ["MKL_NUM_THREADS"] = str(nthreads)
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(nthreads)
        os.environ["NUMEXPR_NUM_THREADS"] = str(nthreads)    
    
    t0 = time.time()

    # Make internal copy
    spec = spectrum.copy()

    # Fitting parameters
    if fitparams is None:
        fitparams = ['TEFF','LOGG','FE_H','ALPHA_H','RV']
    else:
        fitparams = [f.upper() for f in fitparams]
        
    if verbose: print('Fitting Payne model to spectrum with parameters: '+', '.join(fitparams))        
    nfitparams = len(fitparams)
    nfixparams = len(fixparams)
    
    # Step 1: Prepare the spectrum
    #-----------------------------
    # Normalize and mask the spectrum
    spec = utils.specprep(spec)         
    # Mask out any large positive outliers, e.g. badly subtracted sky lines
    specm = utils.maskoutliers(spec,verbose=verbose)
    
    # Step 2: Load the Payne model
    #------------------------------
    if model is None: model = payne.load_models()
    model.prepare(specm)
    
    # Check the input labels against the Paybe model labels
    fitparams = payne.check_params(model,fitparams)
    if nfixparams>0:
        fixparams = payne.check_params(model,fixparams)    
        
    # Step 3: Get initial RV using cross-correlation with rough sampling of Teff/logg parameter space
    #------------------------------------------------------------------------------------------------
    doxcorr = True
    if estimates is not None:
        uest = {k.upper():estimates[k] for k in estimates.keys()}
        ukeys = uest.keys()
        if 'TEFF' in ukeys and 'LOGG' in ukeys and 'FE_H' in ukeys and 'RV' in ukeys:
            doxcorr = False
    if doxcorr:
        def getmodel(s,wave):
            """Payne template for find_starts()."""
            return model(model.mklabels({'teff':s['teff'],'logg':s['logg'],'fe_h':s['feh'],
                                         'alpha_h':s['alphafe']+s['feh'],'rv':0.0}),wave=wave)
        # Only one start if the temperature is known, and one velocity if the velocity is
        known = 'TEFF' in fixparams or (estimates is not None and 'TEFF' in ukeys)
        knownrv = 'RV' in fixparams or (estimates is not None and 'RV' in ukeys)
        starts = find_starts(specm,getmodel,default_xcorr_samples_payne(),nstarts=1 if known else nstarts,
                             maxvel=maxvel,
                             nvelstarts=0 if knownrv or nstarts==1 else 4,prior=prior,verbose=verbose)
    else:
        starts = [{'TEFF':uest['TEFF'],'LOGG':uest['LOGG'],'FE_H':uest['FE_H'],
                   'ALPHA_H':uest['FE_H'],'RV':uest['RV']}]
            
    # Step 4: Least Squares fitting with forward modeling
    #----------------------------------------------------
    # Input estimates replace the cross-correlation values
    if estimates is not None:
        if verbose: print('Using input estimates: '+str(estimates))
        for start in starts:
            start.update({k:uest[k] for k in ukeys if k in start or k in fitparams})
            # An ALPHA_FE estimate is converted to ALPHA_H
            if 'ALPHA_FE' in ukeys and 'ALPHA_H' not in ukeys:
                start['ALPHA_H'] = uest['ALPHA_FE']+start['FE_H']

    # Fits of individual elements have many parameters and are slow, so first find the
    #  basic parameters, with the same abundance for all alpha elements
    elements = [f for f in fitparams if f.endswith('_H') and f not in ['FE_H','ALPHA_H']]
    basicparams = [f for f in fitparams if f not in elements]
    if len(elements)>0:
        if 'VTURB' in basicparams: basicparams.remove('VTURB')
        if (len(set(elements) & set(payne.ALPHA_ELEMENTS))>0 and 'ALPHA_H' not in fitparams
            and 'ALPHA_H' not in fixparams):
            basicparams.append('ALPHA_H')

    # Run nonlinear least squares.  This also tweaks the continuum normalization and masks
    #  pixels that are very discrepant from the best-fit model
    tweakpars = {'usepoly':tpoly,'polyorder':tpolyorder}
    lsout, lsmodel, specm = fit_multistart_payne(specm,model,starts,fitparams=basicparams,fixparams=fixparams,
                                                 tweak=not notweak,prior=prior,verbose=verbose,
                                                 maxvel=maxvel,**tweakpars)
    if len(elements)>0:
        initpar = dict(zip(basicparams,lsout['pars'][0]))
        if estimates is not None:    # the basic fit has no estimates of these
            initpar.update({k:uest[k] for k in ukeys if k in fitparams and k not in basicparams})
        contorder = getattr(specm,'contorder',None)
        lsout, lsmodel = fit_lsq_payne(specm,model,initpar=initpar,fitparams=fitparams,
                                       fixparams=fixparams,verbose=verbose,maxvel=maxvel,contorder=contorder)
        if contorder is not None:
            specm = apply_polycontinuum(specm,lsmodel,contorder)
        elif notweak is False:
            specm = tweakcontinuum(specm,lsmodel,**tweakpars)
            specm = utils.maskdiscrepant(specm,lsmodel,verbose=verbose)
            lsout, lsmodel = fit_lsq_payne(specm,model,initpar=dict(zip(fitparams,lsout['pars'][0])),
                                           fitparams=fitparams,fixparams=fixparams,verbose=verbose,
                                           maxvel=maxvel)
    lspars = lsout['pars'][0]
    lsperror = lsout['parerr'][0]
        
    # Step 5: Run fine grid in RV, forward modeling
    #----------------------------------------------
    rvind, = np.where(np.char.array(fitparams)=='RV')[0]
    tinput = dict(zip(fitparams,lsout['pars'][0].copy()))
    if nfixparams>0:  # add fixed parameters
        tinput.update(fixparams)
    gdpix = (specm.err < 1e20)
    ngdpix = np.sum(gdpix)
    def rvchisq(v):
        """
        Total chi-squared of the best-fit Payne model at a given velocity.

        Parameters
        ----------
        v : float
            Radial velocity (km/s).

        Returns
        -------
        chisq : float
            Total chi-squared over the good pixels.
        """
        tinput['RV'] = v
        m = model(model.mklabels(tinput))
        return np.sum(((specm.flux[gdpix]-m.flux[gdpix])/specm.err[gdpix])**2)
    halfwidth = np.clip(10*np.nan_to_num(lsperror[rvind],nan=1.0),10.0,30.0)
    finerv,finerverr,finechisq,_,_ = fine_rv_grid(rvchisq,lspars[rvind],halfwidth=halfwidth)
    finerv = np.clip(finerv,*velocity_range(maxvel))
    finechisq = np.sqrt(finechisq/ngdpix)
    if verbose is True:
        print('Fine grid best RV = %5.2f km/s' % finerv)
        print('chisq = %5.2f' % finechisq)
    
    # Final parameters and uncertainties (so far)
    fpars = lsout['pars'][0]
    fperror = lsout['parerr'][0]
    fpars[rvind] = finerv
    fchisq = finechisq
    finput = dict(zip(fitparams,fpars.copy()))
    finput['RV'] = finerv
    if nfixparams>0:
        finput = finput | fixparams   # merge the dictionaries
    flabels = model.mklabels(finput)
    fmodel = model(flabels)
    
    # Step 6: MCMC
    #--------------
    if (mcmc is True) | (cornername is not None):
        mcout, mcmodel = fit_mcmc_payne(specm,model,fitparams=fitparams,fixparams=fixparams,
                                        initpar=fpars,verbose=verbose,cornername=cornername)
        # Use these parameters
        fpars = mcout['pars'][0]
        fperror = mcout['parerr'][0]
        fchisq = mcout['chisq'][0]
        fmodel = mcmodel
        
    # Construct the output
    #---------------------
    vrel = fpars[rvind]
    vrelerr = fperror[rvind]
    if specm.bc is None:
        bc = specm.barycorr()
    else:
        bc = specm.bc
    # Some spectra already have the barycentric correction applied
    if getattr(spectrum,'nobc',False):
        vhelio = vrel
        if verbose is True: print('NOT applying Barycentric Correction')
    else:
        vhelio = vrel + bc
    if verbose is True:
        print('Final parameters:')
        printpars(fpars,fperror,names=fitparams)
        print('Vhelio = %6.2f +/- %5.2f km/s' % (vhelio,vrelerr))
        print('BC = %5.2f km/s' % bc)
        print('chisq = %5.2f' % fchisq)
        
    dtlist = [('vhelio',np.float32),('vrel',np.float32),('vrelerr',np.float32)]
    for k in range(nfitparams):
        name = fitparams[k].lower()
        if name != 'rv':  # Skip RV
            dtlist += [(name,np.float32),(name+'err',np.float32)]
    dtlist += [('chisq',np.float32),('bc',np.float32)]+[(n,np.float32) for n in CCF_COLUMNS]
    dtype = np.dtype(dtlist)
    out = np.zeros(1,dtype=dtype)
    out['vhelio'] = vhelio
    out['vrel'] = vrel
    out['vrelerr'] = vrelerr    
    for k in range(nfitparams):
        name = fitparams[k].lower()
        if name != 'rv':  # Skip RV
            out[name] = fpars[k]
            out[name+'err'] = fperror[k]
    out['chisq'] = fchisq
    out['bc'] = bc
    # Cross-correlation with the best-fitting model
    ccf = final_ccf(specm,fmodel,rv=vrel)
    for n in CCF_COLUMNS: out[n] = ccf[n]
    
    # Make diagnostic figure
    if figfile is not None:
        # Apply continuum tweak to original spectrum as well
        cratio = specm.cont/spec.cont
        orig = spec.copy()
        orig.flux /= cratio
        orig.err /= cratio
        orig.cont *= cratio    
        # Make the diagnostic figure
        annotlabels = np.char.array(fitparams).lower()
        annotlabels[rvind] = 'vrel'
        specfigure(figfile,specm,fmodel,out,original=orig,verbose=verbose,ispayne=True,annotlabels=annotlabels)

    # How long did this take
    if verbose is True: print('dt = %5.2f sec.' % (time.time()-t0))
    
    return out, fmodel, specm


def multifit_lsq_payne(speclist,modlist,fitparams=None,fixparams={},initpar=None,verbose=False,maxvel=1000.0,contorder=None):
    """
    Least Squares fitting with forward modeling of multiple spectra simultaneously.
    
    Parameters
    ----------
    speclist : Spec1D object
         List of the observed spectra to match.
    modlist : list of Doppler Payne models
         A list of the prepared Doppler Payne models to use, one set for each observed
           spectrum.
    fitparams : list of labels, optional
         List of Payne parameter/label names to fit (excluding RV). Optional.
         The default values are ['TEFF','LOGG','FE_H','ALPHA_H'].
    fixparams : dict, optional
         Dictionary of parameters to hold fixed.
    initpar : numpy array, optional
         Initial estimate for [teff, logg, feh, RV, etc.], optional.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.
    contorder : int, optional
         Multiply the model by a polynomial continuum of this order that is solved for each
           model.  See PolyContinuum.  By default the spectrum has to be normalized already.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    bmodel : Spec1D object
         The best-fitting Payne model spectrum (as Spec1D object).

    Example
    -------

    .. code-block:: python

         out, bmodel = multifit_lsq_payne(speclist,modlist,initpar)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    nspec = len(speclist)

    # Fitting parameters, excluding RV
    if fitparams is None:
        fitparams = ['TEFF','LOGG','FE_H','ALPHA_H']
    # Make sure RV is excluded, that is handled separately
    fitparams = np.char.array(fitparams)
    fitparams = list(fitparams[np.char.array(fitparams).upper().find('RV')==-1])
    nfitparams = len(fitparams)
    nfixparams = len(fixparams)
    
    # Get initial estimates
    npar = nfitparams+nspec

    # Initial estimates
    if initpar is None:
        initpar1 = make_payne_initlabels(fitparams)
        initpar = np.hstack((initpar1,np.zeros(nspec,float)))
        
    # Calculate the bounds
    lbounds = np.zeros(npar,float)+1e5
    ubounds = np.zeros(npar,float)-1e5
    labelbounds = make_payne_bounds(fitparams,initpar[0:nfitparams],modlist[0].limits)
    lbounds[0:nfitparams] = labelbounds[0]
    ubounds[0:nfitparams] = labelbounds[1]    
    lbounds[nfitparams:],ubounds[nfitparams:] = velocity_range(maxvel)
    bounds = (lbounds, ubounds)
    initpar = move_inside_bounds(initpar,bounds)

    # Initialize the fitter
    spfitter = payne.PayneMultiSpecFitter(speclist,modlist,fitparams,fixparams=fixparams,verbose=verbose)

    # Put all of the spectra into a large 1D array
    ntotpix = 0
    for s in speclist:
        ntotpix += s.npix*s.norder
    wave = np.zeros(ntotpix)
    flux = np.zeros(ntotpix)
    err = np.zeros(ntotpix)
    cnt = 0
    for i in range(nspec):
        spec1 = speclist[i]
        npx = spec1.npix*spec1.norder
        wave[cnt:cnt+npx] = spec1.wave.T.flatten()
        flux[cnt:cnt+npx] = spec1.flux.T.flatten()
        err[cnt:cnt+npx] = spec1.err.T.flatten()
        cnt += npx

    # We are fitting nfitparams stellar parameters and Nspec relative RVs    
    func,jac = spfitter.model,spfitter.jac
    if contorder is not None:
        func,jac = add_polycontinuum(func,jac,speclist,contorder)
    lspars, lscov = curve_fit(func, wave, flux, sigma=err, p0=initpar, bounds=bounds, jac=jac)
  
    # If it hits a boundary then the solution won't chance much compared to initpar
    # setting absolute_sigma=True gives crazy low lsperror values
    lsperror = np.sqrt(np.diag(lscov))

    if verbose is True:
        print('Least Squares labels and RVs:')
        parnames = fitparams.copy()+list('RV'+np.char.array((np.arange(nspec)+1).astype(str)))
        printpars(lspars,lsperror,names=parnames)
    lsmodel = func(wave,*lspars)
    lschisq = np.sqrt(np.sum(((flux-lsmodel)/err)**2)/len(lsmodel))
    if verbose is True: print('chisq = %5.2f' % lschisq)

    # Put it into the output structure
    dtype = np.dtype([('pars',float,npar),('parerr',float,npar),('parcov',float,(npar,npar)),('chisq',float)])
    out = np.zeros(1,dtype=dtype)
    out['pars'] = lspars
    out['parerr'] = lsperror
    out['parcov'] = lscov
    out['chisq'] = lschisq
    
    return out, lsmodel


def jointfit_payne(speclist,model=None,fitparams=None,fixparams={},mcmc=False,snrcut=10.0,
                   saveplot=False,verbose=False,outdir=None,nthreads=None,
                   notweak=False,tpoly=False,tpolyorder=3,maxvel=1000.0):
    """
    This fits a Payne model to multiple spectra of the same star.

    Parameters
    ----------
    speclist : Spec1D object
         The observed spectrum to match.
    model : Payne model, optional
         Payne model to use.  The default is to load the Payne model
         in the data/ directory and use those.
    fitparams : list of labels, optional
         List of Payne parameter/label names to fit (excluding RV). Optional.
         The default values are ['TEFF','LOGG','FE_H','ALPHA_H'].
    fixparams : dict, optional
         Dictionary of parameters to hold fixed.
    mcmc : bool, optional
         Run Markov Chain Monte Carlo (MCMC) to get improved parameter uncertainties.
         This is only run the individual spectra are being fit.
         This is False by default.
    snrcut : int, optional
         S/N cut to fit individual spectra in the first step.  The default is snrcut=10.
    saveplot : bool, optional
         Save output plots.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    outdir : str, optional
         The directory for output files.  The default is to use the current directory.
    nthreads : int, optional
         The number of threads to use.  By default the number of threads is not limited.
    notweak : boolean, optional
         Don't tweak the observed continuum using the model.  Default is False.
    tpoly : boolean, optional
         Use a low-order polynomial fit for continuum tweaking.  Default is False,
           it uses Gaussian smoothing instead.
    tpolyorder : int, optional
         Polynomial order to use for continuum tweaking if tpoly=True.
           Default is 3 (cubic).
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.

    Returns
    -------
    sumstr : numpy structured array
         Summary catalog of final best-fit values.
    final : 
         Final best-fit values for each individual spectrum.
    bmodel : List of Spec1D object
         List of best-fitting model spectra.
    specmlist : list of Spec1D object
         List of the observed spectrua with discrepant and outlier pixels masked.

    Raises
    ------
    ValueError
         If none of the spectra can be used.  If all individual fits fail, the error of the
         last one is raised.

    Notes
    -----
    If the individual fit of a spectrum fails, there is a warning and the spectrum is only used
    in the joint fit, like one below the S/N cut.  Spectra with almost no good pixels are left
    out.  Their results are NaN and their models None.

    Example
    -------

    .. code-block:: python

         sumstr, final, bmodel, specmlist = jointfit_payne(speclist)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    nspec = len(speclist)
    t0 = time.time()

    # Set threads
    if nthreads is not None:
        os.environ["OMP_NUM_THREADS"] = str(nthreads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(nthreads)
        os.environ["MKL_NUM_THREADS"] = str(nthreads)
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(nthreads)
        os.environ["NUMEXPR_NUM_THREADS"] = str(nthreads)    
    
    # If list of filenames input, then load them

    # Load the Payne model
    #---------------------
    if model is None: model = payne.load_models()
    
    # Fitting parameters, excluding RV
    if fitparams is None:
        fitparams = ['TEFF','LOGG','FE_H','ALPHA_H']
    # Check the labels against the Payne model labels
    fitparams = payne.check_params(model,fitparams)
    if len(fixparams)>0:
        fixparams = payne.check_params(model,fixparams)
    if verbose: print('Fitting: '+', '.join(fitparams))
    # Make sure RV is excluded, that is handled separately
    fitparams = np.char.array(fitparams)
    fitparams = list(fitparams[np.char.array(fitparams).upper().find('RV')==-1])
    nfitparams = len(fitparams)
    nfixparams = len(fixparams)

    if verbose: print('Jointly fitting Payne model to '+str(nspec)+' spectra with parameters: '+
                      ', '.join(fitparams)+' and RV for each spectrum')
    
    # Creating catalog of info on each spectrum
    dtlist = [('filename',str,300),('snr',float),('vhelio',float),('vrel',float),('vrelerr',float)]
    for k in range(nfitparams):
        name = fitparams[k].lower()
        dtlist += [(name,np.float32),(name+'err',np.float32)]
    dtlist += [('chisq',float),('bc',float)]+[(n,float) for n in CCF_COLUMNS]
    dt = np.dtype(dtlist)
    info = np.zeros(nspec,dtype=dt)
    for n in dt.names: info[n] = np.nan
    for i,s in enumerate(speclist):
        info['filename'][i] = s.filename
        info['snr'][i] = s.snr

    # Make sure some spectra pass the S/N cut
    hisnr, nhisnr = dln.where(info['snr']>snrcut)
    if nhisnr < np.ceil(0.25*nspec):
        snr = np.flip(np.sort(np.nan_to_num(info['snr'])))
        snrcut = snr[np.minimum(np.maximum(int(np.ceil(0.25*nspec)),4),nspec-1)]
        if verbose is True:
            print('Lowering S/N cut to %5.1f so at least 25%% of the spectra pass the cut' % snrcut)
        
    # Step 1) Loop through each spectrum and run fit()
    if verbose is True: print('Step #1: Fitting the individual spectra')
    specmlist = []
    modlist = []
    good = []          # spectra that can be used
    error,nfitted = None,0
    for i in range(len(speclist)):
        spec = speclist[i].copy()
        if verbose is True:
            print('Fitting spectrum '+str(i+1))
            print(speclist[i].filename)
        # Spectra without data cannot be used at all
        try:
            sp,bc = prepare_visit(speclist[i])
        except Exception as e:
            warnings.warn('Leaving out spectrum %d (%s): %s' % (i+1,speclist[i].filename,e),RuntimeWarning)
            continue
        good.append(i)
        # Only do this for spectra with S/N>10 or 15
        fitted = False
        if spec.snr>snrcut:
            # Save the plot, figure the output figure filename
            figfile = None
            if saveplot is True:
                fdir, base, ext = utils.splitfilename(speclist[i].filename)
                figfile = base+'_dopfit.png'
                if outdir is not None: figfile = outdir+'/'+figfile
                if (outdir is None) & (fdir != ''): figfile = fdir+'/'+figfile
            # Fit the spectrum
            try:
                fitparams1 = fitparams+['RV']  # make sure to fit the RV
                out, bmodel, specm = fit_payne(spec,model=model,fitparams=fitparams1,fixparams=fixparams,
                                               verbose=verbose,mcmc=mcmc,figfile=figfile,
                                               notweak=notweak,tpoly=tpoly,tpolyorder=tpolyorder,
                                               maxvel=maxvel)
                # Save the "prepared" DopplerPayneModel object, but don't
                # copy the original data (~200MB).
                pmodel = model.copy()  # points to original data
                pmodel.prepare(specm)   # Now prepare the model
                modlist.append(pmodel)
                specmlist.append(specm.copy())
                info['vhelio'][i] = out['vhelio'][0]
                info['vrel'][i] = out['vrel'][0]
                info['vrelerr'][i] = out['vrelerr'][0]
                for k in range(nfitparams):                
                    name = fitparams[k].lower()
                    info[name][i] = out[name][0]
                    info[name+'err'][i] = out[name+'err'][0]
                info['chisq'][i] = out['chisq'][0]
                info['bc'][i] = out['bc'][0]
                fitted = True
                nfitted += 1
            except Exception as e:
                error = e
                warnings.warn('The fit of spectrum %d (%s) failed: %s.  It is only used in the joint fit' %
                              (i+1,speclist[i].filename,e),RuntimeWarning)
        elif verbose is True:
            print('Skipping: S/N=%6.1f below threshold of %6.1f.  Loading spectrum and preparing models.' % (spec.snr,snrcut))
        if not fitted:
            # Save the "prepared" DopplerPayneModel object, but don't
            # copy the original data (~200MB).
            pmodel = model.copy()   # points to original data
            pmodel.prepare(sp)   # Now prepare the model
            modlist.append(pmodel)
            specmlist.append(sp)
            # at least need BC
            info['bc'][i] = bc
        if verbose is True: print(' ')
    if len(good)==0:
        raise ValueError('None of the spectra can be used')
    # If all fits fail then the problem is not a single bad spectrum
    if error is not None and nfitted==0:
        raise error
    # Continue with the good spectra.  The others are added to the output at the end
    allspec,allinfo = speclist,info
    speclist,info = [allspec[i] for i in good],info[good]
    nspec = len(good)

    # Step 2) Find weighted mean labels
    if verbose is True: print('Step #2: Getting weighted mean labels')
    gd, ngd = dln.where(np.isfinite(info['chisq']))
    if ngd>0:
        pars = list(np.char.array(fitparams).lower())+['vhelio']
        parerr = list(np.char.array(fitparams).lower()+'err')+['vrelerr']
        wtpars = np.zeros(len(pars),float)
        for i in range(len(pars)):
            p = info[pars[i]][gd]
            perr = info[parerr[i]][gd]            
            gdp,ngdp,bdp,nbdp = dln.where(perr > 0.0,comp=True)
            # Weighted by 1/perr^2
            if ngdp>0:
                if (nbdp>0): perr[bdp] = np.max(perr[gdp])*2
                mnp = dln.wtmean(p,perr)
                wtpars[i] = mnp
            # Unweighted
            else:
                wtpars[i] = np.mean(p)
        if verbose is True:
            print('Initial weighted parameters are:')
            printpars(wtpars,names=np.char.array(pars).upper())
    else:
        wtpars = np.zeros(nfitparams+1,float)
        wtpars = make_payne_initlabels(fitparams+['RV'])
        if verbose is True:
            print('No good fits.  Using these as intial guesses:')
            printpars(wtpars)
            
    # Make initial guesses for all the parameters, nfitparams labels and Nspec relative RVs
    initpar1 = np.zeros(nfitparams+nspec,float)
    initpar1[0:nfitparams] = wtpars[0:nfitparams]
    # the default is to use mean vhelio + BC for all visit spectra
    initpar1[nfitparams:] = wtpars[nfitparams]-info['bc']  # vhelio = vrel + BC
    # Use the Vrel values from the initial fitting if they are accurate enough
    gdinit,ngdinit = dln.where(np.isfinite(info['vrel']) & (info['snr']>5))
    if ngdinit>0:
        initpar1[nfitparams+gdinit] = info['vrel'][gdinit]

    
    # Step 3) Refit all spectra simultaneous fitting stellar parameters and RVs
    if verbose is True:
        print(' ')
        print('Step #3: Fitting all spectra simultaneously')
    # Correct the continuum of the spectra without an individual fit, and of hot stars
    def startmodel(i):
        """Model of the mean parameters for one spectrum."""
        pars = dict(zip(fitparams+['RV'],list(initpar1[:nfitparams])+[initpar1[nfitparams+i]])) | fixparams
        return modlist[i](modlist[i].mklabels(pars))
    startteff = dict(zip(fitparams,wtpars)).get('TEFF',fixparams.get('TEFF',0.0))
    specmlist,contorder = joint_continuum(speclist,specmlist,np.isfinite(info['chisq']),startteff,startmodel,
                                          tweak=not notweak,usepoly=tpoly,polyorder=tpolyorder,verbose=verbose)
    out1, fmodels1 = multifit_lsq_payne(specmlist,modlist,fitparams=fitparams,
                                        fixparams=fixparams,initpar=initpar1,
                                        maxvel=maxvel,contorder=contorder)
    stelpars1 = out1['pars'][0,0:nfitparams]
    stelparerr1 = out1['parerr'][0,0:nfitparams]
    vrel1 = out1['pars'][0,nfitparams:]
    vrelerr1 = out1['parerr'][0,nfitparams:]
    vhelio1 = vrel1+info['bc']
    medvhelio1 = np.median(vhelio1)
    vscatter1 = dln.mad(vhelio1)
    verr1 = vscatter1/np.sqrt(nspec)
    if verbose is True:
        print('Parameters:')
        printpars(stelpars1,names=fitparams)
        print('Vhelio = %6.2f +/- %5.2f km/s' % (medvhelio1,verr1))
        print('Vscatter =  %6.3f km/s' % vscatter1)
        print('Vhelio values = ',vhelio1)

        
    # Step 4) Tweak continua and remove outlies
    if verbose is True:
        print(' ')
        print('Step #4: Tweaking continuum and masking outliers')
    if notweak is False:
        for i,spm in enumerate(specmlist):
            # Create parameter list that includes RV at the end
            params1 = list(stelpars1)+[vrel1[i]]
            paramnames1 = fitparams+['RV']
            parinput1 = dict(zip(paramnames1,params1)) | fixparams
            model1 = modlist[i]
            labels1 = model1.mklabels(parinput1)
            bestm = model1(labels1)
            # The polynomial continuum of hot stars is part of the fit
            if contorder is not None:
                specmlist[i] = mask_flattened(spm,bestm,contorder,verbose=verbose)
                continue
            # Tweak the continuum normalization
            spm = tweakcontinuum(spm,bestm,usepoly=tpoly,polyorder=tpolyorder)
            # Mask out very discrepant pixels when compared to the best-fit model
            spm = utils.maskdiscrepant(spm,bestm,verbose=verbose)
            specmlist[i] = spm.copy()
    else:
        if verbose: print('Skipping tweaking')
        
    # Step 5) refit all spectra simultaneous fitting stellar parameters and RVs
    if verbose is True:
        print(' ')
        print('Step #5: Re-fitting all spectra simultaneously')

    # Initial guesses for all the parameters, nfitparams stellar parameters and Nspec relative RVs
    initpar2 = out1['pars'][0]
    out2, fmodels2 = multifit_lsq_payne(specmlist,modlist,fitparams=fitparams,
                                        fixparams=fixparams,initpar=initpar2,
                                        maxvel=maxvel,contorder=contorder)
    stelpars2 = out2['pars'][0,0:nfitparams]
    stelparerr2 = out2['parerr'][0,0:nfitparams]
    vrel2 = out2['pars'][0,nfitparams:]
    vrelerr2 = out2['parerr'][0,nfitparams:]
    vhelio2 = vrel2+info['bc']
    medvhelio2 = np.median(vhelio2)
    vscatter2 = dln.mad(vhelio2)
    verr2 = vscatter2/np.sqrt(nspec)
    if verbose is True:
        print('Final parameters:')
        printpars(stelpars2,names=fitparams)
        print('Vhelio = %6.2f +/- %5.2f km/s' % (medvhelio2,verr2))
        print('Vscatter =  %6.3f km/s' % vscatter2)
        print('Vhelio values = ',vhelio2)
        
    # Final output structure, one element per spectrum
    final = info.copy()
    for k in range(nfitparams):                
        name = fitparams[k].lower()
        final[name] = stelpars2[k]
        final[name+'err'] = stelparerr2[k]
    final['vrel'] = vrel2
    final['vrelerr'] = vrelerr2
    final['vhelio'] = vhelio2
    bmodel = []
    totchisq = 0.0
    totnpix = 0
    for i in range(nspec):
        # Create parameter list that includes RV at the end
        params1 = list(stelpars2)+[vrel2[i]]
        paramnames1 = fitparams+['RV']
        parinput1 = dict(zip(paramnames1,params1)) | fixparams
        model1 = modlist[i]
        labels1 = model1.mklabels(parinput1)
        m = model1(labels1)
        sp1 = specmlist[i]
        if contorder is not None:
            sp1 = specmlist[i] = apply_polycontinuum(sp1,m,contorder)
        chisq = np.sqrt(np.sum(((sp1.flux-m.flux)/sp1.err)**2)/(sp1.npix*sp1.norder))
        totchisq += np.sum(((sp1.flux-m.flux)/sp1.err)**2)
        totnpix += sp1.npix*sp1.norder
        final['chisq'][i] = chisq
        bmodel.append(m)
        # Cross-correlation with the best-fitting model
        ccf = final_ccf(specmlist[i],m,rv=final['vrel'][i])
        for n in CCF_COLUMNS: final[n][i] = ccf[n][0]
    totchisq = np.sqrt(totchisq/totnpix)
    
    # Average values
    sumdtlist = [('medsnr',float),('totsnr',float),('vhelio',float),('vscatter',float),('verr',float)]
    for k in range(nfitparams):
        name = fitparams[k].lower()
        sumdtlist += [(name,np.float32),(name+'err',np.float32)]
    sumdtlist += [('chisq',float)]
    sumdt = np.dtype(sumdtlist)
    sumstr = np.zeros(1,dtype=sumdt)
    sumstr['medsnr'] = np.median(info['snr'])
    sumstr['totsnr'] = np.sqrt(np.sum(info['snr']**2))
    sumstr['vhelio'] = medvhelio2
    sumstr['vscatter'] = vscatter2
    sumstr['verr'] = verr2
    for k in range(nfitparams):
        name = fitparams[k].lower()
        sumstr[name] = stelpars2[k]
        sumstr[name+'err'] = stelparerr2[k]
    sumstr['chisq'] = totchisq

    # Save the best-fitting plots
    if saveplot is True:
        if verbose is True:
            print('')
            print('Making best-fit plots for each spectrum')
        pdfnames = []
        specfiles = [s.filename for s in speclist]
        for i,f in enumerate(specfiles):
            # Figure the output figure filename
            fdir,base,ext = utils.splitfilename(speclist[i].filename)
            figname = base+'_dopjointfit.png'
            if outdir is not None: figname = outdir+'/'+figname
            if (outdir is None) & (fdir != ''): figname = fdir+'/'+figname
            # Make the plot
            spec = speclist[i]
            specm = specmlist[i]
            fmodel = bmodel[i]
            fout = final[i]
            # Apply continuum tweak to original spectrum as well
            orig = spec.copy()
            if orig.normalized is False: orig.normalize()
            cratio = specm.cont/orig.cont
            orig.flux /= cratio
            orig.err /= cratio
            orig.cont *= cratio
            annotlabels = np.char.array(fitparams+['RV']).lower()
            annotlabels[-1] = 'vrel'
            specfigure(figname,specm,fmodel,fout,original=orig,verbose=True,
                       ispayne=True,annotlabels=annotlabels)
            # Make a PDF version that we will combine at the end
            fignamepdf = figname.replace('.png','.pdf')
            specfigure(fignamepdf,specm,fmodel,fout,original=orig,verbose=False,
                       ispayne=True,annotlabels=annotlabels)
            pdfnames.append(fignamepdf)
        # Combine the PDFs into one
        fdir,base,ext = utils.splitfilename(specfiles[0])
        combname = base+'_dopjointfit_comb.pdf'  # png
        if outdir is not None: combname = outdir+'/'+combname
        if (outdir is None) & (fdir != ''): combname = fdir+'/'+combname
        if os.path.exists(combname): os.remove(combname)
        cmd = ['gs','-dBATCH','-dNOPAUSE','-q','-sDEVICE=pdfwrite','-sOutputFile='+combname]
        cmd = cmd+pdfnames
        try:
            out = subprocess.call(cmd,stderr=subprocess.STDOUT,shell=False)
            if verbose: print('Combined plots saved to '+combname)
        except subprocess.CalledProcessError:
            raise Exception("Could not combine PDFs with ghostscript")
        # Delete individual PDFs
        for fp in pdfnames: os.remove(fp)

  
    # How long did this take
    if verbose is True: print('dt = %5.2f sec.' % (time.time()-t0))

    final,bmodel,specmlist = restore_visits(allinfo,good,final,bmodel,specmlist,allspec)

    return sumstr, final, bmodel, specmlist


######################### CANNON PROGRAMS ###########################


   
def emcee_lnlike_cannon(theta, x, y, yerr, models, spec):
    """
    This helper function calculates the log likelihood for the MCMC portion of fit().
    
    Parameters
    ----------
    theta : array
      Input parameters [teff, logg, feh, rv].
    x : array
      Array of x-values for y.  Not really used.
    y : array
       Observed flux array.
    yerr : array
        Uncertainties in the observed flux.
    models : list of Cannon models
        List of Cannon models to use
    spec : Spec1D
        The observed spectrum.  Needed to run cannon.model_spectrum().

    Outputs
    -------
    lnlike : float
         The log likelihood value.

    """
    #m = cannon.model_spectrum(models,spec,teff=theta[0],logg=theta[1],feh=theta[2],rv=theta[3])
    m = models(teff=theta[0],logg=theta[1],feh=theta[2],rv=theta[3])    
    inv_sigma2 = 1.0/yerr**2
    return -0.5*(np.sum((y-m.flux.flatten())**2*inv_sigma2))


def emcee_lnprior_cannon(theta, models):
    """
    This helper function calculates the log prior for the MCMC portion of fit().
    It's a flat/uniform prior across the stellar parameter space covered by the
    Cannon models.
    
    Parameters
    ----------
    theta : array
      Input parameters [teff, logg, feh, rv].
    models : list of Cannon models
        List of Cannon models to use

    Outputs
    -------
    lnprior : float
         The log prior value.

    """
    for m in models:
        inside = True
        for i in range(3):
            inside &= (theta[i]>=m.ranges[i,0]) & (theta[i]<=m.ranges[i,1])
        inside &= (np.abs(theta[3]) <= 1000)
        if inside:
            return 0.0
    return -np.inf


def emcee_lnprob_cannon(theta, x, y, yerr, models, spec):
    """
    This helper function calculates the log probability for the MCMC portion of fit().
    
    Parameters
    ----------
    theta : array
      Input parameters [teff, logg, feh, rv].
    x : array
      Array of x-values for y.  Not really used.
    y : array
       Observed flux array.
    yerr : array
        Uncertainties in the observed flux.
    models : list of Cannon models
        List of Cannon models to use
    spec : Spec1D
        The observed spectrum.  Needed to run cannon.model_spectrum().

    Outputs
    -------
    lnprob : float
         The log probability value, which is the sum of the log prior and the
         log likelihood.

    """
    lp = emcee_lnprior_cannon(theta,models)
    if not np.isfinite(lp):
        return -np.inf
    return lp + emcee_lnlike_cannon(theta, x, y, yerr, models, spec)


def default_xcorr_samples_cannon():
    """
    Default sparse label sampling for the initial Cannon cross-correlation.

    Cool stars are sampled at two metallicities so that metal-poor
    (weak-lined) stars are not matched to hot-star templates.

    Returns
    -------
    samples : numpy structured array
        Label values with columns "teff" (K), "logg" (dex) and "feh" (dex),
        one row per template.

    Example
    -------
    .. code-block:: python

         samples = default_xcorr_samples_cannon()

    """
    cool = [(3500.0,4.8), (4000.0,4.8), (5000.0,4.6), (6000.0,4.4), (7000.0,4.2),
            (3500.0,0.5), (4300.0,1.0), (4700.0,2.0), (5200.0,3.0)]
    hot = [(9000.0,4.0), (12000.0,4.0), (15000.0,4.0), (25000.0,4.0), (35000.0,4.0)]
    rows = [(t,g,feh) for feh in [-0.5,-2.0] for t,g in cool]
    rows += [(t,g,0.0) for t,g in hot]
    dt = np.dtype([('teff',float),('logg',float),('feh',float)])
    samples = np.zeros(len(rows),dtype=dt)
    for i,r in enumerate(rows):
        samples[i] = r
    return samples


def fit_xcorrgrid_cannon(spec,models=None,samples=None,verbose=False,maxvel=1000.0,returngrid=False):
    """
    Fit spectrum using cross-correlation with models sampled in the parameter space.
    
    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum to match.
    models : list of Cannon models, optional
         A list of Cannon models to use.  The default is to load all of the Cannon
         models in the data/ directory and use those.
    samples : numpy structured array, optional
         Catalog of teff/logg/feh parameters to use when sampling the parameter space.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    maxvel : float, optional
         The maximum velocity to probe in the cross-correlation.  The default is 1000 km/s.
    returngrid : bool, optional
         Also return the results of all samples.  This is False by default.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    bmodel : Spec1D object
         The best-fitting Cannon model spectrum (as Spec1D object).
    grid : numpy structured array
         The results of all samples, only if returngrid=True.  `chisq` is infinite for
         samples outside of the model ranges.

    Example
    -------

    .. code-block:: python

         out, bmodel = fit_xcorrgrid_cannon(spec)


    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    # Check that the samples input has the right columns
    if samples is not None:
        for n in ['teff','logg','feh']:
            try:
                dum = samples[n]
            except:
                raise ValueError(n+' not found in input SAMPLES')
            
    # Step 1: Prepare the spectrum
    #-----------------------------
    # normalize and mask spectrum
    spec = utils.specprep(spec)

    # Step 2: Load and prepare the Cannon models
    #-------------------------------------------
    if models is None:
        models = cannon.models.copy()
        models.prepare(spec)
    
    # Step 3: put on logarithmic wavelength grid
    #-------------------------------------------
    wavelog = utils.make_logwave_scale(spec.wave,vel=0.0)  # get new wavelength solution
    obs = spec.interp(wavelog)
    # The LSF information will not be correct if using Gauss-Hermite, it uses a Gaussian approximation
    # it's okay because the "models" are prepared for the original spectra (above)
    
    # Step 4: get initial RV using cross-correlation with rough sampling of Teff/logg parameter space
    #------------------------------------------------------------------------------------------------
    dwlog = np.median(dln.slope(np.log10(wavelog)))
    # vrel = ( 10**(xshift*dwlog)-1 )*cspeed
    maxlag = int(np.ceil(np.log10(1+maxvel/cspeed)/dwlog))
    maxlag = np.maximum(maxlag,50)
    if samples is None:
        samples = default_xcorr_samples_cannon()
    outdtype = np.dtype([('xshift',np.float32),('vrel',np.float32),('vrelerr',np.float32),('ccpeak',np.float32),('ccpfwhm',np.float32),
                         ('chisq',np.float32),('teff',np.float32),('logg',np.float32),('feh',np.float32)])
    outstr = np.zeros(len(samples),dtype=outdtype)
    outstr['chisq'] = np.inf
    if verbose is True: print('TEFF    LOGG     FEH    VREL   CCPEAK    CHISQ')
    for i in range(len(samples)):
        pars = [samples['teff'][i],samples['logg'][i],samples['feh'][i]]
        m = models(pars,rv=0,wave=wavelog)
        if m is None: continue   # outside the model ranges
        outstr1 = specxcorr(m.wave,m.flux,obs.flux,obs.err,maxlag)
        if verbose is True:
            print('%7.2f  %5.2f  %5.2f  %5.2f  %5.2f  %5.2f' % (pars[0],pars[1],pars[2],outstr1['vrel'][0],outstr1['ccpeak'][0],outstr1['chisq'][0]))
        for n in ['xshift','vrel','vrelerr','ccpeak','ccpfwhm','chisq']: outstr[n][i] = outstr1[n][0]
        outstr['teff'][i] = pars[0]
        outstr['logg'][i] = pars[1]
        outstr['feh'][i] = pars[2]
    # Get best fit
    bestind = np.argmin(outstr['chisq'])    
    beststr = outstr[bestind]
    bestmodel = models(teff=beststr['teff'],logg=beststr['logg'],feh=beststr['feh'],rv=beststr['vrel'])
    
    if verbose is True:
        print('Initial RV fit:')
        printpars([beststr['teff'],beststr['logg'],beststr['feh'],beststr['vrel']],[None,None,None,beststr['vrelerr']])

    if returngrid:
        return beststr, bestmodel, outstr
    return beststr, bestmodel


def fit_lsq_cannon(spec,models=None,initpar=None,fehprior=None,verbose=False,tol=1e-8,
                   maxvel=1000.0,contorder=None):
    """
    Least Squares fitting with forward modeling of the spectrum.
    
    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum to match.
    models : list of Cannon models, optional
         A list of Cannon models to use.  The default is to load all of the Cannon
         models in the data/ directory and use those.
    initpar : numpy array, optional
         Initial estimate for [teff, logg, feh, RV], optional.
    fehprior : list/tuple, optional
         Gaussian prior on [Fe/H] as (mean, sigma).  Used for hot stars,
         where [Fe/H] is poorly constrained and degenerate with the RV.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    tol : float, optional
         Relative tolerance at which the fit stops.  Default is 1e-8.
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.
    contorder : int, optional
         Multiply the model by a polynomial continuum of this order that is solved for each
           model.  See PolyContinuum.  By default the spectrum has to be normalized already.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    bmodel : Spec1D object
         The best-fitting Cannon model spectrum (as Spec1D object).

    Example
    -------

    .. code-block:: python

         out, bmodel = fit_lsq_cannon(spec)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    # Prepare the spectrum
    #-----------------------------
    # normalize and mask spectrum
    if spec.normalized is False:
        spec = utils.specprep(spec)

    # Load and prepare the Cannon models
    #-------------------------------------------
    if models is None:
        models = cannon.models.copy()
        models.prepare(spec)
    
    # Get initial estimates
    if initpar is None:
        initpar = np.array([6000.0, 2.5, -0.5, 0.0])
    initpar = np.array(initpar).flatten()
    
    # Calculate the bounds
    lbounds = np.zeros(4,float)+1e5
    ubounds = np.zeros(4,float)-1e5
    for p in models:
        lbounds[0:3] = np.minimum(lbounds[0:3],np.min(p.ranges,axis=1))
        ubounds[0:3] = np.maximum(ubounds[0:3],np.max(p.ranges,axis=1))
    lbounds[3],ubounds[3] = velocity_range(maxvel)
    bounds = (lbounds, ubounds)

    # Make sure RV is in the boundaries
    margin = np.minimum(1.0,0.1*(ubounds[3]-lbounds[3]))
    initpar[3] = dln.limit(initpar[3],lbounds[3]+margin,ubounds[3]-margin)
    
    if contorder is not None: poly = PolyContinuum(spec,contorder)

    # function to use with curve_fit
    def spec_interp(x,teff,logg,feh,rv):
        """
        Interpolated model fluxes for the spectrum, in the form curve_fit needs.

        The "models", "spec" and "fehprior" variables come from the enclosing
        function.

        Parameters
        ----------
        x : numpy array
            Wavelengths.  Not used, but required by curve_fit.
        teff : float
            Effective temperature (K).
        logg : float
            Surface gravity (dex).
        feh : float
            Metallicity, [Fe/H] (dex).
        rv : float
            Radial velocity (km/s).

        Returns
        -------
        flux : numpy array
            Flattened model fluxes, with [Fe/H] appended if there is a prior.
        """
        m = models(teff=teff,logg=logg,feh=feh,rv=rv)
        if m is None:
            flux = np.zeros(spec.flux.size,float)+1e30
        elif contorder is not None:
            flux = (m.flux*poly.solve(m.flux)).flatten()
        else:
            flux = m.flux.flatten()
        # The [Fe/H] prior is added as one extra "data point"
        if fehprior is not None:
            flux = np.append(flux,feh)
        return flux

    # Data arrays
    xdata = spec.wave.flatten()
    ydata = spec.flux.flatten()
    sigma = spec.err.flatten()
    if fehprior is not None:
        xdata = np.append(xdata,0.0)
        ydata = np.append(ydata,fehprior[0])
        sigma = np.append(sigma,fehprior[1])
        initpar[2] = dln.limit(initpar[2],fehprior[0]-2*fehprior[1],fehprior[0]+2*fehprior[1])
    
    # Use curve_fit
    # diff_step sets the finite-difference step (relative, with a floor of 1 in |x|).
    # The scipy default (~1e-8) is below the precision of the model fluxes and
    # gives noisy derivatives that make the fit stall.
    lspars, lscov = curve_fit(spec_interp, xdata, ydata, sigma=sigma,
                              p0=initpar, bounds=bounds, diff_step=1e-4,
                              ftol=tol, xtol=tol, gtol=1e-8)
    # If it hits a boundary then the solution won't change much compared to initpar
    # setting absolute_sigma=True gives crazy low lsperror values
    lsperror = np.sqrt(np.diag(lscov))
    
    if verbose is True:
        print('Least Squares RV and stellar parameters:')
        printpars(lspars)
    lsmodel = models(teff=lspars[0],logg=lspars[1],feh=lspars[2],rv=lspars[3])
    bestflux = lsmodel.flux if contorder is None else lsmodel.flux*poly.solve(lsmodel.flux)
    lschisq = np.sqrt(np.sum(((spec.flux-bestflux)/spec.err)**2)/(spec.npix*spec.norder))
    if verbose is True: print('chisq = %5.2f' % lschisq)

    # Put it into the output structure
    dtype = np.dtype([('pars',float,4),('parerr',float,4),('parcov',float,(4,4)),('chisq',float)])
    out = np.zeros(1,dtype=dtype)
    out['pars'] = lspars
    out['parerr'] = lsperror
    out['parcov'] = lscov
    out['chisq'] = lschisq
    
    return out, lsmodel


def fit_multistart_cannon(spec,models,starts,hotteff=8500.0,hotfehprior=(0.0,0.3),tweak=True,
                          usepoly=False,polyorder=3,prior=True,verbose=False,maxvel=1000.0,hotcont=True):
    """
    Least-squares Cannon fits from several starting points.  The best solution is kept.

    Weak-lined, metal-poor stars can look like hot stars at a low S/N, so a single fit can
    end in a local minimum with a wrong temperature and RV.

    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum to match, normalized.
    models : DopplerCannonModelSet
         Cannon models, prepared for this spectrum.
    starts : list of dict
         Initial estimates of TEFF, LOGG, FE_H and RV for each fit.
    hotteff : float, optional
         Fits that start at or above this Teff (K) get a Gaussian prior on [Fe/H].
         Default is 8500 K.
    hotfehprior : tuple, optional
         The (mean, sigma) of the hot-star [Fe/H] prior.  Default is (0.0, 0.3).
    tweak : bool, optional
         Tweak the continuum with the solutions and mask discrepant pixels.  This is
         True by default.
    usepoly : bool, optional
         Use a polynomial to tweak the continuum.  See tweakcontinuum().  Default is False.
    polyorder : int, optional
         Order of the polynomial.  Default is 3.
    prior : bool, optional
         Use the weak prior of solution_penalty() to choose the best solution.  Default is True.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.
    hotcont : bool, optional
         Fit hot stars with a polynomial continuum.  See fit_multistart().  Default is True.

    Returns
    -------
    out : numpy structured array
         Output of fit_lsq_cannon() for the best solution.
    bmodel : Spec1D object
         The best-fitting Cannon model spectrum.
    specm : Spec1D object
         The spectrum that was fitted last, with the tweaked continuum and mask.

    Raises
    ------
    RuntimeError
         If none of the fits converged.

    Notes
    -----
    See fit_multistart() for how the best solution is chosen.  The [Fe/H] prior is not part of
    the `chisq` that is compared.

    Example
    -------

    .. code-block:: python

         out, bmodel, specm = fit_multistart_cannon(spec,models,[{'TEFF':5000,'LOGG':2.5,'FE_H':-2.0,'RV':10.0},
                                                                 {'TEFF':9000,'LOGG':4.0,'FE_H':0.0,'RV':12.0}])

    """
    names = ['TEFF','LOGG','FE_H','RV']

    def lsqfit(fitspec,initpar,tol,contorder=None):
        """Run fit_lsq_cannon(), with the [Fe/H] prior for hot stars.  See fit_multistart()."""
        # Hot stars: few metal lines, so [Fe/H] is degenerate with the RV.
        #  Use a Gaussian prior on [Fe/H] (young disk population).
        fehprior = hotfehprior if initpar['TEFF'] >= hotteff else None
        return fit_lsq_cannon(fitspec,models,initpar=[initpar[n] for n in names],
                              fehprior=fehprior,verbose=verbose,tol=tol,maxvel=maxvel,contorder=contorder)

    return fit_multistart(spec,starts,lsqfit,
                          startmodel=lambda p: models(teff=p['TEFF'],logg=p['LOGG'],feh=p['FE_H'],rv=p['RV']),
                          getpars=lambda out: dict(zip(names,out['pars'][0])),
                          tweak=tweak,usepoly=usepoly,polyorder=polyorder,prior=prior,verbose=verbose,
                          hotcont=hotcont)


def fit_mcmc_cannon(spec,models=None,initpar=None,steps=100,cornername=None,verbose=False):
    """
    Fit the spectrum with MCMC.
    
    Parameters
    ----------
    spec : Spec1D object
         The observed spectrum to match.
    models : list of Cannon models, optional
         A list of Cannon models to use.  The default is to load all of the Cannon
         models in the data/ directory and use those.
    initpar : numpy array, optional
         Initial estimate for [teff, logg, feh, RV], optional.
    steps : int, optional
         Number of steps to use.  Default is 100.
    cornername : string, optional
         Output filename for the corner plot.  If a corner plot is requested, then the
         minimum number of steps used is 500.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    bmodel : Spec1D object
         The best-fitting Cannon model spectrum (as Spec1D object).

    Example
    -------

    .. code-block:: python

         out, bmodel = fit_mcmc(spec)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    # Prepare the spectrum
    #-----------------------------
    # normalize and mask spectrum
    if spec.normalized is False:
        spec = utils.specprep(spec)

    # Load and prepare the Cannon models
    #-------------------------------------------
    if models is None:
        models = cannon.models.copy()
        models.prepare(spec)

    # Initial estimates
    if initpar is None:
        initpar = [6000.0, 2.5, -0.5, 0.0]

    # Set up the MCMC sampler
    ndim, nwalkers = 4, 20
    delta = [initpar[0]*0.1, 0.1, 0.1, 0.2]
    pos = [initpar + delta*np.random.randn(ndim) for i in range(nwalkers)]
        
    sampler = emcee.EnsembleSampler(nwalkers, ndim, emcee_lnprob_cannon,
                                    args=(spec.wave.flatten(), spec.flux.flatten(), spec.err.flatten(), models, spec))

    if cornername is not None: steps=np.maximum(steps,500)  # at least 500 steps
    out = sampler.run_mcmc(pos, steps)

    samples = sampler.chain[:, int(steps/2):, :].reshape((-1, ndim))

    # Get the median and stddev values
    pars = np.zeros(ndim,float)
    parerr = np.zeros(ndim,float)
    if verbose is True: print('MCMC values:')
    names = ['Teff','logg','[Fe/H]','Vrel']
    for i in range(ndim):
        t=np.percentile(samples[:,i],[16,50,84])
        pars[i] = t[1]
        parerr[i] = (t[2]-t[0])*0.5
    if verbose is True: printpars(pars,parerr)
        
    # The maximum likelihood parameters
    bestind = np.unravel_index(np.argmax(sampler.lnprobability),sampler.lnprobability.shape)
    pars_ml = sampler.chain[bestind[0],bestind[1],:]

    mcmodel = models(teff=pars[0],logg=pars[1],feh=pars[2],rv=pars[3])
    mcchisq = np.sqrt(np.sum(((spec.flux-mcmodel.flux)/spec.err)**2)/(spec.npix*spec.norder))

    # Put it into the output structure
    dtype = np.dtype([('pars',float,4),('pars_ml',float,4),('parerr',float,4),('chisq',float)])
    out = np.zeros(1,dtype=dtype)
    out['pars'] = pars
    out['pars_ml'] = pars_ml    
    out['parerr'] = parerr
    out['chisq'] = mcchisq
    
    # Corner plot
    if cornername is not None:
        backend = matplotlib.rcParams['backend']        
        matplotlib.use('Agg')
        fig = corner.corner(samples, labels=["T$_eff$", r"$\log{g}$", "[Fe/H]", "Vrel"], truths=pars)
        plt.savefig(cornername)
        plt.close(fig)
        print('Corner plot saved to '+cornername)
        matplotlib.use(backend)  # back to the original backend
        
    return out,mcmodel


def fit_cannon(spectrum,models=None,estimates=None,verbose=False,mcmc=False,figfile=None,
               cornername=None,retpmodels=False,nthreads=None,notweak=False,tpoly=False,
               tpolyorder=3,hotteff=8500.0,hotfehprior=(0.0,0.3),nstarts=4,prior=True,
               maxvel=1000.0):
    """
    Fit the spectrum.  Find the best RV and stellar parameters using the Cannon models.

    Parameters
    ----------
    spectrum : Spec1D object
         The observed spectrum to match.
    models : list of Cannon models, optional
         A list of Cannon models to use.  The default is to load all of the Cannon
         models in the data/ directory and use those.
    estimates : dict, optional
         Dictionary of initial guesses.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    mcmc : bool, optional
         Run Markov Chain Monte Carlo (MCMC) to get improved parameter uncertainties.
         This is False by default.
    figfile : string, optional
         The filename for a diagnostic plot showing the observed spectrum, model
         spectrum and the best-fit parameters.
    cornername : string, optional
         The filename for a "corner" plot showing the posterior distributions from
         the MCMC run.
    retpmodels : bool, optional
         Return the prepared models.
    hotteff : float, optional
         Stars with an initial Teff at or above this value are treated as hot
           stars and get a Gaussian prior on [Fe/H].  Default is 8500 K.
           Set to np.inf to turn this off.
    hotfehprior : tuple, optional
         The (mean, sigma) of the hot-star [Fe/H] prior.  Default is (0.0, 0.3).
    nthreads : int, optional
         The number of threads to use.  By default the number of threads is not limited.
    notweak : boolean, optional
         Don't tweak the observed continuum using the model.  Default is False.
    tpoly : boolean, optional
         Use a low-order polynomial fit for continuum tweaking.  Default is False,
           it uses Gaussian smoothing instead.
    tpolyorder : int, optional
         Polynomial order to use for continuum tweaking if tpoly=True.
           Default is 3 (cubic).
    nstarts : int, optional
         Largest number of starting points for the least-squares fit, taken from the
           cross-correlation with models of different temperatures.  Default is 4.
           One more, for a metal-poor star, is added if needed.
    prior : bool, optional
         Prefer common stars (cooler than 10,000 K, and not very fast) if several solutions
           fit equally well.  See solution_penalty().  Default is True.
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    model : Spec1D object
         The best-fitting Cannon model spectrum (as Spec1D object).
    specm : Spec1D object
         The observed spectrum with discrepant and outlier pixels masked.
    pmodels : DopplerCannonModelSet
         The prepared Doppler Cannon models, only if retpmodels=True.

    Raises
    ------
    ValueError
         If the Cannon models do not cover the initial estimates.

    Example
    -------

    .. code-block:: python

         out, model = fit_cannon(spec)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    # Turn off the Cannon's info messages
    tclogger = logging.getLogger('thecannon.utils')
    tclogger.disabled = True

    # Set threads
    if nthreads is not None:
        os.environ["OMP_NUM_THREADS"] = str(nthreads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(nthreads)
        os.environ["MKL_NUM_THREADS"] = str(nthreads)
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(nthreads)
        os.environ["NUMEXPR_NUM_THREADS"] = str(nthreads)    
    
    t0 = time.time()

    if verbose: print('Fitting Cannon model to spectrum with parameters: '+', '.join(['Teff','logg','[Fe/H]','RV']))        
    
    # Make internal copy
    spec = spectrum.copy()
    
    # Step 1: Prepare the spectrum
    #-----------------------------
    # Normalize and mask the spectrum
    spec = utils.specprep(spec)         
    # Mask out any large positive outliers, e.g. badly subtracted sky lines
    specm = utils.maskoutliers(spec,verbose=verbose)
    
    # Step 2: Load and prepare the Cannon models
    #-------------------------------------------
    if models is None: models = cannon.models.copy()
    models.prepare(specm)
    ##  NOT interpolated onto the observed wavelength scale

    # Step 3: Get initial RV using cross-correlation with rough sampling of Teff/logg parameter space
    #------------------------------------------------------------------------------------------------
    doxcorr,uest = True,{}
    if estimates is not None:
        if verbose: print('Using input estimates: '+str(estimates))
        uest = {k.upper():estimates[k] for k in estimates.keys() if k.upper() in ['TEFF','LOGG','FE_H','RV']}
        doxcorr = len(uest)<4
    if doxcorr:
        def getmodel(s,wave):
            """Cannon template for find_starts()."""
            return models([s['teff'],s['logg'],s['feh']],rv=0,wave=wave)
        # Only one start if the temperature is known, and one velocity if the velocity is
        known = 'TEFF' in uest
        starts = find_starts(specm,getmodel,default_xcorr_samples_cannon(),nstarts=1 if known else nstarts,
                             nvelstarts=0 if 'RV' in uest or nstarts==1 else 4,
                             metalpoor=not known and nstarts>1,prior=prior,maxvel=maxvel,verbose=verbose)
    else:
        starts = [{}]
    # Input estimates replace the cross-correlation values
    for start in starts:
        start.update(uest)
        if models.get_best_model([start['TEFF'],start['LOGG'],start['FE_H']]) is None:
            raise ValueError('The Cannon models do not cover the initial estimates '
                             'Teff=%.0f, logg=%.2f, [Fe/H]=%.2f' % (start['TEFF'],start['LOGG'],start['FE_H']))

    # Step 4: Least Squares fitting with forward modeling
    #----------------------------------------------------
    # This also tweaks the continuum normalization and masks pixels that are very
    #  discrepant from the best-fit model
    lsout, lsmodel, specm = fit_multistart_cannon(specm,models,starts,hotteff=hotteff,hotfehprior=hotfehprior,
                                                  tweak=not notweak,usepoly=tpoly,polyorder=tpolyorder,prior=prior,
                                                  verbose=verbose,maxvel=maxvel)
    lspars = lsout['pars'][0]
    lsperror = lsout['parerr'][0]    
    
    # Step 5: Run fine grid in RV, forward modeling
    #----------------------------------------------
    # Grid centered on the least-squares RV, width set by the RV uncertainty
    # (previously by the RV value itself), and the minimum found with a
    # parabola so the result is not quantized to the grid spacing.
    gdpix = (specm.err < 1e20)
    ngdpix = np.sum(gdpix)
    def rvchisq(v):
        """
        Total chi-squared of the best-fit Cannon model at a given velocity.

        Parameters
        ----------
        v : float
            Radial velocity (km/s).

        Returns
        -------
        chisq : float
            Total chi-squared over the good pixels, or infinity if no model
            covers the labels.
        """
        m = models(teff=lspars[0],logg=lspars[1],feh=lspars[2],rv=v)
        if m is None: return np.inf
        return np.sum(((specm.flux[gdpix]-m.flux[gdpix])/specm.err[gdpix])**2)
    halfwidth = np.clip(10*np.nan_to_num(lsperror[3],nan=1.0),10.0,30.0)
    finerv,finerverr,finechisq,_,_ = fine_rv_grid(rvchisq,lspars[3],halfwidth=halfwidth)
    finerv = np.clip(finerv,*velocity_range(maxvel))
    finechisq = np.sqrt(finechisq/ngdpix)
    if verbose is True:
        print('Fine grid best RV = %5.2f +/- %5.2f km/s' % (finerv,finerverr))
        print('chisq = %5.2f' % finechisq)
    
    # Final parameters and uncertainties (so far)
    fpars = lspars.copy()
    fperror = lsperror.copy()
    fpars[3] = finerv
    fchisq = finechisq
    fmodel = models(teff=lspars[0],logg=lspars[1],feh=lspars[2],rv=finerv)                            
    
    # Step 6: MCMC
    #--------------
    if (mcmc is True) | (cornername is not None):
        mcout, mcmodel = fit_mcmc_cannon(specm,models,fpars,verbose=verbose,cornername=cornername)
        # Use these parameters
        fpars = mcout['pars'][0]
        fperror = mcout['parerr'][0]
        fchisq = mcout['chisq'][0]
        fmodel = mcmodel
        
    # Construct the output
    #---------------------
    if specm.bc is None:
        bc = specm.barycorr()
    else:
        bc = specm.bc
    # Check if we should apply the barycentric correction
    #  some spectra already this applied to the wavelength solution
    nobc = False
    if hasattr(spec,'nobc'):
        nobc = spec.nobc
    # Apply barycentric correction
    if nobc is False:
        vhelio = fpars[3] + bc
    else:
        vhelio = fpars[3]
        if verbose is True:
            print('NOT applying Barycentric Correction')
    if verbose is True:
        print('Final parameters:')
        printpars(fpars[0:3],fperror[0:3])
        print('Vhelio = %6.2f +/- %5.2f km/s' % (vhelio,fperror[3]))
        print('BC = %5.2f km/s' % bc)
        print('chisq = %5.2f' % fchisq)
    dtype = np.dtype([('vhelio',np.float32),('vrel',np.float32),('vrelerr',np.float32),
                      ('teff',np.float32),('tefferr',np.float32),('logg',np.float32),('loggerr',np.float32),
                      ('feh',np.float32),('feherr',np.float32),('chisq',np.float32),('bc',np.float32)]+
                     [(n,np.float32) for n in CCF_COLUMNS])
    out = np.zeros(1,dtype=dtype)
    out['vhelio'] = vhelio
    out['vrel'] = fpars[3]
    out['vrelerr'] = fperror[3]    
    out['teff'] = fpars[0]
    out['tefferr'] = fperror[0]    
    out['logg'] = fpars[1]
    out['loggerr'] = fperror[1]        
    out['feh'] = fpars[2]
    out['feherr'] = fperror[2]    
    out['chisq'] = fchisq
    out['bc'] = bc
    # Cross-correlation with the best-fitting model
    ccf = final_ccf(specm,fmodel,rv=fpars[3])
    for n in CCF_COLUMNS: out[n] = ccf[n]

    # Make diagnostic figure
    if figfile is not None:
        # Apply continuum tweak to original spectrum as well
        cratio = specm.cont/spec.cont
        orig = spec.copy()
        orig.flux /= cratio
        orig.err /= cratio
        orig.cont *= cratio    
        # Make the diagnostic figure
        specfigure(figfile,specm,fmodel,out,original=orig,verbose=verbose)

    # How long did this take
    if verbose is True: print('dt = %5.2f sec.' % (time.time()-t0))
    
    # Return the prepared models
    if retpmodels is True:
        return out, fmodel, specm, models
    
    return out, fmodel, specm
    

def multifit_lsq_cannon(speclist,modlist,initpar=None,verbose=False,maxvel=1000.0,contorder=None):
    """
    Least Squares fitting with forward modeling of multiple spectra simultaneously.
    
    Parameters
    ----------
    speclist : Spec1D object
         List of the observed spectra to match.
    modlist : list of Doppler Cannon models
         A list of the prepare Doppler Cannon models to use, one set for each observed
           spectrum.
    initpar : numpy array, optional
         Initial estimate for [teff, logg, feh, RV], optional.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.
    contorder : int, optional
         Multiply the model by a polynomial continuum of this order that is solved for each
           model.  See PolyContinuum.  By default the spectrum has to be normalized already.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    bmodel : Spec1D object
         The best-fitting Cannon model spectrum (as Spec1D object).

    Example
    -------

    .. code-block:: python

         out, bmodel = multifit_lsq(speclist,modlist,initpar)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    nspec = len(speclist)
    
    ## Prepare the spectrum
    ##-----------------------------
    ## normalize and mask spectrum
    #if spec.normalized is False: spec.normalize()
    #if spec.mask is not None:
    #    # Set errors to high value, leave flux alone
    #    spec.err[spec.mask] = 1e30

    ## Load and prepare the Cannon models
    ##-------------------------------------------
    #if models is None: models = cannon.models.prepare(spec)
    
    # Get initial estimates
    npar = 3+nspec
    if initpar is None:
        initpar = np.zeros(npar,float)
        initpar[0:3] = np.array([6000.0, 2.5, -0.5])
    
    # Calculate the bounds
    lbounds = np.zeros(npar,float)+1e5
    ubounds = np.zeros(npar,float)-1e5
    for p in modlist[0]:
        if p is not None:
            lbounds[0:3] = np.minimum(lbounds[0:3],np.min(p.ranges,axis=1))
            ubounds[0:3] = np.maximum(ubounds[0:3],np.max(p.ranges,axis=1))
    lbounds[3:],ubounds[3:] = velocity_range(maxvel)
    bounds = (lbounds, ubounds)

    # Limit the initial guess RVs
    margin = 0.025*(ubounds[3]-lbounds[3])
    initpar[3:] = np.clip(initpar[3:],lbounds[3]+margin,ubounds[3]-margin)
    
    # function to use with curve_fit
    def multispec_interp(x,*argv):
        """ This returns the interpolated model for a given spectrum."""
        # The "models" and "spec" must already exist outside of this function
        #print(argv)
        teff = argv[0]
        logg = argv[1]
        feh = argv[2]
        vrel = argv[3:]
        npix = len(x)
        nspec = len(vrel)
        flux = np.zeros(npix,float)
        cnt = 0
        for i in range(nspec):
            npx = speclist[i].npix*speclist[i].norder
            m = modlist[i]([teff,logg,feh],rv=vrel[i])
            if m is not None:
                flux[cnt:cnt+npx] = m.flux.T.flatten()
            else:
                flux[cnt:cnt+npx] = 1e30
            cnt += npx
        return flux

    def multispec_interp_jac(x,*argv):
        """
        Compute the Jacobian matrix, with numerical derivatives.

        Only the RV derivatives of one spectrum depend on its RV, so the full set of
        models is only computed again for Teff, logg and [Fe/H].

        Parameters
        ----------
        x : numpy array
            Wavelengths of all spectra (not used, but needed by curve_fit).
        *argv : float
            Teff, logg, [Fe/H] and the RV of each spectrum.

        Returns
        -------
        jac : numpy array
            Derivative of each pixel (first axis) with respect to each parameter (second axis).
        """
        teff, logg, feh = argv[:3]
        vrel = argv[3:]
        jac = np.zeros((len(x),len(argv)),float)
        # Model at current values
        f0 = multispec_interp(x,*argv)
        # Compute full models for teff/logg/feh.  The steps are absolute, because a
        #  relative step would be zero for [Fe/H]=0.
        for i,step in enumerate([5.0,0.01,0.01]):
            pars = np.array(argv,float)
            pars[i] += step
            f1 = multispec_interp(x,*pars)
            # Hit an edge, try the negative value instead
            if np.any(f1>1000):
                step = -step
                pars[i] = argv[i]+step
                f1 = multispec_interp(x,*pars)
            jac[:,i] = (f1-f0)/step
        # Compute model for single spectra.  The RVs are after the three stellar parameters.
        vstep = 0.1    # km/s
        cnt = 0
        for i in range(len(speclist)):
            npx = speclist[i].npix*speclist[i].norder
            m = modlist[i]([teff,logg,feh],rv=vrel[i]+vstep)
            if m is not None:
                jac[cnt:cnt+npx,3+i] = (m.flux.T.flatten()-f0[cnt:cnt+npx])/vstep
            cnt += npx

        return jac

    # We are fitting 3 stellar parameters and Nspec relative RVs

    # Put all of the spectra into a large 1D array
    ntotpix = 0
    for s in speclist:
        ntotpix += s.npix*s.norder
    wave = np.zeros(ntotpix)
    flux = np.zeros(ntotpix)
    err = np.zeros(ntotpix)
    cnt = 0
    for i in range(nspec):
        sp = speclist[i]
        npx = sp.npix*sp.norder
        wave[cnt:cnt+npx] = sp.wave.T.flatten()
        flux[cnt:cnt+npx] = sp.flux.T.flatten()
        err[cnt:cnt+npx] = sp.err.T.flatten()
        cnt += npx

    # Fix bad error values                                                                                                  
    bd, = np.where((np.isfinite(err)==False) | (err <= 0.0))
    if len(bd)>0:
        err[bd] = 1e30
        
    # Use curve_fit
    diff_step = np.zeros(npar,float)
    diff_step[:] = 0.02
    func,jac = multispec_interp,multispec_interp_jac
    if contorder is not None:
        func,jac = add_polycontinuum(func,jac,speclist,contorder)
    lspars, lscov = curve_fit(func, wave, flux, sigma=err, p0=initpar, bounds=bounds, jac=jac)
    #lspars, lscov = curve_fit(multispec_interp, wave, flux, sigma=err, p0=initpar, bounds=bounds, diff_step=diff_step)    
    #lspars, lscov = curve_fit(multispec_interp, wave, flux, sigma=err, p0=initpar, bounds=bounds)    
    # If it hits a boundary then the solution won't chance much compared to initpar
    # setting absolute_sigma=True gives crazy low lsperror values
    lsperror = np.sqrt(np.diag(lscov))

    if verbose is True:
        print('Least Squares RV and stellar parameters:')
        printpars(lspars)
    lsmodel = func(wave,*lspars)
    lschisq = np.sqrt(np.sum(((flux-lsmodel)/err)**2)/len(lsmodel))
    if verbose is True: print('chisq = %5.2f' % lschisq)

    # Put it into the output structure
    dtype = np.dtype([('pars',float,npar),('parerr',float,npar),('parcov',float,(npar,npar)),('chisq',float)])
    out = np.zeros(1,dtype=dtype)
    out['pars'] = lspars
    out['parerr'] = lsperror
    out['parcov'] = lscov
    out['chisq'] = lschisq
    
    return out, lsmodel


def jointfit_cannon(speclist,models=None,mcmc=False,snrcut=10.0,saveplot=False,verbose=False,
                    outdir=None,nthreads=None,notweak=False,tpoly=False,tpolyorder=3,maxvel=1000.0):
    """
    This fits a Cannon model to multiple spectra of the same star.

    Parameters
    ----------
    speclist : Spec1D object
         The observed spectrum to match.
    models : list of Cannon models, optional
         A list of Cannon models to use.  The default is to load all of the Cannon
         models in the data/ directory and use those.
    mcmc : bool, optional
         Run Markov Chain Monte Carlo (MCMC) to get improved parameter uncertainties.
         This is only run the individual spectra are being fit.
         This is False by default.
    snrcut : int, optional
         S/N cut to fit individual spectra in the first step.  The default is snrcut=10.
    saveplot : bool, optional
         Save output plots.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    outdir : str, optional
         The directory for output files.  The default is to use the current directory.
    nthreads : int, optional
         The number of threads to use.  By default the number of threads is not limited.
    notweak : boolean, optional
         Don't tweak the observed continuum using the model.  Default is False.
    tpoly : boolean, optional
         Use a low-order polynomial fit for continuum tweaking.  Default is False,
           it uses Gaussian smoothing instead.
    tpolyorder : int, optional
         Polynomial order to use for continuum tweaking if tpoly=True.
           Default is 3 (cubic).
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.

    Returns
    -------
    sumstr : numpy structured array
         Summary catalog of final best-fit values.
    final : 
         Final best-fit values for each individual spectrum.
    bmodel : List of Spec1D object
         List of best-fitting model spectra.
    specmlist : list of Spec1D object
         List of the observed spectrua with discrepant and outlier pixels masked.

    Raises
    ------
    ValueError
         If none of the spectra can be used.  If all individual fits fail, the error of the
         last one is raised.

    Notes
    -----
    If the individual fit of a spectrum fails, there is a warning and the spectrum is only used
    in the joint fit, like one below the S/N cut.  Spectra with almost no good pixels are left
    out.  Their results are NaN and their models None.

    Example
    -------

    .. code-block:: python

         sumstr, final, bmodel, specmlist = jointfit_cannon(speclist)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging
    
    nspec = len(speclist)
    t0 = time.time()

    # Set threads
    if nthreads is not None:
        os.environ["OMP_NUM_THREADS"] = str(nthreads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(nthreads)
        os.environ["MKL_NUM_THREADS"] = str(nthreads)
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(nthreads)
        os.environ["NUMEXPR_NUM_THREADS"] = str(nthreads)    

    if verbose: print('Jointly fitting Cannon model to '+str(nspec)+' spectra with parameters: '+
                      ', '.join(['Teff','logg','[Fe/H]'])+' and RV for each spectrum')
        
    # If list of filenames input, then load them
    
    # Creating catalog of info on each spectrum
    dt = np.dtype([('filename',str,300),('snr',float),('vhelio',float),('vrel',float),('vrelerr',float),
                   ('teff',float),('tefferr',float),('logg',float),('loggerr',float),('feh',float),
                   ('feherr',float),('chisq',float),('bc',float)]+[(n,float) for n in CCF_COLUMNS])
    info = np.zeros(nspec,dtype=dt)
    for n in dt.names: info[n] = np.nan
    for i,s in enumerate(speclist):
        info['filename'][i] = s.filename
        info['snr'][i] = s.snr

    # Make sure some spectra pass the S/N cut
    hisnr, nhisnr = dln.where(info['snr']>snrcut)
    if nhisnr < np.ceil(0.25*nspec):
        snr = np.flip(np.sort(np.nan_to_num(info['snr'])))
        snrcut = snr[np.minimum(np.maximum(int(np.ceil(0.25*nspec)),4),nspec-1)]
        if verbose is True:
            print('Lowering S/N cut to %5.1f so at least 25%% of the spectra pass the cut' % snrcut)
        
    # Step 1) Loop through each spectrum and run fit()
    if verbose is True: print('Step #1: Fitting the individual spectra')
    specmlist = []
    modlist = []
    good = []          # spectra that can be used
    error,nfitted = None,0
    for i in range(len(speclist)):
        spec = speclist[i].copy()
        if verbose is True:
            print('Fitting spectrum '+str(i+1))
            print(speclist[i].filename)
        # Spectra without data cannot be used at all
        try:
            sp,bc = prepare_visit(speclist[i])
        except Exception as e:
            warnings.warn('Leaving out spectrum %d (%s): %s' % (i+1,speclist[i].filename,e),RuntimeWarning)
            continue
        good.append(i)
        # Only do this for spectra with S/N>10 or 15
        fitted = False
        if spec.snr>snrcut:
            # Save the plot, figure the output figure filename
            figfile = None
            if saveplot is True:
                fdir, base, ext = utils.splitfilename(speclist[i].filename)
                figfile = base+'_dopfit.png'
                if outdir is not None: figfile = outdir+'/'+figfile
                if (outdir is None) & (fdir != ''): figfile = fdir+'/'+figfile
            # Fit the spectrum
            try:
                out, model, specm, pmodels = fit_cannon(spec,models=None if models is None else models.copy(),
                                                        verbose=verbose,mcmc=mcmc,figfile=figfile,
                                                        retpmodels=True,notweak=notweak,tpoly=tpoly,
                                                        tpolyorder=tpolyorder,maxvel=maxvel)
                modlist.append(pmodels.copy())
                del pmodels
                specmlist.append(specm.copy())
                del specm
                info['vhelio'][i] = out['vhelio'][0]
                info['vrel'][i] = out['vrel'][0]
                info['vrelerr'][i] = out['vrelerr'][0]
                info['teff'][i] = out['teff'][0]
                info['tefferr'][i] = out['tefferr'][0]
                info['logg'][i] = out['logg'][0]
                info['loggerr'][i] = out['loggerr'][0]
                info['feh'][i] = out['feh'][0]
                info['feherr'][i] = out['feherr'][0]
                info['chisq'][i] = out['chisq'][0]
                info['bc'][i] = out['bc'][0]
                fitted = True
                nfitted += 1
            except Exception as e:
                error = e
                warnings.warn('The fit of spectrum %d (%s) failed: %s.  It is only used in the joint fit' %
                              (i+1,speclist[i].filename,e),RuntimeWarning)
        elif verbose is True:
            print('Skipping: S/N=%6.1f below threshold of %6.1f.  Loading spectrum and preparing models.' % (spec.snr,snrcut))
        if not fitted:
            pmodels = cannon.models.copy() if models is None else models.copy()
            pmodels.prepare(speclist[i])
            modlist.append(pmodels)
            specmlist.append(sp)
            # at least need BC
            info['bc'][i] = bc
        if verbose is True: print(' ')
    if len(good)==0:
        raise ValueError('None of the spectra can be used')
    # If all fits fail then the problem is not a single bad spectrum
    if error is not None and nfitted==0:
        raise error
    # Continue with the good spectra.  The others are added to the output at the end
    allspec,allinfo = speclist,info
    speclist,info = [allspec[i] for i in good],info[good]
    nspec = len(good)

    # Step 2) Find weighted stellar parameters
    if verbose is True: print('Step #2: Getting weighted stellar parameters')
    gd, ngd = dln.where(np.isfinite(info['chisq']))
    if ngd>0:
        pars = ['teff','logg','feh','vhelio']
        parerr = ['tefferr','loggerr','feherr','vrelerr']
        wtpars = np.zeros(4,float)
        for i in range(len(pars)):
            p = info[pars[i]][gd]
            perr = info[parerr[i]][gd]
            gdp,ngdp,bdp,nbdp = dln.where(perr > 0.0,comp=True)
            # Weighted by 1/perr^2
            if ngdp>0:
                if (nbdp>0): perr[bdp] = np.max(perr[gdp])*2
                mnp = dln.wtmean(p,perr)
                wtpars[i] = mnp
            # Unweighted
            else:
                wtpars[i] = np.mean(p)
        # Sometimes the weighted stellar parameters are outside of the
        #  model range, e.g. Teff=25,000K and logg=1.60
        if modlist is None or modlist[0] is None:
            testmod = None
        else:
            testmod = modlist[0](wtpars[0:3])
        if testmod is None:
            print('Weighted parameters are outside model range.  Using best chisq values.')
            bestind = np.nanargmin(info['chisq'])
            wtpars = np.array([info[p][bestind] for p in pars])            
        if verbose is True:
            print('Initial weighted parameters are:')
            printpars(wtpars)
    else:
        wtpars = np.zeros(4,float)
        wtpars[0] = 6000.0
        wtpars[1] = 4.0
        wtpars[2] = -0.5
        wtpars[3] = 0.0
        vscatter0 = 999999.
        if verbose is True:
            print('No good fits.  Using these as intial guesses:')
            printpars(wtpars)
        
    # Make initial guesses for all the parameters, 3 stellar paramters and Nspec relative RVs
    initpar1 = np.zeros(3+nspec,float)
    initpar1[0:3] = wtpars[0:3]
    # the default is to use mean vhelio + BC for all visit spectra
    initpar1[3:] = wtpars[3]-info['bc']  # vhelio = vrel + BC
    # Use the Vrel values from the initial fitting if they are accurate enough
    gdinit,ngdinit = dln.where(np.isfinite(info['vrel']) & (info['snr']>5))
    if ngdinit>0:
        initpar1[gdinit+3] = info['vrel'][gdinit]

    
    # Step 3) Refit all spectra simultaneously fitting stellar parameters and RVs
    if verbose is True:
        print(' ')
        print('Step #3: Fitting all spectra simultaneously')
    # Correct the continuum of the spectra without an individual fit, and of hot stars
    specmlist,contorder = joint_continuum(speclist,specmlist,np.isfinite(info['chisq']),wtpars[0],
                                          lambda i: modlist[i](initpar1[0:3],rv=initpar1[3+i]),
                                          tweak=not notweak,usepoly=tpoly,polyorder=tpolyorder,verbose=verbose)
    out1, fmodels1 = multifit_lsq_cannon(specmlist,modlist,initpar1,maxvel=maxvel,contorder=contorder)
    stelpars1 = out1['pars'][0,0:3]
    stelparerr1 = out1['parerr'][0,0:3]    
    vrel1 = out1['pars'][0,3:]
    vrelerr1 = out1['parerr'][0,3:]
    vhelio1 = vrel1+info['bc']
    medvhelio1 = np.median(vhelio1)
    vscatter1 = dln.mad(vhelio1)
    verr1 = vscatter1/np.sqrt(nspec)
    if verbose is True:
        print('Parameters:')
        printpars(stelpars1)
        print('Vhelio = %6.2f +/- %5.2f km/s' % (medvhelio1,verr1))
        print('Vscatter =  %6.3f km/s' % vscatter1)
        print(vhelio1)

        
    # Step 4) Tweak continua and remove outliers
    if verbose is True:
        print(' ')
        print('Step #4: Tweaking continuum and masking outliers')
    if notweak is False:
        for i,spm in enumerate(specmlist):
            bestm = modlist[i](stelpars1,rv=vrel1[i])
            # The polynomial continuum of hot stars is part of the fit
            if contorder is not None:
                specmlist[i] = mask_flattened(spm,bestm,contorder,verbose=verbose)
                continue
            # Tweak the continuum normalization
            spm = tweakcontinuum(spm,bestm,usepoly=tpoly,polyorder=tpolyorder)
            # Mask out very discrepant pixels when compared to the best-fit model
            spm = utils.maskdiscrepant(spm,bestm,verbose=verbose)
            specmlist[i] = spm.copy()
    else:
        if verbose: print('Skipping tweaking')

            
    # Step 5) Refit all spectra simultaneously fitting stellar parameters and RVs
    if verbose is True:
        print(' ')
        print('Step #5: Re-fitting all spectra simultaneously')

    # Initial guesses for all the parameters, 3 stellar paramters and Nspec relative RVs
    initpar2 = out1['pars'][0]
    out2, fmodels2 = multifit_lsq_cannon(specmlist,modlist,initpar2,maxvel=maxvel,contorder=contorder)
    stelpars2 = out2['pars'][0,0:3]
    stelparerr2 = out2['parerr'][0,0:3]    
    vrel2 = out2['pars'][0,3:]
    vrelerr2 = out2['parerr'][0,3:]
    vhelio2 = vrel2+info['bc']
    medvhelio2 = np.median(vhelio2)
    vscatter2 = dln.mad(vhelio2)
    verr2 = vscatter2/np.sqrt(nspec)
    if verbose is True:
        print('Final parameters:')
        printpars(stelpars2)
        print('Vhelio = %6.2f +/- %5.2f km/s' % (medvhelio2,verr2))
        print('Vscatter =  %6.3f km/s' % vscatter2)
        print(vhelio2)
        
    # Final output structure
    final = info.copy()
    final['teff'] = stelpars2[0]
    final['tefferr'] = stelparerr2[0]
    final['logg'] = stelpars2[1]
    final['loggerr'] = stelparerr2[1]
    final['feh'] = stelpars2[2]
    final['feherr'] = stelparerr2[2]    
    final['vrel'] = vrel2
    final['vrelerr'] = vrelerr2
    final['vhelio'] = vhelio2
    bmodel = []
    totchisq = 0.0
    totnpix = 0
    for i in range(nspec):
        pars1 = [final['teff'][i], final['logg'][i], final['feh'][i]]
        vr1 = final['vrel'][i]
        sp = specmlist[i]
        m = modlist[i](pars1,rv=vr1)
        if contorder is not None:
            sp = specmlist[i] = apply_polycontinuum(sp,m,contorder)
        chisq = np.sqrt(np.sum(((sp.flux-m.flux)/sp.err)**2)/(sp.npix*sp.norder))
        totchisq += np.sum(((sp.flux-m.flux)/sp.err)**2)
        totnpix += sp.npix*sp.norder
        final['chisq'][i] = chisq
        bmodel.append(m)
        # Cross-correlation with the best-fitting model
        ccf = final_ccf(specmlist[i],m,rv=final['vrel'][i])
        for n in CCF_COLUMNS: final[n][i] = ccf[n][0]
    totchisq = np.sqrt(totchisq/totnpix)
        
    # Average values
    sumdt = np.dtype([('medsnr',float),('totsnr',float),('vhelio',float),('vscatter',float),('verr',float),
                      ('teff',float),('tefferr',float),('logg',float),('loggerr',float),('feh',float),
                      ('feherr',float),('chisq',float)])
    sumstr = np.zeros(1,dtype=sumdt)
    sumstr['medsnr'] = np.median(info['snr'])
    sumstr['totsnr'] = np.sqrt(np.sum(info['snr']**2))
    sumstr['vhelio'] = medvhelio2
    sumstr['vscatter'] = vscatter2
    sumstr['verr'] = verr2
    sumstr['teff'] = stelpars2[0]
    sumstr['tefferr'] = stelparerr2[0]
    sumstr['logg'] = stelpars2[1]
    sumstr['loggerr'] = stelparerr2[1]
    sumstr['feh'] = stelpars2[2]
    sumstr['feherr'] = stelparerr2[2]
    sumstr['chisq'] = totchisq

    # Save the best-fitting plots
    if saveplot is True:
        if verbose is True:
            print('')
            print('Making best-fit plots for each spectrum')
        pdfnames = []
        specfiles = [s.filename for s in speclist]
        for i,f in enumerate(specfiles):
            # Figure the output figure filename
            fdir,base,ext = utils.splitfilename(speclist[i].filename)
            figname = base+'_dopjointfit.png'
            if outdir is not None: figname = outdir+'/'+figname
            if (outdir is None) & (fdir != ''): figname = fdir+'/'+figname
            # Make the plot
            spec = speclist[i]
            specm = specmlist[i]
            fmodel = bmodel[i]
            fout = final[i]
            # Apply continuum tweak to original spectrum as well
            orig = spec.copy()
            if orig.normalized is False: orig.normalize()
            cratio = specm.cont/orig.cont
            orig.flux /= cratio
            orig.err /= cratio
            orig.cont *= cratio
            specfigure(figname,specm,fmodel,fout,original=orig,verbose=True)
            # Make a PDF version that we will combine at the end
            fignamepdf = figname.replace('.png','.pdf')
            specfigure(fignamepdf,specm,fmodel,fout,original=orig,verbose=False)
            pdfnames.append(fignamepdf)
        # Combine the PDFs into one
        fdir,base,ext = utils.splitfilename(specfiles[0])
        combname = base+'_dopjointfit_comb.pdf'  # png
        if outdir is not None: combname = outdir+'/'+combname
        if (outdir is None) & (fdir != ''): combname = fdir+'/'+combname
        if os.path.exists(combname): os.remove(combname)
        cmd = ['gs','-dBATCH','-dNOPAUSE','-q','-sDEVICE=pdfwrite','-sOutputFile='+combname]
        cmd = cmd+pdfnames
        try:
            out = subprocess.call(cmd,stderr=subprocess.STDOUT,shell=False)
            if verbose: print('Combined plots saved to '+combname)
        except subprocess.CalledProcessError:
            raise Exception("Could not combine PDFs with ghostscript")
        # Delete individual PDFs
        for fp in pdfnames: os.remove(fp)
    
    # How long did this take
    if verbose is True: print('dt = %5.2f sec.' % (time.time()-t0))
    
    final,bmodel,specmlist = restore_visits(allinfo,good,final,bmodel,specmlist,allspec)

    return sumstr, final, bmodel, specmlist



######################### MAIN PROGRAMS ###########################



def fit(spectrum,models=None,fitparams=None,fixparams={},estimates=None,payne=False,
        verbose=False,mcmc=False,figfile=None,cornername=None,retpmodels=False,
        nthreads=None,timestamp=False,notweak=False,tpoly=False,tpolyorder=3,prior=True,
        maxvel=1000.0):
    """
    Fit the spectrum.  Find the best RV and stellar parameters using the Cannon models.

    Parameters
    ----------
    spectrum : Spec1D object
         The observed spectrum to match.
    models : list of Cannon models or Payne model, optional
         A list of Cannon models or a Payne model to use.  The default is to load
         the models in the data/ directory and use those.
    fitparams : list, optional
         List of Payne labels to fit.
    fixparams : dict, optional
         Dictionary of Payne labels to hold fixed.
    estimates : dict, optional
         Initial estimates for the parameters.
    payne : bool, optional
         Fit a Payne model.  By default, a Cannon model is used.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    mcmc : bool, optional
         Run Markov Chain Monte Carlo (MCMC) to get improved parameter uncertainties.
         This is False by default.
    figfile : string, optional
         The filename for a diagnostic plot showing the observed spectrum, model
         spectrum and the best-fit parameters.
    cornername : string, optional
         The filename for a "corner" plot showing the posterior distributions from
         the MCMC run.
    retpmodels : bool, optional
         Return the prepared models (only if Cannon models used).
    nthreads : int, optional
         The number of threads to use.  By default the number of threads is not limited.
    timestamp : boolean, optional
         Add timestamp in verbose output (if verbose=True). Default is False.
    notweak : boolean, optional
         Don't tweak the observed continuum using the model.  Default is False.
    tpoly : boolean, optional
         Use a low-order polynomial fit for continuum tweaking.  Default is False,
           it uses Gaussian smoothing instead.
    tpolyorder : int, optional
         Polynomial order to use for continuum tweaking if tpoly=True.
           Default is 3 (cubic).
    prior : bool, optional
         Prefer common stars (cooler than 10,000 K, and not very fast) if several solutions
           fit equally well.  See solution_penalty().  Default is True.
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.

    Returns
    -------
    out : numpy structured array
         The output structured array of the final derived RVs, stellar parameters and errors.
    model : Spec1D object
         The best-fitting Cannon model spectrum (as Spec1D object).
    specm : Spec1D object
         The observed spectrum with discrepant and outlier pixels masked.
    pmodels : DopplerCannonModelSet
         The prepared Doppler Cannon models, only if retpmodels=True.

    Example
    -------

    .. code-block:: python

         out, model = fit(spec)

    """

    # Set up the logger
    if timestamp and verbose:
        logger = dln.basiclogger()
        logger.handlers[0].setFormatter(logging.Formatter("%(asctime)s [%(levelname)-5.5s]  %(message)s"))
        logger.handlers[0].setStream(sys.stdout)
        builtins.logger = logger   # make it available globally across all modules
        
    # Cannon model
    if payne == False:
        out = fit_cannon(spectrum,models=models,estimates=estimates,verbose=verbose,mcmc=mcmc,
                         figfile=figfile,cornername=cornername,retpmodels=retpmodels,
                         nthreads=nthreads,notweak=notweak,tpoly=tpoly,tpolyorder=tpolyorder,
                         prior=prior,maxvel=maxvel)
    # Payne model
    else:
        out = fit_payne(spectrum,model=models,fitparams=fitparams,fixparams=fixparams,
                        estimates=estimates,verbose=verbose,mcmc=mcmc,figfile=figfile,
                        cornername=cornername,nthreads=nthreads,
                        notweak=notweak,tpoly=tpoly,tpolyorder=tpolyorder,prior=prior,maxvel=maxvel)
        
    # Breakdown logger
    if timestamp and verbose:
        del builtins.logger

    return out
        

def jointfit(speclist,models=None,fitparams=None,fixparams={},mcmc=False,snrcut=10.0,
             saveplot=False,verbose=False,outdir=None,nthreads=None,payne=False,
             timestamp=False,notweak=False,tpoly=False,tpolyorder=3,
             maxvel=1000.0):
    """
    This fits a Cannon or Payne model to multiple spectra of the same star.

    Parameters
    ----------
    speclist : Spec1D object
         The observed spectrum to match.
    models : Cannon or Payne model(s), optional
         A list of Cannon models or Payne model to use.  The default is to load all
         the Cannon or Payne models (depending on if payne=True is set) in the data/
         directory and use those.
    fitparams : list, optional
         List of Payne labels to fit.
    fixparams : dict, optional
         Dictionary of Payne labels to hold fixed.
    mcmc : bool, optional
         Run Markov Chain Monte Carlo (MCMC) to get improved parameter uncertainties.
         This is only run the individual spectra are being fit.
         This is False by default.
    snrcut : int, optional
         S/N cut to fit individual spectra in the first step.  The default is snrcut=10.
    saveplot : bool, optional
         Save output plots.
    verbose : bool, optional
         Verbose output of the various steps.  This is False by default.
    outdir : str, optional
         The directory for output files.  The default is to use the current directory.
    nthreads : int, optional
         The number of threads to use.  By default the number of threads is not limited.
    payne : bool, optional
         Fit a Payne model.  By default, a Cannon model is used.
    timestamp : boolean, optional
         Add timestamp in verbose output (if verbose=True). Default is False.
    notweak : boolean, optional
         Don't tweak the observed continuum using the model.  Default is False.
    tpoly : boolean, optional
         Use a low-order polynomial fit for continuum tweaking.  Default is False,
           it uses Gaussian smoothing instead.
    tpolyorder : int, optional
         Polynomial order to use for continuum tweaking if tpoly=True.
           Default is 3 (cubic).
    maxvel : float or list, optional
         Range of velocities (km/s, not corrected to the barycenter) to search and fit.  Either
           the largest absolute velocity or [lowest, highest].  Default is 1000 km/s.

    Returns
    -------
    sumstr : numpy structured array
         Summary catalog of final best-fit values.
    final : 
         Final best-fit values for each individual spectrum.
    bmodel : List of Spec1D object
         List of best-fitting model spectra.
    specmlist : list of Spec1D object
         List of the observed spectrua with discrepant and outlier pixels masked.

    Notes
    -----
    If the individual fit of a spectrum fails, there is a warning and the spectrum is only used
    in the joint fit, like one below the S/N cut.  Spectra with almost no good pixels are left
    out.  Their results are NaN and their models None.

    Example
    -------

    .. code-block:: python

         sumstr, final, bmodel, specmlist = jointfit(speclist)

    """


    # Set up the logger
    if timestamp and verbose:
        logger = dln.basiclogger()
        logger.handlers[0].setFormatter(logging.Formatter("%(asctime)s [%(levelname)-5.5s]  %(message)s"))
        logger.handlers[0].setStream(sys.stdout)
        builtins.logger = logger   # make it available globally across all modules
    
    
    # Cannon model
    if payne == False:
        out = jointfit_cannon(speclist,models=models,mcmc=mcmc,snrcut=snrcut,
                              saveplot=saveplot,verbose=verbose,outdir=outdir,
                              nthreads=nthreads,notweak=notweak,tpoly=tpoly,
                              tpolyorder=tpolyorder,maxvel=maxvel)
    # Payne model
    else:
        out = jointfit_payne(speclist,model=models,fitparams=fitparams,fixparams=fixparams,
                             mcmc=mcmc,snrcut=snrcut,saveplot=saveplot,verbose=verbose,
                             outdir=outdir,nthreads=nthreads,notweak=notweak,tpoly=tpoly,
                             tpolyorder=tpolyorder,maxvel=maxvel)

    # Breakdown logger
    if timestamp and verbose:
        del builtins.logger

    return out
