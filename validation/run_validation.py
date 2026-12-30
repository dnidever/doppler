"""
Run the fits of the science validation.

Every fit writes one small JSON file in ``<workdir>/results/<task>/``.  Fits that
already have a file are skipped, so an interrupted run can simply be started again.

Examples
--------
Download the DR17 spectra (about 0.5 GB), then run part 3 of 40 of all fits::

    python run_validation.py download WORKDIR
    python run_validation.py run WORKDIR 40 3

See ``README.md`` for running everything with Slurm.
"""

import json
import os
import sys
import time
import traceback
import urllib.request
import warnings

# Limit the threads before numpy is imported.  Slurm settings take precedence.
os.environ.setdefault('OMP_NUM_THREADS', '2')

import numpy as np
from astropy.table import Table

HERE = os.path.dirname(os.path.abspath(__file__))
SAS = 'https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/'

# Injected stars: (Teff [K], logg [dex], [Fe/H] [dex])
INJECT_CANNON = [(3800., 4.7, 0.0), (4200., 1.5, 0.0), (4800., 2.5, -0.5), (5500., 4.4, -1.0), (6000., 4.3, 0.0),
                 (7000., 4.2, -0.5), (4800., 1.5, -2.0), (4500., 1.0, -2.4), (5800., 4.3, -2.0), (9000., 4.0, 0.0),
                 (12000., 4.0, 0.0), (15000., 4.0, 0.0), (20000., 4.0, 0.0), (30000., 4.0, 0.0)]
INJECT_PAYNE = [(3800., 4.7, 0.0), (4200., 1.5, 0.0), (4800., 2.5, -0.5), (5500., 4.4, -1.0), (6000., 4.3, 0.0),
                (4800., 1.5, -2.0), (4500., 1.0, -2.3), (9000., 4.0, 0.0), (12000., 4.0, 0.0), (20000., 4.0, 0.0)]
INJECT_SNR = [20, 50, 100]     # per pixel
INJECT_SEEDS = 4               # noise realizations

DEFAULT = ['TEFF', 'LOGG', 'FE_H', 'ALPHA_H', 'RV']
FULL = ['TEFF', 'LOGG', 'VTURB', 'FE_H', 'C_H', 'N_H', 'O_H', 'NA_H', 'MG_H', 'AL_H', 'SI_H', 'S_H', 'K_H', 'CA_H',
        'TI_H', 'V_H', 'CR_H', 'MN_H', 'CO_H', 'NI_H', 'CE_H', 'RV']


def reference(name):
    """
    Load a reference table.

    Parameters
    ----------
    name : str
        'stars' or 'visits'.

    Returns
    -------
    tab : astropy Table
        The table.
    """
    return Table.read(os.path.join(HERE, 'reference', name+'.ecsv'))


def star_url(star):
    """
    SAS address of the combined spectrum of a star.

    Parameters
    ----------
    star : astropy Row
        Row of the star table.

    Returns
    -------
    url : str
        The address.
    """
    return SAS+'stars/%s/%s/%s' % (star['TELESCOPE'], star['FIELD'], star['STARFILE'])


def visit_url(visit):
    """
    SAS address of a visit spectrum.

    Parameters
    ----------
    visit : astropy Row
        Row of the visit table.

    Returns
    -------
    url : str
        The address.
    """
    plate, mjd = visit['FILE'].split('-')[2:4]
    return SAS+'visit/%s/%s/%s/%s/%s' % (visit['TELESCOPE'], visit['FIELD'], plate, mjd, visit['FILE'])


def download(workdir):
    """
    Download the spectra that are not there yet into ``<workdir>/spectra``.

    Parameters
    ----------
    workdir : str
        Working directory.
    """
    outdir = os.path.join(workdir, 'spectra')
    os.makedirs(outdir, exist_ok=True)
    jobs = [(s['STARFILE'], star_url(s)) for s in reference('stars')]
    jobs += [(v['FILE'], visit_url(v)) for v in reference('visits')]
    failed = []
    for name, url in jobs:
        out = os.path.join(outdir, name)
        if os.path.exists(out):
            continue
        try:
            urllib.request.urlretrieve(url, out+'.tmp')
            os.replace(out+'.tmp', out)
        except OSError as e:
            failed.append(name)
            print('failed', url, e)
    print('%d files, %d failed' % (len(jobs), len(failed)))


def make_jobs():
    """
    List of all fits.

    Returns
    -------
    jobs : list of tuple
        ``(task, name, info)``, where task is the kind of fit, name is unique within
        the task and info is what the task needs to know.
    """
    jobs = []
    for task, grid in [('inject_cannon', INJECT_CANNON), ('inject_payne', INJECT_PAYNE)]:
        for i, labels in enumerate(grid):
            for snr in INJECT_SNR:
                for k in range(INJECT_SEEDS):
                    seed = 1000*i+10*snr+k
                    jobs.append((task, '%02d_%03d_%d' % (i, snr, k), labels+(snr, seed)))
    for v in reference('visits'):
        for task in ['visits_cannon', 'visits_payne']:
            jobs.append((task, v['FILE'][:-5], v['FILE']))
    for s in reference('stars'):
        for task in ['stars_cannon', 'stars_payne', 'stars_full']:
            jobs.append((task, s['APOGEE_ID'], s['STARFILE']))
    return jobs


def inject(models, payne, info):
    """
    Make a noisy model spectrum with known labels and RV.

    It has the wavelengths and LSF of an APOGEE visit spectrum.

    Parameters
    ----------
    models : DopplerCannonModelSet or DopplerPayneModel object
        The models.
    payne : bool
        Whether these are Payne models.
    info : tuple
        ``(teff, logg, feh, snr, seed)``.

    Returns
    -------
    spec : Spec1D object
        The spectrum, normalized.
    true : dict
        The injected values.
    """
    import doppler
    from doppler import utils
    teff, logg, feh, snr, seed = info
    rng = np.random.default_rng(seed)
    vrel = rng.uniform(-300, 300)
    spec = utils.specprep(doppler.read(utils.datadir()+'apVisit-r13-9518-57729-104.fits'))
    mod = models.copy()
    mod.prepare(spec)
    if payne:
        flux = mod(mod.mklabels({'TEFF': teff, 'LOGG': logg, 'FE_H': feh, 'ALPHA_H': feh, 'RV': vrel})).flux
    else:
        flux = mod(teff=teff, logg=logg, feh=feh, rv=vrel).flux
    spec.flux = flux+rng.standard_normal(flux.shape)/snr
    # The models have no flux in the masked pixels of the template, so these stay masked
    spec.err = np.where(spec.mask, 1e30, 1/snr)
    spec.normalized = True
    spec._cont = np.ones(flux.shape)
    return spec, {'true_teff': teff, 'true_logg': logg, 'true_feh': feh, 'true_vrel': vrel, 'snr': snr}


def fit(task, info, workdir, models):
    """
    Run one fit.

    Parameters
    ----------
    task : str
        Kind of fit.
    info : tuple or str
        Injected values, or the name of the spectrum file.
    workdir : str
        Working directory.
    models : dict
        The loaded 'cannon' and 'payne' models.

    Returns
    -------
    res : dict
        Fitted values, and the true ones for injections.
    """
    import doppler
    from doppler import rv
    payne = not task.endswith('cannon')
    res = {}
    if task.startswith('inject'):
        spec, res = inject(models['payne' if payne else 'cannon'], payne, info)
    else:
        spec = doppler.read(os.path.join(workdir, 'spectra', info))
        res['snr'] = float(spec.snr)
    if payne:
        out = rv.fit_payne(spec, model=models['payne'], fitparams=list(FULL if task == 'stars_full' else DEFAULT))[0]
    else:
        out = rv.fit_cannon(spec, models=models['cannon'])[0]
    res.update({n: float(out[n][0]) for n in out.dtype.names})
    return res


def run(workdir, nparts, part):
    """
    Run one part of the fits.

    Parameters
    ----------
    workdir : str
        Working directory.
    nparts : int
        Number of parts.
    part : int
        Which part to run, from 0 to nparts-1.
    """
    import doppler
    from doppler import cannon, payne
    warnings.filterwarnings('ignore')
    print('doppler', doppler.__file__, 'numpy', np.__version__)
    models = {'cannon': cannon.models.copy(), 'payne': payne.load_models()}
    for task, name, info in make_jobs()[part::nparts]:
        outfile = os.path.join(workdir, 'results', task, name+'.json')
        if os.path.exists(outfile):
            continue
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        t0 = time.time()
        try:
            res = fit(task, info, workdir, models)
            res['ok'] = True
        except Exception:
            res = {'ok': False, 'error': traceback.format_exc()[-1500:]}
        res['time'] = time.time()-t0
        # Written in one step, so that a preempted job never leaves half a file
        with open(outfile+'.tmp', 'w') as f:
            json.dump(res, f)
        os.replace(outfile+'.tmp', outfile)
        print(task, name, 'ok' if res['ok'] else 'FAILED', '%.0f s' % res['time'], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'download':
        download(sys.argv[2])
    elif sys.argv[1] == 'run':
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        raise SystemExit(__doc__)
