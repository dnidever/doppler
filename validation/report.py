"""
Report of the science validation: a table of checks and four figures.

Examples
--------
::

    python report.py WORKDIR

This writes ``report.md``, ``checks.csv`` and the figures to ``<workdir>/report/``.
The exit status is 1 if a check fails, so it can be used in scripts.

After looking at the failures, the ones that are known problems can be accepted::

    python report.py WORKDIR --accept

This writes the present values, with a margin of 15%, to ``accepted.json``.

Notes
-----
Each check has a *goal*, which is what the code should reach, and some have an
*accepted* value for a problem that is already known.  The status is

- PASS: the value meets the goal
- KNOWN: it misses the goal, but is not worse than the accepted value
- FAIL: it is worse than that, so something got worse
"""

import csv
import json
import os
import sys
from glob import glob

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

from run_validation import make_jobs, reference

# Accepted values of the known problems, {check: value}
ACCEPTED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'accepted.json')
with open(ACCEPTED_FILE) as _f:
    ACCEPTED = json.load(_f)

BLUE, ORANGE, GRAY = '#0072B2', '#D55E00', '0.45'


def sigma(x):
    """
    Robust standard deviation.

    Parameters
    ----------
    x : numpy array
        The values.

    Returns
    -------
    sig : float
        1.4826 times the median absolute deviation.
    """
    return 1.4826*np.median(np.abs(x-np.median(x)))


class Report:
    """
    Collects the checks.

    Attributes
    ----------
    rows : list of tuple
        ``(section, check, N, value, goal, accepted, status)`` of each check.
    """

    def __init__(self):
        self.rows = []

    def check(self, section, name, n, value, goal, unit=''):
        """
        Add a check that the absolute value is not larger than the goal.

        Parameters
        ----------
        section : str
            Part of the validation.
        name : str
            Description of the check.
        n : int
            Number of measurements.
        value : float
            Measured value.
        goal : float
            Largest absolute value that passes.
        unit : str, optional
            Unit of the value.
        """
        accepted = ACCEPTED.get(section+': '+name)
        if n > 0 and np.isfinite(value) and abs(value) <= goal:
            status = 'PASS'
        elif n > 0 and accepted is not None and abs(value) <= accepted:
            status = 'KNOWN'
        else:
            status = 'FAIL'
        self.rows.append((section, name, int(n), float(value), goal, accepted, status, unit))

    def write(self, outdir, notes):
        """
        Write the report.

        Parameters
        ----------
        outdir : str
            Output directory.
        notes : list of str
            Lines for the top of the report.

        Returns
        -------
        nfail : int
            Number of failed checks.
        """
        count = {s: sum(r[6] == s for r in self.rows) for s in ['PASS', 'KNOWN', 'FAIL']}
        lines = ['# Doppler science validation', '', '%(PASS)d pass, %(KNOWN)d known problems, %(FAIL)d fail' % count, '']
        lines += ['- '+n for n in notes]
        for section in dict.fromkeys(r[0] for r in self.rows):
            lines += ['', '## '+section, '', '| Check | N | Value | Goal | Accepted | Status |', '|---|---|---|---|---|---|']
            for _, name, n, value, goal, acc, status, unit in [r for r in self.rows if r[0] == section]:
                lines.append('| %s | %d | %.3g %s | %.3g | %s | %s |' % (name, n, value, unit, goal, '' if acc is None else '%.3g' % acc, status))
        lines += ['', '## Figures', ''] + ['![%s](%s.png)' % (f, f) for f in ['injections', 'repeats', 'aspcap', 'clusters']]
        with open(os.path.join(outdir, 'report.md'), 'w') as f:
            f.write('\n'.join(lines)+'\n')
        with open(os.path.join(outdir, 'checks.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['section', 'check', 'n', 'value', 'goal', 'accepted', 'status', 'unit'])
            w.writerows(self.rows)
        print('\n'.join(lines))
        return count['FAIL']


def load(workdir):
    """
    Load all results.

    Parameters
    ----------
    workdir : str
        Working directory of the validation.

    Returns
    -------
    results : dict
        ``{task: {name: result}}`` of the successful fits.
    failed : list of str
        Fits that raised an error.
    missing : int
        Number of fits that have not been run.
    """
    results, failed, missing = {}, [], 0
    for task, name, _ in make_jobs():
        results.setdefault(task, {})
        fname = os.path.join(workdir, 'results', task, name+'.json')
        if not os.path.exists(fname):
            missing += 1
            continue
        with open(fname) as f:
            res = json.load(f)
        if res['ok']:
            results[task][name] = res
        else:
            failed.append(task+' '+name+': '+res['error'].strip().split('\n')[-1])
    return results, failed, missing


def column(res, name):
    """
    One value of all fits as an array.

    Parameters
    ----------
    res : iterable of dict
        The results.
    name : str
        Name of the value.  Missing values are NaN.

    Returns
    -------
    x : numpy array
        The values.
    """
    return np.array([r.get(name, np.nan) for r in res], float)


def injections(rep, results, outdir):
    """
    Checks with injected spectra.

    Parameters
    ----------
    rep : Report object
        The report.
    results : dict
        All results.
    outdir : str
        Directory of the figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, model in zip(axes, ['cannon', 'payne']):
        res = list(results['inject_'+model].values())
        dv = column(res, 'vrel')-column(res, 'true_vrel')
        pull = dv/column(res, 'vrelerr')
        teff, feh, snr = [column(res, 'true_'+n) if n != 'snr' else column(res, n) for n in ['teff', 'feh', 'snr']]
        met = 'feh' if model == 'cannon' else 'fe_h'
        section = 'Injections, '+model.capitalize()
        # Hot stars have few lines, so their RVs are allowed to be worse
        groups = {'cool stars': ((teff < 8000) & (feh > -1.5), 0.10), 'metal-poor stars': (feh <= -1.5, 0.3),
                  'hot stars': (teff >= 8000, 1.0)}
        for name, (sel, goal) in groups.items():
            n = sel.sum()
            if n == 0:
                rep.check(section, name+', no results', 0, np.nan, 0)
                continue
            rep.check(section, name+', RV offset', n, np.median(dv[sel]), goal, 'km/s')
            rep.check(section, name+', RV scatter / uncertainty', n, sigma(pull[sel]), 1.5)
            rep.check(section, name+', fraction with RV wrong by >20 km/s', n, np.mean(np.abs(dv[sel]) > 20), 0.02)
            rep.check(section, name+', Teff offset', n, 100*np.median((column(res, 'teff')/teff-1)[sel]), 2, '%')
            if name != 'hot stars':
                rep.check(section, name+', logg offset', n, np.median((column(res, 'logg')-column(res, 'true_logg'))[sel]), 0.1, 'dex')
                rep.check(section, name+', [Fe/H] offset', n, np.median((column(res, met)-feh)[sel]), 0.05, 'dex')
        for s, color, marker in [(20, GRAY, '^'), (50, ORANGE, 's'), (100, BLUE, 'o')]:
            k = snr == s
            ax.plot(teff[k]*(1+0.012*(np.log2(s/50))), dv[k], marker, color=color, ms=4, mfc='none', label='S/N = %d' % s)
        ax.axhline(0, color='k', lw=0.7)
        ax.set(xscale='log', yscale='symlog', xlabel='Injected Teff (K)', title=model.capitalize())
        ax.set_yscale('symlog', linthresh=1)
        ax.set_xticks([4000, 6000, 10000, 20000, 30000], ['4000', '6000', '10000', '20000', '30000'])
        ax.minorticks_off()
    axes[0].set_ylabel('Fitted - injected RV (km/s)')
    axes[0].legend(frameon=False)
    fig.savefig(os.path.join(outdir, 'injections.png'), dpi=150)


def repeats(rep, results, outdir):
    """
    Checks with repeat visits, against DR17 and Gaia velocities.

    Parameters
    ----------
    rep : Report object
        The report.
    results : dict
        All results.
    outdir : str
        Directory of the figure.
    """
    visits, stars = reference('visits'), reference('stars')
    gaia = {s['APOGEE_ID']: float(np.ma.filled(s['GAIA_RV'], np.nan)) for s in stars}
    # DR17 scatter shows which stars are binaries
    ids = np.array(visits['APOGEE_ID'])
    v17 = np.array(visits['VHELIO'], float)
    binary = {i for i in np.unique(ids) if np.std(v17[ids == i]) > 1.0}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for model, color, marker in [('cannon', BLUE, 'o'), ('payne', ORANGE, 's')]:
        res = results['visits_'+model]
        keep = np.array([f[:-5] in res and i not in binary for f, i in zip(visits['FILE'], ids)])
        section = 'Repeat visits, '+model.capitalize()
        if keep.sum() == 0:
            rep.check(section, 'no results', 0, np.nan, 0)
            continue
        r = [res[f[:-5]] for f in visits['FILE'][keep]]
        i, old, snr = ids[keep], v17[keep], np.array(visits['SNR'][keep], float)
        lco = np.array(visits['TELESCOPE'][keep]) == 'lco25m'
        v, err = column(r, 'vhelio'), column(r, 'vrelerr')
        # Residuals from the median of each star, corrected for the lost degree of freedom
        resid, dgaia, scatter, meansnr = np.full(len(v), np.nan), [], [], []
        for star in np.unique(i):
            k = i == star
            if k.sum() < 3:
                continue
            resid[k] = (v[k]-np.median(v[k]))*np.sqrt(k.sum()/(k.sum()-1))
            scatter.append(sigma(v[k]))
            meansnr.append(np.median(snr[k]))
            dgaia.append(np.median(v[k])-gaia[star])
        ok = np.isfinite(resid)
        dgaia = np.array(dgaia)[np.isfinite(dgaia)]
        rep.check(section, 'visit-to-visit scatter, S/N > 50', (ok & (snr > 50)).sum(), sigma(resid[ok & (snr > 50)]), 0.15, 'km/s')
        rep.check(section, 'fraction of visits off by >5 km/s', ok.sum(), np.mean(np.abs(resid[ok]) > 5), 0.01)
        for name, sel in [('APO', ~lco), ('LCO', lco)]:
            rep.check(section, name+' offset from DR17', sel.sum(), np.median((v-old)[sel]), 0.1, 'km/s')
        rep.check(section, 'scatter relative to DR17', len(v), sigma(v-old), 0.1, 'km/s')
        rep.check(section, 'offset from Gaia', len(dgaia), np.median(dgaia), 0.5, 'km/s')
        rep.check(section, 'scatter relative to Gaia', len(dgaia), sigma(dgaia), 1.0, 'km/s')
        rep.check(section, 'scatter / uncertainty', ok.sum(), sigma(resid[ok]/err[ok]), 3.0)
        axes[0].plot(meansnr, scatter, marker, color=color, ms=5, mfc='none', label=model.capitalize())
        axes[1].plot(snr, v-old, marker, color=color, ms=3, mfc='none')
    axes[0].set(xscale='log', yscale='log', xlabel='Median visit S/N', ylabel='RV scatter of each star (km/s)')
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color='k', lw=0.7)
    axes[1].set(xscale='log', xlabel='Visit S/N', ylabel='Doppler - DR17 RV (km/s)', ylim=(-1.5, 1.5))
    for ax in axes:
        ax.set_xticks([20, 50, 100, 200, 500], ['20', '50', '100', '200', '500'])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.savefig(os.path.join(outdir, 'repeats.png'), dpi=150)


def labels(rep, results, outdir):
    """
    Checks of the labels against ASPCAP and cluster metallicities.

    Parameters
    ----------
    rep : Report object
        The report.
    results : dict
        All results.
    outdir : str
        Directory of the figures.
    """
    stars = reference('stars')
    ids = np.array(stars['APOGEE_ID'])
    ref = {c: np.array(np.ma.filled(stars[c].astype(float), np.nan)) for c in stars.colnames if stars[c].dtype.kind == 'f'}
    ref['ALPHA_H'] = ref['ALPHA_M']+ref['M_H']
    fit = {}
    for task in ['stars_cannon', 'stars_payne', 'stars_full']:
        r = [results[task].get(i, {}) for i in ids]
        fit[task] = {n: column(r, n) for n in set().union(*[set(x) for x in r]) if n != 'ok'}
    groups = {'giants': (ref['FE_H'] > -1) & (ref['LOGG'] < 3.8), 'metal-poor giants': (ref['FE_H'] <= -1) & (ref['LOGG'] < 3.8),
              'dwarfs': ref['LOGG'] >= 3.8}
    sections = {'stars_cannon': 'Cannon', 'stars_payne': 'Payne', 'stars_full': 'Payne with all elements'}
    goals = {'teff': ('TEFF', 100, 'K'), 'logg': ('LOGG', 0.2, 'dex'), 'vturb': ('VMICRO', 0.3, 'km/s'),
             'feh': ('FE_H', 0.1, 'dex'), 'fe_h': ('FE_H', 0.1, 'dex'), 'alpha_h': ('ALPHA_H', 0.1, 'dex')}
    for el in ['c', 'n', 'o', 'mg', 'al', 'si', 'ca', 'mn', 'ni']:
        ref[el.upper()+'_H'] = ref[el.upper()+'_FE']+ref['FE_H']
        goals[el+'_h'] = (el.upper()+'_H', 0.1, 'dex')
    for task, name in sections.items():
        dt = np.abs(fit[task].get('teff', np.full(len(ids), np.nan))-ref['TEFF'])
        dt = dt[np.isfinite(dt)]
        rep.check(name+' minus ASPCAP', 'fraction with Teff wrong by >1000 K', len(dt), np.mean(dt > 1000) if len(dt) else np.nan, 0.01)
        for g, sel in groups.items():
            for lab, (col, goal, unit) in goals.items():
                if lab in fit[task]:
                    d = (fit[task][lab]-ref[col])[sel]
                    d = d[np.isfinite(d)]
                    rep.check(name+' minus ASPCAP', '%s, %s offset' % (g, lab), len(d), np.median(d) if len(d) else np.nan, goal, unit)

    # Clusters
    cl = np.array(stars['SAMPLE']) == 'cluster'
    names = sorted(set(stars['MEMBER'][cl]), key=lambda n: ref['LIT_FEH'][cl & (stars['MEMBER'] == n)][0])
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for (task, name), color, marker, dx in zip(sections.items(), [BLUE, ORANGE, GRAY], 'os^', [-0.15, 0, 0.15]):
        met = fit[task].get('feh' if task == 'stars_cannon' else 'fe_h')
        if met is None:
            continue
        for k, n in enumerate(names):
            sel = cl & (np.array(stars['MEMBER']) == n)
            d = (met-ref['LIT_FEH'])[sel]
            d = d[np.isfinite(d)]
            if len(d) == 0:
                continue
            rep.check('Cluster [Fe/H] minus literature', '%s, %s' % (n, name), len(d), np.mean(d), 0.1, 'dex')
            ax.errorbar(k+dx, np.mean(d), yerr=np.std(d), fmt=marker, color=color, ms=5, lw=1, label=name if k == 0 else None)
    ax.axhline(0, color='k', lw=0.7)
    ax.set_xticks(range(len(names)), ['%s\n%.2f' % (n, ref['LIT_FEH'][cl & (np.array(stars['MEMBER']) == n)][0]) for n in names], fontsize=7)
    ax.set_ylabel('[Fe/H] - literature (dex)')
    ax.legend(frameon=False)
    fig.savefig(os.path.join(outdir, 'clusters.png'), dpi=150)

    # Default Payne fits against ASPCAP
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), constrained_layout=True)
    for ax, lab in zip(axes, ['teff', 'logg', 'fe_h', 'alpha_h']):
        for (g, sel), color, marker in zip(groups.items(), [BLUE, ORANGE, GRAY], 'os^'):
            if lab in fit['stars_payne']:
                ax.plot(ref['TEFF'][sel], (fit['stars_payne'][lab]-ref[goals[lab][0]])[sel], marker, color=color, ms=4, mfc='none', label=g)
        ax.axhline(0, color='k', lw=0.7)
        # Fits that are far off are left out of the figure, and counted in the title
        limit = {'teff': 1000, 'logg': 1.5}.get(lab, 0.7)
        noff = np.sum(np.abs(fit['stars_payne'].get(lab, np.zeros(1))-ref[goals[lab][0]]) > limit)
        ax.set(xlabel='ASPCAP Teff (K)', ylim=(-limit, limit), title='Payne - ASPCAP %s (%d outside)' % (lab, noff))
        ax.invert_xaxis()
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(outdir, 'aspcap.png'), dpi=150)


def main(workdir, accept=False):
    """
    Make the report.

    Parameters
    ----------
    workdir : str
        Working directory of the validation.
    accept : bool, optional
        Save the values that miss their goal as known problems.  Default is False.

    Returns
    -------
    status : int
        1 if any check failed, otherwise 0.
    """
    outdir = os.path.join(workdir, 'report')
    os.makedirs(outdir, exist_ok=True)
    results, failed, missing = load(workdir)
    rep = Report()
    ntot = missing+len(failed)+sum(len(r) for r in results.values())
    rep.check('Completeness', 'fraction of fits that crashed', ntot, len(failed)/ntot, 0.0)
    rep.check('Completeness', 'fraction of fits that were not run', ntot, missing/ntot, 0.0)
    injections(rep, results, outdir)
    repeats(rep, results, outdir)
    labels(rep, results, outdir)
    hours = sum(r['time'] for t in results.values() for r in t.values())/3600
    notes = ['%d fits, %.1f hours of fitting time in total' % (ntot-missing, hours)]
    notes += ['median time of %s: %.1f s' % (t, np.median([x['time'] for x in r.values()])) for t, r in results.items() if r]
    notes += ['crashed: '+f for f in failed[:10]]
    nfail = rep.write(outdir, notes)
    if accept:
        new = {r[0]+': '+r[1]: round(1.15*abs(r[3]), 4) for r in rep.rows
               if r[6] != 'PASS' and r[0] != 'Completeness' and np.isfinite(r[3])}
        with open(ACCEPTED_FILE, 'w') as f:
            json.dump(new, f, indent=1)
    return 1 if nfail else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], '--accept' in sys.argv))
