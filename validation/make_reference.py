"""
Make the reference tables of the science validation.

Writes ``reference/stars.ecsv`` (DR17 ASPCAP labels, literature metallicities of
the clusters and Gaia DR3 radial velocities) and ``reference/visits.ecsv`` (the
DR17 visits of the stars that were observed at least four times).  Both files are
in the repository, so this only needs to be run again to change the sample.

Examples
--------
::

    python make_reference.py sample.fits /path/to/apStar/files

Notes
-----
The input sample is a table with columns of the DR17 allStar catalog plus LIT_FEH
(literature [Fe/H] of the cluster) and SAMPLE ('cluster' or 'field').
"""

import csv
import io
import os
import sys
import urllib.parse
import urllib.request
from glob import glob

import numpy as np
from astropy.io import fits
from astropy.table import Table

HERE = os.path.dirname(os.path.abspath(__file__))
# The ESA archive and its mirror at Heidelberg
GAIA_TAP = ['https://gea.esac.esa.int/tap-server/tap/sync', 'https://gaia.ari.uni-heidelberg.de/tap/sync']
MIN_VISITS = 4     # stars with fewer visits are not used for the repeatability
MAX_VISITS = 8     # largest number of visits per star
ELEMENTS = ['C', 'N', 'O', 'NA', 'MG', 'AL', 'SI', 'S', 'K', 'CA', 'TI', 'V', 'CR', 'MN', 'CO', 'NI', 'CE']


def gaia_velocities(ids):
    """
    Gaia DR3 radial velocities from the archive's own 2MASS cross-match.

    Parameters
    ----------
    ids : list of str
        APOGEE IDs, '2M' followed by the 2MASS designation.

    Returns
    -------
    rv : dict
        ``{APOGEE ID: (rv, error)}`` in km/s.  Stars without an RV are left out.
    """
    names = ','.join("'%s'" % i[2:] for i in ids)
    query = ('SELECT x.original_ext_source_id, g.radial_velocity, g.radial_velocity_error '
             'FROM gaiadr3.tmass_psc_xsc_best_neighbour AS x '
             'JOIN gaiadr3.gaia_source AS g USING (source_id) '
             'WHERE x.original_ext_source_id IN (%s) AND g.radial_velocity IS NOT NULL' % names)
    data = urllib.parse.urlencode({'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv', 'QUERY': query}).encode()
    for url in GAIA_TAP:
        try:
            with urllib.request.urlopen(url, data=data, timeout=300) as r:
                rows = list(csv.reader(io.StringIO(r.read().decode())))[1:]
            return {'2M'+r[0]: (float(r[1]), float(r[2])) for r in rows}
        except (OSError, ValueError, IndexError) as e:
            print('Gaia query failed at', url, e)
    print('WARNING: no Gaia velocities, run this script again later')
    return {}


def main(samplefile, stardir):
    """
    Write the two reference tables.

    Parameters
    ----------
    samplefile : str
        FITS table with the sample.
    stardir : str
        Directory with the DR17 apStar/asStar files, whose headers list the visits.
    """
    samp = Table.read(samplefile)
    for c in samp.colnames:
        if samp[c].dtype.kind in 'SU':
            samp[c] = np.char.strip(np.array(samp[c]).astype(str))
    ids = list(samp['APOGEE_ID'])
    gaia = gaia_velocities(ids)
    print('%d of %d stars have a Gaia RV' % (len(gaia), len(ids)))
    stars = samp[['APOGEE_ID', 'TELESCOPE', 'FIELD', 'NVISITS', 'SNR', 'SAMPLE', 'MEMBER', 'LIT_FEH',
                  'TEFF', 'LOGG', 'VMICRO', 'VSINI', 'M_H', 'ALPHA_M', 'FE_H']+[e+'_FE' for e in ELEMENTS]]
    stars['GAIA_RV'] = [gaia.get(i, (np.nan, np.nan))[0] for i in ids]
    stars['GAIA_RVERR'] = [gaia.get(i, (np.nan, np.nan))[1] for i in ids]

    visits = []
    files = {os.path.basename(f)[:-5].split('-dr17-')[1]: f for f in glob(os.path.join(stardir, 'a?Star-dr17-*.fits'))}
    stars['STARFILE'] = [os.path.basename(files[i]) for i in ids]
    for star in stars:
        h = fits.getheader(files[star['APOGEE_ID']])
        n = h['NVISITS']
        if n < MIN_VISITS:
            continue
        # Spread evenly over all of the visits
        for i in np.unique(np.linspace(1, n, min(n, MAX_VISITS)).round().astype(int)):
            visits.append((star['APOGEE_ID'], h['SFILE%d' % i], star['TELESCOPE'], star['FIELD'], h['DATE%d' % i][:10],
                           h['SNRVIS%d' % i], h['BC%d' % i], h['VRAD%d' % i], h['VERR%d' % i], h['VHELIO%d' % i]))
    visits = Table(rows=visits, names=['APOGEE_ID', 'FILE', 'TELESCOPE', 'FIELD', 'DATE', 'SNR', 'BC', 'VREL',
                                       'VRELERR', 'VHELIO'])
    print('%d visits of %d stars' % (len(visits), len(np.unique(visits['APOGEE_ID']))))
    os.makedirs(os.path.join(HERE, 'reference'), exist_ok=True)
    for tab, name in [(stars, 'stars'), (visits, 'visits')]:
        for c in tab.colnames:
            if tab[c].dtype.kind == 'f':
                tab[c].info.format = '.4f'
        tab.meta = {}
        tab.write(os.path.join(HERE, 'reference', name+'.ecsv'), overwrite=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])
