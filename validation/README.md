# Science validation

These scripts check doppler against real stars and injected spectra. They take about 15 core-hours, so run them on a
cluster, before a release or after a change of the fitting code. The quick tests are in `doppler/tests`.

| Task | Fits | What it checks |
|---|---|---|
| `inject_cannon`, `inject_payne` | 288 | Known labels and RVs are recovered, for cool, metal-poor and hot stars at S/N 20-100 |
| `visits_cannon`, `visits_payne` | 798 | RV repeatability with 399 DR17 visits of 70 stars, and offsets from DR17 and Gaia DR3 |
| `stars_cannon`, `stars_payne`, `stars_full` | 456 | Labels of 152 DR17 stars against ASPCAP, and [Fe/H] of 16 clusters against the literature |

## Running

    python validation/run_validation.py download WORKDIR      # DR17 spectra, about 0.7 GB
    cd WORKDIR
    sbatch -A ACCOUNT -p PARTITION REPOSITORY/validation/run_validation.sbatch REPOSITORY WORKDIR PYTHON
    python REPOSITORY/validation/report.py WORKDIR

Finished fits are skipped, so an interrupted run can be submitted again. **Use a new WORKDIR, or remove
`WORKDIR/results`, after changing the code.** The Payne model files must be installed.

## Reading the report

`WORKDIR/report/report.md` lists the checks, and there are four figures. Each check is PASS (meets the goal), KNOWN
(misses the goal, but is not worse than the value in `accepted.json`) or FAIL (worse than that). `report.py` ends with
status 1 if anything fails. When a known problem is fixed, or a new one is understood and accepted, update the file with
`report.py WORKDIR --accept`. Look at the failures first: this accepts all of them.

`reference/` has the reference values. `make_reference.py` made them, and is only needed to change the sample.
