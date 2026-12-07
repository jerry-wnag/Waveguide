# Reproduction

The audit contains fitted labels, scores, the geometry scripts and the vector figure. The COIL-20 image matrix and the STEP source files are available from their cited sources.

## Review the archived fits

Run `python analyze.py` with NumPy, SciPy and scikit-learn. It checks the saved ARI for each new fit and writes the summary and paired intervals. Run `python plot_comparison.py` with Matplotlib and Noto Sans to redraw the PDF, SVG and PNG.

## Repeat the fits

Use Python 3.12 with NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. The Waveguide engine is available at commit `a11b0f300d11ea003f253cd44669a0df6d5cc53f`. Install that project or add its checkout to `PYTHONPATH`. Set `WG_REPO_DIR` to the checkout for the frozen baseline parameter file. [Waveguide checkout](https://github.com/jerry-wnag/Waveguide/tree/a11b0f300d11ea003f253cd44669a0df6d5cc53f)

For ABC, set `WG_ABC_COHORT` to the directory containing `clouds/<part>.npz` from the archived STEP evaluation. Set `WG_ABC_VOXELS` to the regular-voxel run directory containing `volumes/<part>.npz` and its sampling JSON. Set `WG_ABC_ARCHIVE` to the published per-part CSV. The cohort and regular-voxel protocol are specified in the repository. [ABC reproduction instructions](https://github.com/jerry-wnag/Waveguide/tree/main/benchmarks/abc_voxel)

For COIL-20, save the authors' public matrix as `inputs/coil20.mat`. Its SHA-256 is `4a3eff17e455c230560c153b323087abf35d3923fb9ded50c2e143370dea7bee`. The source contains 1,440 rows and 1,024 features. [Authors' COIL-20 matrix](https://github.com/HYfromLA/LAPD/blob/d678a0baa2a4d9b0134ff1719c80c42e78eda108/Data/Real/coil20.mat)

The scripts reuse existing per-case records. To time fresh fits, invoke them from a new copy of the audit with an empty results directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python geometry_abc.py abc
python geometry_abc.py contacts
python geometry_abc.py contacts_known_k
python geometry_hd.py paths
python geometry_hd.py coil
python geometry_hd.py dynamics
python geometry_hd.py dynamics_foreground
python analyze.py
python plot_comparison.py
```

The native replay spot check is recorded in `results/natively_replayed_abc.json`. The timing provenance column in `archived_grid.csv` identifies archived ABC timings. New timings cover fitting on the available coordinates.
