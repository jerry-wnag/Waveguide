# Pattern Recognition manuscript reproduction

These runners accompany *Waveguide Clustering of Mixed-Dimensional Point
Clouds*. The native engine is the one tagged `v1.0.0`. The operator
interventions and the coarse-proxy experiment run through standalone benchmark
scripts.

## Setup

Start from the repository root on the paper supplement branch. The archived
fits used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. A C/C++
compiler is needed for native fits.

```bash
git clone --branch paper/pr-supplement https://github.com/jerry-wnag/Waveguide.git
cd Waveguide
python -m pip install -e '.[benchmarks]' numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 pandas threadpoolctl
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPRO=benchmarks/pr_supplement/reproduce
```

## ABC 60-part comparison

Follow the [ABC preparation instructions](../../abc_voxel/README.md#reproduce-from-step)
through `fetch_steps`, `sample_cad` and `resample`. The preparation uses the
original STEP files and the FreeCAD/VTK CAD sampling environment. The runner
reads `clouds/<id>.npz` under `--cohort` and `volumes/<id>.npz` under `--voxels`.

```bash
python "$REPRO/replay_abc.py" --cohort runs/abc/original/cohort \
    --voxels runs/abc/voxel --out runs/paper/abc_benchmark_per_case.csv
python "$REPRO/make_abc_table.py" runs/paper/abc_benchmark_per_case.csv --out runs/paper
```

The runner repeats PCA, TWO-NN and Tensor Voting with the wider eigengap
search, and the PCA tangent graph with HDBSCAN, on both uniform and regular
voxel interiors. It combines 480 freshly computed rows with 840 archived rows
for the seven original methods. To recompute the original seven methods, run
`benchmarks.abc_voxel.evaluate` and `benchmarks.abc_voxel.replay` as described
in the ABC preparation instructions. Then pass the resulting
`runs/abc/baselines/per_part.csv` through `--archive`. Prepare just one part
and pass `--part 00000162` for a small check.

`make_abc_table.py` writes the 22 rows of Table 4 as a CSV and a LaTeX table.
Each quality metric is averaged over parts, including the fraction of edge
and face points labeled 3D. The ABC Pareto figure uses pooled boundary-point
counts for that fraction. CPU times are part medians and fresh timings depend
on the machine. For the exact historical table, pass the 1,320-row
`abc_benchmark_per_case.csv` in the manuscript evidence to the same renderer.

## FreeCAD contact and operator interventions

The CAD failure replay uses the four point clouds in
[`Waveguide_CAD_Jitter_Audit.zip`](https://github.com/jerry-wnag/Waveguide/blob/audit/cad-jitter-noise/benchmarks/cad_jitter_noise/Waveguide_CAD_Jitter_Audit.zip).
The two paired replays use the recorded fit seeds. For the full assembly
comparison, run the [CAD contact example](../../../examples/01_cad_assembly_contact.py)
with `--trials 6`.

```bash
python "$REPRO/replay_cad_failures.py" /path/to/Waveguide_CAD_Jitter_Audit.zip \
    --out runs/paper/cad_failure_replay.csv
python "$REPRO/probe_ablation.py" --repo . --out runs/paper/operator_ablation.csv
python -m waveguide._engine.verify --group curves --out runs/paper/curves
```

The operator runner produces 60 records from the archived native scenes,
their 50-dimensional embeddings, and the 50D/100D dynamics cases. The
curvature runner produces 24 records from the six curved-sheet controls.

## Timings and remaining controls

```bash
python "$REPRO/replay_serial_timings.py" --out runs/paper/serial
python benchmarks/run_scalability_100k.py --out runs/paper/scalability
python "$REPRO/replay_coarse_proxy.py" --out runs/paper/coarse_proxy
```

The serial run alternates the position of Waveguide relative to the six
other methods across one warm-up and three measured repetitions per scene.
Use `--case verify_elbow --repeats 1` for a short run. The separate
coarse-proxy study reports the original and reduced point counts, quality
scores, and times. Use `--smoke` for its first 2,000-point case. The
[synthetic benchmark](../../run_v1_synthetic_18.py),
[triple-sheet and cube-corner stress test](../../run_tri_sheet_stress.py),
and [domain boundary runner](../../run_domain_boundaries.py) remain available.

The [geometry and HD audit](../../geometry_hd/REPRODUCTION.md) has the
paired contacts, same-dimensional intersections, COIL-20 and dynamics
code and records. The [supplement archives](../README.md) contain the
native cumulative interventions, annular-graph replay and continuation
trials, with their own inputs and instructions.

## Evidence checks and vector figures

If you have the companion `Waveguide_PR_Editable_Source.zip`, set
`EVIDENCE` to the extracted `Waveguide_PR_Revision/source/data` directory.
It contains the manuscript's complete set of archived per-case scores and
historical timing records.

```bash
EVIDENCE=/path/to/Waveguide_PR_Revision/source/data
python "$REPRO/verify_evidence.py" "$EVIDENCE"
python "$REPRO/make_abc_table.py" "$EVIDENCE/abc_benchmark_per_case.csv" --out runs/paper/archived
python "$REPRO/make_figures.py" "$EVIDENCE" --out runs/paper/figures
python benchmarks/abc_voxel/pareto/draw_pareto.py --out runs/paper/pareto
```

The evidence checker validates the recorded SHA-256 digests and headline
statistics. The figure runner exports Figures 1–3 and the ABC sampling
diagnostic as PDF and SVG. Figure 4 and the joint Pareto supplement use the
separately checked-in [Pareto data and plotting script](../../abc_voxel/pareto/README.md).
That last command can run directly from the public checkout.
