# Waveguide

I started Waveguide as a hobby project and built it for fun in my spare time.

Waveguide clusters point clouds containing curves, surfaces, and solids. It estimates both an instance label and an intrinsic dimension for each point. A thin part can touch a solid at locally comparable sample density, where distance or density alone may join the two parts. Waveguide uses observed directional continuation and local occupancy to test which connections have geometric support.

The repository archives the native 3D V1 estimator and the frozen arbitrary-ambient-dimension Waveguide-HD prototype. The packaged API uses the original engines, with a shared input convention and optional support plugins.

## Quickstart

Use Python 3.10 or newer. The native 3D path uses a C and C++ compiler. The portable path uses NumPy, SciPy, and scikit-learn. Install from the repository root.

```bash
python -m pip install -e '.[benchmarks]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.02_hd_50d_attractors --ambient 50 --seed 60217
```

```python
import numpy as np
from waveguide import WaveguideHD, WaveguideV1

with np.load("benchmarks/data/archive/verify_elbow.npz", allow_pickle=False) as sample:
    points = sample["points"]

native = WaveguideV1().fit(points, seed=8305)
portable = WaveguideHD(portable=True, reject_noise=False).fit(points, seed=8305)
print(native.labels, portable.dimensions)
```

Rows in `labels` and `dimensions` follow the input order. Waveguide-HD uses instance label `-1` and dimension `0` for rejected points by default. Its `force_assignment=True` fit option assigns rejected points to available foreground seeds. `Waveguide` is an alias for `WaveguideHD`.

## Native 3D comparison

Each method received the same six frozen validation scenes. The archive includes twelve additional development scenes. The PCA row with fixed `K=3` uses the configured cluster count. Dimension macro F1 applies to methods that estimate intrinsic dimension.

| Method | Foreground ARI | Dimension macro F1 | 1D instance IoU |
|---|---:|---:|---:|
| Waveguide v1.0 | **0.9994** | **0.9980** | **0.9893** |
| PCA, fixed `K=3` | 0.9895 | 0.9596 | 0.8547 |
| HDBSCAN | 0.9568 | — | 0.2527 |
| Tensor Voting | 0.9127 | 0.8902 | 0.8141 |
| TWO-NN auto | 0.8887 | 0.2634 | 0.8632 |
| PCA auto | 0.8831 | 0.9491 | 0.8077 |
| SMCE | 0.8610 | 0.2241 | 0.5043 |

[Waveguide results](benchmarks/reference/v1/waveguide.csv) · [Comparison results](benchmarks/reference/v1/six_baselines.csv) · [Frozen settings](benchmarks/data/v1_baselines.json)

## FreeCAD assembly

The demo rotates and rescores the same sampled rod, bucket panel, and base in the separated and tangent-contact poses. On the six contact-pose grid runs, rod IoU averaged **0.9482** for Waveguide and **0.0288** for HDBSCAN. Full-scene ARI averaged **0.9156** and **0.9508**, respectively. One native run lost the main base volume cluster. The included point sample and contact geometry allow replay on a machine with a C/C++ compiler. The FreeCAD source model is available upstream.

![FreeCAD separated and tangent-contact sample comparison](assets/cad_contact.png)

```bash
python -m examples.01_cad_assembly_contact --trials 1
```

[CAD results](benchmarks/reference/cad/contact_metrics.csv) · [Model and sample provenance](docs/data_sources.md)

## ABC CAD voxel sampling

On 60 matched ABC parts, replacing only the 1,280 interior points per part with regular voxel centers changed Waveguide's 3D recall from **0% to 39.62%**, mixed-instance ARI from **0.0426 to 0.1978**, and median fit CPU time from **14.71 s to 6.32 s**. Tensor Voting with spectral partitioning scored **0.0635** ARI on the same regular-grid inputs. The benchmark also records thin-part failures, edge and face points labeled 3D, and the separate `5.775h` sensitivity check. [ABC benchmark and reproduction](benchmarks/abc_voxel/README.md) · [Per-part results](benchmarks/abc_voxel/reference/per_part.csv)

## Noisy 50D dynamics

This synthetic example observes a limit cycle, an invariant torus, and a solid attracting set through a nonlinear map into 50 dimensions. Across three seeds with 30% uniform clutter and (0.30h) RMS observation noise, Waveguide-HD recorded **0.9452** foreground ARI, **0.9891** 1D IoU, and **0.9840** dimension macro F1. HDBSCAN and SMCE-local recorded **0.1761** and **0.1237** foreground ARI. Waveguide-HD returned four clusters per seed for three reference structures. The figure shows one seed, projected to 3D for display.

![50D dynamics reference and fitted labels in a shared PCA projection](assets/hd_dynamics_50d.png)

[50D results](benchmarks/reference/hd/dynamics50/dynamics.csv) · [HD methods and limits](docs/high_dimensional_cn.md)

## Geometry and high-dimensional experiment audit

The archive contains the scripts, prediction labels, and scores for the expanded ABC baseline comparison, paired contact cases, same-dimensional intersections, COIL-20, and nonlinear dynamics. [Download and reproduction guide](benchmarks/geometry_hd/README.md)

## Sampling, identifiability and plugin experiments

[Experiment summaries, paired results and replay](benchmarks/identifiability/README.md) · [When can two underlying structures produce the same observations? (中文)](docs/identifiability_cn.md)

The archive covers sampling resolution on ABC, wire retention on DALES, 50D certificate ownership, motion data and two camera heights in MPI3D-Real. A 16-component PCA input improved Waveguide-HD Smooth over its pixel baseline in both camera settings. Its ARI lead over HDBSCAN did not carry over to the second camera. These experiments leave the frozen estimators unchanged.

## WG-HD probe purity and adaptive sampling

[Six experiments, from Gini impurity and Shannon entropy to the scale8 holdout](benchmarks/hd_experiments/README.md) · [Results](benchmarks/hd_experiments/wg_active/holdout_summary.csv) · [Complete data](benchmarks/hd_experiments/evidence/)

These synthetic experiments compare static neighborhoods, probe trajectories, geometric certification and adaptive refitting. The experimental variants do not change the frozen estimators.

## Reproduce the archive

| Scope | Command |
|---|---|
| Three examples | `python -m examples.01_cad_assembly_contact`, `python -m examples.02_hd_50d_attractors`, `python -m examples.03_custom_oracle_plugin` |
| 18 cases, seven native methods | `python -m benchmarks.run_v1_synthetic_18` |
| Rotated sheet and solid-corner stress | `python -m benchmarks.run_tri_sheet_stress` |
| 50k/100k indexed trials | `python -m benchmarks.run_scalability_100k` |
| Simulated LiDAR and T-web | `python -m benchmarks.run_domain_boundaries` |
| Add Hopkins 155 | Append `--hopkins-dir /path/to/data` to the domain command |

The indexed 3D benchmark recorded approximately **7.00 s** for 50k points and **14.12 s** for 100k points on the archived machine. These are two measured sizes in the replicated-scene family. The simulated sensor and cosmology scenes test different observation and reference-label regimes. The two Hopkins 155 motion sequences with injected uniform outliers yielded foreground ARI **0.0674** for Waveguide-HD and **0.5378** for HDBSCAN.

[Indexed timing](benchmarks/reference/v1/indexed_scalability.csv) · [Boundary results](benchmarks/reference/science/simulation_metrics.csv) · [Hopkins results](benchmarks/reference/hd/hopkins/hopkins.csv)

[Local propositions](docs/propositions.md) · [Support plugin guide](docs/plugin_guide.md) · [Frozen source recovery](docs/archive/README.md) · [MIT license](LICENSE)
