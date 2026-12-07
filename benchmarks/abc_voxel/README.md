# ABC CAD voxel sampling benchmark

On the same 60 ABC parts, replacing the solid-interior samples with regular voxel centers raised frozen Waveguide's mixed-instance ARI from 0.0426 to 0.1978 and its 3D recall from 0% to 39.62%. Median fit CPU time fell from 14.714 s to 6.321 s. The highest competing ARI on the regular-grid inputs was 0.0635 from Tensor Voting with spectral partitioning.
The four-panel overview and five-objective supplement are available in PDF, SVG, and PNG. [Pareto figures, captions, and plotting sources](pareto/README.md)

## Inputs and scoring

The cohort contains 60 valid, closed, single-solid models with sharp edges, drawn in a seeded order from the first 1,000 STEP entries in ABC chunk 0000. The same 113,372 edge and face points appear in each input. Each part receives 1,280 solid-interior points, for 190,172 points per sampling condition. The three conditions use independent uniform interior samples, regular voxel centers, or lightly jittered versions of the same centers. The voxel phase and pitch are chosen by occupied-site count. Jittered points that would leave the solid retain their centers. The CAD inclusion test uses the tessellated boundary and checks the B-rep near that boundary. [Cohort and STEP hashes](data/selected.json) · [Screening log](data/geometry_screen.jsonl) · [Sampling records](reference/sampling.json) · [ABC](https://deep-geometry.github.io/abc-dataset/)

Each sharp edge, CAD face, and solid interior has a reference instance ID and dimension. Methods receive only XYZ. ARI uses the reference instance IDs, and dimension macro F1 weights the three dimensions equally. HDBSCAN's unassigned points are mapped to the nearest assigned point. Local PCA is a pointwise dimension baseline. Scores are means over parts. Fit timings are medians of single-thread CPU time and exclude CAD sampling, scoring, and native compilation. The baseline replay reproduced all archived uniform predictions it could compare. [Frozen parameters](../data/v1_baselines.json) · [Replay checks](reference/baseline_replay_checks.json)

## Instance clustering

| Method | Uniform ARI | Voxel ARI | Jittered voxel ARI |
|---|---:|---:|---:|
| Waveguide v1.0.0 | 0.0426 | **0.1978** | **0.1942** |
| HDBSCAN | 0.0104 | 0.0209 | 0.0260 |
| PCA spectral Auto-K | 0.0392 | 0.0407 | 0.0418 |
| TWO-NN Auto-K | 0.0357 | 0.0392 | 0.0416 |
| Tensor Voting with spectral partitioning | **0.0430** | 0.0635 | 0.0594 |
| SMCE-local | 0.0351 | 0.0366 | 0.0361 |

On the regular grids, Waveguide's ARI increased by 0.1552 on average, compared with 0.0205 for Tensor Voting and 0.0105 for HDBSCAN. Waveguide scored above Tensor Voting on 55/60 parts. Their mean paired gap was 0.1343 with a 95% part-bootstrap interval of [0.1054, 0.1641]. The frozen eigengap settings for PCA spectral, TWO-NN, and Tensor Voting search over 2–8 clusters. The full CAD reference has more than eight instances on 58/60 parts. HDBSCAN and Waveguide can return counts outside that range. [1,260 per-part method records](reference/per_part.csv) · [Summary](reference/summary.csv) · [Paired differences](reference/paired.csv)

## Dimension and runtime on regular voxels

| Method | Dimension macro F1 | 3D recall | Edge/face points labeled 3D | CPU time |
|---|---:|---:|---:|---:|
| Waveguide v1.0.0 | **0.3686** | 39.62% | 16.64% | 6.3208 s |
| HDBSCAN | — | — | — | 0.0836 s |
| PCA spectral Auto-K | 0.2045 | 90.65% | 86.46% | 0.1430 s |
| TWO-NN Auto-K | 0.2104 | 95.25% | 88.71% | 0.1449 s |
| Tensor Voting with spectral partitioning | 0.2356 | 1.90% | 0.80% | 0.2110 s |
| SMCE-local | 0.2542 | 7.55% | 3.81% | 0.6684 s |
| Local PCA, pointwise | 0.2235 | 90.09% | 87.00% | 0.0412 s |

On the jittered grids, Waveguide's macro F1 was 0.3481 and its 3D recall was 36.88%. The corresponding SMCE-local values were 0.2233 and 0%. TWO-NN reached 95.77% 3D recall with 89.01% of edge and face points labeled 3D. These are whole-cloud results with all strata present. [All sampling conditions](reference/summary.csv)

## Sensitivity to coverage and interior depth

- The regular grid produced 3D labels on 31/60 parts. One part reached at least 90% interior recall in the mixed input. With the same voxel positions and only the interior points present, 24/60 parts reached that threshold and mean recall was 44.65%. On pure uniform interior samples, mean recall was zero. In a controlled cuboid with 1,280 points, eight uniform draws gave 0% recall. Eight regular grids and eight jittered grids each gave 100%. [Interior-only runs](reference/interior_per_part.csv) · [Cuboid sampling control](reference/cuboid_sampling_control.csv)
- The 25 parts whose 90th-percentile interior depth was below one nominal voxel spacing had 2.87% mean 3D recall on regular grids. The remaining 35 averaged 65.86%. Depth is the distance from original uniform interior samples to the triangulated CAD boundary, divided by the nominal spacing `(solid volume / 1280)^(1/3)`. One thin plate fits just one layer of voxel centers in its thickness direction. [Depth groups](reference/voxel_diagnostics.json)
- Regular-grid fit time improved on 57/60 parts, with a median paired speedup of 2.03×. The median seed count fell from 1,968 to 772. Waveguide still took substantially more CPU time than each of the frozen competing methods. [Waveguide sampling and runtime summary](reference/voxel_summary.csv)

![Paired 3D recall, ARI, CPU time and intermediate-shell changes on the same 60 parts](../../assets/abc_voxel_pairs.png)

## Optional `5.775h` ablation

The experimental shell is evaluated after an original chord rejection using the same captured probe steps, tolerances, and inball test. With regular voxels it raised recall from 39.62% to 41.09%, adding one part with detected 3D. With jittered voxels it raised recall from 36.88% to 40.62%, adding three parts. The uniform inputs remained at zero. Among the 29 failed regular-grid cases, 18 never proposed a volume candidate, so the added shell was unreachable. The 95% paired recall intervals for both grid variants include zero. Additional 3D assignments also included 1,098 edge/face points on regular grids and 1,834 on jittered grids. [Ablation runs](reference/radius_per_part.csv) · [Paired intervals](reference/voxel_paired.csv)

## Reproduce from STEP

Run from the repository root. The fitting code uses the public v1.0.0 implementation and a C/C++ compiler. Use a Python installation with FreeCAD, NumPy, and VTK for the two CAD sampling commands. Change `/usr/bin/python3` and `--freecad` to match your installation. The archived measurements used FreeCAD 1.0.0 and VTK 9.3 for sampling, and NumPy 2.3.5, SciPy 1.17.0, and scikit-learn 1.8.0 for fitting. CAD tessellation and the material mask near a trim can vary across kernel versions.

```bash
python -m pip install -e '.[benchmarks]'
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m benchmarks.abc_voxel.fetch_steps runs/abc/original
/usr/bin/python3 -m benchmarks.abc_voxel.sample_cad runs/abc/original
/usr/bin/python3 -m benchmarks.abc_voxel.resample runs/abc/original runs/abc/voxel
python -m benchmarks.abc_voxel.evaluate runs/abc/original runs/abc/voxel --stage v1
python -m benchmarks.abc_voxel.replay runs/abc/original runs/abc/voxel runs/abc/baselines
python -m benchmarks.abc_voxel.summary runs/abc/baselines
```

Append `--part 00000971` to `fetch_steps` and choose a fresh output directory for a one-part check. The final summary expects the full cohort. The public STEP mirror supplies the CAD files, with SHA-256 checked before sampling. [NYU ABC chunk 0000](https://archive.nyu.edu/handle/2451/44309) · [Individual STEP mirror](https://concept-collection.github.io/abc-step-1000/)

Reproduce the interior-only and intermediate-shell controls after the mixed-input V1 fit.

```bash
python -m benchmarks.abc_voxel.evaluate runs/abc/original runs/abc/voxel --stage interior
python -m benchmarks.abc_voxel.evaluate runs/abc/original runs/abc/voxel --stage radius
python -m benchmarks.abc_voxel.aggregate runs/abc/original runs/abc/voxel
```

The radius benchmark reuses the V1 prediction when the new shell is unreachable and leaves that row's rerun time blank. The source results contain 74 direct ablation fits and 106 unreachable rows. The first six models were directly rerun to check the no-trigger equivalence. The extra shell is defined in the benchmark code.
