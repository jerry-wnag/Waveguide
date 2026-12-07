# Figure captions and runtime paragraph

## Main figure

**Waveguide performance on mixed-dimensional synthetic inputs and ABC CAD.** (A) Runtime and full-instance ARI on six synthetic validation cases. Bubble area is proportional to 1D instance IoU. (B) Comparison on the same 60 ABC parts, with 1,280 interior points per part and fixed edge and face samples. The arrow shows Waveguide's change from uniform interior samples to regular voxel centers. Mean ARI increases by 0.1552 and the median paired CPU speedup is 2.03×. ABC instance ARI uses fine-grained B-rep entity IDs, with 54 entities per part at the median and separate IDs for smoothly joined CAD faces. (C) True 3D interior recall and the fraction of true edge or face points predicted as 3D on regular voxels. The diagonal marks equal rates, and the inset separates the high-recall methods. Dashed blue lines in A–C connect observed non-dominated points. (D) Cumulative share and counts of the 29 regular-voxel parts with zero 3D recall, grouped by P90 interior depth divided by nominal voxel spacing. The first group contains 24 parts (82.8%).

## Supplementary figure

**Joint Pareto comparison on the 60 ABC regular-voxel inputs.** The axes show fit CPU time, instance ARI, dimension macro F1, the edge/face false-3D rate and 3D interior recall. The plotted scales run from worse at the bottom to better at the top within the observed range. All five methods with values for all five objectives are non-dominated. The table reports the unscaled values.

## Runtime paragraph for the results section

Waveguide v1.0 required a median of 6.32 s of fit CPU time per regular-voxel ABC part, compared with 0.0836 s for HDBSCAN and 0.2110 s for Tensor Voting with spectral clustering. In a separate replicated-scene test, increasing the input from 50,000 to 100,000 points raised indexed v1 runtime from 7.00 to 14.12 s (2.02×). In the v2 fixed-geometry densification test at 100,000 points, the physical voxel proxy reduced median runtime from 11.10 to 0.83 s. A follow-up with a compression gate on new dense inputs reduced the median from 11.06 to 0.79 s. On the 100,000-point scene with 150 replicated objects, the unguarded proxy changed median runtime from 13.23 to 13.27 s.

## Measurement records

- ABC timings, dimension scores and instance results come from the frozen baseline replay on the matched 60-part cohort.
- The indexed v1 measurements are from the replicated-scene comparison in `Waveguide_v1.0_submission_addendum.zip`.
- The v2 proxy measurements are from the fixed-geometry and replicated-scene comparisons and the compression-gate follow-up in `Waveguide_v2_routes_1_2_audit.zip`.
