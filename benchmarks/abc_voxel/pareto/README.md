# Waveguide Pareto figures

[Four-panel main figure (PDF)](figures/Waveguide_Pareto_Atlas.pdf) · [Five-objective supplement (PDF)](figures/05_ABC_Joint_Pareto.pdf) · [Complete figure set (PDF)](figures/Waveguide_Pareto_Figures.pdf) · [Captions and runtime paragraph](Waveguide_Pareto_Captions.md)

![Waveguide Pareto four-panel overview](figures/Waveguide_Pareto_Atlas.png)

`figures/Waveguide_Pareto_Atlas.pdf` is the four-panel main figure. `figures/Waveguide_Pareto_Figures.pdf` contains the main figure, its four panels as standalone figures and the supplementary joint comparison. Each standalone figure is also available as a vector PDF, an editable SVG and a 300 dpi PNG. The overview has a 245 dpi PNG. `figures/pareto_membership.csv` records which observed points are non-dominated in each comparison. `Waveguide_Pareto_Captions.md` provides captions and the accompanying runtime paragraph.

| Figure | Comparison | How to read it |
| --- | --- | --- |
| 1 | Six synthetic mixed-dimensional validation cases | Minimize runtime and maximize ARI. Bubble area is proportional to 1D instance IoU. |
| 2 | Same 60 ABC parts under uniform and regular-voxel interior sampling | The arrow joins Waveguide's two measurements. The baseline frontier uses the voxel inputs. |
| 3 | ABC voxel 3D recall and boundary mislabeling | Each method contributes one operating point. The diagonal represents equal recall and false-3D rates. |
| 4 | ABC parts with zero 3D recall | Bars count parts by the ratio of P90 interior depth to nominal voxel spacing. The right axis gives cumulative share, with 100% aligned to 29 parts. |
| 5 | Supplementary five-objective ABC voxel comparison | Minimize CPU time and false-3D labels. Maximize mixed-instance ARI, dimension macro F1 and 3D recall. The top of each axis is better, with raw values tabulated below. |

## Data and measurement notes

- `data/synthetic.csv` follows the timing medians supplied for these figures, including 0.288 s for Waveguide. The archived six-case timing record has different medians.
- `data/abc.csv` stores the reported 60-part operating points. The shift is +0.1552 ARI. The 2.03× speedup is the median of paired per-part CPU ratios. The x coordinates are each layout's median fit CPU time.
- ABC instance labels distinguish sampled sharp edges, individual CAD faces and the solid interior. The median is 54 reference entities per part. Smoothly joined faces can have separate B-rep IDs.
- `data/abc_zero_recall_depth.csv` extracts the 29 zero-recall rows from the archived Waveguide v1.0.0 regular-voxel run. The depth ratio is $d_{90}/p_0$, with $d_{90}$ the P90 distance of interior samples to the CAD boundary and $p_0=(V/1280)^{1/3}$. The two groups contain 24 and 5 parts. These are descriptive depth groups.
- An observed method is dominated if another eligible method is at least as good on every objective and strictly better on at least one. HDBSCAN supplies instance labels. Pointwise PCA supplies dimension labels. Their complementary missing metrics leave five eligible methods for the joint comparison.

## Reproduce

Run from the extracted directory with Python 3.10+, NumPy and Matplotlib. The exported figures were generated with NumPy 2.3.5 and Matplotlib 3.10.8. Installing Noto Sans reproduces the primary font. SVG exports retain live text.

```bash
python -m pip install numpy matplotlib
python draw_pareto.py --out figures
```
