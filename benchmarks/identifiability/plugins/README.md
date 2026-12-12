# Experimental plugins

These are the source files used in the paired experiments. They are separate from the installed Waveguide package. The experiment runners expect the corresponding input directories in the [replay workspace](../README.md#复算). The copies here are for browsing. Use the matching directories extracted from scripts.zip when re-running the experiments.

| Stage | Code | What changes |
|---|---|---|
| Input features | [run.py](repr/run.py) · [image.py](repr/image.py) · [holdout.py](repr/holdout.py) | PCA, local averaging, image pooling and diffusion coordinates before fitting |
| Geometric support | [LocalSupport](oracle/run.py) | Seed eligibility, support tolerance and forward center updates |
| Instance assignment | [Bridge](plug/bridge.py) · [witnesses](plug/features.py) · [Density and controls](plug/run.py) | Cluster labels after fitting, with frozen dimension predictions |

The scripts do not estimate camera noise from ground truth. The local scale used in the tolerance experiment is a heuristic. The density stage uses predicted dimensions. For a minimal example of the public API, see the [plugin guide](../../../docs/plugin_guide.md).
