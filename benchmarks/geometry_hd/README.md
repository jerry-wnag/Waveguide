# Geometry and high-dimensional experiment audit

This audit accompanies *Waveguide Clustering of Mixed-Dimensional Point Clouds*. It covers ABC CAD baselines with a wider cluster-count search, paired contact and gap scenes, same-dimensional intersections, COIL-20, and nonlinear dynamics.

- [Download the original audit archive](Waveguide_Geometry_HD_Audit.zip)
- [Reproduction guide](REPRODUCTION.md)
- [ABC experiment script](geometry_abc.py) and [high-dimensional experiment script](geometry_hd.py)
- [Audit report](Waveguide_Geometry_HD_Report.md)

The archive contains the case-level predictions and scores, summary tables, and comparison figures. Unpack it and run `python analyze.py` to recompute ARI for 838 saved fit records. The [reproduction guide](REPRODUCTION.md) identifies the Waveguide commit, dependency versions, and upstream sources for the ABC STEP models and COIL-20 matrix.

SHA-256 for the archive is `8268a1611a99e9a201ab3928ea42814d6608145f9796a2b9ebf28b2da680d92d`.
