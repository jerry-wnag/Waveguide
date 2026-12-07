"""50D continuation controls with explicit corner, crossing, and gap labels."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from waveguide._engine.evaluate import write_csv
from waveguide._engine.hd.metrics import metrics
from waveguide._engine.hd.oracle import RobustDistanceOracle
from waveguide._engine.hd.pipeline import GeometricCore, WaveguideHD


def fixtures():
    stride = .70
    p = np.arange(.20, 20., stride)
    cross = np.r_[-p, p]
    horizontal = np.column_stack((cross, np.zeros((len(cross), 2))))
    stem = np.column_stack((0 * p, p, 0 * p))
    arm = np.column_stack((-p, 0 * p, 0 * p))
    yield "right_angle", [arm, stem], [0, 0], [1, 1]
    phase = 2 * np.pi * (np.arange(120.) + np.random.default_rng(2657).uniform(.15, .85, 120)) / 120
    cycle = 6.3 * np.column_stack((np.cos(phase), np.sin(phase), np.zeros(len(phase))))
    yield "jittered_cycle", [cycle], [0], [1]
    yield "T_junction", [horizontal, stem], [0, 1], [1, 1]
    oblique = np.column_stack((.5 * cross, np.sqrt(.75) * cross, 0 * cross))
    yield "oblique_X", [horizontal, oblique], [0, 1], [1, 1]
    for factor in (2., 3., 4., 6.):
        left = np.column_stack((.2 - p, 0 * p, 0 * p))
        right = np.column_stack((p - .2 + factor * stride, 0 * p, 0 * p))
        yield f"vacuum_gap_{factor:g}_steps", [left, right], [0, 1], [1, 1]
    long, wide = np.meshgrid(np.arange(-10., 11.) * stride, np.arange(-10., 11.) * stride)
    sheet = np.column_stack((long.ravel(), wide.ravel(), np.zeros(long.size)))
    yield "line_touching_sheet", [np.column_stack((0 * p, 0 * p, -p)), sheet], [0, 1], [1, 2]


def run(out):
    rows = []
    for name, components, labels, dims in fixtures():
        xyz = np.vstack(components)
        truth = np.repeat(labels, [len(part) for part in components])
        dimensions = np.repeat(dims, [len(part) for part in components])
        for seed in (53, 751, 2027, 14407, 67009, 67777):
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(xyz))
            basis, _ = np.linalg.qr(rng.normal(size=(50, 3)))
            x = xyz[order] @ basis.T
            for mode in (False, True):
                model = WaveguideHD(
                    GeometricCore(out / "kernels", xyz_compatibility=False, line_continuation=mode),
                    RobustDistanceOracle(reject=False, centroids=False),
                )
                result = model.fit(x, seed=seed)
                row = {"case": name, "seed": seed, "line_recovery": mode,
                       "corner_relays": result.stats.get("line_corner_relays"),
                       **metrics(result.labels, truth[order], result.dimensions, dimensions[order])}
                rows.append(row)
    write_csv(out / "line_controls.csv", rows)
    for row in rows:
        if row["line_recovery"]:
            assert row["ari_all"] >= .97, row
            single = row["case"] in ("right_angle", "jittered_cycle")
            assert row["clusters"] == (1 if single else 2), row
            assert bool(row["corner_relays"]) == (row["case"] == "right_angle"), row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_portable"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.out)
    print("54 matched portable corner, cycle, crossing, and gap controls passed.")


if __name__ == "__main__":
    main()
