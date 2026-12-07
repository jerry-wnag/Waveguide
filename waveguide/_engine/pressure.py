"""Paired octant verification with rotations, sampling changes and vacuum controls."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from waveguide._engine.baseline.waveguide import ProbeConfig, Waveguide
from waveguide._engine.evaluate import write_csv
from waveguide._engine.waveguide_v015 import Waveguide015
from waveguide._engine.waveguide_v02 import SphericalWaveguide, Stage, unit


SIGNS = np.asarray(list(product((-1., 1.), repeat=3)))
CORE_COSINE = np.cos(np.deg2rad(20.0))
RELAY_STAGE = Stage(witnessed_angles=True)


def fixture(geometry, sampling, rng):
    if geometry == "sheets":
        raw = np.array([(a, b) for a in range(-14, 15) for b in range(-14, 15)
                        if abs(a) + abs(b) <= 14], dtype=float)
        if sampling == "uneven":
            raw = raw * np.asarray([.85, 1.20])[None, :]
        n = len(raw)
        xyz = []
        for a, b in ((0, 1), (0, 2), (1, 2)):
            p = np.zeros((n, 3))
            p[:, [a, b]] = raw
            if sampling == "jitter":
                normal_axis = 3 - a - b
                p[:, normal_axis] = rng.uniform(-.09, .09, size=n)
            xyz.append(p)
        x = np.vstack(xyz)
    else:
        axis = np.arange(14., dtype=float)
        if sampling == "uneven":
            axes = [axis, 0.75 * axis + 0.025 * axis**2, 1.12 * axis]
        else:
            axes = [axis] * 3
        x = np.column_stack([z.ravel() for z in np.meshgrid(*axes, indexing="ij")])
        if sampling == "jitter":
            x += rng.uniform(0, .07, size=x.shape)
    return np.vstack((x, np.zeros((1, 3))))


def hit(model, seed, bank, axes):
    axes_directions = unit(SIGNS @ axes.T)
    probes = model.probe(seed, axes_directions)
    actual = model._angles(probes)
    angle_match = np.einsum("ij,ij->i", actual, axes_directions)
    long = (probes.count >= 2) & (probes.length >= bank.length.max() / model.config.aspect)
    return bool(np.any(long & (angle_match >= CORE_COSINE))), int(long.sum())


def octants(trials=24):
    rows = []
    for g, s in product(("sheets", "cube_corner"), ("uniform", "uneven", "jitter")):
        for i in range(trials):
            seed = 15000 + 100 * ("uniform", "uneven", "jitter").index(s) + i
            rng = np.random.default_rng(seed)
            x = fixture(g, s, rng)
            rotation = Rotation.random(random_state=np.random.default_rng(seed + 500)).as_matrix()
            model = SphericalWaveguide(x @ rotation.T, RELAY_STAGE)
            origin = int(np.linalg.norm(model.points, axis=1).argmin())
            bank = model.probe(origin)
            candidates = [band for band in model.decode(bank) if band.dimension == 3]
            reference_hit, _ = hit(model, origin, bank, rotation)
            checks = [hit(model, origin, bank, c.axes) for c in candidates]
            rows.append({"geometry": g, "sampling": s, "trial": i, "seed": seed,
                         "plain_3d": bool(candidates), "octant_3d": any(flag for flag, _ in checks),
                         "known_aligned_diagnostic": bool(candidates) and reference_hit,
                         "candidate_count": len(candidates),
                         "eigen_gap_12": None if not candidates else (
                             candidates[0].eigenvalues[0] - candidates[0].eigenvalues[1]),
                         "eigen_gap_23": None if not candidates else (
                             candidates[0].eigenvalues[1] - candidates[0].eigenvalues[2])})
    return rows


def vacuum_tests():
    rows = []
    for gap, ratio in product((1.75, 2.5, 4., 6., 9., 12.), (1., 2., 3., 4.)):
        left = np.arange(-12., .01, .5)
        right = gap + .5 * ratio * np.arange(31)
        x = np.r_[left, right]
        cloud = np.c_[x, x*0, x*0]
        for known in (False, True):
            settings = ProbeConfig(minimum_gap=gap if known else None)
            model = Waveguide015(cloud, settings)
            result = model.fit(random_state=622)
            overlap = set(result.labels[:len(left)]) & set(result.labels[len(left):])
            base_overlap = None
            if overlap:
                base = Waveguide(cloud, settings).fit(random_state=622)
                base_overlap = bool(set(base.labels[:len(left)]) & set(base.labels[len(left):]))
            rows.append({"gap": gap, "pitch_ratio": ratio, "known_gap": known,
                         "gap_exceeds_larger_pitch": gap > .5 * ratio,
                         "real_crossing_edges": sum(np.count_nonzero(edge >= len(left))
                                                    for edge in model.edges[:len(left)]),
                         "cross_object_cluster": bool(overlap),
                         "v01_cross_object_if_checked": base_overlap,
                         "sparse_core_covered": int(result.covered[len(left):].sum()),
                         "relay_edges": len(model.relay_proposals)})
    return rows


def relay_controls(trials=12):
    t = np.arange(1., 17.)
    left = np.c_[-t, t*0, t*0]
    ray = np.c_[t*0, t, t*0]
    axis, second = [z.ravel() for z in np.meshgrid(np.arange(-12., 13.), np.arange(-12., 13.))]
    sheet = np.c_[axis*0, axis, second]
    levels = {"L": np.vstack((left, ray, [[0., 0., 0.]])),
              "T_lines": np.vstack((left, ray, -ray, [[0., 0., 0.]])),
              "T_sheet": np.vstack((left, sheet))}
    out = []
    for kind, points in levels.items():
        for i in range(trials):
            orientation = Rotation.random(random_state=np.random.default_rng(8000 + i)).as_matrix()
            model = SphericalWaveguide(points @ orientation.T, RELAY_STAGE)
            seed = int(np.linalg.norm(model.points, axis=1).argmin())
            channel = model._outgoing(seed, orientation[:, 0])
            out.append({"kind": kind, "trial": i, "admitted": channel is not None})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/pressure"))
    parser.add_argument("--rotations", type=int, default=24)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    axis_rows = octants(args.rotations)
    write_csv(args.out / "octants.csv", axis_rows)
    write_csv(args.out / "vacuum.csv", vacuum_tests())
    write_csv(args.out / "relay_controls.csv", relay_controls())
    plane_basis = Rotation.from_euler("z", 45., degrees=True).as_matrix()
    plane_directions = unit(SIGNS @ plane_basis.T)
    angle = np.rad2deg(np.arcsin(np.min(np.abs(plane_directions), axis=1)))
    analytic = {"isotropic_eigenvalues": [1/3] * 3,
                "known_axes_nearest_sheet_deg": float(np.rad2deg(np.arcsin(1/np.sqrt(3)))),
                "rotated_eigenbasis_nearest_sheet_deg": angle.tolist()}
    (args.out / "isotropic_counterexample.json").write_text(json.dumps(analytic, indent=2) + "\n")
    with (args.out / "octants.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 6 * args.rotations


if __name__ == "__main__":
    main()
