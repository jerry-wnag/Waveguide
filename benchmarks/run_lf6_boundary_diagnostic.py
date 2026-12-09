"""Diagnose 45-degree sheet/cube contact and locate missing boundary points."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from waveguide._engine import verify
from waveguide._engine.evaluate import score
from waveguide._engine.native import compile_kernel
from waveguide._engine.solid import compile_geometry


def make_cloud(seed, jitter):
    rng = np.random.default_rng(seed)
    axis = np.arange(-5., 6.)
    xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="ij")
    cube = np.c_[xx.ravel(), yy.ravel(), zz.ravel()]
    body_face = np.isclose(cube[:, 0], 5.0)

    sheet_rows = []
    for u in np.arange(0., 9.):
        x, z = 5. + u, u
        for y in np.arange(-8., 9.):
            # The contact line lies on the cube face and belongs to the cube.
            if u == 0. and -5. <= y <= 5.:
                continue
            sheet_rows.append((x, y, z))
    sheet = np.asarray(sheet_rows, dtype=float)

    points = np.vstack((sheet, cube))
    truth = np.r_[np.ones(len(sheet), dtype=int),
                  np.full(len(cube), 2, dtype=int)]
    dimension = np.r_[np.full(len(sheet), 2, dtype=int),
                      np.full(len(cube), 3, dtype=int)]
    face = np.r_[np.zeros(len(sheet), dtype=bool), body_face]
    sheet_mask = truth == 1

    if jitter > 0:
        magnitude = jitter * rng.uniform(0., 1., len(points))
        direction = rng.normal(size=points.shape)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        points = points + magnitude[:, None] * direction

    rotation = Rotation.random(random_state=rng).as_matrix()
    order = rng.permutation(len(points))
    return (points[order] @ rotation.T, truth[order], dimension[order],
            face[order], sheet_mask[order])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("/tmp/wg-lf6-results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    kernel_dir = args.out / "kernels"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    compile_kernel(kernel_dir / "trace.so")
    compile_geometry(kernel_dir / "geometry.so")

    rows = []
    for jitter in (0.0, 0.08):
        for trial in range(args.trials):
            seed = 45100 + trial + (1000 if jitter else 0)
            points, truth, dimension, face, sheet = make_cloud(seed, jitter)
            started = perf_counter()
            model, raw, result, elapsed, cpu = verify.fit(
                "v1_indexed", points, seed, kernel_dir
            )
            unique = model._original
            pred_unique = result.dimensions[unique]
            face_unique = face[unique]
            body_unique = truth[unique] == 2
            sheet_unique = truth[unique] == 1
            hard, volume = model._volume_masks
            eligible = model._eligible.astype(bool)
            face_count = int(face_unique.sum())
            face_in_volume = face_unique & volume
            face_in_hard = face_unique & hard
            face_eligible = face_unique & eligible
            face_pred3 = face_unique & (pred_unique == 3)
            face_missed_core = face_unique & ~volume
            face_missed_assign = face_unique & volume & (pred_unique != 3)
            summary = score(result.labels, result.dimensions, truth, dimension)
            row = {
                "trial": trial, "seed": seed, "jitter": jitter,
                "points": len(points), **summary,
                "body_3d_recall": float(np.mean(result.dimensions[truth == 2] == 3)),
                "sheet_2d_recall": float(np.mean(result.dimensions[sheet] == 2)),
                "body_face_points": face_count,
                "body_face_3d_recall": float(face_pred3.sum() / max(1, face_count)),
                "body_face_in_volume_core": int(face_in_volume.sum()),
                "body_face_in_hard_core": int(face_in_hard.sum()),
                "body_face_eligible": int(face_eligible.sum()),
                "body_face_missing_from_volume": int(face_missed_core.sum()),
                "body_face_in_volume_but_not_3d": int(face_missed_assign.sum()),
                "volume_channels": result.stats.get("volume_channels", 0),
                "hard_shell_points": result.stats.get("hard_shell_points", 0),
                "shell_overrides": result.stats.get("shell_overrides", 0),
                "seconds": elapsed, "cpu_seconds": cpu,
            }
            rows.append(row)
            np.savez_compressed(
                args.out / f"lf6_trial_{trial}_j{int(jitter*100):02d}.npz",
                points=points, truth=truth, dimension=dimension,
                body_face=face, sheet_mask=sheet,
                predicted_labels=result.labels, predicted_dimensions=result.dimensions,
                volume_core=volume[model.inverse], hard_core=hard[model.inverse],
                eligible=model._eligible[model.inverse],
            )
            print(json.dumps(row), flush=True)

    with (args.out / "lf6_boundary_diagnostics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "angle_degrees": 45,
        "cube_points": 11**3,
        "contact_face_grid_points": 11**2,
        "trials_per_jitter": args.trials,
        "summary": {
            str(j): {
                "mean_body_face_recall": float(np.mean([r["body_face_3d_recall"] for r in rows if r["jitter"] == j])),
                "mean_face_missing_from_volume": float(np.mean([r["body_face_missing_from_volume"] for r in rows if r["jitter"] == j])),
                "mean_face_in_volume_but_not_3d": float(np.mean([r["body_face_in_volume_but_not_3d"] for r in rows if r["jitter"] == j])),
            } for j in (0.0, 0.08)
        }
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
