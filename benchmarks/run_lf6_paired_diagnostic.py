"""Paired ownership diagnostics; no new LF6 tangent algorithm is enabled.

All variants use identical coordinates, point order, seed, and indexed geometry.
The synthetic scenes are controls, not a replay of the earlier 118-point case.
"""
import argparse
import csv
import hashlib
import json
import platform
import resource
import subprocess
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import scipy
import sklearn
from scipy.spatial.transform import Rotation
from sklearn.metrics import f1_score

from waveguide._engine.evaluate import score
from waveguide._engine.native import compile_kernel
from waveguide._engine.release import WaveguideV1
from waveguide._engine.solid import compile_geometry
from waveguide._engine.surface import SurfaceStage


VARIANTS = {
    "baseline": {},
    "soft_guard": {"soft_shell": True},
    "soft_no_rank": {"soft_shell": True, "rank_guard": False},
}
SCENES = ("face45", "edge45", "concave_u45", "thin_slab45", "parallel_gap2",
          "parallel_gap4", "body_only")


def canonical_scene(name):
    """Return labeled samples with no coincident points across objects."""
    axis = np.arange(-5., 6.)
    x_axis = np.arange(-8., 9.) if name == "concave_u45" else axis
    if name == "thin_slab45":
        x_axis = np.arange(-1., 2.)
    xx, yy, zz = np.meshgrid(x_axis, axis, axis, indexing="ij")
    body = np.c_[xx.ravel(), yy.ravel(), zz.ravel()]
    if name == "concave_u45":
        # The right inner wall's local interior points toward +x, while the
        # global body centroid lies toward -x. The sheet never reaches the left wall.
        body = body[(np.abs(body[:, 0]) >= 5.) | (body[:, 2] <= -3.)]
        face = (body[:, 0] == 5.) & (body[:, 2] > -3.)
        origin, direction = np.array([5., 0., 1.]), np.array([-1., 0., 1.])
    elif name == "edge45":
        face = (body[:, 0] == 5.) | (body[:, 2] == 5.)
        origin, direction = np.array([5., 0., 5.]), np.array([1., 0., 1.])
    else:
        xmax = 1. if name == "thin_slab45" else 5.
        face = body[:, 0] == xmax
        origin, direction = np.array([xmax, 0., 0.]), np.array([1., 0., 1.])
    if name in ("parallel_gap2", "parallel_gap4"):
        sy, sz = np.meshgrid(axis, axis, indexing="ij")
        sheet = np.c_[np.full(sy.size, 7. if name == "parallel_gap2" else 9.), sy.ravel(), sz.ravel()]
    elif name == "body_only":
        sheet = np.empty((0, 3))
    else:
        sheet = np.array([
            origin + u * direction + np.array([0., y, 0.])
            for u in np.arange(0., 9.) for y in np.arange(-8., 9.)
            if not (u == 0. and -5. <= y <= 5.)
        ])
    points = np.vstack((sheet, body))
    truth = np.r_[np.ones(len(sheet), dtype=int), np.full(len(body), 2, dtype=int)]
    dimensions = truth + 1
    boundary = np.r_[np.zeros(len(sheet), dtype=bool), face]
    body_set = set(map(tuple, body))
    # Require all 26 neighbors: six axial neighbors alone misclassify a concave
    # U-shaped reentrant edge as strict interior.
    offsets = [np.asarray(v) for v in product((-1., 0., 1.), repeat=3) if any(v)]
    interior = np.r_[np.zeros(len(sheet), dtype=bool),
                     [all(tuple(p + step) in body_set for step in offsets) for p in body]]
    assert len(np.unique(points, axis=0)) == len(points)
    return points, truth, dimensions, boundary, interior


def make_cloud(name, seed, jitter):
    points, truth, dimensions, face, interior = canonical_scene(name)
    # Separate streams keep rotation and ordering identical across noise levels.
    noise_rng = np.random.default_rng(seed)
    magnitude = noise_rng.uniform(0., 1., len(points))
    direction = noise_rng.normal(size=points.shape)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    points = points + jitter * magnitude[:, None] * direction
    pose_rng = np.random.default_rng(seed + 100000)
    rotation = Rotation.random(random_state=pose_rng).as_matrix()
    order = pose_rng.permutation(len(points))
    return points[order] @ rotation.T, truth[order], dimensions[order], face[order], interior[order]


def digest(array, dtype):
    return hashlib.sha256(np.asarray(array, dtype=dtype).tobytes(order="C")).hexdigest()


def fit_variant(points, seed, trace, geometry, options):
    wall, cpu = perf_counter(), process_time()
    model = WaveguideV1(
        points, kernel=trace, geometry_kernel=geometry, frame_kernel=geometry,
        stage=SurfaceStage(False, False), volume_aabb=True,
        reuse_relay_geometry=True, inball_min_ratio=1.18,
        inball_fallback_ratio=None, **options,
    )
    raw = model.fit(random_state=seed + 2718, workers=1)
    result = model.refine(raw, SurfaceStage())
    return model, raw, result, perf_counter() - wall, process_time() - cpu


def describe(model, result, truth, dimensions, face, interior):
    body, sheet = truth == 2, truth == 1
    predicted3 = result.dimensions == 3
    hard, volume = (mask[model.inverse] for mask in model._volume_masks)
    eligible = model._eligible[model.inverse].astype(bool)
    body_labels, body_counts = np.unique(result.labels[body], return_counts=True)
    sheet_labels, sheet_counts = np.unique(result.labels[sheet], return_counts=True)
    body_main = body_labels[body_counts.argmax()]
    sheet_main = sheet_labels[sheet_counts.argmax()] if sheet.any() else None
    absorbed = sheet & predicted3
    summary = score(result.labels, result.dimensions, truth, dimensions)
    return {
        **summary,
        "present_macro_f1": f1_score(dimensions, result.dimensions,
                                      labels=np.unique(dimensions), average="macro", zero_division=0),
        "body_points": int(body.sum()), "sheet_points": int(sheet.sum()),
        "body_face_points": int(face.sum()),
        "body_3d_recall": float(predicted3[body].mean()),
        "body_3d_precision": float((body & predicted3).sum() / max(1, predicted3.sum())),
        "sheet_2d_recall": float((result.dimensions[sheet] == 2).mean()) if sheet.any() else None,
        "sheet_2d_precision": float((sheet & (result.dimensions == 2)).sum()
                                    / max(1, (result.dimensions == 2).sum())),
        "body_face_3d_recall": float(predicted3[face].mean()),
        "body_not3d": int((body & ~predicted3).sum()),
        "body_face_not3d": int((face & ~predicted3).sum()),
        "body_strict_interior_points": int(interior.sum()),
        "body_strict_interior_not3d": int((interior & ~predicted3).sum()),
        "body_missing_volume_core": int((body & ~volume).sum()),
        "body_in_volume_but_not3d": int((body & volume & ~predicted3).sum()),
        "body_missed_outside_volume": int((body & ~volume & ~predicted3).sum()),
        "body_face_missing_volume_core": int((face & ~volume).sum()),
        "body_face_in_volume_but_not3d": int((face & volume & ~predicted3).sum()),
        "sheet_as3d": int(absorbed.sum()),
        "sheet_as3d_in_volume": int((absorbed & volume).sum()),
        "sheet_as3d_in_hard": int((absorbed & hard).sum()),
        "sheet_as3d_eligible": int((absorbed & eligible).sum()),
        "sheet_in_body_main_label": int((sheet & (result.labels == body_main)).sum()),
        "sheet_body_main_merge": int(sheet_main == body_main),
        "label_coverage": float((result.labels >= 0).mean()),
        "covered_fraction": float(result.covered.mean()),
        "volume_channels": int(result.stats.get("volume_channels", 0)),
        "hard_shell_points": int(result.stats.get("hard_shell_points", 0)),
        "shell_overrides": int(result.stats.get("shell_overrides", 0)),
    }


def summarize(rows):
    baseline = {(r["scene"], r["jitter"], r["seed"]): r for r in rows
                if r["variant"] == "baseline"}
    summary = []
    metrics = ("ari", "present_macro_f1", "body_3d_recall", "body_face_3d_recall",
               "sheet_2d_recall", "sheet_as3d", "body_not3d", "seconds")
    rng = np.random.default_rng(96620)
    for scene in SCENES:
        for jitter in (0., .08):
            for variant in VARIANTS:
                group = [r for r in rows if (r["scene"], r["jitter"], r["variant"])
                         == (scene, jitter, variant)]
                if not group:
                    continue
                resamples = rng.integers(0, len(group), size=(4000, len(group)))
                entry = {"scene": scene, "jitter": jitter, "variant": variant, "n": len(group),
                         "sheet_false3d_total": sum(r["sheet_as3d"] for r in group),
                         "body_not3d_total": sum(r["body_not3d"] for r in group),
                         "face_not3d_total": sum(r["body_face_not3d"] for r in group),
                         "main_merge_cases": sum(r["sheet_body_main_merge"] for r in group)}
                for metric in metrics:
                    if group[0][metric] is None:
                        entry[metric] = None
                        continue
                    values = np.array([r[metric] for r in group])
                    reference = np.array([baseline[(r["scene"], r["jitter"], r["seed"])][metric]
                                          for r in group])
                    delta = values - reference
                    ci = np.quantile(delta[resamples].mean(axis=1), [.025, .975])
                    entry[metric] = {"mean": float(values.mean()), "paired_delta": float(delta.mean()),
                                     "paired_bootstrap_95ci": ci.tolist(),
                                     "increased_cases": int((delta > 0).sum()),
                                     "decreased_cases": int((delta < 0).sum())}
                summary.append(entry)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("/tmp/wg-lf6-paired"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    kernels = args.out / "kernels"
    kernels.mkdir(exist_ok=True)
    trace, geometry = compile_kernel(kernels / "trace.so"), compile_geometry(kernels / "geometry.so")
    repo = Path(__file__).resolve().parents[1]
    manifest = {
        "purpose": "LF6 ownership diagnosis and existing-flag ablation; no tangent fix",
        "exact_replay_of_original_118_point_case": False,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)),
        "source_sha256": {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(p for p in (repo / "waveguide").rglob("*")
                                          if p.suffix in (".py", ".cpp", ".c")) + [Path(__file__)]},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "trials_per_scene_noise": args.trials, "seeds": list(range(56100, 56100 + args.trials)),
        "jitter": [0., .08], "jitter_unit": "body lattice spacing (1.0); bounded radial displacement",
        "pairing": "same point cloud/order/seed for variants; same rotation/order across jitter levels",
        "variants": VARIANTS, "baseline_inball_ratio": 1.18, "inball_fallback_ratio": None,
        "boundary_masks": {"face45": "x=5 face", "edge45": "union of x=5 and z=5 faces",
                           "concave_u45": "right inner wall x=5, z>-3", "thin_slab45": "x=1 face",
                           "parallel_gap2": "body x=5 face; sheet x=7", "parallel_gap4": "body x=5 face; sheet x=9",
                           "body_only": "x=5 face; no sheet"},
        "strict_interior_definition": "all 26 unit-lattice neighbors belong to the same canonical solid",
        "bootstrap": {"replicates": 4000, "seed": 96620, "unit": "seed within scene and noise stratum"},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    for scene in SCENES:
        for jitter in (0., .08):
            for trial in range(args.trials):
                seed = 56100 + trial
                points, truth, dimensions, face, interior = make_cloud(scene, seed, jitter)
                cloud_id = f"{scene}_s{seed}_j{int(jitter * 100):02d}"
                arrays = {"points": points, "truth": truth, "dimensions": dimensions,
                          "body_face": face, "body_strict_interior": interior}
                xyz_hash = digest(points, "<f8")
                for variant, options in VARIANTS.items():
                    model, raw, result, wall, cpu = fit_variant(points, seed, trace, geometry, options)
                    row = {"case": cloud_id, "scene": scene, "jitter": jitter, "trial": trial,
                           "seed": seed, "variant": variant, "xyz_sha256": xyz_hash,
                           "labels_sha256": digest(result.labels, "<i8"),
                           "dimensions_sha256": digest(result.dimensions, "<i8"),
                           **describe(model, result, truth, dimensions, face, interior),
                           "seconds": wall, "cpu_seconds": cpu}
                    rows.append(row)
                    hard, volume = model._volume_masks
                    arrays.update({f"{variant}_labels": result.labels,
                                   f"{variant}_dimensions": result.dimensions,
                                   f"{variant}_raw_labels": raw.labels,
                                   f"{variant}_raw_dimensions": raw.dimensions,
                                   f"{variant}_covered": result.covered,
                                   f"{variant}_volume_core": volume[model.inverse],
                                   f"{variant}_hard_core": hard[model.inverse],
                                   f"{variant}_eligible": model._eligible[model.inverse]})
                np.savez_compressed(args.out / f"{cloud_id}.npz", **arrays)
                print(json.dumps({"case": cloud_id, "body_not3d": [r["body_not3d"] for r in rows[-3:]],
                                  "sheet_as3d": [r["sheet_as3d"] for r in rows[-3:]]}), flush=True)
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"groups": summarize(rows), "fit_count": len(rows),
              "unique_cloud_count": len(rows) // len(VARIANTS),
              "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "peak_memory_scope": "entire Linux benchmark process; not an isolated per-fit peak"}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "groups"}), flush=True)


if __name__ == "__main__":
    main()
