"""Unsupervised mixed-dimensional fixtures and pointwise evaluation."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.metrics import adjusted_rand_score, f1_score

from waveguide._engine.baseline.waveguide import ProbeConfig, Waveguide


CASES = (
    ("regular", 1, 0., 0., False, 7101),
    ("density_3", 3, 0., 0., False, 7102),
    ("density_6", 6, 0., 0., False, 7103),
    ("density_3_jitter", 3, 0., .12, False, 7104),
    ("density_6_jitter", 6, 0., .12, False, 7105),
    ("oblique", 3, .9, 0., False, 7106),
    ("oblique_jitter", 6, .9, .12, False, 7107),
    ("rare_filament", 3, 0., 0., True, 7108),
    ("regular_holdout", 1, 0., 0., False, 7191),
    ("density_6_holdout", 6, 0., 0., False, 7193),
    ("elbow", 3, 0., 0., False, 7195),
    ("tight_sheet", 3, 0., 0., False, 7197),
    ("verify_density_2", 2, 0., 0., False, 8301),
    ("verify_density_5", 5, 0., .07, False, 8302),
    ("verify_oblique", 4, 1.4, .08, False, 8303),
    ("verify_rare", 2, 0., .04, True, 8304),
    ("verify_elbow", 4, 0., 0., False, 8305),
    ("verify_tight_sheet", 4, 0., 0., False, 8306),
)


def coordinates(count, span, ratio, offset=0.0):
    linear = (np.arange(count) + offset) / (count - 1 + 2 * offset)
    unit = linear if ratio == 1 else np.expm1(np.log(ratio) * linear) / (ratio - 1)
    return span * (2 * unit - 1)


def scene(density, oblique, jitter, rare, seed, *, shape="standard"):
    rng = np.random.default_rng(seed)
    tx = coordinates(25, 13., density, .17)
    ty = coordinates(23, 12., 1., .13)
    u, v = np.meshgrid(tx, ty, indexing="ij")
    u, v = u.ravel(), v.ravel()
    sheet = np.column_stack((u, v, .012 * u**2 + .009 * v**2))
    normals = np.column_stack((-.024 * u, -.018 * v, np.ones_like(u)))
    if shape.endswith("tight_sheet"):
        radius = 6.2 if shape.startswith("verify_") else 7.
        central_angle = u / 13.
        sheet = np.column_stack((radius * np.sin(central_angle), v,
                                 radius * (1 - np.cos(central_angle))))
        normals = np.column_stack((-np.sin(central_angle), np.zeros_like(v), np.cos(central_angle)))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    sheet += normals * rng.uniform(-jitter, jitter, (len(sheet), 1))
    t = coordinates(78, 24., density, .23)
    curve = np.column_stack((.007 * t**2 + oblique * t, .65 * np.sin(t / 4.4), t))
    if shape.endswith("elbow"):
        curve = np.column_stack((np.maximum(t - 6., 0.), np.zeros_like(t), np.minimum(t, 6.)))
    curve[:, :2] += rng.uniform(-jitter, jitter, (len(curve), 2))
    q = np.arange(-7., 8.) * 1.09
    a, b, c = [x.ravel() for x in np.meshgrid(q, q, q, indexing="ij")]
    body = np.column_stack((a, b, c))
    body = body[np.linalg.norm(body, axis=1) <= 7.25]
    body += np.array([42., 4., 2.])
    body += rng.uniform(-jitter, jitter, body.shape)

    parts = [curve, sheet, body]
    dims = [1, 2, 3]
    if rare:
        t = np.linspace(-6.5, 6.5, 24)
        parts.append(np.column_stack((t, .008 * t**2 + 32, np.full_like(t, 1.))))
        dims.append(1)
    points = np.vstack(parts)
    labels = np.repeat(np.arange(len(parts)), [len(part) for part in parts])
    dimensions = np.repeat(dims, [len(part) for part in parts])
    ordered = rng.permutation(len(points))
    rotation = Rotation.random(random_state=rng).as_matrix()
    return (points[ordered] @ rotation.T, labels[ordered], dimensions[ordered])


def measure(case, workers, batch_size):
    name, density, oblique, jitter, rare, seed = case
    x, truth, dim = scene(density, oblique, jitter, rare, seed, shape=name)
    started = perf_counter()
    result = Waveguide(x).fit(random_state=seed + 2718, batch_size=batch_size, workers=workers)
    elapsed = perf_counter() - started
    assert result.labels.shape == truth.shape and (result.labels >= 0).all()
    scores = {"case": name, "phase": "validation" if name.startswith("verify_") else "development",
              "n": len(x), "density_ratio": density,
              "ari_all": adjusted_rand_score(truth, result.labels),
              "dim_macro_f1": f1_score(dim, result.dimensions, labels=[1, 2, 3],
                                      average="macro", zero_division=0),
              "coverage": result.covered.mean(),
              "certified_coverage": result.certified.mean(),
              "clusters": len(np.unique(result.labels)), "true_clusters": len(np.unique(truth)),
              "seconds": elapsed, **result.stats}
    for d in (1, 2, 3):
        ids = dim == d
        scores[f"dim_{d}_recall"] = np.mean(result.dimensions[ids] == d)
    ids = truth == 0
    curve_cluster, curve_count = np.unique(result.labels[ids], return_counts=True)
    best_curve = result.labels == curve_cluster[curve_count.argmax()]
    scores["filament_recovery"] = curve_count.max() / ids.sum()
    scores["filament_iou"] = np.sum(best_curve & ids) / np.sum(best_curve | ids)
    for truth_id in np.unique(truth):
        ids = truth == truth_id
        cluster, count = np.unique(result.labels[ids], return_counts=True)
        object_recall = count.max() / ids.sum()
        scores["min_object_recovery"] = min(scores.get("min_object_recovery", 1.), object_recall)
        if rare and truth_id == 3:
            match = result.labels == cluster[count.argmax()]
            scores["rare_iou"] = np.sum(match & ids) / np.sum(match | ids)
    scores.setdefault("rare_iou", None)
    return scores, {"points": x, "truth": truth, "true_dimension": dim,
                    "prediction": result.labels, "dimension": result.dimensions,
                    "covered": result.covered, "certified": result.certified}


def diagnostics():
    # Two aligned point lists. The declared gap must constrain witness edges.
    x = np.r_[-np.arange(17.), 5. + np.arange(13.) / 4]
    points = np.column_stack((x, np.zeros((len(x), 2))))
    model = Waveguide(points, ProbeConfig(minimum_gap=5.))
    origin = int(np.flatnonzero(model.points[:, 0] == 0)[0])
    ray = model.trace(origin, np.array([1., 0., 0.]))
    assert ray.length == 0

    # All pair diagonals live on three intersecting planar diamonds.
    grid = np.array([(i, j) for i in range(-15, 16) for j in range(-15, 16)
                     if abs(i) + abs(j) <= 15])
    first, second = grid.T
    zero = np.zeros(len(first))
    sheets = np.vstack((np.c_[first, second, zero], np.c_[first, zero, second],
                        np.c_[zero, first, second]))
    model = Waveguide(sheets)
    origin = int(np.linalg.norm(model.points, axis=1).argmin())
    axes = np.eye(3)

    def shoot(direction, target=None):
        return model.trace(origin, direction, target)

    halves = [{sign: shoot(sign * axis) for sign in (-1, 1)} for axis in axes]
    spans = np.array([sum(ray.length for ray in half.values()) for half in halves])
    sectors = model._supported_sectors(axes, halves, origin, shoot)
    volume_hit = model._is_volume(axes, halves, spans, sectors, origin, shoot)
    assert len(sectors) == 3 and not volume_hit

    # Observe the actual fill contributed by one certified interior seed.
    u = np.arange(-8, 9, dtype=float)
    regular = np.column_stack([v.ravel() for v in np.meshgrid(u, u, u, indexing="ij")])
    model = Waveguide(regular)
    origin = int(np.linalg.norm(model.points, axis=1).argmin())
    channels, _ = model.seed(origin)
    block = next(channel for channel in channels if channel.dimension == 3)
    assert block.fill_size > block.ray_size
    # At the same seed, three long spans coexist with two thin channels.
    i, j = [v.ravel() for v in np.meshgrid(np.arange(-12., 13.), np.arange(-12., 13.))]
    t = np.arange(-20., 21.)
    crossing = np.vstack((np.c_[i, j, i * 0], np.c_[t * 0, t * 0, t]))
    model = Waveguide(crossing)
    origin = int(np.linalg.norm(model.points, axis=1).argmin())
    channels, _ = model.seed(origin)
    assert sorted(channel.dimension for channel in channels) == [1, 2]
    assert all(channel.width < 1e-9 for channel in channels)

    # Same point cloud, seed, launch and centroid updates, one heading change.
    class FixedHeading(Waveguide):
        def _transport(self, heading, previous, following):
            return heading, None

    u, v = [x.ravel() for x in np.meshgrid(np.arange(-7., 8.), np.arange(-5., 6.),
                                          indexing="ij")]
    cylinder = np.c_[4 * np.sin(u / 4), v, 4 * (1 - np.cos(u / 4))]
    startup = {}
    for estimator in (FixedHeading, Waveguide):
        local = estimator(cylinder)
        origin = int(np.linalg.norm(local.points, axis=1).argmin())
        ray_on_cylinder = local.trace(origin, np.array([1., 0., 0.]))
        startup[estimator.__name__] = ray_on_cylinder.length
    assert startup["Waveguide"] > startup["FixedHeading"]
    return {"gap": {"declared_gap": 5, "probe_advance": ray.length},
            "orthogonal_sheets": {"positive_axis_pairs": len(sectors),
                                  "classified_as_volume": bool(volume_hit)},
            "central_volume_seed": {"ball_points": block.fill_size, "ray_points": block.ray_size,
                                    "union_points": len(block.core), "object_points": len(regular)},
            "line_through_sheet": {"dimensions": [c.dimension for c in channels],
                                   "widths": [c.width for c in channels]},
            "cylinder_startup": startup}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cases", nargs="*", choices=[c[0] for c in CASES])
    parser.add_argument("--diagnostics-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    audit = diagnostics()
    (args.out / "diagnostics.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)
    if args.diagnostics_only:
        return

    rows = []
    for case in CASES:
        if args.cases and case[0] not in args.cases:
            continue
        score, prediction = measure(case, args.workers, args.batch_size)
        rows.append(score)
        print(json.dumps(score), flush=True)
        np.savez_compressed(args.out / (case[0] + ".npz"), **prediction)
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
