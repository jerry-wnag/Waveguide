"""Inspect and plot the saved concave-contact counterexample without rerunning WG.

This is a geometric interpretation of a saved experiment, using the declared
synthetic object's shape and labels only for evaluation.  It does not change
the candidate, uncertainty bound, or production algorithm.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np
from scipy.spatial import ConvexHull


REPO = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path(
    "/tmp/wg-bounded-uncertainty-final/cases/concave_u45_s73105_u000.npz"
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def in_body(points, tolerance=1e-10):
    """Continuous solid specified by canonical_scene('concave_u45')."""
    points = np.atleast_2d(points)
    return (
        (np.abs(points[:, 0]) <= 8 + tolerance)
        & (np.abs(points[:, 1]) <= 5 + tolerance)
        & (np.abs(points[:, 2]) <= 5 + tolerance)
        & ((np.abs(points[:, 0]) >= 5 - tolerance)
           | (points[:, 2] <= -3 + tolerance))
    )


def inspect(path):
    with np.load(path, allow_pickle=False) as saved:
        data = {name: saved[name] for name in saved.files}
    metadata = json.loads(str(data["metadata_json"]))
    if metadata["scene"] != "concave_u45" or metadata["U"] != 0:
        raise ValueError("This inspection requires the saved zero-budget concave_u45 case")

    observed = data["observed"]
    dimensions = data["true_dimensions"]
    rotation = data["rotation"]
    canonical = observed @ rotation
    sorted_to_input = data["sorted_to_input"]
    sorted_points = observed[sorted_to_input]
    nuisance = np.flatnonzero(data["supported_ball"] & (dimensions != 3))
    if not len(nuisance):
        raise ValueError("The saved supported-ball mask contains no nuisance point")
    guard = 128 * np.finfo(float).eps * max(1., float(np.max(np.abs(observed))))

    # Select by responsibility for the saved nuisance mask, never by a hardcoded
    # candidate number.  This file reports the largest contributing witness.
    contributions = []
    for candidate in np.flatnonzero(data["audit_support_pass"]):
        radius = data["candidate_radii"][candidate] - guard
        inside = np.linalg.norm(
            observed[nuisance] - data["candidate_centers"][candidate], axis=1
        ) < radius
        if inside.any():
            contributions.append((int(inside.sum()), int(candidate)))
    if not contributions:
        raise AssertionError("No accepted candidate explains the saved nuisance mask")
    contributions.sort(key=lambda item: (-item[0], item[1]))
    covered_count, candidate = contributions[0]
    selected = np.flatnonzero(data["tested_candidate_indices"] == candidate)
    if len(selected) != 1:
        raise AssertionError("The contributing candidate was not actually tested exactly once")
    tested_row = int(selected[0])

    vertices = data["tested_candidate_vertices"][tested_row]
    center = data["candidate_centers"][candidate]
    radius = float(data["candidate_radii"][candidate])
    queries = data["tested_query_points"][tested_row]
    support_ids = data["tested_query_support_ids"][tested_row]
    support_original = sorted_to_input[support_ids]
    support_points = sorted_points[support_ids]
    distances = np.linalg.norm(queries - support_points, axis=1)
    np.testing.assert_allclose(
        distances, data["tested_query_distances"][tested_row], rtol=0, atol=guard
    )

    canonical_vertices = vertices @ rotation
    canonical_center = center @ rotation
    canonical_queries = queries @ rotation
    canonical_supports = support_points @ rotation
    query_in_body = in_body(canonical_queries)
    support_dimensions = dimensions[support_original]
    if not np.isin(support_dimensions, [2, 3]).all():
        raise AssertionError("Unexpected support class in this fixture")

    # Independently verify the captured inball against the four halfspaces.
    equations = ConvexHull(vertices).equations
    normal_lengths = np.linalg.norm(equations[:, :3], axis=1)
    face_distances = -(equations[:, :3] @ center + equations[:, 3]) / normal_lengths
    query_face_margins = -(queries @ equations[:, :3].T + equations[:, 3]) / normal_lengths
    np.testing.assert_allclose(face_distances, radius, rtol=0, atol=100 * guard)
    if query_face_margins.min() <= 0:
        raise AssertionError("A saved query lies outside its tetrahedron")
    if not data["candidate_provenance_valid"][candidate]:
        raise AssertionError("The selected witness has invalid frozen provenance")

    # The ball encounters only the right inner wall x=5.  The other walls,
    # floor, y boundaries and top must be clear before using one cap formula.
    cx, cy, cz = canonical_center
    clearance = {
        "left_inner_wall_x_minus5": float(cx - radius + 5),
        "right_outer_wall_x8": float(8 - cx - radius),
        "lower_y_minus5": float(cy - radius + 5),
        "upper_y5": float(5 - cy - radius),
        "floor_top_z_minus3": float(cz - radius + 3),
        "top_z5": float(5 - cz - radius),
    }
    if min(clearance.values()) <= 100 * guard:
        raise AssertionError("Another body face intersects the ball; single-cap formula is invalid")
    t = float((5 - cx) / radius)
    if not -1 < t < 1:
        raise AssertionError("The right inner wall does not cut the ball")
    # Integral of pi*(r^2-x^2) from -r to the plane offset, divided by 4*pi*r^3/3.
    void_fraction = .5 + .75 * t - .25 * t**3
    plane_offset = float(5 - cx)
    cap_height = float(radius + plane_offset)
    cap_volume = np.pi * cap_height**2 * (radius - cap_height / 3)
    ball_volume = 4 * np.pi * radius**3 / 3
    np.testing.assert_allclose(void_fraction, cap_volume / ball_volume, rtol=0, atol=1e-14)

    seed_original = int(sorted_to_input[data["candidate_seed_ids"][candidate]])
    endpoint_original = sorted_to_input[data["candidate_endpoint_ids"][candidate]]
    endpoint_dimensions = dimensions[endpoint_original]
    # The explanatory labels in this focused figure describe this verified
    # endpoint pattern.  Fail explicitly if another input has a different one.
    if (dimensions[seed_original] != 3
            or not np.array_equal(endpoint_dimensions, [[2, 2], [3, 3], [2, 2]])
            or not np.allclose(canonical_vertices[1, [0, 2]],
                               canonical_vertices[3, [0, 2]], rtol=0, atol=1e-10)):
        raise ValueError("This focused visualization requires the audited sheet/body/sheet endpoint pattern")
    counts = Counter(map(int, support_dimensions))
    epsilon = float(data["candidate_eps"][candidate])
    audit = {
        "schema_version": 1,
        "input": {
            "filename": path.name, "sha256": sha256(path),
            "scene": metadata["scene"], "seed": int(metadata["seed"]),
            "U": float(metadata["U"]), "reference_scale": float(metadata["reference_scale"]),
        },
        "source_sha256": {
            str(Path(__file__).relative_to(REPO)): sha256(__file__),
            "benchmarks/run_lf6_paired_diagnostic.py": sha256(
                REPO / "benchmarks/run_lf6_paired_diagnostic.py"
            ),
        },
        "selection": {
            "rule": "accepted finite-support witnesses covering the saved nuisance mask",
            "contributing_candidates": [
                {"candidate_id": c, "covered_nuisance_points": n} for n, c in contributions
            ],
            "selected_candidate_id": candidate,
            "saved_supported_ball_nuisance_points": int(len(nuisance)),
            "selected_covered_nuisance_points": covered_count,
            "overlay_nuisance_points": int(
                (data["supported_ball_overlay"] & (dimensions != 3)).sum()
            ),
        },
        "geometric_witness": {
            "nominal_pass": bool(data["candidate_nominal_pass"][candidate]),
            "geometry_pass": bool(data["audit_geometry_pass"][candidate]),
            "finite_support_pass": bool(data["audit_support_pass"][candidate]),
            "center_canonical_xyz": canonical_center.tolist(),
            "vertices_canonical_xyz": canonical_vertices.tolist(),
            "inradius": radius, "epsilon": epsilon,
            "radius_over_epsilon": radius / epsilon,
            "radius_margin": float(data["audit_radius_margin"][candidate]),
            "fixed_query_inside_margin": float(data["audit_query_inside_margin"][candidate]),
            "fixed_query_support_margin": float(data["audit_query_support_margin"][candidate]),
            "four_face_distances_to_incenter": face_distances.tolist(),
            "min_face_distance": float(face_distances.min()),
            "max_face_distance_inradius_error": float(np.max(np.abs(face_distances - radius))),
            "min_query_tetrahedron_face_margin": float(query_face_margins.min()),
        },
        "frozen_provenance": {
            "valid": True,
            "max_reconstruction_error": float(data["candidate_reconstruction_error"][candidate].max()),
            "seed_input_id": seed_original,
            "seed_true_dimension": int(dimensions[seed_original]),
            "endpoint_parent_input_ids": endpoint_original.tolist(),
            "endpoint_parent_true_dimensions": endpoint_dimensions.tolist(),
            "endpoint_t": data["candidate_endpoint_t"][candidate].tolist(),
            "interpretation": "two sheet-sheet endpoint segments, one body-body segment; seed on body",
        },
        "finite_queries": {
            "count": len(queries),
            "in_continuous_solid": int(query_in_body.sum()),
            "outside_continuous_solid": int((~query_in_body).sum()),
            "nearest_support_body": int(counts[3]), "nearest_support_sheet": int(counts[2]),
            "outside_queries_supported_by_body": int((~query_in_body & (support_dimensions == 3)).sum()),
            "outside_queries_supported_by_sheet": int((~query_in_body & (support_dimensions == 2)).sum()),
            "distinct_body_support_points": len(np.unique(support_original[support_dimensions == 3])),
            "distinct_sheet_support_points": len(np.unique(support_original[support_dimensions == 2])),
            "max_support_distance": float(distances.max()),
            "min_support_distance": float(distances.min()),
            "all_support_distances_below_epsilon": bool(np.all(distances < epsilon)),
        },
        "physical_geometry": {
            "solid_definition": "|x|<=8, |y|<=5, |z|<=5 and (|x|>=5 or z<=-3)",
            "sheet_definition": "(x,y,z)=(5-u,y,1+u), 0<=u<=8, -8<=y<=8; contact samples owned by body",
            "incenter_in_continuous_solid": bool(in_body(canonical_center)[0]),
            "only_right_inner_wall_intersects_ball": True,
            "clearance_to_other_body_faces": clearance,
            "right_inner_wall_x": 5., "wall_offset_from_center": plane_offset,
            "normalized_wall_offset_t": t, "void_cap_height": cap_height,
            "ball_volume": float(ball_volume), "void_cap_volume": float(cap_volume),
            "void_volume_fraction_formula": "1/2 + 3*t/4 - t^3/4, t=(5-c_x)/r",
            "void_volume_fraction": float(void_fraction),
            "solid_volume_fraction": float(1 - void_fraction),
            "volume_interpretation": "3D ball volume; the zero-thickness sheet has zero volume",
        },
        "conclusion": {
            "geometric_bound_contradicted": False,
            "physical_membership_certified": False,
            "physical_ownership_state": "unresolved",
            "mechanism": "a tetrahedron spanning sheet and body has a valid inball across the concave cavity; samples from both objects satisfy all finite proximity queries",
            "implication": "finite nearby support and convex-hull containment do not establish a filled physical solid or common object membership",
            "numerics": "float64 cross-checks with engineering tolerance, not an interval-arithmetic proof",
        },
        "plot": {
            "solid_and_sheet": "cross-section at y equal to the observed incenter y",
            "circle": "equatorial section of the 3D inball at that same y",
            "tetrahedron_queries_and_support_links": "orthogonal x-z projections, not points asserted to lie in the section plane",
            "percentage": "3D spherical-cap volume fraction, not 2D plotted area",
        },
    }
    plot_data = {
        "vertices": canonical_vertices, "center": canonical_center,
        "queries": canonical_queries, "supports": canonical_supports,
        "query_in_body": query_in_body, "support_dimensions": support_dimensions,
        "nuisance": canonical[nuisance], "radius": radius,
    }
    return audit, plot_data


def plot(audit, data, svg, png):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.hashsalt": "waveguide-uncertainty-counterexample-v1",
    })
    blue, orange, gray = "#176e9c", "#c76b16", "#d1d5db"
    fig = plt.figure(figsize=(13.2, 7.8), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=(3.45, 1.55), left=.07, right=.97,
                          bottom=.19, top=.84, wspace=.12)
    ax = fig.add_subplot(gs[0, 0])
    info = fig.add_subplot(gs[0, 1]); info.axis("off")
    center, radius = data["center"], data["radius"]
    xlim, zlim = (2.35, 8.4), (-1.6, 5.45)
    ax.set(xlim=xlim, ylim=zlim, xlabel="x (canonical coordinates)",
           ylabel="z (canonical coordinates)", aspect="equal")
    ax.add_patch(Rectangle((5, -5), 3, 10, facecolor=gray, edgecolor="#8b929a", lw=1.2))
    ax.text(6.63, 4.65, "Right wall solid", ha="center", color="#444a51", fontsize=11)
    ax.text(3.5, .05, "Concave cavity", ha="center", color="#66717b", fontsize=11)
    ax.plot([-3, 5], [9, 1], color=orange, lw=2.4, zorder=3)

    projected = data["vertices"][:, [0, 2]]
    hull = ConvexHull(projected)
    ax.add_patch(Polygon(projected[hull.vertices], fill=False, edgecolor="#46505b",
                         lw=1.6, linestyle=(0, (5, 3)), zorder=3))
    ax.add_patch(Circle((center[0], center[2]), radius, facecolor="#a7d5ed",
                        edgecolor=blue, alpha=.34, lw=1.8, zorder=4))
    ax.add_patch(Circle((center[0], center[2]), radius, facecolor="none",
                        edgecolor=blue, lw=2, zorder=5))
    ax.axvline(5, color="#686f78", lw=1, ls=":", zorder=4)

    q, support = data["queries"], data["supports"]
    for query, witness, dim, physical in zip(
        q, support, data["support_dimensions"], data["query_in_body"]
    ):
        if not physical:
            ax.plot([query[0], witness[0]], [query[2], witness[2]],
                    color=blue if dim == 3 else orange, lw=.85, alpha=.45, zorder=5)
    for dim, color in ((3, blue), (2, orange)):
        take = data["support_dimensions"] == dim
        ax.scatter(q[take, 0], q[take, 2], s=31, color=color,
                   edgecolors="white", linewidths=.55, zorder=6)
        unique = np.unique(support[take][:, [0, 2]], axis=0)
        ax.scatter(unique[:, 0], unique[:, 1], marker="s", s=21, facecolors="none",
                   edgecolors=color, linewidths=.9, alpha=.8, zorder=5)
    ax.scatter([center[0]], [center[2]], marker="+", s=105, color=blue, lw=1.8, zorder=7)
    ax.annotate("Inball center in cavity", xy=(center[0], center[2]), xytext=(2.47, -.85),
                fontsize=9.8, color=blue,
                arrowprops={"arrowstyle": "-", "color": blue, "lw": 1})
    ax.annotate("Two sheet endpoints\nshare this projection", xy=projected[1],
                xytext=(2.5, 4.48), color=orange, fontsize=9.6,
                arrowprops={"arrowstyle": "-", "color": orange, "lw": .9})
    ax.scatter(projected[[0, 2], 0], projected[[0, 2], 1], marker="D", s=39,
               color="#536678", edgecolors="white", linewidths=.5, zorder=6)
    ax.scatter(projected[[1, 3], 0], projected[[1, 3], 1], marker="D", s=42,
               color=orange, edgecolors="white", linewidths=.5, zorder=6)
    ax.grid(alpha=.13)

    g, f, p = (audit[k] for k in ("geometric_witness", "finite_queries", "physical_geometry"))
    info.text(0, 1.00, "A valid geometric witness", fontsize=13, weight="bold", va="top")
    info.text(0, .93,
              f"Inradius  r = {g['inradius']:.3f}\n"
              f"Tolerance  epsilon = {g['epsilon']:.2f}\n"
              f"Largest support distance = {f['max_support_distance']:.3f}\n"
              "All four face distances agree with r.",
              fontsize=10.5, va="top", linespacing=1.55)
    info.text(0, .68, "Mixed support across a cavity", fontsize=13, weight="bold", va="top")
    info.text(0, .61,
              f"{f['outside_continuous_solid']} / {f['count']} queries lie outside the solid.\n"
              "Nearest supporting samples:\n"
              f"    body: {f['nearest_support_body']} queries\n"
              f"    sheet: {f['nearest_support_sheet']} queries\n\n"
              f"{100*p['void_volume_fraction']:.2f}% of the 3D ball volume\n"
              "lies in the concave cavity.",
              fontsize=10.8, va="top", linespacing=1.5)
    info.text(0, .19, "Physical ownership: unresolved", fontsize=11.5,
              color="#8f4115", weight="bold", va="top")
    info.text(0, .12, "Finite proximity queries can be satisfied\nby samples from different objects.",
              fontsize=10.3, va="top", linespacing=1.5)

    handles = [
        Line2D([0], [0], color=orange, lw=2.4, label="Sheet section"),
        Line2D([0], [0], color=blue, lw=2, label="Inball equatorial section"),
        Line2D([0], [0], color="#46505b", lw=1.6, ls="--", label="Tetrahedron projection"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=blue, markersize=6,
               label="Query with body support"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=orange, markersize=6,
               label="Query with sheet support"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="none",
               markeredgecolor="#64727d", markersize=5,
               label="Supporting sample projection"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.50, .078),
               ncol=3, frameon=False, fontsize=9.4, columnspacing=1.6)
    fig.text(.07, .953, "Concave contact: nearby samples can support a ball across two objects",
             fontsize=16.5, weight="bold", va="top")
    fig.text(.07, .898,
             f"Saved nominal witness at U = 0; inradius and all 28 proximity checks pass.  "
             f"Scene: concave_u45, seed {audit['input']['seed']}.", fontsize=10.5, color="#505963")
    fig.text(.07, .060,
             f"Solid, sheet and circle: section at y = {center[1]:.3f}.  "
             "Tetrahedron, query dots and nearest-support links: orthogonal x-z projections.",
             fontsize=9.0, color="#505963")
    fig.text(.07, .031,
             "The percentage is a 3D spherical-cap volume fraction.  "
             "The geometry is consistent; it does not certify physical filling or common object membership.",
             fontsize=9.0, color="#505963")
    svg.parent.mkdir(parents=True, exist_ok=True)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg, metadata={"Date": None})
    fig.savefig(png, dpi=190, metadata={"Software": "Waveguide saved-counterexample inspector"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--json", type=Path, default=REPO / "experiments/six_local_fixes/results/bounded_uncertainty_counterexample.json")
    parser.add_argument("--svg", type=Path, default=REPO / "experiments/six_local_fixes/results/bounded_uncertainty_counterexample.svg")
    parser.add_argument("--png", type=Path, default=Path("/workspace/scratch/5e5a2fec0057/outputs/Waveguide_Uncertainty_Counterexample_20261209.png"))
    parser.add_argument("--copy-to", type=Path)
    args = parser.parse_args()
    audit, plot_data = inspect(args.input)
    plot(audit, plot_data, args.svg, args.png)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    audit["artifacts"] = {
        "svg_filename": args.svg.name, "svg_sha256": sha256(args.svg),
        "png_filename": args.png.name, "png_sha256": sha256(args.png),
    }
    args.json.write_text(json.dumps(audit, indent=2) + "\n")
    copy_to = args.copy_to or args.input.parent.parent / "postprocess"
    copy_to.mkdir(parents=True, exist_ok=True)
    for source in (Path(__file__), args.json, args.svg, args.png):
        shutil.copy2(source, copy_to / source.name)
    print(json.dumps({
        "selected_candidate": audit["selection"]["selected_candidate_id"],
        "contributing_candidates": len(audit["selection"]["contributing_candidates"]),
        "query_outside_solid": audit["finite_queries"]["outside_continuous_solid"],
        "void_volume_fraction": audit["physical_geometry"]["void_volume_fraction"],
        "json": str(args.json), "svg": str(args.svg), "png": str(args.png),
        "postprocess_copy": str(copy_to),
    }))


if __name__ == "__main__":
    main()
