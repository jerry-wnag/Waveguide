"""Synthetic angled surfaces and evaluation-only reference information.

The inference API must receive only ``points`` returned by ``make_scene``.
Truth, clean coordinates, normals, latent coordinates, and spacing in metadata
are generator/evaluation information, never algorithm inputs.  A noise ratio
specifies the realized Euclidean RMS displacement divided by the clean,
within-surface reference spacing.  It is not the per-coordinate standard
deviation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def _sample_uv(rng: np.random.Generator, count: int, sampling: str,
               object_id: int) -> np.ndarray:
    u = rng.uniform(-1.0, 1.0, count)
    if sampling == "uniform":
        v = rng.uniform(-1.0, 1.0, count)
    else:
        # Opposite smooth density gradients across the two sheets, with the
        # same total number of samples on each sheet.
        v = 2.0 * rng.beta(1.25, 3.0, count) - 1.0
        if object_id % 2:
            v = -v
    # Probability is zero in the continuous model, but guard the finite RNG
    # representation explicitly. Do not insert shared, singly labelled points.
    zero = v == 0.0
    while np.any(zero):
        n_zero = int(zero.sum())
        if sampling == "uniform":
            replacement = rng.uniform(-1.0, 1.0, n_zero)
        else:
            replacement = 2.0 * rng.beta(1.25, 3.0, n_zero) - 1.0
            if object_id % 2:
                replacement = -replacement
        v[zero] = replacement
        zero = v == 0.0
    return np.column_stack((u, v))


def make_scene(angle_deg: float, geometry: str = "planes",
               noise_ratio: float = 0.0, sampling: str = "uniform",
               seed: int = 0, n_per_surface: int = 500
               ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return observed XYZ, true object IDs, and evaluation-only metadata.

    ``geometry`` is ``planes``, ``curved``, or ``one_surface``. The last is a
    single curved sheet negative control and ignores ``angle_deg``. For two
    sheets the normal angle along their common intersection is exactly
    ``angle_deg``, including in the curved family. No global plane fit is used
    in construction of the curved family.

    The family is S_phi(u,v) = c(u) + v (cos(phi)b + sin(phi)n(u)), where
    c(u)=(u,0,a*u**2), b=(0,1,0), and n is the normal of c in its x-z plane.
    With phi=+/-angle/2, normals N_phi=cos(phi)n-sin(phi)b have the requested
    angle. The parameters ensure 1-v*kappa*sin(phi)>0 everywhere.

    Independent RNG streams make clean coordinates, rotation, ordering, and
    the underlying Gaussian noise realization identical across noise levels
    for a fixed geometry/sampling/seed/count. Metadata arrays follow the
    returned input order. ``reference_spacing_h`` is the median distance to
    the second nonself neighbour, computed within each clean true surface.
    This reference controls generation and evaluation only.
    """
    if geometry not in {"planes", "curved", "one_surface"}:
        raise ValueError("geometry must be planes, curved, or one_surface")
    if sampling not in {"uniform", "uneven"}:
        raise ValueError("sampling must be uniform or uneven")
    if not np.isfinite(noise_ratio) or noise_ratio < 0:
        raise ValueError("noise_ratio must be finite and nonnegative")
    if isinstance(n_per_surface, bool) or int(n_per_surface) != n_per_surface:
        raise ValueError("n_per_surface must be an integer")
    n_per_surface = int(n_per_surface)
    if n_per_surface < 4:
        raise ValueError("n_per_surface must be at least 4")
    if geometry != "one_surface" and not (0.0 < angle_deg <= 90.0):
        raise ValueError("two-sheet angle_deg must lie in (0, 90]")

    streams = np.random.SeedSequence(seed).spawn(3)
    sample_rng, noise_rng, pose_rng = (np.random.default_rng(s) for s in streams)
    a = 0.0 if geometry == "planes" else 0.2
    phis = [0.0] if geometry == "one_surface" else [
        -np.deg2rad(angle_deg) / 2.0, np.deg2rad(angle_deg) / 2.0]
    cloud_parts, normal_parts, uv_parts, labels, spacings = [], [], [], [], []
    for object_id, phi in enumerate(phis):
        uv = _sample_uv(sample_rng, n_per_surface, sampling, object_id)
        u, v = uv.T
        center = np.column_stack((u, np.zeros_like(u), a * u * u))
        normal = np.column_stack((-2.0 * a * u, np.zeros_like(u), np.ones_like(u)))
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        binormal = np.array([0.0, 1.0, 0.0])
        offset = np.cos(phi) * binormal + np.sin(phi) * normal
        points = center + v[:, None] * offset
        surface_normal = np.cos(phi) * normal - np.sin(phi) * binormal
        cloud_parts.append(points)
        normal_parts.append(surface_normal)
        uv_parts.append(uv)
        labels.append(np.full(n_per_surface, object_id, dtype=np.int64))
        distances = cKDTree(points).query(points, k=3)[0]
        spacings.append(distances[:, 2])

    clean = np.concatenate(cloud_parts)
    true_normals = np.concatenate(normal_parts)
    latent_uv = np.concatenate(uv_parts)
    truth = np.concatenate(labels)
    h = float(np.median(np.concatenate(spacings)))
    gaussian = noise_rng.normal(size=clean.shape)
    gaussian_rms = float(np.sqrt(np.mean(np.sum(gaussian * gaussian, axis=1))))
    displacement = gaussian * (float(noise_ratio) * h / gaussian_rms)
    rotation = Rotation.random(random_state=pose_rng).as_matrix()
    order = pose_rng.permutation(len(clean))
    clean = np.ascontiguousarray((clean @ rotation.T)[order])
    displacement = np.ascontiguousarray((displacement @ rotation.T)[order])
    points = np.ascontiguousarray(clean + displacement)
    truth = np.ascontiguousarray(truth[order])
    latent_uv = np.ascontiguousarray(latent_uv[order])
    true_normals = np.ascontiguousarray((true_normals @ rotation.T)[order])
    distance = np.abs(latent_uv[:, 1])
    epsilon = 64.0 * np.finfo(float).eps * max(1.0, float(np.linalg.norm(np.ptp(clean, axis=0))))
    near_mask = (distance <= 3.0 * h) & (distance > epsilon)
    metadata: dict[str, Any] = {
        "geometry": geometry,
        "angle_deg": None if geometry == "one_surface" else float(angle_deg),
        "curvature_parameter": a,
        "sampling": sampling,
        "sampling_definition": (
            "u,v independently uniform on [-1,1]" if sampling == "uniform" else
            "u uniform; v=2*Beta(1.25,3)-1, reversed for the second surface"),
        "seed": int(seed),
        "n_per_surface": n_per_surface,
        "n_surfaces": len(phis),
        "noise_ratio": float(noise_ratio),
        "noise_definition": "isotropic Gaussian realization rescaled to exact Euclidean RMS = noise_ratio * reference_spacing_h",
        "reference_spacing_h": h,
        "spacing_definition": "median second-nonself-neighbour distance within each clean true surface; evaluation/generation only",
        "noise_rms": float(np.sqrt(np.mean(np.sum(displacement * displacement, axis=1)))),
        "clean_points": clean,
        "true_normals": true_normals,
        "latent_uv": latent_uv,
        "distance_to_intersection": distance,
        "near_crossing_mask": near_mask,
        "near_crossing_width": 3.0 * h,
        "intersection_exclusion_epsilon": epsilon,
        "rotation_matrix": rotation,
        "permutation": order,
        "inference_inputs": "observed points only; no truth or metadata",
    }
    return points, truth, metadata


def _choose2_sum(counts: np.ndarray) -> int:
    return int(np.sum(counts * (counts - 1) // 2, dtype=np.int64))


def score(truth: np.ndarray, labels: np.ndarray,
          metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score full labels, including unassigned points, with no inference step.

    Negative predicted IDs are unassigned. They remain their original label
    categories for ARI, NMI and pair counts: in particular two -1 predictions
    are the same predicted category, not discarded. Rejected points cannot
    become a matched instance for IoU/accuracy and always count as unmatched.
    Pair merge FP is FP/(all true cross-object pairs), and pair split FN is
    FN/(all true within-object pairs). Both counts include every input point.

    Near-crossing accuracy uses the one-to-one IoU assignment determined on
    the WHOLE cloud. It does not rematch labels within the easier evaluation
    subset. Exact-intersection points are excluded from that subset only.
    """
    truth = np.asarray(truth)
    labels = np.asarray(labels)
    if truth.ndim != 1 or labels.ndim != 1 or truth.shape != labels.shape:
        raise ValueError("truth and labels must be matching one-dimensional arrays")
    if len(truth) == 0:
        raise ValueError("cannot score an empty cloud")
    if not np.issubdtype(truth.dtype, np.integer) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("truth and labels must contain integer IDs")
    if np.any(truth < 0):
        raise ValueError("this foreground-only protocol requires nonnegative truth IDs")
    true_ids, true_inverse = np.unique(truth, return_inverse=True)
    pred_ids, pred_inverse = np.unique(labels, return_inverse=True)
    table = np.zeros((len(true_ids), len(pred_ids)), dtype=np.int64)
    np.add.at(table, (true_inverse, pred_inverse), 1)
    true_sizes = table.sum(axis=1)
    pred_sizes_all = table.sum(axis=0)
    positive = pred_ids >= 0
    positive_ids = pred_ids[positive]
    intersections = table[:, positive]
    pred_sizes = pred_sizes_all[positive]
    unions = true_sizes[:, None] + pred_sizes[None, :] - intersections
    ious = np.divide(intersections, unions, out=np.zeros_like(intersections, dtype=float), where=unions > 0)
    best_iou = ious.max(axis=1) if len(positive_ids) else np.zeros(len(true_ids))
    matched_iou = np.zeros(len(true_ids), dtype=float)
    mapping: dict[int, int] = {}
    if len(positive_ids):
        rows, columns = linear_sum_assignment(-ious)
        for row, column in zip(rows, columns):
            if intersections[row, column] > 0:
                matched_iou[row] = ious[row, column]
                mapping[int(positive_ids[column])] = int(true_ids[row])
    mapped = np.full(len(truth), -1, dtype=np.int64)
    for pred_id, true_id in mapping.items():
        mapped[labels == pred_id] = true_id
    true_pairs = _choose2_sum(true_sizes)
    predicted_pairs = _choose2_sum(pred_sizes_all)
    same_both_pairs = _choose2_sum(table)
    total_pairs = len(truth) * (len(truth) - 1) // 2
    cross_true_pairs = total_pairs - true_pairs
    pair_fp = predicted_pairs - same_both_pairs
    pair_fn = true_pairs - same_both_pairs
    significant_threshold = max(1, int(np.ceil(0.02 * len(truth))))
    fragments = np.count_nonzero(intersections, axis=1)
    object_fragment_thresholds = np.maximum(3, np.ceil(0.02 * true_sizes).astype(np.int64))
    significant_fragments = np.sum(intersections >= object_fragment_thresholds[:, None], axis=1)
    largest_contamination = None
    largest_size = 0
    if len(positive_ids):
        largest_column = int(np.argmax(pred_sizes))
        largest_size = int(pred_sizes[largest_column])
        largest_contamination = float(1.0 - intersections[:, largest_column].max() / largest_size)

    result: dict[str, Any] = {
        "ari": float(adjusted_rand_score(truth, labels)),
        "nmi": float(normalized_mutual_info_score(truth, labels)),
        "macro_best_iou": float(best_iou.mean()),
        "min_best_iou": float(best_iou.min()),
        "macro_matched_iou": float(matched_iou.mean()),
        "min_matched_iou": float(matched_iou.min()),
        "matched_accuracy": float(np.mean(mapped == truth)),
        "per_object_best_iou": best_iou.tolist(),
        "per_object_matched_iou": matched_iou.tolist(),
        "true_object_ids": true_ids.astype(int).tolist(),
        "n_clusters": int(len(positive_ids)),
        "n_clusters_ge_2pct": int(np.sum(pred_sizes >= significant_threshold)),
        "cluster_2pct_threshold": significant_threshold,
        "n_true_objects": int(len(true_ids)),
        "unassigned_count": int(np.sum(labels < 0)),
        "unassigned_fraction": float(np.mean(labels < 0)),
        "pair_merge_false_positive_rate": float(pair_fp / cross_true_pairs) if cross_true_pairs else None,
        "pair_split_false_negative_rate": float(pair_fn / true_pairs) if true_pairs else None,
        "pair_merge_false_positive_count": int(pair_fp),
        "pair_split_false_negative_count": int(pair_fn),
        "pair_cross_object_denominator": int(cross_true_pairs),
        "pair_within_object_denominator": int(true_pairs),
        "largest_label_contamination": largest_contamination,
        "largest_label_size": largest_size,
        "fragments_per_object": fragments.astype(int).tolist(),
        "significant_fragments_per_object": significant_fragments.astype(int).tolist(),
        "object_fragment_thresholds": object_fragment_thresholds.tolist(),
        "fragmentation_count": int(np.maximum(fragments - 1, 0).sum()),
        "significant_fragmentation_count": int(np.maximum(significant_fragments - 1, 0).sum()),
        "near_crossing_count": 0,
        "near_crossing_ari": None,
        "near_crossing_matched_accuracy": None,
        "near_crossing_unassigned_fraction": None,
        "intersection_excluded_count": 0,
    }
    if metadata is not None and "distance_to_intersection" in metadata:
        distance = np.asarray(metadata["distance_to_intersection"], dtype=float)
        if distance.shape != truth.shape:
            raise ValueError("metadata arrays must follow the scored input order")
        epsilon = float(metadata.get("intersection_exclusion_epsilon", 0.0))
        width = float(metadata.get("near_crossing_width", 3.0 * metadata["reference_spacing_h"]))
        mask = (distance <= width) & (distance > epsilon)
        result["intersection_excluded_count"] = int(np.sum(distance <= epsilon))
        result["near_crossing_count"] = int(mask.sum())
        # A one-surface negative control has no intersection to evaluate.
        if np.count_nonzero(mask) >= 2 and len(true_ids) > 1:
            result["near_crossing_ari"] = float(adjusted_rand_score(truth[mask], labels[mask]))
            result["near_crossing_matched_accuracy"] = float(np.mean(mapped[mask] == truth[mask]))
            result["near_crossing_unassigned_fraction"] = float(np.mean(labels[mask] < 0))
    return result
