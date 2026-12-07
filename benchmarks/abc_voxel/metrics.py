"""Metrics and frozen estimators for ABC CAD benchmarks."""

import csv

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score, confusion_matrix, f1_score

from waveguide import WaveguideV1
from waveguide._engine.external import LocalGeometry, classify
from waveguide._engine.hard_baselines import Smce, smce_dimension, tensor_field, tensor_labels


METHODS = ("Waveguide V1", "HDBSCAN", "PCA spectral auto", "TWO-NN auto", "Tensor Voting",
           "SMCE-local", "Local PCA dimensions")
PUBLISHED_RELEASE = "d9c8900c7872a5870e236983bc48337bdcf7dc74"


def choose2(x):
    return x * (x - 1) // 2


def overlap_table(truth, pred):
    _, truth_inverse = np.unique(truth, return_inverse=True)
    _, pred_inverse = np.unique(pred, return_inverse=True)
    u, v = int(truth_inverse.max()) + 1, int(pred_inverse.max()) + 1
    return np.bincount(v * truth_inverse + pred_inverse, minlength=u * v).reshape(u, v)


def instance_scores(y, d, labels):
    table = overlap_table(y, labels)
    ntrue = table.sum(axis=1)
    npred = table.sum(axis=0)
    iou = (table / (ntrue[:, None] + npred - table)).max(axis=1)
    iy, first = np.unique(y, return_index=True)
    kind = d[first]
    dim_table = overlap_table(d, labels)
    cross_pairs = choose2(npred).sum() - choose2(dim_table).sum()
    possible_cross = choose2(len(d)) - choose2(dim_table.sum(axis=1)).sum()
    present_groups = {f"iou_d{i}": (float(iou[kind == i].mean()) if (kind == i).any() else None)
                      for i in (1, 2, 3)}
    return dict(instance_ari=adjusted_rand_score(y, labels),
                stratum_ari=adjusted_rand_score(d, labels),
                instance_iou=float(iou.mean()), dim_balanced_iou=float(np.nanmean(
                    [v for v in present_groups.values() if v is not None])),
                **present_groups, predicted_clusters=len(npred), true_entities=len(iy),
                cross_merge_rate=float(cross_pairs / possible_cross),
                cross_cluster_contamination=float(cross_pairs / max(1, choose2(npred).sum())),
                same_entity_split_rate=float(1 - choose2(table).sum() / choose2(ntrue).sum()))


def near_other_dimension(x, d):
    near = np.zeros(len(d), dtype=bool)
    for dim in np.unique(d):
        inside = d == dim
        pitch = cKDTree(x[inside]).query(x[inside], k=5)[0][:, -1]
        cross = cKDTree(x[~inside]).query(x[inside], k=1)[0]
        near[inside] = cross <= pitch
    return near


def intrinsic_scores(d, dimension, near):
    present = np.unique(d)
    matrix = confusion_matrix(d, dimension, labels=[1, 2, 3])
    out = dict(dimension_macro_f1=f1_score(d, dimension, labels=present, average="macro", zero_division=0),
               dimension_accuracy=float(np.mean(d == dimension)))
    for i in (1, 2, 3):
        same = d == i
        out[f"f1_d{i}"] = f1_score(same, dimension == i, zero_division=0) if same.any() else None
        out[f"recall_d{i}"] = float(np.mean(dimension[same] == i)) if same.any() else None
        for where, mask in (("near", same & near), ("far", same & ~near)):
            out[f"recall_d{i}_{where}"] = float(np.mean(dimension[mask] == i)) if mask.any() else None
        for j in (1, 2, 3):
            out[f"dim_{i}_as_{j}"] = int(matrix[i - 1, j - 1])
    return out


def fit(method, x, cache, seed, config):
    if method == "Waveguide V1":
        result = WaveguideV1(cache=cache).fit(x, seed=seed)
        return result.labels, result.dimensions, dict(seeds=result.stats["seeds"],
                    volume_channels=result.stats["volume_channels"])
    if method == "Tensor Voting":
        k, scale, balance, penalty = config["TensorVoting"]
        labels, dimension = tensor_labels(*tensor_field(x, k, scale), balance, penalty, "eigengap")
        return labels, dimension, {}
    if method == "SMCE-local":
        k, penalty = config["SMCE"]
        graph = Smce(x, k)
        coefficient, frac, iterations = graph.coefficients(penalty)
        labels = graph.embedding(coefficient).cluster()
        return labels, smce_dimension(coefficient, labels), dict(smce_converged=frac, smce_iterations=iterations)
    if method == "Local PCA dimensions":
        k, retained, _, _ = config["PCA auto"]
        return None, LocalGeometry(x, k).dimension("PCA_spectral", retained), {}
    name, key = {"HDBSCAN": ("HDBSCAN", "HDBSCAN"), "PCA spectral auto": ("PCA_spectral", "PCA auto"),
                 "TWO-NN auto": ("TWO-NN_graph", "TWO-NN auto")}[method]
    labels, dimension, rejected = classify(name, x, config[key])
    return labels, dimension, {"pre_reassignment_fraction": rejected} if name == "HDBSCAN" else {}


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
