"""Separate foreground quality and explicit background decisions."""
import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score


def metrics(labels, truth, dimensions=None, truth_dimensions=None):
    foreground = truth >= 0
    background = ~foreground
    rejected = labels < 0
    tp = int((background & rejected).sum())
    fp = int((foreground & rejected).sum())
    fn = int((background & ~rejected).sum())
    data = {
        "ari_all": adjusted_rand_score(truth, labels),
        "ari_foreground": adjusted_rand_score(truth[foreground], labels[foreground]),
        "noise_precision": tp / (tp + fp) if tp + fp else None,
        "noise_recall": tp / (tp + fn) if tp + fn else None,
        "noise_f1": 2. * tp / (2 * tp + fp + fn) if background.any() else None,
        "foreground_retention": float(np.mean(~rejected[foreground])),
        "clusters": int(np.unique(labels[~rejected]).size), "noise_points": int(rejected.sum()),
        "dim_macro_f1": None, "line_iou": None,
    }
    if truth_dimensions is None:
        return data
    if dimensions is not None:
        data["dim_macro_f1"] = f1_score(truth_dimensions[foreground], dimensions[foreground],
                                       labels=np.unique(truth_dimensions[foreground]),
                                       average="macro", zero_division=0)
    line = []
    for j in np.unique(truth[truth_dimensions == 1]):
        mask = (truth == j)
        types, sizes = np.unique(labels[mask & ~rejected], return_counts=True)
        if not len(types):
            line.append(0.)
            continue
        main = labels == types[sizes.argmax()]
        line.append(float(np.count_nonzero(main & mask) / np.count_nonzero(main | mask)))
    if line:
        data["line_iou"] = float(np.mean(line))
    return data
