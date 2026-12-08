"""Replay the two FreeCAD contact failures and their paired no-jitter controls."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from waveguide import WaveguideV1


CASES = (("grid", 4, "grid_4"), ("contact_witnesses", 5, "contact_witnesses_5"))
CONDITIONS = (("archived jitter", "j08"), ("jitter removed", "j00"))


def replay(archive, estimator):
    rows = []
    for sampling, index, case in CASES:
        for condition, jitter in CONDITIONS:
            with np.load(BytesIO(archive.read(f"inputs/{case}_{jitter}.npz")),
                         allow_pickle=False) as cloud:
                points, truth, dimensions = (
                    cloud[key] for key in ("points", "truth", "dimensions")
                )
            result = estimator.fit(points, seed=59111 + index)
            rows.append(dict(
                sampling=sampling,
                index=index,
                condition=condition,
                body_recall=float((result.dimensions[dimensions == 3] == 3).mean()),
                instance_ari=adjusted_rand_score(truth, result.labels),
                volume_channels=result.stats["volume_channels"],
                chord_checks=result.stats["chord_checks"],
                chord_rejected=result.stats["chord_rejected"],
            ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Waveguide_CAD_Jitter_Audit.zip")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    estimator = WaveguideV1(cache=args.out.parent / "cad_replay_cache")
    with ZipFile(args.archive) as archive, threadpool_limits(limits=1):
        rows = replay(archive, estimator)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
