"""Time the six Table 1 validation scenes in interleaved single-process runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from waveguide._engine.evaluate import archive_specs, write_csv
from waveguide._engine.hard_baselines import evaluate_case
from waveguide._engine.native import compile_kernel
from waveguide._engine.solid import compile_geometry
from waveguide._engine.verify import fit


DATA = Path(__file__).resolve().parents[2] / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--case", help="Run one validation case")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    inputs = DATA / "archive"
    tasks = [(case, phase, seed) for case, phase, seed in archive_specs(inputs)
             if phase == "validation" and (args.case is None or args.case == case)]
    if not tasks:
        parser.error("No matching validation case")
    out = args.out.resolve()
    predictions = out / "last_predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    compile_kernel(out / "trace.so")
    compile_geometry(out / "geometry.so")
    config = json.loads((DATA / "v1_baselines.json").read_text())
    rows = []
    with threadpool_limits(limits=1):
        for case, phase, seed in tasks:
            with np.load(inputs / f"{case}.npz", allow_pickle=False) as bundle:
                points = bundle["points"]
            for repeat in range(args.repeats + 1):
                if repeat % 2:
                    _, _, _, seconds, _ = fit("v1", points, seed, out)
                baselines = evaluate_case((inputs, predictions, case, phase, config))
                if not repeat % 2:
                    _, _, _, seconds, _ = fit("v1", points, seed, out)
                if repeat:
                    rows.append(dict(case=case, repeat=repeat, method="Waveguide v1.0",
                                     seconds=seconds))
                    rows.extend(dict(case=case, repeat=repeat, method=row["method"],
                                     seconds=row["seconds"]) for row in baselines)
            print(case, flush=True)
    write_csv(out / "timing.csv", rows)


if __name__ == "__main__":
    main()
