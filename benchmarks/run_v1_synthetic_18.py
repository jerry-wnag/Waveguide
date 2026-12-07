"""Replay Waveguide and six comparison methods with frozen settings."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from waveguide._engine.evaluate import archive_specs, write_csv
from waveguide._engine.hard_baselines import evaluate_case
from waveguide._engine.native import compile_kernel
from waveguide._engine.solid import compile_geometry
from waveguide._engine.verify import archived


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/v1_synthetic"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    data = Path(__file__).resolve().with_name("data")
    inputs = data / "archive"
    settings = json.loads((data / "v1_baselines.json").read_text())
    native = args.out / "waveguide"
    baseline = args.out / "baselines"
    native.mkdir(parents=True, exist_ok=True)
    baseline.mkdir(parents=True, exist_ok=True)
    specs = [(name, phase, seed) for name, phase, seed in archive_specs(inputs)
             if args.cases is None or name in args.cases]
    if not specs:
        parser.error("No matching archived cases")
    compile_kernel(native / "trace.so")
    compile_geometry(native / "geometry.so")
    native_jobs = [(spec, inputs, native, ("v1_indexed",)) for spec in specs]
    other_jobs = [(inputs, baseline, name, phase, settings) for name, phase, _ in specs]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for left, right in zip(pool.map(archived, native_jobs), pool.map(evaluate_case, other_jobs)):
            left[0]["method"] = "Waveguide v1.0"
            rows.extend(left + right)
            print(left[0]["case"], [(r["method"], round(r["ari"], 4)) for r in left + right],
                  flush=True)
    fields = dict.fromkeys(key for row in rows for key in row)
    write_csv(args.out / "comparison.csv", [{key: row.get(key) for key in fields} for row in rows])


if __name__ == "__main__":
    main()
