"""Replay native inball certificates on rotated sheets and solid corners."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from waveguide._engine.chords import case
from waveguide._engine.evaluate import write_csv
from waveguide._engine.solid import compile_geometry


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/tri_sheet"))
    parser.add_argument("--rotations", type=int, default=24)
    args = parser.parse_args()
    if args.rotations < 1:
        parser.error("Expected at least one rotation per sampling configuration")
    args.out.mkdir(parents=True, exist_ok=True)
    kernel = compile_geometry(args.out / "spatial.so")
    rows = [
        case(geometry, sampling, trial, seed, kernel, test_inball=True, compare_cap=False)
        for geometry, sampling, trial, seed in product(
            ("sheets", "cube_corner"), ("uniform", "uneven", "jitter"),
            range(args.rotations), (15000, 51031, 72031),
        )
    ]
    write_csv(args.out / "pressure.csv", rows)
    sheets = [row for row in rows if row["geometry"] == "sheets"]
    corners = [row for row in rows if row["geometry"] == "cube_corner"]
    print(f"False solid detections on sheets {sum(row['chord_3d'] for row in sheets)}/{len(sheets)}")
    print(f"Solid corner detections {sum(row['chord_3d'] for row in corners)}/{len(corners)}")


if __name__ == "__main__":
    main()
