"""Evaluate simulated LiDAR and T-web, and optionally replay Hopkins 155."""

from argparse import ArgumentParser
from pathlib import Path

from benchmarks._helpers.hopkins import main as run_hopkins
from waveguide._engine.science import main as run_science


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/domain_boundaries"))
    parser.add_argument("--points", type=int, default=8_000)
    parser.add_argument("--hopkins-dir", type=Path)
    args = parser.parse_args()
    if args.hopkins_dir is not None and not args.hopkins_dir.is_dir():
        parser.error("Hopkins data directory does not exist")
    run_science(["--out", str(args.out / "science"), "--points", str(args.points)])
    if args.hopkins_dir is not None:
        run_hopkins(["--data", str(args.hopkins_dir), "--out", str(args.out / "hopkins")])


if __name__ == "__main__":
    main()
