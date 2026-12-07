"""Compare the original and tangent-contact FreeCAD assembly samples."""

from argparse import ArgumentParser
from pathlib import Path
import shutil

from waveguide._engine.cad_contact_benchmark import main as compare
from waveguide._engine.cad_contact_plot import plot


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/cad"))
    parser.add_argument("--trials", type=int, default=1, choices=range(1, 7))
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1] / "benchmarks" / "data"
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data / "cad" / "contact_geometry.json", args.out / "contact_geometry.json")
    compare(["--out", str(args.out), "--reference", str(data / "cad"),
             "--config", str(data / "v1_baselines.json"), "--trials", str(args.trials)])
    plot(args.out)


if __name__ == "__main__":
    main()
