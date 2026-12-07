"""Replay the 50k/100k native AABB and frozen indexed comparisons."""

import sys

from waveguide._engine.benchmark_index import main


if __name__ == "__main__":
    main(["--out", "runs/scalability", *sys.argv[1:]])
