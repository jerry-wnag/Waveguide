"""Fetch the exact STEP inputs listed in the checked-in ABC cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


MIRROR = "https://concept-collection.github.io/abc-step-1000/"
MANIFEST = Path(__file__).with_name("data") / "selected.json"


def fetch(step_directory, record):
    target = step_directory / record["name"]
    expected = record["sha256"]
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return
    for attempt in range(3):
        try:
            with urlopen(MIRROR + record["path"], timeout=30) as source:
                payload = gzip.decompress(source.read())
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"STEP digest differs for ABC model {record['id']}")
            temporary = target.with_suffix(".step.tmp")
            temporary.write_bytes(payload)
            temporary.replace(target)
            return
        except (OSError, EOFError):
            if attempt == 2:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", action="append", metavar="ABC_ID", help="Optional subset for a quick replay")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    selected = json.loads(MANIFEST.read_text())
    if args.part:
        ids = set(args.part)
        selected = [record for record in selected if record["id"] in ids]
        if len(selected) != len(ids):
            parser.error("some requested models do not belong to the ABC cohort")
    steps = args.output / "steps"
    cohort = args.output / "cohort"
    steps.mkdir(parents=True, exist_ok=True)
    cohort.mkdir(exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda record: fetch(steps, record), selected))
    (cohort / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(f"Verified {len(selected)} original STEP files")


if __name__ == "__main__":
    main()
