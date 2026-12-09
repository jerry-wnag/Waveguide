"""Replay the exact v1.0.0 source on saved bounded-probe observations.

Run this script from the experiment checkout with --frozen-root pointing at a
clean detached checkout of the pinned tag. No experimental waveguide module is
imported. Saved observations, point order, and fit seeds are reused exactly.
This replay measures output parity, not comparative runtime.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import perf_counter


FROZEN_COMMIT = "d9c8900c7872a5870e236983bc48337bdcf7dc74"
FROZEN_MAIN_COMMIT = "62be5d989e3d39d7dfb66fef8896d19f55ea1706"
THREAD_NAMES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def git(root, *arguments):
    return subprocess.check_output(["git", *arguments], cwd=root, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frozen = args.frozen_root.resolve()
    inputs = args.inputs.resolve()
    out = args.out.resolve()
    if git(frozen, "rev-parse", "HEAD") != FROZEN_COMMIT:
        parser.error("frozen checkout must be the exact pinned v1.0.0 commit")
    if git(frozen, "status", "--porcelain"):
        parser.error("frozen checkout must be clean")
    if any(name == "waveguide" or name.startswith("waveguide.") for name in sys.modules):
        parser.error("waveguide has already been imported before source isolation")
    if (out / "manifest.json").exists() or list((out / "cases").glob("*.npz")):
        parser.error("choose a fresh output directory")
    for name in THREAD_NAMES:
        os.environ[name] = "1"
    sys.path.insert(0, str(frozen))

    import numpy as np
    import scipy
    import sklearn
    from threadpoolctl import threadpool_info, threadpool_limits
    from waveguide._engine.native import Kernel, compile_kernel
    from waveguide._engine.release import WaveguideV1
    from waveguide._engine.solid import GeometryKernel, compile_geometry
    from waveguide._engine.surface import SurfaceStage

    def loaded_sources():
        modules = {}
        for name, module in list(sys.modules.items()):
            if name != "waveguide" and not name.startswith("waveguide."):
                continue
            source = Path(module.__file__).resolve()
            if not source.is_relative_to(frozen / "waveguide"):
                raise RuntimeError(f"mixed-source import: {name}: {source}")
            modules[name] = str(source.relative_to(frozen))
        return modules

    def array_hash(value):
        return hashlib.sha256(np.asarray(value, dtype="<f8").tobytes(order="C")).hexdigest()

    def same_partition(left, right):
        left_count = np.unique(left).size
        right_count = np.unique(right).size
        pair_count = np.unique(np.column_stack((left, right)), axis=0).shape[0]
        return bool(left_count == right_count == pair_count)

    input_manifest_path = inputs / "manifest.json"
    input_manifest = json.loads(input_manifest_path.read_text())
    if not input_manifest.get("completed"):
        parser.error("input run is incomplete")
    expected_cases = input_manifest["case_sha256"]
    paths = sorted((inputs / relative) for relative in expected_cases)
    if not paths:
        parser.error("input run has no cases")
    for name in ("cases", "kernels"):
        (out / name).mkdir(parents=True, exist_ok=True)
    sources = sorted(p for p in (frozen / "waveguide").rglob("*")
                     if p.suffix in (".py", ".c", ".cpp"))
    frozen_engine_tree = git(frozen, "rev-parse", FROZEN_COMMIT + ":waveguide")
    main_engine_tree = git(frozen, "rev-parse", FROZEN_MAIN_COMMIT + ":waveguide")
    if frozen_engine_tree != main_engine_tree:
        raise AssertionError("pinned main and v1.0.0 waveguide source trees differ")
    manifest = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed": False,
        "frozen_commit": FROZEN_COMMIT,
        "frozen_main_commit": FROZEN_MAIN_COMMIT,
        "frozen_waveguide_tree": frozen_engine_tree,
        "frozen_main_waveguide_tree": main_engine_tree,
        "main_and_v1_engine_trees_identical": True,
        "frozen_checkout": str(frozen),
        "frozen_git_status": git(frozen, "status", "--porcelain"),
        "runner_sha256": file_hash(Path(__file__).resolve()),
        "source_sha256": {str(p.relative_to(frozen)): file_hash(p) for p in sources},
        "loaded_waveguide_modules": loaded_sources(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "thread_environment": {name: os.environ[name] for name in THREAD_NAMES},
        "arguments": {key: str(value) for key, value in vars(args).items()},
        "input_manifest_sha256": file_hash(input_manifest_path),
        "input_run_commit": input_manifest["git_commit"],
        "input_run_scientific_sha256": input_manifest["scientific_combined_sha256"],
        "expected_cases": len(paths),
        "fit_options": {"stage_merge": False, "stage_grow": False,
                        "volume_aabb": True, "reuse_relay_geometry": True,
                        "random_state": "saved seed + 2718", "workers": 1,
                        "refine_stage": "SurfaceStage()"},
        "frozen_defaults": {"inball_ratio": 1.18, "soft_shell": False,
                            "intersection_fragments": False, "rank_guard": True,
                            "exterior_witness": True},
        "protocol": "Exact frozen source; single worker; saved observations and ordering; truth never supplied to fit; diagnostic search outputs are not used",
        "timing_scope": "replay completion time only; not a paired runtime benchmark",
    }
    dump_json(out / "manifest.json", manifest)
    compile_kernel(out / "kernels/trace.so")
    compile_geometry(out / "kernels/geometry.so")
    trace = Kernel(out / "kernels/trace.so")
    geometry = GeometryKernel(out / "kernels/geometry.so")
    manifest["kernel_sha256"] = {name: file_hash(out / "kernels" / name)
                                 for name in ("trace.so", "geometry.so")}
    records = []
    start = perf_counter()
    counters = {name: {"cases": 0, "points": 0}
                for name in ("labels", "dimensions", "covered", "nominal_certified")}
    partition_different_cases = 0
    with threadpool_limits(limits=1):
        manifest["threadpools"] = threadpool_info()
        for index, path in enumerate(paths, 1):
            relative = str(path.relative_to(inputs))
            checksum = file_hash(path)
            if checksum != expected_cases[relative]:
                raise AssertionError(f"input archive hash mismatch: {relative}")
            matched = re.fullmatch(r"(.+)_s(\d+)_u(\d+)\.npz", path.name)
            if not matched:
                raise AssertionError(f"unexpected case name: {path.name}")
            scene, seed, ratio_integer = matched.groups()
            seed, ratio = int(seed), int(ratio_integer) / 1000
            with np.load(path, allow_pickle=False) as saved:
                observed = saved["observed"]
                original_observed = observed.copy()
                observed_sha256 = array_hash(observed)
                rows = json.loads(str(saved["rows_json"]))
                row = rows[0]
                if (row["scene"], row["seed"], row["ratio"]) != (scene, seed, ratio):
                    raise AssertionError(f"case identity mismatch: {relative}")
                if observed_sha256 != row["observed_sha256"]:
                    raise AssertionError(f"observed array hash mismatch: {relative}")
                model = WaveguideV1(
                    observed, kernel=trace, geometry_kernel=geometry, frame_kernel=geometry,
                    stage=SurfaceStage(False, False), volume_aabb=True,
                    reuse_relay_geometry=True,
                )
                raw = model.fit(random_state=seed + 2718, workers=1)
                result = model.refine(raw, SurfaceStage())
                np.testing.assert_array_equal(observed, original_observed)
                arrays = {"labels": result.labels, "dimensions": result.dimensions,
                          "covered": result.covered, "nominal_certified": result.certified,
                          "raw_labels": raw.labels, "raw_dimensions": raw.dimensions,
                          "observed_sha256": np.asarray(observed_sha256),
                          "input_case_sha256": np.asarray(checksum),
                          "scene": np.asarray(scene), "seed": np.asarray(seed),
                          "ratio": np.asarray(ratio)}
                differences = {}
                for name in counters:
                    previous = saved["baseline_" + name]
                    difference = int(np.count_nonzero(arrays[name] != previous))
                    differences[name] = difference
                    counters[name]["cases"] += int(difference > 0)
                    counters[name]["points"] += difference
                partition_equal = same_partition(result.labels, saved["baseline_labels"])
                partition_different_cases += int(not partition_equal)
                np.testing.assert_array_equal(saved["baseline_labels"], saved["capture_labels"])
                np.testing.assert_array_equal(saved["baseline_dimensions"], saved["capture_dimensions"])
            target = out / relative
            np.savez_compressed(target, **arrays)
            records.append({"case_file": relative, "scene": scene, "seed": seed,
                            "ratio": ratio, "points": len(observed),
                            "input_case_sha256": checksum,
                            "observed_sha256": observed_sha256,
                            "output_sha256": file_hash(target),
                            "different_points_from_saved_local_baseline": differences,
                            "same_partition_as_saved_local_baseline": partition_equal})
            if index % 100 == 0 or index == len(paths):
                print(json.dumps({"completed": index, "total": len(paths),
                                  "elapsed_seconds": round(perf_counter() - start, 2),
                                  "different_cases": {key: value["cases"] for key, value in counters.items()},
                                  "partition_different_cases": partition_different_cases}), flush=True)
    manifest.update(
        completed=True, completed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=perf_counter() - start,
        completed_cases=len(records),
        point_observations=sum(r["points"] for r in records),
        differences_from_saved_local_baseline=counters,
        partition_different_cases=partition_different_cases,
        loaded_waveguide_modules=loaded_sources(),
        frozen_git_status_after=git(frozen, "status", "--porcelain"),
        case_sha256={r["case_file"]: r["output_sha256"] for r in records},
        records=records,
    )
    if manifest["frozen_git_status_after"]:
        raise AssertionError("frozen source checkout changed during replay")
    dump_json(out / "manifest.json", manifest)
    print(json.dumps({"completed": True, "cases": len(records),
                      "differences": counters, "partition_different_cases": partition_different_cases,
                      "out": str(out)}), flush=True)


if __name__ == "__main__":
    main()
