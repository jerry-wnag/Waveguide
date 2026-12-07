"""Replace only the 1,280 solid-interior points of each archived ABC cloud."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np


NUMBER = 1280
SEED = 324972
MESH_PREFILTER_MODEL = "00000125"


class SolidQueries:
    """Use the B-rep mesh for fast enclosure and the B-rep test near its boundary."""

    def __init__(self, solid, diagonal, vector):
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonCore import reference, vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
        from vtkmodules.vtkFiltersCore import vtkStaticCleanPolyData
        from vtkmodules.vtkFiltersModeling import vtkSelectEnclosedPoints

        self.solid, self.vector = solid, vector
        self.tolerance = 1e-8 * diagonal
        deflection = .00035 * diagonal
        self.guard = 2 * deflection
        vertices, triangles = solid.tessellate(deflection)
        points = vtkPoints()
        xyz = np.array([(a.x, a.y, a.z) for a in vertices])
        points.SetData(numpy_to_vtk(xyz, deep=True))
        facets = vtkCellArray()
        offsets = np.arange(0, 3 * (len(triangles) + 1), 3, dtype=np.int64)
        indices = np.asarray(triangles, dtype=np.int64).ravel()
        facets.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(indices, deep=True))
        mesh = vtkPolyData()
        mesh.SetPoints(points)
        mesh.SetPolys(facets)
        selector = vtkSelectEnclosedPoints()
        if not selector.IsSurfaceClosed(mesh):
            clean = vtkStaticCleanPolyData()
            clean.SetInputData(mesh)
            clean.ToleranceIsAbsoluteOn()
            clean.SetAbsoluteTolerance(1e-8 * diagonal)
            clean.Update()
            mesh = clean.GetOutput()
        self.selector = selector if selector.IsSurfaceClosed(mesh) else None
        if self.selector:
            self.selector.SetTolerance(1e-10)
            self.selector.Initialize(mesh)
        self.mesh = mesh
        self.locator = vtkStaticCellLocator()
        self.locator.SetDataSet(mesh)
        self.locator.BuildLocator()
        self.hit = [0., 0., 0.]
        self.cell, self.sub, self.dist = reference(0), reference(0), reference(0.)
        self.exact_count = 0

    def inside(self, cloud):
        return np.fromiter((self.contains(point) for point in cloud), dtype=bool, count=len(cloud))

    def candidate_membership(self, cloud, prefilter):
        if prefilter and self.selector:
            plausible = np.fromiter((self.selector.IsInsideSurface(point) for point in cloud),
                                    dtype=bool, count=len(cloud))
            if plausible.sum() >= NUMBER:
                plausible[plausible] = self.inside(cloud[plausible])
            return plausible
        return self.inside(cloud)

    def contains(self, point):
        near = (not self.selector or self.locator.FindClosestPointWithinRadius(
            point, self.guard, self.hit, self.cell, self.sub, self.dist))
        if near:
            self.exact_count += 1
            return self.solid.isInside(self.vector(*point), self.tolerance, False)
        return bool(self.selector.IsInsideSurface(point))

    def depth(self, cloud):
        result = np.empty(len(cloud))
        for i, point in enumerate(cloud):
            self.locator.FindClosestPoint(point, self.hit, self.cell, self.sub, self.dist)
            result[i] = float(self.dist)**.5
        return result

    def close(self):
        if self.selector:
            self.selector.Complete()


def lattice_points(low, high, pitch, phase):
    length = high - low
    one_layer = length < pitch
    counts = np.where(one_layer, 1, np.ceil(length / pitch - phase)).astype(int)
    if int(np.prod(counts)) > 1_000_000:
        raise ValueError(f"candidate lattice too dense: {counts.tolist()}")
    sites = np.indices(counts).reshape(3, -1).T
    return low + np.where(one_layer, .5 * length, pitch * (sites + phase))


def count_matched_grid(low, high, nominal, phase, solid, prefilter):
    """Search lattice pitch using only the interior-site count."""
    best, best_pitch = None, None
    lo, hi = 0., np.inf
    pitch = nominal
    attempts = []
    for _ in range(11):
        candidates = lattice_points(low, high, pitch, phase)
        inside = candidates[solid.candidate_membership(candidates, prefilter)]
        count = len(inside)
        attempts.append(dict(pitch=float(pitch), box_sites=len(candidates), inside=count))
        if count >= NUMBER:
            if best is None or count < len(best):
                best, best_pitch = inside, pitch
            if count <= NUMBER * 1.025:
                break
            lo = max(lo, pitch)
        else:
            hi = min(hi, pitch)
        if lo and np.isfinite(hi):
            if hi / lo < 1.0005:
                break
            pitch = (lo * hi)**.5
        else:
            ratio = (max(1, count) / (NUMBER + 12))**(1 / 3)
            pitch *= np.clip(ratio, .78, .993) if count < NUMBER else np.clip(ratio, 1.007, 1.19)
    return best, best_pitch, attempts


def one(record, source, output, freecad, prefilter=False):
    sys.path.insert(0, str(freecad))
    import FreeCAD as app
    import Part

    abc_id = record["id"]
    step = source / "steps" / record["name"]
    with step.open("rb") as data:
        if hashlib.sha256(data.read()).hexdigest() != record["sha256"]:
            raise ValueError(f"STEP digest changed for {abc_id}")
    with np.load(source / "cohort" / "clouds" / f"{abc_id}.npz", allow_pickle=False) as data:
        x, d = data["points"], data["true_dimension"]
    mask = d == 3
    if int(mask.sum()) != NUMBER:
        raise ValueError(f"original cloud {abc_id} has {int(mask.sum())} interior points")
    shape = Part.read(str(step))
    if len(shape.Solids) != 1:
        raise ValueError(f"model {abc_id} no longer imports as one solid")
    solid = shape.Solids[0]
    box = solid.BoundBox
    low = np.array([box.XMin, box.YMin, box.ZMin])
    high = np.array([box.XMax, box.YMax, box.ZMax])
    diagonal = box.DiagonalLength
    center = .5 * (low + high)
    if not np.isclose(diagonal, record["diagonal"], rtol=1e-9) or not np.isclose(
        solid.Volume, record["volume_3d"], rtol=1e-8
    ):
        raise ValueError(f"STEP geometry no longer matches the archived bounds or volume for {abc_id}")
    nominal = (solid.Volume / NUMBER)**(1 / 3)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(abc_id)]))
    queries = SolidQueries(solid, diagonal, app.Vector)
    searches = []
    try:
        pool, pitch, phase = None, None, None
        for _ in range(4):
            shift = rng.random(3)
            trial, scale, attempts = count_matched_grid(low, high, nominal, shift, queries, prefilter)
            searches.append(dict(phase=shift.tolist(), trials=attempts))
            if trial is not None and (pool is None or len(trial) < len(pool)):
                pool, pitch, phase = trial, scale, shift
            if pool is not None and len(pool) <= 1.07 * NUMBER:
                break
        if pool is None:
            raise ValueError(f"no lattice supplies {NUMBER} interior sites: {searches}")
        selected = rng.permutation(len(pool))[:NUMBER]
        grid = pool[selected]
        candidate = grid + rng.uniform(-.25, .25, grid.shape) * np.minimum(pitch, high - low)
        accept = queries.inside(candidate)
        jitter = np.where(accept[:, None], candidate, grid)
        old_depth = queries.depth(x[mask] * diagonal + center) / nominal
        depth_grid = queries.depth(grid) / nominal
        depth_jitter = queries.depth(jitter) / nominal
    finally:
        queries.close()
    np.savez_compressed(output / "volumes" / f"{abc_id}.npz",
                        grid=(grid - center) / diagonal, jitter=(jitter - center) / diagonal,
                        depth_uniform=old_depth, depth_grid=depth_grid, depth_jitter=depth_jitter)
    report = dict(id=abc_id, status="ok", count=NUMBER, normalized_grid_pitch=pitch / diagonal,
                  normalized_nominal_pitch=nominal / diagonal, grid_pool=len(pool), phase_searches=searches,
                  single_layer_bbox_axes=np.flatnonzero(high - low < pitch).tolist(),
                  jitter_retained_center=int((~accept).sum()), orientation="native STEP axes",
                  phase=phase.tolist(), closed_mesh=bool(queries.selector), mesh_prefilter=prefilter,
                  exact_queries=queries.exact_count,
                  depth_p90_over_nominal=float(np.quantile(old_depth, .9)))
    (output / "volumes" / f"{abc_id}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def worker(args, record):
    prefix = args.output / "volumes" / record["id"]
    if prefix.with_suffix(".json").exists() and prefix.with_suffix(".npz").exists():
        return json.loads(prefix.with_suffix(".json").read_text())
    command = [sys.executable, str(Path(__file__).resolve()), str(args.source), str(args.output),
               "--one", record["id"], "--freecad", str(args.freecad)]
    start = perf_counter()
    try:
        run = subprocess.run(command, capture_output=True, text=True, check=True, timeout=args.timeout)
        return json.loads(run.stdout.strip().splitlines()[-1]) | {"sampling_seconds": perf_counter() - start}
    except subprocess.CalledProcessError as exc:
        return dict(id=record["id"], status="error", reason=exc.stderr[-2000:])
    except subprocess.TimeoutExpired:
        return dict(id=record["id"], status="error", reason=f"sampling exceeded {args.timeout} seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original ABC evaluation directory with STEP and cohort inputs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--freecad", type=Path, default=Path("/usr/lib/freecad-python3/lib"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--one")
    parser.add_argument("--mesh-prefilter", action="store_true", help="Fast candidate screen for a slow single STEP")
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.output = args.output.resolve()
    (args.output / "volumes").mkdir(parents=True, exist_ok=True)
    selected = json.loads((args.source / "cohort" / "selected.json").read_text())
    if args.one:
        item = next(row for row in selected if row["id"] == args.one)
        prefilter = args.mesh_prefilter or args.one == MESH_PREFILTER_MODEL
        print(json.dumps(one(item, args.source, args.output, args.freecad, prefilter)), flush=True)
        return
    rows = {}
    with ThreadPoolExecutor(args.workers) as executor:
        futures = [executor.submit(worker, args, item) for item in selected]
        for i, pending in enumerate(as_completed(futures), 1):
            row = pending.result()
            rows[row["id"]] = row
            print(i, row["id"], row.get("grid_pool"), row.get("jitter_retained_center"), row.get("reason", ""), flush=True)
    log = [rows[item["id"]] for item in selected]
    (args.output / "sampling.json").write_text(json.dumps(log, indent=2) + "\n")
    if any(row["status"] != "ok" for row in log):
        raise SystemExit("Some ABC parts failed resampling. See sampling.json for details.")


if __name__ == "__main__":
    main()
