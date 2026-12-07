"""Construct the original edge, face and uniform-interior point clouds from ABC B-reps."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def coordinate(vector):
    return vector.x, vector.y, vector.z


def allocate(weights, total, minimum):
    weights = np.asarray(weights, dtype=float)
    residual = max(0, total - minimum * len(weights))
    scaled = residual * weights / weights.sum()
    floor = scaled.astype(int)
    left = residual - floor.sum()
    floor[np.argsort(-(scaled - floor), kind="stable")[:left]] += 1
    return floor + minimum


def sharp_edges(solid, diagonal, part):
    records = []
    threshold = np.cos(np.deg2rad(30.0))
    for index, edge in enumerate(solid.Edges, 1):
        faces = solid.ancestorsOfType(edge, part.Face)
        if len(faces) != 2 or faces[0].isSame(faces[1]) or edge.Length < diagonal * 1e-7:
            continue
        dots = []
        for fraction in (.25, .5, .75):
            u = edge.FirstParameter + fraction * (edge.LastParameter - edge.FirstParameter)
            point = edge.valueAt(u)
            try:
                normal_a, normal_b = (face.normalAt(*face.Surface.parameter(point)) for face in faces)
                dots.append(normal_a.dot(normal_b))
            except (ValueError, RuntimeError):
                continue
        if dots and np.median(dots) < threshold:
            records.append((index, edge))
    return records


def surface_samples(face, number, deflection, rng):
    vertices, triangles = face.tessellate(deflection)
    if not triangles:
        raise ValueError("positive-area B-rep face has no triangles")
    xyz = np.array([coordinate(vertex) for vertex in vertices])[np.asarray(triangles)]
    area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) * .5
    if not area.sum() > 0:
        raise ValueError("positive-area B-rep face has zero tessellation area")
    xyz = xyz[rng.choice(len(xyz), size=number, p=area / area.sum())]
    # Square-root barycentric transform gives uniform sampling on each triangle.
    r, s = rng.random((2, number))
    r = np.sqrt(r)
    weights = np.column_stack((1 - r, r * (1 - s), r * s))
    return np.einsum("ni,nij->nj", weights, xyz)


def enclosure_classifier(solid, diagonal):
    """A closed tessellation accelerates queries away from the exact B-rep boundary."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import reference, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
    from vtkmodules.vtkFiltersModeling import vtkSelectEnclosedPoints

    deflection = diagonal * .00035
    vertices, triangles = solid.tessellate(deflection)
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.array([coordinate(v) for v in vertices]), deep=True))
    cells = vtkCellArray()
    offsets = np.arange(0, 3 * (len(triangles) + 1), 3, dtype=np.int64)
    indices = np.array(triangles, dtype=np.int64).ravel()
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(indices, deep=True))
    mesh = vtkPolyData()
    mesh.SetPoints(pts)
    mesh.SetPolys(cells)
    enclosed = vtkSelectEnclosedPoints()
    if not enclosed.IsSurfaceClosed(mesh):
        return None, None
    enclosed.SetTolerance(1e-10)
    enclosed.Initialize(mesh)
    locator = vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    hit = [0., 0., 0.]
    cell, sub, distance_sq = reference(0), reference(0), reference(0.)

    def classify(point):
        if locator.FindClosestPointWithinRadius(point, 2 * deflection, hit, cell, sub, distance_sq):
            return None
        return bool(enclosed.IsInsideSurface(point))

    return classify, enclosed.Complete


def interior_samples(solid, number, bounds, diagonal, app, rng):
    low, high = bounds
    fill = np.clip(solid.Volume / np.prod(high - low), 1e-10, 1.)
    tolerance = 1e-8 * diagonal
    remaining = number
    samples = []
    spent = 0
    exact_queries = 0
    budget = 600_000
    classify, close = enclosure_classifier(solid, diagonal)
    try:
        while remaining and spent < budget:
            batch = min(4096, budget - spent, max(64, int(np.ceil(1.1 * remaining / fill))))
            for point in rng.uniform(low, high, (batch, 3)):
                spent += 1
                inside = classify(point) if classify else None
                if inside is None:
                    exact_queries += 1
                    inside = solid.isInside(app.Vector(*point), tolerance, False)
                if inside:
                    samples.append(point)
                    remaining -= 1
                    if not remaining:
                        break
    finally:
        if close:
            close()
    if remaining:
        raise ValueError(f"interior sampling exhausted ({number - remaining}/{number} points)")
    return np.asarray(samples), spent, float(fill), exact_queries


def sample_model(step, out, freecad):
    sys.path.insert(0, str(freecad))
    import FreeCAD as app
    import Part

    shape = Part.read(str(step))
    solids = shape.Solids
    if len(solids) != 1:
        return {"geometry_status": "skip", "reason": f"{len(solids)} solids"}
    solid = solids[0]
    if not solid.isClosed() or not solid.isValid():
        return {"geometry_status": "skip", "reason": "solid is open or invalid"}
    box = solid.BoundBox
    low = np.array([box.XMin, box.YMin, box.ZMin])
    high = np.array([box.XMax, box.YMax, box.ZMax])
    diagonal = box.DiagonalLength
    if not np.isfinite(diagonal) or diagonal <= 0 or solid.Volume <= 0 or np.any(high <= low):
        return {"geometry_status": "skip", "reason": "degenerate bounds or volume"}
    edges = sharp_edges(solid, diagonal, Part)
    if not edges:
        return {"geometry_status": "skip", "reason": "no sharp two-face edge"}
    faces = [(i, face) for i, face in enumerate(solid.Faces, 1) if face.Area > diagonal**2 * 1e-12]
    if not faces:
        return {"geometry_status": "skip", "reason": "no positive-area face"}

    abc_id = step.name.split("_")[0]
    rng = np.random.default_rng(np.random.SeedSequence([20261207, int(abc_id)]))
    points, dim, label, entities = [], [], [], []

    def append(xyz, dimension, reference, measure, geom_type):
        points.append(xyz)
        dim.append(np.full(len(xyz), dimension, dtype=np.int8))
        label.append(np.full(len(xyz), len(entities), dtype=np.int32))
        entities.append(dict(entity=len(entities), dimension=dimension, brep_index=reference,
                             samples=len(xyz), measure=measure, geometry=geom_type))

    for (index, edge), count in zip(edges, allocate([edge.Length for _, edge in edges], 320, 3)):
        samples = edge.discretize(Number=int(2 * count + 1))
        xyz = np.array([coordinate(point) for point in samples[1:-1:2]])
        if len(xyz) != count:
            raise ValueError(f"edge {index} gave {len(xyz)} samples, expected {count}")
        append(xyz, 1, index, edge.Length, type(edge.Curve).__name__)

    for (index, face), count in zip(faces, allocate([face.Area for _, face in faces], 1440, 6)):
        xyz = surface_samples(face, count, diagonal * 0.00035, rng)
        append(xyz, 2, index, face.Area, type(face.Surface).__name__)

    xyz, proposals, box_fill, exact = interior_samples(solid, 1280, (low, high), diagonal, app, rng)
    append(xyz, 3, 1, solid.Volume, "solid")
    x = (np.vstack(points) - .5 * (low + high)) / diagonal
    y = np.concatenate(label)
    d = np.concatenate(dim)
    if not np.isfinite(x).all() or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("sampled coordinates are nonfinite or duplicated")
    order = rng.permutation(len(x))
    np.savez_compressed(out / f"{abc_id}.npz", points=x[order], truth=y[order], true_dimension=d[order])
    (out / f"{abc_id}_entities.json").write_text(json.dumps(entities, indent=2) + "\n")
    return dict(geometry_status="ok", reason="", cad_kernel="FreeCAD " + ".".join(app.Version()[:3]),
                edges=len(edges), faces=len(faces), planar_faces=sum(e["geometry"] == "Plane" for e in entities),
                curved_edges=sum(e["dimension"] == 1 and e["geometry"] != "Line" for e in entities),
                edges_total=len(solid.Edges), faces_total=len(solid.Faces), bbox_fill=box_fill,
                length_1d=sum(edge.Length for _, edge in edges), area_2d=sum(face.Area for _, face in faces),
                volume_3d=solid.Volume, diagonal=diagonal, n1=int((d == 1).sum()), n2=int((d == 2).sum()),
                n3=int((d == 3).sum()), n=len(x), volume_proposals=proposals, exact_volume_queries=exact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory prepared by fetch_steps")
    parser.add_argument("--freecad", type=Path, default=Path("/usr/lib/freecad-python3/lib"))
    parser.add_argument("--part", help="ABC model ID from the selected cohort")
    args = parser.parse_args()
    cohort = args.source / "cohort"
    output = cohort / "clouds"
    output.mkdir(exist_ok=True)
    records = json.loads((cohort / "selected.json").read_text())
    if args.part:
        records = [record for record in records if record["id"] == args.part]
        if not records:
            parser.error("model is absent from the selected cohort")
    for record in records:
        step = args.source / "steps" / record["name"]
        if hashlib.sha256(step.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"STEP digest differs for {record['id']}")
        sampled = sample_model(step, output, args.freecad)
        for key in ("n1", "n2", "n3"):
            if sampled.get(key) != record[key]:
                raise ValueError(f"sampling differs for {record['id']} ({key}): {sampled}")
        print(record["id"], sampled["n"], "points sampled", flush=True)


if __name__ == "__main__":
    main()
