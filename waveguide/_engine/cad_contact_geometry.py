"""Validate a translated rod against the same FreeCAD base with exact B-Rep queries."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys

from waveguide._engine.cad_extract import DEFAULT_MODULE, DEFAULT_SOURCE, coordinates, dominant_face


OUT = Path("submission_results/cad_contact")
LUG_FACE = 4
TOL_MM = 1e-7
WITNESS_DEPTH_MM = 0.5


def measure(source, metadata, module):
    sys.path.insert(0, str(module))
    import FreeCAD as app
    import Part

    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != metadata["source_sha256"]:
        raise ValueError("The B-Rep source differs from the separated reference")
    document = app.openDocument(str(source))
    base = document.getObject("Base").Shape.Solids[0]
    rod = document.getObject("BoomCylinderInner").Shape.Solids[0]
    bucket = document.getObject("Bucket").Shape.Solids[0]
    shaft_face_id, shaft = dominant_face(rod, "Cylinder")
    axis = shaft.Surface.Axis
    outward = -axis
    low, high = shaft.ParameterRange[2:]
    start = shaft.Surface.Center + low * axis
    tip = shaft.Surface.Center + high * axis

    # At the axial midpoint of the round lug, the rod cap is tangent to its
    # cylinder at the radial direction opposite the rod's axial approach.
    lug = base.Faces[LUG_FACE - 1]
    cylinder = lug.Surface
    u0, u1, v0, v1 = lug.ParameterRange
    rim = lug.valueAt(u0, (v0 + v1) / 2)
    hub = cylinder.Center + (rim - cylinder.Center).dot(cylinder.Axis) * cylinder.Axis
    u, v = cylinder.parameter(hub + cylinder.Radius * outward)
    location = lug.valueAt(u, v)
    displacement = location - tip
    inward_witness = location - WITNESS_DEPTH_MM * outward

    moved = rod.copy()
    moved.translate(displacement)
    original_axis = Part.makeLine(tip, start)
    moved_axis = Part.makeLine(location, start + displacement)
    rod_cap = Part.Vertex(tip)
    moved_cap = Part.Vertex(location)
    checks = {
        "separated_axis_to_base_mm": original_axis.distToShape(base)[0],
        "separated_rod_to_base_mm": rod.distToShape(base)[0],
        "contact_axis_to_base_mm": moved_axis.distToShape(base)[0],
        "contact_rod_to_base_mm": moved.distToShape(base)[0],
        "contact_trimmed_lug_to_end_mm": lug.distToShape(moved_cap)[0],
        "contact_axis_inside_base_length_mm": moved_axis.common(base).Length,
        "contact_rod_base_overlap_mm3": moved.common(base).Volume,
        "contact_rod_to_panel_solid_mm": moved.distToShape(bucket)[0],
        "separated_axis_endpoint_to_rod_boundary_mm": min(
            face.distToShape(rod_cap)[0] for face in rod.Faces
        ),
        "contact_normal_alignment": outward.dot(lug.normalAt(u, v)),
        "axial_witness_on_rod_boundary": min(
            face.distToShape(moved_cap)[0] for face in moved.Faces
        ) <= TOL_MM,
        "base_witness_inside_material": bool(base.isInside(inward_witness, TOL_MM, False)),
        "outward_side_in_vacuum": not base.isInside(
            location + WITNESS_DEPTH_MM * outward, TOL_MM, False
        ),
    }
    assert u0 < u < u1 and v0 < v < v1
    assert checks["separated_axis_to_base_mm"] > 0 and checks["separated_rod_to_base_mm"] > 0
    assert all(checks[key] <= TOL_MM for key in (
        "contact_axis_to_base_mm", "contact_rod_to_base_mm", "contact_trimmed_lug_to_end_mm",
        "contact_axis_inside_base_length_mm", "contact_rod_base_overlap_mm3",
        "separated_axis_endpoint_to_rod_boundary_mm",
    )), checks
    assert checks["contact_rod_to_panel_solid_mm"] > 0, checks
    assert checks["contact_normal_alignment"] >= 1 - TOL_MM, checks
    assert all(checks[key] for key in (
        "axial_witness_on_rod_boundary", "base_witness_inside_material", "outward_side_in_vacuum"
    )), checks

    # Planar rod cap tangent to the cylindrical lug along a line. Check three
    # points on this line in the shared interior of the two trimmed faces.
    tangency_direction = cylinder.Axis
    contact_witnesses = [
        location + offset * tangency_direction for offset in (-5.0, 0.0, 5.0)
    ]
    physical_gaps = [
        [lug.distToShape(Part.Vertex(p))[0], moved.distToShape(Part.Vertex(p))[0]]
        for p in contact_witnesses
    ]
    assert all(max(gaps) <= TOL_MM for gaps in physical_gaps), physical_gaps

    horizontal = tip - location - (tip - location).dot(outward) * outward
    horizontal = horizontal / horizontal.Length
    normal = horizontal.cross(outward)
    cut = Part.Plane(location, normal).toShape(-300, 300, -300, 300)

    def cross_section(solid):
        return [
            [[(p - location).dot(horizontal), (p - location).dot(outward)]
             for p in edge.discretize(Number=31)]
            for edge in solid.section(cut).Edges
        ]

    return {
        "source_sha256": digest,
        "source_file": source.name,
        "freecad_version": app.Version()[:3],
        "rod_link": "BoomCylinderInner",
        "rod_cylinder_face": shaft_face_id,
        "base_link": "Base",
        "lug_face": LUG_FACE,
        "lug_radius_mm": cylinder.Radius,
        "contact_type": "rod terminal cap tangent to rounded base lug, axis endpoint on the lug",
        "rod_tip_separated_mm": coordinates(tip),
        "rod_tip_contact_mm": coordinates(location),
        "rod_translation_mm": coordinates(displacement),
        "rod_translation_length_mm": displacement.Length,
        "rod_axis_outward": coordinates(outward),
        "lug_tangent": coordinates(tangency_direction),
        "base_contact_witness_mm": coordinates(inward_witness),
        "base_contact_witness_depth_mm": WITNESS_DEPTH_MM,
        "tangency_witnesses_mm": [coordinates(p) for p in contact_witnesses],
        "tangency_witness_gaps_mm": physical_gaps,
        "plot_section": {
            "horizontal": coordinates(horizontal),
            "vertical": coordinates(outward),
            "slice_normal": coordinates(normal),
            "base": cross_section(base),
            "rod_separated": cross_section(rod),
            "rod_contact": cross_section(moved),
        },
        "kernel_tolerance_mm": TOL_MM,
        **checks,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--module", type=Path, default=DEFAULT_MODULE)
    parser.add_argument("--metadata", type=Path, default=Path("submission_results/cad/source.json"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    geometry = measure(args.source, metadata, args.module)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "contact_geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")
    print(json.dumps({key: value for key, value in geometry.items() if key != "plot_section"}, indent=2))


if __name__ == "__main__":
    main()
