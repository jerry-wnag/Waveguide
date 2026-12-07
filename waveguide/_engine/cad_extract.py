"""Extract reference coordinates from the actual FreeCAD assembly B-Rep."""
import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys


DEFAULT_SOURCE=Path("/usr/share/freecad/examples/examples/AssemblyExample.FCStd")
DEFAULT_MODULE=Path("/usr/lib/freecad-python3/lib")


def samples(low,high,spacing):
    return [low+(i+.5)*spacing for i in range(int(math.floor((high-low)/spacing)))]


def coordinates(vector):
    return [vector.x,vector.y,vector.z]


def dominant_face(shape,kind):
    return max(((i+1,f) for i,f in enumerate(shape.Faces)
                if type(f.Surface).__name__==kind),key=lambda record:record[1].Area)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=DEFAULT_SOURCE)
    p.add_argument("--module",type=Path,default=DEFAULT_MODULE)
    p.add_argument("--out",type=Path,default=Path("submission_results/cad"))
    a=p.parse_args()
    sys.path.insert(0,str(a.module))
    import FreeCAD as app
    doc=app.openDocument(str(a.source))
    a.out.mkdir(parents=True,exist_ok=True)

    rod=doc.getObject("BoomCylinderInner").Shape
    face_id,face=dominant_face(rod,"Cylinder")
    surface=face.Surface
    u0,u1,v0,v1=face.ParameterRange
    shaft=[]
    for v in samples(v0,v1,1.6):
        sample=face.valueAt(.5*(u0+u1),v)
        shaft.append(surface.Center+surface.Axis*(sample-surface.Center).dot(surface.Axis))

    bucket=doc.getObject("Bucket").Shape
    plate_id,plate=dominant_face(bucket,"Plane")
    p0,p1,q0,q1=plate.ParameterRange
    sheet=[]
    for u,v in product(samples(p0,p1,2.1),samples(q0,q1,2.1)):
        x=plate.valueAt(u,v)
        if plate.isInside(x,1.e-6,True):
            sheet.append(x)

    base=doc.getObject("Base").Shape.Solids[0]
    box=base.BoundBox
    material=[]
    for i,j,k in product(samples(box.XMin,box.XMax,4.),samples(box.YMin,box.YMax,4.),
                         samples(box.ZMin,box.ZMax,4.)):
        x=app.Vector(i,j,k)
        if base.isInside(x,1.e-6,False):
            material.append(x)

    parts=[({"id":0,"dimension":1,"source_link":"BoomCylinderInner","role":"cylinder axis",
             "face":face_id,"nominal_pitch_mm":1.6,"cylinder_radius_mm":surface.Radius},shaft),
           ({"id":1,"dimension":2,"source_link":"Bucket","role":"trimmed panel surface",
             "face":plate_id,"nominal_pitch_mm":2.1,"face_area_mm2":plate.Area},sheet),
           ({"id":2,"dimension":3,"source_link":"Base","role":"solid interior material",
             "nominal_pitch_mm":4.,"solid_volume_mm3":base.Volume},material)]
    with (a.out/"cad_coordinates.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["x_mm","y_mm","z_mm","part","dimension"])
        for meta,xyz in parts:
            if not xyz:
                raise RuntimeError(f"Empty geometry for {meta['source_link']}")
            meta["points"]=len(xyz)
            writer.writerows([*coordinates(x),meta["id"],meta["dimension"]] for x in xyz)
    metadata={"source":"FreeCAD AssemblyExample.FCStd",
              "source_url":"https://github.com/FreeCAD/FreeCAD/blob/main/data/examples/AssemblyExample.FCStd",
              "source_sha256":hashlib.sha256(a.source.read_bytes()).hexdigest(),
              "assembly_placement":"Original global link placement of the three selected entities",
              "freecad_version":app.Version()[:3],"parts":[m for m,_ in parts]}
    (a.out/"source.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata),flush=True)


if __name__=="__main__":
    main()
