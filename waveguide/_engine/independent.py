"""Fresh geometry checks for chart growth and denser cap readout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from waveguide._engine.cap import intrinsic_certificate, match_planes, planes
from waveguide._engine.evaluate import score, write_csv
from waveguide._engine.pressure import fixture, RELAY_STAGE
from waveguide._engine.surface import SurfaceStage, SurfaceWaveguide
from waveguide._engine.waveguide_v02 import SphericalWaveguide, directions, unit


def fresh_cap(task):
    geometry,sampling,i,origin_seed = task
    seed=origin_seed+100*("uniform","uneven","jitter").index(sampling)+i
    points=fixture(geometry,sampling,np.random.default_rng(seed))
    rotation=Rotation.random(random_state=np.random.default_rng(seed+500)).as_matrix()
    model=SphericalWaveguide(points@rotation.T,RELAY_STAGE)
    origin=int(np.linalg.norm(model.points,axis=1).argmin())
    raw=model.probe(origin,directions(72))
    bank=model.probe(origin,directions(192))
    previous=any(b.dimension==3 for b in model.decode(raw))
    candidates=[b for b in model.decode(bank) if b.dimension==3]
    chord_hits, all_hits, real = [], [], []
    for band in candidates:
        ids=band.rays
        count=bank.count[ids]
        chord=[]
        for fraction in (.33,.67,1.):
            t=np.maximum(2,np.rint(count*fraction).astype(int))
            chord.extend(bank.anchor[ids,t])
        xyz=model.points[np.unique(chord)]-model.points[origin]
        chord_hits.append(intrinsic_certificate(unit(xyz[np.linalg.norm(xyz,axis=1)>0.]),16.))
        traced=bank.anchor[ids,2:]
        xyz=model.points[np.unique(traced[traced>=0])]-model.points[origin]
        active=np.linalg.norm(xyz,axis=1)>=2*model.spacing[origin]
        v=unit(xyz[active])
        all_hits.append(intrinsic_certificate(v,16.))
        real.append(v)
    normals = []
    if candidates and not any(all_hits):
        for v in real:
            keep=[]
            for i0,point in enumerate(v):
                if not keep or np.max(v[keep]@point)<np.cos(np.deg2rad(3.)):
                    keep.append(i0)
            normals.extend(planes(v[keep],np.ones(len(keep))))
    return {"geometry":geometry,"sampling":sampling,"trial":i,"seed":seed,"spectrum72":previous,
            "spectrum192":bool(candidates),"multichord_pass":any(chord_hits),
            "all_chords_pass":any(all_hits),"split_planes":len(normals),
            "aligned_plane_normals":match_planes(normals,rotation) if geometry=="sheets" else None}


def bend_cloud(spec):
    radius,ratio,seed=spec
    rng=np.random.default_rng(seed)
    r=np.linspace(0.,1.,25)
    u=2*(np.expm1(np.log(ratio)*r)/(ratio-1))-1
    u,v=[x.ravel() for x in np.meshgrid(u,np.linspace(-12.,12.,23),indexing="ij")]
    u+=rng.uniform(-.002,.002,len(u))
    sheet=np.c_[radius*np.sin(u),v,radius*(1-np.cos(u))]
    t=np.linspace(-24.,24.,78)
    curve=np.c_[.007*t*t+.22*np.sin(t/5),.65*np.sin(t/4.4),t]
    q=np.arange(-7.,8.)*1.09
    body=np.column_stack([x.ravel() for x in np.meshgrid(q,q,q,indexing="ij")])
    body=body[np.linalg.norm(body,axis=1)<=7.25]+[42.,4.,2.]
    x=np.vstack((curve,sheet,body))
    truth=np.repeat(np.arange(3),[len(curve),len(sheet),len(body)])
    order=rng.permutation(len(x))
    x=x[order]@Rotation.random(random_state=rng).as_matrix().T
    truth=truth[order]
    return x,truth


def fresh_bend(spec):
    radius,ratio,seed=spec
    x,truth=bend_cloud(spec)
    model=SurfaceWaveguide(x,stage=SurfaceStage(False,False))
    ref=model.fit(random_state=seed+2718)
    growth=model.refine(ref,SurfaceStage(True,True,True))
    rows=[]
    for label,fit in (("v015",ref),("chart_growth",growth)):
        changed=(fit.dimensions!=ref.dimensions)&(fit.dimensions==2)
        rows.append({"radius":radius,"density_ratio":ratio,"seed":seed,"method":label,
                     "true_sheet_promoted":int(np.sum(changed&(truth==1))),
                     "true_line_promoted":int(np.sum(changed&(truth==0))),
                     **score(fit.labels,fit.dimensions,truth,truth+1)})
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotations",type=int,default=24)
    parser.add_argument("--out",type=Path,default=Path("results/independent"))
    parser.add_argument("--cap-only",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for output,seed_base in (("cap_archived.csv",15000),("cap.csv",51031)):
            jobs=[(g,s,i,seed_base) for g in ("sheets","cube_corner")
                  for s in ("uniform","uneven","jitter") for i in range(args.rotations)]
            write_csv(args.out/output,list(pool.map(fresh_cap,jobs)))
        if args.cap_only:
            return
        spec=[(radius,ratio,58100+i) for i,(radius,ratio) in enumerate(
            (r,d) for r in (5.7,6.6,7.6) for d in (3,6))]
        rows=[r for group in pool.map(fresh_bend,spec) for r in group]
        write_csv(args.out/"curves.csv",rows)


if __name__=="__main__":
    main()
