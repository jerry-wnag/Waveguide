"""Paired all-label Waveguide checks on archived inputs and local witnesses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.metrics import f1_score

from waveguide._engine.baseline.waveguide import ProbeConfig
from waveguide._engine.chords import ChordProbe, chord_decode
from waveguide._engine.evaluate import archive_specs, score, write_csv
from waveguide._engine.frames import DarbouxCore, FrameSurface, FullSurface, VerifiedFrameSurface
from waveguide._engine.hybrid import ChordSurface, surface_channels
from waveguide._engine.independent import bend_cloud
from waveguide._engine.native import FastSurfaceWaveguide, Kernel, compile_kernel
from waveguide._engine.pressure import fixture
from waveguide._engine.release import WaveguideV1
from waveguide._engine.solid import GeometryKernel, SolidCore, SolidSurfaceWaveguide, compile_geometry
from waveguide._engine.surface import SurfaceStage
from waveguide._engine.thick import scene
from waveguide._engine.waveguide_v02 import directions


class FrameSolidSurface(FrameSurface, SolidCore):
    """Separate the probe transport from the seam and promotion rules."""


METHODS={
    "chart": (FastSurfaceWaveguide, {}),
    "shell": (SolidSurfaceWaveguide, {"volume_contacts":False}),
    "volume": (SolidSurfaceWaveguide, {}),
    "witness": (VerifiedFrameSurface, {"frames":False}),
    "frame": (FrameSurface, {}),
    "frame_volume": (FrameSolidSurface, {}),
    "relative": (FullSurface, {}),
    "relative_protected": (FullSurface, {"protected_volume":True}),
    "combined_chord": (ChordSurface, {}),
    "inball_chord": (ChordSurface, {"test_inball":True}),
    "soft_shell": (WaveguideV1, {"soft_shell":True}),
    "soft_no_rank": (WaveguideV1, {"soft_shell":True,"rank_guard":False}),
    "soft_open": (WaveguideV1, {"soft_shell":True,"rank_guard":False,
                                "exterior_witness":False}),
    "fragments": (WaveguideV1, {"intersection_fragments":True}),
    "v1": (WaveguideV1, {}),
    "v1_aabb": (WaveguideV1, {"volume_aabb":True}),
    "v1_indexed": (WaveguideV1, {"volume_aabb":True,"reuse_relay_geometry":True}),
    "relative_python": (FullSurface, {"compiled_frames":False}),
    "prior": (FastSurfaceWaveguide, {"refinement":SurfaceStage(False,False)}),
    "frame_boot": (FrameSurface, {"bootstrap":True}),
    "wide_boot": (FrameSurface, {"bootstrap":True,"wide_footprint":True}),
    "wide_envelope": (FrameSurface, {"bootstrap":True,"wide_footprint":True,
                                     "wide_profile_horizon":False}),
}
ARCHIVED=("chart","shell","volume","frame_volume","relative","witness")
CURVES=("chart","volume","frame_volume","relative")
THICK=("prior","frame","frame_boot","wide_boot")


def fit(method,x,seed,directory,config=ProbeConfig(),inball_min_ratio=1.18,
        inball_fallback_ratio=None):
    estimator,options=METHODS[method]
    options=options.copy()
    if not np.isfinite(inball_min_ratio) or inball_min_ratio<=0:
        raise ValueError("inball_min_ratio must be finite and positive")
    if issubclass(estimator,ChordSurface):
        options["inball_min_ratio"]=float(inball_min_ratio)
    if inball_fallback_ratio is not None:
        if (not np.isfinite(inball_fallback_ratio) or inball_fallback_ratio<=0
                or inball_fallback_ratio>=inball_min_ratio):
            raise ValueError("inball_fallback_ratio must be positive and below inball_min_ratio")
        if issubclass(estimator,WaveguideV1):
            options["inball_fallback_ratio"]=float(inball_fallback_ratio)
    stage=options.pop("refinement",SurfaceStage())
    compiled=options.pop("compiled_frames",True)
    options["kernel"]=Kernel(directory/"trace.so")
    geometry=None
    if issubclass(estimator,SolidCore):
        geometry=options["geometry_kernel"]=GeometryKernel(directory/"geometry.so")
    if issubclass(estimator,DarbouxCore) and compiled and options.get("frames",True):
        options["frame_kernel"]=geometry or GeometryKernel(directory/"geometry.so")
    before,cpu=perf_counter(),process_time()
    model=estimator(x,config=config,stage=SurfaceStage(False,False),**options)
    raw=model.fit(random_state=seed+2718)
    result=model.refine(raw,stage)
    elapsed,process=perf_counter()-before,process_time()-cpu
    assert len(result.labels)==len(x) and np.all(result.labels>=0)
    return model,raw,result,elapsed,process


def details(model,raw,result,y,d,seconds,cpu):
    low_to_face=(raw.dimensions!=2)&(result.dimensions==2)
    summary=score(result.labels,result.dimensions,y,d)
    sheet=y==1
    summary["sheet_main_count"]=int(round(summary["sheet_lcr"]*sheet.sum())) if sheet.any() else None
    summary["sheet_true_count"]=int(sheet.sum())
    summary["sheet_raw_correct_dim"]=int(np.count_nonzero(sheet&(raw.dimensions==2)))
    return {**summary,"present_macro_f1":f1_score(d,result.dimensions,labels=np.unique(d),
                                               average="macro",zero_division=0),
            "seconds":seconds,"cpu_seconds":cpu,"covered":result.covered.mean().item(),
            "label_coverage":float(np.mean(result.labels>=0)),
            "line_to_face":int(np.count_nonzero((d==1)&low_to_face)),
            "sheet_promoted":int(np.count_nonzero((d==2)&low_to_face)),
            "line_assigned_2d":int(np.count_nonzero((d==1)&(result.dimensions==2))),
            "nonvolume_assigned_3d":int(np.count_nonzero((d!=3)&(result.dimensions==3))),
            "seeds":int(result.stats["seeds"]),"rays":int(result.stats["rays"]),
            "volume_channels":int(result.stats["volume_channels"]),
            "shell_added":int(result.stats.get("shell_added",0)),
            "volume_contact_edges":int(result.stats.get("volume_contact_edges",0)),
            "hard_shell_points":int(result.stats.get("hard_shell_points",0)),
            "shell_overrides":int(result.stats.get("shell_overrides",0)),
            "fragment_clusters":int(result.stats.get("fragment_clusters",0)),
            "fragment_points":int(result.stats.get("fragment_points",0)),
            "volume_containment_edges":int(result.stats.get("volume_containment_edges",0)),
            "surface_seams":int(result.stats["surface_seams"]),
            "chord_checks":int(result.stats.get("chord_checks",0)),
            "chord_rejected":int(result.stats.get("chord_rejected",0)),
            "chord_split_channels":int(result.stats.get("chord_split_channels",0)),
            "relay_edges":int(result.stats.get("relay_edges",0)),
            "frame_rays":getattr(model,"frame_rays",0),
            "frame_steps":getattr(model,"frame_steps",0),
            "extended_rays":getattr(model,"extended",0)}


def normalized_width(model,truth,kind,original,scale):
    q=[]
    for obj in np.unique(truth[kind==scale]):
        observations=[]
        for channel in model.audit_channels:
            if channel.dimension!=scale or channel.width<=0:
                continue
            relative=truth[original[channel.core]]==obj
            if relative.mean()>=.8:
                observations.append(channel.width)
        if observations:
            q.append((obj,float(median(observations))))
    return q


def archived(task):
    (name,phase,seed),inputs,out,methods=task
    with np.load(inputs/(name+".npz")) as f:
        x,y,d=f["points"],f["truth"],f["true_dimension"]
    info={}
    rows=[]
    for method in methods:
        model,raw,res,t,cpu=fit(method,x,seed,out)
        rows.append({"case":name,"phase":phase,"method":method,"points":len(x),
                     **details(model,raw,res,y,d,t,cpu)})
        info[f"{method}_labels"]=res.labels
        info[f"{method}_dimensions"]=res.dimensions
        info[f"{method}_raw_dimensions"]=raw.dimensions
    np.savez_compressed(out/f"{name}.npz",**info)
    return rows


def curved(task):
    spec,out,methods=task
    radius,density,seed=spec
    x,y=bend_cloud(spec)
    rows=[]
    for method in methods:
        model,raw,res,t,cpu=fit(method,x,seed,out)
        rows.append({"case":f"bend_{seed}","radius":radius,"density_ratio":density,
                     "method":method,**details(model,raw,res,y,y+1,t,cpu)})
    return rows


def thick(task):
    k,ratio,out,methods=task
    seed=35000+53*k
    x,y,d,h,observed=scene(k,ratio,seed)
    _,original=np.unique(x,axis=0,return_index=True)
    rows=[]
    for method in methods:
        model,raw,res,t,cpu=fit(method,x,seed,out)
        width={}
        for dimension in (1,2):
            estimates=normalized_width(model,y,d,original,dimension)
            values=[val/(ratio*h[obj]) for obj,val in estimates] if ratio>0 else []
            width[f"d{dimension}_width_over_sigma"]=float(median(values)) if values else None
            width[f"d{dimension}_width_objects"]=len(estimates)
            recalls=[]
            for obj in np.unique(y[d==dimension]):
                mask=y==obj
                a,counts=np.unique(res.labels[mask],return_counts=True)
                best=np.argmax(counts)
                predicted=res.labels==a[best]
                recalls.append(np.count_nonzero(predicted&mask)/np.count_nonzero(predicted|mask))
            width[f"d{dimension}_mean_iou"]=float(np.mean(recalls))
        rows.append({"case":f"k{k}_sigma{ratio:.1f}","k":k,"ratio":ratio,
                     "method":method,"points":len(x),"line_clean_pitch":h[0],
                     "sheet_clean_pitch":h[1],"line_observed_pitch":observed[0],
                     "sheet_observed_pitch":observed[1],
                     **details(model,raw,res,y,d,t,cpu),**width})
    return rows


def volumes(task):
    name,seed,out,methods=task
    rng=np.random.default_rng(seed)
    n=np.arange(-5.,6.)
    grid=np.column_stack([a.ravel() for a in np.meshgrid(n,n,n)])
    ball=grid[np.linalg.norm(grid,axis=1)<=5.]
    minimum_gap=None
    if name in ("touch","gap"):
        x=np.arange(5.13 if name=="touch" else 7.25,36.13)
        rod=np.c_[x,.24+.012*np.sin(x),.14+.012*np.cos(x)]
        uv=[a.ravel() for a in np.meshgrid(np.arange(-10.,11.),np.arange(-8.,9.))]
        sheet=np.c_[uv[0],uv[1],np.zeros(len(uv[0]))]
        sheet+=np.array([-.23,.35,-5.13 if name=="touch" else -7.25])
        parts=[rod,sheet,ball]
    elif name in ("separate","joined"):
        second=ball+([11.7,.13,.27] if name=="separate" else [8.3,.13,.27])
        parts=[ball,second]
        if name=="separate":
            minimum_gap=1.65
    else:
        raise ValueError(name)
    d=np.repeat([1,2,3] if len(parts)==3 else [3,3],[len(p) for p in parts])
    y=np.repeat(np.arange(len(parts)),[len(p) for p in parts])
    x=np.vstack(parts)
    order=rng.permutation(len(x))
    x=x[order]@Rotation.random(random_state=rng).as_matrix().T
    y,d=y[order],d[order]
    rows=[]
    for method in methods:
        model,raw,res,t,cpu=fit(method,x,seed,out,ProbeConfig(minimum_gap=minimum_gap))
        shared=len(set(res.labels[y==0])&set(res.labels[y==1]))
        expect_one= name=="joined"
        row=details(model,raw,res,np.zeros_like(y) if expect_one else y,d,t,cpu)
        rows.append({"case":name,"seed":seed,"method":method,
                     **row,"parts_share_labels":shared,
                     "one_body_recall":float(np.bincount(res.labels).max()/len(x))
                     if expect_one else None})
    return rows


def seams(task):
    kind,seed,out=task
    rng=np.random.default_rng(seed)
    a,b=[z.ravel() for z in np.meshgrid(np.arange(8.)+.45,np.arange(-8.,9.))]
    if kind=="smooth":
        pos=np.r_[-a,a]
        y=np.r_[b,b]
        r=6.
        x=np.c_[r*np.sin(pos/r),y,r*(1-np.cos(pos/r))]
    elif kind=="parallel":
        z=np.zeros(len(a))
        x=np.c_[np.r_[a,a+.12],np.r_[b,b+.05],np.r_[z,z+.70]]
    else:
        angle=np.deg2rad(67)
        x=np.c_[np.r_[-a,a*np.cos(angle)],np.r_[b,b],np.r_[a*0,a*np.sin(angle)]]
    x=x@Rotation.random(random_state=rng).as_matrix().T
    tags=np.repeat([0,1],len(a))
    rows=[]
    for check,cls in (("prior",FastSurfaceWaveguide),("relative",VerifiedFrameSurface)):
        extra={"frames":False} if check=="relative" else {}
        model=cls(x,kernel=Kernel(out/"trace.so"),**extra)
        order=np.argsort(model.inverse)
        label=tags[order]
        types=np.full(len(x),2)
        n,planar,_=model._charts()
        paired=model._compatible_edges(n,planar)
        _,links=model._seams(label,types,paired,n)
        rows.append({"kind":kind,"rotation":seed,"method":check,"merged":bool(links)})
    return rows


def intersections(task):
    sampling,seed,out,methods=task
    x=fixture("sheets",sampling,np.random.default_rng(seed))
    rotation=Rotation.random(random_state=np.random.default_rng(seed+500)).as_matrix()
    x=x@rotation.T
    k=(len(x)-1)//3
    truth=np.r_[np.repeat([0,1,2],k),0]
    decoded=ChordProbe(x)
    p=int(np.linalg.norm(decoded.points,axis=1).argmin())
    bank=decoded.probe(p,directions(64))
    rows=[]
    exclusive=(np.abs(x@rotation)>1.5).sum(axis=1)==2
    for method in methods:
        m,_,result,t,_=fit(method,x,seed,out)
        solid,normals,_=chord_decode(decoded,p,m.geo,readout=bank)
        local=surface_channels(m,p,bank,normals)
        rows.append({"case":sampling,"seed":seed,"method":method,
                     "central_3d":solid,"central_2d_modes":len(normals),
                     "central_channels":len(local),
                     "central_channel_sizes":"/".join(str(len(c.core)) for c in local),
                     "global_points_3d":int((result.dimensions==3).sum()),
                     "global_clusters":len(np.unique(result.labels)),
                     "exclusive_points":int(exclusive.sum()),
                     "global_exclusive_ari":score(result.labels[exclusive],
                                                  result.dimensions[exclusive],
                                                  truth[exclusive],
                                                  np.full(exclusive.sum(),2))["ari"],
                     "chord_checks":result.stats.get("chord_checks",0),
                     "chord_rejected":result.stats.get("chord_rejected",0),
                     "fragment_points":result.stats.get("fragment_points",0),
                     "fragment_clusters":result.stats.get("fragment_clusters",0),
                     "seconds":t})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=Path("inputs"))
    p.add_argument("--out",type=Path,default=Path("results/verify"))
    p.add_argument("--group",choices=("archive","curves","thick","volumes","seams","intersections"),
                   required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--validation-only",action="store_true")
    p.add_argument("--intersection-trials",type=int,default=1)
    p.add_argument("--intersection-seed",type=int,default=72031)
    p.add_argument("--methods",nargs="+",choices=METHODS)
    p.add_argument("--cases",nargs="+")
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    compile_kernel(out/"trace.so")
    compile_geometry(out/"geometry.so")
    if args.group=="archive":
        data=archive_specs(args.inputs)
        jobs=[(q,args.inputs,out,args.methods or ARCHIVED) for q in data if
              (not args.validation_only or q[1]=="validation") and
              (not args.cases or q[0] in args.cases)]
        run=archived
    elif args.group=="curves":
        specs=[(r,d,58100+i) for i,(r,d) in enumerate(product((5.7,6.6,7.6),(3,6)))]
        jobs=[(q,out,args.methods or CURVES) for q in specs]
        run=curved
    elif args.group=="thick":
        jobs=[(k,r,out,args.methods or THICK) for k,r in product(range(2,8),(1.5,3.))]
        run=thick
    elif args.group=="volumes":
        jobs=[(q,83003+i,out,args.methods or ("chart","volume","relative"))
              for q,i in product(("touch","gap","separate","joined"),range(4))]
        run=volumes
    elif args.group=="seams":
        jobs=[(q,83109+i,out) for q,i in product(("smooth","parallel","crease"),range(8))]
        run=seams
    else:
        jobs=[(q,args.intersection_seed+100*i+j,out,
               args.methods or ("inball_chord","soft_shell","fragments","v1"))
              for i,q in enumerate(("uniform","uneven","jitter"))
              for j in range(args.intersection_trials)]
        run=intersections
    if not jobs:
        p.error("No matching inputs")
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run,jobs):
            rows.extend(result)
            name=result[0].get("case",result[0].get("kind"))
            print(name,[tuple(row[k] for k in ("method","ari","line_to_face","seconds") if k in row)
                        for row in result],flush=True)
    write_csv(out/f"{args.group}.csv",rows)


if __name__=="__main__":
    main()
