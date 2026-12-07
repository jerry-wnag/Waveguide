"""Matched measurements and exact output checks for spatial pruning and relay reuse."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from waveguide._engine.evaluate import write_csv
from waveguide._engine.native import compile_kernel
from waveguide._engine.scalability import replica, resolution
from waveguide._engine.solid import compile_geometry, volume_aabb_pairs
from waveguide._engine.verify import fit


ARRAYS=("labels","dimensions","covered","certified")


def digest(model,result):
    output={}
    for name in ARRAYS:
        a=getattr(result,name)
        output[name]=hashlib.sha256(a.tobytes()).hexdigest()
    timeline=json.dumps([r.__dict__ for r in model.relay_proposals],sort_keys=True)
    output["relay_edges"]=hashlib.sha256(timeline.encode()).hexdigest()
    return output


def run(n,repeat,method,shape,out):
    seed=90181+110*repeat
    x,y,_=(replica if shape=="replicas" else resolution)(n,seed)
    start=perf_counter()
    model,raw,r,t,cpu=fit(method,x,seed,out)
    total=perf_counter()-start
    s=r.stats
    return {"family":shape,"n":n,"repeat":repeat,"seed":seed,"method":method,
            "seconds":t,"cpu_seconds":cpu,"pipeline_seconds":total,
            "peak_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
            "channels":s["channels"],"volume_channels":s["volume_channels"],
            "total_pairs":s["volume_pairs_possible"],"candidate_pairs":s["volume_pairs_candidates"],
            "pair_seconds":s["volume_pair_seconds"],"relay_edges":s["relay_edges"],
            "clusters":len(np.unique(r.labels)),"true_clusters":len(np.unique(y)),
            "hash":json.dumps(digest(model,r),sort_keys=True)}


def pruning_check():
    """Include true touching pairs at the original contact inequality."""
    checks=0
    for seed in range(24):
        rng=np.random.default_rng(5131+seed)
        xyz=rng.uniform(-20,20,size=(96,3))
        # Guarantee positive cases with multi-point contacts and exact overlap.
        xyz[12:24]=xyz[:12]+.45*unit_rows(rng.normal(size=(12,3)))
        h=rng.uniform(.41,2.5,size=len(xyz))
        h[:24]=.45/1.10
        trusted={i:np.arange(i*12,(i+1)*12) for i in range(8)}
        trusted[8]=np.r_[0:7,55:60]
        got=set(volume_aabb_pairs(xyz,h,trusted))
        for i,array in trusted.items():
            for j,other in trusted.items():
                if j<=i:
                    continue
                a,b=np.meshgrid(array,other,indexing="ij")
                distance=np.linalg.norm(xyz[a]-xyz[b],axis=2)
                possible=(distance<=1.10*np.minimum(h[a],h[b])).any()
                assert (not possible) or (i,j) in got
                checks+=int(possible)
    return {"positive_pairs_verified":checks,"random_seeds":24}


def unit_rows(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def main(argv=None):
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("submission_results/index"))
    p.add_argument("--sizes",nargs="+",type=int,default=(50000,100000))
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--methods",nargs="+",default=("v1","v1_aabb","v1_indexed"))
    p.add_argument("--family",choices=("replicas","density"),default="replicas")
    p.add_argument("--worker",nargs=4)
    a=p.parse_args(argv)
    out=a.out.resolve()
    if a.worker:
        n,repeat,method,family=a.worker
        print(json.dumps(run(int(n),int(repeat),method,family,out)),flush=True)
        return
    out.mkdir(exist_ok=True,parents=True)
    compile_kernel(out/"trace.so")
    compile_geometry(out/"geometry.so")
    (out/"pruning_check.json").write_text(json.dumps(pruning_check(),indent=2)+"\n")
    rows=[]
    for repeat in range(a.repeats):
        for n in a.sizes:
            orders=a.methods if repeat%2==0 else a.methods[::-1]
            matched=[]
            for method in orders:
                call=[sys.executable,"-m","waveguide._engine.benchmark_index",
                      "--out",str(out),"--worker",str(n),str(repeat),method,a.family]
                process=subprocess.run(call,capture_output=True,text=True,check=True)
                row=json.loads(process.stdout)
                matched.append(row)
                rows.append(row)
                print({k:v for k,v in row.items() if k!="hash"},flush=True)
                write_csv(out/"paired.csv",rows)
            assert len({r["hash"] for r in matched})==1,(n,repeat)


if __name__=="__main__":
    main()
