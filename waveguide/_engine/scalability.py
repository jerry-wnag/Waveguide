"""Wall time and process peak RSS for frozen Waveguide v1.0, using child isolation."""
import argparse
import json
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from waveguide._engine.evaluate import score, write_csv
from waveguide._engine.native import compile_kernel
from waveguide._engine.solid import compile_geometry
from waveguide._engine.verify import fit


SIZES=(2_000,10_000,50_000,100_000)


def replica(n,seed):
    cloud,truth,dim=resolution(2_000,seed)
    rng=np.random.default_rng(seed)
    m=len(cloud)
    remainder=n
    chunks,labels,types=[],[],[]
    a=0
    width=4.*np.linalg.norm(np.ptp(cloud,axis=0))
    while remainder:
        take=min(m,remainder)
        picked=rng.choice(m,take,replace=False)
        rotation=Rotation.random(random_state=rng).as_matrix()
        center=np.array([a%8,(a//8)%8,a//64])*width
        chunks.append(cloud[picked]@rotation.T+center)
        labels.append(truth[picked]+a*(truth.max()+1))
        types.append(dim[picked])
        remainder-=take
        a+=1
    return np.concatenate(chunks),np.concatenate(labels),np.concatenate(types)


def resolution(n,seed):
    rng=np.random.default_rng(seed)
    n1=int(.055*n)
    n2=int(.31*n)
    n3=n-n1-n2
    t=np.linspace(-25.,25.,n1)
    line=np.c_[t,.30*np.sin(t/5.),.18*np.cos(t/4.)]
    p=np.ceil(np.sqrt(n2)).astype(int)
    xy=np.stack(np.meshgrid(np.linspace(-27.,27.,p),np.linspace(-27.,27.,p)),axis=-1
                ).reshape(-1,2)[rng.choice(p*p,n2,replace=False)]
    sheet=np.c_[xy,4.+.004*xy[:,0]**2+.003*xy[:,1]**2]
    q=int(np.ceil((n3/.49)**(1./3.)))+1
    u=np.linspace(-12.,12.,q)
    cube=np.stack(np.meshgrid(u,u,u),axis=-1).reshape(-1,3)
    cube=cube[np.linalg.norm(cube,axis=1)<12.]
    body=cube[rng.choice(len(cube),n3,replace=False)]+[55.,0.,0.]
    x=np.concatenate((line,sheet,body))
    x=x@Rotation.random(random_state=rng).as_matrix().T
    y=np.repeat(np.arange(3),[n1,n2,n3])
    return x,y,y+1


def worker(mode,n,repeat,out):
    seed=90177+repeat*110+4
    if mode=="replicas":
        x,y,d=replica(n,seed)
    else:
        x,y,d=resolution(n,seed)
    pre=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    _,_,result,seconds,cpu=fit("v1",x,seed,out)
    # Linux ru_maxrss is a process maximum in KiB, including imports and coordinates.
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metrics=score(result.labels,result.dimensions,y,d)
    return {"mode":mode,"n":n,"repeat":repeat,"seed":seed,"seconds":seconds,"cpu_seconds":cpu,
            "peak_mib":peak/1024,"pre_fit_peak_mib":pre/1024,"ari":metrics["ari"],
            "macro_f1":metrics["macro_f1"],"clusters":metrics["clusters"],
            "truth_clusters":metrics["truth_clusters"],"seeds":result.stats["seeds"],
            "rays":result.stats["rays"],"channels":result.stats["channels"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("v1_results/scale"))
    p.add_argument("--modes",nargs="+",choices=("replicas","density"),
                   default=("replicas","density"))
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--worker",nargs=3)
    args=p.parse_args()
    out=args.out.resolve()
    if args.worker:
        mode,n,rep=args.worker
        print(json.dumps(worker(mode,int(n),int(rep),out)),flush=True)
        return
    out.mkdir(exist_ok=True,parents=True)
    compile_kernel(out/"trace.so")
    compile_geometry(out/"geometry.so")
    rows=[]
    for mode in args.modes:
        for n in args.sizes:
            for i in range(args.repeats):
                call=[sys.executable,"-m","waveguide._engine.scalability",
                      "--out",str(out),"--worker",mode,str(n),str(i)]
                completed=subprocess.run(call,capture_output=True,text=True)
                if completed.returncode:
                    raise RuntimeError(f"{mode}, N={n}, repetition {i}: {completed.stderr}")
                row=json.loads(completed.stdout)
                rows.append(row)
                write_csv(out/"timing.csv",rows)
                print(row,flush=True)


if __name__=="__main__":
    main()
