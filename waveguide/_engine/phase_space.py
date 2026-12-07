"""Separation and attachment-thickness sweep, with pairwise error decomposition."""
import argparse
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.metrics import adjusted_rand_score
from waveguide._engine.evaluate import write_csv
from waveguide._engine.native import compile_kernel
from waveguide._engine.solid import compile_geometry
from waveguide._engine.verify import fit


METHODS=("frame","frame_boot","wide_envelope","wide_boot")


def scene(thickness,separation,seed):
    rng=np.random.default_rng(seed)
    rg=np.arange(-9,10,dtype=float)
    u,v=np.meshgrid(rg,rg)
    u,v=u.ravel(),v.ravel()
    a=np.c_[u,v,.012*u**2+.010*v**2]
    b=np.c_[u+.21,v+.16,.012*u**2+.010*v**2+separation]
    latent=np.concatenate((a,b))
    h=float(np.median(cKDTree(a).query(a,k=3)[0][:,2]))
    sigma=thickness*h
    latent[:,2]+=rng.uniform(-sigma,sigma,len(latent))
    actual=float(np.min(cKDTree(latent[:len(a)]).query(latent[len(a):])[0]))
    y=np.repeat([0,1],len(a))
    rotated=latent@Rotation.random(random_state=rng).as_matrix().T
    return rotated,y,h,actual,separation-2*sigma


def pair_error(labels,y):
    tab=np.zeros((labels.max()+1,2),dtype=np.int64)
    np.add.at(tab,(labels,y),1)
    pop=tab.sum(axis=0)
    cross=np.sum(tab[:,0]*tab[:,1])/np.prod(pop)
    lost=1.-np.sum(tab*(tab-1))/np.sum(pop*(pop-1))
    return float(cross),float(lost)


def task(args):
    sigma,separation,seed,out=args
    x,y,h,measured,clearance=scene(sigma,separation,seed)
    rows=[]
    for method in METHODS:
        model,_,result,t,_=fit(method,x,seed,out)
        ari=adjusted_rand_score(y,result.labels)
        merge,split=pair_error(result.labels,y)
        data=[c.width for c in model.audit_channels if c.dimension==2]
        width=float(np.median(data)) if data else None
        ratio=width/clearance if width is not None and clearance>0 else None
        rows.append({"sigma_over_h":sigma,"separation_over_unit":separation,"seed":seed,
                     "method":method,"h":h,"discrete_minimum_gap":measured,
                     "vertical_band_clearance":clearance,"observed_width":width,
                     "width_over_positive_band_clearance":ratio,
                     "ari":ari,"cross_object_pair_rate":merge,"within_object_split_rate":split,
                     "clusters":len(np.unique(result.labels)),"seconds":t})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("v1_results/phase"))
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    compile_kernel(out/"trace.so")
    compile_geometry(out/"geometry.so")
    tasks=[(s,d,seed,out) for s,d,seed in product((0.,1.5,3.),(2.,4.,7.,12.),
                                                  (76137,76138,76139))]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for this in pool.map(task,tasks):
            rows.extend(this)
            print([(r["sigma_over_h"],r["separation_over_unit"],r["method"],
                    round(r["ari"],4),round(r["cross_object_pair_rate"],4)) for r in this],
                  flush=True)
    write_csv(out/"metrics.csv",rows)


if __name__=="__main__":
    main()
