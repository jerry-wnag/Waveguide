"""Evaluate unchanged Waveguide on three measurement roles from an external CAD example."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.metrics import confusion_matrix

from waveguide._engine.evaluate import score, write_csv
from waveguide._engine.external import classify
from waveguide._engine.hard_baselines import tensor_field,tensor_labels,Smce,smce_dimension
from waveguide._engine.native import compile_kernel
from waveguide._engine.solid import compile_geometry
from waveguide._engine.verify import fit


PALETTE=np.array(["#81909a","#cc593c","#007d87","#6e55a3"])


def geometry_summary(x,y):
    selection=[x[y==i] for i in np.unique(y)]
    pitches=[float(np.median(cKDTree(q).query(q,k=2)[0][:,1])) for q in selection]
    gaps=[]
    for i,j in combinations(range(len(selection)),2):
        distance=cKDTree(selection[i]).query(selection[j])[0].min()
        gaps.append({"pair":[i,j],"minimum_witness_distance_mm":float(distance),
                     "gap_over_larger_pitch":float(distance/max(pitches[i],pitches[j]))})
    return {"measured_median_first_neighbor_mm":pitches,"sample_gaps":gaps}


def rotated(x,y,d,index):
    rng=np.random.default_rng(59111+index)
    points=x.copy()
    # Steps are predeclared in the extractor. Noise is bounded by 8% of each step.
    if index>=3:
        magnitude=.08*np.asarray([1.6,2.1,4.])[y]*rng.uniform(0,1,len(points))
        axis=rng.normal(size=points.shape)
        points+=axis/np.linalg.norm(axis,axis=1,keepdims=True)*magnitude[:,None]
    matrix=np.eye(3) if index==0 else Rotation.random(random_state=rng).as_matrix()
    order=rng.permutation(len(points))
    return points[order]@matrix.T,y[order],d[order],x[order]


def draw(out,canonical,reference,dimension):
    title=("Piston-rod axis","Bucket panel","Solid base")
    fig,axes=plt.subplots(2,3,figsize=(12.4,7.4),layout="constrained",subplot_kw={"projection":"3d"})
    for j,name in enumerate(title):
        select=reference==j+1
        x=canonical[select]
        sizes=np.maximum(np.ptp(x,axis=0),12.)
        for i,values in enumerate((reference,dimension)):
            ax=axes[i,j]
            ax.scatter(*x.T,c=PALETTE[values[select]],s=8 if j==0 else 4,
                       linewidths=0,alpha=.76,depthshade=False)
            ax.view_init(23,-56)
            ax.set_box_aspect(sizes,zoom=1.25)
            ax.set_axis_off()
            mode="CAD reference" if i==0 else "Waveguide readout"
            same=int(np.count_nonzero(values[select]==j+1))
            ax.set_title(f"{mode} · {name}\n{same:,} / {len(x):,} points in reference dimension",
                         loc="left",fontsize=10.2)
    fig.suptitle("FreeCAD assembly example · three sampled measurement roles",x=.06,ha="left",
                 fontsize=17)
    fig.legend(handles=[Line2D([0],[0],marker="o",linestyle="",color=c,label=n,markersize=7)
                        for c,n in zip(PALETTE,("Unresolved","1D","2D","3D"))],
               loc="outside lower center",ncols=4,frameon=False)
    for suffix in ("pdf","png"):
        fig.savefig(out/f"Waveguide_CAD_transfer.{suffix}",dpi=190)
    plt.close(fig)


def baseline(method,points,config):
    if method=="SMCE":
        k,lam=config[method]
        model=Smce(points,k)
        coeff,_,_=model.coefficients(lam)
        labels=model.embedding(coeff).cluster()
        return labels,smce_dimension(coeff,labels)
    if method=="TensorVoting":
        k,scale,balance,penalty=config[method]
        return tensor_labels(*tensor_field(points,k,scale),balance,penalty,"eigengap")
    kind="HDBSCAN" if method=="HDBSCAN" else ("TWO-NN_graph" if method=="TWO-NN auto"
                                            else "PCA_spectral")
    labels,dim,_=classify(kind,points,config[method])
    return labels,dim


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("submission_results/cad"))
    p.add_argument("--config",type=Path,default=Path("v1_results/external/config.json"))
    p.add_argument("--trials",type=int,default=6)
    a=p.parse_args()
    out=a.out.resolve()
    matrix=np.loadtxt(out/"cad_coordinates.csv",delimiter=",",skiprows=1)
    x,y,d=matrix[:,:3],matrix[:,3].astype(int),matrix[:,4].astype(int)
    design=geometry_summary(x,y)
    (out/"sample_geometry.json").write_text(json.dumps(design,indent=2)+"\n")
    print(design,flush=True)
    config=json.loads(a.config.read_text())
    compile_kernel(out/"trace.so")
    compile_geometry(out/"geometry.so")
    rows=[]
    for i in range(a.trials):
        points,truth,dim,canonical=rotated(x,y,d,i)
        _,_,res,sec,_=fit("v1_indexed",points,59111+i,out)
        methods=[("Waveguide",res.labels,res.dimensions,sec)]
        for method in ("HDBSCAN","PCA auto","TWO-NN auto","TensorVoting","SMCE"):
            started=perf_counter()
            labels,types=baseline(method,points,config)
            methods.append((method,labels,types,perf_counter()-started))
        for method,labels,types,elapsed in methods:
            assert len(labels)==len(points) and np.all(labels>=0)
            counts=None if types is None else confusion_matrix(dim,types,labels=[0,1,2,3]).tolist()
            rows.append({"trial":i,"setting":"CAD grid" if i<3 else "CAD grid with bounded noise",
                         "method":method,"seconds":elapsed,"dimension_confusion":json.dumps(counts),
                         **score(labels,types,truth,dim)})
        np.savez_compressed(out/f"trial_{i}.npz",points=points,truth=truth,truth_dim=dim,
                            labels=res.labels,dimensions=res.dimensions,canonical=canonical)
        print(i,[(r["method"],round(r["ari"],4),r["clusters"]) for r in rows[-len(methods):]],
              flush=True)
        write_csv(out/"metrics.csv",rows)
        if i==0:
            draw(out,canonical,dim,res.dimensions)


if __name__=="__main__":
    main()
