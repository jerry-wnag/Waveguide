"""Check the radial separation diagnostic against the frozen 50D generator."""
import csv
import importlib
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sample=importlib.import_module("examples.02_hd_50d_attractors").sample
writer=csv.writer(sys.stdout,lineterminator="\n")
writer.writerow(["seed","max_foreground_noise","solid_max_norm","torus_min_norm","radial_gap"])
for seed in (60217,60223,60251):
    raw,_,dim,_,_=sample(seed,50,.30,0.)
    x,_,d,_,_=sample(seed,50,.30,.30)
    assert np.array_equal(dim,d)
    delta=np.linalg.norm((x-raw)[d>0],axis=1).max()
    r=np.linalg.norm(x,axis=1)
    a,b=r[d==3].max(),r[d==2].min()
    assert b>a and .75>2*delta
    writer.writerow([seed,*[round(float(t),6) for t in (delta,a,b,b-a)]])
