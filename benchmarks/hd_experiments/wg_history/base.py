import os,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,'../wg')
import numpy as np,importlib,inspect,textwrap,json,multiprocessing as mp
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from waveguide import WaveguideHD
from waveguide._engine.hd import model as md,geometry as geo
from waveguide._engine.hd.merge import PrincipalAngleMerger
from waveguide._engine.hd.pipeline import center_in_normal_space
from waveguide._engine.hd.oracle import RobustDistanceOracle
sample=importlib.import_module('examples.02_hd_50d_attractors').sample
def scene(family,seed):
 if family!='cross':
  return sample(seed,50,.3,.30 if family=='hd' else .60)[:3]
 rng=np.random.default_rng(seed)
 u=np.indices((23,23)).reshape(2,-1).T-11+rng.uniform(-.18,.18,(529,2))
 a=np.c_[u,np.zeros(len(u))]
 b=np.c_[u[:,1]+.32,np.zeros(len(u)),u[:,0]+.25]
 v=np.linspace(-14,14,83);c=np.c_[.25*v,v,.8*v]
 x=np.vstack([a,b,c]);y=np.repeat([0,1,2],[529,529,83]);d=np.where(y==2,1,2)
 x=x@np.linalg.qr(rng.normal(size=(12,3)))[0].T+rng.normal(0,.12/np.sqrt(12),(len(x),12))
 ix=rng.permutation(len(x));return x[ix],y[ix],d[ix]
old=[60217,60223,60251,*range(92701,92707)]
fresh=list(range(121301,121310))
families=['hd','noisy','cross']
jobs=[(f,k) for k in old+fresh for f in families]
def prepare(f,k):
 x,y,d=scene(f,k);o=RobustDistanceOracle();mask=o.seed_mask(geo.Neighborhood(x))
 ix=geo.Neighborhood(center_in_normal_space(geo.Neighborhood(x[mask]),4))
 m=md.Waveguide(ix.points,md.Config(max_rank=4,local_neighbors=12,dimension_ratio=.10),index=ix,oracle=o)
 return m,x,y,d,mask
def infer(m,probe=True,lines=True):
 ch=m.readout(probing=probe,reciprocal_relay=True,line_continuation=lines)
 lab,dim=PrincipalAngleMerger().merge(ch,m.index)
 return lab,dim,ch
def slab(gap,k):
 rng=np.random.default_rng(k)
 box=np.indices((13,13,7)).reshape(3,-1).T.astype(float)
 sheet=np.c_[np.indices((13,13)).reshape(2,-1).T+.25,np.full(169,-gap)]
 x=np.vstack((box,sheet));y=np.repeat([1,0],[len(box),len(sheet)]);d=y+2
 x+=rng.uniform(-.075,.075,x.shape)
 x=x@np.linalg.qr(rng.normal(size=(12,3)))[0].T+rng.normal(0,.08/np.sqrt(12),(len(x),12))
 p=rng.permutation(len(x));x=x[p];y=y[p];d=d[p]
 o=RobustDistanceOracle();mask=o.seed_mask(geo.Neighborhood(x))
 ix=geo.Neighborhood(center_in_normal_space(geo.Neighborhood(x[mask]),4))
 m=md.Waveguide(ix.points,md.Config(max_rank=4,local_neighbors=12,dimension_ratio=.10),index=ix,oracle=o)
 return m,x,y,d,mask
def get(f,k):return prepare(f,k) if f in families else slab(float(f),k)
def name(f,k):return f+'_'+str(k)+'.npz'
def cases():
 return [(f,k) for k in fresh for f in families]+[(gap,k) for gap in ['1.25','1.75','2.25'] for k in range(121401,121404)]
def held():
 return [(f,k) for k in range(171101,171105) for f in families]+[(gap,k) for gap in ['1.50','2.00','2.25','2.50'] for k in range(171201,171205)]
