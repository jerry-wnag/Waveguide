import os,sys
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
sys.path.insert(0,'../wg')
import numpy as np,multiprocessing as mp
from pathlib import Path
from waveguide import WaveguideHD
from waveguide.channel_merger import PrincipalAngleMerger
from waveguide._engine.hd.baselines import hdbscan
from bridge import reconnect
from features import Neighborhood,csr_matrix,connected_components
class Capture(PrincipalAngleMerger):
 def merge(self,c,i):
  self.rank=c.dimensions.copy()
  return super().merge(c,i)
def density(x,d):
 y=np.zeros(len(x),int);start=0
 for k in np.unique(d):
  mask=d==k
  a=hdbscan(x[mask],8,8)[0] if mask.sum()>=16 else np.zeros(mask.sum(),int)
  y[mask]=a+start;start+=a.max()+1
 return y
from waveguide._engine.hd.oracle import RobustDistanceOracle
class LocalSupport(RobustDistanceOracle):
 def __init__(self,rescue=False,noise=False,allpoints=False):
  super().__init__();self.rescue=rescue;self.noise=noise;self.allpoints=allpoints
  self.calls=np.zeros(5,dtype=int)
 def seed_mask(self,index):
  mask=super().seed_mask(index)
  self.floor=.5*np.quantile(index.distance[:,0],.25)
  if self.allpoints:return np.ones_like(mask)
  if self.rescue:
   adj=np.zeros((len(mask),)*2,bool)
   adj[np.arange(len(mask))[:,None],index.neighbors[:,:8]]=True
   mutual=adj&adj.T
   shared=adj.astype(np.int32)@adj.T
   mask=mask|((mutual&(shared>=2)).sum(1)>=2)
  return mask
 def supports(self,q,e,epsilon):
  self.calls[0]+=len(q)
  a=super().supports(q,e,epsilon)
  if self.noise:
   b=super().supports(q,e,np.hypot(epsilon,min(.75*epsilon,self.floor)))
   self.calls[1]+=np.sum(b&~a)
   return b
  return a
 def advance(self,r):
  z=super().advance(r);self.calls[2]+=len(z.follows)
  if self.noise:
   i=np.arange(len(z.follows));y=r.candidates[i,z.anchors]
   close=np.linalg.norm(r.candidates-y[:,None],axis=2)<=np.hypot(.9*r.pitch,self.floor)[:,None]
   ok=r.valid&close&(r.cost<=r.cost[i,z.anchors,None]+np.minimum(self.floor,.65*r.pitch)[:,None])
   use=z.follows&(ok.sum(1)>=2)
   centers=(r.candidates*ok[:,:,None]).sum(1)/np.maximum(1,ok.sum(1))[:,None]
   self.calls[3]+=np.sum(use&(np.linalg.norm(centers-z.centers,axis=1)>1e-10))
   z.centers[use]=centers[use];z.counts[use]=ok.sum(1)[use]
  return z
def run(job):
 f,variant=job
 target=Path('out',f.stem+'-'+variant+'.npz')
 if target.exists():return
 x=np.load(f)['x'];out={}
 for name in ['WG','Smooth']:
  o=LocalSupport(variant in ('Rescue','Both'),variant in ('Noise','Both'),variant=='All')
  r=WaveguideHD(portable=True,smooth=name=='Smooth',support=o).fit(x,seed=60217,force_assignment=True)
  out[name]=r.labels;out[name+'_dim']=r.dimensions;out[name+'_mask']=r.seed_mask;out[name+'_calls']=o.calls
  out[name+'+Density']=density(x,r.dimensions)
  if variant=='Base':
   p=np.load('../plug/out/'+f.name)
   for k in [name,name+'_dim',name+'+Density']:assert np.array_equal(out[k],p[k])
 np.savez_compressed(target,**out);print(target,flush=True)
if __name__=='__main__':
 jobs=[(f,v) for v in ['Both','Rescue','Noise','All','Base'] for f in sorted(Path('../bench/inputs').glob('*.npz')) if not f.name.startswith('context')]
 with mp.Pool(6) as pool:pool.map(run,jobs,chunksize=1)
