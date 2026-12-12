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
def run(f):
 x=np.load(f)['x'];old=np.load('../bench/images/'+f.name);out={}
 n=Neighborhood(x);j=n.neighbors[:,:4].ravel();i=np.repeat(np.arange(len(x)),4)
 ok=(i<j)&(n.neighbors[j,:4]==i[:,None]).any(1)&(np.linalg.norm(x[i]-x[j],axis=1)<=2.45*np.minimum(n.pitch[i],n.pitch[j]))
 def graph(mask):
  a=ok&mask
  return connected_components(csr_matrix((np.ones(a.sum()),(i[a],j[a])),shape=(len(x),)*2),directed=False)[1]
 out['Mutual']=graph(True);out['HDBSCAN']=old['HDBSCAN']
 for name in ['WG','Smooth']:
  m=Capture();res=WaveguideHD(portable=True,smooth=name=='Smooth',merger=m).fit(x,seed=60217,force_assignment=True)
  lab,d=res.labels,res.dimensions
  assert np.array_equal(old[name],lab) and np.array_equal(old[name+'_dim'],d)
  rank=np.zeros(len(x),int);rank[res.seed_mask]=m.rank
  out[name]=lab;out[name+'_rank']=rank;out[name+'_dim']=d
  out[name+'+Bridge']=reconnect(x,lab,rank)
  out[name+'+Cut']=graph(lab[i]==lab[j])
  out[name+'+Density']=density(x,d)
 np.savez_compressed('out/'+f.name,**out)
 print(f.name,flush=True)
if __name__=='__main__':
 with mp.Pool(5) as p:p.map(run,sorted(Path('../bench/inputs').glob('*.npz')),chunksize=1)
