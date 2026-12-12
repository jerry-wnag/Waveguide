import os,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,'../wg')
import numpy as np,multiprocessing as mp
from pathlib import Path
from waveguide import WaveguideHD
from waveguide._engine.hd.baselines import hdbscan,Neighborhood
from waveguide._engine.hd.geometry import local_chart
from scipy.spatial.distance import pdist,squareform
def density(x,d):
 y=np.zeros(len(x),int);start=0
 for k in np.unique(d):
  mask=d==k
  a=hdbscan(x[mask],8,8)[0] if mask.sum()>=16 else np.zeros(mask.sum(),int)
  y[mask]=a+start;start+=a.max()+1
 return y
def pca(x,r):
 x=x-x.mean(0);e,u=np.linalg.eigh(x@x.T)
 return u[:,-r:]*np.sqrt(e[-r:].clip(0))
def transform(x,key):
 if key in ['PCA16','Pool16']:return pca(x,16)
 dist=squareform(pdist(x));h=np.partition(dist,12,axis=1)[:,12]
 w=np.exp(-np.square(dist)/(h[:,None]*h[None,:]))
 if key=='Local16':
  np.fill_diagonal(w,0);w[dist>h[:,None]]=0
  return pca(.5*x+.5*(w@x)/w.sum(1)[:,None],16)
 a=np.sqrt(w.sum(1));w=w/a[:,None]/a[None,:];b=np.sqrt(w.sum(1))
 e,u=np.linalg.eigh(w/b[:,None]/b[None,:]);t=int(key[-1])
 return (u[:,-17:-1]/b[:,None])*e[-17:-1]**t
def work(job):
 f,key=job;dst=Path('hold/out' if 'hold' in f.parts else 'out',f.stem+'-'+key+'.npz')
 if dst.exists():return
 raw=np.load(f)['x'];x=raw if key=='Raw' else transform(raw,key)
 if key!='Raw':x-=x.mean(0);x/=np.sqrt(np.mean(np.sum(x*x,axis=1)))
 assert np.isfinite(x).all() and pdist(x).min()>1e-12
 n=Neighborhood(x);out=dict(x=x,initial=local_chart(n,12,4,.10)[1] if key!='Raw' else np.array([]))
 out['HDBSCAN'],out['reject']=hdbscan(x,8,8)
 for name in ['WG','Smooth']:
  r=WaveguideHD(portable=True,smooth=name=='Smooth').fit(x,seed=60217,force_assignment=True)
  out[name]=r.labels;out[name+'_dim']=r.dimensions;out[name+'+Density']=density(x,r.dimensions)
 np.savez_compressed(dst,**out);print(dst,flush=True)
if __name__=='__main__':
 jobs=[(f,v) for v in ['Diff1','Local16','PCA16','Diff4'] for f in sorted(Path('../bench/inputs').glob('*.npz')) if not f.name.startswith('context')]
 with mp.Pool(6) as pool:pool.map(work,jobs,chunksize=1)
