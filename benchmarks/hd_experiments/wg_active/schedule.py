from collect import *
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree
from waveguide._engine.hd.metrics import metrics
import pandas as pd
def trigger(r,near):return (r[near]!=r[:,None]).any(1)
def schedule(r0,r1,near):
 r=r0.copy();wave=np.zeros(len(r),int);i=0
 while True:
  active=trigger(r,near)&(wave==0)
  if not active.any():break
  i+=1;wave[active]=i;r[active]=r1[active]
  assert i<=len(r)
 assert not (trigger(r,near)&(wave==0)).any()
 return wave
def plan(z,k):
 r=z['r0'];near=z['near'];n=len(r)
 wave=schedule(r,z['r1'],near);first=wave==1;active=wave>0
 assert np.array_equal(first,trigger(r,near))
 B=int(active.sum());N=int(first.sum());rng=np.random.default_rng(k+6082)
 out=dict(frozen=np.zeros(n,bool),first=first,two=(wave>0)&(wave<=2),active=active,all=np.ones(n,bool))
 left=np.flatnonzero(~first)
 def pick(ix):
  mask=first.copy();mask[ix[:B-N]]=True;assert mask.sum()==B;return mask
 # Static neighborhood of the initial region, ranked by boundary contacts then proximity.
 distance=cKDTree(z['x'][first]).query(z['x'])[0]/z['pitch'] if N else np.zeros(n)
 contacts=first[near].sum(1)
 out['boundary']=pick(left[np.lexsort((distance[left],-contacts[left]))])
 spec=z['spec'];gap=np.min(np.abs(spec[:,1:]/np.maximum(spec[:,0,None],1e-16)-.10),axis=1)
 discord=(z['r8']!=r).astype(int)+(z['r28']!=r)
 out['scale']=pick(left[np.lexsort((gap[left],-discord[left]))])
 for j in range(5):out['random'+str(j)]=pick(rng.permutation(left))
 return out,wave
def process(job):
 f,k=job;fn=name(f,k);path=Path('pred',fn)
 if path.exists() or not Path('cache',fn).exists():return
 z=dict(np.load(Path('cache',fn)));m,*_=data(f,k);n=len(z['r0']);frame=m.frame.copy()
 assert np.array_equal(m.rank,z['r0']) and np.array_equal(m.x,z['x'])
 methods,wave=plan(z,k);out=dict(wave=wave);memo={}
 for tag,mask in methods.items():
  r=np.where(mask,z['r1'],z['r0']);m.rank=r;m.frame=frame.copy()
  m.frame[mask]=z['frame1'][mask];key=mask.tobytes()
  if key not in memo:
   t=time.process_time_ns()
   lab,dim,ch=infer(m)
   memo[key]=(lab,dim,ch.stats['relay_edges'],(time.process_time_ns()-t)/1e6)
  lab,dim,relays,ms=memo[key]
  if tag=='frozen':assert np.array_equal(lab,z['full']) and np.array_equal(dim,z['dim'])
  out[tag+'_lab']=lab;out[tag+'_dim']=dim;out[tag+'_sel']=mask;out[tag+'_relay']=relays;out[tag+'_ms']=ms
 np.savez_compressed(path,**out);print(fn,len(memo),int(wave.max()),int((wave==1).sum()),int((wave>0).sum()),flush=True)
if __name__=='__main__':
 with mp.Pool(5) as pool:pool.map(process,jobs_all(),chunksize=1)
