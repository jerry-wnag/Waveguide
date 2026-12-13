from base import *
def first(flags):
 return np.where(flags.any(axis=1),flags.argmax(axis=1)+1,0)
def scores(z):
 # Causal extrapolation in smoothed anchor coordinates. No labels or future steps.
 p=z['paths'].astype(int);x=z['x'];h=z['pitch']
 length=np.zeros((len(p),12));innovation=length.copy()
 for j in range(1,13):
  rows=np.flatnonzero(p[:,j]>=0)
  if not len(rows):continue
  u=p[rows,j-1];delta=x[p[rows,j]]-x[u]
  length[rows,j-1]=np.linalg.norm(delta,axis=1)/h[u]
  if j>=2:
   k=min(2,j-1)
   velocity=(x[u]-x[p[rows,j-1-k]])/k
   innovation[rows,j-1]=np.linalg.norm(delta-velocity,axis=1)/h[u]
 return length,innovation
def fit(z,cut,frame):
 p=z['paths'].astype(int);a,b=np.nonzero((p[:,1:]>=0)&((cut[:,None]==0)|(np.arange(1,13)<cut[:,None])))
 r=z['rank'].copy();n=len(r);x=z['x']
 key=np.unique(p[a,0]*n+p[a,b+1]);s,v=key//n,key%n
 dist=np.linalg.norm(x[v]-x[s],axis=1)
 ok=(v!=s)&(dist<=8*z['pitch'][s]);s=s[ok];v=v[ok];dist=dist[ok]
 order=np.lexsort((v,dist,s));counts=np.bincount(s,minlength=n)
 ids=np.flatnonzero(counts>=12);start=counts.cumsum()-counts
 idx=v[order[start[ids,None]+np.arange(12)]]
 f=frame.copy()
 if len(ids):
  local=x[idx]-x[ids,None]
  a=np.concatenate([local,np.zeros_like(local[:,:1])],axis=1)
  _,s,b=np.linalg.svd(a-a.mean(1,keepdims=True),full_matrices=False)
  energy=s[:,:4]**2;r[ids]=np.maximum(1,(energy>=.10*np.maximum(energy[:,:1],1e-16)).sum(1))
  f[ids]=b[:,:4].transpose(0,2,1)
 return r,f,ids
import time
def jobs_all():
 return [(f,k) for k in range(371101,371106) for f in ['hd','noisy','cross','1.50','2.00','2.25','tilt','bent']]
def data(f,k):
 if f not in ['tilt','bent']:return get(f,k)
 rng=np.random.default_rng(k);box=np.indices((13,13,7)).reshape(3,-1).T.astype(float)
 a,b=np.indices((13,13)).reshape(2,-1)
 gap=1.5+a/12 if f=='tilt' else 1.55+1.10*((a-6)**2+(b-6)**2)/72
 sheet=np.c_[a+.25,b+.25,-gap]
 x=np.vstack((box,sheet));y=np.repeat([1,0],[len(box),len(sheet)]);d=y+2
 x+=rng.uniform(-.075,.075,x.shape)
 x=x@np.linalg.qr(rng.normal(size=(12,3)))[0].T+rng.normal(0,.08/np.sqrt(12),(len(x),12))
 p=rng.permutation(len(x));x=x[p];y=y[p];d=d[p]
 o=RobustDistanceOracle();mask=o.seed_mask(geo.Neighborhood(x))
 ix=geo.Neighborhood(center_in_normal_space(geo.Neighborhood(x[mask]),4))
 m=md.Waveguide(ix.points,md.Config(max_rank=4,local_neighbors=12,dimension_ratio=.10),index=ix,oracle=o)
 return m,x,y,d,mask
def collect(job):
 f,k=job;fn=name(f,k);file=Path('cache',fn)
 if file.exists():return
 m,x,y,d,mask=data(f,k);ix=m.index
 assert np.array_equal(d[mask]>0,np.ones(mask.sum(),bool)) and np.array_equal(mask,d>0)
 lab,v,_=infer(m)
 ref=WaveguideHD(portable=True,smooth=True).fit(x,seed=k)
 assert np.array_equal(ref.seed_mask,mask) and np.array_equal(ref.labels[mask],lab) and np.array_equal(ref.dimensions[mask],v)
 n=len(v);r0=m.rank.copy();frame=m.frame.copy();r1=r0.copy();f1=frame.copy()
 enough=np.zeros(n,bool);times=np.zeros(n);nrays=np.zeros(n,int);steps=np.zeros(n,int)
 for i in range(0,n,64):
  batch=[]
  for s in range(i,min(i+64,n)):
   t=time.process_time_ns()
   p=m.trace(s)[0]
   times[s]=(time.process_time_ns()-t)/1e6;nrays[s]=len(p);steps[s]=(p[:,1:]>=0).sum()
   batch.append(p)
  p=np.vstack(batch)
  z=dict(paths=p,x=m.x,pitch=ix.pitch,rank=r0)
  l,e=scores(z);cut=first((l>1.75)|(e>1.))
  rank,fr,ids=fit(z,cut,frame)
  enough[ids]=True;r1[ids]=rank[ids];f1[ids]=fr[ids]
 _,r8,_=geo.local_chart(ix,8,4,.10);_,r28,_=geo.local_chart(ix,28,4,.10);_,rr,spec=geo.local_chart(ix,12,4,.10)
 assert np.array_equal(rr,r0)
 np.savez_compressed(file,r0=r0,r1=r1,frame1=f1,eligible=enough,near=ix.neighbors[:,:16],pitch=ix.pitch,x=m.x,r8=r8,r28=r28,spec=spec[:,:4],truth=d[mask],inst=y[mask],full=lab,dim=v,ms=times,nrays=nrays,steps=steps)
 print(fn,n,(r1!=r0).sum(),round(times.sum()),flush=True)
if __name__=='__main__':
 with mp.Pool(7) as pool:pool.map(collect,jobs_all(),chunksize=1)
