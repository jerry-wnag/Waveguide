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
def votes(z,cut):
 p=z['paths'].astype(int);dest=p[:,1:];s=p[:,0]
 ok=(dest>=0)&((cut[:,None]==0)|(np.arange(1,13)<cut[:,None]))
 n=len(z['rank'])
 src,j=np.nonzero(ok)
 key=np.unique(s[src]*n+dest[src,j]);a,b=key//n,key%n
 valid=(a!=b)&(np.linalg.norm(z['x'][a]-z['x'][b],axis=1)<=8*z['pitch'][a])
 a=a[valid];b=b[valid]
 c=np.bincount(5*a+z['rank'][b],minlength=n*5).reshape(n,5)
 rank=np.where(c.max(1)*2>c.sum(1),c.argmax(1),z['rank'])
 tp=np.bincount(a[z['y'][a]==z['y'][b]],minlength=n)
 return rank,c,tp
def one(job):
 f,k=job;fn=name(f,k);file=Path('results',fn)
 if file.exists():return
 z=dict(np.load(Path('traces',fn)));p=z['paths'];v=p[:,1:];s=p[:,0];length,innovation=scores(z)
 # All thresholds fixed before seeing the held-out results
 cuts={'plain':np.zeros(len(p),int),'step':first(length>1.75),'history':first(innovation>1.),'joint':first((length>1.75)|(innovation>1.))}
 for tag in ['y','d']:cuts['truth_'+tag]=first((v>=0)&(z[tag][v]!=z[tag][s,None]))
 out=dict(length=length.astype('f'),innovation=innovation.astype('f'))
 m,x,y,d,mask=get(f,k);assert np.array_equal(m.rank,z['rank']) and np.array_equal(m.x,z['x'])
 cache={z['rank'].tobytes():(z['full_lab'],z['full'])}
 for tag,cut in cuts.items():
  out[tag+'_cut']=cut.astype('int8')
  if tag=='truth_d':continue
  r,c,tp=votes(z,cut)
  out[tag+'_rank']=r;out[tag+'_counts']=c;out[tag+'_tp']=tp
  key=r.tobytes()
  if key not in cache:
   m.rank=r.copy()
   lab,dim,_=infer(m);cache[key]=lab,dim
  out[tag+'_lab'],out[tag]=cache[key]
 prior=Path('../wg_correction','variants' if f in families else 'extra',fn)
 if prior.exists():
  prev=np.load(prior)
  for suffix in ['','_lab','_vote']:
   assert np.array_equal(out['plain'+('_rank' if suffix=='_vote' else suffix)],prev['trace'+suffix])
 np.savez_compressed(file,**out);print(fn,len(cache),flush=True)
if __name__=='__main__':
 with mp.Pool(6) as pool:pool.map(one,[j for j in cases()+held() if Path('traces',name(*j)).exists()],chunksize=1)
