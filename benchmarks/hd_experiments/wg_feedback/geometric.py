from feedback import *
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
def compute(job):
 f,k=job;fn=name(f,k);file=Path('geo',fn)
 if file.exists():return
 z=dict(np.load(Path('runs',fn)));m,*_=get(f,k);near=z['near'];x=z['x'];h=z['pitch'];r0=m.rank.copy();frame0=m.frame.copy()
 out={};cache={};results={}
 for s in z['ids']:
  cache[s,r0[s],frame0[s].tobytes()]=z['paths'][z['paths'][:,0]==s].astype(int)
 for method in ['joint','back']:
  m.rank=r0.copy();m.frame=frame0.copy()
  for i in [1,2,3]:
   if method=='back' and i!=1:break
   seeds=trigger(m.rank,near)
   if i==1:p=z['paths'].astype(int);cut=z[method+'_cut']
   else:
    batch=[]
    for s in seeds:
     key=(s,m.rank[s],m.frame[s].tobytes())
     if key not in cache:cache[key]=m.trace(s)[0]
     batch.append(cache[key])
    p=np.vstack(batch) if batch else np.empty((0,13),int)
    l,e=scores(dict(x=x,pitch=h,paths=p));cut=first((l>1.75)|(e>1))
   r,frame,eligible=fit(dict(paths=p,rank=m.rank,x=x,pitch=h),cut,m.frame)
   m.rank=r;m.frame=frame
   key=(r.tobytes(),frame.tobytes())
   if key not in results:results[key]=infer(m)[:2]
   tag='geo'+str(i) if method=='joint' else 'geo_back'
   out[tag+'_lab'],out[tag]=results[key]
   out[tag+'_rank']=r;out[tag+'_seeds']=seeds;out[tag+'_used']=eligible
   if tag=='geo1':
    old=Path('../wg_history/geometry',fn)
    if old.exists():
     q=np.load(old)
     for suf in ['','_lab','_rank']:assert np.array_equal(out[tag+suf],q['joint'+suf])
 np.savez_compressed(file,**out);print(fn,len(cache),flush=True)
if __name__=='__main__':
 with mp.Pool(5) as pool:pool.map(compute,alljobs(),chunksize=1)
