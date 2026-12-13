from schedule import *
# This implementation asks for only the selected origins. No response cache or labels enter the policy.
def online(m,mode='active'):
 x=m.x;h=m.index.pitch;near=m.index.neighbors[:,:16]
 r=m.rank.copy();frame=m.frame.copy();n=len(r);wave=np.zeros(n,int);j=0
 while True:
  mask=trigger(r,near) if mode=='active' else np.ones(n,bool)
  todo=np.flatnonzero((wave==0)&mask)
  if not len(todo):break
  j+=1;wave[todo]=j
  for off in range(0,len(todo),64):
   p=np.vstack([m.trace(s)[0] for s in todo[off:off+64]])
   z=dict(paths=p,x=x,pitch=h,rank=r)
   l,e=scores(z)
   r,frame,_=fit(z,first((l>1.75)|(e>1)),frame)
  if mode=='all':break
 m.rank=r;m.frame=frame
 return wave,infer(m)[:2]
def check_one(job):
 f,k=job;fn=name(f,k)
 m,*_=data(f,k);r0=m.rank.copy();f0=m.frame.copy()
 z=dict(np.load(Path('cache',fn)));methods,w=plan(z,k)
 rows=[]
 for tag in (['active','all'] if (k+jobs_all()[:8].index((f,371101)))%2 else ['all','active']):
  if tag=='all' and k!=371101:continue
  m.rank=r0.copy();m.frame=f0.copy();t=time.process_time_ns()
  wave,(lab,v)=online(m,tag);ms=(time.process_time_ns()-t)/1e6
  assert np.array_equal(wave,w if tag=='active' else np.ones_like(w))
  assert np.array_equal(m.rank,np.where(methods[tag],z['r1'],r0))
  assert np.array_equal(m.frame,np.where(methods[tag][:,None,None],z['frame1'],f0))
  pred=Path('pred',fn)
  np.savez_compressed(Path('live',tag+'_'+fn),lab=lab,dim=v,wave=wave)
  rows.append([f,k,tag,len(v),np.sum(wave>0),wave.max(),ms])
 print(fn,flush=True);return rows
if __name__=='__main__':
 with mp.Pool(3) as pool:rows=pool.map(check_one,jobs_all(),chunksize=1)
 pd.DataFrame(sum(rows,[]),columns='family seed method n origins waves cpu_ms'.split()).to_csv('live.csv',index=False)
