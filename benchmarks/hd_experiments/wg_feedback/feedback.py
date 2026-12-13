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
def new():
 return [(f,k) for k in range(271101,271105) for f in families]+[(gap,k) for gap in ['1.50','2.00','2.25'] for k in range(271201,271205)]
def alljobs():
 return held()+new()
def reverse_trace():
 src=textwrap.dedent(inspect.getsource(md.Waveguide.trace))
 assert src.count('launch = unit(')==1 and src.count('range(1, conf.steps + 1)')==1
 src=src.replace('launch = unit(','launch = -unit(').replace('range(1, conf.steps + 1)','range(1, 3)')
 env=dict(vars(md));exec(src,env);return env['trace']
reverse=reverse_trace()
def gates(x,h,p,b):
 l,e=scores(dict(paths=p,x=x,pitch=h))
 cut=first((l>1.75)|(e>1.))
 s=p[:,0];q=p[:,1];u=b[:,1];v=b[:,2]
 a=x[u]-x[s];c=x[v]-x[u]
 ok=(u>=0)&(v>=0)&(np.linalg.norm(a,axis=1)<=1.75*h[s])&(np.linalg.norm(c,axis=1)<=1.75*h[u])&(np.linalg.norm(c-a,axis=1)<=h[u])
 err=np.linalg.norm(x[q]-x[s]+(a+c)/2,axis=1)/h[s]
 # Westward ray history is read in reverse temporal order to predict the eastward step.
 bad=ok&(err>1.)
 cuts={'joint':cut,'back':np.where((q>=0)&bad,1,cut),'strict':np.where((q>=0)&(bad|~ok),1,cut)}
 return cuts,ok,err
def anchors(p,cut,n,x,h):
 mask=(p[:,1:]>=0)&((cut[:,None]==0)|(np.arange(1,13)<cut[:,None]))
 i,j=np.nonzero(mask);key=np.unique(p[i,0]*n+p[i,j+1]);s,t=key//n,key%n
 good=(s!=t)&(np.linalg.norm(x[s]-x[t],axis=1)<=8*h[s])
 return s[good],t[good]
def trigger(r,near):return np.flatnonzero((r[near]!=r[:,None]).any(1))
def vote(a,b,r,values):
 cnt=np.bincount(5*a+values[b],minlength=5*len(r)).reshape(-1,5)
 return np.where(cnt.max(1)*2>cnt.sum(1),cnt.argmax(1),r)
def run(job):
 f,k=job;fn=name(f,k);path=Path('runs',fn)
 if path.exists():return
 m,x,y,d,mask=get(f,k);m0=m.rank.copy();near=m.index.neighbors[:,:16];h=m.index.pitch;x=m.x;n=len(m0)
 z=dict(r0=m0,near=near,d=d[mask],y=y[mask],pitch=h,x=x)
 assert (z['d']>0).all()
 cache={};old=Path('../wg_history/traces',fn)
 if old.exists():
  a=dict(np.load(old));assert np.array_equal(a['x'],x) and np.array_equal(a['rank'],m0)
  for s in a['ids']:cache[s,m0[s]]=[a['paths'][a['paths'][:,0]==s].astype(int),None]
 def probe(r,seeds):
  m.rank=r
  batch=[]
  for s in seeds:
   key=s,r[s]
   if key not in cache:cache[key]=[m.trace(s)[0],None]
   if cache[key][1] is None:cache[key][1]=reverse(m,s)[0][:,:3]
   batch.append(cache[key])
  if not batch:return np.empty((0,13),int),np.empty((0,3),int)
  return np.vstack([v[0] for v in batch]),np.vstack([v[1] for v in batch])
 ids=trigger(m0,near);p,b=probe(m0,ids);cuts,ok,err=gates(x,h,p,b)
 z.update(dict(ids=ids,paths=p.astype('int16'),rear=b.astype('int16'),support=ok,err=err))
 static={}
 for method in ['joint','back','strict']:
  z[method+'_cut']=cuts[method].astype('int8')
  static[method]=anchors(p,cuts[method],n,x,h)
 for method in ['joint','back','strict','fixed','original']:
  states=[m0];sizes=[];tally=[];previous={}
  for j in range(8):
   r=states[-1]
   if r.tobytes() in previous:
    oldj=previous[r.tobytes()];states.append(states[oldj+1]);sizes.append(sizes[oldj]);tally.append(tally[oldj]);continue
   previous[r.tobytes()]=j
   if method=='fixed' or not j:
    a,c=static[method if method in static else 'joint'];seeds=ids
   else:
    seeds=trigger(r,near);fp,rp=probe(r,seeds);cc,_,_=gates(x,h,fp,rp)
    a,c=anchors(fp,cc[method if method in static else 'joint'],n,x,h)
   states.append(vote(a,c,r,m0 if method=='original' else r))
   sizes.append(len(seeds));tally.append(len(a))
  z[method]=np.array(states,dtype='int8');z[method+'_active']=sizes;z[method+'_n']=tally
 if old.exists():assert np.array_equal(z['joint'][1],np.load(Path('../wg_history/results',fn))['joint_rank'])
 z['cache_size']=len(cache)
 np.savez_compressed(path,**z);print(fn,len(ids),len(cache),flush=True)
if __name__=='__main__':
 with mp.Pool(7) as pool:pool.map(run,alljobs(),chunksize=1)
