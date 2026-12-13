from base import *
from variants import graph
from scipy.sparse.csgraph import dijkstra
from waveguide._engine.hd.metrics import metrics
import pandas as pd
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
def one(job):
 f,k=job;new=f in families
 m,x,y,d,mask=prepare(f,k) if new else slab(float(f),k)
 ix=m.index;t=d[mask];r=m.rank.copy();near=ix.neighbors[:,:16]
 ids=np.flatnonzero((r[near]!=r[:,None]).any(1));g=graph(m)
 if new:
  z=dict(np.load(f'variants/{f}_{k}.npz'));base=dict(np.load(f'raw/{f}_{k}.npz'))
  z.update(base)
 else:
  z=dict(y=y,d=d,mask=mask,rank=r,near=near)
  z['full_lab'],z['full'],_=infer(m)
  ref=WaveguideHD(portable=True,smooth=True).fit(x,seed=k)
  assert np.array_equal(z['full'],ref.dimensions[mask]) and np.array_equal(z['full_lab'],ref.labels[mask])
 names=['nearestN','mode','multiN']+([] if new else ['trace','multi'])
 v={n:r.copy() for n in names}
 for s in ids:
  h=ix.pitch[s];dist=dijkstra(g,indices=s,limit=8*h);q=np.flatnonzero((dist>0)&np.isfinite(dist))
  eu=np.linalg.norm(m.x-m.x[s],axis=1)
  if new:n=int(z['trace_counts'][s].sum())
  else:
   p=m.trace(s)[0];a=np.unique(p[p>=0]);a=a[(a!=s)&(eu[a]<=8*h)];n=len(a)
  E={'nearestN':np.argsort(eu,kind='stable')[1:n+1],'multiN':q[np.argsort(dist[q],kind='stable')[:n]]}
  if not new:E.update(trace=a,multi=q)
  for name,a in E.items():
   c=np.bincount(r[a],minlength=5)
   if c.max()*2>len(a):v[name][s]=c.argmax()
  v['mode'][s]=np.bincount(r).argmax()
 for name in names:
  m.rank=v[name].copy();z[name+'_vote']=m.rank.copy()
  z[name+'_lab'],z[name],_=infer(m)
 m.rank=r
 np.savez_compressed(f'extra/{f}_{k}.npz',**{a:b for a,b in z.items() if not new or a.split('_')[0] in names})
 rows=[]
 for name in ['full','multi','trace','nearestN','multiN','mode']:
  pred=z[name];lab=z[name+'_lab'];full=z['full']
  flab=np.full(len(d),-1);flab[mask]=lab;fd=np.zeros(len(d),int);fd[mask]=pred
  sc=metrics(flab,y,fd,d)
  i=np.repeat(np.arange(len(t)),16);j=near.ravel();w=t[i]!=t[j]
  rows.append(['new' if new else 'slab',f,k,name,len(t),len(ids),sc['dim_macro_f1'],sc['ari_foreground'],(lab[i[w]]==lab[j[w]]).mean() if w.any() else np.nan,((pred==t)&(full!=t)).sum(),((pred!=t)&(full==t)).sum(),(pred!=t).sum(),(pred[t==2]==2).mean(),(pred[t==3]==3).mean() if (t==3).any() else np.nan])
 print(job,len(ids),flush=True);return rows
if __name__=='__main__':
 jobs2=[(g,s) for g in ['1.25','1.75','2.25'] for s in [121401,121402,121403]]+[j for j in jobs if j[1] in fresh]
 with mp.Pool(6) as pool:q=pool.map(one,jobs2,chunksize=1)
 a=pd.DataFrame(sum(q,[]),columns='group family seed method n dispute macroF1 ARI cross_merge fixed_vs_full harmed_vs_full errors recall2 recall3'.split())
 a.to_csv('extra_by_scene.csv',index=False)
 print(a.groupby(['group','method'])[['macroF1','ARI','cross_merge','recall2','recall3']].mean().round(5))
 print(a.query("group=='slab'").groupby(['family','method'])[['macroF1','ARI','cross_merge','recall2','recall3']].mean().round(4))
