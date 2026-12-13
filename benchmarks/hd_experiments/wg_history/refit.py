from base import *
from waveguide._engine.hd.metrics import metrics
import pandas as pd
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
def one(job):
 f,k=job;fn=name(f,k);file=Path('geometry',fn)
 z=dict(np.load(Path('traces',fn)));q=dict(np.load(Path('results',fn)))
 m,*_=get(f,k);orig=m.frame.copy();out={}
 for tag in ['plain','step','joint','truth_y']:
  r,frames,ids=fit(z,q[tag+'_cut'],orig);m.rank=r;m.frame=frames
  if len(ids):lab,dim,_=infer(m)
  else:lab,dim=z['full_lab'],z['full']
  out[tag]=dim;out[tag+'_lab']=lab;out[tag+'_rank']=r;out[tag+'_ids']=ids
 np.savez_compressed(file,**out)
 print(fn,flush=True)
def report():
 rows=[]
 for f,k in cases()+held():
  fn=name(f,k);group=('previous' if (f,k) in cases() else 'held')+('_main' if f in families else '_slab')
  z=dict(np.load(Path('traces',fn)));q=dict(np.load(Path('results',fn)));w=dict(np.load(Path('geometry',fn)))
  d=z['d'];y=z['y'];near=z['near'];i=np.repeat(np.arange(len(d)),16);j=near.ravel();mask=d[i]!=d[j];s=d==2
  for method in ['plain','step','joint','truth_y']:
   for kind,out in [('vote',q),('refit',w)]:
    v=out[method];lab=out[method+'_lab'];u=metrics(lab,y,v,d);init=out[method+'_rank']
    rows.append([group,f,k,method,kind,len(d),len(z['ids']),len(w[method+'_ids']),sum(v!=d),sum((v==d)&(z['full']!=d)),sum((v!=d)&(z['full']==d)),u['dim_macro_f1'],u['ari_foreground'],(lab[i[mask]]==lab[j[mask]]).mean() if mask.any() else np.nan,sum(s),sum(z['rank'][s]==2),sum(init[s]==2),sum(v[s]==2),sum(v[d==1]!=1),sum(v[d==3]!=3),q[method+'_counts'][s,2].sum(),q[method+'_counts'][s].sum()])
 a=pd.DataFrame(rows,columns='group family seed method kind n triggered refittable errors corrected harmed macroF1 ARI cross_merge n2 initial2 raw2 final2 err1 err3 votes2 votes'.split())
 a.to_csv('refit_cases.csv',index=False)
 for n,cols in [('groups',['group','method','kind']),('families',['group','family','method','kind'])]:
  g=a.groupby(cols);t=g[['macroF1','ARI','cross_merge']].mean().join(g[['n','triggered','refittable','errors','corrected','harmed','n2','initial2','raw2','final2','err1','err3','votes2','votes']].sum());t['recall2']=t.final2/t.n2
  t.to_csv('refit_'+n+'.csv')
if __name__=='__main__':
 if '--report' not in sys.argv:
  with mp.Pool(6) as pool:pool.map(one,cases()+held(),chunksize=1)
 report()
