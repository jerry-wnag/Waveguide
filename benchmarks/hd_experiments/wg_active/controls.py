from schedule import *
from scipy.sparse.csgraph import dijkstra
def run(job):
 f,k=job;fn=name(f,k);z=dict(np.load(Path('cache',fn)));m,*_=data(f,k);ix=m.index;r=m.rank.copy();fr=m.frame.copy()
 x=m.x;h=ix.pitch;near=z['near'];y=z['inst'];t=z['truth'];n=len(t)
 i=np.repeat(np.arange(n),16);j=near.ravel();mixed=t[i]!=t[j]
 u=np.linalg.norm(x[i]-x[j],axis=1);keep=u<=1.75*h[i];graph=csr_matrix((u[keep],(i[keep],j[keep])),shape=(n,n))
 frame8,r8,_=geo.local_chart(ix,8,4,.1)
 cache=dict();rows=[]
 for tag in ['knn8','static_graph','adaptive_graph','fixed_origins_graph']:
  v=r.copy();frame=fr.copy();wave=np.zeros(n,int);step=0
  p=np.load(Path('pred',fn));planned=p['wave']>0
  if tag=='knn8':v=r8;frame=frame8;wave[:]=1
  else:
   while True:
    mask=trigger(v,near) if tag=='adaptive_graph' else (planned if tag=='fixed_origins_graph' else np.ones(n,bool))
    ids=np.flatnonzero(mask&(wave==0))
    if not len(ids):break
    step+=1;wave[ids]=step
    for lo in range(0,len(ids),96):
     s=ids[lo:lo+96];gd=dijkstra(graph,indices=s,limit=8*h[s].max())
     a,b=np.nonzero((gd>0)&(gd<=8*h[s,None]));eu=np.linalg.norm(x[s[a]]-x[b],axis=1)
     o=np.lexsort((b,eu,a));counts=np.bincount(a,minlength=len(s));start=counts.cumsum()-counts
     ix12=np.flatnonzero(counts>=12);q=s[ix12];twelve=b[o[start[ix12,None]+np.arange(12)]]
     if not len(q):continue
     xx=x[twelve]-x[q,None];xx=np.concatenate((xx,np.zeros_like(xx[:,:1])),axis=1)
     _,spec,basis=np.linalg.svd(xx-xx.mean(1,keepdims=True),full_matrices=False)
     power=spec[:,:4]**2;v[q]=np.maximum(1,(power>=.1*np.maximum(power[:,:1],1e-16)).sum(1));frame[q]=basis[:,:4].transpose(0,2,1)
  m.rank=v;m.frame=frame;lab,d,_=infer(m);score=metrics(lab,y,d,t)
  cache[tag+'_lab']=lab;cache[tag+'_dim']=d;cache[tag+'_wave']=wave
  rows.append([f,k,tag,(wave>0).sum(),score['dim_macro_f1'],score['ari_foreground'],(lab[i[mixed]]==lab[j[mixed]]).mean(),(d!=t).sum(),((t==2)&(d==2)).sum(),((t==3)&(d!=3)).sum()])
 np.savez_compressed(Path('static',fn),**cache);print(fn,flush=True);return rows
if __name__=='__main__':
 with mp.Pool(6) as pool:rows=pool.map(run,jobs_all(),chunksize=1)
 df=pd.DataFrame(sum(rows,[]),columns='family seed method origins F1 ARI merge errors correct2 wrong3'.split())
 df.to_csv('controls.csv',index=False)
 a=pd.read_csv('cases.csv',dtype={'family':str});b=pd.concat([df,a[a.method.isin(['all','active','frozen'])][df.columns]])
 g=b.groupby(['family','method']);o=g[['origins','errors','correct2','wrong3']].sum().join(g[['F1','ARI','merge']].mean());o.to_csv('controls_summary.csv');print(o.round(4).to_string())
