from schedule import *
def one(job):
 f,k=job;fn=name(f,k);z=dict(np.load(Path('cache',fn)));m,*_=data(f,k);ix=m.index;t=z['truth'];y=z['inst'];n=len(t)
 p=np.load(Path('pred',fn));ids=np.flatnonzero(p['active_sel'])
 frame=m.frame.copy();r0=m.rank.copy();frame8,r8,_=geo.local_chart(ix,8,4,.10)
 obs=np.zeros(n,bool);rr=r0.copy();ff=frame.copy()
 for lo in range(0,len(ids),64):
  batch=ids[lo:lo+64]
  pp=np.vstack([m.trace(s)[0] for s in batch]);l,e=scores(dict(x=m.x,paths=pp,pitch=ix.pitch))
  cut=first((l>1.75)|(e>1))
  a,b=np.nonzero((pp[:,1:]>=0)&((cut[:,None]==0)|(np.arange(1,13)<cut[:,None])))
  key=np.unique(pp[a,0]*n+pp[a,b+1]);s,v=key//n,key%n
  dist=np.linalg.norm(m.x[s]-m.x[v],axis=1);ok=(s!=v)&(dist<=8*ix.pitch[s]);s=s[ok];v=v[ok];dist=dist[ok]
  order=np.lexsort((v,dist,s));cnt=np.bincount(s,minlength=n);start=cnt.cumsum()-cnt
  j=np.flatnonzero(cnt>=8)
  if not len(j):continue
  idx=v[order[start[j,None]+np.arange(8)]]
  xx=m.x[idx]-m.x[j,None];xx=np.concatenate((xx,np.zeros_like(xx[:,:1])),axis=1)
  _,spec,basis=np.linalg.svd(xx-xx.mean(1,keepdims=True),full_matrices=False)
  power=spec[:,:4]**2;rr[j]=np.maximum(1,(power>=.1*np.maximum(power[:,:1],1e-16)).sum(1));ff[j]=basis[:,:4].transpose(0,2,1);obs[j]=True
 results={};rows=[]
 i=np.repeat(np.arange(n),16);j=z['near'].ravel();mix=t[i]!=t[j]
 for tag in ['local8_selected','trace8_selected']:
  m.rank=r0.copy();m.frame=frame.copy()
  if tag.startswith('local'):m.rank[ids]=r8[ids];m.frame[ids]=frame8[ids]
  else:m.rank=rr;m.frame=ff
  lab,d,_=infer(m);sc=metrics(lab,y,d,t);results[tag+'_lab']=lab;results[tag+'_dim']=d
  rows.append([f,k,tag,len(ids),len(ids) if tag.startswith('local') else obs.sum(),sc['dim_macro_f1'],sc['ari_foreground'],(lab[i[mix]]==lab[j[mix]]).mean(),(t!=d).sum(),((d==2)&(t==2)).sum(),((d!=3)&(t==3)).sum()])
 np.savez_compressed(Path('scale',fn),**results)
 print(fn,flush=True);return rows
if __name__=='__main__':
 with mp.Pool(6) as pool:rows=pool.map(one,jobs_all(),chunksize=1)
 a=pd.DataFrame(sum(rows,[]),columns='family seed method origins eligible F1 ARI merge errors correct2 wrong3'.split())
 b=pd.read_csv('controls.csv',dtype={'family':str});c=pd.read_csv('cases.csv',dtype={'family':str})
 allrows=pd.concat([a,b[b.method.isin(['knn8','fixed_origins_graph'])],c[c.method.isin(['frozen','first','boundary','active','all'])][b.columns]],ignore_index=True)
 allrows.to_csv('scale_cases.csv',index=False)
 for fn,keys in [('scale_overall',['method']),('scale_families',['family','method'])]:
  g=allrows.groupby(keys);z=g[['F1','ARI','merge']].mean().join(g[['origins','errors','correct2','wrong3']].sum())
  z.to_csv(fn+'.csv');print(z.round(5).to_string())
